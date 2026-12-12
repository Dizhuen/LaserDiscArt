//! Clean-slate 22-rung covariance-guided CAV SCSI geometric ladder (v10.0).
//!
//! Measures the exact spiral geometry `(u, v)` and non-constant pitch `(p1, p2, p3)` of any
//! already-burned DVD directly from raw `READ(10)` spindle completion timestamps — zero extra
//! burns and zero photos required.

use crate::calibration::model::{
    fit_preset_from_uv, invert_3x3, median, solve_linear_system, wrap_2pi, wrap_pi, SpiralModel,
    DEFAULT_DVD_BIT_LEN_NM, DVD_SECTOR_BITS, TWO_PI,
};
use crate::calibration::scsi::OpticalTransport;
use crate::models::{CalibrationProgress, CalibrationResult};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const HARMONIC_ACCEPT: f64 = 0.90;
const SETTLE_COHERENCE: f64 = 0.95;
const PERIOD_TOL: f64 = 2e-3;
const SAFE_PRED_DEG: f64 = 25.0;
const MAX_RUNGS: usize = 22;

#[derive(Debug, Clone)]
pub struct PeriodFit {
    pub period_s: f64,
    pub coherence: f64,
    pub base_ns: u64,
    pub t0_s: f64,
    pub residual_std_s: f64,
    pub used: usize,
    pub total: usize,
    pub times_s: Vec<f64>,
    pub residuals_s: Vec<Option<f64>>,
}

impl PeriodFit {
    pub fn rpm(&self) -> f64 {
        60.0 / self.period_s.max(1e-9)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CircularMean {
    pub mean_rad: f64,
    pub std_rad: f64,
    pub sem_rad: f64,
    pub used: usize,
}

fn rayleigh_coherence(times_s: &[f64], freq_hz: f64) -> f64 {
    if times_s.is_empty() {
        return 0.0;
    }
    let w = TWO_PI * freq_hz;
    let mut cs = 0.0_f64;
    let mut sn = 0.0_f64;
    for &t in times_s {
        let a = w * t;
        cs += a.cos();
        sn += a.sin();
    }
    cs.hypot(sn) / (times_s.len() as f64)
}

fn best_freq_in(times_s: &[f64], f_lo: f64, f_hi: f64, df: f64) -> (f64, f64) {
    let steps = (((f_hi - f_lo) / df.max(1e-9)).floor() as usize + 1).max(2);
    let mut best_f = f_lo;
    let mut best_c = -1.0_f64;
    for i in 0..steps {
        let f = f_lo + (f_hi - f_lo) * (i as f64) / ((steps - 1) as f64);
        let c = rayleigh_coherence(times_s, f);
        if c > best_c {
            best_c = c;
            best_f = f;
        }
    }
    (best_f, best_c)
}

fn refine_freq(times_s: &[f64], mut f: f64, mut df: f64) -> (f64, f64) {
    for _ in 0..3 {
        let (nf, _) = best_freq_in(times_s, (f - df).max(0.5), f + df, df / 20.0);
        f = nf;
        df /= 10.0;
    }
    (f, rayleigh_coherence(times_s, f))
}

/// Estimates spindle revolution period from completion timestamps using a Rayleigh periodogram
/// with fundamental harmonic selection and MAD-clipped linear revolution regression.
pub fn estimate_period(times_ns: &[u64], prior_s: Option<f64>) -> Option<PeriodFit> {
    if times_ns.len() < 5 {
        return None;
    }
    let base_ns = times_ns[0];
    let t: Vec<f64> = times_ns
        .iter()
        .map(|&x| x.saturating_sub(base_ns) as f64 * 1e-9)
        .collect();
    let span = t[t.len() - 1] - t[0];
    if span <= 1e-6 {
        return None;
    }
    let mut df = 1.0 / (8.0 * span);
    let f_lo = 2.5_f64; // 150 RPM
    let f_hi = 200.0_f64; // 12,000 RPM

    let mut candidates: Vec<(f64, f64)> = Vec::new();
    if let Some(p_prior) = prior_s {
        for k in [1.0_f64, 2.0, 3.0] {
            let centre = k / p_prior;
            let (f0, _) = best_freq_in(&t, (centre * 0.95).max(f_lo), (centre * 1.05).min(f_hi), df);
            candidates.push(refine_freq(&t, f0, df));
        }
    } else {
        if (f_hi - f_lo) / df > 120_000.0 {
            df = (f_hi - f_lo) / 120_000.0;
        }
        let (f_peak, _) = best_freq_in(&t, f_lo, f_hi, df);
        let (f_best, c_best) = refine_freq(&t, f_peak, df);
        candidates.push((f_best, c_best));
        let max_k = ((f_best / f_lo).floor() as usize).min(64);
        for k in 2..=max_k {
            let fk = f_best / (k as f64);
            if fk < f_lo {
                break;
            }
            candidates.push(refine_freq(&t, fk, df));
        }
    }

    let c_max = candidates
        .iter()
        .map(|&(_, c)| c)
        .fold(0.0_f64, f64::max);
    let f = candidates
        .iter()
        .filter(|&&(_, c)| c >= HARMONIC_ACCEPT * c_max)
        .map(|&(freq, _)| freq)
        .fold(f64::INFINITY, f64::min);
    if !f.is_finite() || f <= 0.0 {
        return None;
    }
    let coh = rayleigh_coherence(&t, f);
    let mut period = 1.0 / f;

    let n = t.len();
    let mut keep: Vec<usize> = (0..n).collect();
    let mut t0 = 0.0_f64;
    let mut last_res = vec![0.0_f64; n];

    for _ in 0..3 {
        let mut ns = Vec::with_capacity(keep.len());
        let mut sum_n = 0.0_f64;
        let mut sum_t = 0.0_f64;
        for &i in &keep {
            let k = ((t[i] - t0) / period).round();
            ns.push(k);
            sum_n += k;
            sum_t += t[i];
        }
        let cnt = keep.len() as f64;
        let n_mean = sum_n / cnt;
        let t_mean = sum_t / cnt;
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (idx, &i) in keep.iter().enumerate() {
            let dn = ns[idx] - n_mean;
            sxx += dn * dn;
            sxy += dn * (t[i] - t_mean);
        }
        if sxx > 0.0 {
            period = sxy / sxx;
        }
        t0 = t_mean - period * n_mean;

        for i in 0..n {
            let k = ((t[i] - t0) / period).round();
            last_res[i] = t[i] - t0 - k * period;
        }
        let kept_res: Vec<f64> = keep.iter().map(|&i| last_res[i]).collect();
        let med = median(&kept_res);
        let abs_dev: Vec<f64> = kept_res.iter().map(|&r| (r - med).abs()).collect();
        let mad = median(&abs_dev) * 1.4826;
        let limit = (5.0 * mad).max(20e-6);
        let next_keep: Vec<usize> = (0..n).filter(|&i| (last_res[i] - med).abs() <= limit).collect();
        if next_keep.len() < 4 {
            break;
        }
        keep = next_keep;
    }

    let mut is_kept = vec![false; n];
    for &i in &keep {
        is_kept[i] = true;
    }
    let residuals_s: Vec<Option<f64>> = (0..n)
        .map(|i| if is_kept[i] { Some(last_res[i]) } else { None })
        .collect();
    let used_vals: Vec<f64> = residuals_s.iter().filter_map(|&x| x).collect();
    let mean_r = used_vals.iter().sum::<f64>() / (used_vals.len().max(1) as f64);
    let var_r = used_vals
        .iter()
        .map(|&r| (r - mean_r) * (r - mean_r))
        .sum::<f64>()
        / (used_vals.len().max(1) as f64);

    Some(PeriodFit {
        period_s: period,
        coherence: coh,
        base_ns,
        t0_s: t0,
        residual_std_s: var_r.sqrt(),
        used: used_vals.len(),
        total: n,
        times_s: t,
        residuals_s,
    })
}

fn circular_stats(angles: &[f64]) -> (f64, f64, f64) {
    if angles.is_empty() {
        return (0.0, 0.0, f64::INFINITY);
    }
    let n = angles.len() as f64;
    let cs = angles.iter().map(|a| a.cos()).sum::<f64>() / n;
    let sn = angles.iter().map(|a| a.sin()).sum::<f64>() / n;
    let r = cs.hypot(sn).clamp(0.0, 1.0);
    let mean = wrap_2pi(sn.atan2(cs));
    let std = if r > 1e-12 {
        (-2.0 * r.ln()).max(0.0).sqrt()
    } else {
        f64::INFINITY
    };
    (mean, r, std)
}

/// Median-centered circular mean robust to one-sided late read tails.
pub fn robust_median_mean(angles_rad: &[f64]) -> Option<CircularMean> {
    if angles_rad.is_empty() {
        return None;
    }
    let (m0, _, _) = circular_stats(angles_rad);
    let shifts: Vec<f64> = angles_rad.iter().map(|&a| wrap_pi(a - m0)).collect();
    let centre = m0 + median(&shifts);
    let devs: Vec<f64> = angles_rad.iter().map(|&a| wrap_pi(a - centre)).collect();
    let abs_devs: Vec<f64> = devs.iter().map(|d| d.abs()).collect();
    let mad = median(&abs_devs) * 1.4826;
    let limit = (4.0 * mad).max(1.5_f64.to_radians());

    let kept: Vec<f64> = angles_rad
        .iter()
        .zip(devs.iter())
        .filter(|(_, &d)| d.abs() <= limit)
        .map(|(&a, _)| a)
        .collect();
    let used_slice = if kept.len() >= 3 { &kept } else { angles_rad };
    let (mean, _, std) = circular_stats(used_slice);
    let sem = std / (used_slice.len() as f64).sqrt();
    Some(CircularMean {
        mean_rad: mean,
        std_rad: std,
        sem_rad: sem,
        used: used_slice.len(),
    })
}

/// Spindle phase of each target read relative to the reference sector,
/// interpolating reference residual phase to cancel slow spindle speed drift.
pub fn phase_offsets(fit: &PeriodFit, target_times_ns: &[u64]) -> Vec<f64> {
    let ref_pts: Vec<(f64, f64)> = fit
        .times_s
        .iter()
        .zip(fit.residuals_s.iter())
        .filter_map(|(&t, &r)| r.map(|rv| (t, rv)))
        .collect();
    if ref_pts.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(target_times_ns.len());
    for &tn in target_times_ns {
        let t = (tn as f64 - fit.base_ns as f64) * 1e-9;
        let frac = ((t - fit.t0_s) / fit.period_s).rem_euclid(1.0);
        let mut j = 0usize;
        while j < ref_pts.len() && ref_pts[j].0 < t {
            j += 1;
        }
        let ref_res = if j == 0 {
            ref_pts[0].1
        } else if j >= ref_pts.len() {
            ref_pts[ref_pts.len() - 1].1
        } else {
            let (ta, ra) = ref_pts[j - 1];
            let (tb, rb) = ref_pts[j];
            let span = (tb - ta).max(1e-12);
            ra + (rb - ra) * (t - ta) / span
        };
        out.push(wrap_2pi(TWO_PI * (frac - ref_res / fit.period_s)));
    }
    out
}

fn set_progress(progress: &Arc<Mutex<CalibrationProgress>>, frac: f32, stage: String) {
    if let Ok(mut g) = progress.lock() {
        g.fraction = frac.clamp(0.0, 1.0);
        g.stage = stage;
    }
}

fn detect_evict_needed<T: OpticalTransport>(
    dev: &mut T,
    ref_lba: u32,
) -> Result<bool, String> {
    let t1 = dev.read_sector_timed(ref_lba, true)?;
    let t2 = dev.read_sector_timed(ref_lba, true)?;
    let dt_ms = t2.saturating_sub(t1) as f64 * 1e-6;
    Ok(dt_ms < 2.5)
}

fn pick_evict_lba(lba_a: u32, lba_b: u32, max_lba: u32) -> u32 {
    let candidates = [
        max_lba / 2,
        max_lba / 4,
        (max_lba * 3) / 4,
        16_384.min(max_lba),
    ];
    let mut best = candidates[0];
    let mut best_dist = 0u32;
    for &c in &candidates {
        let d = c.abs_diff(lba_a).min(c.abs_diff(lba_b));
        if d > best_dist {
            best_dist = d;
            best = c;
        }
    }
    best
}

fn settle_spindle<T: OpticalTransport>(
    dev: &mut T,
    ref_lba: u32,
    evict_lba: Option<u32>,
    cancel: &Arc<AtomicBool>,
) -> Result<PeriodFit, String> {
    let mut prev_period: Option<f64> = None;
    let mut last_fit: Option<PeriodFit> = None;
    for _attempt in 0..8 {
        if cancel.load(Ordering::Relaxed) {
            return Err("Калибровка отменена пользователем.".to_string());
        }
        let mut times = Vec::with_capacity(20);
        for _ in 0..20 {
            if let Some(ev) = evict_lba {
                let _ = dev.read_sector_timed(ev, true);
            }
            let t = dev.read_sector_timed(ref_lba, true)?;
            times.push(t);
        }
        if let Some(fit) = estimate_period(&times, prev_period) {
            let stable = match prev_period {
                Some(pp) => ((fit.period_s - pp).abs() / pp) < PERIOD_TOL,
                None => false,
            };
            prev_period = Some(fit.period_s);
            let ok = fit.coherence >= SETTLE_COHERENCE && stable;
            last_fit = Some(fit);
            if ok {
                break;
            }
        }
    }
    last_fit.ok_or_else(|| {
        "Не удалось измерить стабильный период вращения шпинделя. Убедитесь, что в приводе вставлен записанный DVD.".to_string()
    })
}

fn measure_rung<T: OpticalTransport>(
    dev: &mut T,
    ref_lba: u32,
    target_lba: u32,
    max_lba: u32,
    use_evict: bool,
    prior_period: f64,
    pairs: usize,
) -> Result<(CircularMean, PeriodFit), String> {
    let evict = if use_evict {
        Some(pick_evict_lba(ref_lba, target_lba, max_lba))
    } else {
        None
    };

    let mut ref_times = Vec::with_capacity(pairs + 1);
    let mut tgt_times = Vec::with_capacity(pairs);

    for _ in 0..pairs {
        if let Some(ev) = evict {
            let _ = dev.read_sector_timed(ev, true);
        }
        ref_times.push(dev.read_sector_timed(ref_lba, true)?);
        if let Some(ev) = evict {
            let _ = dev.read_sector_timed(ev, true);
        }
        tgt_times.push(dev.read_sector_timed(target_lba, true)?);
    }
    if let Some(ev) = evict {
        let _ = dev.read_sector_timed(ev, true);
    }
    ref_times.push(dev.read_sector_timed(ref_lba, true)?);

    let fit = estimate_period(&ref_times, Some(prior_period))
        .ok_or_else(|| format!("Сбой оценки периода на LBA {target_lba}"))?;
    let phases = phase_offsets(&fit, &tgt_times);
    let stats = robust_median_mean(&phases)
        .ok_or_else(|| format!("Сбой оценки фазы на LBA {target_lba}"))?;
    Ok((stats, fit))
}

#[derive(Clone, Copy)]
struct RungSample {
    bit_n: f64,
    wrapped_phase: f64,
    sigma_rad: f64,
}

fn refit_uv_and_cov(
    samples: &[RungSample],
    u0: f64,
    v0: f64,
    bit_len_mm: f64,
    mut model: SpiralModel,
    mut c_rad: f64,
) -> (SpiralModel, f64, [[f64; 3]; 3], Vec<(f64, f64)>) {
    let prior_inv = [
        1.0 / (0.02 * u0).powi(2),
        1.0 / (0.02 * v0).powi(2),
        1.0 / (10.0_f64).powi(2),
    ];

    let mut cov = [
        [(0.02 * u0).powi(2), 0.0, 0.0],
        [0.0, (0.02 * v0).powi(2), 0.0],
        [0.0, 0.0, 100.0],
    ];

    for _iter in 0..12 {
        let mut h = [[0.0_f64; 3]; 3];
        let mut g = [0.0_f64; 3];
        h[0][0] = prior_inv[0];
        h[1][1] = prior_inv[1];
        h[2][2] = prior_inv[2];
        g[0] = -prior_inv[0] * (model.u - u0);
        g[1] = -prior_inv[1] * (model.v - v0);
        g[2] = -prior_inv[2] * c_rad;

        for s in samples {
            let pred = model.theta_at_bit(s.bit_n) + c_rad;
            let res = wrap_pi(pred - s.wrapped_phase);
            let (du, dv) = model.dtheta_du_dv(s.bit_n);
            let j = [du, dv, 1.0];
            let w = 1.0 / (s.sigma_rad.max(0.005).powi(2));
            for a in 0..3 {
                g[a] -= w * j[a] * res;
                for b in 0..3 {
                    h[a][b] += w * j[a] * j[b];
                }
            }
        }

        let mat: Vec<Vec<f64>> = h.iter().map(|r| r.to_vec()).collect();
        let step = match solve_linear_system(&mat, &g) {
            Some(v) => v,
            None => break,
        };
        model.u = (model.u + step[0]).clamp(0.85 * u0, 1.15 * u0);
        model.v = (model.v + step[1]).clamp(0.85 * v0, 1.15 * v0);
        c_rad += step[2];

        if let Some(inv) = invert_3x3(&h) {
            cov = inv;
        }
        if step[0].abs() < 1e-6 * u0 && step[1].abs() < 1e-6 * v0 && step[2].abs() < 1e-6 {
            break;
        }
    }

    let residuals: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| {
            let pred = model.theta_at_bit(s.bit_n) + c_rad;
            (s.bit_n, -wrap_pi(pred - s.wrapped_phase))
        })
        .collect();

    (
        SpiralModel {
            u: model.u,
            v: model.v,
            bit_len_mm,
        },
        c_rad,
        cov,
        residuals,
    )
}

fn pred_sigma_deg(model: &SpiralModel, cov: &[[f64; 3]; 3], bit_n: f64) -> f64 {
    let (du, dv) = model.dtheta_du_dv(bit_n);
    let j = [du, dv, 1.0];
    let mut var = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            var += j[a] * cov[a][b] * j[b];
        }
    }
    var.max(0.0).sqrt().to_degrees()
}

/// Runs the full 22-rung covariance-guided CAV geometric ladder on `transport`.
pub fn run_cav_ladder<T: OpticalTransport>(
    dev: &mut T,
    fallback_sectors: usize,
    progress: &Arc<Mutex<CalibrationProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<CalibrationResult, String> {
    set_progress(
        progress,
        0.02,
        format!("Подключение к приводу {}...", dev.drive_label()),
    );
    let drive_model = dev
        .inquiry()
        .unwrap_or_else(|_| format!("Optical Drive {}", dev.drive_label()));
    let total_sectors = match dev.read_capacity() {
        Ok(s) if s >= 100_000 => s,
        _ => fallback_sectors.max(200_000),
    };
    let max_usable_lba = (total_sectors.saturating_sub(256)) as u32;
    let ref_lba: u32 = 32.min(max_usable_lba / 100);

    dev.set_max_read_speed();
    set_progress(
        progress,
        0.06,
        format!("{drive_model}: проверка кэша и стабилизация шпинделя..."),
    );

    let use_evict = detect_evict_needed(dev, ref_lba)?;
    let evict_for_settle = if use_evict {
        Some(pick_evict_lba(ref_lba, ref_lba, max_usable_lba))
    } else {
        None
    };

    let settle_fit = settle_spindle(dev, ref_lba, evict_for_settle, cancel)?;
    let mut cur_period = settle_fit.period_s;

    set_progress(
        progress,
        0.12,
        format!(
            "{drive_model}: проверка режима CAV ({:.0} об/мин)...",
            settle_fit.rpm()
        ),
    );
    let outer_check_lba = ((max_usable_lba as f64) * 0.80) as u32;
    let mut outer_times = Vec::with_capacity(14);
    for _ in 0..14 {
        if cancel.load(Ordering::Relaxed) {
            return Err("Калибровка отменена пользователем.".to_string());
        }
        if use_evict {
            let _ = dev.read_sector_timed(ref_lba, true);
        }
        outer_times.push(dev.read_sector_timed(outer_check_lba, true)?);
    }
    if let Some(outer_fit) = estimate_period(&outer_times, None) {
        let rel_diff = (outer_fit.period_s - cur_period).abs() / cur_period.max(1e-9);
        if rel_diff > 0.035 {
            return Err(format!(
                "Привод {} читает этот диск в режиме CLV (обороты меняются на {:.1}% от центра к краю). \
                 SCSI-лестница требует режим CAV — откройте «Студию калибровки» и используйте 1-клик калибровку по фото.",
                drive_model,
                rel_diff * 100.0
            ));
        }
    }

    let init_model = SpiralModel::from_radii(24.0, 58.0, total_sectors, DEFAULT_DVD_BIT_LEN_NM);
    let u0 = init_model.u;
    let v0 = init_model.v;
    let b_mm = init_model.bit_len_mm;

    let ref_bit = (ref_lba as f64) * DVD_SECTOR_BITS;
    let mut model = init_model;
    let mut c_rad = -model.theta_at_bit(ref_bit);
    let mut samples = vec![RungSample {
        bit_n: ref_bit,
        wrapped_phase: 0.0,
        sigma_rad: 0.3_f64.to_radians(),
    }];
    let (_, _, mut cov, _) = refit_uv_and_cov(&samples, u0, v0, b_mm, model, c_rad);

    let bits_per_inner_turn = TWO_PI * model.s_at_bit(ref_bit);
    let rung1_lba = (ref_lba as f64 + (1.5 * bits_per_inner_turn) / DVD_SECTOR_BITS)
        .round()
        .clamp((ref_lba + 2) as f64, max_usable_lba as f64) as u32;
    let rung2_lba = (ref_lba as f64 + (4.0 * bits_per_inner_turn) / DVD_SECTOR_BITS)
        .round()
        .clamp((rung1_lba + 2) as f64, max_usable_lba as f64) as u32;

    let mut measured_lbas: Vec<u32> = vec![ref_lba];
    let mut last_lba = ref_lba;

    for rung_idx in 1..MAX_RUNGS {
        if cancel.load(Ordering::Relaxed) {
            return Err("Калибровка отменена пользователем.".to_string());
        }
        let target_lba = if rung_idx == 1 {
            rung1_lba
        } else if rung_idx == 2 {
            rung2_lba
        } else {
            let best_lba;
            let mut lo = (last_lba + 1).min(max_usable_lba);
            let mut hi = max_usable_lba;
            if pred_sigma_deg(&model, &cov, (hi as f64) * DVD_SECTOR_BITS) <= SAFE_PRED_DEG {
                best_lba = hi;
            } else {
                while lo + 16 < hi {
                    let mid = lo + (hi - lo) / 2;
                    let sig = pred_sigma_deg(&model, &cov, (mid as f64) * DVD_SECTOR_BITS);
                    if sig <= SAFE_PRED_DEG {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                best_lba = lo.max((last_lba + 8).min(max_usable_lba));
            }
            best_lba
        };

        if measured_lbas.contains(&target_lba) {
            break;
        }

        let frac = 0.15 + 0.78 * (rung_idx as f32 / MAX_RUNGS as f32);
        let pct_disc = 100.0 * (target_lba as f64) / (max_usable_lba.max(1) as f64);
        set_progress(
            progress,
            frac,
            format!(
                "{drive_model}: ступень {rung_idx}/{MAX_RUNGS} (LBA {target_lba}, {pct_disc:.0}% диска)..."
            ),
        );

        let (stats, fit) = match measure_rung(
            dev,
            ref_lba,
            target_lba,
            max_usable_lba,
            use_evict,
            cur_period,
            16,
        ) {
            Ok(v) => v,
            Err(_) => {
                if target_lba > max_usable_lba * 8 / 10 && samples.len() >= 8 {
                    break;
                }
                return Err(format!("Ошибка чтения сектора LBA {target_lba} на приводе {drive_model}"));
            }
        };
        cur_period = fit.period_s;

        samples.push(RungSample {
            bit_n: (target_lba as f64) * DVD_SECTOR_BITS,
            wrapped_phase: stats.mean_rad,
            sigma_rad: stats.sem_rad.clamp(0.15_f64.to_radians(), 10.0_f64.to_radians()),
        });
        measured_lbas.push(target_lba);
        last_lba = target_lba;

        let (new_model, new_c, new_cov, _) =
            refit_uv_and_cov(&samples, u0, v0, b_mm, model, c_rad);
        model = new_model;
        c_rad = new_c;
        cov = new_cov;

        if target_lba >= max_usable_lba - 64 && samples.len() >= 10 {
            break;
        }
    }

    set_progress(
        progress,
        0.95,
        format!("{drive_model}: вычисление точных параметров спирали..."),
    );

    let (final_model, _final_c, _final_cov, residuals) =
        refit_uv_and_cov(&samples, u0, v0, b_mm, model, c_rad);

    let fitted = fit_preset_from_uv(
        final_model,
        total_sectors,
        DEFAULT_DVD_BIT_LEN_NM,
        &residuals,
    );

    set_progress(progress, 1.0, "Автокалибровка по приводу завершена!".to_string());

    Ok(CalibrationResult {
        drive_model,
        rpm: 60.0 / cur_period.max(1e-9),
        steps_used: samples.len(),
        total_sectors,
        inner_radius_mm: fitted.inner_radius_mm,
        outer_radius_mm: fitted.outer_radius_mm,
        pitch_um: fitted.pitch_um,
        pitch_linear: fitted.pitch_linear,
        pitch_quadratic: fitted.pitch_quadratic,
        pitch_cubic: fitted.pitch_cubic,
        residual_rms_deg: fitted.residual_rms_deg,
        phase_corr_knots: fitted.phase_corr_knots,
    })
}
