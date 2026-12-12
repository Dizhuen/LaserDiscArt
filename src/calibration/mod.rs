pub mod scsi;
pub mod solver;

use crate::models::{CalibrationProgress, CalibrationResult};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub fn detect_optical_drives() -> Vec<String> {
    scsi::platform::list_optical_drives()
}

pub fn calibration_config_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("laserdiscart_calibration.cfg")))
        .unwrap_or_else(|| PathBuf::from("laserdiscart_calibration.cfg"))
}

pub fn save_calibration_file(res: &CalibrationResult) -> Result<PathBuf, String> {
    let path = calibration_config_path();
    let text = format!(
        "drive_model={}\nrpm={:.2}\nsteps_used={}\ninner_radius_mm={:.6}\nouter_radius_mm={:.6}\npitch_um={:.6}\npitch_linear={:.8}\npitch_quadratic={:.8}\nresidual_rms_deg={:.4}\n",
        res.drive_model,
        res.rpm,
        res.steps_used,
        res.inner_radius_mm,
        res.outer_radius_mm,
        res.pitch_um,
        res.pitch_linear,
        res.pitch_quadratic,
        res.residual_rms_deg
    );
    std::fs::write(&path, text).map_err(|e| format!("Не удалось сохранить калибровку: {e}"))?;
    Ok(path)
}

pub fn load_saved_calibration() -> Option<CalibrationResult> {
    let text = std::fs::read_to_string(calibration_config_path()).ok()?;
    let mut map = std::collections::HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    let res = CalibrationResult {
        drive_model: map.get("drive_model")?.clone(),
        rpm: map.get("rpm")?.parse().ok()?,
        steps_used: map.get("steps_used")?.parse().ok()?,
        inner_radius_mm: map.get("inner_radius_mm")?.parse().ok()?,
        outer_radius_mm: map.get("outer_radius_mm")?.parse().ok()?,
        pitch_um: map.get("pitch_um")?.parse().ok()?,
        pitch_linear: map.get("pitch_linear")?.parse().ok()?,
        pitch_quadratic: map.get("pitch_quadratic")?.parse().ok()?,
        residual_rms_deg: map.get("residual_rms_deg")?.parse().ok()?,
    };
    if !(21.5..=26.5).contains(&res.inner_radius_mm)
        || !(50.0..=59.5).contains(&res.outer_radius_mm)
        || res.residual_rms_deg > 25.0
    {
        return None;
    }
    Some(res)
}

#[cfg(windows)]
fn set_stage(p: &Arc<Mutex<CalibrationProgress>>, frac: f32, msg: impl Into<String>) {
    if let Ok(mut g) = p.lock() {
        g.fraction = frac;
        g.stage = msg.into();
    }
}

#[cfg(windows)]
fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

#[cfg(not(windows))]
pub fn run_auto_calibration(
    _drive_letter: &str,
    _fallback_sectors: usize,
    _progress: &Arc<Mutex<CalibrationProgress>>,
    _cancel: &Arc<AtomicBool>,
) -> Result<CalibrationResult, String> {
    Err("Автокалибровка по SCSI-таймингу привода доступна только в Windows.".to_string())
}

#[cfg(windows)]
pub fn run_auto_calibration(
    drive_letter: &str,
    fallback_sectors: usize,
    progress: &Arc<Mutex<CalibrationProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<CalibrationResult, String> {
    use scsi::platform::OpticalDrive;
    use solver::{
        refine_pitch_drift, solve_local_zone_observations, M_BITS, NOMINAL_B_MM,
    };

    set_stage(progress, 0.02, format!("Открытие привода {drive_letter}..."));
    let mut drv = OpticalDrive::open(drive_letter)?;
    let model = drv.inquiry_model();
    let total_sectors = match drv.read_capacity() {
        Ok(c) if c > 200_000 => c,
        _ => fallback_sectors.max(2_295_104),
    };

    drv.set_cd_speed(0xFFFF);

    set_stage(progress, 0.05, "Поиск записанной области на диске...");
    let mut max_readable = 0usize;
    for pct in [98usize, 92, 85, 75, 65, 55, 45, 35, 25, 15, 10] {
        let probe = (((total_sectors * pct) / 100) / 16) * 16;
        if probe >= 160_000 && drv.read12_fua(probe, 1).is_ok() {
            max_readable = probe;
            break;
        }
    }
    if max_readable < 160_000 {
        return Err("На диске недостаточно записанных данных для калибровки. Запишите любой образ (минимум 15% охвата) в ImgBurn и повторите.".to_string());
    }

    let n_ref = 80_000usize;
    if drv.read12_fua(n_ref, 1).is_err() {
        return Err("Не удалось прочитать опорный сектор LBA 80000. Убедитесь, что диск записан и читается.".to_string());
    }

    let measure_true_period = |drv: &mut OpticalDrive, lba: usize, cancel: &Arc<AtomicBool>| -> Result<f64, String> {
        let mut prev_med = 0.0f64;
        for attempt in 0..8 {
            if cancel.load(Ordering::Relaxed) {
                return Err("Калибровка отменена.".to_string());
            }
            let mut ts = Vec::with_capacity(12);
            for _ in 0..12 {
                ts.push(drv.read12_fua(lba, 1)?);
            }
            let mut dts: Vec<f64> = ts
                .windows(2)
                .map(|w| w[1].duration_since(w[0]).as_secs_f64())
                .collect();
            let med = median_f64(&mut dts);
            if med < 0.004 {
                return Err("Привод вернул данные из кэша (FUA не сработал, dt < 4 мс).".to_string());
            }
            if attempt > 0 && ((med - prev_med).abs() / med) < 0.005 {
                break;
            }
            prev_med = med;
        }

        let mut ts = Vec::with_capacity(22);
        for _ in 0..22 {
            ts.push(drv.read12_fua(lba, 1)?);
        }
        let mut dts: Vec<f64> = ts
            .windows(2)
            .map(|w| w[1].duration_since(w[0]).as_secs_f64())
            .collect();
        let med = median_f64(&mut dts);
        let t0 = ts[0];
        let (mut sum_k, mut sum_kk, mut sum_kt, mut sum_t, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut k_acc = 0.0;
        for w in ts.windows(2) {
            let dt = w[1].duration_since(w[0]).as_secs_f64();
            let dk = (dt / med).round().max(1.0);
            if (dt / dk - med).abs() / med > 0.12 {
                continue;
            }
            k_acc += dk;
            let t = w[1].duration_since(t0).as_secs_f64();
            sum_k += k_acc;
            sum_kk += k_acc * k_acc;
            sum_kt += k_acc * t;
            sum_t += t;
            cnt += 1.0;
        }
        let denom = cnt * sum_kk - sum_k * sum_k;
        let t_same = if denom.abs() < 1e-12 {
            med
        } else {
            (cnt * sum_kt - sum_k * sum_t) / denom
        };

        let mut alt_spans = Vec::new();
        for offset in [12usize, 18usize] {
            if lba + offset >= max_readable {
                continue;
            }
            for _ in 0..6 {
                if let (Ok(ta), Ok(_), Ok(tc)) = (
                    drv.read12_fua(lba, 1),
                    drv.read12_fua(lba + offset, 1),
                    drv.read12_fua(lba, 1),
                ) {
                    let sp = tc.duration_since(ta).as_secs_f64();
                    if sp > 0.005 {
                        alt_spans.push(sp);
                    }
                }
            }
        }

        if alt_spans.len() >= 4 {
            for d in [1.0f64, 2.0, 3.0] {
                let t_cand = t_same / d;
                if t_cand < 0.007 {
                    break;
                }
                let mut ok_cnt = 0usize;
                for &sp in &alt_spans {
                    let frac = (sp / t_cand).rem_euclid(1.0);
                    let dist_int = frac.min(1.0 - frac);
                    if dist_int < 0.12 {
                        ok_cnt += 1;
                    }
                }
                if ok_cnt * 10 >= alt_spans.len() * 7 {
                    return Ok(t_cand);
                }
            }
        }

        Ok(t_same)
    };

    let measure_rel_phase = |drv: &mut OpticalDrive, ref_lba: usize, target_lba: usize, period_s: f64, reps: usize| -> Option<f64> {
        let mut sum_sin = 0.0;
        let mut sum_cos = 0.0;
        let mut good = 0usize;
        for _ in 0..reps {
            let Ok(ta) = drv.read12_fua(ref_lba, 1) else { continue; };
            let Ok(tb) = drv.read12_fua(target_lba, 1) else { continue; };
            let Ok(tc) = drv.read12_fua(ref_lba, 1) else { continue; };
            let span = tc.duration_since(ta).as_secs_f64();
            let revs = (span / period_s).round().max(1.0);
            let drift = (span - revs * period_s).abs() / period_s;
            let allowed_drift = (0.09 + 0.015 * revs).min(0.24);
            if drift > allowed_drift {
                continue;
            }
            let t_loc = span / revs;
            let dt = tb.duration_since(ta).as_secs_f64();
            let phi = 2.0 * std::f64::consts::PI * ((dt / t_loc).rem_euclid(1.0));
            sum_sin += phi.sin();
            sum_cos += phi.cos();
            good += 1;
        }
        if good < 3 {
            return None;
        }
        let r_conc = (sum_sin * sum_sin + sum_cos * sum_cos).sqrt() / (good as f64);
        if r_conc < 0.60 {
            return None;
        }
        Some(sum_sin.atan2(sum_cos).rem_euclid(2.0 * std::f64::consts::PI))
    };

    let num_zones = 11usize;
    let span_lba = max_readable.saturating_sub(n_ref + 6500);
    let local_deltas = [32usize, 80, 176, 368, 752, 1520, 3056, 6128];
    let total_ops = num_zones * local_deltas.len();
    let mut op_idx = 0usize;

    let mut raw_obs: Vec<(usize, usize, f64)> = Vec::with_capacity(total_ops);
    let mut zone_periods: Vec<f64> = Vec::with_capacity(num_zones);

    for z in 0..num_zones {
        if cancel.load(Ordering::Relaxed) {
            return Err("Калибровка отменена.".to_string());
        }
        let z_lba = (((n_ref + (span_lba * z) / (num_zones - 1).max(1)) / 16) * 16)
            .min(max_readable.saturating_sub(6500));
        set_stage(
            progress,
            0.08 + 0.84 * (op_idx as f32 / total_ops as f32),
            format!("Зона {}/{}: измерение периода вращения (LBA {})...", z + 1, num_zones, z_lba),
        );
        let Ok(z_period) = measure_true_period(&mut drv, z_lba, cancel) else {
            op_idx += local_deltas.len();
            continue;
        };
        zone_periods.push(z_period);
        let z_rpm = 60.0 / z_period;

        for &dn in &local_deltas {
            if cancel.load(Ordering::Relaxed) {
                return Err("Калибровка отменена.".to_string());
            }
            op_idx += 1;
            let frac = 0.08 + 0.84 * (op_idx as f32 / total_ops as f32);
            set_stage(
                progress,
                frac,
                format!(
                    "Зона {}/{} ({:.0} об/мин) • dN={} • собрано {} точек...",
                    z + 1,
                    num_zones,
                    z_rpm,
                    dn,
                    raw_obs.len()
                ),
            );
            let target = z_lba + dn;
            if let Some(phi) = measure_rel_phase(&mut drv, z_lba, target, z_period, 12) {
                raw_obs.push((z_lba, target, phi));
            } else if target + 16 < max_readable {
                if let Some(phi2) = measure_rel_phase(&mut drv, z_lba, target + 16, z_period, 12) {
                    raw_obs.push((z_lba, target + 16, phi2));
                }
            }
        }
    }

    set_stage(progress, 0.94, "Многомасштабная развёртка фазы и Huber IRLS...");
    let (u, v, inlier_pairs, inliers) = solve_local_zone_observations(&raw_obs)?;

    let r_in_base = u * NOMINAL_B_MM;
    let pitch_mm = v * NOMINAL_B_MM;
    let total_len_mm = (total_sectors as f64) * M_BITS * NOMINAL_B_MM;
    let r_out_base =
        (r_in_base * r_in_base + (pitch_mm * total_len_mm) / std::f64::consts::PI).sqrt();
    let (r_in, r_out, p1, p2, rms_deg) =
        refine_pitch_drift(&inlier_pairs, total_sectors, r_in_base, r_out_base, false);

    let avg_rpm = if zone_periods.is_empty() {
        0.0
    } else {
        let mut p_copy = zone_periods.clone();
        60.0 / median_f64(&mut p_copy)
    };

    let speed_mode = if zone_periods.len() >= 2 {
        let p_first = zone_periods[0];
        let p_last = *zone_periods.last().unwrap_or(&p_first);
        if (p_last - p_first).abs() / p_first <= 0.03 {
            "CAV • Зональный IRLS"
        } else {
            "CLV/P-CAV • Зональный IRLS"
        }
    } else {
        "Зональный IRLS"
    };

    if !(21.5..=26.5).contains(&r_in) || !(50.0..=59.5).contains(&r_out) || rms_deg > 25.0 {
        return Err(format!(
            "Калибровка дала физически некорректный результат (r_in={r_in:.3} мм, r_out={r_out:.3} мм, RMS={rms_deg:.1}°, точек={inliers}). Повторите калибровку."
        ));
    }

    Ok(CalibrationResult {
        drive_model: format!("{model} [{speed_mode}]"),
        rpm: avg_rpm,
        steps_used: inliers,
        inner_radius_mm: r_in,
        outer_radius_mm: r_out,
        pitch_um: pitch_mm * 1000.0,
        pitch_linear: p1,
        pitch_quadratic: p2,
        residual_rms_deg: rms_deg,
    })
}
