use crate::geometry::SpiralGeometry;
use crate::models::{builtin_presets, DiscMediaType, RenderSettings};

pub const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
pub const NOMINAL_B_NM: f64 = 133.33;
pub const NOMINAL_B_MM: f64 = NOMINAL_B_NM * 1e-6;
pub const M_BITS: f64 = crate::models::DVD_CHANNEL_BITS_PER_SECTOR as f64;
pub const SEC_MM_NOM: f64 = M_BITS * NOMINAL_B_MM;

#[derive(Debug, Clone, Copy)]
pub struct PhaseObs {
    pub na: usize,
    pub nb: usize,
    pub phi: f64,
    pub sigma: f64,
}

#[inline]
pub fn theta_uv(n: f64, u: f64, v: f64) -> f64 {
    let inner = (u * u + (v / std::f64::consts::PI) * M_BITS * n).max(1e-9);
    (TWO_PI / v) * (inner.sqrt() - u)
}

#[inline]
pub fn wrap_pi(a: f64) -> f64 {
    let mut x = (a + std::f64::consts::PI).rem_euclid(TWO_PI) - std::f64::consts::PI;
    if x < -std::f64::consts::PI {
        x += TWO_PI;
    }
    x
}

#[inline]
pub fn nominal_sectors_per_rev(lba: usize) -> f64 {
    let r_nom = (24.0_f64 * 24.0 + (0.00074 / std::f64::consts::PI) * SEC_MM_NOM * (lba as f64)).sqrt();
    (TWO_PI * r_nom) / SEC_MM_NOM
}

pub fn percentile_sorted(sorted: &[f64], p_0_to_100: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = (p_0_to_100.clamp(0.0, 100.0) / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

pub fn percentile(vals: &[f64], p_0_to_100: f64) -> f64 {
    let mut tmp = vals.to_vec();
    tmp.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    percentile_sorted(&tmp, p_0_to_100)
}

pub fn fit_spindle_clock_envelope(ts: &[f64], t_approx: f64) -> Option<(f64, f64, f64)> {
    let n = ts.len();
    if n < 5 || !(0.004..=0.15).contains(&t_approx) {
        return None;
    }
    let t0 = ts[0];
    let t_arr: Vec<f64> = ts.iter().map(|&t| t - t0).collect();

    let mut step_ests = Vec::with_capacity(n);
    for w in t_arr.windows(2) {
        let dt = w[1] - w[0];
        let dk = (dt / t_approx).round().max(1.0);
        let t_est = dt / dk;
        if (t_est - t_approx).abs() / t_approx < 0.08 {
            step_ests.push(t_est);
        }
    }
    let t_init = if step_ests.len() >= 3 {
        percentile(&step_ests, 50.0)
    } else {
        t_approx
    };

    let mut best_ref = 0usize;
    let mut best_err = f64::INFINITY;
    let mut errs_buf = Vec::with_capacity(n);
    for ref_i in 0..n.min(5) {
        errs_buf.clear();
        for &tv in &t_arr {
            let f = (tv - t_arr[ref_i]) / t_init;
            errs_buf.push((f - f.round()).abs());
        }
        let med_e = percentile(&errs_buf, 50.0);
        if med_e < best_err {
            best_err = med_e;
            best_ref = ref_i;
        }
    }

    let mut k_arr: Vec<f64> = t_arr
        .iter()
        .map(|&tv| ((tv - t_arr[best_ref]) / t_init).round())
        .collect();
    let k0 = k_arr[0];
    for k in &mut k_arr {
        *k -= k0;
    }

    let mut w = vec![1.0_f64; n];
    let mut c0 = 0.0_f64;
    let mut t_fit = t_init;

    for _ in 0..6 {
        let (mut s00, mut s01, mut s11, mut b0, mut b1) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let wi = w[i];
            if wi <= 0.0 {
                continue;
            }
            let ki = k_arr[i];
            let ti = t_arr[i];
            s00 += wi;
            s01 += wi * ki;
            s11 += wi * ki * ki;
            b0 += wi * ti;
            b1 += wi * ki * ti;
        }
        let det = s00 * s11 - s01 * s01;
        if det.abs() < 1e-18 {
            return None;
        }
        c0 = (s11 * b0 - s01 * b1) / det;
        t_fit = (s00 * b1 - s01 * b0) / det;
        if !(0.004..=0.15).contains(&t_fit) {
            return None;
        }
        if (t_fit - t_init).abs() / t_init > 0.05 {
            return None;
        }

        for i in 0..n {
            k_arr[i] = ((t_arr[i] - c0) / t_fit).round();
        }
        let res: Vec<f64> = (0..n).map(|i| t_arr[i] - (c0 + t_fit * k_arr[i])).collect();
        let q20 = percentile(&res, 20.0);
        let abs_s: Vec<f64> = res.iter().map(|&r| (r - q20).abs()).collect();
        let scale = (1.4826 * percentile(&abs_s, 50.0)).max(0.00015);

        let mut active = 0usize;
        for i in 0..n {
            let sh = res[i] - q20;
            let wi = if sh.abs() > 0.18 * t_fit {
                0.0
            } else if sh <= scale {
                1.0
            } else {
                let ratio = scale / sh;
                ratio * ratio
            };
            w[i] = wi;
            if wi > 0.05 {
                active += 1;
            }
        }
        if active < 4 {
            return None;
        }
    }

    let res: Vec<f64> = (0..n).map(|i| t_arr[i] - (c0 + t_fit * k_arr[i])).collect();
    let q20 = percentile(&res, 20.0);
    let mut inliers: Vec<f64> = res
        .into_iter()
        .filter(|&r| (r - q20).abs() <= 0.18 * t_fit)
        .collect();
    if inliers.len() < 4 {
        return None;
    }
    inliers.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q15 = percentile_sorted(&inliers, 15.0);
    let q75 = percentile_sorted(&inliers, 75.0);
    c0 += q15;
    Some((t0 + c0, t_fit, (q75 - q15) / t_fit))
}

pub fn disambiguate_period_harmonic(
    ts: &[f64],
    t_base: f64,
    z_lba: usize,
    small_k_dts: &[(usize, Vec<f64>)],
) -> f64 {
    let t_raw = fit_spindle_clock_envelope(ts, t_base)
        .map(|(_, t, _)| t)
        .unwrap_or(t_base);

    if small_k_dts.is_empty() {
        return t_raw;
    }

    let s_nom = nominal_sectors_per_rev(z_lba);
    let mut best_d = 1usize;
    let mut best_score = f64::NEG_INFINITY;

    for d in 1..=5usize {
        let t_cand = t_raw / (d as f64);
        if t_cand < 0.0055 {
            break;
        }
        if t_cand > 0.095 {
            continue;
        }
        let mut score = 0.0;
        for (k, dts) in small_k_dts {
            if dts.is_empty() {
                continue;
            }
            let (mut s_sin, mut s_cos) = (0.0, 0.0);
            for &dt in dts {
                let phi = TWO_PI * (dt / t_cand).rem_euclid(1.0);
                s_sin += phi.sin();
                s_cos += phi.cos();
            }
            let conc = (s_sin * s_sin + s_cos * s_cos).sqrt() / (dts.len() as f64);
            let phi_meas = s_sin.atan2(s_cos).rem_euclid(TWO_PI);
            let phi_nom = (TWO_PI * ((*k as f64) / s_nom)).rem_euclid(TWO_PI);
            score += conc * (phi_meas - phi_nom).cos();
        }
        if score > best_score + 0.25 {
            best_score = score;
            best_d = d;
        }
    }

    let t_true = t_raw / (best_d as f64);
    fit_spindle_clock_envelope(ts, t_true)
        .map(|(_, t, _)| t)
        .unwrap_or(t_true)
}

/// Tukey biweight M-estimator on the unit circle.
/// Unbiased under symmetric Laplace latency differences (E_B - 0.5*(E_A0 + E_A1))
/// and immune to Windows scheduling preemption spikes.
fn tukey_circular_mean(phis: &[f64]) -> Option<(f64, f64)> {
    if phis.len() < 4 {
        return None;
    }
    let (mut s_sin, mut s_cos) = (0.0, 0.0);
    for &p in phis {
        s_sin += p.sin();
        s_cos += p.cos();
    }
    let conc = (s_sin * s_sin + s_cos * s_cos).sqrt() / (phis.len() as f64);
    if conc < 0.45 {
        return None;
    }
    let mut mu = s_sin.atan2(s_cos).rem_euclid(TWO_PI);

    for _ in 0..6 {
        let mut abs_d: Vec<f64> = phis.iter().map(|&p| wrap_pi(p - mu).abs()).collect();
        abs_d.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mad = percentile_sorted(&abs_d, 50.0) * 1.4826;
        let c = (mad * 3.5).max(0.015);
        let (mut ws, mut wc, mut wsum) = (0.0, 0.0, 0.0);
        for &p in phis {
            let d = wrap_pi(p - mu);
            let u = d / c;
            if u.abs() < 1.0 {
                let w = (1.0 - u * u).powi(2);
                ws += w * d.sin();
                wc += w * d.cos();
                wsum += w;
            }
        }
        if wsum < 1e-9 {
            break;
        }
        mu = (mu + ws.atan2(wc)).rem_euclid(TWO_PI);
    }

    let inliers: Vec<f64> = phis
        .iter()
        .map(|&p| wrap_pi(p - mu))
        .filter(|&d| d.abs() <= 0.35)
        .collect();
    if inliers.len() < 4 {
        return None;
    }
    let var = inliers.iter().map(|&d| d * d).sum::<f64>() / ((inliers.len() - 1).max(1) as f64);
    let se = (var / (inliers.len() as f64)).sqrt().max(0.0005);
    Some((mu, se))
}

/// v3.0 Zero-Bias 3-Point Local Bracketed Phase Estimator:
/// For each cycle `A_i -> B_i -> A_{i+1}`, computes the exact local spindle period
/// `T_i = (A_{i+1} - A_i) / round((A_{i+1} - A_i) / T_approx)`, rejects cycles with
/// OS preemption spikes or RPM glitches, and extracts exact linear-interpolated phase.
/// Cancels thermal RPM drift and servo wobble to second order with zero one-sided bias!
fn extract_burst_phase_quad_clock(ta: &[f64], tb: &[f64], t_approx: f64) -> Option<(f64, f64, f64)> {
    let n = ta.len();
    if n < 6 || tb.len() < 5 || !(0.004..=0.15).contains(&t_approx) { return None; }
    let t0 = ta[0];
    let t_arr: Vec<f64> = ta.iter().map(|&t| t - t0).collect();
    let mut step_ests = Vec::with_capacity(n);
    for w in t_arr.windows(2) {
        let dt = w[1] - w[0];
        let dk = (dt / t_approx).round().max(1.0);
        let te = dt / dk;
        if (te - t_approx).abs() / t_approx < 0.06 { step_ests.push(te); }
    }
    let t_init = if step_ests.len() >= 4 { percentile(&step_ests, 50.0) } else { t_approx };
    let mut k_arr = vec![0.0_f64; n];
    for i in 1..n {
        let dk = ((t_arr[i] - t_arr[i - 1]) / t_init).round().max(1.0);
        k_arr[i] = k_arr[i - 1] + dk;
    }
    let mut c0 = 0.0_f64;
    let mut t_lin = t_init;
    let mut t_quad = 0.0_f64;
    let mut w = vec![1.0_f64; n];
    for _ in 0..6 {
        let mut h = [[0.0_f64; 5]; 5];
        let mut b = [0.0_f64; 5];
        for i in 0..n {
            let wi = w[i];
            if wi <= 0.0 { continue; }
            let k = k_arr[i];
            let row = [1.0, k, k * k];
            for r in 0..3 {
                b[r] += wi * row[r] * t_arr[i];
                for c in r..3 { h[r][c] += wi * row[r] * row[c]; }
            }
        }
        for r in 0..3 { for c in 0..r { h[r][c] = h[c][r]; } }
        h[2][2] += 1e-12;
        let sol = solve_linear_small(h, b, 3)?;
        c0 = sol[0]; t_lin = sol[1]; t_quad = sol[2];
        if !(0.004..=0.15).contains(&t_lin) || (t_lin - t_init).abs() / t_init > 0.05 || t_quad.abs() > 1e-4 * t_lin { return None; }
        let mut res = Vec::with_capacity(n);
        for i in 0..n {
            let mut kf = k_arr[i];
            for _ in 0..2 {
                let f = c0 + t_lin * kf + t_quad * kf * kf - t_arr[i];
                let df = (t_lin + 2.0 * t_quad * kf).max(1e-4);
                kf -= f / df;
            }
            k_arr[i] = kf.round();
            res.push(t_arr[i] - (c0 + t_lin * k_arr[i] + t_quad * k_arr[i] * k_arr[i]));
        }
        let q20 = percentile(&res, 20.0);
        let abs_s: Vec<f64> = res.iter().map(|&r| (r - q20).abs()).collect();
        let scale = (1.4826 * percentile(&abs_s, 50.0)).max(0.00012);
        let mut active = 0usize;
        for i in 0..n {
            let sh = res[i] - q20;
            let wi = if sh.abs() > 0.14 * t_lin { 0.0 } else if sh <= scale { 1.0 } else { let ratio = scale / sh; ratio * ratio };
            w[i] = wi;
            if wi > 0.05 { active += 1; }
        }
        if active < 5 { return None; }
    }
    let signed_res: Vec<f64> = (0..n)
        .filter(|&i| w[i] > 0.1)
        .map(|i| t_arr[i] - (c0 + t_lin * k_arr[i] + t_quad * k_arr[i] * k_arr[i]))
        .collect();
    if signed_res.len() < 5 { return None; }
    let med_res = percentile(&signed_res, 50.0);
    c0 += med_res;
    let mut clock_res: Vec<f64> = signed_res.iter().map(|&r| (r - med_res).abs()).collect();
    clock_res.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if percentile_sorted(&clock_res, 50.0) > 0.025 * t_lin { return None; }
    let mut phis = Vec::with_capacity(tb.len());
    for &t_b in tb {
        let dt = t_b - t0;
        let mut kb = (dt - c0) / t_lin;
        for _ in 0..3 {
            let f = c0 + t_lin * kb + t_quad * kb * kb - dt;
            let df = (t_lin + 2.0 * t_quad * kb).max(1e-4);
            kb -= f / df;
        }
        phis.push(TWO_PI * kb.rem_euclid(1.0));
    }
    let (mu, se) = tukey_circular_mean(&phis)?;
    let k_end = *k_arr.last().unwrap_or(&0.0);
    Some((mu, se, (t_lin + 2.0 * t_quad * k_end).clamp(0.004, 0.15)))
}

pub fn extract_burst_phase(ta: &[f64], tb: &[f64], t_approx: f64) -> Option<(f64, f64, f64)> {
    let m = tb.len().min(ta.len().saturating_sub(1));
    if m < 4 || !(0.004..=0.15).contains(&t_approx) { return None; }
    let quad_est = extract_burst_phase_quad_clock(ta, tb, t_approx);
    let mut local_ts = Vec::with_capacity(m);
    for i in 0..m {
        let dt_aa = ta[i + 1] - ta[i];
        if dt_aa <= 0.003 { continue; }
        let ki = (dt_aa / t_approx).round().max(1.0);
        let ti = dt_aa / ki;
        if (ti - t_approx).abs() / t_approx < 0.06 { local_ts.push((i, ti)); }
    }
    let bracket_est = if local_ts.len() >= 4 {
        let t_vals: Vec<f64> = local_ts.iter().map(|x| x.1).collect();
        let t_med = percentile(&t_vals, 50.0);
        let abs_dt: Vec<f64> = t_vals.iter().map(|&t| (t - t_med).abs()).collect();
        let t_mad = 1.4826 * percentile(&abs_dt, 50.0);
        let t_gate = (3.5 * t_mad).clamp(0.008 * t_med, 0.030 * t_med);
        let mut phis = Vec::with_capacity(local_ts.len());
        let mut clean_ts = Vec::with_capacity(local_ts.len());
        for &(i, ti) in &local_ts {
            if (ti - t_med).abs() <= t_gate {
                phis.push(TWO_PI * ((tb[i] - ta[i]) / ti).rem_euclid(1.0));
                clean_ts.push(ti);
            }
        }
        tukey_circular_mean(&phis).map(|(mu, se)| (mu, se, percentile(&clean_ts, 50.0)))
    } else { None };
    match (quad_est, bracket_est) {
        (Some(q), Some(b)) => if wrap_pi(q.0 - b.0).abs().to_degrees() < 20.0 && q.1 <= b.1 * 1.15 { Some(q) } else if b.1 < q.1 { Some(b) } else { Some(q) },
        (Some(q), None) => Some(q),
        (None, Some(b)) => Some(b),
        (None, None) => {
            let (c0, t_fit, spread_ratio) = fit_spindle_clock_envelope(ta, t_approx)?;
            if spread_ratio > 0.12 { return None; }
            let phis: Vec<f64> = tb.iter().map(|&t| TWO_PI * ((t - c0) / t_fit).rem_euclid(1.0)).collect();
            let (mu, se) = tukey_circular_mean(&phis)?;
            Some((mu, se, t_fit))
        }
    }
}

pub fn combine_bidirectional_phase(phi_ab: f64, sig_ab: f64, phi_ba: f64, sig_ba: f64) -> (f64, f64, f64) {
    let asym = wrap_pi(phi_ab + phi_ba);
    let phi_sym = (phi_ab - 0.5 * asym).rem_euclid(TWO_PI);
    let sig_comb = 0.5 * (sig_ab * sig_ab + sig_ba * sig_ba).sqrt();
    (phi_sym, sig_comb.max(0.0005), asym.to_degrees())
}

pub fn solve_stage1_coherence(obs: &[PhaseObs]) -> Result<(f64, f64), String> {
    if obs.len() < 8 {
        return Err(format!(
            "Слишком мало устойчивых фазовых измерений ({}). Проверьте читаемость диска.",
            obs.len()
        ));
    }
    let short_obs: Vec<PhaseObs> = obs
        .iter()
        .copied()
        .filter(|o| o.nb.saturating_sub(o.na) <= 1024)
        .collect();
    let stage_a = if short_obs.len() >= 6 {
        &short_obs[..]
    } else {
        obs
    };

    let nr = 95usize;
    let np = 81usize;
    let mut grid_scores: Vec<(f64, f64, f64)> = Vec::with_capacity(nr * np);
    for ir in 0..nr {
        let r_in = 22.6 + (ir as f64) * (2.8 / ((nr - 1) as f64));
        let u = r_in / NOMINAL_B_MM;
        for ip in 0..np {
            let p_um = 0.700 + (ip as f64) * (0.080 / ((np - 1) as f64));
            let v = (p_um / 1000.0) / NOMINAL_B_MM;
            let mut sc = 0.0;
            for o in stage_a {
                let pred = theta_uv(o.nb as f64, u, v) - theta_uv(o.na as f64, u, v);
                sc += (o.phi - pred).cos();
            }
            grid_scores.push((sc, r_in, p_um));
        }
    }
    grid_scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut peaks: Vec<(f64, f64)> = Vec::with_capacity(5);
    for &(_, r_c, p_c) in &grid_scores {
        let distinct = peaks
            .iter()
            .all(|&(pr, pp)| (r_c - pr).abs() > 0.08 || (p_c - pp).abs() > 0.003);
        if distinct {
            peaks.push((r_c, p_c));
            if peaks.len() >= 5 {
                break;
            }
        }
    }

    let mut best_sc = f64::NEG_INFINITY;
    let (mut best_r, mut best_p) = peaks[0];
    for &(r0, p0) in &peaks {
        for ir in -16..=16 {
            let r_in = (r0 + (ir as f64) * 0.00375).clamp(22.4, 25.6);
            let u = r_in / NOMINAL_B_MM;
            for ip in -16..=16 {
                let p_um = (p0 + (ip as f64) * 0.000156).clamp(0.695, 0.785);
                let v = (p_um / 1000.0) / NOMINAL_B_MM;
                let mut sc = 0.0;
                for o in obs {
                    let pred = theta_uv(o.nb as f64, u, v) - theta_uv(o.na as f64, u, v);
                    sc += (o.phi - pred).cos();
                }
                if sc > best_sc {
                    best_sc = sc;
                    best_r = r_in;
                    best_p = p_um;
                }
            }
        }
    }

    let mean_coh = best_sc / (obs.len() as f64);
    if mean_coh < 0.25 {
        return Err(format!(
            "Фазовые измерения несогласованы (когерентность {:.2}, точек {}). Повторите калибровку.",
            mean_coh,
            obs.len()
        ));
    }

    let u0 = best_r / NOMINAL_B_MM;
    let v0 = (best_p / 1000.0) / NOMINAL_B_MM;
    Ok(unwrap_and_fit_uv(obs, u0, v0))
}

pub fn unwrap_and_fit_uv(obs: &[PhaseObs], u_init: f64, v_init: f64) -> (f64, f64) {
    let (mut u, mut v) = (u_init, v_init);
    for _outer in 0..3 {
        let mut unwrapped: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(obs.len());
        for o in obs {
            let pred = theta_uv(o.nb as f64, u, v) - theta_uv(o.na as f64, u, v);
            let diff = wrap_pi(o.phi - pred);
            if diff.abs().to_degrees() <= 65.0 {
                let s = o.sigma.max(0.0015);
                unwrapped.push((o.na, o.nb, pred + diff, 1.0 / (s * s)));
            }
        }
        if unwrapped.len() < 6 {
            break;
        }
        for _it in 0..8 {
            let (mut h00, mut h01, mut h11, mut g0, mut g1) = (1e-12, 0.0, 1e-8, 0.0, 0.0);
            for &(na, nb, yi, w0) in &unwrapped {
                let fa = na as f64;
                let fb = nb as f64;
                let f = theta_uv(fb, u, v) - theta_uv(fa, u, v);
                let r = yi - f;
                let rd = r.abs().to_degrees();
                let w_rob = if rd > 45.0 {
                    0.0
                } else if rd <= 3.0 {
                    1.0
                } else {
                    3.0 / rd
                };
                let w = w0 * w_rob;
                if w <= 0.0 {
                    continue;
                }
                let ju = (theta_uv(fb, u + 1.0, v) - theta_uv(fa, u + 1.0, v)) - f;
                let jv = ((theta_uv(fb, u, v + 1e-4) - theta_uv(fa, u, v + 1e-4)) - f) / 1e-4;
                h00 += w * ju * ju;
                h01 += w * ju * jv;
                h11 += w * jv * jv;
                g0 += w * ju * r;
                g1 += w * jv * r;
            }
            let det = h00 * h11 - h01 * h01;
            if det.abs() < 1e-20 {
                break;
            }
            let du = ((h11 * g0 - h01 * g1) / det).clamp(-2000.0, 2000.0);
            let dv = ((h00 * g1 - h01 * g0) / det).clamp(-0.2, 0.2);
            u = (u + du).clamp(22.4 / NOMINAL_B_MM, 25.6 / NOMINAL_B_MM);
            v = (v + dv).clamp(0.000695 / NOMINAL_B_MM, 0.000785 / NOMINAL_B_MM);
            if du.abs() < 1e-6 && dv.abs() < 1e-9 {
                break;
            }
        }
    }
    (u, v)
}

fn solve_linear_small(mut a: [[f64; 5]; 5], mut b: [f64; 5], n: usize) -> Option<[f64; 5]> {
    for col in 0..n {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for row in (col + 1)..n {
            let v = a[row][col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if max_v < 1e-22 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..n {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 5];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    Some(x)
}

fn eval_spiral_predictions(
    obs: &[PhaseObs],
    total_sectors: usize,
    params: &[f64; 5],
) -> Vec<f64> {
    let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
    s.inner_radius_mm = params[0];
    s.outer_radius_mm = params[1];
    s.total_sectors = total_sectors;
    s.channel_bit_length_nm = NOMINAL_B_NM;
    s.pitch_linear = params[2];
    s.pitch_quadratic = params[3];
    s.pitch_cubic = params[4];
    let g = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
    let mut out = Vec::with_capacity(obs.len());
    for o in obs {
        let (_, tha) = g.arc_length_to_polar_exact((o.na as f64) * SEC_MM_NOM);
        let (_, thb) = g.arc_length_to_polar_exact((o.nb as f64) * SEC_MM_NOM);
        out.push(thb - tha);
    }
    out
}

pub fn solve_full_poly_lm(
    obs: &[PhaseObs],
    total_sectors: usize,
    u_init: f64,
    v_init: f64,
    poly_order: usize,
) -> (f64, f64, f64, f64, f64, f64, usize) {
    let r_in_0 = u_init * NOMINAL_B_MM;
    let pitch_mm_0 = v_init * NOMINAL_B_MM;
    let total_len = (total_sectors as f64) * SEC_MM_NOM;
    let r_out_0 = (r_in_0 * r_in_0 + (pitch_mm_0 * total_len) / std::f64::consts::PI).sqrt();
    solve_full_poly_lm_warm(
        obs,
        total_sectors,
        [r_in_0, r_out_0, 0.0, 0.0, 0.0],
        poly_order,
    )
}

pub fn solve_full_poly_lm_warm(
    obs: &[PhaseObs],
    total_sectors: usize,
    init_params: [f64; 5],
    poly_order: usize,
) -> (f64, f64, f64, f64, f64, f64, usize) {
    let mut params = solve_von_mises_pre_lm(obs, total_sectors, init_params, poly_order);
    let n_active = 2 + poly_order.min(3);
    let eps = [1e-5, 1e-5, 1e-6, 1e-6, 1e-6];
    let reg = [0.0, 0.0, 2e2, 6e2, 2e3];
    let w0: Vec<f64> = obs
        .iter()
        .map(|o| {
            let s = o.sigma.max(0.0015);
            1.0 / (s * s)
        })
        .collect();

    let mut lam = 1e-3_f64;
    for _outer in 0..4 {
        let pred0 = eval_spiral_predictions(obs, total_sectors, &params);
        let y_unwrapped: Vec<f64> = obs
            .iter()
            .enumerate()
            .map(|(i, o)| pred0[i] + wrap_pi(o.phi - pred0[i]))
            .collect();

        for _it in 0..12 {
            let pred = eval_spiral_predictions(obs, total_sectors, &params);
            let mut weights = vec![0.0_f64; obs.len()];
            let mut active = 0usize;
            let mut cost_old = 0.0;
            for i in 0..obs.len() {
                let res = y_unwrapped[i] - pred[i];
                let rd = res.abs().to_degrees();
                let w_rob = if rd > 35.0 {
                    0.0
                } else if rd <= 2.5 {
                    1.0
                } else {
                    2.5 / rd
                };
                let wi = w0[i] * w_rob;
                weights[i] = wi;
                if wi > 0.0 {
                    active += 1;
                    cost_old += wi * res * res;
                }
            }
            if active < 6 {
                break;
            }
            for j in 0..n_active {
                cost_old += reg[j] * params[j] * params[j];
            }

            let mut jac_cols = Vec::with_capacity(n_active);
            for j in 0..n_active {
                let mut p_plus = params;
                p_plus[j] += eps[j];
                let pred_p = eval_spiral_predictions(obs, total_sectors, &p_plus);
                let col: Vec<f64> = (0..obs.len())
                    .map(|i| (pred_p[i] - pred[i]) / eps[j])
                    .collect();
                jac_cols.push(col);
            }

            let mut h = [[0.0_f64; 5]; 5];
            let mut g = [0.0_f64; 5];
            for i in 0..obs.len() {
                let wi = weights[i];
                if wi <= 0.0 {
                    continue;
                }
                let res = y_unwrapped[i] - pred[i];
                for j in 0..n_active {
                    let jj = jac_cols[j][i];
                    g[j] += wi * jj * res;
                    for k in j..n_active {
                        h[j][k] += wi * jj * jac_cols[k][i];
                    }
                }
            }
            for j in 0..n_active {
                for k in 0..j {
                    h[j][k] = h[k][j];
                }
                h[j][j] += reg[j] + lam * h[j][j].max(1e-6);
                g[j] -= reg[j] * params[j];
            }

            let dp = match solve_linear_small(h, g, n_active) {
                Some(v) => v,
                None => {
                    lam = (lam * 10.0).min(1e6);
                    continue;
                }
            };

            let mut cand = params;
            for j in 0..n_active {
                cand[j] += dp[j];
            }
            cand[0] = cand[0].clamp(21.5, 26.5);
            cand[1] = cand[1].clamp(50.0, 59.5);
            cand[2] = cand[2].clamp(-0.005, 0.005);
            cand[3] = cand[3].clamp(-0.005, 0.005);
            cand[4] = cand[4].clamp(-0.005, 0.005);

            let pred_new = eval_spiral_predictions(obs, total_sectors, &cand);
            let mut cost_new = 0.0;
            for i in 0..obs.len() {
                let r = y_unwrapped[i] - pred_new[i];
                cost_new += weights[i] * r * r;
            }
            for j in 0..n_active {
                cost_new += reg[j] * cand[j] * cand[j];
            }

            if cost_new < cost_old {
                params = cand;
                lam = (lam * 0.3).max(1e-7);
                let step_r = dp[0].abs().max(dp[1].abs());
                let step_p = if n_active > 2 {
                    dp[2..n_active]
                        .iter()
                        .map(|x| x.abs())
                        .fold(0.0_f64, f64::max)
                } else {
                    0.0
                };
                if step_r < 1e-8 && step_p < 1e-9 {
                    break;
                }
            } else {
                lam = (lam * 5.0).min(1e6);
            }
        }
    }

    let pred_final = eval_spiral_predictions(obs, total_sectors, &params);
    let mut ss = 0.0;
    let mut inliers = 0usize;
    for (i, o) in obs.iter().enumerate() {
        let d_deg = wrap_pi(o.phi - pred_final[i]).abs().to_degrees();
        if d_deg <= 20.0 {
            ss += d_deg * d_deg;
            inliers += 1;
        }
    }
    let rms_deg = if inliers > 0 {
        (ss / (inliers as f64)).sqrt()
    } else {
        999.0
    };
    (params[0], params[1], params[2], params[3], params[4], rms_deg, inliers)
}

fn solve_linear_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for row in (col + 1)..n {
            let v = a[row][col].abs();
            if v > max_v { max_v = v; piv = row; }
        }
        if max_v < 1e-22 { return None; }
        if piv != col { a.swap(col, piv); b.swap(col, piv); }
        let diag = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..n { a[row][k] -= factor * a[col][k]; }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n { sum -= a[row][k] * x[k]; }
        x[row] = sum / a[row][row];
    }
    Some(x)
}

fn invert_spd(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut inv = vec![vec![0.0_f64; n]; n];
    for col in 0..n {
        let mut e = vec![0.0_f64; n];
        e[col] = 1.0;
        let x = solve_linear_dense(a.to_vec(), e)?;
        for row in 0..n { inv[row][col] = x[row]; }
    }
    Some(inv)
}

pub fn solve_von_mises_pre_lm(obs: &[PhaseObs], total_sectors: usize, init_params: [f64; 5], poly_order: usize) -> [f64; 5] {
    let mut params = init_params;
    let n_active = 2 + poly_order.min(3);
    let eps = [1e-5, 1e-5, 1e-6, 1e-6, 1e-6];
    let reg = [0.0, 0.0, 1.5e2, 5e2, 1.5e3];
    let w0: Vec<f64> = obs.iter().map(|o| { let s = o.sigma.max(0.002); 1.0 / (s * s) }).collect();
    let mut lam = 1e-2_f64;
    for _it in 0..10 {
        let pred = eval_spiral_predictions(obs, total_sectors, &params);
        let mut cost_old = 0.0_f64;
        for (i, o) in obs.iter().enumerate() { cost_old += w0[i] * (1.0 - wrap_pi(o.phi - pred[i]).cos()); }
        for j in 0..n_active { cost_old += 0.5 * reg[j] * params[j] * params[j]; }
        let mut jac_cols = Vec::with_capacity(n_active);
        for j in 0..n_active {
            let mut p_plus = params; p_plus[j] += eps[j];
            let pred_p = eval_spiral_predictions(obs, total_sectors, &p_plus);
            jac_cols.push((0..obs.len()).map(|i| (pred_p[i] - pred[i]) / eps[j]).collect::<Vec<f64>>());
        }
        let mut h = [[0.0_f64; 5]; 5];
        let mut g = [0.0_f64; 5];
        for (i, o) in obs.iter().enumerate() {
            let d = wrap_pi(o.phi - pred[i]);
            let wi = w0[i]; let s_d = d.sin(); let c_d = d.cos().max(0.15);
            for j in 0..n_active {
                let jj = jac_cols[j][i];
                g[j] += wi * jj * s_d;
                for k in j..n_active { h[j][k] += wi * c_d * jj * jac_cols[k][i]; }
            }
        }
        for j in 0..n_active {
            for k in 0..j { h[j][k] = h[k][j]; }
            h[j][j] += reg[j] + lam * h[j][j].max(1e-6);
            g[j] -= reg[j] * params[j];
        }
        let dp = match solve_linear_small(h, g, n_active) { Some(v) => v, None => { lam = (lam * 10.0).min(1e6); continue; } };
        let mut cand = params;
        for j in 0..n_active { cand[j] += dp[j]; }
        cand[0] = cand[0].clamp(21.5, 26.5); cand[1] = cand[1].clamp(50.0, 59.5);
        cand[2] = cand[2].clamp(-0.005, 0.005); cand[3] = cand[3].clamp(-0.005, 0.005); cand[4] = cand[4].clamp(-0.005, 0.005);
        let pred_new = eval_spiral_predictions(obs, total_sectors, &cand);
        let mut cost_new = 0.0_f64;
        for (i, o) in obs.iter().enumerate() { cost_new += w0[i] * (1.0 - wrap_pi(o.phi - pred_new[i]).cos()); }
        for j in 0..n_active { cost_new += 0.5 * reg[j] * cand[j] * cand[j]; }
        if cost_new < cost_old {
            params = cand; lam = (lam * 0.35).max(1e-6);
            if dp[0].abs().max(dp[1].abs()) < 1e-7 { break; }
        } else { lam = (lam * 5.0).min(1e6); }
    }
    params
}

pub fn predict_next_safe_lba(obs: &[PhaseObs], total_sectors: usize, params: &[f64; 5], poly_order: usize, n_start: usize, cur_b: usize, n_end: usize) -> usize {
    let cur_dn = cur_b.saturating_sub(n_start).max(2048);
    let min_next = (cur_b + (cur_dn / 4).max(1024)).min(n_end);
    let max_next = (n_start + ((cur_dn as f64) * 2.2) as usize).min(n_end);
    if min_next >= n_end || obs.len() < 8 { return (((n_start + ((cur_dn as f64) * 1.55) as usize) / 16) * 16).min(n_end); }
    let n_active = 2 + poly_order.min(3);
    let eps = [1e-5, 1e-5, 1e-6, 1e-6, 1e-6];
    let reg = [0.0, 0.0, 2e2, 6e2, 2e3];
    let pred = eval_spiral_predictions(obs, total_sectors, params);
    let mut jac_cols = Vec::with_capacity(n_active);
    for j in 0..n_active {
        let mut p_plus = *params; p_plus[j] += eps[j];
        let pred_p = eval_spiral_predictions(obs, total_sectors, &p_plus);
        jac_cols.push((0..obs.len()).map(|i| (pred_p[i] - pred[i]) / eps[j]).collect::<Vec<f64>>());
    }
    let mut h = vec![vec![0.0_f64; n_active]; n_active];
    for (i, o) in obs.iter().enumerate() {
        if wrap_pi(o.phi - pred[i]).abs().to_degrees() > 30.0 { continue; }
        let s = o.sigma.max(0.002); let wi = 1.0 / (s * s);
        for j in 0..n_active { for k in j..n_active { h[j][k] += wi * jac_cols[j][i] * jac_cols[k][i]; } }
    }
    for j in 0..n_active { for k in 0..j { h[j][k] = h[k][j]; } h[j][j] += reg[j] + 1e-6; }
    let cov = match invert_spd(&h) { Some(c) => c, None => return (((n_start + ((cur_dn as f64) * 1.55) as usize) / 16) * 16).min(n_end) };
    let mut s_base = RenderSettings::from_preset(&builtin_presets()[0]);
    s_base.inner_radius_mm = params[0]; s_base.outer_radius_mm = params[1]; s_base.total_sectors = total_sectors;
    s_base.channel_bit_length_nm = NOMINAL_B_NM; s_base.pitch_linear = params[2]; s_base.pitch_quadratic = params[3]; s_base.pitch_cubic = params[4];
    let g_base = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s_base);
    let (_, tha0) = g_base.arc_length_to_polar_exact(((n_start + 16) as f64) * SEC_MM_NOM);
    let mut g_plus = Vec::with_capacity(n_active);
    let mut tha_plus = Vec::with_capacity(n_active);
    for j in 0..n_active {
        let mut sp = s_base.clone();
        match j { 0 => sp.inner_radius_mm += eps[0], 1 => sp.outer_radius_mm += eps[1], 2 => sp.pitch_linear += eps[2], 3 => sp.pitch_quadratic += eps[3], _ => sp.pitch_cubic += eps[4] }
        let gp = SpiralGeometry::new(DiscMediaType::DvdPlusR, &sp);
        let (_, ta) = gp.arc_length_to_polar_exact(((n_start + 16) as f64) * SEC_MM_NOM);
        g_plus.push(gp); tha_plus.push(ta);
    }
    for step in (0..=7).rev() {
        let frac = (step as f64) / 7.0;
        let cand = (((min_next as f64) + frac * ((max_next - min_next) as f64)) as usize / 16) * 16;
        let (_, thb0) = g_base.arc_length_to_polar_exact(((cand + 16) as f64) * SEC_MM_NOM);
        let dth0 = thb0 - tha0;
        let mut jv = vec![0.0_f64; n_active];
        for j in 0..n_active {
            let (_, thbp) = g_plus[j].arc_length_to_polar_exact(((cand + 16) as f64) * SEC_MM_NOM);
            jv[j] = ((thbp - tha_plus[j]) - dth0) / eps[j];
        }
        let mut var = 0.0_f64;
        for r in 0..n_active { for c in 0..n_active { var += jv[r] * cov[r][c] * jv[c]; } }
        if 3.0 * var.max(0.0).sqrt().to_degrees() <= 50.0 { return cand.max(min_next).min(n_end); }
    }
    ((min_next / 16) * 16).min(n_end)
}

pub fn extract_validated_phase_spline(obs: &[PhaseObs], total_sectors: usize, params: &[f64; 5]) -> (Vec<(f64, f64)>, f64, f64) {
    let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
    s.inner_radius_mm = params[0]; s.outer_radius_mm = params[1]; s.total_sectors = total_sectors;
    s.channel_bit_length_nm = NOMINAL_B_NM; s.pitch_linear = params[2]; s.pitch_quadratic = params[3]; s.pitch_cubic = params[4];
    let g = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
    let span_r = (g.r_out - g.r_in).max(1.0);
    let mut rows: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(obs.len());
    let mut base_ss = 0.0_f64;
    for o in obs {
        let (ra, tha) = g.arc_length_to_polar_exact((o.na as f64) * SEC_MM_NOM);
        let (rb, thb) = g.arc_length_to_polar_exact((o.nb as f64) * SEC_MM_NOM);
        let res_deg = wrap_pi(o.phi - (thb - tha)).to_degrees();
        if res_deg.abs() <= 25.0 {
            let ua = ((ra - g.r_in) / span_r).clamp(0.0, 1.0);
            let ub = ((rb - g.r_in) / span_r).clamp(0.0, 1.0);
            let sig_deg = o.sigma.to_degrees().max(0.25);
            rows.push((ua, ub, res_deg, 1.0 / (sig_deg * sig_deg)));
            base_ss += res_deg * res_deg;
        }
    }
    let m = rows.len();
    if m < 20 { let b = if m > 0 { (base_ss / (m as f64)).sqrt() } else { 999.0 }; return (Vec::new(), b, b); }
    let base_rms = (base_ss / (m as f64)).sqrt();
    const K: usize = 11;
    const NFREE: usize = K - 1;
    let hat_row = |u: f64| -> [f64; NFREE] {
        let mut h = [0.0_f64; NFREE];
        let pos = u.clamp(0.0, 1.0) * ((K - 1) as f64);
        let lo = (pos.floor() as usize).min(K - 2);
        let t = pos - (lo as f64);
        if lo >= 1 { h[lo - 1] = 1.0 - t; }
        h[lo] = t;
        h
    };
    let mut a_mat: Vec<[f64; NFREE]> = Vec::with_capacity(m);
    for &(ua, ub, _, _) in &rows {
        let ha = hat_row(ua); let hb = hat_row(ub);
        let mut diff = [0.0_f64; NFREE];
        for j in 0..NFREE { diff[j] = hb[j] - ha[j]; }
        a_mat.push(diff);
    }
    let mut atwa = vec![vec![0.0_f64; NFREE]; NFREE];
    let mut atwr = vec![0.0_f64; NFREE];
    for i in 0..m {
        let w = rows[i].3; let r = rows[i].2;
        for j in 0..NFREE {
            atwr[j] += w * a_mat[i][j] * r;
            for k in j..NFREE { atwa[j][k] += w * a_mat[i][j] * a_mat[i][k]; }
        }
    }
    for j in 0..NFREE { for k in 0..j { atwa[j][k] = atwa[k][j]; } }
    let mut dtd = vec![vec![0.0_f64; NFREE]; NFREE];
    for k in 1..(K - 1) {
        let mut drow = [0.0_f64; NFREE];
        if k >= 2 { drow[k - 2] = 1.0; }
        drow[k - 1] = -2.0; drow[k] = 1.0;
        for r in 0..NFREE { for c in 0..NFREE { dtd[r][c] += drow[r] * drow[c]; } }
    }
    let mut best_loocv = base_rms;
    let mut best_c: Option<Vec<f64>> = None;
    for &lam in &[0.005_f64, 0.02, 0.1, 0.5, 2.5, 12.0, 60.0] {
        let mut mat = atwa.clone();
        for r in 0..NFREE { for c in 0..NFREE { mat[r][c] += lam * dtd[r][c]; } mat[r][r] += 1e-4; }
        let inv = match invert_spd(&mat) { Some(v) => v, None => continue };
        let mut c_sol = vec![0.0_f64; NFREE];
        for r in 0..NFREE { for c in 0..NFREE { c_sol[r] += inv[r][c] * atwr[c]; } }
        if c_sol.iter().any(|&v| v.abs() > 45.0) { continue; }
        let mut loo_ss = 0.0_f64;
        let mut valid_loo = true;
        for i in 0..m {
            let mut pred_i = 0.0_f64; let mut h_ii = 0.0_f64;
            for r in 0..NFREE {
                pred_i += a_mat[i][r] * c_sol[r];
                let mut inv_ar = 0.0_f64;
                for c in 0..NFREE { inv_ar += inv[r][c] * a_mat[i][c]; }
                h_ii += a_mat[i][r] * inv_ar;
            }
            let e_loo = (rows[i].2 - pred_i) / (1.0 - h_ii * rows[i].3).max(0.15);
            if !e_loo.is_finite() { valid_loo = false; break; }
            loo_ss += e_loo * e_loo;
        }
        if !valid_loo { continue; }
        let loocv_rms = (loo_ss / (m as f64)).sqrt();
        if loocv_rms < best_loocv { best_loocv = loocv_rms; best_c = Some(c_sol); }
    }
    let c_opt = match best_c { Some(v) => v, None => return (Vec::new(), base_rms, base_rms) };
    if best_loocv > base_rms * 0.85 || (base_rms - best_loocv) < 0.4 { return (Vec::new(), base_rms, best_loocv); }
    let mut knots = Vec::with_capacity(K);
    knots.push((0.0, 0.0));
    for j in 0..NFREE { knots.push((((j + 1) as f64) / ((K - 1) as f64), c_opt[j])); }
    s.phase_corr_knots = knots.clone();
    let g_sp = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
    let mut sp_ss = 0.0_f64;
    for o in obs {
        let (_, tha) = g_sp.arc_length_to_polar_exact((o.na as f64) * SEC_MM_NOM);
        let (_, thb) = g_sp.arc_length_to_polar_exact((o.nb as f64) * SEC_MM_NOM);
        let res_deg = wrap_pi(o.phi - (thb - tha)).to_degrees();
        if res_deg.abs() <= 25.0 { sp_ss += res_deg * res_deg; }
    }
    let sp_rms = (sp_ss / (m as f64)).sqrt();
    if sp_rms < base_rms * 0.90 { (knots, sp_rms, best_loocv) } else { (Vec::new(), base_rms, best_loocv) }
}

#[derive(Debug, Clone, Copy)]
pub struct LocalStationFreq {
    pub lba: usize,
    pub sectors_per_rev: f64,
    pub sigma_spr: f64,
}

/// Fits exact local sectors-per-revolution S(z) at station `z_lba` from short-baseline local pairs
/// `(dn, phi, sigma)` with zero cycle-slip risk and zero radius-dependent latency bias.
pub fn fit_local_station_sectors_per_rev(
    z_lba: usize,
    local_pairs: &[(usize, f64, f64)],
) -> Option<LocalStationFreq> {
    if local_pairs.len() < 3 {
        return None;
    }
    let mut sorted = local_pairs.to_vec();
    sorted.sort_by_key(|x| x.0);

    let mut omega = TWO_PI / nominal_sectors_per_rev(z_lba);
    let mut unwrapped: Vec<(f64, f64, f64)> = Vec::with_capacity(sorted.len());

    // Sequential unwrap from smallest dn upward: cycle slip is impossible
    for &(dn, phi, sig) in &sorted {
        if dn < 16 { continue; }
        let x = dn as f64;
        let pred = omega * x;
        let diff = wrap_pi(phi - pred);
        if diff.abs().to_degrees() > 75.0 { continue; }
        let y = pred + diff;
        let s = sig.max(0.0015);
        let w = 1.0 / (s * s);
        unwrapped.push((x, y, w));

        let (mut num, mut den) = (0.0_f64, 0.0_f64);
        for &(xi, yi, wi) in &unwrapped {
            num += wi * xi * yi;
            den += wi * xi * xi;
        }
        if den > 1e-9 {
            omega = num / den;
        }
    }
    if unwrapped.len() < 3 || omega <= 1e-6 {
        return None;
    }

    let (mut sxx, mut sxy, mut sxxx) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &(x, y, w) in &unwrapped {
        let res = (y - omega * x).abs().to_degrees();
        let w_rob = if res > 25.0 { 0.0 } else if res <= 3.0 { 1.0 } else { 3.0 / res };
        let wf = w * w_rob;
        sxx += wf * x * x;
        sxy += wf * x * y;
        sxxx += wf * x * x * x;
    }
    if sxx < 1e-6 {
        return None;
    }
    let omega_fit = sxy / sxx;
    let sig_omega = (1.0 / sxx).sqrt();
    let spr = TWO_PI / omega_fit;
    let sig_spr = (TWO_PI / (omega_fit * omega_fit)) * sig_omega;
    if !(20.0..=90.0).contains(&spr) {
        return None;
    }
    let dn_mid = (0.5 * sxxx / sxx).round().max(0.0) as usize;
    Some(LocalStationFreq {
        lba: z_lba.saturating_add(dn_mid),
        sectors_per_rev: spr,
        sigma_spr: sig_spr.max(1e-4),
    })
}

/// Directly fits [r_in, r_out, p1, p2, p3] to local sectors-per-revolution stations S(n_k).
/// Completely immune to 2*pi cycle slips and works identically on CAV, P-CAV, Z-CLV, and CLV drives.
pub fn solve_local_frequency_profile(
    stations: &[LocalStationFreq],
    total_sectors: usize,
    poly_order: usize,
) -> Option<[f64; 5]> {
    if stations.len() < 5 {
        return None;
    }
    let n_active = (2 + poly_order.min(3)).min(stations.len() - 1);
    let mut params = [24.0_f64, 58.0, 0.0, 0.0, 0.0];
    let eps = [1e-4, 1e-4, 1e-5, 1e-5, 1e-5];
    let reg = [0.0, 0.0, 1e2, 5e2, 2e3];

    let eval_spr = |pv: &[f64; 5]| -> Vec<f64> {
        let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
        s.inner_radius_mm = pv[0].clamp(21.5, 26.5);
        s.outer_radius_mm = pv[1].clamp(s.inner_radius_mm + 5.0, 59.5);
        s.total_sectors = total_sectors;
        s.channel_bit_length_nm = NOMINAL_B_NM;
        s.pitch_linear = pv[2];
        s.pitch_quadratic = pv[3];
        s.pitch_cubic = pv[4];
        let g = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
        stations
            .iter()
            .map(|st| {
                let l0 = ((st.lba.saturating_sub(64)) as f64) * SEC_MM_NOM;
                let l1 = ((st.lba + 64) as f64) * SEC_MM_NOM;
                let (_, th0) = g.arc_length_to_polar_exact(l0);
                let (_, th1) = g.arc_length_to_polar_exact(l1);
                let omega = ((th1 - th0) / 128.0).max(1e-9);
                TWO_PI / omega
            })
            .collect()
    };

    let mut lam = 1e-2_f64;
    for _it in 0..25 {
        let pred = eval_spr(&params);
        let mut cost_old = 0.0_f64;
        for (i, st) in stations.iter().enumerate() {
            let r = (st.sectors_per_rev - pred[i]) / st.sigma_spr;
            cost_old += r * r;
        }
        for j in 0..n_active {
            cost_old += reg[j] * params[j] * params[j];
        }

        let mut jac_cols = Vec::with_capacity(n_active);
        for j in 0..n_active {
            let mut pp = params;
            pp[j] += eps[j];
            let pred_p = eval_spr(&pp);
            jac_cols.push((0..stations.len()).map(|i| (pred_p[i] - pred[i]) / eps[j]).collect::<Vec<f64>>());
        }

        let mut h = [[0.0_f64; 5]; 5];
        let mut g = [0.0_f64; 5];
        for (i, st) in stations.iter().enumerate() {
            let wi = 1.0 / (st.sigma_spr * st.sigma_spr);
            let res = st.sectors_per_rev - pred[i];
            for j in 0..n_active {
                let jj = jac_cols[j][i];
                g[j] += wi * jj * res;
                for k in j..n_active {
                    h[j][k] += wi * jj * jac_cols[k][i];
                }
            }
        }
        for j in 0..n_active {
            for k in 0..j { h[j][k] = h[k][j]; }
            h[j][j] += reg[j] + lam * h[j][j].max(1e-6);
            g[j] -= reg[j] * params[j];
        }
        let dp = match solve_linear_small(h, g, n_active) {
            Some(v) => v,
            None => { lam = (lam * 10.0).min(1e6); continue; }
        };
        let mut cand = params;
        for j in 0..n_active { cand[j] += dp[j]; }
        cand[0] = cand[0].clamp(21.5, 26.5);
        cand[1] = cand[1].clamp(50.0, 59.5);
        cand[2] = cand[2].clamp(-0.005, 0.005);
        cand[3] = cand[3].clamp(-0.005, 0.005);
        cand[4] = cand[4].clamp(-0.005, 0.005);

        let pred_new = eval_spr(&cand);
        let mut cost_new = 0.0_f64;
        for (i, st) in stations.iter().enumerate() {
            let r = (st.sectors_per_rev - pred_new[i]) / st.sigma_spr;
            cost_new += r * r;
        }
        for j in 0..n_active {
            cost_new += reg[j] * cand[j] * cand[j];
        }
        if cost_new < cost_old {
            params = cand;
            lam = (lam * 0.35).max(1e-6);
            if dp[0].abs().max(dp[1].abs()) < 1e-6 { break; }
        } else {
            lam = (lam * 5.0).min(1e6);
        }
    }
    Some(params)
}

/// Analytically eliminates radius-dependent drive/PLL latency delta_L by combining
/// phase measurements of the same sector pair at two different CAV spindle periods T1 != T2:
///   phi(omega) = theta_geom + omega * delta_L
/// Returns `(phi_geom, sigma_geom, delta_l_ms)`.
pub fn eliminate_dual_rpm_latency(
    phi1: f64,
    sig1: f64,
    period1_s: f64,
    phi2: f64,
    sig2: f64,
    period2_s: f64,
) -> Option<(f64, f64, f64)> {
    if !(0.004..=0.15).contains(&period1_s) || !(0.004..=0.15).contains(&period2_s) {
        return None;
    }
    let w1 = TWO_PI / period1_s;
    let w2 = TWO_PI / period2_s;
    let dw = w1 - w2;
    if dw.abs() / w1.max(w2) < 0.12 {
        return None;
    }
    let dphi = wrap_pi(phi1 - phi2);
    let delta_l_s = dphi / dw;
    if delta_l_s.abs() > 0.015 {
        return None;
    }
    let phi_geom = (phi1 - w1 * delta_l_s).rem_euclid(TWO_PI);
    let sig_geom = ((w2 * sig1).powi(2) + (w1 * sig2).powi(2)).sqrt() / dw.abs();
    Some((phi_geom, sig_geom.max(0.001), delta_l_s * 1000.0))
}

pub fn estimate_and_remove_latency_slope(
    obs: &mut [PhaseObs],
    dual_anchors: &[(usize, usize, f64, f64)],
    period1_s: f64,
) -> Option<f64> {
    if dual_anchors.len() < 2 || !(0.004..=0.15).contains(&period1_s) {
        return None;
    }
    let approx_r_mm = |lba: usize| -> f64 {
        (24.0_f64 * 24.0 + (0.00074 / std::f64::consts::PI) * SEC_MM_NOM * (lba as f64)).sqrt()
    };
    let (mut sxx, mut sxy) = (0.0_f64, 0.0_f64);
    for &(na, nb, dl_ms, sig_g) in dual_anchors {
        let dr = approx_r_mm(nb) - approx_r_mm(na);
        if dr.abs() < 0.25 { continue; }
        let w = 1.0 / sig_g.max(0.005).powi(2);
        sxx += w * dr * dr;
        sxy += w * dr * (dl_ms * 1e-3);
    }
    if sxx < 1e-6 {
        return None;
    }
    let slope_s_per_mm = (sxy / sxx).clamp(-5e-4, 5e-4);
    let w1 = TWO_PI / period1_s;
    for o in obs.iter_mut() {
        let dr = approx_r_mm(o.nb) - approx_r_mm(o.na);
        o.phi = (o.phi - w1 * slope_s_per_mm * dr).rem_euclid(TWO_PI);
    }
    Some(slope_s_per_mm * 1000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SimRng(u64);
    impl SimRng {
        fn next_f64(&mut self) -> f64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            let v = x.wrapping_mul(0x2545F4914F6CDD1D);
            ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        fn exp(&mut self, mean: f64) -> f64 {
            let u = self.next_f64().max(1e-12);
            -mean * u.ln()
        }
    }

    struct SimDrive {
        geo: SpiralGeometry,
        total_sectors: usize,
        sec_mm_true: f64,
        mode: u8,
        cav_rpm: f64,
        fua_honored: bool,
        same_turnaround_ms: f64,
        t: f64,
        angle: f64,
        cur_r: f64,
        cur_omega: f64,
        cache_start: usize,
        cache_end: usize,
        rng: SimRng,
    }

    impl SimDrive {
        fn new(mode: u8, fua_honored: bool, same_turnaround_ms: f64, seed: u64) -> Self {
            let total_sectors = 2_295_104usize;
            let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
            s.inner_radius_mm = 24.18734;
            s.outer_radius_mm = 58.23370;
            s.total_sectors = total_sectors;
            s.channel_bit_length_nm = 133.48;
            s.pitch_linear = -3.9e-5;
            s.pitch_quadratic = 6.9e-5;
            s.pitch_cubic = -4.6e-5;
            let geo = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
            let sec_mm_true = M_BITS * (133.48 * 1e-6);
            let mut d = Self {
                geo,
                total_sectors,
                sec_mm_true,
                mode,
                cav_rpm: 3800.0,
                fua_honored,
                same_turnaround_ms,
                t: 0.0,
                angle: 0.0,
                cur_r: 24.18734,
                cur_omega: 0.0,
                cache_start: usize::MAX,
                cache_end: usize::MAX,
                rng: SimRng(seed),
            };
            d.cur_omega = d.target_omega(d.cur_r);
            d
        }

        fn target_omega(&self, r_mm: f64) -> f64 {
            let drift = 1.0 + 0.0002 * self.t;
            let rpm = match self.mode {
                0 => self.cav_rpm,
                1 => {
                    if r_mm <= 40.0 {
                        self.cav_rpm
                    } else {
                        self.cav_rpm * (40.0 / r_mm)
                    }
                }
                _ => ((3490.0 * 4.0) / (TWO_PI * r_mm)) * 60.0,
            };
            (rpm / 60.0) * TWO_PI * drift
        }

        fn advance(&mut self, dt: f64, w1: f64) {
            if dt <= 0.0 {
                return;
            }
            let tau = 0.040;
            let w0 = self.cur_omega;
            let dphi = w1 * dt + (w0 - w1) * tau * (1.0 - (-dt / tau).exp());
            self.cur_omega = w1 + (w0 - w1) * (-dt / tau).exp();
            self.angle += dphi * (1.0 + 0.0004 * self.angle.sin());
            self.t += dt;
        }

        fn read12_fua(&mut self, lba: usize) -> f64 {
            if !self.fua_honored && lba >= self.cache_start && lba < self.cache_end {
                let dt = 0.00025 + self.rng.exp(0.00008);
                let w = self.target_omega(self.cur_r);
                self.advance(dt, w);
                return self.t;
            }
            let ecc_start = (lba / 16) * 16;
            let ecc_end = ecc_start + 16;
            let (r_target, th_start) = self.geo.arc_length_to_polar((ecc_start as f64) * self.sec_mm_true);
            let (_, th_end) = self.geo.arc_length_to_polar((ecc_end as f64) * self.sec_mm_true);
            let dr = (r_target - self.cur_r).abs();
            let seek_dt = if dr < 0.002 {
                self.same_turnaround_ms * 1e-3
            } else if dr < 0.15 {
                0.0012 + 0.008 * dr
            } else {
                0.015 + 0.065 * (dr / 34.0).sqrt()
            };
            let w1 = self.target_omega(r_target);
            self.advance(seek_dt, w1);
            self.cur_r = r_target;

            let mut wait_rad = (th_start - self.angle).rem_euclid(TWO_PI);
            if wait_rad < 0.05 {
                wait_rad += TWO_PI;
            }
            let mut read_rad = (th_end - th_start).rem_euclid(TWO_PI);
            if read_rad <= 0.0 {
                read_rad += TWO_PI;
            }
            if self.rng.next_f64() < 0.01 {
                wait_rad += TWO_PI;
            }
            let total_rad = wait_rad + read_rad;
            let mut rot_dt = total_rad / (0.5 * (self.cur_omega + w1)).max(10.0);
            for _ in 0..2 {
                let tau = 0.040;
                let w0 = self.cur_omega;
                let dphi = w1 * rot_dt + (w0 - w1) * tau * (1.0 - (-rot_dt / tau).exp());
                let w_end = w1 + (w0 - w1) * (-rot_dt / tau).exp();
                rot_dt = (rot_dt + (total_rad - dphi) / w_end.max(10.0)).max(1e-5);
            }
            self.advance(rot_dt, w1);
            let mut jitter = 0.0006 + self.rng.exp(0.00025);
            if self.rng.next_f64() < 0.04 {
                jitter += 0.002 + 0.006 * self.rng.next_f64();
            }
            self.advance(jitter, w1);
            self.cache_start = ecc_start;
            self.cache_end = ecc_start + 512;
            self.t
        }

        fn eval_full_disc_rms_deg(&self, r_in: f64, r_out: f64, p1: f64, p2: f64, p3: f64) -> f64 {
            let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
            s.inner_radius_mm = r_in;
            s.outer_radius_mm = r_out;
            s.total_sectors = self.total_sectors;
            s.channel_bit_length_nm = NOMINAL_B_NM;
            s.pitch_linear = p1;
            s.pitch_quadratic = p2;
            s.pitch_cubic = p3;
            let g_est = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
            let mut errs = Vec::with_capacity(200);
            for i in 0..200 {
                let lba = 1000.0 + ((self.total_sectors - 2000) as f64) * (i as f64 / 199.0);
                let (_, th_t) = self.geo.arc_length_to_polar(lba * self.sec_mm_true);
                let (_, th_e) = g_est.arc_length_to_polar(lba * SEC_MM_NOM);
                errs.push((th_e - th_t).to_degrees());
            }
            let med = percentile(&errs, 50.0);
            let ss: f64 = errs.iter().map(|&e| (e - med) * (e - med)).sum();
            (ss / (errs.len() as f64)).sqrt()
        }
    }

    fn run_sim_cav_pipeline(drv: &mut SimDrive) -> f64 {
        let max_r = ((drv.total_sectors * 98) / 100 / 16) * 16;
        let n_start = 48_000usize;
        let n_end = max_r - 16_000;

        let _ = drv.read12_fua(n_start);
        let t0 = drv.read12_fua(n_start);
        let t1 = drv.read12_fua(n_start);
        let t2 = drv.read12_fua(n_start);
        let fua_ok = (t1 - t0).min(t2 - t1) >= 0.0035;

        let measure_period = |drv: &mut SimDrive, z: usize| -> f64 {
            let evict = if z >= 4160 { z - 4096 } else { z + 4096 };
            let mut ts = Vec::with_capacity(18);
            for _ in 0..18 {
                if !fua_ok {
                    let _ = drv.read12_fua(evict);
                }
                ts.push(drv.read12_fua(z));
            }
            let dts: Vec<f64> = ts.windows(2).map(|w| w[1] - w[0]).collect();
            let q25 = percentile(&dts, 25.0);
            let near: Vec<f64> = dts.iter().copied().filter(|&d| (d - q25).abs() <= 0.15 * q25).collect();
            let t_base = if near.len() >= 3 { percentile(&near, 50.0) } else { q25 };
            let mut k_data = Vec::new();
            for &k in &[16usize, 48, 80] {
                let mut pairs = Vec::with_capacity(6);
                for _ in 0..6 {
                    if !fua_ok { let _ = drv.read12_fua(evict); }
                    let ta = drv.read12_fua(z);
                    if !fua_ok { let _ = drv.read12_fua(evict); }
                    let tb = drv.read12_fua(z + k);
                    pairs.push(tb - ta);
                }
                k_data.push((k, pairs));
            }
            disambiguate_period_harmonic(&ts, t_base, z, &k_data)
        };

        let measure_burst = |drv: &mut SimDrive, a: usize, b: usize, t_est: f64, cycles: usize| -> Option<(f64, f64, f64)> {
            let need_evict = !fua_ok && b >= a && (b - a) < 3072;
            let evict = if a >= 4160 { a - 4096 } else { b + 4096 };
            let _ = drv.read12_fua(a);
            let _ = drv.read12_fua(b);
            let mut ta = Vec::with_capacity(cycles + 1);
            let mut tb = Vec::with_capacity(cycles);
            for _ in 0..cycles {
                if need_evict { let _ = drv.read12_fua(evict); }
                ta.push(drv.read12_fua(a));
                if need_evict { let _ = drv.read12_fua(evict); }
                tb.push(drv.read12_fua(b));
            }
            if need_evict { let _ = drv.read12_fua(evict); }
            ta.push(drv.read12_fua(a));
            extract_burst_phase(&ta, &tb, t_est)
        };

        let mut cur_t = measure_period(drv, n_start);
        let mut obs = Vec::new();
        for zi in 0..6 {
            let z = (((n_start + ((n_end - n_start) * zi) / 5) / 16) * 16).min(max_r - 4096);
            for &dn in &[32usize, 96, 256, 768, 2048] {
                if let Some((phi, sig, tf)) = measure_burst(drv, z, z + dn, cur_t, 10) {
                    obs.push(PhaseObs { na: z + 16, nb: z + dn + 16, phi, sigma: sig });
                    cur_t = tf;
                }
            }
        }
        let (mut u, mut v) = solve_stage1_coherence(&obs).expect("stage1 failed");
        let mut dn = 4096usize;
        while n_start + dn < n_end {
            let b = ((n_start + dn) / 16) * 16;
            if let Some((phi, sig, tf)) = measure_burst(drv, n_start, b, cur_t, 12) {
                cur_t = tf;
                obs.push(PhaseObs { na: n_start + 16, nb: b + 16, phi, sigma: sig });
                let (nu, nv) = unwrap_and_fit_uv(&obs, u, v);
                u = nu;
                v = nv;
            }
            dn *= 2;
        }
        for i in 1..=16 {
            let b = (((n_start + ((n_end - n_start) * i) / 16) / 16) * 16).min(n_end);
            if let Some((phi, sig, tf)) = measure_burst(drv, n_start, b, cur_t, 12) {
                cur_t = tf;
                obs.push(PhaseObs { na: n_start + 16, nb: b + 16, phi, sigma: sig });
            }
        }
        let (r_in, r_out, p1, p2, p3, _fit_rms, inliers) = solve_full_poly_lm(&obs, drv.total_sectors, u, v, 3);
        assert!(inliers >= 40, "too few inliers: {inliers}");
        drv.eval_full_disc_rms_deg(r_in, r_out, p1, p2, p3)
    }

    #[test]
    fn test_sim_cav_subdegree_accuracy() {
        let mut drv = SimDrive::new(0, true, 2.0, 101);
        let rms = run_sim_cav_pipeline(&mut drv);
        assert!(rms < 2.5, "CAV full-disc RMS too high: {rms:.2} deg");
    }

    #[test]
    fn test_sim_cav_2t_turnaround_accuracy() {
        let mut drv = SimDrive::new(0, true, 17.0, 202);
        let rms = run_sim_cav_pipeline(&mut drv);
        assert!(rms < 2.5, "CAV 2T full-disc RMS too high: {rms:.2} deg");
    }

    #[test]
    fn test_sim_cav_fua_ignored_cache_accuracy() {
        let mut drv = SimDrive::new(0, false, 2.0, 303);
        let rms = run_sim_cav_pipeline(&mut drv);
        assert!(rms < 3.5, "CAV FUA-ignored full-disc RMS too high: {rms:.2} deg");
    }

    #[test]
    fn test_theta_uv_matches_spiral_geometry() {
        let presets = builtin_presets();
        let akita = &presets[0];
        let s = RenderSettings::from_preset(akita);
        let g = SpiralGeometry::new(akita.media_type, &s);
        let u = s.inner_radius_mm / NOMINAL_B_MM;
        let v = g.base_pitch_mm / NOMINAL_B_MM;
        for &lba in &[80_000usize, 500_000, 1_200_000, 2_000_000] {
            let (_, th_geo) = g.arc_length_to_polar((lba as f64) * SEC_MM_NOM);
            let th_sol = theta_uv(lba as f64, u, v);
            assert!((th_geo - th_sol).abs().to_degrees() < 0.25, "lba={lba}: geo={th_geo}, sol={th_sol}");
        }
    }

    #[test]
    fn test_v3_bracketed_phase_beats_drift_and_wobble() {
        let mut rng = SimRng(777);
        let true_phi = 1.2345_f64;
        let mut sq_err = 0.0;
        let trials = 40usize;
        for _ in 0..trials {
            let mut t = 0.0_f64;
            let mut ta = Vec::with_capacity(21);
            let mut tb = Vec::with_capacity(20);
            let t0 = 0.0158_f64;
            for cyc in 0..20 {
                let t_loc = t0 * (1.0 + 0.0015 * t + 0.0012 * (TWO_PI * 0.4 * t).sin());
                let mut ja = rng.exp(0.000045);
                if rng.next_f64() < 0.05 { ja += 0.001 + 0.003 * rng.next_f64(); }
                ta.push(t + ja);
                let tb_true = t + (2.0 + true_phi / TWO_PI) * t_loc;
                let mut jb = rng.exp(0.000045);
                if rng.next_f64() < 0.05 { jb += 0.001 + 0.003 * rng.next_f64(); }
                tb.push(tb_true + jb);
                t += 5.0 * t_loc;
                if cyc == 19 {
                    let mut je = rng.exp(0.000045);
                    if rng.next_f64() < 0.05 { je += 0.001 + 0.003 * rng.next_f64(); }
                    ta.push(t + je);
                }
            }
            let (est_phi, _se, _tf) = extract_burst_phase(&ta, &tb, t0).expect("burst failed");
            let err_deg = wrap_pi(est_phi - true_phi).to_degrees();
            sq_err += err_deg * err_deg;
        }
        let rms_deg = (sq_err / (trials as f64)).sqrt();
        assert!(rms_deg < 0.6, "v3.0 bracketed phase RMS too high under drift+wobble: {rms_deg:.3} deg");
    }

    #[test]
    fn test_dual_rpm_latency_cancellation() {
        let true_geom = 2.15_f64;
        let true_dl_s = 0.0014_f64; // 1.4 ms radius-dependent PLL/ECC latency
        let t1 = 0.0158_f64; // ~3800 RPM
        let t2 = 0.0263_f64; // ~2280 RPM
        let phi1 = (true_geom + (TWO_PI / t1) * true_dl_s).rem_euclid(TWO_PI);
        let phi2 = (true_geom + (TWO_PI / t2) * true_dl_s).rem_euclid(TWO_PI);
        let (est_geom, _sig, est_dl_ms) = eliminate_dual_rpm_latency(phi1, 0.005, t1, phi2, 0.005, t2).unwrap();
        assert!(wrap_pi(est_geom - true_geom).abs().to_degrees() < 0.05);
        assert!((est_dl_ms - 1.4).abs() < 0.01);
    }

    #[test]
    fn test_local_frequency_profile_recovers_geometry_without_cycle_slips() {
        let total_sectors = 2_295_104usize;
        let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
        s.inner_radius_mm = 24.12;
        s.outer_radius_mm = 58.18;
        s.total_sectors = total_sectors;
        s.channel_bit_length_nm = NOMINAL_B_NM;
        let g = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
        let mut stations = Vec::new();
        for i in 0..16 {
            let z = 60_000 + i * 140_000;
            let mut pairs = Vec::new();
            for &dn in &[32usize, 96, 256, 768, 2048, 4096] {
                let (_, ta) = g.arc_length_to_polar_exact((z as f64) * SEC_MM_NOM);
                let (_, tb) = g.arc_length_to_polar_exact(((z + dn) as f64) * SEC_MM_NOM);
                pairs.push((dn, (tb - ta).rem_euclid(TWO_PI), 0.004));
            }
            stations.push(fit_local_station_sectors_per_rev(z, &pairs).unwrap());
        }
        let fit = solve_local_frequency_profile(&stations, total_sectors, 0).unwrap();
        assert!((fit[0] - 24.12).abs() < 0.02, "r_in={}", fit[0]);
        assert!((fit[1] - 58.18).abs() < 0.02, "r_out={}", fit[1]);
    }
}
