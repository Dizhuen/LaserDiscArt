use crate::geometry::SpiralGeometry;
use crate::imaging::SourcePhoto;
use crate::models::{DiscMediaType, RenderSettings};

#[derive(Debug, Clone)]
pub struct VisualCalibrationUpdate {
    pub inner_radius_mm: f64,
    pub outer_radius_mm: f64,
    pub pitch_um: f64,
    pub pitch_linear: f64,
    pub pitch_quadratic: f64,
    pub pitch_cubic: f64,
    pub phase_corr_knots: Vec<(f64, f64)>,
    pub max_input_drift_deg: f64,
    pub poly_residual_rms_deg: f64,
    pub final_residual_rms_deg: f64,
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct PhotoRingDetection {
    pub u: f64,
    pub angle_deg: f64,
    pub confidence: f64,
}

#[derive(Debug, Clone)]
pub struct PhotoTraceResult {
    pub rings: Vec<PhotoRingDetection>,
    pub drift_knots: Vec<(f64, f64)>,
    pub mean_confidence: f64,
    pub summary: String,
}

pub fn fit_circle_3_points(p1: (f64, f64), p2: (f64, f64), p3: (f64, f64)) -> Option<(f64, f64, f64)> {
    let (x1, y1) = p1;
    let (x2, y2) = p2;
    let (x3, y3) = p3;
    let d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
    if d.abs() < 1e-6 { return None; }
    let a1 = x1 * x1 + y1 * y1;
    let a2 = x2 * x2 + y2 * y2;
    let a3 = x3 * x3 + y3 * y3;
    let cx = (a1 * (y2 - y3) + a2 * (y3 - y1) + a3 * (y1 - y2)) / d;
    let cy = (a1 * (x3 - x2) + a2 * (x1 - x3) + a3 * (x2 - x1)) / d;
    let r = ((cx - x1).powi(2) + (cy - y1).powi(2)).sqrt();
    if r.is_finite() && r > 1e-4 { Some((cx, cy, r)) } else { None }
}

pub fn apply_pitch_sweep_selection(
    media_type: DiscMediaType,
    current: &RenderSettings,
    best_ring_1_to_8: f64,
    sweep_span_pct: f64,
) -> VisualCalibrationUpdate {
    let frac = ((best_ring_1_to_8.clamp(1.0, 8.0) - 4.5) / 3.5) * (sweep_span_pct.clamp(0.01, 2.0) / 100.0);
    let r_in = current.inner_radius_mm;
    let r_out_old = current.outer_radius_mm;
    let area_term = (r_out_old * r_out_old - r_in * r_in).max(100.0);
    let r_out_new = (r_in * r_in + area_term / (1.0 + frac)).sqrt().clamp(r_in + 5.0, 59.45);
    let mut next = current.clone();
    next.outer_radius_mm = r_out_new;
    let geo = SpiralGeometry::new(media_type, &next);
    let total_turns_shift = frac * geo.estimated_turns();
    let summary = format!(
        "Этап 2A (Веер шага): кольцо {:.2} → поправка шага {:+.4}% ({:+.1} витков), r_out: {:.5} → {:.5} мм, шаг {:.5} мкм",
        best_ring_1_to_8, frac * 100.0, total_turns_shift, r_out_old, r_out_new, geo.avg_pitch_um()
    );
    VisualCalibrationUpdate {
        inner_radius_mm: r_in, outer_radius_mm: r_out_new, pitch_um: geo.avg_pitch_um(),
        pitch_linear: next.pitch_linear, pitch_quadratic: next.pitch_quadratic, pitch_cubic: next.pitch_cubic,
        phase_corr_knots: next.phase_corr_knots, max_input_drift_deg: total_turns_shift.abs() * 360.0,
        poly_residual_rms_deg: 0.0, final_residual_rms_deg: 0.0, summary,
    }
}

fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..n {
            if a[r][col].abs() > max_v { max_v = a[r][col].abs(); piv = r; }
        }
        if max_v < 1e-18 { return None; }
        if piv != col { a.swap(col, piv); b.swap(col, piv); }
        let diag = a[col][col];
        for r in (col + 1)..n {
            let f = a[r][col] / diag;
            for c in col..n { a[r][c] -= f * a[col][c]; }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for c in (r + 1)..n { s -= a[r][c] * x[c]; }
        x[r] = s / a[r][r];
    }
    Some(x)
}

pub fn solve_visual_phase_correction(
    media_type: DiscMediaType,
    current: &RenderSettings,
    raw_obs_knots: &[(f64, f64)],
    absorb_into_poly: bool,
) -> Result<VisualCalibrationUpdate, String> {
    if raw_obs_knots.len() < 2 {
        return Err("Нужно минимум 2 радиальные контрольные точки (например, центр и край).".to_string());
    }
    let mut obs: Vec<(f64, f64)> = raw_obs_knots.iter().map(|&(u, d)| (u.clamp(0.0, 1.0), d)).collect();
    obs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut clean: Vec<(f64, f64)> = Vec::with_capacity(obs.len());
    for (u, d) in obs {
        if let Some(last) = clean.last_mut() {
            if (u - last.0).abs() < 0.015 { last.1 = 0.5 * (last.1 + d); continue; }
        }
        clean.push((u, d));
    }
    if clean.len() < 2 { return Err("Контрольные точки слишком близки по радиусу.".to_string()); }

    let base_deg = clean[0].1;
    let mut rel_obs: Vec<(f64, f64)> = clean.iter().map(|&(u, d)| (u, d - base_deg)).collect();
    if rel_obs[0].0 > 0.02 { rel_obs.insert(0, (0.0, 0.0)); }
    let max_input_drift_deg = rel_obs.iter().map(|x| x.1.abs()).fold(0.0_f64, f64::max);

    let cur_geo = SpiralGeometry::new(media_type, current);
    let th0_cur = cur_geo.theta_at_u(0.0);
    let sample_n = rel_obs.len();
    let mut sample_u = Vec::with_capacity(sample_n);
    let mut target_theta_rel_rad = Vec::with_capacity(sample_n);
    for &(u, obs_deg) in &rel_obs {
        sample_u.push(u);
        target_theta_rel_rad.push((cur_geo.theta_at_u(u) - th0_cur) + obs_deg.to_radians());
    }

    let mut best = current.clone();
    best.phase_corr_knots.clear();

    if absorb_into_poly {
        let n_params = if clean.len() >= 5 { 4 } else if clean.len() >= 3 { 3 } else { 2 };
        let mut p = [best.outer_radius_mm, best.pitch_linear, best.pitch_quadratic, best.pitch_cubic];
        let step_h = [1e-4, 1e-6, 1e-6, 1e-6];
        let mut lambda = 1e-3_f64;

        let eval_res = |pv: &[f64; 4]| -> Vec<f64> {
            let mut tmp = best.clone();
            tmp.outer_radius_mm = pv[0].clamp(tmp.inner_radius_mm + 5.0, 59.45);
            tmp.pitch_linear = pv[1].clamp(-0.15, 0.15);
            tmp.pitch_quadratic = pv[2].clamp(-0.15, 0.15);
            tmp.pitch_cubic = pv[3].clamp(-0.15, 0.15);
            tmp.phase_corr_knots.clear();
            let g = SpiralGeometry::new(media_type, &tmp);
            let t0 = g.theta_at_u(0.0);
            sample_u.iter().enumerate().map(|(i, &u)| (g.theta_at_u(u) - t0) - target_theta_rel_rad[i]).collect()
        };

        let mut res = eval_res(&p);
        let mut cost: f64 = res.iter().map(|r| r * r).sum();

        for _iter in 0..60 {
            let mut jac = vec![vec![0.0_f64; n_params]; sample_n];
            for j in 0..n_params {
                let mut pp = p; pp[j] += step_h[j];
                let mut pm = p; pm[j] -= step_h[j];
                let rp = eval_res(&pp);
                let rm = eval_res(&pm);
                let inv_2h = 0.5 / step_h[j];
                for i in 0..sample_n { jac[i][j] = (rp[i] - rm[i]) * inv_2h; }
            }
            let mut jtj = vec![vec![0.0_f64; n_params]; n_params];
            let mut jtr = vec![0.0_f64; n_params];
            for i in 0..sample_n {
                for a in 0..n_params {
                    jtr[a] -= jac[i][a] * res[i];
                    for b in 0..n_params { jtj[a][b] += jac[i][a] * jac[i][b]; }
                }
            }
            for a in 0..n_params { jtj[a][a] += lambda * jtj[a][a].max(1e-12); }
            let dp = match solve_linear_system(jtj, jtr) {
                Some(v) => v,
                None => { lambda *= 10.0; continue; }
            };
            let mut cand = p;
            for j in 0..n_params { cand[j] += dp[j]; }
            cand[0] = cand[0].clamp(best.inner_radius_mm + 5.0, 59.45);
            for j in 1..4 { cand[j] = cand[j].clamp(-0.15, 0.15); }
            let cand_res = eval_res(&cand);
            let cand_cost: f64 = cand_res.iter().map(|r| r * r).sum();
            if cand_cost < cost {
                p = cand;
                res = cand_res;
                let imp = (cost - cand_cost) / cost.max(1e-18);
                cost = cand_cost;
                lambda = (lambda * 0.35).max(1e-9);
                if imp < 1e-9 { break; }
            } else {
                lambda = (lambda * 5.0).min(1e9);
            }
        }
        best.outer_radius_mm = p[0];
        best.pitch_linear = p[1];
        best.pitch_quadratic = p[2];
        best.pitch_cubic = p[3];
    }

    let poly_geo = SpiralGeometry::new(media_type, &best);
    let th0_poly = poly_geo.theta_at_u(0.0);
    let mut sq_poly = 0.0_f64;
    let mut spline_knots = Vec::with_capacity(sample_n);
    for idx in 0..sample_n {
        let u = sample_u[idx];
        let err_deg = (target_theta_rel_rad[idx] - (poly_geo.theta_at_u(u) - th0_poly)).to_degrees();
        sq_poly += err_deg * err_deg;
        spline_knots.push((u, err_deg));
    }
    let poly_residual_rms_deg = (sq_poly / (sample_n as f64)).sqrt();
    let final_knots = if poly_residual_rms_deg > 0.05 { spline_knots } else { Vec::new() };
    best.phase_corr_knots = final_knots.clone();

    let final_geo = SpiralGeometry::new(media_type, &best);
    let th0_final = final_geo.theta_at_u(0.0);
    let mut sq_final = 0.0_f64;
    for i in 0..sample_n {
        let u = sample_u[i];
        let err_deg = (target_theta_rel_rad[i] - (final_geo.theta_at_u(u) - th0_final)).to_degrees();
        sq_final += err_deg * err_deg;
    }
    let final_residual_rms_deg = (sq_final / (sample_n as f64)).sqrt();
    let summary = format!(
        "Визуальная калибровка применена: сдвиг {:.1}° → остаток полинома {:.2}° → итог со сплайном {:.3}° (r_out={:.5} мм, шаг {:.5} мкм)",
        max_input_drift_deg, poly_residual_rms_deg, final_residual_rms_deg, best.outer_radius_mm, final_geo.avg_pitch_um()
    );

    Ok(VisualCalibrationUpdate {
        inner_radius_mm: best.inner_radius_mm, outer_radius_mm: best.outer_radius_mm, pitch_um: final_geo.avg_pitch_um(),
        pitch_linear: best.pitch_linear, pitch_quadratic: best.pitch_quadratic, pitch_cubic: best.pitch_cubic,
        phase_corr_knots: final_knots, max_input_drift_deg, poly_residual_rms_deg, final_residual_rms_deg, summary,
    })
}

#[inline]
fn sample_photo_luma(photo: &SourcePhoto, fx: f64, fy: f64) -> f64 {
    let w = photo.width as isize;
    let h = photo.height as isize;
    if w <= 1 || h <= 1 { return 0.0; }
    let x0 = (fx.floor() as isize).clamp(0, w - 1);
    let y0 = (fy.floor() as isize).clamp(0, h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = (fx - x0 as f64).clamp(0.0, 1.0);
    let ty = (fy - y0 as f64).clamp(0.0, 1.0);
    let luma = |x: isize, y: isize| -> f64 {
        let i = ((y as usize) * photo.width + (x as usize)) * 4;
        0.2126 * photo.rgba[i] as f64 + 0.7152 * photo.rgba[i + 1] as f64 + 0.0722 * photo.rgba[i + 2] as f64
    };
    let l0 = luma(x0, y0) * (1.0 - tx) + luma(x1, y0) * tx;
    let l1 = luma(x0, y1) * (1.0 - tx) + luma(x1, y1) * tx;
    l0 * (1.0 - ty) + l1 * ty
}

pub fn auto_trace_spokes_from_photo(
    photo: &SourcePhoto,
    cx_px: f64,
    cy_px: f64,
    r_out_px: f64,
    r_in_ratio: f64,
    num_rings: usize,
    harmonic_m: usize,
) -> Result<PhotoTraceResult, String> {
    if r_out_px < 40.0 || photo.width < 64 || photo.height < 64 {
        return Err("Слишком маленький радиус диска на фото (выровняйте круг по краю диска).".to_string());
    }
    let rings_n = num_rings.clamp(5, 24);
    let m = harmonic_m.max(1) as f64;
    let r_in_px = r_out_px * r_in_ratio.clamp(0.25, 0.60);
    let span_px = (r_out_px - r_in_px).max(10.0);
    const THETA_SAMPLES: usize = 720;

    let mut detections = Vec::with_capacity(rings_n);
    for ri in 0..rings_n {
        let u = 0.06 + 0.88 * (ri as f64) / ((rings_n - 1) as f64);
        let r_center = r_in_px + u * span_px;
        let band = (span_px / (rings_n as f64)) * 0.28;
        let mut prof = [0.0_f64; THETA_SAMPLES];
        let mut mean = 0.0_f64;
        for ti in 0..THETA_SAMPLES {
            let th = (ti as f64) * std::f64::consts::TAU / (THETA_SAMPLES as f64);
            let (ct, st) = (th.cos(), th.sin());
            let mut acc = 0.0;
            for sub in -2..=2 {
                let r = r_center + (sub as f64) * 0.5 * band;
                acc += sample_photo_luma(photo, cx_px + r * ct, cy_px + r * st);
            }
            let v = acc * 0.2;
            prof[ti] = v;
            mean += v;
        }
        mean /= THETA_SAMPLES as f64;
        let (mut re, mut im, mut ac_energy) = (0.0_f64, 0.0_f64, 0.0_f64);
        for ti in 0..THETA_SAMPLES {
            let v = prof[ti] - mean;
            ac_energy += v * v;
            let ang = m * (ti as f64) * std::f64::consts::TAU / (THETA_SAMPLES as f64);
            re += v * ang.cos();
            im -= v * ang.sin();
        }
        let mag = (re * re + im * im).sqrt();
        let denom = ((THETA_SAMPLES as f64) * 0.5 * ac_energy).sqrt().max(1e-6);
        let conf = (mag / denom).clamp(0.0, 1.0);
        let peak_deg = (-im).atan2(re).to_degrees() / m;
        detections.push(PhotoRingDetection { u, angle_deg: peak_deg, confidence: conf });
    }

    let period = 360.0 / m;
    let half_p = period * 0.5;
    let mut unwrapped = Vec::with_capacity(rings_n);
    let mut prev = detections[0].angle_deg;
    unwrapped.push(prev);
    for ri in 1..rings_n {
        let mut d = detections[ri].angle_deg - prev;
        while d > half_p { d -= period; }
        while d < -half_p { d += period; }
        prev += d;
        unwrapped.push(prev);
    }
    let base = unwrapped[0];
    let mut drift_knots = Vec::with_capacity(rings_n + 2);
    drift_knots.push((0.0, 0.0));
    for ri in 0..rings_n { drift_knots.push((detections[ri].u, unwrapped[ri] - base)); }
    let last_drift = drift_knots.last().map(|x| x.1).unwrap_or(0.0);
    drift_knots.push((1.0, last_drift));
    let mean_conf = detections.iter().map(|d| d.confidence).sum::<f64>() / (rings_n as f64);
    let summary = format!(
        "Авто-трекинг фото ({rings_n} колец, m={}): обнаружен суммарный сдвиг {:+.1}° (уверенность {:.0}%)",
        harmonic_m, last_drift, mean_conf * 100.0
    );
    Ok(PhotoTraceResult { rings: detections, drift_knots, mean_confidence: mean_conf, summary })
}

pub fn format_phase_knots(knots: &[(f64, f64)]) -> String {
    knots.iter().map(|(u, d)| format!("{u:.4}:{d:.4}")).collect::<Vec<_>>().join(";")
}

pub fn parse_phase_knots(raw: &str) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for part in raw.split(';') {
        if let Some((us, ds)) = part.trim().split_once(':') {
            if let (Ok(u), Ok(d)) = (us.trim().parse::<f64>(), ds.trim().parse::<f64>()) {
                if u.is_finite() && d.is_finite() { out.push((u.clamp(0.0, 1.0), d)); }
            }
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::builtin_presets;

    #[test]
    fn test_visual_closed_loop_eliminates_severe_clockwise_shear_and_stamper_wave() {
        let arita = &builtin_presets()[0];
        let model_init = RenderSettings::from_preset(arita);
        let mut true_disc = model_init.clone();
        true_disc.outer_radius_mm -= 0.065;
        true_disc.pitch_linear = 0.00045;
        true_disc.pitch_quadratic = -0.00030;
        true_disc.phase_corr_knots = vec![(0.0, 0.0), (0.25, 11.0), (0.5, -8.5), (0.75, 14.0), (1.0, 0.0)];

        let geo_true = SpiralGeometry::new(arita.media_type, &true_disc);
        let geo_init = SpiralGeometry::new(arita.media_type, &model_init);
        let mut obs = Vec::new();
        let (th0_true, th0_init) = (geo_true.theta_at_u(0.0), geo_init.theta_at_u(0.0));
        for i in 0..=8 {
            let u = (i as f64) / 8.0;
            obs.push((u, ((geo_true.theta_at_u(u) - th0_true) - (geo_init.theta_at_u(u) - th0_init)).to_degrees()));
        }
        assert!(obs.last().unwrap().1.abs() > 500.0);
        let upd = solve_visual_phase_correction(arita.media_type, &model_init, &obs, true).unwrap();
        assert!(upd.final_residual_rms_deg < 0.1);
        let mut corrected = model_init.clone();
        corrected.outer_radius_mm = upd.outer_radius_mm;
        corrected.pitch_linear = upd.pitch_linear;
        corrected.pitch_quadratic = upd.pitch_quadratic;
        corrected.pitch_cubic = upd.pitch_cubic;
        corrected.phase_corr_knots = upd.phase_corr_knots;
        let geo_corr = SpiralGeometry::new(arita.media_type, &corrected);
        let th0_corr = geo_corr.theta_at_u(0.0);
        for i in 0..=20 {
            let u = (i as f64) / 20.0;
            let err_deg = ((geo_true.theta_at_u(u) - th0_true) - (geo_corr.theta_at_u(u) - th0_corr)).to_degrees();
            assert!(err_deg.abs() < 3.0);
        }
        let mut obs2 = Vec::new();
        for i in 0..=20 {
            let u = (i as f64) / 20.0;
            obs2.push((u, ((geo_true.theta_at_u(u) - th0_true) - (geo_corr.theta_at_u(u) - th0_corr)).to_degrees()));
        }
        let upd2 = solve_visual_phase_correction(arita.media_type, &corrected, &obs2, true).unwrap();
        corrected.outer_radius_mm = upd2.outer_radius_mm;
        corrected.pitch_linear = upd2.pitch_linear;
        corrected.pitch_quadratic = upd2.pitch_quadratic;
        corrected.pitch_cubic = upd2.pitch_cubic;
        corrected.phase_corr_knots = upd2.phase_corr_knots;
        let geo_corr2 = SpiralGeometry::new(arita.media_type, &corrected);
        let th0_corr2 = geo_corr2.theta_at_u(0.0);
        for i in 0..=20 {
            let u = (i as f64) / 20.0;
            let err_deg = ((geo_true.theta_at_u(u) - th0_true) - (geo_corr2.theta_at_u(u) - th0_corr2)).to_degrees();
            assert!(err_deg.abs() < 0.1);
        }
    }

    #[test]
    fn test_photo_auto_tracker_recovers_clockwise_spiral_under_low_contrast_and_glare() {
        let sz = 400usize;
        let mut rgba = vec![0u8; sz * sz * 4];
        let (cx, cy, r_out) = (200.0, 200.0, 180.0);
        let r_in = r_out * 0.41;
        for y in 0..sz {
            for x in 0..sz {
                let (dx, dy) = (x as f64 - cx, y as f64 - cy);
                let r = (dx * dx + dy * dy).sqrt();
                let mut v = 30.0;
                if r >= r_in && r <= r_out {
                    let u = (r - r_in) / (r_out - r_in);
                    let th = dy.atan2(dx) - (42.0 * u * u).to_radians();
                    let spoke = if (4.0 * th).cos() > 0.0 { 10.0 } else { -10.0 };
                    let glare = 40.0 * (dx / r_out) + 25.0 * (dy / r_out);
                    v = (128.0 + spoke + glare).clamp(0.0, 255.0);
                }
                let i = (y * sz + x) * 4;
                rgba[i] = v as u8; rgba[i + 1] = v as u8; rgba[i + 2] = v as u8; rgba[i + 3] = 255;
            }
        }
        let photo = SourcePhoto { width: sz, height: sz, rgba };
        let res = auto_trace_spokes_from_photo(&photo, cx, cy, r_out, 0.41, 10, 4).unwrap();
        let outer_drift = res.drift_knots.last().unwrap().1;
        assert!((outer_drift - 37.0).abs() < 2.0);
    }

    #[test]
    fn test_circle_3_point_fit_and_phase_knots_roundtrip() {
        let (cx, cy, r) = fit_circle_3_points((100.0, 200.0), (300.0, 200.0), (200.0, 300.0)).unwrap();
        assert!((cx - 200.0).abs() < 1e-6 && (cy - 200.0).abs() < 1e-6 && (r - 100.0).abs() < 1e-6);
        let knots = vec![(0.0, 0.0), (0.5, 12.345), (1.0, -4.5)];
        let parsed = parse_phase_knots(&format_phase_knots(&knots));
        assert_eq!(parsed.len(), 3);
        assert!((parsed[1].1 - 12.345).abs() < 1e-3);
    }
}
