use crate::geometry::SpiralGeometry;
use crate::imaging::SourcePhoto;
use crate::models::{DiscMediaType, RenderSettings};

pub const DISC_PHYSICAL_OUTER_RADIUS_MM: f64 = 60.0;

#[derive(Debug, Clone, Copy)]
pub struct EllipseFit {
    pub cx: f64,
    pub cy: f64,
    pub a: f64,
    pub b: f64,
    pub rot_rad: f64,
}

impl EllipseFit {
    pub fn from_circle(cx: f64, cy: f64, r: f64) -> Self {
        Self { cx, cy, a: r.max(1.0), b: r.max(1.0), rot_rad: 0.0 }
    }

    #[inline]
    pub fn disc_polar_to_photo_px(&self, r_mm: f64, theta_rad: f64) -> (f64, f64) {
        let frac = r_mm / DISC_PHYSICAL_OUTER_RADIUS_MM;
        let dx_flat = frac * theta_rad.cos();
        let dy_flat = frac * theta_rad.sin();
        let (sa, ca) = self.rot_rad.sin_cos();
        let p_major = dx_flat * ca + dy_flat * sa;
        let p_minor = -dx_flat * sa + dy_flat * ca;
        let sx = self.a * p_major;
        let sy = self.b * p_minor;
        (self.cx + sx * ca - sy * sa, self.cy + sx * sa + sy * ca)
    }

    #[inline]
    pub fn photo_px_to_disc_mm(&self, px: f64, py: f64) -> (f64, f64) {
        let dx = px - self.cx;
        let dy = py - self.cy;
        let (sa, ca) = self.rot_rad.sin_cos();
        let p_major = (dx * ca + dy * sa) / self.a.max(1e-6);
        let p_minor = (-dx * sa + dy * ca) / self.b.max(1e-6);
        let x_mm = DISC_PHYSICAL_OUTER_RADIUS_MM * (p_major * ca - p_minor * sa);
        let y_mm = DISC_PHYSICAL_OUTER_RADIUS_MM * (p_major * sa + p_minor * ca);
        (x_mm, y_mm)
    }
}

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

pub fn fit_ellipse_points(pts: &[(f64, f64)]) -> Option<EllipseFit> {
    let n = pts.len();
    if n < 3 {
        return None;
    }
    if n < 5 {
        let (cx, cy, r) = fit_circle_3_points(pts[0], pts[1], pts[2])?;
        return Some(EllipseFit::from_circle(cx, cy, r));
    }

    let mx = pts.iter().map(|p| p.0).sum::<f64>() / (n as f64);
    let my = pts.iter().map(|p| p.1).sum::<f64>() / (n as f64);
    let scale = (pts.iter().map(|p| (p.0 - mx).powi(2) + (p.1 - my).powi(2)).sum::<f64>() / (n as f64))
        .sqrt()
        .max(1.0);

    let mut ata = vec![vec![0.0_f64; 5]; 5];
    let mut atb = vec![0.0_f64; 5];
    for &(px, py) in pts {
        let x = (px - mx) / scale;
        let y = (py - my) / scale;
        let row = [x * x, x * y, y * y, x, y];
        for r in 0..5 {
            atb[r] += row[r];
            for c in 0..5 {
                ata[r][c] += row[r] * row[c];
            }
        }
    }
    for r in 0..5 {
        ata[r][r] += 1e-10;
    }

    let sol = match solve_linear_system(ata, atb) {
        Some(v) => v,
        None => {
            let (cx, cy, r) = fit_circle_3_points(pts[0], pts[n / 2], pts[n - 1])?;
            return Some(EllipseFit::from_circle(cx, cy, r));
        }
    };

    let (mut ca, mut cb, mut cc, mut cd, mut ce, mut cf) = (sol[0], sol[1], sol[2], sol[3], sol[4], -1.0);
    if ca < 0.0 {
        ca = -ca; cb = -cb; cc = -cc; cd = -cd; ce = -ce; cf = -cf;
    }
    let denom = 4.0 * ca * cc - cb * cb;
    if denom <= 1e-9 || ca <= 0.0 || cc <= 0.0 {
        let (cx, cy, r) = fit_circle_3_points(pts[0], pts[n / 2], pts[n - 1])?;
        return Some(EllipseFit::from_circle(cx, cy, r));
    }

    let x0 = (cb * ce - 2.0 * cc * cd) / denom;
    let y0 = (cb * cd - 2.0 * ca * ce) / denom;
    let val_c = ca * x0 * x0 + cb * x0 * y0 + cc * y0 * y0 + cd * x0 + ce * y0 + cf;
    let rhs_c = -val_c;
    if rhs_c <= 1e-9 {
        let (cx, cy, r) = fit_circle_3_points(pts[0], pts[n / 2], pts[n - 1])?;
        return Some(EllipseFit::from_circle(cx, cy, r));
    }

    let tr = ca + cc;
    let diff = ca - cc;
    let rad = (diff * diff + cb * cb).sqrt();
    let lam1 = 0.5 * (tr - rad);
    let lam2 = 0.5 * (tr + rad);
    if lam1 <= 1e-9 || lam2 <= 1e-9 {
        let (cx, cy, r) = fit_circle_3_points(pts[0], pts[n / 2], pts[n - 1])?;
        return Some(EllipseFit::from_circle(cx, cy, r));
    }

    let a_axis = (rhs_c / lam1).sqrt() * scale;
    let b_axis = (rhs_c / lam2).sqrt() * scale;
    if !a_axis.is_finite() || !b_axis.is_finite() || b_axis < 10.0 || (a_axis / b_axis) > 2.5 {
        let (cx, cy, r) = fit_circle_3_points(pts[0], pts[n / 2], pts[n - 1])?;
        return Some(EllipseFit::from_circle(cx, cy, r));
    }

    let rot_rad = 0.5 * (-cb).atan2(cc - ca);
    Some(EllipseFit {
        cx: mx + x0 * scale,
        cy: my + y0 * scale,
        a: a_axis,
        b: b_axis,
        rot_rad,
    })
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
    let r_out_new = (r_in * r_in + area_term * (1.0 + frac)).sqrt().clamp(r_in + 5.0, 59.45);
    let mut next = current.clone();
    next.outer_radius_mm = r_out_new;
    let geo = SpiralGeometry::new(media_type, &next);
    let total_turns_shift = -frac * geo.estimated_turns();
    let summary = format!(
        "Этап 2A (Веер шага v7.0): кольцо {:.2} → поправка шага {:+.4}% ({:+.1} витков), r_out: {:.5} → {:.5} мм, шаг {:.5} мкм",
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
            if (u - last.0).abs() < 0.012 { last.1 = 0.5 * (last.1 + d); continue; }
        }
        clean.push((u, d));
    }
    if clean.len() < 2 { return Err("Контрольные точки слишком близки по радиусу.".to_string()); }

    let base_deg = clean[0].1;
    let mut rel_obs: Vec<(f64, f64)> = clean.iter().map(|&(u, d)| (u, d - base_deg)).collect();
    if rel_obs[0].0 > 0.02 { rel_obs.insert(0, (0.0, 0.0)); }
    let max_input_drift_deg = rel_obs.iter().map(|x| x.1.abs()).fold(0.0_f64, f64::max);

    let cur_geo = SpiralGeometry::new(media_type, current);
    let th0_cur = cur_geo.arc_length_to_polar_exact(0.0).1;
    let sample_n = rel_obs.len();
    let mut sample_l_mm = Vec::with_capacity(sample_n);
    let mut target_theta_rel_rad = Vec::with_capacity(sample_n);
    for &(u, obs_deg) in &rel_obs {
        let l_mm = cur_geo.arc_length_at_u(u);
        let th_l = cur_geo.arc_length_to_polar_exact(l_mm).1;
        sample_l_mm.push(l_mm);
        target_theta_rel_rad.push((th_l - th0_cur) + obs_deg.to_radians());
    }

    let mut best = current.clone();
    best.phase_corr_knots.clear();

    if absorb_into_poly {
        let n_params = if clean.len() >= 6 {
            5
        } else if clean.len() >= 4 {
            4
        } else if clean.len() >= 3 {
            3
        } else {
            1
        };
        let r_in_init = best.inner_radius_mm;
        let mut p = [
            best.outer_radius_mm,
            best.pitch_linear,
            best.pitch_quadratic,
            best.pitch_cubic,
            best.inner_radius_mm,
        ];
        let step_h = [1e-4, 1e-6, 1e-6, 1e-6, 1e-4];
        let reg_w = [0.0_f64, 5e2, 2e3, 6e3, 0.25];
        let mut lambda = 1e-3_f64;

        let eval_res = |pv: &[f64; 5]| -> Vec<f64> {
            let mut tmp = best.clone();
            tmp.inner_radius_mm = pv[4].clamp(21.5, 26.5);
            tmp.outer_radius_mm = pv[0].clamp(tmp.inner_radius_mm + 5.0, 59.45);
            tmp.pitch_linear = pv[1].clamp(-0.15, 0.15);
            tmp.pitch_quadratic = pv[2].clamp(-0.15, 0.15);
            tmp.pitch_cubic = pv[3].clamp(-0.15, 0.15);
            tmp.phase_corr_knots.clear();
            let g = SpiralGeometry::new(media_type, &tmp);
            let t0 = g.arc_length_to_polar_exact(0.0).1;
            sample_l_mm
                .iter()
                .enumerate()
                .map(|(i, &l_mm)| (g.arc_length_to_polar_exact(l_mm).1 - t0) - target_theta_rel_rad[i])
                .collect()
        };

        let eval_cost = |res_v: &[f64], pv: &[f64; 5]| -> f64 {
            let data_c: f64 = res_v.iter().map(|r| r * r).sum();
            let reg_c = reg_w[1] * pv[1] * pv[1]
                + reg_w[2] * pv[2] * pv[2]
                + reg_w[3] * pv[3] * pv[3]
                + reg_w[4] * (pv[4] - r_in_init).powi(2);
            data_c + reg_c
        };

        let mut res = eval_res(&p);
        let mut cost = eval_cost(&res, &p);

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
            for a in 0..n_params {
                let pen_val = if a == 4 { p[4] - r_in_init } else { p[a] };
                jtj[a][a] += reg_w[a] + lambda * jtj[a][a].max(1e-12);
                jtr[a] -= reg_w[a] * pen_val;
            }
            let dp = match solve_linear_system(jtj, jtr) {
                Some(v) => v,
                None => { lambda *= 10.0; continue; }
            };
            let mut cand = p;
            for j in 0..n_params { cand[j] += dp[j]; }
            cand[4] = cand[4].clamp(21.5, 26.5);
            cand[0] = cand[0].clamp(cand[4] + 5.0, 59.45);
            for j in 1..4 { cand[j] = cand[j].clamp(-0.15, 0.15); }
            let cand_res = eval_res(&cand);
            let cand_cost = eval_cost(&cand_res, &cand);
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
        best.inner_radius_mm = p[4];
        best.outer_radius_mm = p[0];
        best.pitch_linear = p[1];
        best.pitch_quadratic = p[2];
        best.pitch_cubic = p[3];
    }

    let poly_geo = SpiralGeometry::new(media_type, &best);
    let th0_poly = poly_geo.arc_length_to_polar_exact(0.0).1;
    let span_poly = (poly_geo.r_out - poly_geo.r_in).max(1.0);
    let mut sq_poly = 0.0_f64;
    let mut spline_knots = Vec::with_capacity(sample_n);
    for idx in 0..sample_n {
        let (r_l, th_l) = poly_geo.arc_length_to_polar_exact(sample_l_mm[idx]);
        let u_l = ((r_l - poly_geo.r_in) / span_poly).clamp(0.0, 1.0);
        let err_deg = (target_theta_rel_rad[idx] - (th_l - th0_poly)).to_degrees();
        sq_poly += err_deg * err_deg;
        spline_knots.push((u_l, err_deg));
    }
    let poly_residual_rms_deg = (sq_poly / (sample_n as f64)).sqrt();
    let final_knots = if poly_residual_rms_deg > 0.05 { spline_knots } else { Vec::new() };
    best.phase_corr_knots = final_knots.clone();

    let final_geo = SpiralGeometry::new(media_type, &best);
    let th0_final = final_geo.arc_length_to_polar_exact(0.0).1;
    let mut sq_final = 0.0_f64;
    for i in 0..sample_n {
        let th_l = final_geo.arc_length_to_polar_exact(sample_l_mm[i]).1;
        let err_deg = (target_theta_rel_rad[i] - (th_l - th0_final)).to_degrees();
        sq_final += err_deg * err_deg;
    }
    let final_residual_rms_deg = (sq_final / (sample_n as f64)).sqrt();
    let summary = format!(
        "Калибровка v7.0 применена: сдвиг {:.1}° → остаток полинома {:.2}° → итог {:.3}° (r_in={:.4}, r_out={:.5} мм, шаг {:.5} мкм)",
        max_input_drift_deg, poly_residual_rms_deg, final_residual_rms_deg, best.inner_radius_mm, best.outer_radius_mm, final_geo.avg_pitch_um()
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

fn sample_ring_dft_glare_free(
    photo: &SourcePhoto,
    ellipse: &EllipseFit,
    r_center_mm: f64,
    band_half_mm: f64,
    harmonic_m: usize,
) -> (f64, f64) {
    const THETA_SAMPLES: usize = 720;
    let mut prof = [0.0_f64; THETA_SAMPLES];
    let mut mean = 0.0_f64;
    for ti in 0..THETA_SAMPLES {
        let th = (ti as f64) * std::f64::consts::TAU / (THETA_SAMPLES as f64);
        let mut acc = 0.0;
        for sub in -2..=2 {
            let r_mm = (r_center_mm + (sub as f64) * 0.5 * band_half_mm).clamp(15.0, 59.8);
            let (fx, fy) = ellipse.disc_polar_to_photo_px(r_mm, th);
            acc += sample_photo_luma(photo, fx, fy);
        }
        let v = acc * 0.2;
        prof[ti] = v;
        mean += v;
    }
    mean /= THETA_SAMPLES as f64;

    let (mut g_re, mut g_im) = (0.0_f64, 0.0_f64);
    for ti in 0..THETA_SAMPLES {
        let th = (ti as f64) * std::f64::consts::TAU / (THETA_SAMPLES as f64);
        let v = prof[ti] - mean;
        g_re += v * th.cos();
        g_im += v * th.sin();
    }
    let scale1 = 2.0 / (THETA_SAMPLES as f64);
    g_re *= scale1;
    g_im *= scale1;

    let m = harmonic_m.max(1) as f64;
    let (mut re, mut im, mut ac_energy) = (0.0_f64, 0.0_f64, 0.0_f64);
    for ti in 0..THETA_SAMPLES {
        let th = (ti as f64) * std::f64::consts::TAU / (THETA_SAMPLES as f64);
        let v = (prof[ti] - mean) - (g_re * th.cos() + g_im * th.sin());
        ac_energy += v * v;
        let ang = m * th;
        re += v * ang.cos();
        im -= v * ang.sin();
    }
    let mag = (re * re + im * im).sqrt();
    let denom = ((THETA_SAMPLES as f64) * 0.5 * ac_energy).sqrt().max(1e-6);
    let conf = (mag / denom).clamp(0.0, 1.0);
    let peak_deg = (-im).atan2(re).to_degrees() / m;
    (peak_deg, conf)
}

pub fn auto_trace_vernier_from_photo(
    photo: &SourcePhoto,
    ellipse: &EllipseFit,
    r_in_mm: f64,
    r_out_mm: f64,
) -> Result<PhotoTraceResult, String> {
    if ellipse.b < 40.0 || photo.width < 64 || photo.height < 64 {
        return Err("Слишком маленький радиус диска на фото (выровняйте эллипс по внешнему краю 120 мм).".to_string());
    }
    let span_mm = (r_out_mm - r_in_mm).max(10.0);
    const NUM_BANDS: usize = 20;
    let band_half_mm = (0.940 * span_mm / (NUM_BANDS as f64)) * 0.26;

    let mut raw_even: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(10);
    let mut raw_odd: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(10);

    for band in 0..NUM_BANDS {
        let u = 0.025 + ((band as f64 + 0.5) / (NUM_BANDS as f64)) * 0.940;
        let r_mm = r_in_mm + u * span_mm;
        if (band & 1) == 0 {
            let (ang_deg, conf) = sample_ring_dft_glare_free(photo, ellipse, r_mm, band_half_mm, 2);
            raw_even.push((band, u, ang_deg, conf));
        } else {
            let (ang_deg, conf) = sample_ring_dft_glare_free(photo, ellipse, r_mm, band_half_mm, 8);
            raw_odd.push((band, u, ang_deg, conf));
        }
    }

    let mut coarse_unwrapped: Vec<(f64, f64, f64)> = Vec::with_capacity(raw_even.len());
    let mut prev = raw_even[0].2;
    coarse_unwrapped.push((raw_even[0].1, prev, raw_even[0].3));
    for i in 1..raw_even.len() {
        let mut d = raw_even[i].2 - prev;
        while d > 90.0 { d -= 180.0; }
        while d < -90.0 { d += 180.0; }
        prev += d;
        coarse_unwrapped.push((raw_even[i].1, prev, raw_even[i].3));
    }

    let eval_coarse = |u_q: f64| -> f64 {
        if u_q <= coarse_unwrapped[0].0 { return coarse_unwrapped[0].1; }
        let last = coarse_unwrapped.len() - 1;
        if u_q >= coarse_unwrapped[last].0 { return coarse_unwrapped[last].1; }
        for i in 0..last {
            let (u0, a0, _) = coarse_unwrapped[i];
            let (u1, a1, _) = coarse_unwrapped[i + 1];
            if u_q >= u0 && u_q <= u1 {
                let t = (u_q - u0) / (u1 - u0).max(1e-9);
                return a0 + t * (a1 - a0);
            }
        }
        coarse_unwrapped[last].1
    };

    let mut all_rings: Vec<PhotoRingDetection> = Vec::with_capacity(NUM_BANDS);
    let mut unwrapped_all: Vec<(f64, f64)> = Vec::with_capacity(NUM_BANDS);
    let base_coarse = coarse_unwrapped[0].1;

    for i in 0..raw_even.len() {
        let (u, ang_u, conf) = coarse_unwrapped[i];
        all_rings.push(PhotoRingDetection { u, angle_deg: ang_u, confidence: conf });
        unwrapped_all.push((u, ang_u - base_coarse));
    }
    for &(_, u, ang_m8, conf) in &raw_odd {
        let coarse_pred = eval_coarse(u);
        let aligned_m8 = ang_m8 + 33.75;
        let mut d = aligned_m8 - coarse_pred;
        while d > 22.5 { d -= 45.0; }
        while d < -22.5 { d += 45.0; }
        let locked_ang = coarse_pred + d;
        all_rings.push(PhotoRingDetection { u, angle_deg: locked_ang, confidence: conf });
        unwrapped_all.push((u, locked_ang - base_coarse));
    }

    all_rings.sort_by(|a, b| a.u.partial_cmp(&b.u).unwrap_or(std::cmp::Ordering::Equal));
    unwrapped_all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let n_u = unwrapped_all.len();
    let d_at_0 = if n_u >= 2 {
        let (u0, y0) = unwrapped_all[0];
        let (u1, y1) = unwrapped_all[1];
        y0 + (y1 - y0) * (0.0 - u0) / (u1 - u0).max(1e-6)
    } else {
        unwrapped_all[0].1
    };
    let mut drift_knots = Vec::with_capacity(NUM_BANDS + 2);
    drift_knots.push((0.0, 0.0));
    for &(u, d) in &unwrapped_all {
        drift_knots.push((u, d - d_at_0));
    }
    let last_drift = if n_u >= 2 {
        let (ua, ya) = unwrapped_all[n_u - 2];
        let (ub, yb) = unwrapped_all[n_u - 1];
        (yb + (yb - ya) * (1.0 - ub) / (ub - ua).max(1e-6)) - d_at_0
    } else {
        drift_knots.last().map(|x| x.1).unwrap_or(0.0)
    };
    drift_knots.push((1.0, last_drift));

    let mean_conf = all_rings.iter().map(|d| d.confidence).sum::<f64>() / (all_rings.len() as f64);
    let summary = format!(
        "Авто-трекинг Vernier v7.0 (20 полос m=2+m=8, эллипс a/b={:.3}): суммарный сдвиг {:+.1}° (уверенность {:.0}%)",
        ellipse.a / ellipse.b.max(1.0), last_drift, mean_conf * 100.0
    );
    Ok(PhotoTraceResult { rings: all_rings, drift_knots, mean_confidence: mean_conf, summary })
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
    let m = harmonic_m.max(1);
    let ellipse = EllipseFit::from_circle(cx_px, cy_px, r_out_px);
    let r_in_mm = DISC_PHYSICAL_OUTER_RADIUS_MM * r_in_ratio.clamp(0.25, 0.60);
    let r_out_mm = DISC_PHYSICAL_OUTER_RADIUS_MM;
    let span_mm = (r_out_mm - r_in_mm).max(5.0);
    let band_half_mm = (span_mm / (rings_n as f64)) * 0.28;

    let mut detections = Vec::with_capacity(rings_n);
    for ri in 0..rings_n {
        let u = 0.06 + 0.88 * (ri as f64) / ((rings_n - 1) as f64);
        let r_mm = r_in_mm + u * span_mm;
        let (peak_deg, conf) = sample_ring_dft_glare_free(photo, &ellipse, r_mm, band_half_mm, m);
        detections.push(PhotoRingDetection { u, angle_deg: peak_deg, confidence: conf });
    }

    let period = 360.0 / (m as f64);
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
        "Авто-трекинг фото ({rings_n} колец, m={m}): обнаружен суммарный сдвиг {:+.1}° (уверенность {:.0}%)",
        last_drift, mean_conf * 100.0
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
    use crate::imaging::build_calibration_pattern;
    use crate::models::{builtin_presets, CalibrationPatternMode};

    #[test]
    fn test_visual_closed_loop_eliminates_r_in_r_out_and_stamper_wave() {
        let arita = &builtin_presets()[0];
        let model_init = RenderSettings::from_preset(arita);
        let mut true_disc = model_init.clone();
        true_disc.inner_radius_mm += 0.08;
        true_disc.outer_radius_mm -= 0.055;
        true_disc.pitch_linear = 0.00045;
        true_disc.pitch_quadratic = -0.00030;
        true_disc.phase_corr_knots = vec![(0.0, 0.0), (0.25, 11.0), (0.5, -8.5), (0.75, 14.0), (1.0, 0.0)];

        let geo_true = SpiralGeometry::new(arita.media_type, &true_disc);
        let geo_init = SpiralGeometry::new(arita.media_type, &model_init);
        let mut obs = Vec::new();
        let (th0_true, th0_init) = (geo_true.arc_length_to_polar_exact(0.0).1, geo_init.arc_length_to_polar_exact(0.0).1);
        for i in 0..=10 {
            let u = (i as f64) / 10.0;
            let l_mm = geo_init.arc_length_at_u(u);
            let d_deg = ((geo_true.arc_length_to_polar_exact(l_mm).1 - th0_true)
                - (geo_init.arc_length_to_polar_exact(l_mm).1 - th0_init))
                .to_degrees();
            obs.push((u, d_deg));
        }
        let upd = solve_visual_phase_correction(arita.media_type, &model_init, &obs, true).unwrap();
        assert!(upd.final_residual_rms_deg < 0.15, "rms={}", upd.final_residual_rms_deg);
    }

    #[test]
    fn test_ellipse_fit_and_vernier_photo_tracker_on_real_target() {
        let true_el = EllipseFit { cx: 310.0, cy: 290.0, a: 210.0, b: 172.0, rot_rad: 0.42 };
        let pts: Vec<(f64, f64)> = (0..6)
            .map(|i| true_el.disc_polar_to_photo_px(60.0, (i as f64) * std::f64::consts::TAU / 6.0))
            .collect();
        let fit = fit_ellipse_points(&pts).expect("ellipse fit failed");
        assert!((fit.cx - true_el.cx).abs() < 0.05);
        assert!((fit.cy - true_el.cy).abs() < 0.05);
        assert!((fit.a - true_el.a).abs() < 0.05);
        assert!((fit.b - true_el.b).abs() < 0.05);

        let arita = &builtin_presets()[0];
        let mut s = RenderSettings::from_preset(arita);
        s.calibration_mode = true;
        s.calibration_pattern = CalibrationPatternMode::MultiZoneSpokes;
        let t_sz = 512usize;
        let target = build_calibration_pattern(t_sz, &s);

        let sz = 600usize;
        let mut rgba = vec![0u8; sz * sz * 4];
        let r_in = s.inner_radius_mm;
        let r_out = s.outer_radius_mm;
        for y in 0..sz {
            for x in 0..sz {
                let (xm, ym) = true_el.photo_px_to_disc_mm(x as f64, y as f64);
                let r = (xm * xm + ym * ym).sqrt();
                let mut v = 25.0;
                if r >= r_in && r <= r_out {
                    let u = (r - r_in) / (r_out - r_in);
                    let warp_rad = (135.0 * u * u).to_radians();
                    let th_src = ym.atan2(xm) - warp_rad;
                    let sx = (t_sz as f64 * 0.5 + (r / r_out) * (t_sz as f64 * 0.5) * th_src.cos()).round() as isize;
                    let sy = (t_sz as f64 * 0.5 + (r / r_out) * (t_sz as f64 * 0.5) * th_src.sin()).round() as isize;
                    let bit = if sx >= 0 && sx < t_sz as isize && sy >= 0 && sy < t_sz as isize {
                        target[(sy as usize) * t_sz + (sx as usize)]
                    } else { 0 };
                    let sig = if bit >= 128 { 16.0 } else { -16.0 };
                    let glare = 48.0 * (xm / 60.0) - 30.0 * (ym / 60.0);
                    v = (128.0 + sig + glare).clamp(0.0, 255.0);
                }
                let i = (y * sz + x) * 4;
                rgba[i] = v as u8; rgba[i + 1] = v as u8; rgba[i + 2] = v as u8; rgba[i + 3] = 255;
            }
        }
        let photo = SourcePhoto { width: sz, height: sz, rgba };
        let tr = auto_trace_vernier_from_photo(&photo, &fit, r_in, r_out).unwrap();
        let outer_drift = tr.drift_knots.last().unwrap().1;
        assert!((outer_drift - 135.0).abs() < 6.0, "outer_drift={outer_drift}");
    }

    #[test]
    fn test_pitch_sweep_sign_direction() {
        let arita = &builtin_presets()[0];
        let s = RenderSettings::from_preset(arita);
        let upd = apply_pitch_sweep_selection(arita.media_type, &s, 8.0, 0.20);
        assert!(upd.outer_radius_mm > s.outer_radius_mm, "ring 8 (>4.5) must increase r_out");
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
