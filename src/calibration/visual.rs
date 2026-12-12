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
    pub is_projective: bool,
    h_d2p: [[f64; 3]; 3],
    h_p2d: [[f64; 3]; 3],
}

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn mat3_inv(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-18 {
        return None;
    }
    let inv_d = 1.0 / det;
    Some([
        [c00 * inv_d, c10 * inv_d, c20 * inv_d],
        [c01 * inv_d, c11 * inv_d, c21 * inv_d],
        [c02 * inv_d, c12 * inv_d, c22 * inv_d],
    ])
}

impl EllipseFit {
    pub fn from_affine(cx: f64, cy: f64, a: f64, b: f64, rot_rad: f64) -> Self {
        let a_s = a.max(1.0);
        let b_s = b.max(1.0);
        let (sa, ca) = rot_rad.sin_cos();
        let inv_r = 1.0 / DISC_PHYSICAL_OUTER_RADIUS_MM;
        // Map (x_mm, y_mm) -> photo (px, py):
        // p_major = (x_mm*ca + y_mm*sa)/R, p_minor = (-x_mm*sa + y_mm*ca)/R
        // px = cx + (a*ca^2 + b*sa^2)*x_mm/R + (a - b)*ca*sa*y_mm/R
        // py = cy + (a - b)*ca*sa*x_mm/R + (a*sa^2 + b*ca^2)*y_mm/R
        let m00 = (a_s * ca * ca + b_s * sa * sa) * inv_r;
        let m01 = (a_s - b_s) * ca * sa * inv_r;
        let m10 = m01;
        let m11 = (a_s * sa * sa + b_s * ca * ca) * inv_r;
        let h_d2p = [[m00, m01, cx], [m10, m11, cy], [0.0, 0.0, 1.0]];
        let h_p2d = mat3_inv(&h_d2p).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        Self { cx, cy, a: a_s, b: b_s, rot_rad, is_projective: false, h_d2p, h_p2d }
    }

    pub fn from_circle(cx: f64, cy: f64, r: f64) -> Self {
        Self::from_affine(cx, cy, r, r, 0.0)
    }

    #[inline]
    pub fn disc_mm_to_photo_px(&self, x_mm: f64, y_mm: f64) -> (f64, f64) {
        let h = &self.h_d2p;
        let w = (h[2][0] * x_mm + h[2][1] * y_mm + h[2][2]).max(1e-9);
        let px = (h[0][0] * x_mm + h[0][1] * y_mm + h[0][2]) / w;
        let py = (h[1][0] * x_mm + h[1][1] * y_mm + h[1][2]) / w;
        (px, py)
    }

    #[inline]
    pub fn disc_polar_to_photo_px(&self, r_mm: f64, theta_rad: f64) -> (f64, f64) {
        let (st, ct) = theta_rad.sin_cos();
        self.disc_mm_to_photo_px(r_mm * ct, r_mm * st)
    }

    #[inline]
    pub fn photo_px_to_disc_mm(&self, px: f64, py: f64) -> (f64, f64) {
        let h = &self.h_p2d;
        let w = (h[2][0] * px + h[2][1] * py + h[2][2]).max(1e-9);
        let xm = (h[0][0] * px + h[0][1] * py + h[0][2]) / w;
        let ym = (h[1][0] * px + h[1][1] * py + h[1][2]) / w;
        (xm, ym)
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
    pub harmonic_m: usize,
    pub weight: f64,
}

#[derive(Debug, Clone)]
pub struct PhotoTraceResult {
    pub rings: Vec<PhotoRingDetection>,
    pub drift_knots: Vec<(f64, f64)>,
    pub weighted_drift_obs: Vec<(f64, f64, f64)>,
    pub base_angle_at_u0_deg: f64,
    pub inverted_contrast: bool,
    pub mean_confidence: f64,
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct ChirpEyeResult {
    pub u_star: f64,
    pub eps_pct: f64,
    pub snr: f64,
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
    fit_disc_homography(pts, None)
}

/// Fits either an affine ellipse (when `center_pt` is None) or an EXACT 2D projective
/// homography via Pole-Polar Duality (when `center_pt` = spindle hole center is provided).
/// Eliminates 100% of perspective center shift and foreshortening even at 30-45 deg camera tilt.
pub fn fit_disc_homography(pts: &[(f64, f64)], center_pt: Option<(f64, f64)>) -> Option<EllipseFit> {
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
    let affine_fit = EllipseFit::from_affine(mx + x0 * scale, my + y0 * scale, a_axis, b_axis, rot_rad);

    // If spindle hole center is provided, upgrade to EXACT Pole-Polar Projective Homography!
    if let Some((ox_px, oy_px)) = center_pt {
        let ou = (ox_px - mx) / scale;
        let ov = (oy_px - my) / scale;
        let q = [
            [ca, 0.5 * cb, 0.5 * cd],
            [0.5 * cb, cc, 0.5 * ce],
            [0.5 * cd, 0.5 * ce, cf],
        ];
        // Center must lie strictly inside the ellipse (o^T Q o < 0)
        let oqo = ca * ou * ou + cb * ou * ov + cc * ov * ov + cd * ou + ce * ov + cf;
        if oqo < -1e-6 {
            let l0 = q[0][0] * ou + q[0][1] * ov + q[0][2];
            let l1 = q[1][0] * ou + q[1][1] * ov + q[1][2];
            let l2 = q[2][0] * ou + q[2][1] * ov + q[2][2];
            if l2.abs() > 1e-9 {
                let lp1 = l0 / l2;
                let lp2 = l1 / l2;
                // Verify vanishing line does not intersect any rim point or center
                let w_o = lp1 * ou + lp2 * ov + 1.0;
                let all_pos = w_o > 0.25 && pts.iter().all(|&(px, py)| {
                    let u = (px - mx) / scale;
                    let v = (py - my) / scale;
                    (lp1 * u + lp2 * v + 1.0) > 0.25
                });
                if all_pos {
                    let p_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [lp1, lp2, 1.0]];
                    if let Some(p_inv) = mat3_inv(&p_mat) {
                        let p_inv_t = [
                            [p_inv[0][0], p_inv[1][0], p_inv[2][0]],
                            [p_inv[0][1], p_inv[1][1], p_inv[2][1]],
                            [p_inv[0][2], p_inv[1][2], p_inv[2][2]],
                        ];
                        let q_rect = mat3_mul(&p_inv_t, &mat3_mul(&q, &p_inv));
                        let or_u = ou / w_o;
                        let or_v = ov / w_o;
                        let t_shift = [[1.0, 0.0, or_u], [0.0, 1.0, or_v], [0.0, 0.0, 1.0]];
                        let t_shift_t = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [or_u, or_v, 1.0]];
                        let q_c = mat3_mul(&t_shift_t, &mat3_mul(&q_rect, &t_shift));
                        let neg_f = -q_c[2][2];
                        if neg_f > 1e-9 {
                            let m00 = q_c[0][0] / neg_f;
                            let m01 = q_c[0][1] / neg_f;
                            let m11 = q_c[1][1] / neg_f;
                            let tr2 = m00 + m11;
                            let d2 = m00 - m11;
                            let r2 = (d2 * d2 + 4.0 * m01 * m01).sqrt();
                            let e1 = 0.5 * (tr2 - r2);
                            let e2 = 0.5 * (tr2 + r2);
                            if e1 > 1e-9 && e2 > 1e-9 {
                                let phi = 0.5 * (2.0 * m01).atan2(m00 - m11);
                                let (sp, cp) = phi.sin_cos();
                                let (mut v1x, mut v1y) = if (m00 - e1).abs() >= (m11 - e1).abs() {
                                    (-m01, m00 - e1)
                                } else {
                                    (m11 - e1, -m01)
                                };
                                let n1 = (v1x * v1x + v1y * v1y).sqrt();
                                if n1 > 1e-12 {
                                    v1x /= n1;
                                    v1y /= n1;
                                } else {
                                    v1x = cp;
                                    v1y = sp;
                                }
                                let (v2x, v2y) = (-v1y, v1x);
                                let sa1 = 1.0 / e1.sqrt();
                                let sa2 = 1.0 / e2.sqrt();
                                let inv_r = 1.0 / DISC_PHYSICAL_OUTER_RADIUS_MM;
                                let s00 = (v1x * v1x * sa1 + v2x * v2x * sa2) * inv_r;
                                let s01 = (v1x * v1y * sa1 + v2x * v2y * sa2) * inv_r;
                                let s10 = s01;
                                let s11 = (v1y * v1y * sa1 + v2y * v2y * sa2) * inv_r;
                                let m_d2rect = [[s00, s01, or_u], [s10, s11, or_v], [0.0, 0.0, 1.0]];
                                let m_norm2px = [[scale, 0.0, mx], [0.0, scale, my], [0.0, 0.0, 1.0]];
                                let h_d2p = mat3_mul(&m_norm2px, &mat3_mul(&p_inv, &m_d2rect));
                                if let Some(h_p2d) = mat3_inv(&h_d2p) {
                                    return Some(EllipseFit {
                                        cx: ox_px,
                                        cy: oy_px,
                                        a: a_axis,
                                        b: b_axis,
                                        rot_rad,
                                        is_projective: true,
                                        h_d2p,
                                        h_p2d,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Some(affine_fit)
}

pub fn apply_chirp_u_selection(
    media_type: DiscMediaType,
    current: &RenderSettings,
    u_star: f64,
    sweep_span_pct: f64,
) -> VisualCalibrationUpdate {
    let u = u_star.clamp(0.0, 1.0);
    let frac = (2.0 * u - 1.0) * (sweep_span_pct.clamp(0.02, 2.5) / 100.0);
    let r_in = current.inner_radius_mm;
    let r_out_old = current.outer_radius_mm;
    let area_term = (r_out_old * r_out_old - r_in * r_in).max(100.0);
    let r_out_new = (r_in * r_in + area_term * (1.0 + frac)).sqrt().clamp(r_in + 5.0, 59.45);
    let mut next = current.clone();
    next.outer_radius_mm = r_out_new;
    next.pitch_linear = 0.0;
    next.pitch_quadratic = 0.0;
    next.pitch_cubic = 0.0;
    next.phase_corr_knots.clear();
    let geo = SpiralGeometry::new(media_type, &next);
    let total_turns_shift = -frac * geo.estimated_turns();
    let summary = format!(
        "Этап 2A (Чирп-линейка v9.0): u*={:.3} → поправка шага {:+.4}% ({:+.1} витков), r_out: {:.5} → {:.5} мм, шаг {:.5} мкм (p1..p3/сплайн сброшены)",
        u, frac * 100.0, total_turns_shift, r_out_old, r_out_new, geo.avg_pitch_um()
    );
    VisualCalibrationUpdate {
        inner_radius_mm: r_in, outer_radius_mm: r_out_new, pitch_um: geo.avg_pitch_um(),
        pitch_linear: 0.0, pitch_quadratic: 0.0, pitch_cubic: 0.0,
        phase_corr_knots: Vec::new(), max_input_drift_deg: total_turns_shift.abs() * 360.0,
        poly_residual_rms_deg: 0.0, final_residual_rms_deg: 0.0, summary,
    }
}

pub fn apply_pitch_sweep_selection(
    media_type: DiscMediaType,
    current: &RenderSettings,
    best_ring_1_to_8: f64,
    sweep_span_pct: f64,
) -> VisualCalibrationUpdate {
    let u_star = (best_ring_1_to_8.clamp(1.0, 8.0) - 1.0) / 7.0;
    apply_chirp_u_selection(media_type, current, u_star, sweep_span_pct)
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

/// Smooths noisy post-polynomial phase residuals with a second-difference penalty (Whittaker / P-spline)
/// so genuine stamper waves are preserved while single-band glare/measurement noise is suppressed.
fn smooth_residual_knots(raw_pts: &[(f64, f64, f64)]) -> Vec<(f64, f64)> {
    let n = raw_pts.len();
    if n < 3 {
        return raw_pts.iter().map(|&(u, d, _)| (u, d)).collect();
    }
    // Evaluate on a clean 17-knot uniform grid u = 0.0 .. 1.0
    const K: usize = 17;
    let hat = |u: f64| -> [f64; K] {
        let mut h = [0.0_f64; K];
        let pos = u.clamp(0.0, 1.0) * ((K - 1) as f64);
        let lo = (pos.floor() as usize).min(K - 2);
        let t = pos - (lo as f64);
        h[lo] = 1.0 - t;
        h[lo + 1] = t;
        h
    };
    let mut obs_w: Vec<f64> = raw_pts.iter().map(|&(_, _, w)| w.max(0.05)).collect();
    let mut sol = vec![0.0_f64; K];
    for iter in 0..3 {
        let mut atwa = vec![vec![0.0_f64; K]; K];
        let mut atwy = vec![0.0_f64; K];
        let mut w_sum = 0.0_f64;
        for (i, &(u, y, _)) in raw_pts.iter().enumerate() {
            let w = obs_w[i];
            w_sum += w;
            let h = hat(u);
            for r in 0..K {
                atwy[r] += w * h[r] * y;
                for c in 0..K {
                    atwa[r][c] += w * h[r] * h[c];
                }
            }
        }
        let lam = 0.015 * (w_sum / (K as f64)).max(0.1);
        for k in 1..(K - 1) {
            let mut drow = [0.0_f64; K];
            drow[k - 1] = 1.0;
            drow[k] = -2.0;
            drow[k + 1] = 1.0;
            for r in 0..K {
                for c in 0..K {
                    atwa[r][c] += lam * drow[r] * drow[c];
                }
            }
        }
        for r in 0..K {
            atwa[r][r] += 1e-4;
        }
        sol = match solve_linear_system(atwa, atwy) {
            Some(v) => v,
            None => return raw_pts.iter().map(|&(u, d, _)| (u, d)).collect(),
        };
        if iter < 2 {
            let delta = 12.0_f64;
            for (i, &(u, y, w_base)) in raw_pts.iter().enumerate() {
                let h = hat(u);
                let pred: f64 = (0..K).map(|k| h[k] * sol[k]).sum();
                let ar = (y - pred).abs();
                let hw = if ar <= delta { 1.0 } else { delta / ar };
                obs_w[i] = w_base.max(0.05) * hw;
            }
        }
    }
    let c_mean = sol.iter().sum::<f64>() / (K as f64);
    (0..K)
        .map(|k| ((k as f64) / ((K - 1) as f64), sol[k] - c_mean))
        .collect()
}

pub fn solve_visual_phase_correction(
    media_type: DiscMediaType,
    current: &RenderSettings,
    raw_obs_knots: &[(f64, f64)],
    absorb_into_poly: bool,
) -> Result<VisualCalibrationUpdate, String> {
    let weighted: Vec<(f64, f64, f64)> = raw_obs_knots.iter().map(|&(u, d)| (u, d, 1.0)).collect();
    solve_visual_phase_correction_weighted(media_type, current, &weighted, absorb_into_poly)
}

/// Exact physical-radius weighted visual calibration solver (v8.0):
/// - Evaluates candidate arc length L_cand(r_obs) dynamically at each observed physical radius r_obs
///   (zero first-order L(r) approximation error when r_in/r_out change).
/// - Fits a free global angular offset theta_off so Band 0 noise never biases the entire disc.
/// - Weights m=8 fine bands and high-confidence rings properly + Huber outlier rejection.
/// - Smooths residual phase spline with a second-difference penalty to prevent burning noise.
pub fn solve_visual_phase_correction_weighted(
    media_type: DiscMediaType,
    current: &RenderSettings,
    raw_obs_weighted: &[(f64, f64, f64)],
    absorb_into_poly: bool,
) -> Result<VisualCalibrationUpdate, String> {
    if raw_obs_weighted.len() < 2 {
        return Err("Нужно минимум 2 радиальные контрольные точки (например, центр и край).".to_string());
    }
    let mut obs: Vec<(f64, f64, f64)> = raw_obs_weighted
        .iter()
        .filter(|&&(u, d, w)| u.is_finite() && d.is_finite() && w.is_finite() && w > 0.0)
        .map(|&(u, d, w)| (u.clamp(0.0, 1.0), d, w.max(0.02)))
        .collect();
    obs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut clean: Vec<(f64, f64, f64)> = Vec::with_capacity(obs.len());
    for (u, d, w) in obs {
        if let Some(last) = clean.last_mut() {
            if (u - last.0).abs() < 0.012 {
                let w_tot = last.2 + w;
                last.1 = (last.1 * last.2 + d * w) / w_tot;
                last.2 = w_tot;
                continue;
            }
        }
        clean.push((u, d, w));
    }
    if clean.len() < 2 {
        return Err("Контрольные точки слишком близки по радиусу.".to_string());
    }

    let base_deg = clean[0].1;
    let rel_obs: Vec<(f64, f64, f64)> = clean.iter().map(|&(u, d, w)| (u, d - base_deg, w)).collect();
    let max_input_drift_deg = rel_obs.iter().map(|x| x.1.abs()).fold(0.0_f64, f64::max);

    let cur_geo = SpiralGeometry::new(media_type, current);
    let th0_cur = cur_geo.arc_length_to_polar_exact(0.0).1;
    let cur_span = (cur_geo.r_out - cur_geo.r_in).max(1.0);
    let sample_n = rel_obs.len();
    let sample_r_mm: Vec<f64> = rel_obs.iter().map(|&(u, _, _)| cur_geo.r_in + u * cur_span).collect();
    let obs_drift_rad: Vec<f64> = rel_obs.iter().map(|&(_, d, _)| d.to_radians()).collect();
    let base_w: Vec<f64> = rel_obs.iter().map(|&(_, _, w)| w).collect();

    let mut best = current.clone();
    best.phase_corr_knots.clear();

    let mut best_theta_off = 0.0_f64;

    if absorb_into_poly {
        let active_idx: Vec<usize> = if clean.len() >= 7 {
            vec![0, 1, 2, 3, 4, 5]
        } else if clean.len() >= 5 {
            vec![0, 1, 2, 4, 5]
        } else if clean.len() >= 3 {
            vec![0, 1, 5]
        } else {
            vec![0, 5]
        };
        let n_params = active_idx.len();
        let r_in_init = best.inner_radius_mm;
        let mut p = [
            best.outer_radius_mm,
            best.pitch_linear,
            best.pitch_quadratic,
            best.pitch_cubic,
            best.inner_radius_mm,
            0.0_f64,
        ];
        let step_h = [1e-4, 1e-6, 1e-6, 1e-6, 1e-4, 1e-5];
        let reg_w = [0.0_f64, 200.0, 800.0, 2500.0, 0.05, 0.0];
        let mut lambda = 1e-3_f64;

        let eval_res = |pv: &[f64; 6]| -> Vec<f64> {
            let mut tmp = best.clone();
            tmp.inner_radius_mm = pv[4].clamp(21.5, 26.5);
            tmp.outer_radius_mm = pv[0].clamp(tmp.inner_radius_mm + 5.0, 59.45);
            tmp.pitch_linear = pv[1].clamp(-0.015, 0.015);
            tmp.pitch_quadratic = pv[2].clamp(-0.015, 0.015);
            tmp.pitch_cubic = pv[3].clamp(-0.015, 0.015);
            tmp.phase_corr_knots.clear();
            let g = SpiralGeometry::new(media_type, &tmp);
            let t0_g = g.arc_length_to_polar_exact(0.0).1;
            let th_off = pv[5];
            sample_r_mm
                .iter()
                .enumerate()
                .map(|(i, &r_mm)| {
                    let l_cand = g.arc_length_at_radius_mm(r_mm);
                    let th_cand = g.arc_length_to_polar_exact(l_cand).1 - t0_g;
                    let th_cur = cur_geo.arc_length_to_polar_exact(l_cand).1 - th0_cur;
                    (th_cand - th_cur + th_off) - obs_drift_rad[i]
                })
                .collect()
        };

        let huber_weights = |res_v: &[f64]| -> Vec<f64> {
            let delta = 3.0_f64.to_radians();
            res_v
                .iter()
                .enumerate()
                .map(|(i, &r)| {
                    let ar = r.abs();
                    let wr = if ar <= delta { 1.0 } else { delta / ar };
                    base_w[i] * wr
                })
                .collect()
        };

        let eval_cost = |res_v: &[f64], w_eff: &[f64], pv: &[f64; 6]| -> f64 {
            let data_c: f64 = res_v.iter().enumerate().map(|(i, &r)| w_eff[i] * r * r).sum();
            let reg_c = reg_w[1] * pv[1] * pv[1]
                + reg_w[2] * pv[2] * pv[2]
                + reg_w[3] * pv[3] * pv[3]
                + reg_w[4] * (pv[4] - r_in_init).powi(2);
            data_c + reg_c
        };

        let mut res = eval_res(&p);

        for _iter in 0..60 {
            let w_eff = huber_weights(&res);
            let cost = eval_cost(&res, &w_eff, &p);
            let mut jac = vec![vec![0.0_f64; n_params]; sample_n];
            for (col, &idx) in active_idx.iter().enumerate() {
                if idx == 5 {
                    for i in 0..sample_n { jac[i][col] = 1.0; }
                } else {
                    let mut pp = p; pp[idx] += step_h[idx];
                    let mut pm = p; pm[idx] -= step_h[idx];
                    let rp = eval_res(&pp);
                    let rm = eval_res(&pm);
                    let inv_2h = 0.5 / step_h[idx];
                    for i in 0..sample_n { jac[i][col] = (rp[i] - rm[i]) * inv_2h; }
                }
            }
            let mut jtj = vec![vec![0.0_f64; n_params]; n_params];
            let mut jtr = vec![0.0_f64; n_params];
            for i in 0..sample_n {
                let wi = w_eff[i];
                for a in 0..n_params {
                    jtr[a] -= wi * jac[i][a] * res[i];
                    for b in 0..n_params { jtj[a][b] += wi * jac[i][a] * jac[i][b]; }
                }
            }
            for (a, &idx) in active_idx.iter().enumerate() {
                let pen_val = if idx == 4 { p[4] - r_in_init } else { p[idx] };
                jtj[a][a] += reg_w[idx] + lambda * jtj[a][a].max(1e-12);
                jtr[a] -= reg_w[idx] * pen_val;
            }
            let dp = match solve_linear_system(jtj, jtr) {
                Some(v) => v,
                None => { lambda *= 10.0; continue; }
            };
            let mut cand = p;
            for (a, &idx) in active_idx.iter().enumerate() { cand[idx] += dp[a]; }
            cand[4] = cand[4].clamp(21.5, 26.5);
            cand[0] = cand[0].clamp(cand[4] + 5.0, 59.45);
            for j in 1..4 { cand[j] = cand[j].clamp(-0.015, 0.015); }
            let cand_res = eval_res(&cand);
            let cand_cost = eval_cost(&cand_res, &w_eff, &cand);
            if cand_cost < cost {
                p = cand;
                res = cand_res;
                let imp = (cost - cand_cost) / cost.max(1e-18);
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
        best_theta_off = p[5];
    }

    let poly_geo = SpiralGeometry::new(media_type, &best);
    let th0_poly = poly_geo.arc_length_to_polar_exact(0.0).1;
    let span_poly = (poly_geo.r_out - poly_geo.r_in).max(1.0);
    let mut sq_poly = 0.0_f64;
    let mut w_tot = 0.0_f64;
    let mut raw_res_pts = Vec::with_capacity(sample_n);
    for idx in 0..sample_n {
        let l_cand = poly_geo.arc_length_at_radius_mm(sample_r_mm[idx]);
        let (r_l, th_l) = poly_geo.arc_length_to_polar_exact(l_cand);
        let th_cur = cur_geo.arc_length_to_polar_exact(l_cand).1 - th0_cur;
        let u_l = ((r_l - poly_geo.r_in) / span_poly).clamp(0.0, 1.0);
        let pred_drift = (th_l - th0_poly) - th_cur + best_theta_off;
        let err_deg = (obs_drift_rad[idx] - pred_drift).to_degrees();
        sq_poly += base_w[idx] * err_deg * err_deg;
        w_tot += base_w[idx];
        raw_res_pts.push((u_l, err_deg, base_w[idx]));
    }
    let poly_residual_rms_deg = (sq_poly / w_tot.max(1e-9)).sqrt();
    let final_knots = if poly_residual_rms_deg > 0.12 {
        smooth_residual_knots(&raw_res_pts)
    } else {
        Vec::new()
    };
    best.phase_corr_knots = final_knots.clone();

    let final_geo = SpiralGeometry::new(media_type, &best);
    let th0_final = final_geo.arc_length_to_polar_exact(0.0).1;
    let mut errs_final = Vec::with_capacity(sample_n);
    let mut mean_e = 0.0_f64;
    for i in 0..sample_n {
        let l_cand = final_geo.arc_length_at_radius_mm(sample_r_mm[i]);
        let th_f = final_geo.arc_length_to_polar_exact(l_cand).1 - th0_final;
        let th_cur = cur_geo.arc_length_to_polar_exact(l_cand).1 - th0_cur;
        let e = (obs_drift_rad[i] - (th_f - th_cur)).to_degrees();
        errs_final.push(e);
        mean_e += base_w[i] * e;
    }
    mean_e /= w_tot.max(1e-9);
    let sq_final: f64 = errs_final
        .iter()
        .enumerate()
        .map(|(i, &e)| base_w[i] * (e - mean_e).powi(2))
        .sum();
    let final_residual_rms_deg = (sq_final / w_tot.max(1e-9)).sqrt();
    let summary = format!(
        "Калибровка v8.0 применена: сдвиг {:.1}° → остаток полинома {:.2}° → итог {:.3}° (r_in={:.4}, r_out={:.5} мм, шаг {:.5} мкм)",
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

/// Glare-proof IRLS Tukey-biweight harmonic regression on a disc ring.
/// Simultaneously models DC + m=1 lighting gradient + m-th Vernier harmonic while
/// completely zero-weighting saturated flash reflections, glare blobs, and fingerprints.
fn sample_ring_dft_glare_free(
    photo: &SourcePhoto,
    ellipse: &EllipseFit,
    r_center_mm: f64,
    band_half_mm: f64,
    harmonic_m: usize,
) -> (f64, f64) {
    const THETA_SAMPLES: usize = 720;
    let mut prof = [0.0_f64; THETA_SAMPLES];
    let mut valid_mask = [true; THETA_SAMPLES];
    let mut valid_cnt = 0usize;

    for ti in 0..THETA_SAMPLES {
        let th = (ti as f64) * std::f64::consts::TAU / (THETA_SAMPLES as f64);
        let mut acc = 0.0;
        for sub in -2..=2 {
            let r_mm = (r_center_mm + (sub as f64) * 0.45 * band_half_mm).clamp(15.0, 59.8);
            let (fx, fy) = ellipse.disc_polar_to_photo_px(r_mm, th);
            acc += sample_photo_luma(photo, fx, fy);
        }
        let v = acc * 0.2;
        prof[ti] = v;
        if v > 3.0 && v < 251.0 {
            valid_cnt += 1;
        } else {
            valid_mask[ti] = false;
        }
    }

    let m = harmonic_m.max(1) as f64;
    let mut w = [1.0_f64; THETA_SAMPLES];
    if valid_cnt >= THETA_SAMPLES / 2 {
        for ti in 0..THETA_SAMPLES {
            if !valid_mask[ti] {
                w[ti] = 0.0;
            }
        }
    }

    let mut beta = [0.0_f64; 5]; // [c0, a1, b1, am, bm]
    let mut basis = [[0.0_f64; 5]; THETA_SAMPLES];
    for ti in 0..THETA_SAMPLES {
        let th = (ti as f64) * std::f64::consts::TAU / (THETA_SAMPLES as f64);
        let (s1, c1) = th.sin_cos();
        let (sm, cm) = (m * th).sin_cos();
        basis[ti] = [1.0, c1, s1, cm, sm];
    }

    for iter in 0..4 {
        let mut ata = vec![vec![0.0_f64; 5]; 5];
        let mut aty = vec![0.0_f64; 5];
        for ti in 0..THETA_SAMPLES {
            let wi = w[ti];
            if wi <= 0.0 { continue; }
            let row = &basis[ti];
            let yi = prof[ti];
            for r in 0..5 {
                aty[r] += wi * row[r] * yi;
                for c in r..5 {
                    ata[r][c] += wi * row[r] * row[c];
                }
            }
        }
        for r in 0..5 {
            for c in 0..r { ata[r][c] = ata[c][r]; }
            ata[r][r] += 1e-8;
        }
        let sol = match solve_linear_system(ata, aty) { Some(v) => v, None => break };
        for r in 0..5 { beta[r] = sol[r]; }

        if iter < 3 {
            let mut abs_res = Vec::with_capacity(THETA_SAMPLES);
            let mut raw_res = [0.0_f64; THETA_SAMPLES];
            for ti in 0..THETA_SAMPLES {
                let row = &basis[ti];
                let pred = beta[0] + beta[1] * row[1] + beta[2] * row[2] + beta[3] * row[3] + beta[4] * row[4];
                let r = prof[ti] - pred;
                raw_res[ti] = r;
                if valid_cnt < THETA_SAMPLES / 2 || valid_mask[ti] {
                    abs_res.push(r.abs());
                }
            }
            if abs_res.len() < 64 { break; }
            abs_res.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mad = abs_res[abs_res.len() / 2] * 1.4826;
            let cutoff = (mad * 3.5).max(3.5);
            let mut active = 0usize;
            for ti in 0..THETA_SAMPLES {
                if valid_cnt >= THETA_SAMPLES / 2 && !valid_mask[ti] {
                    w[ti] = 0.0;
                    continue;
                }
                let u = raw_res[ti].abs() / cutoff;
                let wi = if u < 1.0 { (1.0 - u * u).powi(2) } else { 0.0 };
                w[ti] = wi;
                if wi > 0.05 { active += 1; }
            }
            if active < THETA_SAMPLES / 4 { break; }
        }
    }

    let am = beta[3];
    let bm = beta[4];
    let sig_amp = (am * am + bm * bm).sqrt();
    let mut w_tot_e = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for ti in 0..THETA_SAMPLES {
        let wi = w[ti];
        if wi <= 0.0 { continue; }
        let row = &basis[ti];
        let v_clean = prof[ti] - (beta[0] + beta[1] * row[1] + beta[2] * row[2]);
        w_tot_e += wi * v_clean * v_clean;
        w_sum += wi;
    }
    let rms_clean = (w_tot_e / w_sum.max(1.0)).sqrt().max(1e-6);
    let conf = ((sig_amp * std::f64::consts::FRAC_1_SQRT_2) / rms_clean).clamp(0.0, 1.0);
    let peak_deg = bm.atan2(am).to_degrees() / m;
    (peak_deg, conf)
}

pub fn auto_detect_chirp_eye_from_photo(
    photo: &SourcePhoto,
    ellipse: &EllipseFit,
    r_in_mm: f64,
    r_out_mm: f64,
    sweep_span_pct: f64,
) -> Result<ChirpEyeResult, String> {
    if ellipse.b < 40.0 || photo.width < 64 || photo.height < 64 {
        return Err("Слишком маленький радиус диска на фото (выровняйте 5 точек края и центр шпинделя).".to_string());
    }
    const NR: usize = 256;
    const NTH: usize = 360;
    let span_mm = (r_out_mm - r_in_mm).max(10.0);
    let mut u_arr = vec![0.0_f64; NR];
    let mut z_re = vec![0.0_f64; NR];
    let mut z_im = vec![0.0_f64; NR];

    let mut cos4 = [0.0_f64; NTH];
    let mut sin4 = [0.0_f64; NTH];
    let mut cos1 = [0.0_f64; NTH];
    let mut sin1 = [0.0_f64; NTH];
    for j in 0..NTH {
        let th = (j as f64) * std::f64::consts::TAU / (NTH as f64);
        let (s1, c1) = th.sin_cos();
        let (s4, c4) = (4.0 * th).sin_cos();
        cos1[j] = c1; sin1[j] = s1;
        cos4[j] = c4; sin4[j] = s4;
    }

    for ri in 0..NR {
        let u = 0.03 + 0.94 * (ri as f64) / ((NR - 1) as f64);
        let r_mm = r_in_mm + u * span_mm;
        u_arr[ri] = u;
        let (mut sr, mut si, mut cnt) = (0.0_f64, 0.0_f64, 0.0_f64);
        for j in 0..NTH {
            let (px, py) = ellipse.disc_mm_to_photo_px(r_mm * cos1[j], r_mm * sin1[j]);
            let v = sample_photo_luma(photo, px, py);
            if v > 3.0 && v < 251.0 {
                sr += v * cos4[j];
                si -= v * sin4[j];
                cnt += 1.0;
            }
        }
        if cnt >= 60.0 {
            z_re[ri] = sr / cnt;
            z_im[ri] = si / cnt;
        }
    }

    let (mut su, mut suu, mut s_re, mut su_re, mut s_im, mut su_im) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let nf = NR as f64;
    for i in 0..NR {
        let u = u_arr[i];
        su += u; suu += u * u;
        s_re += z_re[i]; su_re += u * z_re[i];
        s_im += z_im[i]; su_im += u * z_im[i];
    }
    let det = (nf * suu - su * su).max(1e-12);
    let a0_re = (suu * s_re - su * su_re) / det;
    let a1_re = (nf * su_re - su * s_re) / det;
    let a0_im = (suu * s_im - su * su_im) / det;
    let a1_im = (nf * su_im - su * s_im) / det;

    let mut mag = vec![0.0_f64; NR];
    for i in 0..NR {
        let dr = z_re[i] - (a0_re + a1_re * u_arr[i]);
        let di = z_im[i] - (a0_im + a1_im * u_arr[i]);
        mag[i] = (dr * dr + di * di).sqrt();
    }

    let mut env = vec![0.0_f64; NR];
    for i in 0..NR {
        let lo = i.saturating_sub(4);
        let hi = (i + 4).min(NR - 1);
        let mut s = 0.0;
        for k in lo..=hi { s += mag[k]; }
        env[i] = s / ((hi - lo + 1) as f64);
    }

    let i_lo = (NR as f64 * 0.06) as usize;
    let i_hi = (NR as f64 * 0.94) as usize;
    let mut best_i = i_lo;
    let mut best_v = -1.0_f64;
    let mut vals = Vec::with_capacity(i_hi - i_lo);
    for i in i_lo..i_hi {
        vals.push(env[i]);
        if env[i] > best_v {
            best_v = env[i];
            best_i = i;
        }
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = vals[vals.len() / 2].max(1e-6);
    let snr = best_v / med;

    let mut u_star = u_arr[best_i];
    if best_i > i_lo && best_i + 1 < i_hi {
        let y0 = env[best_i - 1];
        let y1 = env[best_i];
        let y2 = env[best_i + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-12 {
            let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            let du = u_arr[best_i + 1] - u_arr[best_i];
            u_star = (u_star + delta * du).clamp(0.03, 0.97);
        }
    }

    let eps_pct = (2.0 * u_star - 1.0) * sweep_span_pct.clamp(0.02, 2.5);
    let warn = if snr < 1.6 {
        " (слабый пик — возможно, ошибка шире диапазона ±%, попробуйте ±1.20%)"
    } else {
        ""
    };
    let summary = format!(
        "Найден «глаз» Чирп-линейки v9.0: u*={:.3} → поправка шага {:+.4}% (SNR {:.1}×){warn}",
        u_star, eps_pct, snr
    );
    Ok(ChirpEyeResult { u_star, eps_pct, snr, summary })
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
    let band_half_mm = (0.930 * span_mm / (NUM_BANDS as f64)) * 0.25;

    let mut raw_even: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(10);
    let mut raw_odd: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(10);

    for band in 0..NUM_BANDS {
        let u = 0.032 + ((band as f64 + 0.5) / (NUM_BANDS as f64)) * 0.930;
        let r_mm = r_in_mm + u * span_mm;
        if (band & 1) == 0 {
            let (ang_deg, conf) = sample_ring_dft_glare_free(photo, ellipse, r_mm, band_half_mm, 2);
            raw_even.push((band, u, ang_deg, conf));
        } else {
            let (ang_deg, conf) = sample_ring_dft_glare_free(photo, ellipse, r_mm, band_half_mm, 8);
            raw_odd.push((band, u, ang_deg, conf));
        }
    }

    let anchor_i = raw_even
        .iter()
        .enumerate()
        .max_by(|a, b| a.1 .3.partial_cmp(&b.1 .3).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut coarse_angles = vec![0.0_f64; raw_even.len()];
    coarse_angles[anchor_i] = raw_even[anchor_i].2;
    for i in (anchor_i + 1)..raw_even.len() {
        let mut d = raw_even[i].2 - coarse_angles[i - 1];
        while d > 90.0 { d -= 180.0; }
        while d < -90.0 { d += 180.0; }
        coarse_angles[i] = coarse_angles[i - 1] + d;
    }
    for i in (0..anchor_i).rev() {
        let mut d = raw_even[i].2 - coarse_angles[i + 1];
        while d > 90.0 { d -= 180.0; }
        while d < -90.0 { d += 180.0; }
        coarse_angles[i] = coarse_angles[i + 1] + d;
    }
    let coarse_unwrapped: Vec<(f64, f64, f64)> = raw_even
        .iter()
        .enumerate()
        .map(|(i, &(_, u, _, conf))| (u, coarse_angles[i], conf))
        .collect();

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

    let (mut score_norm, mut score_inv) = (0.0_f64, 0.0_f64);
    for &(_, u, ang_m8, conf) in &raw_odd {
        let w = conf * conf;
        let cp = eval_coarse(u);
        score_norm += w * (8.0 * (ang_m8 + 33.75 - cp).to_radians()).cos();
        score_inv += w * (8.0 * (ang_m8 + 11.25 - cp).to_radians()).cos();
    }
    let inverted_contrast = score_inv > score_norm;
    let m8_offset_deg = if inverted_contrast { 11.25 } else { 33.75 };
    let w_odd_sum: f64 = raw_odd.iter().map(|x| x.3 * x.3).sum::<f64>().max(1e-6);
    let m8_coherence = score_norm.max(score_inv) / w_odd_sum;

    let mut all_rings: Vec<PhotoRingDetection> = Vec::with_capacity(NUM_BANDS);
    for &(u, ang_u, conf) in &coarse_unwrapped {
        let w = (conf * conf).max(0.02);
        all_rings.push(PhotoRingDetection { u, angle_deg: ang_u, confidence: conf, harmonic_m: 2, weight: w });
    }
    for &(_, u, ang_m8, conf) in &raw_odd {
        let coarse_pred = eval_coarse(u);
        let aligned_m8 = ang_m8 + m8_offset_deg;
        let mut d = aligned_m8 - coarse_pred;
        while d > 22.5 { d -= 45.0; }
        while d < -22.5 { d += 45.0; }
        let locked_ang = coarse_pred + d;
        let w = (4.0 * conf * conf).max(0.05);
        all_rings.push(PhotoRingDetection { u, angle_deg: locked_ang, confidence: conf, harmonic_m: 8, weight: w });
    }

    all_rings.sort_by(|a, b| a.u.partial_cmp(&b.u).unwrap_or(std::cmp::Ordering::Equal));

    let fit_line_at = |slice: &[PhotoRingDetection], u_target: f64| -> f64 {
        let (mut sw, mut su, mut sy, mut suu, mut suy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for r in slice {
            let wi = r.weight;
            sw += wi;
            su += wi * r.u;
            sy += wi * r.angle_deg;
            suu += wi * r.u * r.u;
            suy += wi * r.u * r.angle_deg;
        }
        let det = sw * suu - su * su;
        if det.abs() < 1e-12 {
            return slice[0].angle_deg;
        }
        let a = (suu * sy - su * suy) / det;
        let b = (sw * suy - su * sy) / det;
        a + b * u_target
    };

    let n_r = all_rings.len();
    let base_angle_at_u0_deg = fit_line_at(&all_rings[..n_r.min(4)], 0.0);
    let end_angle_at_u1_deg = fit_line_at(&all_rings[n_r.saturating_sub(4)..], 1.0);

    let mut drift_knots = Vec::with_capacity(NUM_BANDS + 2);
    let mut weighted_drift_obs = Vec::with_capacity(NUM_BANDS);
    drift_knots.push((0.0, 0.0));
    for r in &all_rings {
        let d = r.angle_deg - base_angle_at_u0_deg;
        drift_knots.push((r.u, d));
        weighted_drift_obs.push((r.u, d, r.weight));
    }
    let last_drift = end_angle_at_u1_deg - base_angle_at_u0_deg;
    drift_knots.push((1.0, last_drift));

    let mean_conf = all_rings.iter().map(|d| d.confidence).sum::<f64>() / (all_rings.len() as f64);
    let proj_lbl = if ellipse.is_projective { "проекция 3D" } else { "эллипс" };
    let pol_lbl = if inverted_contrast { "инверт. контраст" } else { "прямой контраст" };
    let warn_txt = if m8_coherence < 0.35 {
        " ⚠ НИЗКАЯ КОГЕРЕНТНОСТЬ: на диске, похоже, концентрические кольца (>2.5 витков). Сначала прожгите Чирп-линейку (Этап 2A)!"
    } else {
        ""
    };
    let summary = format!(
        "Авто-трекинг Vernier v9.0 (20 полос m=2+m=8, {proj_lbl}, {pol_lbl}): сдвиг {:+.1}° (увер. {:.0}%, когер. {:.0}%){warn_txt}",
        last_drift, mean_conf * 100.0, (m8_coherence.clamp(0.0, 1.0)) * 100.0
    );
    Ok(PhotoTraceResult {
        rings: all_rings,
        drift_knots,
        weighted_drift_obs,
        base_angle_at_u0_deg,
        inverted_contrast,
        mean_confidence: mean_conf,
        summary,
    })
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
        detections.push(PhotoRingDetection {
            u, angle_deg: peak_deg, confidence: conf, harmonic_m: m, weight: (conf * conf).max(0.05),
        });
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
    let mut weighted_drift_obs = Vec::with_capacity(rings_n);
    drift_knots.push((0.0, 0.0));
    for ri in 0..rings_n {
        let d = unwrapped[ri] - base;
        drift_knots.push((detections[ri].u, d));
        weighted_drift_obs.push((detections[ri].u, d, detections[ri].weight));
    }
    let last_drift = drift_knots.last().map(|x| x.1).unwrap_or(0.0);
    drift_knots.push((1.0, last_drift));
    let mean_conf = detections.iter().map(|d| d.confidence).sum::<f64>() / (rings_n as f64);
    let summary = format!(
        "Авто-трекинг фото ({rings_n} колец, m={m}): обнаружен суммарный сдвиг {:+.1}° (уверенность {:.0}%)",
        last_drift, mean_conf * 100.0
    );
    Ok(PhotoTraceResult {
        rings: detections,
        drift_knots,
        weighted_drift_obs,
        base_angle_at_u0_deg: base,
        inverted_contrast: false,
        mean_confidence: mean_conf,
        summary,
    })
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
        true_disc.inner_radius_mm += 0.14;
        true_disc.outer_radius_mm -= 0.085;
        true_disc.pitch_linear = 0.00055;
        true_disc.pitch_quadratic = -0.00035;
        true_disc.phase_corr_knots = vec![(0.0, 0.0), (0.25, 11.0), (0.5, -8.5), (0.75, 14.0), (1.0, 0.0)];

        let geo_true = SpiralGeometry::new(arita.media_type, &true_disc);
        let geo_init = SpiralGeometry::new(arita.media_type, &model_init);
        let mut obs = Vec::new();
        let (th0_true, th0_init) = (geo_true.arc_length_to_polar_exact(0.0).1, geo_init.arc_length_to_polar_exact(0.0).1);
        for i in 0..=16 {
            let u = (i as f64) / 16.0;
            let r_mm = geo_init.r_in + u * (geo_init.r_out - geo_init.r_in);
            let l_true = geo_true.arc_length_at_radius_mm(r_mm);
            let d_deg = ((geo_true.arc_length_to_polar_exact(l_true).1 - th0_true)
                - (geo_init.arc_length_to_polar_exact(l_true).1 - th0_init))
                .to_degrees();
            obs.push((u, d_deg));
        }
        let upd = solve_visual_phase_correction(arita.media_type, &model_init, &obs, true).unwrap();
        assert!(upd.final_residual_rms_deg < 0.25, "rms={}", upd.final_residual_rms_deg);
    }

    #[test]
    fn test_projective_35deg_tilt_inverted_contrast_and_flash_glare() {
        let f_len = 900.0_f64;
        let dist = 260.0_f64;
        let alpha = 35.0_f64.to_radians();
        let roll = 20.0_f64.to_radians();
        let project = |x_mm: f64, y_mm: f64| -> (f64, f64) {
            let xr = x_mm * roll.cos() - y_mm * roll.sin();
            let yr = x_mm * roll.sin() + y_mm * roll.cos();
            let z = dist - yr * alpha.sin();
            (320.0 + f_len * xr / z, 320.0 + f_len * (yr * alpha.cos()) / z)
        };
        let rim_pts: Vec<(f64, f64)> = (0..5)
            .map(|i| {
                let a = 0.2 + (i as f64) * std::f64::consts::TAU / 5.0;
                project(60.0 * a.cos(), 60.0 * a.sin())
            })
            .collect();
        let center_pt = project(0.0, 0.0);
        let hom = fit_disc_homography(&rim_pts, Some(center_pt)).expect("homography failed");
        assert!(hom.is_projective);

        for &r_t in &[24.0, 40.0, 58.0] {
            let (px, py) = project(r_t * 0.6, r_t * 0.8);
            let (xm, ym) = hom.photo_px_to_disc_mm(px, py);
            let r_est = (xm * xm + ym * ym).sqrt();
            assert!((r_est - r_t).abs() < 1e-3, "r_t={r_t}, r_est={r_est}");
        }

        let arita = &builtin_presets()[0];
        let mut s = RenderSettings::from_preset(arita);
        s.calibration_mode = true;
        s.calibration_pattern = CalibrationPatternMode::MultiZoneSpokes;
        let t_sz = 512usize;
        let target = build_calibration_pattern(t_sz, &s);

        let sz = 640usize;
        let mut rgba = vec![0u8; sz * sz * 4];
        let r_in = s.inner_radius_mm;
        let r_out = s.outer_radius_mm;
        for y in 0..sz {
            for x in 0..sz {
                let (xm, ym) = hom.photo_px_to_disc_mm(x as f64, y as f64);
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
                    let sig = if bit >= 128 { -16.0 } else { 16.0 };
                    let glare = 40.0 * (xm / 60.0) - 25.0 * (ym / 60.0);
                    let blob = if ((xm - 28.0).powi(2) + (ym - 15.0).powi(2)) < 144.0 { 160.0 } else { 0.0 };
                    v = (128.0 + sig + glare + blob).clamp(0.0, 255.0);
                }
                let i = (y * sz + x) * 4;
                rgba[i] = v as u8; rgba[i + 1] = v as u8; rgba[i + 2] = v as u8; rgba[i + 3] = 255;
            }
        }
        let photo = SourcePhoto { width: sz, height: sz, rgba };
        let tr = auto_trace_vernier_from_photo(&photo, &hom, r_in, r_out).unwrap();
        assert!(tr.inverted_contrast, "must auto-detect inverted contrast");
        let outer_drift = tr.drift_knots.last().unwrap().1;
        assert!((outer_drift - 135.0).abs() < 3.0, "outer_drift={outer_drift}");
    }

    #[test]
    fn test_ellipse_fit_and_vernier_photo_tracker_on_real_target() {
        let true_el = EllipseFit::from_affine(310.0, 290.0, 210.0, 172.0, 0.42);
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
        assert!((outer_drift - 135.0).abs() < 3.0, "outer_drift={outer_drift}");
    }

    #[test]
    fn test_chirp_eye_auto_detector_recovers_147_turns_under_rainbow_glare() {
        let arita = &builtin_presets()[0];
        let mut s = RenderSettings::from_preset(arita);
        s.calibration_mode = true;
        s.calibration_pattern = CalibrationPatternMode::CoarsePitchSweep;
        s.pitch_sweep_span_pct = 0.50;

        let r_in = s.inner_radius_mm;
        let r_out = s.outer_radius_mm;
        let geo = SpiralGeometry::new(arita.media_type, &s);
        let p_mm = geo.avg_pitch_um() * 1e-3;
        let eps_true = 0.0032;
        let r_out_true = (r_in * r_in + (r_out * r_out - r_in * r_in) * (1.0 + eps_true)).sqrt();

        let sz = 640usize;
        let mut rgba = vec![0u8; sz * sz * 4];
        let el = EllipseFit::from_affine(320.0, 320.0, 260.0, 220.0, 0.25);
        let span = r_out - r_in;
        let a_c = 2.0 * 0.005 / span;
        let b_c = -0.005 - a_c * r_in;
        let coeff = std::f64::consts::PI / p_mm;
        let phi_at = |r: f64| -> f64 {
            coeff * (0.5 * a_c * r * r + b_c * r - a_c * r_in * r_in * r.ln() + b_c * r_in * r_in / r)
        };
        let phi0 = phi_at(r_in);

        for y in 0..sz {
            for x in 0..sz {
                let (xm, ym) = el.photo_px_to_disc_mm(x as f64, y as f64);
                let r = (xm * xm + ym * ym).sqrt();
                let mut v = 25.0;
                if r >= r_in && r <= r_out {
                    let th = ym.atan2(xm);
                    let net_phi = (phi_at(r) - phi0) - coeff * eps_true * (r + r_in * r_in / r);
                    let sig = if (4.0 * (th - net_phi)).cos() >= 0.0 { 18.0 } else { -18.0 };
                    let rainbow = 42.0 * (2.0 * th + 0.7).cos();
                    v = (128.0 + sig + rainbow).clamp(0.0, 255.0);
                }
                let i = (y * sz + x) * 4;
                rgba[i] = v as u8; rgba[i + 1] = v as u8; rgba[i + 2] = v as u8; rgba[i + 3] = 255;
            }
        }
        let photo = SourcePhoto { width: sz, height: sz, rgba };
        let res = auto_detect_chirp_eye_from_photo(&photo, &el, r_in, r_out, 0.50).unwrap();
        let upd = apply_chirp_u_selection(arita.media_type, &s, res.u_star, 0.50);
        assert!(res.snr > 2.5, "snr={}", res.snr);
        assert!((upd.outer_radius_mm - r_out_true).abs() < 0.004, "est={} true={}", upd.outer_radius_mm, r_out_true);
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
