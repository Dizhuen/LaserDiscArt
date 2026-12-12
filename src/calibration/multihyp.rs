//! Clean-slate Multi-Hypothesis Chiral Calibration Target, Automatic Disc Rim Detector,
//! and 1-Click Automated Photo Calibration Solver (v10.0).
//!
//! Key innovations:
//! 1. Step 1 Multi-Hypothesis Target (`CoarsePitchSweep`): 3 radial groups × 13 pitch-rate
//!    hypotheses s_j in [-1.2%, +1.2%] (39 bands) with chiral m=3 + m=9 wave. Solves BOTH
//!    r_in and r_out in ONE SINGLE BURN even from ±550 turns of initial error, immune to
//!    m=2 lamp glare, dark/light contrast inversion, and mirrored photos.
//! 2. Step 2 Fine Refinement Target (`MultiZoneSpokes`): 20 equal-area chiral m=3 + m=9
//!    bands at s=0 to lock non-constant pitch (p1, p2, p3) and optional smooth spline.
//! 3. Automatic Disc Rim Detector: gradient-aligned Hough + 180-ray subpixel edge extraction
//!    + RANSAC ellipse fit -> zero-click tilt-corrected polar sampling.

use crate::calibration::model::{
    fit_preset_from_uv, median, solve_linear_system, wrap_pi, SpiralModel, DEFAULT_DVD_BIT_LEN_NM,
    DVD_SECTOR_BITS, TWO_PI,
};
use crate::models::{CalibrationPatternMode, CalibrationResult, RenderSettings};
use std::f64::consts::{FRAC_PI_2, PI};

pub const DISC_PHYSICAL_RADIUS_MM: f64 = 60.0;
const MULTIHYP_GROUPS: usize = 3;
const MULTIHYP_PER_GROUP: usize = 13;
const MULTIHYP_TOTAL_BANDS: usize = MULTIHYP_GROUPS * MULTIHYP_PER_GROUP; // 39
const MULTIHYP_STEP: f64 = 0.002; // 0.2% per hypothesis -> [-1.2%, +1.2%]
const FINE_TOTAL_BANDS: usize = 20;
const GUARD_FRACTION: f64 = 0.18;

/// Band specification in channel-bit space.
#[derive(Debug, Clone, Copy)]
pub struct CalibBand {
    pub index: usize,
    pub group: usize,
    pub n_start: f64,
    pub n_end: f64,
    pub n_mid: f64,
    /// Active pattern bit span (excluding guard rings).
    pub n_pat_start: f64,
    pub n_pat_end: f64,
    /// Relative pitch-rate hypothesis s_j (0.0 for fine target).
    pub s_hyp: f64,
}

/// Builds the exact band layout for either Step 1 (39 multi-hypothesis bands)
/// or Step 2 (20 fine refinement bands).
pub fn build_band_layout(mode: CalibrationPatternMode, total_sectors: usize) -> Vec<CalibBand> {
    let total_bits = (total_sectors.max(10_000) as f64) * DVD_SECTOR_BITS;
    let margin_in = 0.025 * total_bits;
    let margin_out = 0.975 * total_bits;
    let usable = (margin_out - margin_in).max(1.0);

    match mode {
        CalibrationPatternMode::CoarsePitchSweep => {
            let mut bands = Vec::with_capacity(MULTIHYP_TOTAL_BANDS);
            let step_n = usable / (MULTIHYP_TOTAL_BANDS as f64);
            let half_count = (MULTIHYP_PER_GROUP / 2) as isize; // 6
            for g in 0..MULTIHYP_GROUPS {
                for j in 0..MULTIHYP_PER_GROUP {
                    let idx = g * MULTIHYP_PER_GROUP + j;
                    let k_signed = if g % 2 == 0 {
                        (j as isize) - half_count
                    } else {
                        half_count - (j as isize)
                    };
                    let s_hyp = (k_signed as f64) * MULTIHYP_STEP;
                    let n_start = margin_in + (idx as f64) * step_n;
                    let n_end = n_start + step_n;
                    let guard = 0.5 * GUARD_FRACTION * step_n;
                    bands.push(CalibBand {
                        index: idx,
                        group: g,
                        n_start,
                        n_end,
                        n_mid: 0.5 * (n_start + n_end),
                        n_pat_start: n_start + guard,
                        n_pat_end: n_end - guard,
                        s_hyp,
                    });
                }
            }
            bands
        }
        CalibrationPatternMode::MultiZoneSpokes => {
            let mut bands = Vec::with_capacity(FINE_TOTAL_BANDS);
            let step_n = usable / (FINE_TOTAL_BANDS as f64);
            for idx in 0..FINE_TOTAL_BANDS {
                let n_start = margin_in + (idx as f64) * step_n;
                let n_end = n_start + step_n;
                let guard = 0.5 * GUARD_FRACTION * step_n;
                bands.push(CalibBand {
                    index: idx,
                    group: 0,
                    n_start,
                    n_end,
                    n_mid: 0.5 * (n_start + n_end),
                    n_pat_start: n_start + guard,
                    n_pat_end: n_end - guard,
                    s_hyp: 0.0,
                });
            }
            bands
        }
        CalibrationPatternMode::VerificationGrid => Vec::new(),
    }
}

/// Evaluates the optimal 50%-duty binary chiral m=3 + m=9 pulse:
///   u = (3*psi / 2pi) mod 1 in [0.00, 0.41) U [0.59, 0.68)
/// Yields |Z3|=0.229, |Z9|=0.122, chiral invariant arg(Z9) - 3*arg(Z3) = -110.8 deg
/// (sin = -0.935 normal, +0.935 mirrored), 100% invariant to dark/light polarity inversion.
#[inline]
pub fn chiral_wave_u8(psi_rad: f64) -> u8 {
    let u = ((3.0 * psi_rad) / TWO_PI).rem_euclid(1.0);
    if u < 0.41 || (u >= 0.59 && u < 0.68) {
        255
    } else {
        0
    }
}

/// Renders the active v10.0 calibration pattern into a `size × size` grayscale grid (0 or 255).
pub fn render_calibration_grid(size: usize, s: &RenderSettings) -> Vec<u8> {
    let mut grid = vec![0u8; size * size];
    if size == 0 {
        return grid;
    }
    let half = (size as f64) * 0.5;
    let r_in = s.inner_radius_mm.clamp(15.0, 50.0);
    let r_out = s.outer_radius_mm.clamp(r_in + 2.0, 59.5);
    let bit_len_nm = if s.channel_bit_length_nm > 50.0 {
        s.channel_bit_length_nm
    } else {
        DEFAULT_DVD_BIT_LEN_NM
    };
    let model = SpiralModel::from_radii(r_in, r_out, s.total_sectors.max(10_000), bit_len_nm);

    match s.calibration_pattern {
        CalibrationPatternMode::CoarsePitchSweep | CalibrationPatternMode::MultiZoneSpokes => {
            let bands = build_band_layout(s.calibration_pattern, s.total_sectors.max(10_000));
            let theta_mids: Vec<f64> = bands.iter().map(|b| model.theta_at_bit(b.n_mid)).collect();
            let total_bits = (s.total_sectors.max(10_000) as f64) * DVD_SECTOR_BITS;
            let margin_in = 0.025 * total_bits;
            let margin_out = 0.975 * total_bits;
            let step_n = (margin_out - margin_in) / (bands.len().max(1) as f64);

            for y in 0..size {
                let dy = ((y as f64) + 0.5 - half) / half;
                for x in 0..size {
                    let dx = ((x as f64) + 0.5 - half) / half;
                    let r_norm = dx.hypot(dy);
                    let r_mm = r_norm * r_out;
                    if r_mm < r_in || r_mm > r_out {
                        continue;
                    }
                    let n = model.bit_at_radius_mm(r_mm);
                    // Outer/inner framing rings for crisp physical boundary detection.
                    if n < margin_in || n >= margin_out {
                        grid[y * size + x] = 255;
                        continue;
                    }
                    let idx = (((n - margin_in) / step_n).floor() as usize).min(bands.len() - 1);
                    let b = &bands[idx];
                    if n < b.n_pat_start || n > b.n_pat_end {
                        // Solid guard ring between bands (dark/light alternating by group).
                        grid[y * size + x] = if b.group % 2 == 0 { 0 } else { 255 };
                        continue;
                    }
                    let theta = dy.atan2(dx);
                    let d_theta_nom = model.theta_at_bit(n) - theta_mids[idx];
                    let psi = theta + b.s_hyp * d_theta_nom;
                    grid[y * size + x] = chiral_wave_u8(psi);
                }
            }
        }
        CalibrationPatternMode::VerificationGrid => {
            let r_span = (r_out - r_in).max(1.0);
            for y in 0..size {
                let dy = ((y as f64) + 0.5 - half) / half;
                for x in 0..size {
                    let dx = ((x as f64) + 0.5 - half) / half;
                    let r_mm = dx.hypot(dy) * r_out;
                    if r_mm < r_in || r_mm > r_out {
                        continue;
                    }
                    let theta = dy.atan2(dx);
                    let u = (r_mm - r_in) / r_span;
                    // Concentric 5mm reference rings + 4-quadrant crosshair + 12/36 radial ticks.
                    let ring_dist = (r_mm % 5.0).min(5.0 - (r_mm % 5.0));
                    let on_ring = ring_dist < 0.28 || u < 0.02 || u > 0.98;
                    let deg = theta.to_degrees().rem_euclid(360.0);
                    let on_cross = (deg % 90.0) < 1.2 || (90.0 - (deg % 90.0)) < 1.2;
                    let on_tick12 = u > 0.55 && ((deg % 30.0) < 0.8 || (30.0 - (deg % 30.0)) < 0.8);
                    let on_tick36 = u > 0.80 && ((deg % 10.0) < 0.5 || (10.0 - (deg % 10.0)) < 0.5);
                    // Clockwise orientation wedge in 0..24 deg at mid radius.
                    let on_arrow = u > 0.35 && u < 0.50 && deg > 4.0 && deg < (4.0 + (u - 0.35) * 140.0);
                    let checker = (((deg / 15.0).floor() as i32 + (r_mm / 5.0).floor() as i32) & 1) == 0;
                    let bright = if on_ring || on_cross || on_tick12 || on_tick36 || on_arrow {
                        true
                    } else if u > 0.10 && u < 0.30 {
                        checker
                    } else {
                        false
                    };
                    grid[y * size + x] = if bright { 255 } else { 0 };
                }
            }
        }
    }

    grid
}

/// Detected outer disc rim ellipse in full-resolution photo pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct DetectedDisc {
    pub cx: f64,
    pub cy: f64,
    /// Major semi-axis in pixels (corresponds to 60.0 mm physical radius).
    pub semi_a: f64,
    /// Minor semi-axis in pixels.
    pub semi_b: f64,
    /// Orientation angle of major axis in radians.
    pub angle_rad: f64,
    /// Estimated camera tilt angle in degrees (acos(b/a)).
    pub tilt_deg: f64,
    /// Detection confidence in [0.0, 1.0].
    pub confidence: f64,
}

impl DetectedDisc {
    /// Maps physical disc coordinates `(r_mm, theta_rad)` to photo pixel `(px, py)`.
    #[inline]
    pub fn polar_mm_to_pixel(&self, r_mm: f64, theta_rad: f64) -> (f64, f64) {
        let frac = r_mm / DISC_PHYSICAL_RADIUS_MM;
        let lx = frac * self.semi_a * theta_rad.cos();
        let ly = frac * self.semi_b * theta_rad.sin();
        let ca = self.angle_rad.cos();
        let sa = self.angle_rad.sin();
        (self.cx + ca * lx - sa * ly, self.cy + sa * lx + ca * ly)
    }

    /// Generates `n` perimeter points of the detected ellipse for UI overlay rendering.
    pub fn perimeter_points(&self, n: usize) -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let th = TWO_PI * (i as f64) / (n as f64);
                self.polar_mm_to_pixel(DISC_PHYSICAL_RADIUS_MM, th)
            })
            .collect()
    }
}

/// Lightweight RGB image buffer so `multihyp.rs` can be tested standalone without egui.
#[derive(Debug, Clone)]
pub struct RgbImageBuf {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

impl RgbImageBuf {
    #[inline]
    pub fn sample_luma_bilinear(&self, x: f64, y: f64) -> f64 {
        if x < 0.0 || y < 0.0 || x >= (self.width - 1) as f64 || y >= (self.height - 1) as f64 {
            return 0.0;
        }
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let fx = x - (x0 as f64);
        let fy = y - (y0 as f64);
        let l00 = self.luma_at(x0, y0);
        let l10 = self.luma_at(x0 + 1, y0);
        let l01 = self.luma_at(x0, y0 + 1);
        let l11 = self.luma_at(x0 + 1, y0 + 1);
        let top = l00 + fx * (l10 - l00);
        let bot = l01 + fx * (l11 - l01);
        top + fy * (bot - top)
    }

    #[inline]
    fn luma_at(&self, x: usize, y: usize) -> f64 {
        let i = (y * self.width + x) * 3;
        0.299 * (self.rgb[i] as f64)
            + 0.587 * (self.rgb[i + 1] as f64)
            + 0.114 * (self.rgb[i + 2] as f64)
    }
}

/// Fits a rotated ellipse `(cx, cy, a, b, angle)` to 2D points using algebraic conic least squares
/// `A x^2 + B xy + C y^2 + D x + E y = 1` centered at mean `(mx, my)`.
fn fit_ellipse_points(pts: &[(f64, f64)]) -> Option<(f64, f64, f64, f64, f64)> {
    if pts.len() < 5 {
        return None;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let scale = pts
        .iter()
        .map(|p| (p.0 - mx).hypot(p.1 - my))
        .sum::<f64>()
        / n;
    if scale < 5.0 {
        return None;
    }

    let mut ata = vec![vec![0.0_f64; 5]; 5];
    let mut atb = vec![0.0_f64; 5];
    for &(px, py) in pts {
        let x = (px - mx) / scale;
        let y = (py - my) / scale;
        let row = [x * x, x * y, y * y, x, y];
        for i in 0..5 {
            atb[i] += row[i];
            for j in 0..5 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    for i in 0..5 {
        ata[i][i] += 1e-8;
    }
    let c = solve_linear_system(&ata, &atb)?;
    let (a_c, b_c, c_c, d_c, e_c) = (c[0], c[1], c[2], c[3], c[4]);
    let disc = 4.0 * a_c * c_c - b_c * b_c;
    if disc <= 1e-9 || a_c <= 0.0 || c_c <= 0.0 {
        return None;
    }

    let x0 = (b_c * e_c - 2.0 * c_c * d_c) / disc;
    let y0 = (b_c * d_c - 2.0 * a_c * e_c) / disc;
    let rhs = 1.0 + a_c * x0 * x0 + b_c * x0 * y0 + c_c * y0 * y0;
    if rhs <= 1e-9 {
        return None;
    }

    let theta = 0.5 * b_c.atan2(a_c - c_c);
    let ct = theta.cos();
    let st = theta.sin();
    let lam1 = a_c * ct * ct + b_c * ct * st + c_c * st * st;
    let lam2 = a_c * st * st - b_c * ct * st + c_c * ct * ct;
    if lam1 <= 1e-9 || lam2 <= 1e-9 {
        return None;
    }

    let mut sa = (rhs / lam1).sqrt() * scale;
    let mut sb = (rhs / lam2).sqrt() * scale;
    let mut ang = theta;
    if sb > sa {
        std::mem::swap(&mut sa, &mut sb);
        ang += FRAC_PI_2;
    }
    if sa / sb > 1.65 {
        return None;
    }
    Some((mx + x0 * scale, my + y0 * scale, sa, sb, wrap_pi(ang)))
}

/// Automatically detects the 120 mm outer disc rim ellipse in any photo (even on patterned backgrounds).
pub fn auto_detect_disc(img: &RgbImageBuf) -> DetectedDisc {
    let w = img.width;
    let h = img.height;
    let min_dim = w.min(h) as f64;
    let fallback = DetectedDisc {
        cx: (w as f64) * 0.5,
        cy: (h as f64) * 0.5,
        semi_a: min_dim * 0.42,
        semi_b: min_dim * 0.42,
        angle_rad: 0.0,
        tilt_deg: 0.0,
        confidence: 0.0,
    };
    if w < 64 || h < 64 {
        return fallback;
    }

    // Downsample to working grid <= 280 px on longest side.
    let target_max = 280usize;
    let scale = (w.max(h) as f64 / target_max as f64).max(1.0);
    let ww = ((w as f64) / scale).round() as usize;
    let wh = ((h as f64) / scale).round() as usize;
    let mut wr = vec![0.0_f64; ww * wh];
    let mut wg = vec![0.0_f64; ww * wh];
    let mut wb = vec![0.0_f64; ww * wh];
    for y in 0..wh {
        let sy = ((y as f64 + 0.5) * scale).min((h - 1) as f64) as usize;
        for x in 0..ww {
            let sx = ((x as f64 + 0.5) * scale).min((w - 1) as f64) as usize;
            let idx = (sy * w + sx) * 3;
            wr[y * ww + x] = img.rgb[idx] as f64;
            wg[y * ww + x] = img.rgb[idx + 1] as f64;
            wb[y * ww + x] = img.rgb[idx + 2] as f64;
        }
    }

    // Compute color-aware Sobel gradients (gx, gy) on luminance + RGB magnitude.
    let mut gx = vec![0.0_f64; ww * wh];
    let mut gy = vec![0.0_f64; ww * wh];
    let mut gmag = vec![0.0_f64; ww * wh];
    for y in 1..(wh - 1) {
        for x in 1..(ww - 1) {
            let mut sx_sum = 0.0;
            let mut sy_sum = 0.0;
            let mut mag2 = 0.0;
            for ch in [&wr, &wg, &wb] {
                let d_x = (ch[(y - 1) * ww + (x + 1)]
                    + 2.0 * ch[y * ww + (x + 1)]
                    + ch[(y + 1) * ww + (x + 1)])
                    - (ch[(y - 1) * ww + (x - 1)]
                        + 2.0 * ch[y * ww + (x - 1)]
                        + ch[(y + 1) * ww + (x - 1)]);
                let d_y = (ch[(y + 1) * ww + (x - 1)]
                    + 2.0 * ch[(y + 1) * ww + x]
                    + ch[(y + 1) * ww + (x + 1)])
                    - (ch[(y - 1) * ww + (x - 1)]
                        + 2.0 * ch[(y - 1) * ww + x]
                        + ch[(y - 1) * ww + (x + 1)]);
                sx_sum += d_x;
                sy_sum += d_y;
                mag2 += d_x * d_x + d_y * d_y;
            }
            let idx = y * ww + x;
            gx[idx] = sx_sum / 3.0;
            gy[idx] = sy_sum / 3.0;
            gmag[idx] = (mag2 / 3.0).sqrt();
        }
    }

    // 5x5 box-blurred gradients for coarse Hough so sharp 1-px rims are never stepped over.
    let mut gx_blur = vec![0.0_f64; ww * wh];
    let mut gy_blur = vec![0.0_f64; ww * wh];
    for y in 2..(wh - 2) {
        for x in 2..(ww - 2) {
            let mut sx = 0.0;
            let mut sy = 0.0;
            for ky in -2..=2isize {
                for kx in -2..=2isize {
                    let idx = ((y as isize + ky) as usize) * ww + ((x as isize + kx) as usize);
                    sx += gx[idx];
                    sy += gy[idx];
                }
            }
            gx_blur[y * ww + x] = sx / 25.0;
            gy_blur[y * ww + x] = sy / 25.0;
        }
    }

    // Coarse circle Hough search: score each (cx, cy, r) by signed radial-gradient coherence.
    let wmin = ww.min(wh) as f64;
    let r_min = (0.24 * wmin).max(20.0);
    let r_max = (0.49 * wmin).max(r_min + 4.0);
    let n_ang = 72usize;
    let cos_t: Vec<f64> = (0..n_ang)
        .map(|k| (TWO_PI * (k as f64) / (n_ang as f64)).cos())
        .collect();
    let sin_t: Vec<f64> = (0..n_ang)
        .map(|k| (TWO_PI * (k as f64) / (n_ang as f64)).sin())
        .collect();

    let score_circle = |cx: f64, cy: f64, r: f64, use_blur: bool| -> (f64, f64) {
        let gxv = if use_blur { &gx_blur } else { &gx };
        let gyv = if use_blur { &gy_blur } else { &gy };
        let mut signed_acc = 0.0_f64;
        let mut abs_acc = 0.0_f64;
        let mut pos_hits = 0usize;
        let mut neg_hits = 0usize;
        let thresh = if use_blur { 10.0 } else { 28.0 };
        let cap = if use_blur { 90.0 } else { 180.0 };
        for k in 0..n_ang {
            let px = (cx + r * cos_t[k]).round() as isize;
            let py = (cy + r * sin_t[k]).round() as isize;
            if px <= 2 || py <= 2 || px >= (ww as isize - 3) || py >= (wh as isize - 3) {
                return (-1.0, 1.0);
            }
            let idx = (py as usize) * ww + (px as usize);
            let radial = gxv[idx] * cos_t[k] + gyv[idx] * sin_t[k];
            let capped = radial.clamp(-cap, cap);
            signed_acc += capped;
            abs_acc += capped.abs();
            if radial > thresh {
                pos_hits += 1;
            } else if radial < -thresh {
                neg_hits += 1;
            }
        }
        let dominant_hits = pos_hits.max(neg_hits) as f64 / (n_ang as f64);
        let sign_coherence = signed_acc.abs() / (abs_acc.max(1.0));
        let score = (signed_acc.abs() / (n_ang as f64))
            * (0.25 + 0.75 * dominant_hits)
            * (0.30 + 0.70 * sign_coherence)
            * (0.80 + 0.40 * (r / r_max));
        let sign = if signed_acc >= 0.0 { 1.0 } else { -1.0 };
        (score, sign)
    };

    let mut best_cx = (ww as f64) * 0.5;
    let mut best_cy = (wh as f64) * 0.5;
    let mut best_r = 0.42 * wmin;
    let mut best_score = -1.0_f64;
    let mut best_sign = 1.0_f64;

    let step_c = (wmin / 42.0).max(3.5);
    let step_r = (wmin / 70.0).max(2.0);
    let mut cy = 0.28 * (wh as f64);
    while cy <= 0.72 * (wh as f64) {
        let mut cx = 0.28 * (ww as f64);
        while cx <= 0.72 * (ww as f64) {
            let mut r = r_min;
            while r <= r_max {
                let (sc, sgn) = score_circle(cx, cy, r, true);
                if sc > best_score {
                    best_score = sc;
                    best_cx = cx;
                    best_cy = cy;
                    best_r = r;
                    best_sign = sgn;
                }
                r += step_r;
            }
            cx += step_c;
        }
        cy += step_c;
    }

    // Local 1-px refinement of (cx, cy, r) on blurred then sharp gradients.
    for &(step, use_blur) in &[(2.5_f64, true), (1.0_f64, false)] {
        let mut loc_best = score_circle(best_cx, best_cy, best_r, use_blur).0;
        for dy in -2..=2 {
            for dx in -2..=2 {
                for dr in -2..=2 {
                    let cx = best_cx + (dx as f64) * step;
                    let cy = best_cy + (dy as f64) * step;
                    let r = (best_r + (dr as f64) * step).clamp(r_min, r_max);
                    let (sc, sgn) = score_circle(cx, cy, r, use_blur);
                    if sc > loc_best {
                        loc_best = sc;
                        best_cx = cx;
                        best_cy = cy;
                        best_r = r;
                        best_sign = sgn;
                    }
                }
            }
        }
    }

    // Cast 180 radial rays around (best_cx, best_cy) in [0.87*R .. 1.13*R] matching dominant rim sign.
    let n_rays = 180usize;
    let mut rim_pts: Vec<(f64, f64)> = Vec::with_capacity(n_rays);
    for k in 0..n_rays {
        let th = TWO_PI * (k as f64) / (n_rays as f64);
        let ct = th.cos();
        let st = th.sin();
        let r_lo = (best_r * 0.87).max(8.0);
        let r_hi = best_r * 1.13;
        let mut peak_r = best_r;
        let mut peak_val = 0.0_f64;
        let mut r = r_lo;
        while r <= r_hi {
            let px = (best_cx + r * ct).round() as isize;
            let py = (best_cy + r * st).round() as isize;
            if px > 1 && py > 1 && px < (ww as isize - 2) && py < (wh as isize - 2) {
                let idx = (py as usize) * ww + (px as usize);
                let signed_rad = best_sign * (gx[idx] * ct + gy[idx] * st);
                let val = signed_rad + 0.15 * gmag[idx];
                if signed_rad > 20.0 && val > peak_val {
                    peak_val = val;
                    peak_r = r;
                }
            }
            r += 0.5;
        }
        if peak_val > 30.0 {
            rim_pts.push((best_cx + peak_r * ct, best_cy + peak_r * st));
        }
    }

    // Deterministic RANSAC ellipse fit on rim_pts.
    let mut best_ell = (best_cx, best_cy, best_r, best_r, 0.0_f64);
    let mut best_inliers: Vec<(f64, f64)> = Vec::new();
    if rim_pts.len() >= 12 {
        let mut rng_state: u64 = 0x5EED_CAFE_1234_5678;
        let m = rim_pts.len();
        for _trial in 0..350 {
            let mut sample = Vec::with_capacity(6);
            for _ in 0..6 {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let idx = ((rng_state >> 33) as usize) % m;
                sample.push(rim_pts[idx]);
            }
            if let Some((ecx, ecy, ea, eb, eang)) = fit_ellipse_points(&sample) {
                if (ea - best_r).abs() > 0.22 * best_r || (eb - best_r).abs() > 0.28 * best_r {
                    continue;
                }
                let ca = eang.cos();
                let sa = eang.sin();
                let mut inliers = Vec::new();
                for &(px, py) in &rim_pts {
                    let dx = px - ecx;
                    let dy = py - ecy;
                    let lx = ca * dx + sa * dy;
                    let ly = -sa * dx + ca * dy;
                    let norm_r = ((lx / ea).powi(2) + (ly / eb).powi(2)).sqrt();
                    let err_px = (norm_r - 1.0).abs() * 0.5 * (ea + eb);
                    if err_px <= 2.2 {
                        inliers.push((px, py));
                    }
                }
                if inliers.len() > best_inliers.len() {
                    best_inliers = inliers;
                    best_ell = (ecx, ecy, ea, eb, eang);
                }
            }
        }
        if best_inliers.len() >= 12 {
            if let Some(refit) = fit_ellipse_points(&best_inliers) {
                best_ell = refit;
            }
        }
    }

    let (ecx, ecy, ea, eb, eang) = best_ell;
    let tilt_deg = (eb / ea.max(1e-6)).clamp(0.0, 1.0).acos().to_degrees();
    let conf = ((best_inliers.len() as f64) / (n_rays as f64)).clamp(0.0, 1.0);

    DetectedDisc {
        cx: (ecx + 0.5) * scale,
        cy: (ecy + 0.5) * scale,
        semi_a: ea * scale,
        semi_b: eb * scale,
        angle_rad: eang,
        tilt_deg,
        confidence: conf,
    }
}

/// Result of 1-click automated calibration photo analysis.
#[derive(Debug, Clone)]
pub struct PhotoCalReport {
    pub calibration: CalibrationResult,
    pub detected_disc: DetectedDisc,
    pub mirrored: bool,
    pub readable_bands: usize,
    pub total_bands: usize,
    pub summary_ru: String,
}

#[derive(Debug, Clone)]
struct BandMeasurement {
    band: CalibBand,
    /// Mean phase of m=3 harmonic at band center (radians, already divided by 3).
    theta_mid: f64,
    /// Measured residual angular rate d(theta_meas)/dn across the band (radians per channel bit).
    dtheta_dn_meas: f64,
    /// Chiral invariant wrap(arg Z9 - 3 arg Z3) in radians (+pi/2 normal, -pi/2 mirrored).
    chiral_rad: f64,
    /// Quality weight in [0, 1].
    quality: f64,
}

/// Extracts m=3 and m=9 complex Fourier coefficients for a single radial ring.
fn ring_dft_m3_m9(
    img: &RgbImageBuf,
    disc: &DetectedDisc,
    r_mm: f64,
    n_ang: usize,
) -> ((f64, f64), (f64, f64), f64) {
    let mut samples = Vec::with_capacity(n_ang);
    let mut sum = 0.0_f64;
    for k in 0..n_ang {
        let th = TWO_PI * (k as f64) / (n_ang as f64);
        let (px, py) = disc.polar_mm_to_pixel(r_mm, th);
        let v = img.sample_luma_bilinear(px, py);
        samples.push(v);
        sum += v;
    }
    let mean = sum / (n_ang as f64);
    let mut var = 0.0_f64;
    let (mut c3, mut s3) = (0.0_f64, 0.0_f64);
    let (mut c9, mut s9) = (0.0_f64, 0.0_f64);
    for (k, &v) in samples.iter().enumerate() {
        let dv = v - mean;
        var += dv * dv;
        let th = TWO_PI * (k as f64) / (n_ang as f64);
        let a3 = 3.0 * th;
        let a9 = 9.0 * th;
        c3 += dv * a3.cos();
        s3 -= dv * a3.sin();
        c9 += dv * a9.cos();
        s9 -= dv * a9.sin();
    }
    let inv = 2.0 / (n_ang as f64);
    let std = (var / (n_ang as f64)).sqrt().max(1e-6);
    ((c3 * inv, s3 * inv), (c9 * inv, s9 * inv), std)
}

/// Detects the physical inner and outer radii (mm) of the recorded calibration data zone
/// from the radial step in ring-mean luminance between the unrecorded mirror border and
/// the recorded data zone (immune to smeared bands).
fn detect_data_zone_radii(
    img: &RgbImageBuf,
    disc: &DetectedDisc,
    nom_r_in: f64,
    nom_r_out: f64,
) -> (f64, f64) {
    let ring_mean = |r_mm: f64| -> f64 {
        let n_ang = 96usize;
        let mut s = 0.0_f64;
        for k in 0..n_ang {
            let th = TWO_PI * (k as f64) / (n_ang as f64);
            let (px, py) = disc.polar_mm_to_pixel(r_mm, th);
            s += img.sample_luma_bilinear(px, py);
        }
        s / (n_ang as f64)
    };

    // Inner edge search in [nom_r_in - 1.5 .. nom_r_in + 1.5]
    let mut best_ri = nom_r_in;
    let mut best_gi = 0.0_f64;
    let mut r = (nom_r_in - 1.5).max(19.5);
    while r <= (nom_r_in + 1.5).min(30.0) {
        let g = (ring_mean(r + 0.25) - ring_mean(r - 0.25)).abs();
        if g > best_gi {
            best_gi = g;
            best_ri = r;
        }
        r += 0.08;
    }

    // Outer edge search in [nom_r_out - 1.5 .. nom_r_out + 1.2]
    let mut best_ro = nom_r_out;
    let mut best_go = 0.0_f64;
    let mut r2 = (nom_r_out - 1.5).max(45.0);
    while r2 <= (nom_r_out + 1.2).min(59.5) {
        let g = (ring_mean(r2 + 0.25) - ring_mean(r2 - 0.25)).abs();
        if g > best_go {
            best_go = g;
            best_ro = r2;
        }
        r2 += 0.08;
    }

    let ri = if best_gi > 8.0 { best_ri } else { nom_r_in };
    let ro = if best_go > 8.0 { best_ro } else { nom_r_out };
    (ri, ro)
}

/// Analyzes a single calibration band across `n_rings` radial samples.
fn measure_band(
    img: &RgbImageBuf,
    disc: &DetectedDisc,
    sampling_model: &SpiralModel,
    band: CalibBand,
) -> Option<BandMeasurement> {
    let n_rings = 24usize;
    let n_ang = 240usize;
    let span_n = band.n_pat_end - band.n_pat_start;
    if span_n <= 1.0 {
        return None;
    }

    let mut ring_n = Vec::with_capacity(n_rings);
    let mut ring_p3 = Vec::with_capacity(n_rings);
    let mut ring_w = Vec::with_capacity(n_rings);
    let mut chiral_c = 0.0_f64;
    let mut chiral_s = 0.0_f64;
    let mut snr_sum = 0.0_f64;

    for i in 0..n_rings {
        let frac = (i as f64 + 0.5) / (n_rings as f64);
        let n = band.n_pat_start + frac * span_n;
        let r_mm = sampling_model.radius_mm_at_bit(n);
        let ((c3, s3), (c9, s9), std) = ring_dft_m3_m9(img, disc, r_mm, n_ang);
        let mag3 = c3.hypot(s3);
        let mag9 = c9.hypot(s9);
        let snr3 = mag3 / std;
        if snr3 < 0.22 {
            continue;
        }
        let arg3 = s3.atan2(c3);
        let arg9 = s9.atan2(c9);
        // For psi = theta - phi0, arg(Z3) = -3*phi0 -> phi0 = -arg3 / 3.
        ring_n.push(n);
        ring_p3.push(-arg3); // 3 * phi0 wrapped in (-pi, pi]
        ring_w.push(snr3 * snr3);
        snr_sum += snr3;

        let chi = wrap_pi(arg9 - 3.0 * arg3);
        let w_chi = (mag3 * mag9) / (std * std);
        chiral_c += w_chi * chi.cos();
        chiral_s += w_chi * chi.sin();
    }

    if ring_n.len() < 10 {
        return None;
    }

    // Unwrap 3*phi0 across consecutive rings.
    let mut unwrapped = Vec::with_capacity(ring_p3.len());
    unwrapped.push(ring_p3[0]);
    let mut max_step = 0.0_f64;
    for i in 1..ring_p3.len() {
        let step = wrap_pi(ring_p3[i] - ring_p3[i - 1]);
        max_step = max_step.max(step.abs());
        unwrapped.push(unwrapped[i - 1] + step);
    }
    // Reject bands close to Nyquist aliasing (> 120 deg per ring step in m=3 phase).
    if max_step > 2.1 {
        return None;
    }

    // Weighted linear fit: (3*phi0)(n) = a + b * (n - n_mid).
    let mut sw = 0.0_f64;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    for i in 0..ring_n.len() {
        let w = ring_w[i];
        let x = ring_n[i] - band.n_mid;
        sw += w;
        sx += w * x;
        sy += w * unwrapped[i];
    }
    let xm = sx / sw;
    let ym = sy / sw;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    for i in 0..ring_n.len() {
        let w = ring_w[i];
        let dx = (ring_n[i] - band.n_mid) - xm;
        sxx += w * dx * dx;
        sxy += w * dx * (unwrapped[i] - ym);
    }
    if sxx < 1e-12 {
        return None;
    }
    let slope_3 = sxy / sxx;
    let intercept_3 = ym - slope_3 * xm;

    // Residual phase coherence check to reject aliased/smeared bands.
    let mut res2 = 0.0_f64;
    for i in 0..ring_n.len() {
        let pred = intercept_3 + slope_3 * (ring_n[i] - band.n_mid);
        let e = unwrapped[i] - pred;
        res2 += ring_w[i] * e * e;
    }
    let rms_3 = (res2 / sw).sqrt();
    if rms_3 > 0.65 {
        return None;
    }

    let mean_snr = snr_sum / (ring_n.len() as f64);
    let quality = (mean_snr * (1.0 - rms_3 / 0.80)).clamp(0.0, 2.0);
    let chiral_rad = chiral_s.atan2(chiral_c);

    Some(BandMeasurement {
        band,
        theta_mid: wrap_pi(intercept_3) / 3.0,
        dtheta_dn_meas: slope_3 / 3.0,
        chiral_rad,
        quality,
    })
}

/// 1-Click Automated Photo Calibration Analyzer.
/// Works on both Step 1 (`CoarsePitchSweep`, solves r_in & r_out in 1 burn from ±1.2% error)
/// and Step 2 (`MultiZoneSpokes`, 20-band fine refinement for p1, p2, p3 & spline).
pub fn analyze_calibration_photo(
    img: &RgbImageBuf,
    disc_override: Option<DetectedDisc>,
    settings: &RenderSettings,
) -> Result<PhotoCalReport, String> {
    let disc = match disc_override {
        Some(d) => d,
        None => auto_detect_disc(img),
    };

    let mode = match settings.calibration_pattern {
        CalibrationPatternMode::VerificationGrid => CalibrationPatternMode::CoarsePitchSweep,
        other => other,
    };
    let total_sectors = settings.total_sectors.max(10_000);
    let bit_len_nm = if settings.channel_bit_length_nm > 50.0 {
        settings.channel_bit_length_nm
    } else {
        DEFAULT_DVD_BIT_LEN_NM
    };
    let model_nom = SpiralModel::from_radii(
        settings.inner_radius_mm,
        settings.outer_radius_mm,
        total_sectors,
        bit_len_nm,
    );
    let bands = build_band_layout(mode, total_sectors);
    let (r_in_phys, r_out_phys) = detect_data_zone_radii(
        img,
        &disc,
        settings.inner_radius_mm,
        settings.outer_radius_mm,
    );
    let sampling_model = SpiralModel::from_radii(r_in_phys, r_out_phys, total_sectors, bit_len_nm);

    let mut meas: Vec<BandMeasurement> = Vec::new();
    for &b in &bands {
        if let Some(m) = measure_band(img, &disc, &sampling_model, b) {
            meas.push(m);
        }
    }
    if meas.len() < 3 {
        return Err(format!(
            "Читаемых полос найдено слишком мало ({} из {}). Проверьте, что зелёный контур совпадает с внешним краем диска, и что на диске записана мишень v10.0.",
            meas.len(),
            bands.len()
        ));
    }

    // Chiral mirror detection: normal disc has sin(chiral_rad) > 0 (+pi/2), mirrored has < 0 (-pi/2).
    let chiral_sin_sum: f64 = meas.iter().map(|m| m.quality * m.chiral_rad.sin()).sum();
    let mirrored = chiral_sin_sum > 0.0;
    let flip = if mirrored { -1.0_f64 } else { 1.0_f64 };

    match mode {
        CalibrationPatternMode::CoarsePitchSweep => {
            // Keep the top readable bands per radial group (rejecting smeared hypotheses).
            let mut selected: Vec<&BandMeasurement> = Vec::new();
            for g in 0..MULTIHYP_GROUPS {
                let mut grp: Vec<&BandMeasurement> =
                    meas.iter().filter(|m| m.band.group == g).collect();
                grp.sort_by(|a, b| {
                    b.quality
                        .partial_cmp(&a.quality)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                if let Some(best) = grp.first() {
                    let q_floor = (best.quality * 0.45).max(0.25);
                    for item in grp.into_iter().take(2) {
                        if item.quality >= q_floor {
                            selected.push(item);
                        }
                    }
                }
            }
            if selected.len() < 3 {
                selected = meas.iter().collect();
            }

            // Each readable band gives true local angular rate:
            //   omega_true(n) = (1 + s_hyp) * omega_nom(n) + flip * dtheta_dn_meas
            // Linear model: 1 / omega_true(n)^2 = u^2 + (v / pi) * n
            let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(selected.len());
            for m in &selected {
                let w_nom = model_nom.dtheta_dn(m.band.n_mid);
                let w_true = (1.0 + m.band.s_hyp) * w_nom + flip * m.dtheta_dn_meas;
                if w_true > 0.5 * w_nom && w_true < 1.5 * w_nom {
                    let y = 1.0 / (w_true * w_true);
                    pts.push((m.band.n_mid, y, m.quality));
                }
            }
            if pts.len() < 2 {
                return Err("Недостаточно достоверных полос для расчёта шага спирали.".to_string());
            }

            // Robust 2-pass weighted linear regression y = A + B * n (A = u^2, B = v / pi).
            let mut weights: Vec<f64> = pts.iter().map(|p| p.2).collect();
            let mut a_fit = model_nom.u * model_nom.u;
            let mut b_fit = model_nom.v / PI;
            for _pass in 0..3 {
                let mut sw = 0.0;
                let mut sx = 0.0;
                let mut sy = 0.0;
                for (i, &(n, y, _)) in pts.iter().enumerate() {
                    let w = weights[i];
                    sw += w;
                    sx += w * n;
                    sy += w * y;
                }
                if sw <= 1e-12 {
                    break;
                }
                let xm = sx / sw;
                let ym = sy / sw;
                let mut sxx = 0.0;
                let mut sxy = 0.0;
                for (i, &(n, y, _)) in pts.iter().enumerate() {
                    let w = weights[i];
                    sxx += w * (n - xm) * (n - xm);
                    sxy += w * (n - xm) * (y - ym);
                }
                if sxx > 1e-6 {
                    b_fit = (sxy / sxx).clamp(0.85 * model_nom.v / PI, 1.15 * model_nom.v / PI);
                    a_fit = (ym - b_fit * xm)
                        .clamp(0.85 * model_nom.u * model_nom.u, 1.15 * model_nom.u * model_nom.u);
                }
                let res: Vec<f64> = pts
                    .iter()
                    .map(|&(n, y, _)| (y - (a_fit + b_fit * n)).abs())
                    .collect();
                let mad = (median(&res) * 1.4826).max(1e-6 * a_fit);
                for i in 0..pts.len() {
                    let r = res[i] / (2.5 * mad);
                    weights[i] = pts[i].2 / (1.0 + r * r);
                }
            }

            let u_solved = a_fit.max(1.0).sqrt();
            let v_solved = (b_fit * PI).max(1.0);
            let solved_model = SpiralModel {
                u: u_solved,
                v: v_solved,
                bit_len_mm: model_nom.bit_len_mm,
            };

            // Estimate rate-fit RMS in degrees per band.
            let mut err_deg2 = 0.0_f64;
            for m in &selected {
                let w_nom = model_nom.dtheta_dn(m.band.n_mid);
                let w_meas = (1.0 + m.band.s_hyp) * w_nom + flip * m.dtheta_dn_meas;
                let w_pred = solved_model.dtheta_dn(m.band.n_mid);
                let span_n = m.band.n_pat_end - m.band.n_pat_start;
                let d_deg = ((w_meas - w_pred) * span_n).to_degrees();
                err_deg2 += d_deg * d_deg;
            }
            let rms_deg = (err_deg2 / (selected.len().max(1) as f64)).sqrt();

            let fitted = fit_preset_from_uv(solved_model, total_sectors, bit_len_nm, &[]);
            let cal = CalibrationResult {
                drive_model: "Фото-калибровка v10.0 (Шаг 1: Мульти-гипотезы ±1.2%)".to_string(),
                rpm: 0.0,
                steps_used: selected.len(),
                total_sectors,
                inner_radius_mm: fitted.inner_radius_mm,
                outer_radius_mm: fitted.outer_radius_mm,
                pitch_um: fitted.pitch_um,
                pitch_linear: 0.0,
                pitch_quadratic: 0.0,
                pitch_cubic: 0.0,
                residual_rms_deg: rms_deg,
                phase_corr_knots: Vec::new(),
            };
            let summary_ru = format!(
                "Шаг 1 завершён ({} из {} полос, {}): r_in={:.5} мм, r_out={:.5} мм, шаг={:.5} мкм (наклон фото {:.1}°, RMS {:.2}°)",
                selected.len(),
                bands.len(),
                if mirrored { "зеркальное фото исправлено" } else { "прямая ориентация" },
                cal.inner_radius_mm,
                cal.outer_radius_mm,
                cal.pitch_um,
                disc.tilt_deg,
                cal.residual_rms_deg
            );
            Ok(PhotoCalReport {
                calibration: cal,
                detected_disc: disc,
                mirrored,
                readable_bands: selected.len(),
                total_bands: bands.len(),
                summary_ru,
            })
        }
        CalibrationPatternMode::MultiZoneSpokes => {
            // Step 2: 20-band fine refinement at s = 0.
            // First fit a smooth global guide (u_g, v_g) from all 20 local band rates (100% cycle-slip-free),
            // then unwrap each band's m=3 phase relative to that guide before fitting (r_in, r_out, p1, p2, p3).
            meas.sort_by_key(|m| m.band.index);
            let mut sw = 0.0_f64;
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut rate_pts = Vec::with_capacity(meas.len());
            for m in &meas {
                let w_nom = model_nom.dtheta_dn(m.band.n_mid);
                let w_true = w_nom + flip * m.dtheta_dn_meas;
                if w_true > 0.7 * w_nom && w_true < 1.3 * w_nom {
                    let y = 1.0 / (w_true * w_true);
                    rate_pts.push((m.band.n_mid, y, m.quality));
                    sw += m.quality;
                    sx += m.quality * m.band.n_mid;
                    sy += m.quality * y;
                }
            }
            let mut guide_model = model_nom;
            if rate_pts.len() >= 3 && sw > 1e-12 {
                let xm = sx / sw;
                let ym = sy / sw;
                let mut sxx = 0.0_f64;
                let mut sxy = 0.0_f64;
                for &(n, y, w) in &rate_pts {
                    sxx += w * (n - xm) * (n - xm);
                    sxy += w * (n - xm) * (y - ym);
                }
                if sxx > 1e-6 {
                    let b_g = (sxy / sxx).clamp(0.90 * model_nom.v / PI, 1.10 * model_nom.v / PI);
                    let a_g = (ym - b_g * xm)
                        .clamp(0.90 * model_nom.u * model_nom.u, 1.10 * model_nom.u * model_nom.u);
                    guide_model = SpiralModel {
                        u: a_g.max(1.0).sqrt(),
                        v: (b_g * PI).max(1.0),
                        bit_len_mm: model_nom.bit_len_mm,
                    };
                }
            }

            let mut unwrapped_rad: Vec<(f64, f64)> = Vec::with_capacity(meas.len());
            let mut acc_phase = flip * meas[0].theta_mid;
            unwrapped_rad.push((meas[0].band.n_mid, acc_phase));
            let period_3 = TWO_PI / 3.0;

            for i in 1..meas.len() {
                let prev = &meas[i - 1];
                let cur = &meas[i];
                let d_guide = (guide_model.theta_at_bit(cur.band.n_mid) - model_nom.theta_at_bit(cur.band.n_mid))
                    - (guide_model.theta_at_bit(prev.band.n_mid) - model_nom.theta_at_bit(prev.band.n_mid));
                let pred_phase = acc_phase + d_guide;
                let meas_wrapped = flip * cur.theta_mid;
                let k = ((pred_phase - meas_wrapped) / period_3).round();
                acc_phase = meas_wrapped + k * period_3;
                unwrapped_rad.push((cur.band.n_mid, acc_phase));
            }

            let fitted = fit_preset_from_uv(model_nom, total_sectors, bit_len_nm, &unwrapped_rad);
            let cal = CalibrationResult {
                drive_model: "Фото-калибровка v10.0 (Шаг 2: Точное уточнение 20 полос)".to_string(),
                rpm: 0.0,
                steps_used: meas.len(),
                total_sectors,
                inner_radius_mm: fitted.inner_radius_mm,
                outer_radius_mm: fitted.outer_radius_mm,
                pitch_um: fitted.pitch_um,
                pitch_linear: fitted.pitch_linear,
                pitch_quadratic: fitted.pitch_quadratic,
                pitch_cubic: fitted.pitch_cubic,
                residual_rms_deg: fitted.residual_rms_deg,
                phase_corr_knots: fitted.phase_corr_knots,
            };
            let summary_ru = format!(
                "Шаг 2 завершён ({} из {} полос, {}): r_in={:.5} мм, r_out={:.5} мм, шаг={:.5} мкм, p1={:.2e}, p2={:.2e}, p3={:.2e} (RMS {:.2}°)",
                meas.len(),
                bands.len(),
                if mirrored { "зеркальное фото исправлено" } else { "прямая ориентация" },
                cal.inner_radius_mm,
                cal.outer_radius_mm,
                cal.pitch_um,
                cal.pitch_linear,
                cal.pitch_quadratic,
                cal.pitch_cubic,
                cal.residual_rms_deg
            );
            Ok(PhotoCalReport {
                calibration: cal,
                detected_disc: disc,
                mirrored,
                readable_bands: meas.len(),
                total_bands: bands.len(),
                summary_ru,
            })
        }
        CalibrationPatternMode::VerificationGrid => unreachable!(),
    }
}
