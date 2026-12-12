//! Exact optical disc spiral physics and parameter conversion (clean-slate v10.0).
//!
//! Dimensionless spiral parameterization:
//!   u = r_0 / b   (inner data radius in channel-bit lengths)
//!   v = p / b     (track pitch in channel-bit lengths)
//!
//! For channel bit index n >= 0:
//!   S(n) = sqrt(u^2 + (v / pi) * n)     (radius in channel-bit lengths)
//!   Theta(n) = 2 * n / (S(n) + u)       (cumulative angle in radians)
//!   dTheta/dn = 1 / S(n)
//!   dTheta/du = -2 * n / (S * (S + u))
//!   dTheta/dv = -n^2 / (pi * S * (S + u)^2)

use std::f64::consts::PI;

pub const TWO_PI: f64 = 2.0 * PI;
pub const DVD_SECTOR_BITS: f64 = 38_688.0;
pub const DEFAULT_DVD_BIT_LEN_NM: f64 = 133.33;

/// Dimensionless Archimedean spiral parameters (u = r0/b, v = p/b).
#[derive(Debug, Clone, Copy)]
pub struct SpiralModel {
    pub u: f64,
    pub v: f64,
    pub bit_len_mm: f64,
}

impl SpiralModel {
    pub fn from_radii(
        r_in_mm: f64,
        r_out_mm: f64,
        total_sectors: usize,
        bit_len_nm: f64,
    ) -> Self {
        let b = (bit_len_nm.max(50.0)) * 1e-6;
        let total_bits = (total_sectors.max(1) as f64) * DVD_SECTOR_BITS;
        let u = r_in_mm.max(15.0) / b;
        let r_out = r_out_mm.max(r_in_mm + 2.0);
        let p_mm = PI * (r_out * r_out - r_in_mm * r_in_mm) / (total_bits * b);
        let v = (p_mm / b).max(1.0);
        Self { u, v, bit_len_mm: b }
    }

    /// Radius in channel-bit lengths at bit index `n`.
    #[inline]
    pub fn s_at_bit(&self, n: f64) -> f64 {
        (self.u * self.u + (self.v / PI) * n.max(0.0)).max(1e-9).sqrt()
    }

    /// Cumulative spiral angle in radians at bit index `n`.
    #[inline]
    pub fn theta_at_bit(&self, n: f64) -> f64 {
        let n_clamped = n.max(0.0);
        let s = self.s_at_bit(n_clamped);
        2.0 * n_clamped / (s + self.u)
    }

    /// Local angular rate dTheta/dn (radians per channel bit).
    #[inline]
    pub fn dtheta_dn(&self, n: f64) -> f64 {
        1.0 / self.s_at_bit(n)
    }

    /// Partial derivatives (dTheta/du, dTheta/dv) at bit index `n`.
    #[inline]
    pub fn dtheta_du_dv(&self, n: f64) -> (f64, f64) {
        let n_clamped = n.max(0.0);
        let s = self.s_at_bit(n_clamped);
        let sum = (s + self.u).max(1e-12);
        let d_u = -2.0 * n_clamped / (s * sum);
        let d_v = -(n_clamped * n_clamped) / (PI * s * sum * sum);
        (d_u, d_v)
    }

    #[inline]
    pub fn radius_mm_at_bit(&self, n: f64) -> f64 {
        self.s_at_bit(n) * self.bit_len_mm
    }

    #[inline]
    pub fn bit_at_radius_mm(&self, r_mm: f64) -> f64 {
        let s = r_mm / self.bit_len_mm;
        (PI * (s * s - self.u * self.u) / self.v).max(0.0)
    }

    #[inline]
    pub fn r_in_mm(&self) -> f64 {
        self.u * self.bit_len_mm
    }

    #[inline]
    pub fn r_out_mm(&self, total_sectors: usize) -> f64 {
        let total_bits = (total_sectors.max(1) as f64) * DVD_SECTOR_BITS;
        self.radius_mm_at_bit(total_bits)
    }

    #[inline]
    pub fn pitch_um(&self) -> f64 {
        self.v * self.bit_len_mm * 1000.0
    }
}

/// Fitted LaserDiscArt preset parameters ready to apply to `RenderSettings`.
#[derive(Debug, Clone)]
pub struct FittedPreset {
    pub inner_radius_mm: f64,
    pub outer_radius_mm: f64,
    pub pitch_um: f64,
    pub pitch_linear: f64,
    pub pitch_quadratic: f64,
    pub pitch_cubic: f64,
    pub residual_rms_deg: f64,
    pub phase_corr_knots: Vec<(f64, f64)>,
}

/// Evaluates cumulative angle Theta(n) (radians) for a given `(r_in, r_out, p1, p2, p3)`
/// using the exact same normalized quadrature as `SpiralGeometry::new`.
pub fn eval_preset_theta_at_bits(
    r_in: f64,
    r_out: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    total_sectors: usize,
    bit_len_nm: f64,
    query_bits: &[f64],
) -> Vec<f64> {
    let steps: usize = 2048;
    let b_mm = bit_len_nm.max(50.0) * 1e-6;
    let total_length_mm = (total_sectors.max(1) as f64) * DVD_SECTOR_BITS * b_mm;
    let base_pitch = PI * (r_out * r_out - r_in * r_in) / total_length_mm;
    let dr = (r_out - r_in) / (steps as f64);

    let mut lut_l = vec![0.0_f64; steps + 1];
    let mut lut_th = vec![0.0_f64; steps + 1];
    let mut acc_l = 0.0_f64;
    let mut acc_th = 0.0_f64;
    for i in 1..=steps {
        let r_mid = r_in + ((i as f64) - 0.5) * dr;
        let u = ((i as f64) - 0.5) / (steps as f64);
        let scale = (1.0 + p1 * u + p2 * u * u + p3 * u * u * u).max(0.5);
        let d_th = (TWO_PI * dr) / (base_pitch * scale);
        acc_l += ((r_mid * d_th).powi(2) + dr * dr).sqrt();
        acc_th += d_th;
        lut_l[i] = acc_l;
        lut_th[i] = acc_th;
    }
    let norm = acc_l / total_length_mm;
    for i in 0..=steps {
        lut_l[i] /= norm;
        lut_th[i] /= norm;
    }

    let mut out = Vec::with_capacity(query_bits.len());
    for &n in query_bits {
        let l = (n * b_mm).clamp(0.0, total_length_mm);
        let mut lo = 0usize;
        let mut hi = steps;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if lut_l[mid] <= l {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let span = lut_l[hi] - lut_l[lo];
        let t = if span > 0.0 {
            ((l - lut_l[lo]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(lut_th[lo] + t * (lut_th[hi] - lut_th[lo]));
    }
    out
}

/// Converts `(u, v)` plus optional measured phase residuals `(bit_n, delta_theta_rad)`
/// into exact `(r_in, r_out, p1, p2, p3)` parameters for `SpiralGeometry`.
pub fn fit_preset_from_uv(
    model: SpiralModel,
    total_sectors: usize,
    bit_len_nm: f64,
    phase_residuals: &[(f64, f64)],
) -> FittedPreset {
    let total_bits = (total_sectors.max(1) as f64) * DVD_SECTOR_BITS;
    let r_in0 = model.r_in_mm().clamp(18.0, 35.0);
    let r_out0 = model.r_out_mm(total_sectors).clamp(r_in0 + 4.0, 59.5);

    if phase_residuals.len() < 4 {
        return FittedPreset {
            inner_radius_mm: r_in0,
            outer_radius_mm: r_out0,
            pitch_um: model.pitch_um(),
            pitch_linear: 0.0,
            pitch_quadratic: 0.0,
            pitch_cubic: 0.0,
            residual_rms_deg: 0.0,
            phase_corr_knots: Vec::new(),
        };
    }

    let mut ns: Vec<f64> = Vec::with_capacity(phase_residuals.len());
    let mut target_th: Vec<f64> = Vec::with_capacity(phase_residuals.len());
    for &(n, dth) in phase_residuals {
        if n.is_finite() && dth.is_finite() && n >= 0.0 && n <= total_bits * 1.01 {
            ns.push(n.clamp(0.0, total_bits));
            target_th.push(model.theta_at_bit(n) + dth);
        }
    }
    if ns.len() < 4 {
        return FittedPreset {
            inner_radius_mm: r_in0,
            outer_radius_mm: r_out0,
            pitch_um: model.pitch_um(),
            pitch_linear: 0.0,
            pitch_quadratic: 0.0,
            pitch_cubic: 0.0,
            residual_rms_deg: 0.0,
            phase_corr_knots: Vec::new(),
        };
    }

    let mut params = [r_in0, r_out0, 0.0, 0.0, 0.0, 0.0];
    let eps = [1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-4];
    let mut lambda = 1e-2_f64;

    let eval_res = |p: &[f64; 6]| -> Vec<f64> {
        let pred = eval_preset_theta_at_bits(
            p[0], p[1], p[2], p[3], p[4], total_sectors, bit_len_nm, &ns,
        );
        pred.iter()
            .zip(target_th.iter())
            .map(|(&pr, &tg)| (pr + p[5]) - tg)
            .collect()
    };

    let mut r_vec = eval_res(&params);
    let mean_r = r_vec.iter().sum::<f64>() / (r_vec.len() as f64);
    params[5] -= mean_r;
    r_vec = eval_res(&params);
    let mut cost = r_vec.iter().map(|v| v * v).sum::<f64>();

    let m = ns.len();
    for _iter in 0..25 {
        let mut jac = vec![[0.0_f64; 6]; m];
        for col in 0..6 {
            let mut p_plus = params;
            p_plus[col] += eps[col];
            let r_plus = eval_res(&p_plus);
            for i in 0..m {
                jac[i][col] = (r_plus[i] - r_vec[i]) / eps[col];
            }
        }

        let mut h = [[0.0_f64; 6]; 6];
        let mut g = [0.0_f64; 6];
        for i in 0..m {
            for a in 0..6 {
                g[a] -= jac[i][a] * r_vec[i];
                for b in 0..6 {
                    h[a][b] += jac[i][a] * jac[i][b];
                }
            }
        }
        let prior_reg = [1e-4, 1e-4, 2.0, 4.0, 8.0, 1e-8];
        for a in 0..6 {
            h[a][a] += prior_reg[a] + lambda * (h[a][a].max(1e-6));
        }

        let step = match solve_linear_6x6(&h, &g) {
            Some(s) => s,
            None => break,
        };

        let mut cand = params;
        for a in 0..6 {
            cand[a] += step[a];
        }
        cand[0] = cand[0].clamp(r_in0 - 0.5, r_in0 + 0.5).clamp(18.0, 35.0);
        cand[1] = cand[1].clamp(r_out0 - 0.5, r_out0 + 0.5).clamp(cand[0] + 4.0, 59.5);
        cand[2] = cand[2].clamp(-0.02, 0.02);
        cand[3] = cand[3].clamp(-0.02, 0.02);
        cand[4] = cand[4].clamp(-0.02, 0.02);

        let r_cand = eval_res(&cand);
        let cost_cand = r_cand.iter().map(|v| v * v).sum::<f64>();
        if cost_cand < cost {
            let rel_improv = (cost - cost_cand) / cost.max(1e-12);
            params = cand;
            r_vec = r_cand;
            cost = cost_cand;
            lambda = (lambda * 0.35).max(1e-7);
            if rel_improv < 1e-7 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    let rms_rad = (cost / (m as f64)).sqrt();
    let rms_deg = rms_rad.to_degrees();

    let mut knots = Vec::new();
    if rms_deg > 0.35 && m >= 6 {
        let mut pairs: Vec<(f64, f64)> = ns
            .iter()
            .zip(r_vec.iter())
            .map(|(&n, &res_rad)| {
                let r_mm = model.radius_mm_at_bit(n);
                let u = ((r_mm - params[0]) / (params[1] - params[0]).max(1e-6)).clamp(0.0, 1.0);
                (u, (-res_rad).to_degrees().clamp(-15.0, 15.0))
            })
            .collect();
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        knots = pairs;
    }

    let b_mm = bit_len_nm.max(50.0) * 1e-6;
    let total_len = total_bits * b_mm;
    let avg_pitch_um = PI * (params[1] * params[1] - params[0] * params[0]) / total_len * 1000.0;

    FittedPreset {
        inner_radius_mm: params[0],
        outer_radius_mm: params[1],
        pitch_um: avg_pitch_um,
        pitch_linear: params[2],
        pitch_quadratic: params[3],
        pitch_cubic: params[4],
        residual_rms_deg: rms_deg,
        phase_corr_knots: knots,
    }
}

/// Dense Gaussian elimination with partial pivoting for small N×N systems.
pub fn solve_linear_system(a_in: &[Vec<f64>], b_in: &[f64]) -> Option<Vec<f64>> {
    let n = b_in.len();
    if n == 0 || a_in.len() != n {
        return None;
    }
    let mut aug = vec![vec![0.0_f64; n + 1]; n];
    for i in 0..n {
        if a_in[i].len() != n {
            return None;
        }
        for j in 0..n {
            aug[i][j] = a_in[i][j];
        }
        aug[i][n] = b_in[i];
    }
    for col in 0..n {
        let mut pivot = col;
        let mut best = aug[col][col].abs();
        for row in (col + 1)..n {
            let v = aug[row][col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best < 1e-18 || !best.is_finite() {
            return None;
        }
        if pivot != col {
            aug.swap(pivot, col);
        }
        let diag = aug[col][col];
        for j in col..=n {
            aug[col][j] /= diag;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row][col];
            if factor != 0.0 {
                for j in col..=n {
                    aug[row][j] -= factor * aug[col][j];
                }
            }
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        if !aug[i][n].is_finite() {
            return None;
        }
        x[i] = aug[i][n];
    }
    Some(x)
}

fn solve_linear_6x6(a: &[[f64; 6]; 6], b: &[f64; 6]) -> Option<[f64; 6]> {
    let mat: Vec<Vec<f64>> = a.iter().map(|r| r.to_vec()).collect();
    let sol = solve_linear_system(&mat, b)?;
    let mut out = [0.0_f64; 6];
    for i in 0..6 {
        out[i] = sol[i];
    }
    Some(out)
}

/// Invert a 3×3 matrix (used for covariance propagation in the SCSI ladder).
pub fn invert_3x3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let mut inv = [[0.0_f64; 3]; 3];
    let mat: Vec<Vec<f64>> = m.iter().map(|r| r.to_vec()).collect();
    for col in 0..3 {
        let mut rhs = [0.0_f64; 3];
        rhs[col] = 1.0;
        let sol = solve_linear_system(&mat, &rhs)?;
        for row in 0..3 {
            inv[row][col] = sol[row];
        }
    }
    Some(inv)
}

/// Wrap angle in radians to (-pi, pi].
#[inline]
pub fn wrap_pi(a: f64) -> f64 {
    let mut x = (a + PI) % TWO_PI;
    if x < 0.0 {
        x += TWO_PI;
    }
    x - PI
}

/// Wrap angle in radians to [0, 2*pi).
#[inline]
pub fn wrap_2pi(a: f64) -> f64 {
    let mut x = a % TWO_PI;
    if x < 0.0 {
        x += TWO_PI;
    }
    x
}

/// Median of a non-empty slice (clones and sorts).
pub fn median(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = v.len() / 2;
    if v.len() % 2 == 1 {
        v[mid]
    } else {
        0.5 * (v[mid - 1] + v[mid])
    }
}
