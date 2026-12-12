use crate::models::{
    DiscMediaType, RenderSettings, CD_SECTORS_PER_SECOND, DVD_BYTES_PER_SECTOR, DVD_CHANNEL_BITS_PER_SECTOR,
};

pub struct SpiralGeometry {
    pub r_in: f64,
    pub r_out: f64,
    pub total_length_mm: f64,
    pub base_pitch_mm: f64,
    lut_l: Vec<f64>,
    lut_r: Vec<f64>,
    lut_theta: Vec<f64>,
    inv_l_step: f64,
    lut_by_l_r: Vec<f64>,
    lut_by_l_theta: Vec<f64>,
}

const LUT_STEPS: usize = 16384;
const L_LUT_STEPS: usize = 32768;

pub fn eval_phase_spline_deg(knots: &[(f64, f64)], u_in: f64) -> f64 {
    let n = knots.len();
    if n == 0 { return 0.0; }
    if n == 1 { return knots[0].1; }
    let u = u_in.clamp(0.0, 1.0);
    if u <= knots[0].0 { return knots[0].1; }
    if u >= knots[n - 1].0 { return knots[n - 1].1; }
    if n == 2 {
        let span = (knots[1].0 - knots[0].0).max(1e-9);
        let t = (u - knots[0].0) / span;
        return knots[0].1 + t * (knots[1].1 - knots[0].1);
    }

    let mut h = Vec::with_capacity(n - 1);
    let mut delta = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let hi = (knots[i + 1].0 - knots[i].0).max(1e-9);
        h.push(hi);
        delta.push((knots[i + 1].1 - knots[i].1) / hi);
    }

    let mut m = vec![0.0_f64; n];
    m[0] = delta[0];
    m[n - 1] = delta[n - 2];
    for i in 1..(n - 1) {
        if delta[i - 1] * delta[i] <= 0.0 {
            m[i] = 0.0;
        } else {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
        }
    }
    for i in 0..(n - 1) {
        if delta[i].abs() < 1e-12 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let a = m[i] / delta[i];
            let b = m[i + 1] / delta[i];
            let s2 = a * a + b * b;
            if s2 > 9.0 {
                let tau = 3.0 / s2.sqrt();
                m[i] = tau * a * delta[i];
                m[i + 1] = tau * b * delta[i];
            }
        }
    }

    let mut lo = 0usize;
    let mut hi = n - 1;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if knots[mid].0 <= u { lo = mid; } else { hi = mid; }
    }
    let hi_step = h[lo];
    let t = ((u - knots[lo].0) / hi_step).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * knots[lo].1 + h10 * hi_step * m[lo] + h01 * knots[lo + 1].1 + h11 * hi_step * m[lo + 1]
}

impl SpiralGeometry {
    pub fn new(media_type: DiscMediaType, s: &RenderSettings) -> Self {
        let r_in = s.inner_radius_mm.clamp(15.0, 50.0);
        let r_out = s.outer_radius_mm.clamp(r_in + 2.0, 59.5);
        let total_length_mm = if media_type == DiscMediaType::CdR {
            (s.total_sectors as f64 / CD_SECTORS_PER_SECOND) * s.linear_velocity_mm_s.max(100.0)
        } else {
            (s.total_sectors as f64) * (DVD_CHANNEL_BITS_PER_SECTOR as f64) * (s.channel_bit_length_nm.max(50.0) * 1e-6)
        };
        let mut base_pitch_mm = std::f64::consts::PI * (r_out * r_out - r_in * r_in) / total_length_mm;
        let dr = (r_out - r_in) / (LUT_STEPS as f64);
        let (mut lut_l, mut lut_r, mut lut_theta) = (vec![0.0; LUT_STEPS + 1], vec![0.0; LUT_STEPS + 1], vec![0.0; LUT_STEPS + 1]);
        lut_r[0] = r_in;
        let (mut acc_l, mut acc_th) = (0.0, 0.0);
        for i in 1..=LUT_STEPS {
            let r_mid = r_in + ((i as f64) - 0.5) * dr;
            let u = ((i as f64) - 0.5) / (LUT_STEPS as f64);
            let scale = (1.0 + s.pitch_linear * u + s.pitch_quadratic * u * u + s.pitch_cubic * u * u * u).max(0.5);
            let d_th = (2.0 * std::f64::consts::PI * dr) / (base_pitch_mm * scale);
            acc_l += ((r_mid * d_th).powi(2) + dr * dr).sqrt();
            acc_th += d_th;
            lut_r[i] = r_in + (i as f64) * dr;
            lut_l[i] = acc_l;
            lut_theta[i] = acc_th;
        }
        let norm = acc_l / total_length_mm;
        for i in 0..=LUT_STEPS {
            lut_l[i] /= norm;
            lut_theta[i] /= norm;
        }
        base_pitch_mm *= norm;

        if !s.phase_corr_knots.is_empty() {
            let mut sorted = s.phase_corr_knots.clone();
            sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for i in 0..=LUT_STEPS {
                let u = (i as f64) / (LUT_STEPS as f64);
                lut_theta[i] += eval_phase_spline_deg(&sorted, u).to_radians();
            }
        }

        let mut lut_by_l_r = vec![0.0_f64; L_LUT_STEPS + 1];
        let mut lut_by_l_theta = vec![0.0_f64; L_LUT_STEPS + 1];
        let inv_l_step = (L_LUT_STEPS as f64) / total_length_mm.max(1e-9);
        let l_step = total_length_mm / (L_LUT_STEPS as f64);
        let mut src_lo = 0usize;
        for i in 0..=L_LUT_STEPS {
            let target_l = (i as f64) * l_step;
            while src_lo + 1 < LUT_STEPS && lut_l[src_lo + 1] < target_l {
                src_lo += 1;
            }
            let span = lut_l[src_lo + 1] - lut_l[src_lo];
            let t = if span > 0.0 {
                ((target_l - lut_l[src_lo]) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            lut_by_l_r[i] = lut_r[src_lo] + t * (lut_r[src_lo + 1] - lut_r[src_lo]);
            lut_by_l_theta[i] = lut_theta[src_lo] + t * (lut_theta[src_lo + 1] - lut_theta[src_lo]);
        }

        Self {
            r_in, r_out, total_length_mm, base_pitch_mm,
            lut_l, lut_r, lut_theta,
            inv_l_step, lut_by_l_r, lut_by_l_theta,
        }
    }

    pub fn avg_pitch_um(&self) -> f64 { self.base_pitch_mm * 1000.0 }
    pub fn estimated_turns(&self) -> f64 { (self.r_out - self.r_in) / self.base_pitch_mm }

    #[inline]
    pub fn theta_at_u(&self, u: f64) -> f64 {
        let pos = u.clamp(0.0, 1.0) * (LUT_STEPS as f64);
        let lo = (pos.floor() as usize).min(LUT_STEPS - 1);
        let t = pos - (lo as f64);
        self.lut_theta[lo] + t * (self.lut_theta[lo + 1] - self.lut_theta[lo])
    }

    #[inline]
    pub fn arc_length_at_u(&self, u: f64) -> f64 {
        let pos = u.clamp(0.0, 1.0) * (LUT_STEPS as f64);
        let lo = (pos.floor() as usize).min(LUT_STEPS - 1);
        let t = pos - (lo as f64);
        self.lut_l[lo] + t * (self.lut_l[lo + 1] - self.lut_l[lo])
    }

    #[inline]
    pub fn arc_length_to_polar_exact(&self, length_mm: f64) -> (f64, f64) {
        if length_mm <= 0.0 { return (self.r_in, self.lut_theta[0]); }
        if length_mm >= self.total_length_mm { return (self.r_out, self.lut_theta[LUT_STEPS]); }
        let (mut lo, mut hi) = (0usize, LUT_STEPS);
        while lo + 1 < hi { let mid = (lo + hi) >> 1; if self.lut_l[mid] <= length_mm { lo = mid; } else { hi = mid; } }
        let span = self.lut_l[hi] - self.lut_l[lo];
        let t = if span > 0.0 { (length_mm - self.lut_l[lo]) / span } else { 0.0 };
        (self.lut_r[lo] + t * (self.lut_r[hi] - self.lut_r[lo]), self.lut_theta[lo] + t * (self.lut_theta[hi] - self.lut_theta[lo]))
    }

    #[inline(always)]
    pub fn arc_length_to_polar(&self, length_mm: f64) -> (f64, f64) {
        if length_mm <= 0.0 { return (self.r_in, self.lut_by_l_theta[0]); }
        if length_mm >= self.total_length_mm { return (self.r_out, self.lut_by_l_theta[L_LUT_STEPS]); }
        let pos = length_mm * self.inv_l_step;
        let lo = (pos as usize).min(L_LUT_STEPS - 1);
        let t = pos - (lo as f64);
        let r = self.lut_by_l_r[lo] + t * (self.lut_by_l_r[lo + 1] - self.lut_by_l_r[lo]);
        let th = self.lut_by_l_theta[lo] + t * (self.lut_by_l_theta[lo + 1] - self.lut_by_l_theta[lo]);
        (r, th)
    }
}

pub fn build_dvd_payload_bit_offsets() -> [u32; DVD_BYTES_PER_SECTOR] {
    let mut offsets = [0u32; DVD_BYTES_PER_SECTOR];
    for k in 0..DVD_BYTES_PER_SECTOR {
        let (row, col) = if k < 160 { (0usize, 12 + k) } else { let rem = k - 160; (1 + rem / 172, rem % 172) };
        let bit_in_row = if col < 91 { 32 + col * 16 + 8 } else { 32 + 91 * 16 + 32 + (col - 91) * 16 + 8 };
        offsets[k] = (row * 2976 + bit_in_row) as u32;
    }
    offsets
}
