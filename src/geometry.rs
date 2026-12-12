use crate::models::{
    DiscMediaType, RenderSettings, CD_SECTORS_PER_SECOND, DVD_BYTES_PER_SECTOR, DVD_CHANNEL_BITS_PER_SECTOR,
};

pub struct SpiralGeometry {
    pub r_in: f64, pub r_out: f64, pub total_length_mm: f64, pub base_pitch_mm: f64,
    lut_l: Vec<f64>, lut_r: Vec<f64>, lut_theta: Vec<f64>,
}
const LUT_STEPS: usize = 16384;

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
        for i in 0..=LUT_STEPS { lut_l[i] /= norm; lut_theta[i] /= norm; }
        base_pitch_mm *= norm;
        Self { r_in, r_out, total_length_mm, base_pitch_mm, lut_l, lut_r, lut_theta }
    }
    pub fn avg_pitch_um(&self) -> f64 { self.base_pitch_mm * 1000.0 }
    pub fn estimated_turns(&self) -> f64 { (self.r_out - self.r_in) / self.base_pitch_mm }
    #[inline]
    pub fn arc_length_to_polar(&self, length_mm: f64) -> (f64, f64) {
        if length_mm <= 0.0 { return (self.r_in, 0.0); }
        if length_mm >= self.total_length_mm { return (self.r_out, self.lut_theta[LUT_STEPS]); }
        let (mut lo, mut hi) = (0usize, LUT_STEPS);
        while lo + 1 < hi { let mid = (lo + hi) >> 1; if self.lut_l[mid] <= length_mm { lo = mid; } else { hi = mid; } }
        let span = self.lut_l[hi] - self.lut_l[lo];
        let t = if span > 0.0 { (length_mm - self.lut_l[lo]) / span } else { 0.0 };
        (self.lut_r[lo] + t * (self.lut_r[hi] - self.lut_r[lo]), self.lut_theta[lo] + t * (self.lut_theta[hi] - self.lut_theta[lo]))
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
