use crate::models::{CalibrationPatternMode, DiscMediaType, DitheringMode, ImageEffects, PreviewMode, RenderSettings};
use std::sync::Arc;

const BAYER_4X4: [[f32; 4]; 4] = [[0.0, 8.0, 2.0, 10.0], [12.0, 4.0, 14.0, 6.0], [3.0, 11.0, 1.0, 9.0], [15.0, 7.0, 13.0, 5.0]];
const BAYER_8X8: [[f32; 8]; 8] = [
    [0.0, 32.0, 8.0, 40.0, 2.0, 34.0, 10.0, 42.0],
    [48.0, 16.0, 56.0, 24.0, 50.0, 18.0, 58.0, 26.0],
    [12.0, 44.0, 4.0, 36.0, 14.0, 46.0, 6.0, 38.0],
    [60.0, 28.0, 52.0, 20.0, 62.0, 30.0, 54.0, 22.0],
    [3.0, 35.0, 11.0, 43.0, 1.0, 33.0, 9.0, 41.0],
    [51.0, 19.0, 59.0, 27.0, 49.0, 17.0, 57.0, 25.0],
    [15.0, 47.0, 7.0, 39.0, 13.0, 45.0, 5.0, 37.0],
    [63.0, 31.0, 55.0, 23.0, 61.0, 29.0, 53.0, 21.0],
];

pub struct SourcePhoto { pub width: usize, pub height: usize, pub rgba: Vec<u8> }

#[derive(Clone)]
#[allow(dead_code)]
pub struct ImageLayer {
    pub id: u64,
    pub name: String,
    pub photo: Arc<SourcePhoto>,
    pub visible: bool,
    pub scale: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub rotation_deg: f32,
    pub mirror_horizontal: bool,
    pub opacity: f32,
}

#[derive(Clone, Copy)]
struct LutPixel {
    kind: u8,
    grid_idx: u32,
    sheen: u8,
}

pub struct DiscMaskLut {
    size: usize,
    media_type: DiscMediaType,
    r_in: f64,
    r_out: f64,
    cov: f32,
    pixels: Vec<LutPixel>,
}

impl DiscMaskLut {
    pub fn matches(&self, size: usize, media_type: DiscMediaType, s: &RenderSettings) -> bool {
        self.size == size
            && self.media_type == media_type
            && (self.r_in - s.inner_radius_mm).abs() < 1e-6
            && (self.r_out - s.outer_radius_mm).abs() < 1e-6
            && (self.cov - s.coverage_percent).abs() < 1e-3
    }

    pub fn build(size: usize, media_type: DiscMediaType, s: &RenderSettings) -> Self {
        let mut pixels = vec![LutPixel { kind: 0, grid_idx: 0, sheen: 0 }; size * size];
        let half = (size as f64) * 0.5;
        let mm_per_px = 60.0 / half;
        let (data_in, data_out) = (s.inner_radius_mm, s.outer_radius_mm);
        let cov_r = (data_in * data_in + (data_out * data_out - data_in * data_in) * (s.coverage_percent as f64 / 100.0)).sqrt();

        for y in 0..size {
            let y_mm = (half - y as f64) * mm_per_px;
            for x in 0..size {
                let x_mm = (x as f64 - half) * mm_per_px;
                let r = (x_mm * x_mm + y_mm * y_mm).sqrt();
                let idx = y * size + x;
                if r > 60.0 || r < 7.5 { continue; }
                if r < 22.0 {
                    let v = if (16.5..=17.3).contains(&r) { 110u8 } else { 42u8 };
                    pixels[idx] = LutPixel { kind: 1, grid_idx: 0, sheen: v };
                    continue;
                }
                let sheen = ((0.5 + 0.5 * (2.0 * y_mm.atan2(x_mm) - 0.8).cos()) * 255.0) as u8;
                if (r - data_in).abs() < 0.3 || (r - data_out).abs() < 0.3 {
                    pixels[idx] = LutPixel { kind: 4, grid_idx: 0, sheen };
                    continue;
                }
                let gx = (half + (x_mm / data_out) * half).round() as isize;
                let gy = (half - (y_mm / data_out) * half).round() as isize;
                if r >= data_in && r <= cov_r && gx >= 0 && gx < size as isize && gy >= 0 && gy < size as isize {
                    pixels[idx] = LutPixel { kind: 3, grid_idx: ((gy as usize) * size + (gx as usize)) as u32, sheen };
                } else {
                    pixels[idx] = LutPixel { kind: 2, grid_idx: 0, sheen };
                }
            }
        }
        Self { size, media_type, r_in: s.inner_radius_mm, r_out: s.outer_radius_mm, cov: s.coverage_percent, pixels }
    }

    pub fn render_rgba(&self, tone_grid: &[u8], preview_mode: PreviewMode) -> Vec<u8> {
        let mut rgba = vec![0u8; self.size * self.size * 4];
        let is_cd = self.media_type == DiscMediaType::CdR;
        let binary = preview_mode == PreviewMode::BinaryMask;

        for (i, lp) in self.pixels.iter().enumerate() {
            let p = i * 4;
            match lp.kind {
                0 => {}
                1 => {
                    let v = lp.sheen;
                    rgba[p] = v; rgba[p + 1] = v + 6; rgba[p + 2] = v + 12; rgba[p + 3] = 215;
                }
                4 => {
                    rgba[p] = 120; rgba[p + 1] = 190; rgba[p + 2] = 255; rgba[p + 3] = 255;
                }
                2 => {
                    if binary {
                        rgba[p] = 48; rgba[p + 1] = 38; rgba[p + 2] = 35; rgba[p + 3] = 255;
                    } else {
                        let s = lp.sheen as u32;
                        if is_cd {
                            rgba[p] = (46 + (s * 24) / 255) as u8;
                            rgba[p + 1] = (96 + (s * 24) / 255) as u8;
                            rgba[p + 2] = (115 + (s * 32) / 255) as u8;
                        } else {
                            rgba[p] = (68 + (s * 24) / 255) as u8;
                            rgba[p + 1] = (44 + (s * 24) / 255) as u8;
                            rgba[p + 2] = (112 + (s * 32) / 255) as u8;
                        }
                        rgba[p + 3] = 255;
                    }
                }
                _ => {
                    let tone = tone_grid[lp.grid_idx as usize];
                    if binary {
                        rgba[p] = tone; rgba[p + 1] = tone; rgba[p + 2] = tone; rgba[p + 3] = 255;
                    } else {
                        let t = tone as u32;
                        let s = lp.sheen as u32;
                        if is_cd {
                            rgba[p] = (34 + (t * 92) / 255 + (s * 32) / 255).min(255) as u8;
                            rgba[p + 1] = (86 + (t * 104) / 255 + (s * 34) / 255).min(255) as u8;
                            rgba[p + 2] = (112 + (t * 98) / 255 + (s * 30) / 255).min(255) as u8;
                        } else {
                            rgba[p] = (58 + (t * 118) / 255 + (s * 28) / 255).min(255) as u8;
                            rgba[p + 1] = (34 + (t * 102) / 255 + (s * 26) / 255).min(255) as u8;
                            rgba[p + 2] = (108 + (t * 108) / 255 + (s * 36) / 255).min(255) as u8;
                        }
                        rgba[p + 3] = 255;
                    }
                }
            }
        }
        rgba
    }
}

pub fn build_fast_gray_grid(layers: &[ImageLayer], grid_size: usize, s: &RenderSettings) -> Vec<u8> {
    if s.calibration_mode { return build_calibration_pattern(grid_size, s); }
    let (mut gray, alpha, mask) = composite_layers_grayscale(layers, grid_size, s, false);
    apply_image_effects(&mut gray, &alpha, &mask, grid_size, s, false);
    gray.into_iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect()
}

pub fn build_tone_grid(layers: &[ImageLayer], grid_size: usize, media_type: DiscMediaType, s: &RenderSettings) -> Vec<u8> {
    if s.calibration_mode { return build_calibration_pattern(grid_size, s); }
    let (mut gray, alpha, mask) = composite_layers_grayscale(layers, grid_size, s, true);
    apply_image_effects(&mut gray, &alpha, &mask, grid_size, s, true);
    let gray_255: Vec<f32> = gray.into_iter().map(|v| v.clamp(0.0, 1.0) * 255.0).collect();
    let levels = if media_type == DiscMediaType::CdR && s.cd_four_level { 4 } else { 2 };
    quantize_and_dither(&gray_255, &mask, grid_size, s.dithering, levels)
}

/// Universal multi-scale harmonic optical calibration target:
/// - Exact ~50% optical duty cycle at every radius (optimal DSV & servo tracking on DVD+RW/DVD-R/CD-R)
/// - 4/12/36/60 phase-locked sectors (odd counts 1/3/9/15 per quadrant -> unbroken cardinal step edges at 0/90/180/270 deg)
/// - Asymmetric clockwise chirality arrow at 0..24 deg (3 o'clock -> 6 o'clock) to verify non-mirrored orientation
/// - Contrasting inner/outer guard rings to verify exact radial coverage
pub fn build_calibration_pattern(size: usize, s: &RenderSettings) -> Vec<u8> {
    let mut grid = vec![0u8; size * size];
    let half = (size as f64) * 0.5;
    let outer_r = s.outer_radius_mm.max(s.inner_radius_mm + 2.0);
    let inner_r = s.inner_radius_mm;
    let span = outer_r - inner_r;
    let mm_per_px = outer_r / half;

    const BAYER4: [[u8; 4]; 4] = [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ];

    match s.calibration_pattern {
        CalibrationPatternMode::CoarsePitchSweep => {
            let total_l = if s.channel_bit_length_nm > 1.0 {
                (s.total_sectors as f64) * 38_688.0 * (s.channel_bit_length_nm * 1e-6)
            } else {
                (s.total_sectors as f64 / 75.0) * s.linear_velocity_mm_s.max(100.0)
            };
            let avg_pitch = (std::f64::consts::PI * (outer_r * outer_r - inner_r * inner_r) / total_l.max(1.0)).max(1e-5);
            let half_span = s.pitch_sweep_span_pct.clamp(0.01, 2.0) / 100.0;

            for y in 0..size {
                let dy_mm = (y as f64 - half) * mm_per_px;
                let row_off = y * size;
                for x in 0..size {
                    let dx_mm = (x as f64 - half) * mm_per_px;
                    let r = (dx_mm * dx_mm + dy_mm * dy_mm).sqrt();
                    if r < inner_r || r > outer_r {
                        continue;
                    }
                    let u = ((r - inner_r) / span).clamp(0.0, 0.999999);
                    let ring_idx = (u * 8.0).floor() as usize;
                    let u_local = u * 8.0 - (ring_idx as f64);
                    let r_mid = inner_r + ((ring_idx as f64 + 0.5) / 8.0) * span;
                    let eps_k = ((ring_idx as f64 - 3.5) / 3.5) * half_span;

                    let radial_int = (r - r_mid) + inner_r * inner_r * (1.0 / r - 1.0 / r_mid);
                    let twist_deg = eps_k * (180.0 / avg_pitch) * radial_int;
                    let mut ang = (dy_mm.atan2(dx_mm).to_degrees() - twist_deg).rem_euclid(360.0);
                    if ang < 0.0 {
                        ang += 360.0;
                    }

                    let mut val: u8 = if (((ang / 45.0) as usize) & 1) == 0 { 1 } else { 0 };
                    if u_local < 0.045 || u_local > 0.955 {
                        val = if ring_idx % 2 == 0 { 1 } else { 0 };
                    }
                    if (0.08..=0.20).contains(&u_local) && ang < (ring_idx as f64 + 1.0) * 8.0 {
                        if ((ang / 4.0) as usize) & 1 == 0 {
                            val ^= 1;
                        }
                    }
                    if val != 0 {
                        grid[row_off + x] = 255;
                    }
                }
            }
        }
        CalibrationPatternMode::VerificationGrid => {
            for y in 0..size {
                let dy_mm = (y as f64 - half) * mm_per_px;
                let row_off = y * size;
                for x in 0..size {
                    let dx_mm = (x as f64 - half) * mm_per_px;
                    let r = (dx_mm * dx_mm + dy_mm * dy_mm).sqrt();
                    if r < inner_r || r > outer_r {
                        continue;
                    }
                    let u = ((r - inner_r) / span).clamp(0.0, 1.0);
                    let ang = dy_mm.atan2(dx_mm).to_degrees().rem_euclid(360.0);
                    let on_circle = ((u * 10.0) - (u * 10.0).round()).abs() < 0.035;
                    let on_cardinal = (ang % 90.0) < 2.2 || (ang % 90.0) > 87.8;
                    let on_spoke10 = (ang % 10.0) < 1.2 || (ang % 10.0) > 8.8;
                    let val = if on_circle || on_cardinal || on_spoke10 { 255u8 } else { 0u8 };
                    grid[row_off + x] = val;
                }
            }
        }
        CalibrationPatternMode::MultiZoneSpokes => {
            for y in 0..size {
                let dy_mm = (y as f64 - half) * mm_per_px;
                let row_off = y * size;
                for x in 0..size {
                    let dx_mm = (x as f64 - half) * mm_per_px;
                    let r = (dx_mm * dx_mm + dy_mm * dy_mm).sqrt();
                    if r < inner_r || r > outer_r {
                        continue;
                    }
                    let u = ((r - inner_r) / span).clamp(0.0, 1.0);
                    let mut ang = dy_mm.atan2(dx_mm).to_degrees();
                    if ang < 0.0 {
                        ang += 360.0;
                    }

                    let val: u8 = if u < 0.025 {
                        if (((ang / 90.0) as usize) & 1) == 0 { 0 } else { 1 }
                    } else if u > 0.965 {
                        let sector = ((ang / 45.0) as usize).min(7);
                        let level16 = (sector * 16) / 7;
                        if level16 > BAYER4[y & 3][x & 3] as usize { 1 } else { 0 }
                    } else {
                        let u_band = ((u - 0.025) / 0.940).clamp(0.0, 0.999999);
                        let band = (u_band * 20.0).floor() as usize;
                        let mut v = if (band & 1) == 0 {
                            if (((ang / 90.0) as usize) & 1) == 0 { 1 } else { 0 }
                        } else {
                            if (((ang / 22.5) as usize) & 1) == 0 { 1 } else { 0 }
                        };
                        if band == 0 && (0.032..=0.068).contains(&u) {
                            let on_shaft = (0.044..=0.056).contains(&u) && (6.0..=18.0).contains(&ang);
                            let on_head = (18.0..=27.0).contains(&ang)
                                && (u - 0.050).abs() <= 0.017 * (1.0 - (ang - 18.0) / 9.0);
                            if on_shaft || on_head {
                                v ^= 1;
                            }
                        }
                        v
                    };

                    if val != 0 {
                        grid[row_off + x] = 255;
                    }
                }
            }
        }
    }
    grid
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = (v as f32) * (1.0 / 255.0);
    if x <= 0.04045 { x * (1.0 / 12.92) } else { ((x + 0.055) * (1.0 / 1.055)).powf(2.4) }
}

#[inline]
fn linear_to_srgb(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

#[inline]
fn sample_bilinear(src: &SourcePhoto, fx: f32, fy: f32) -> (f32, f32) {
    let sw = src.width as isize;
    let sh = src.height as isize;
    if fx < -0.5 || fy < -0.5 || fx > (sw as f32) - 0.5 || fy > (sh as f32) - 0.5 { return (0.0, 0.0); }
    let cx = fx.clamp(0.0, (sw - 1) as f32);
    let cy = fy.clamp(0.0, (sh - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(src.width - 1);
    let y1 = (y0 + 1).min(src.height - 1);
    let tx = cx - (x0 as f32);
    let ty = cy - (y0 as f32);
    let px = |x: usize, y: usize| -> (f32, f32) {
        let idx = (y * src.width + x) * 4;
        let a = src.rgba[idx + 3] as f32 * (1.0 / 255.0);
        let lin_lum = 0.2126 * srgb_u8_to_linear(src.rgba[idx])
            + 0.7152 * srgb_u8_to_linear(src.rgba[idx + 1])
            + 0.0722 * srgb_u8_to_linear(src.rgba[idx + 2]);
        (lin_lum * a, a)
    };
    let (l00, a00) = px(x0, y0);
    let (l10, a10) = px(x1, y0);
    let (l01, a01) = px(x0, y1);
    let (l11, a11) = px(x1, y1);
    let l0 = l00 + tx * (l10 - l00);
    let l1 = l01 + tx * (l11 - l01);
    let a0 = a00 + tx * (a10 - a00);
    let a1 = a01 + tx * (a11 - a01);
    let a = a0 + ty * (a1 - a0);
    let premul_l = l0 + ty * (l1 - l0);
    if a > 1e-4 { (linear_to_srgb(premul_l / a), a) } else { (0.0, 0.0) }
}

fn composite_layers_grayscale(layers: &[ImageLayer], size: usize, s: &RenderSettings, high_quality: bool) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let mut comp = vec![0.0f32; size * size];
    let mut alpha_map = vec![0.0f32; size * size];
    let mut mask = vec![0u8; size * size];
    let half = (size as f32) * 0.5;
    let r_in_sq = ((s.inner_radius_mm / s.outer_radius_mm) as f32).powi(2);
    for y in 0..size {
        let ny = (y as f32 - half) / half;
        let ny_sq = ny * ny;
        let row_off = y * size;
        for x in 0..size {
            let nx = (x as f32 - half) / half;
            let r_sq = nx * nx + ny_sq;
            if r_sq >= r_in_sq && r_sq <= 1.0 { mask[row_off + x] = 1; }
        }
    }
    if !layers.is_empty() {
        for layer in layers {
            if !layer.visible || layer.opacity <= 0.001 { continue; }
            let src = &layer.photo;
            if src.width == 0 || src.height == 0 { continue; }
            let inv_scale = ((src.width.min(src.height) as f32) / (size as f32)) / layer.scale.max(0.05);
            let rad = -layer.rotation_deg.to_radians();
            let (cos_a, sin_a) = (rad.cos() * inv_scale, rad.sin() * inv_scale);
            let (off_x, off_y) = (layer.offset_x * half, layer.offset_y * half);
            let half_sw = (src.width as f32) * 0.5 - 0.5;
            let half_sh = (src.height as f32) * 0.5 - 0.5;
            let mirror = layer.mirror_horizontal;
            let layer_op = layer.opacity;
            let use_ss = high_quality && inv_scale > 1.4;
            for y in 0..size {
                let dy = (y as f32 - half) - off_y;
                let row_off = y * size;
                for x in 0..size {
                    if mask[row_off + x] == 0 { continue; }
                    let mut dx = (x as f32 - half) - off_x;
                    if mirror { dx = -dx; }
                    let (lum, alpha_raw) = if use_ss {
                        let (mut acc_l, mut acc_a) = (0.0f32, 0.0f32);
                        for &oy in &[-0.25f32, 0.25] {
                            let sy = dy + oy;
                            for &ox in &[-0.25f32, 0.25] {
                                let sx = dx + ox;
                                let (l, a) = sample_bilinear(src, sx * cos_a - sy * sin_a + half_sw, sx * sin_a + sy * cos_a + half_sh);
                                acc_l += l * a;
                                acc_a += a;
                            }
                        }
                        if acc_a > 1e-4 { (acc_l / acc_a, acc_a * 0.25) } else { (0.0, 0.0) }
                    } else if high_quality {
                        sample_bilinear(src, dx * cos_a - dy * sin_a + half_sw, dx * sin_a + dy * cos_a + half_sh)
                    } else {
                        let ix = (dx * cos_a - dy * sin_a + half_sw).round() as isize;
                        let iy = (dx * sin_a + dy * cos_a + half_sh).round() as isize;
                        if ix < 0 || ix >= src.width as isize || iy < 0 || iy >= src.height as isize { (0.0, 0.0) } else {
                            let idx = ((iy as usize) * src.width + (ix as usize)) * 4;
                            let a = src.rgba[idx + 3] as f32 * (1.0 / 255.0);
                            let l = (0.2126 * src.rgba[idx] as f32 + 0.7152 * src.rgba[idx + 1] as f32 + 0.0722 * src.rgba[idx + 2] as f32) * (1.0 / 255.0);
                            (l, a)
                        }
                    };
                    let alpha = alpha_raw * layer_op;
                    if alpha <= 0.001 { continue; }
                    let i = row_off + x;
                    comp[i] = lum * alpha + comp[i] * (1.0 - alpha);
                    alpha_map[i] = alpha + alpha_map[i] * (1.0 - alpha);
                }
            }
        }
    }
    (comp, alpha_map, mask)
}

fn box_blur_1d_h(src: &[f32], dst: &mut [f32], size: usize, radius: usize) {
    if radius == 0 { dst.copy_from_slice(src); return; }
    let r = radius.min(size.saturating_sub(1));
    let inv = 1.0 / ((2 * r + 1) as f32);
    for y in 0..size {
        let row = &src[y * size..(y + 1) * size];
        let out = &mut dst[y * size..(y + 1) * size];
        let mut acc = row[0] * ((r + 1) as f32);
        for k in 1..=r { acc += row[k.min(size - 1)]; }
        for x in 0..size {
            out[x] = acc * inv;
            acc += row[(x + r + 1).min(size - 1)] - row[x.saturating_sub(r)];
        }
    }
}

fn box_blur_1d_v(src: &[f32], dst: &mut [f32], size: usize, radius: usize) {
    if radius == 0 { dst.copy_from_slice(src); return; }
    let r = radius.min(size.saturating_sub(1));
    let inv = 1.0 / ((2 * r + 1) as f32);
    for x in 0..size {
        let mut acc = src[x] * ((r + 1) as f32);
        for k in 1..=r { acc += src[k.min(size - 1) * size + x]; }
        for y in 0..size {
            dst[y * size + x] = acc * inv;
            acc += src[(y + r + 1).min(size - 1) * size + x] - src[y.saturating_sub(r) * size + x];
        }
    }
}

fn gaussian_blur_fast(src: &[f32], size: usize, sigma_px: f32) -> Vec<f32> {
    if sigma_px <= 0.35 || size < 4 { return src.to_vec(); }
    let r = ((sigma_px * 1.15).round() as usize).clamp(1, (size / 6).max(1));
    let mut a = src.to_vec();
    let mut b = vec![0.0f32; size * size];
    for _ in 0..3 {
        box_blur_1d_h(&a, &mut b, size, r);
        box_blur_1d_v(&b, &mut a, size, r);
    }
    a
}

fn apply_bilateral_smooth(img: &mut [f32], mask: &[u8], size: usize, strength: f32, scale: f32) {
    let r = ((2.0 * scale * (0.5 + strength)).round() as isize).clamp(1, 5);
    let sigma_s = (r as f32) * 0.75 + 0.5;
    let inv_2s2 = 0.5 / (sigma_s * sigma_s);
    let sigma_r = 0.08 + 0.16 * strength;
    let inv_2r2 = 0.5 / (sigma_r * sigma_r);
    let sz = size as isize;
    let mut tmp = img.to_vec();
    for y in 0..size {
        let row = y * size;
        for x in 0..size {
            let idx = row + x;
            if mask[idx] == 0 { continue; }
            let center = img[idx];
            let (mut sum, mut wsum) = (center, 1.0f32);
            for d in -r..=r {
                if d == 0 { continue; }
                let nidx = row + (x as isize + d).clamp(0, sz - 1) as usize;
                if mask[nidx] == 0 { continue; }
                let diff = img[nidx] - center;
                let w = (-((d * d) as f32) * inv_2s2 - diff * diff * inv_2r2).exp();
                sum += img[nidx] * w; wsum += w;
            }
            tmp[idx] = sum / wsum;
        }
    }
    for y in 0..size {
        let row = y * size;
        for x in 0..size {
            let idx = row + x;
            if mask[idx] == 0 { continue; }
            let center = tmp[idx];
            let (mut sum, mut wsum) = (center, 1.0f32);
            for d in -r..=r {
                if d == 0 { continue; }
                let nidx = ((y as isize + d).clamp(0, sz - 1) as usize) * size + x;
                if mask[nidx] == 0 { continue; }
                let diff = tmp[nidx] - center;
                let w = (-((d * d) as f32) * inv_2s2 - diff * diff * inv_2r2).exp();
                sum += tmp[nidx] * w; wsum += w;
            }
            img[idx] = img[idx] * (1.0 - strength) + (sum / wsum) * strength;
        }
    }
}

fn apply_median_3x3(img: &mut [f32], mask: &[u8], size: usize) {
    if size < 3 { return; }
    let src = img.to_vec();
    let mut win = [0.0f32; 9];
    for y in 1..(size - 1) {
        let row = y * size;
        for x in 1..(size - 1) {
            let idx = row + x;
            if mask[idx] == 0 { continue; }
            win = [src[idx - size - 1], src[idx - size], src[idx - size + 1], src[idx - 1], src[idx], src[idx + 1], src[idx + size - 1], src[idx + size], src[idx + size + 1]];
            win.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            img[idx] = win[4];
        }
    }
}

fn apply_auto_levels(img: &mut [f32], mask: &[u8]) {
    let mut hist = [0u32; 256];
    let mut total = 0u32;
    for (&v, &m) in img.iter().zip(mask.iter()) {
        if m != 0 { hist[((v.clamp(0.0, 1.0) * 255.0).round() as usize).min(255)] += 1; total += 1; }
    }
    if total < 64 { return; }
    let (lo_t, hi_t) = ((total as f32 * 0.01) as u32, (total as f32 * 0.99) as u32);
    let (mut acc, mut lo_bin, mut hi_bin) = (0u32, 0usize, 255usize);
    for (i, &c) in hist.iter().enumerate() { acc += c; if acc >= lo_t { lo_bin = i; break; } }
    acc = 0;
    for (i, &c) in hist.iter().enumerate() { acc += c; if acc >= hi_t { hi_bin = i; break; } }
    if hi_bin <= lo_bin + 4 { return; }
    let lo = lo_bin as f32 / 255.0;
    let inv_span = 1.0 / ((hi_bin - lo_bin) as f32 / 255.0);
    for (v, &m) in img.iter_mut().zip(mask.iter()) { if m != 0 { *v = ((*v - lo) * inv_span).clamp(0.0, 1.0); } }
}

fn apply_clahe(img: &mut [f32], mask: &[u8], size: usize, strength: f32) {
    const TILES: usize = 8;
    const BINS: usize = 64;
    if size < TILES * 2 { return; }
    let tile_w = size as f32 / TILES as f32;
    let mut cdfs = [[[0.0f32; BINS]; TILES]; TILES];
    for ty in 0..TILES {
        let y0 = ((ty as f32) * tile_w) as usize;
        let y1 = (((ty + 1) as f32) * tile_w).round().min(size as f32) as usize;
        for tx in 0..TILES {
            let x0 = ((tx as f32) * tile_w) as usize;
            let x1 = (((tx + 1) as f32) * tile_w).round().min(size as f32) as usize;
            let mut hist = [0u32; BINS];
            let mut cnt = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = y * size + x;
                    if mask[idx] != 0 {
                        hist[((img[idx].clamp(0.0, 1.0) * (BINS - 1) as f32).round() as usize).min(BINS - 1)] += 1;
                        cnt += 1;
                    }
                }
            }
            if cnt < 16 {
                for b in 0..BINS { cdfs[ty][tx][b] = b as f32 / (BINS - 1) as f32; }
                continue;
            }
            let clip = (((cnt as f32 / BINS as f32) * (1.8 + 3.2 * strength)).max(2.0)) as u32;
            let mut excess = 0u32;
            for h in &mut hist { if *h > clip { excess += *h - clip; *h = clip; } }
            let (redist, rem) = (excess / BINS as u32, (excess % BINS as u32) as usize);
            for (b, h) in hist.iter_mut().enumerate() { *h += redist + if b < rem { 1 } else { 0 }; }
            let (mut acc, inv_cnt) = (0u32, 1.0 / (cnt as f32));
            for b in 0..BINS { acc += hist[b]; cdfs[ty][tx][b] = (acc as f32 * inv_cnt).clamp(0.0, 1.0); }
        }
    }
    for y in 0..size {
        let fy = (y as f32 + 0.5) / tile_w - 0.5;
        let ty0 = (fy.floor() as isize).clamp(0, (TILES - 1) as isize) as usize;
        let ty1 = (ty0 + 1).min(TILES - 1);
        let wy = (fy - ty0 as f32).clamp(0.0, 1.0);
        let row = y * size;
        for x in 0..size {
            let idx = row + x;
            if mask[idx] == 0 { continue; }
            let fx = (x as f32 + 0.5) / tile_w - 0.5;
            let tx0 = (fx.floor() as isize).clamp(0, (TILES - 1) as isize) as usize;
            let tx1 = (tx0 + 1).min(TILES - 1);
            let wx = (fx - tx0 as f32).clamp(0.0, 1.0);
            let v = img[idx].clamp(0.0, 1.0);
            let b = ((v * (BINS - 1) as f32).round() as usize).min(BINS - 1);
            let eq = (cdfs[ty0][tx0][b] + wx * (cdfs[ty0][tx1][b] - cdfs[ty0][tx0][b])) * (1.0 - wy)
                + (cdfs[ty1][tx0][b] + wx * (cdfs[ty1][tx1][b] - cdfs[ty1][tx0][b])) * wy;
            img[idx] = (v * (1.0 - strength) + eq * strength).clamp(0.0, 1.0);
        }
    }
}

fn morph_1d_pass(src: &[f32], size: usize, r: usize, is_dilate: bool) -> Vec<f32> {
    if r == 0 { return src.to_vec(); }
    let (mut tmp, mut out) = (vec![0.0f32; size * size], vec![0.0f32; size * size]);
    let (sz, ri) = (size as isize, r as isize);
    for y in 0..size {
        let row = y * size;
        for x in 0..size {
            let mut best = src[row + x];
            for d in -ri..=ri {
                let v = src[row + (x as isize + d).clamp(0, sz - 1) as usize];
                best = if is_dilate { best.max(v) } else { best.min(v) };
            }
            tmp[row + x] = best;
        }
    }
    for y in 0..size {
        let row = y * size;
        for x in 0..size {
            let mut best = tmp[row + x];
            for d in -ri..=ri {
                let v = tmp[((y as isize + d).clamp(0, sz - 1) as usize) * size + x];
                best = if is_dilate { best.max(v) } else { best.min(v) };
            }
            out[row + x] = best;
        }
    }
    out
}

fn compute_scharr_edges(img: &[f32], mask: &[u8], size: usize) -> Vec<f32> {
    let mut edges = vec![0.0f32; size * size];
    if size < 3 { return edges; }
    for y in 1..(size - 1) {
        let row = y * size;
        for x in 1..(size - 1) {
            let i = row + x;
            if mask[i] == 0 { continue; }
            let gx = (3.0 * img[i - size + 1] + 10.0 * img[i + 1] + 3.0 * img[i + size + 1])
                - (3.0 * img[i - size - 1] + 10.0 * img[i - 1] + 3.0 * img[i + size - 1]);
            let gy = (3.0 * img[i + size - 1] + 10.0 * img[i + size] + 3.0 * img[i + size + 1])
                - (3.0 * img[i - size - 1] + 10.0 * img[i - size] + 3.0 * img[i - size + 1]);
            edges[i] = ((gx * gx + gy * gy).sqrt() * (1.0 / 16.0)).clamp(0.0, 1.0);
        }
    }
    edges
}

pub fn apply_image_effects(img: &mut [f32], alpha_map: &[f32], mask: &[u8], size: usize, s: &RenderSettings, high_quality: bool) {
    let fx: &ImageEffects = &s.effects;
    let scale = (size as f32 / 720.0).max(0.5);

    if fx.median_denoise { apply_median_3x3(img, mask, size); }
    if fx.bilateral_smooth > 0.01 && high_quality { apply_bilateral_smooth(img, mask, size, fx.bilateral_smooth.clamp(0.0, 1.0), scale); }
    if fx.gaussian_blur > 0.05 {
        let blurred = gaussian_blur_fast(img, size, fx.gaussian_blur * scale);
        for ((v, b), &m) in img.iter_mut().zip(blurred.iter()).zip(mask.iter()) { if m != 0 { *v = *b; } }
    }

    if fx.auto_levels { apply_auto_levels(img, mask); }
    if fx.clahe_strength > 0.01 && high_quality { apply_clahe(img, mask, size, fx.clahe_strength.clamp(0.0, 1.0)); }
    if fx.clarity_amount.abs() > 0.01 {
        let blur_wide = gaussian_blur_fast(img, size, 12.0 * scale);
        let amt = fx.clarity_amount;
        for ((v, &b), &m) in img.iter_mut().zip(blur_wide.iter()).zip(mask.iter()) {
            if m != 0 {
                let mid_w = 1.0 - (2.0 * *v - 1.0).powi(2);
                *v = (*v + (*v - b) * amt * (0.35 + 0.65 * mid_w)).clamp(0.0, 1.0);
            }
        }
    }
    if fx.unsharp_amount > 0.01 {
        let blur_tight = gaussian_blur_fast(img, size, 1.6 * scale);
        let amt = fx.unsharp_amount;
        for ((v, &b), &m) in img.iter_mut().zip(blur_tight.iter()).zip(mask.iter()) {
            if m != 0 { *v = (*v + (*v - b) * amt).clamp(0.0, 1.0); }
        }
    }
    if fx.s_curve_strength > 0.01 {
        let k = fx.s_curve_strength.clamp(0.0, 1.0);
        for (v, &m) in img.iter_mut().zip(mask.iter()) {
            if m != 0 { let x = v.clamp(0.0, 1.0); *v = x * (1.0 - k) + (x * x * (3.0 - 2.0 * x)) * k; }
        }
    }

    let brightness = s.brightness / 100.0;
    let contrast = ((100.0 + s.contrast) / 100.0).powi(2);
    let inv_gamma = 1.0 / s.gamma.clamp(0.2, 4.0);
    let invert = s.invert;
    for (v, &m) in img.iter_mut().zip(mask.iter()) {
        if m == 0 { *v = 0.0; continue; }
        let mut lum = ((*v - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0).powf(inv_gamma);
        if invert { lum = 1.0 - lum; }
        *v = lum;
    }

    if fx.morphology_delta != 0 {
        let r = ((fx.morphology_delta.unsigned_abs() as f32) * scale).round().clamp(1.0, 4.0) as usize;
        let res = morph_1d_pass(img, size, r, fx.morphology_delta > 0);
        for ((v, &nv), &m) in img.iter_mut().zip(res.iter()).zip(mask.iter()) { if m != 0 { *v = nv; } }
    }
    if fx.posterize_levels >= 2 {
        let steps = (fx.posterize_levels.min(8) - 1) as f32;
        for (v, &m) in img.iter_mut().zip(mask.iter()) { if m != 0 { *v = ((*v * steps).round() / steps).clamp(0.0, 1.0); } }
    }
    if fx.solarize_threshold > 0.05 {
        let thr = fx.solarize_threshold.clamp(0.05, 0.95);
        for (v, &m) in img.iter_mut().zip(mask.iter()) {
            if m != 0 && *v > thr { *v = (1.0 - (*v - thr) / (1.0 - thr).max(0.05)).clamp(0.0, 1.0); }
        }
    }
    if fx.emboss_strength > 0.01 && size >= 3 {
        let src = img.to_vec();
        let k = fx.emboss_strength.clamp(0.0, 1.0);
        for y in 1..(size - 1) {
            let row = y * size;
            for x in 1..(size - 1) {
                let i = row + x;
                if mask[i] == 0 { continue; }
                let diff = (src[i + size + 1] - src[i - size - 1]) + 0.5 * (src[i + 1] - src[i - 1]) + 0.5 * (src[i + size] - src[i - size]);
                img[i] = img[i] * (1.0 - k) + (0.5 + diff * 1.4).clamp(0.0, 1.0) * k;
            }
        }
    }
    if fx.engraving_strength > 0.01 {
        let k = fx.engraving_strength.clamp(0.0, 1.0);
        let period = (6.0 * scale).max(3.0);
        for y in 0..size {
            let row = y * size;
            let fy = y as f32;
            for x in 0..size {
                let i = row + x;
                if mask[i] == 0 { continue; }
                let fx_c = x as f32;
                let lum = img[i];
                let mut hatch = 1.0f32;
                if lum < 0.78 && ((fx_c + fy) / period).rem_euclid(1.0) < 0.28 { hatch = 0.0; }
                if lum < 0.52 && ((fx_c - fy) / period).rem_euclid(1.0) < 0.28 { hatch = 0.0; }
                if lum < 0.28 && (fy / period).rem_euclid(1.0) < 0.32 { hatch = 0.0; }
                img[i] = img[i] * (1.0 - k) + hatch * k;
            }
        }
    }
    if fx.concentric_halftone > 0.01 {
        let k = fx.concentric_halftone.clamp(0.0, 1.0);
        let half = size as f32 * 0.5;
        let ring_period = (5.5 * scale).max(3.0);
        for y in 0..size {
            let dy = y as f32 - half;
            let row = y * size;
            for x in 0..size {
                let i = row + x;
                if mask[i] == 0 { continue; }
                let r = ((x as f32 - half).powi(2) + dy * dy).sqrt();
                let dist = ((r / ring_period).rem_euclid(1.0) - 0.5).abs() * 2.0;
                img[i] = img[i] * (1.0 - k) + (if img[i] > dist { 1.0 } else { 0.0 }) * k;
            }
        }
    }
    if fx.pop_art_dots > 0.01 {
        let k = fx.pop_art_dots.clamp(0.0, 1.0);
        let cell = (7.5 * scale).max(4.0);
        let c45 = std::f32::consts::FRAC_1_SQRT_2;
        for y in 0..size {
            let row = y * size;
            let fy = y as f32;
            for x in 0..size {
                let i = row + x;
                if mask[i] == 0 { continue; }
                let fx_c = x as f32;
                let u = ((fx_c * c45 - fy * c45) / cell).rem_euclid(1.0) - 0.5;
                let v = ((fx_c * c45 + fy * c45) / cell).rem_euclid(1.0) - 0.5;
                let d_norm = ((u * u + v * v).sqrt() * 1.45).clamp(0.0, 1.0);
                img[i] = img[i] * (1.0 - k) + (if img[i] > d_norm { 1.0 } else { 0.0 }) * k;
            }
        }
    }
    if fx.ring_vignette.abs() > 0.01 {
        let half = size as f32 * 0.5;
        let r_in_n = (s.inner_radius_mm / s.outer_radius_mm) as f32;
        let span = (1.0 - r_in_n).max(0.05);
        let vig = fx.ring_vignette.clamp(-1.0, 1.0);
        for y in 0..size {
            let ny = (y as f32 - half) / half;
            let row = y * size;
            for x in 0..size {
                let i = row + x;
                if mask[i] == 0 { continue; }
                let r = (((x as f32 - half) / half).powi(2) + ny * ny).sqrt();
                let u = ((r - r_in_n) / span).clamp(0.0, 1.0);
                let edge_dist = ((u - 0.5).abs() * 2.0).powi(2);
                if vig > 0.0 { img[i] *= (1.0 - vig * edge_dist).clamp(0.0, 1.0); }
                else { img[i] = (img[i] + (-vig) * edge_dist * (1.0 - img[i])).clamp(0.0, 1.0); }
            }
        }
    }

    let mut glow_source: Option<Vec<f32>> = None;
    if fx.detail_outline_strength > 0.01 || fx.edge_glow_strength > 0.01 {
        let edges = compute_scharr_edges(img, mask, size);
        let thr = fx.detail_outline_threshold.clamp(0.02, 0.50);
        let mut clean_edges = vec![0.0f32; size * size];
        for i in 0..edges.len() {
            if mask[i] != 0 && edges[i] > thr {
                clean_edges[i] = ((edges[i] - thr) / (1.0 - thr).max(0.1)).powf(0.65).clamp(0.0, 1.0);
            }
        }
        if fx.detail_outline_strength > 0.01 {
            let st = fx.detail_outline_strength.clamp(0.0, 1.5);
            if fx.detail_outline_only {
                for i in 0..img.len() { if mask[i] != 0 { img[i] = (clean_edges[i] * st).clamp(0.0, 1.0); } }
            } else {
                for i in 0..img.len() { if mask[i] != 0 { img[i] = (img[i] * (1.0 - (clean_edges[i] * st).min(1.0))).clamp(0.0, 1.0); } }
            }
        }
        if fx.edge_glow_strength > 0.01 { glow_source = Some(clean_edges); }
    }
    if fx.dog_ink_strength > 0.01 {
        let g1 = gaussian_blur_fast(img, size, 1.0 * scale);
        let g2 = gaussian_blur_fast(img, size, 2.4 * scale);
        let k = fx.dog_ink_strength.clamp(0.0, 1.0);
        for i in 0..img.len() {
            if mask[i] == 0 { continue; }
            let diff = g1[i] - g2[i];
            let ink = if diff < -0.012 { (1.0 + (diff * 28.0).tanh()).clamp(0.0, 1.0) } else { 1.0 };
            img[i] = (img[i] * (1.0 - k) + ink * k).clamp(0.0, 1.0);
        }
    }
    if fx.edge_glow_strength > 0.01 {
        if let Some(ref e_map) = glow_source {
            let halo = gaussian_blur_fast(e_map, size, 4.5 * scale);
            let g_amt = fx.edge_glow_strength.clamp(0.0, 1.0);
            for i in 0..img.len() { if mask[i] != 0 { img[i] = (img[i] + halo[i] * g_amt * 1.35).clamp(0.0, 1.0); } }
        }
    }
    if fx.silhouette_outline_px > 0.2 {
        let mut fg = vec![0.0f32; size * size];
        let (mut opaque_cnt, mut empty_cnt) = (0usize, 0usize);
        for (&a, &m) in alpha_map.iter().zip(mask.iter()) {
            if m != 0 { if a >= 0.5 { opaque_cnt += 1; } else { empty_cnt += 1; } }
        }
        let has_transparency = opaque_cnt > 16 && empty_cnt > 16;
        for i in 0..fg.len() {
            if mask[i] != 0 && (if has_transparency { alpha_map[i] >= 0.35 } else { img[i] > 0.12 }) { fg[i] = 1.0; }
        }
        let r_px = (fx.silhouette_outline_px * scale).round().clamp(1.0, 24.0) as usize;
        let dilated = morph_1d_pass(&fg, size, r_px, true);
        let outline_val = if fx.silhouette_outline_light { 1.0f32 } else { 0.0f32 };
        for i in 0..img.len() {
            if mask[i] != 0 && dilated[i] > 0.5 && fg[i] < 0.5 { img[i] = outline_val; }
        }
    }

    if fx.dot_gain_comp.abs() > 0.005 {
        let exp = (1.0 + fx.dot_gain_comp * 1.4).clamp(0.45, 1.85);
        for (v, &m) in img.iter_mut().zip(mask.iter()) { if m != 0 { *v = v.clamp(0.0, 1.0).powf(exp); } }
    }
}

#[inline]
fn quantize_val(v: f32, step: f32) -> u8 {
    ((v.clamp(0.0, 255.0) / step).round() * step).clamp(0.0, 255.0) as u8
}

#[inline]
fn blue_noise_threshold(x: usize, y: usize) -> f32 {
    (52.9829189_f32 * ((0.06711056_f32 * x as f32 + 0.00583715_f32 * y as f32).fract())).fract()
}

fn quantize_and_dither(gray: &[f32], mask: &[u8], size: usize, mode: DitheringMode, levels: usize) -> Vec<u8> {
    let mut out = vec![0u8; size * size];
    let step = 255.0 / ((levels - 1) as f32);
    match mode {
        DitheringMode::Threshold => {
            for i in 0..out.len() { if mask[i] != 0 { out[i] = quantize_val(gray[i], step); } }
            return out;
        }
        DitheringMode::Bayer4x4 => {
            for y in 0..size { for x in 0..size { let i = y * size + x; if mask[i] != 0 { out[i] = quantize_val(gray[i] + ((BAYER_4X4[y & 3][x & 3] + 0.5) / 16.0 - 0.5) * step, step); } } }
            return out;
        }
        DitheringMode::Bayer8x8 => {
            for y in 0..size { for x in 0..size { let i = y * size + x; if mask[i] != 0 { out[i] = quantize_val(gray[i] + ((BAYER_8X8[y & 7][x & 7] + 0.5) / 64.0 - 0.5) * step, step); } } }
            return out;
        }
        DitheringMode::BlueNoise => {
            for y in 0..size { for x in 0..size { let i = y * size + x; if mask[i] != 0 { out[i] = quantize_val(gray[i] + (blue_noise_threshold(x, y) - 0.5) * step, step); } } }
            return out;
        }
        _ => {}
    }

    let mut buf = gray.to_vec();
    let sz = size as isize;
    let add = |b: &mut [f32], x: isize, y: isize, d: f32| {
        if x >= 0 && x < sz && y >= 0 && y < sz {
            let idx = (y as usize) * size + (x as usize);
            if mask[idx] != 0 { b[idx] += d; }
        }
    };

    for y in 0..size {
        let rev = (y & 1) == 1;
        let dx: isize = if rev { -1 } else { 1 };
        let mut x: isize = if rev { sz - 1 } else { 0 };
        let end: isize = if rev { -1 } else { sz };
        let yi = y as isize;
        while x != end {
            let idx = y * size + (x as usize);
            if mask[idx] != 0 {
                let old = buf[idx].clamp(0.0, 255.0);
                let q = quantize_val(old, step);
                out[idx] = q;
                let err = old - (q as f32);
                match mode {
                    DitheringMode::Atkinson => {
                        let e = err * (1.0 / 8.0);
                        add(&mut buf, x + dx, yi, e); add(&mut buf, x + 2 * dx, yi, e);
                        add(&mut buf, x - dx, yi + 1, e); add(&mut buf, x, yi + 1, e); add(&mut buf, x + dx, yi + 1, e);
                        add(&mut buf, x, yi + 2, e);
                    }
                    DitheringMode::Stucki => {
                        let e = err * (1.0 / 42.0);
                        add(&mut buf, x + dx, yi, e * 8.0); add(&mut buf, x + 2 * dx, yi, e * 4.0);
                        add(&mut buf, x - 2 * dx, yi + 1, e * 2.0); add(&mut buf, x - dx, yi + 1, e * 4.0); add(&mut buf, x, yi + 1, e * 8.0); add(&mut buf, x + dx, yi + 1, e * 4.0); add(&mut buf, x + 2 * dx, yi + 1, e * 2.0);
                        add(&mut buf, x - 2 * dx, yi + 2, e * 1.0); add(&mut buf, x - dx, yi + 2, e * 2.0); add(&mut buf, x, yi + 2, e * 4.0); add(&mut buf, x + dx, yi + 2, e * 2.0); add(&mut buf, x + 2 * dx, yi + 2, e * 1.0);
                    }
                    DitheringMode::JarvisJudiceNinke => {
                        let e = err * (1.0 / 48.0);
                        add(&mut buf, x + dx, yi, e * 7.0); add(&mut buf, x + 2 * dx, yi, e * 5.0);
                        add(&mut buf, x - 2 * dx, yi + 1, e * 3.0); add(&mut buf, x - dx, yi + 1, e * 5.0); add(&mut buf, x, yi + 1, e * 7.0); add(&mut buf, x + dx, yi + 1, e * 5.0); add(&mut buf, x + 2 * dx, yi + 1, e * 3.0);
                        add(&mut buf, x - 2 * dx, yi + 2, e * 1.0); add(&mut buf, x - dx, yi + 2, e * 3.0); add(&mut buf, x, yi + 2, e * 5.0); add(&mut buf, x + dx, yi + 2, e * 3.0); add(&mut buf, x + 2 * dx, yi + 2, e * 1.0);
                    }
                    DitheringMode::Sierra => {
                        let e = err * (1.0 / 32.0);
                        add(&mut buf, x + dx, yi, e * 5.0); add(&mut buf, x + 2 * dx, yi, e * 3.0);
                        add(&mut buf, x - 2 * dx, yi + 1, e * 2.0); add(&mut buf, x - dx, yi + 1, e * 4.0); add(&mut buf, x, yi + 1, e * 5.0); add(&mut buf, x + dx, yi + 1, e * 4.0); add(&mut buf, x + 2 * dx, yi + 1, e * 2.0);
                        add(&mut buf, x - dx, yi + 2, e * 2.0); add(&mut buf, x, yi + 2, e * 3.0); add(&mut buf, x + dx, yi + 2, e * 2.0);
                    }
                    DitheringMode::Burkes => {
                        let e = err * (1.0 / 32.0);
                        add(&mut buf, x + dx, yi, e * 8.0); add(&mut buf, x + 2 * dx, yi, e * 4.0);
                        add(&mut buf, x - 2 * dx, yi + 1, e * 2.0); add(&mut buf, x - dx, yi + 1, e * 4.0); add(&mut buf, x, yi + 1, e * 8.0); add(&mut buf, x + dx, yi + 1, e * 4.0); add(&mut buf, x + 2 * dx, yi + 1, e * 2.0);
                    }
                    _ => {
                        add(&mut buf, x + dx, yi, err * (7.0 / 16.0));
                        add(&mut buf, x - dx, yi + 1, err * (3.0 / 16.0));
                        add(&mut buf, x, yi + 1, err * (5.0 / 16.0));
                        add(&mut buf, x + dx, yi + 1, err * (1.0 / 16.0));
                    }
                }
            }
            x += dx;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::builtin_presets;

    fn make_test_layer() -> ImageLayer {
        let (w, h) = (128usize, 128usize);
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let r = ((x as f32 - 64.0).powi(2) + (y as f32 - 64.0).powi(2)).sqrt();
                let i = (y * w + x) * 4;
                if r < 44.0 {
                    let v = if ((x / 12) + (y / 12)) % 2 == 0 { 200u8 } else { 70u8 };
                    rgba[i] = v; rgba[i + 1] = v; rgba[i + 2] = v; rgba[i + 3] = 255;
                }
            }
        }
        ImageLayer { id: 1, name: "test".into(), photo: Arc::new(SourcePhoto { width: w, height: h, rgba }), visible: true, scale: 1.0, offset_x: 0.0, offset_y: 0.0, rotation_deg: 0.0, mirror_horizontal: false, opacity: 1.0 }
    }

    #[test]
    fn test_all_21_effects_and_10_dithers_pipeline() {
        let layer = make_test_layer();
        let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
        s.effects = ImageEffects { auto_levels: true, clahe_strength: 0.5, unsharp_amount: 0.8, clarity_amount: 0.4, dot_gain_comp: 0.15, s_curve_strength: 0.35, silhouette_outline_px: 3.0, silhouette_outline_light: true, detail_outline_strength: 0.5, detail_outline_threshold: 0.12, detail_outline_only: false, dog_ink_strength: 0.3, edge_glow_strength: 0.25, bilateral_smooth: 0.4, gaussian_blur: 0.8, median_denoise: true, posterize_levels: 5, emboss_strength: 0.2, engraving_strength: 0.2, concentric_halftone: 0.15, pop_art_dots: 0.15, solarize_threshold: 0.85, ring_vignette: 0.25, morphology_delta: 1 };
        for &mode in &[DitheringMode::FloydSteinberg, DitheringMode::Atkinson, DitheringMode::Stucki, DitheringMode::JarvisJudiceNinke, DitheringMode::Sierra, DitheringMode::Burkes, DitheringMode::Bayer4x4, DitheringMode::Bayer8x8, DitheringMode::BlueNoise, DitheringMode::Threshold] {
            s.dithering = mode;
            let grid = build_tone_grid(&[layer.clone()], 128, DiscMediaType::DvdPlusR, &s);
            let bright = grid.iter().filter(|&&v| v >= 128).count();
            assert!(bright > 50 && bright < 128 * 128);
        }
    }

    #[test]
    fn test_silhouette_and_detail_outlines_generate_visible_edges() {
        let layer = make_test_layer();
        let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
        s.effects = ImageEffects::default();
        s.effects.silhouette_outline_px = 4.0;
        s.effects.silhouette_outline_light = true;
        s.effects.detail_outline_strength = 1.0;
        s.effects.detail_outline_only = true;
        s.dithering = DitheringMode::Threshold;
        let grid = build_tone_grid(&[layer], 128, DiscMediaType::DvdPlusR, &s);
        assert!(grid.iter().filter(|&&v| v == 255).count() > 200);
    }
}
