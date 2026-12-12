use crate::models::{DiscMediaType, DitheringMode, PreviewMode, RenderSettings};
use std::sync::Arc;

const BAYER_4X4: [[f32; 4]; 4] = [[0.0, 8.0, 2.0, 10.0], [12.0, 4.0, 14.0, 6.0], [3.0, 11.0, 1.0, 9.0], [15.0, 7.0, 13.0, 5.0]];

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
                let gx = (half + (x_mm / data_out) * half) as isize;
                let gy = (half - (y_mm / data_out) * half) as isize;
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
    let (gray, _mask) = composite_layers_grayscale(layers, grid_size, s, false);
    gray.into_iter().map(|v| v.clamp(0.0, 255.0) as u8).collect()
}

pub fn build_tone_grid(layers: &[ImageLayer], grid_size: usize, media_type: DiscMediaType, s: &RenderSettings) -> Vec<u8> {
    if s.calibration_mode { return build_calibration_pattern(grid_size, s); }
    let (gray, mask) = composite_layers_grayscale(layers, grid_size, s, true);
    let levels = if media_type == DiscMediaType::CdR && s.cd_four_level { 4 } else { 2 };
    quantize_and_dither(&gray, &mask, grid_size, s.dithering, levels)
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

    for y in 0..size {
        // Screen Y goes down; matches physical clockwise data-side spiral (0 deg = 3 o'clock, +90 deg = 6 o'clock)
        let dy_mm = (y as f64 - half) * mm_per_px;
        let row_off = y * size;
        for x in 0..size {
            let dx_mm = (x as f64 - half) * mm_per_px;
            let r = (dx_mm * dx_mm + dy_mm * dy_mm).sqrt();
            if r < inner_r || r > outer_r {
                continue;
            }
            let u = (r - inner_r) / span;
            let mut ang = dy_mm.atan2(dx_mm).to_degrees();
            if ang < 0.0 {
                ang += 360.0;
            }

            let mut val: u8 = if u < 0.035 || u > 0.965 {
                // Inner & outer guard rings (inverted 4-quadrant polarity for crisp boundary contrast)
                if (((ang / 90.0) as usize) & 1) == 0 { 0 } else { 1 }
            } else if u < 0.18 || u > 0.82 {
                // 4-Quadrant Coarse Carrier (90 deg sectors — survives massive uncalibrated spiral drift)
                let mut v = if (((ang / 90.0) as usize) & 1) == 0 { 1 } else { 0 };
                // Asymmetric clockwise chirality arrow at 0..24 deg in inner bright quadrant
                if (0.065..=0.155).contains(&u) {
                    let on_shaft = (0.095..=0.125).contains(&u) && (5.0..=16.0).contains(&ang);
                    let on_head = (16.0..=24.0).contains(&ang)
                        && (u - 0.11).abs() <= 0.045 * (1.0 - (ang - 16.0) / 8.0);
                    if on_shaft || on_head {
                        v ^= 1;
                    }
                }
                // Outer 0-deg reference notch
                if (0.845..=0.935).contains(&u) && (4.0..=12.0).contains(&ang) {
                    v ^= 1;
                }
                v
            } else if u < 0.36 || u > 0.64 {
                // 12-Sector Medium Harmonic Ring (30 deg sectors, 3x angular sensitivity)
                if (((ang / 30.0) as usize) & 1) == 0 { 1 } else { 0 }
            } else if u < 0.46 {
                // 36-Sector Fine Vernier Ring (10 deg sectors, 9x angular sensitivity)
                if (((ang / 10.0) as usize) & 1) == 0 { 1 } else { 0 }
            } else if u < 0.54 {
                // Center 4-Quadrant Reference Band with crisp mid-radius ring at u = 0.50
                let mut v = if (((ang / 90.0) as usize) & 1) == 0 { 1 } else { 0 };
                if (u - 0.50).abs() < 0.008 {
                    v ^= 1;
                }
                v
            } else {
                // 60-Sector Ultra-Fine Siemens Ring (6 deg sectors, 15x angular sensitivity, odd per 90 deg)
                if (((ang / 6.0) as usize) & 1) == 0 { 1 } else { 0 }
            };

            // Crisp 0.40 mm zone-separator rings (local polarity inversion)
            for b in [0.18_f64, 0.36, 0.46, 0.54, 0.64, 0.82] {
                if (r - (inner_r + b * span)).abs() < 0.20 {
                    val ^= 1;
                    break;
                }
            }

            if val != 0 {
                grid[row_off + x] = 255;
            }
        }
    }
    grid
}

/// Bilinear RGBA-to-luminance+alpha sampler with bounds clamping to eliminate nearest-neighbor aliasing.
#[inline]
fn sample_bilinear(src: &SourcePhoto, fx: f32, fy: f32) -> (f32, f32) {
    let sw = src.width as isize;
    let sh = src.height as isize;
    if fx < -0.5 || fy < -0.5 || fx > (sw as f32) - 0.5 || fy > (sh as f32) - 0.5 {
        return (0.0, 0.0);
    }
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
        let lum = (0.2126 * src.rgba[idx] as f32
            + 0.7152 * src.rgba[idx + 1] as f32
            + 0.0722 * src.rgba[idx + 2] as f32)
            * (1.0 / 255.0);
        (lum * a, a)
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
    if a > 1e-4 {
        (premul_l / a, a)
    } else {
        (0.0, 0.0)
    }
}

fn composite_layers_grayscale(layers: &[ImageLayer], size: usize, s: &RenderSettings, high_quality: bool) -> (Vec<f32>, Vec<u8>) {
    let mut comp = vec![0.0f32; size * size];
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
            if r_sq >= r_in_sq && r_sq <= 1.0 {
                mask[row_off + x] = 1;
            }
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
            let use_ss = high_quality && inv_scale > 1.5;

            for y in 0..size {
                let dy = (y as f32 - half) - off_y;
                let row_off = y * size;
                for x in 0..size {
                    if mask[row_off + x] == 0 { continue; }
                    let mut dx = (x as f32 - half) - off_x;
                    if mirror { dx = -dx; }

                    let (lum, alpha_raw) = if use_ss {
                        // 2x2 supersampled bilinear filter for moire-free downscaling
                        let mut acc_l = 0.0f32;
                        let mut acc_a = 0.0f32;
                        for &oy in &[-0.25f32, 0.25] {
                            let sy = dy + oy;
                            for &ox in &[-0.25f32, 0.25] {
                                let sx = dx + ox;
                                let fx = sx * cos_a - sy * sin_a + half_sw;
                                let fy = sx * sin_a + sy * cos_a + half_sh;
                                let (l, a) = sample_bilinear(src, fx, fy);
                                acc_l += l * a;
                                acc_a += a;
                            }
                        }
                        if acc_a > 1e-4 { (acc_l / acc_a, acc_a * 0.25) } else { (0.0, 0.0) }
                    } else if high_quality {
                        let fx = dx * cos_a - dy * sin_a + half_sw;
                        let fy = dx * sin_a + dy * cos_a + half_sh;
                        sample_bilinear(src, fx, fy)
                    } else {
                        let ix = (dx * cos_a - dy * sin_a + half_sw).round() as isize;
                        let iy = (dx * sin_a + dy * cos_a + half_sh).round() as isize;
                        if ix < 0 || ix >= src.width as isize || iy < 0 || iy >= src.height as isize {
                            (0.0, 0.0)
                        } else {
                            let idx = ((iy as usize) * src.width + (ix as usize)) * 4;
                            let a = src.rgba[idx + 3] as f32 * (1.0 / 255.0);
                            let l = (0.2126 * src.rgba[idx] as f32
                                + 0.7152 * src.rgba[idx + 1] as f32
                                + 0.0722 * src.rgba[idx + 2] as f32)
                                * (1.0 / 255.0);
                            (l, a)
                        }
                    };

                    let alpha = alpha_raw * layer_op;
                    if alpha <= 0.001 { continue; }
                    let dst = &mut comp[row_off + x];
                    *dst = lum * alpha + (*dst) * (1.0 - alpha);
                }
            }
        }
    }

    let brightness = s.brightness / 100.0;
    let contrast = ((100.0 + s.contrast) / 100.0).powi(2);
    let inv_gamma = 1.0 / s.gamma.clamp(0.2, 4.0);
    let invert = s.invert;
    for (v, &m) in comp.iter_mut().zip(mask.iter()) {
        if m == 0 {
            *v = 0.0;
            continue;
        }
        let mut lum = ((*v - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0).powf(inv_gamma);
        if invert { lum = 1.0 - lum; }
        *v = lum * 255.0;
    }
    (comp, mask)
}

#[inline]
fn quantize_val(v: f32, step: f32) -> u8 {
    ((v.clamp(0.0, 255.0) / step).round() * step).clamp(0.0, 255.0) as u8
}

fn quantize_and_dither(gray: &[f32], mask: &[u8], size: usize, mode: DitheringMode, levels: usize) -> Vec<u8> {
    let mut out = vec![0u8; size * size];
    let step = 255.0 / ((levels - 1) as f32);
    match mode {
        DitheringMode::Threshold => {
            for i in 0..out.len() {
                if mask[i] != 0 {
                    out[i] = quantize_val(gray[i], step);
                }
            }
            return out;
        }
        DitheringMode::Bayer4x4 => {
            for y in 0..size {
                for x in 0..size {
                    let i = y * size + x;
                    if mask[i] != 0 {
                        out[i] = quantize_val(gray[i] + ((BAYER_4X4[y & 3][x & 3] + 0.5) / 16.0 - 0.5) * step, step);
                    }
                }
            }
            return out;
        }
        DitheringMode::FloydSteinberg | DitheringMode::Atkinson => {}
    }

    let mut buf = gray.to_vec();
    let atkinson = mode == DitheringMode::Atkinson;
    let sz = size as isize;
    let add = |b: &mut [f32], x: isize, y: isize, d: f32| {
        if x >= 0 && x < sz && y >= 0 && y < sz {
            let idx = (y as usize) * size + (x as usize);
            if mask[idx] != 0 {
                b[idx] += d;
            }
        }
    };

    for y in 0..size {
        let rev = (y & 1) == 1;
        let dx: isize = if rev { -1 } else { 1 };
        let mut x: isize = if rev { sz - 1 } else { 0 };
        let end: isize = if rev { -1 } else { sz };
        while x != end {
            let idx = y * size + (x as usize);
            if mask[idx] != 0 {
                let old = buf[idx].clamp(0.0, 255.0);
                let q = quantize_val(old, step);
                out[idx] = q;
                let err = old - (q as f32);
                let yi = y as isize;
                if atkinson {
                    let e = err * (1.0 / 8.0);
                    add(&mut buf, x + dx, yi, e);
                    add(&mut buf, x + 2 * dx, yi, e);
                    add(&mut buf, x - dx, yi + 1, e);
                    add(&mut buf, x, yi + 1, e);
                    add(&mut buf, x + dx, yi + 1, e);
                    add(&mut buf, x, yi + 2, e);
                } else {
                    add(&mut buf, x + dx, yi, err * (7.0 / 16.0));
                    add(&mut buf, x - dx, yi + 1, err * (3.0 / 16.0));
                    add(&mut buf, x, yi + 1, err * (5.0 / 16.0));
                    add(&mut buf, x + dx, yi + 1, err * (1.0 / 16.0));
                }
            }
            x += dx;
        }
    }
    out
}
