//! Clean-slate v10.0 calibration subsystem for LaserDiscArt.
//!
//! Architecture:
//! - `model`: exact dimensionless spiral physics (u, v) and Levenberg-Marquardt preset export
//! - `scsi`: Windows SPTI raw optical drive transport (with mockable trait for tests)
//! - `ladder`: 22-rung covariance-guided CAV SCSI geometric ladder (zero burns, zero photos)
//! - `multihyp`: Multi-Hypothesis ±1.2% chiral m=3+9 target, automatic disc rim detector,
//!   and 1-click photo calibration solver

pub mod ladder;
pub mod model;
pub mod multihyp;
pub mod scsi;

pub use scsi::detect_optical_drives;

use crate::models::{CalibrationProgress, CalibrationResult};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

const CALIBRATION_FILENAME: &str = "laserdiscart_calibration.cfg";

/// Runs the 22-rung covariance-guided CAV SCSI geometric ladder on `drive`.
pub fn run_auto_calibration(
    drive: &str,
    fallback_sectors: usize,
    progress: &Arc<Mutex<CalibrationProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<CalibrationResult, String> {
    let mut transport = scsi::open_spti_drive(drive)?;
    ladder::run_cav_ladder(&mut transport, fallback_sectors, progress, cancel)
}

pub fn calibration_file_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join(CALIBRATION_FILENAME);
        }
    }
    PathBuf::from(CALIBRATION_FILENAME)
}

pub fn save_calibration_file(cal: &CalibrationResult) -> Result<(), String> {
    save_calibration_to_path(cal, &calibration_file_path())
}

pub fn save_calibration_to_path(cal: &CalibrationResult, path: &Path) -> Result<(), String> {
    let mut text = format!(
        "# LaserDiscArt v10.0 Calibration Profile\n\
         drive_model={}\n\
         rpm={:.4}\n\
         steps_used={}\n\
         total_sectors={}\n\
         inner_radius_mm={:.8}\n\
         outer_radius_mm={:.8}\n\
         pitch_um={:.8}\n\
         pitch_linear={:.10e}\n\
         pitch_quadratic={:.10e}\n\
         pitch_cubic={:.10e}\n\
         residual_rms_deg={:.4}\n",
        cal.drive_model,
        cal.rpm,
        cal.steps_used,
        cal.total_sectors,
        cal.inner_radius_mm,
        cal.outer_radius_mm,
        cal.pitch_um,
        cal.pitch_linear,
        cal.pitch_quadratic,
        cal.pitch_cubic,
        cal.residual_rms_deg,
    );
    if !cal.phase_corr_knots.is_empty() {
        let encoded: Vec<String> = cal
            .phase_corr_knots
            .iter()
            .map(|(u, deg)| format!("{u:.6}:{deg:.5}"))
            .collect();
        text.push_str(&format!("phase_corr_knots={}\n", encoded.join(";")));
    }
    std::fs::write(path, text).map_err(|e| format!("Не удалось сохранить профиль калибровки: {e}"))
}

pub fn load_saved_calibration() -> Option<CalibrationResult> {
    load_calibration_from_path(&calibration_file_path())
}

pub fn load_calibration_from_path(path: &Path) -> Option<CalibrationResult> {
    let raw = std::fs::read_to_string(path).ok()?;
    let mut drive_model = "Saved Calibration".to_string();
    let mut rpm = 0.0_f64;
    let mut steps_used = 0usize;
    let mut total_sectors = 0usize;
    let mut inner_radius_mm: Option<f64> = None;
    let mut outer_radius_mm: Option<f64> = None;
    let mut pitch_um = 0.74_f64;
    let mut pitch_linear = 0.0_f64;
    let mut pitch_quadratic = 0.0_f64;
    let mut pitch_cubic = 0.0_f64;
    let mut residual_rms_deg = 0.0_f64;
    let mut phase_corr_knots: Vec<(f64, f64)> = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let eq = match trimmed.find('=') {
            Some(pos) => pos,
            None => continue,
        };
        let key = trimmed[..eq].trim();
        let val = trimmed[(eq + 1)..].trim();
        match key {
            "drive_model" => drive_model = val.to_string(),
            "rpm" => {
                if let Ok(v) = val.parse() {
                    rpm = v;
                }
            }
            "steps_used" => {
                if let Ok(v) = val.parse() {
                    steps_used = v;
                }
            }
            "total_sectors" => {
                if let Ok(v) = val.parse() {
                    total_sectors = v;
                }
            }
            "inner_radius_mm" => {
                if let Ok(v) = val.parse() {
                    inner_radius_mm = Some(v);
                }
            }
            "outer_radius_mm" => {
                if let Ok(v) = val.parse() {
                    outer_radius_mm = Some(v);
                }
            }
            "pitch_um" => {
                if let Ok(v) = val.parse() {
                    pitch_um = v;
                }
            }
            "pitch_linear" => {
                if let Ok(v) = val.parse() {
                    pitch_linear = v;
                }
            }
            "pitch_quadratic" => {
                if let Ok(v) = val.parse() {
                    pitch_quadratic = v;
                }
            }
            "pitch_cubic" => {
                if let Ok(v) = val.parse() {
                    pitch_cubic = v;
                }
            }
            "residual_rms_deg" => {
                if let Ok(v) = val.parse() {
                    residual_rms_deg = v;
                }
            }
            "phase_corr_knots" => {
                for pair in val.split(';') {
                    let mut it = pair.split(':');
                    if let (Some(u_s), Some(d_s)) = (it.next(), it.next()) {
                        if let (Ok(u), Ok(d)) = (u_s.trim().parse::<f64>(), d_s.trim().parse::<f64>()) {
                            if u.is_finite() && d.is_finite() {
                                phase_corr_knots.push((u, d));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let r_in = inner_radius_mm?;
    let r_out = outer_radius_mm?;
    if !r_in.is_finite() || !r_out.is_finite() || r_out <= r_in + 1.0 {
        return None;
    }
    Some(CalibrationResult {
        drive_model,
        rpm,
        steps_used,
        total_sectors,
        inner_radius_mm: r_in,
        outer_radius_mm: r_out,
        pitch_um,
        pitch_linear,
        pitch_quadratic,
        pitch_cubic,
        residual_rms_deg,
        phase_corr_knots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::ladder::run_cav_ladder;
    use crate::calibration::model::{SpiralModel, DEFAULT_DVD_BIT_LEN_NM, DVD_SECTOR_BITS, TWO_PI};
    use crate::calibration::multihyp::{
        analyze_calibration_photo, auto_detect_disc, build_band_layout, chiral_wave_u8,
        RgbImageBuf, DISC_PHYSICAL_RADIUS_MM,
    };
    use crate::calibration::scsi::OpticalTransport;
    use crate::models::{builtin_presets, CalibrationPatternMode, RenderSettings};

    struct SimCavDrive {
        true_model: SpiralModel,
        total_sectors: usize,
        period_s: f64,
        clock_ns: u64,
        last_lba: Option<u32>,
        simulate_cache: bool,
        clv_mode: bool,
        rng: u64,
    }

    impl SimCavDrive {
        fn next_jitter_ns(&mut self) -> i64 {
            self.rng = self
                .rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((self.rng >> 33) as f64) / ((1u64 << 31) as f64);
            ((u - 0.5) * 40_000.0) as i64
        }
    }

    impl OpticalTransport for SimCavDrive {
        fn drive_label(&self) -> &str {
            "SIM:"
        }
        fn inquiry(&mut self) -> Result<String, String> {
            Ok("PLDS DVD+-RW DU-8A5LH (SIM)".to_string())
        }
        fn read_capacity(&mut self) -> Result<usize, String> {
            Ok(self.total_sectors)
        }
        fn set_max_read_speed(&mut self) {}
        fn read_sector_timed(&mut self, lba: u32, _fua: bool) -> Result<u64, String> {
            if self.simulate_cache && self.last_lba == Some(lba) {
                self.clock_ns += 400_000;
                return Ok(self.clock_ns);
            }
            self.last_lba = Some(lba);
            let bit_n = (lba as f64) * DVD_SECTOR_BITS;
            let local_period_s = if self.clv_mode {
                let frac = (lba as f64) / (self.total_sectors.max(1) as f64);
                self.period_s * (1.0 + 1.2 * frac)
            } else {
                self.period_s
            };
            let period_ns = (local_period_s * 1e9) as u64;
            let phase_frac = (self.true_model.theta_at_bit(bit_n) / TWO_PI).rem_euclid(1.0);
            let seek_ns = 3_000_000u64;
            let earliest = self.clock_ns + seek_ns;
            let k = (earliest as f64 / period_ns as f64).floor() as u64;
            let mut target = (k as f64 + phase_frac) * (period_ns as f64);
            while (target as u64) < earliest {
                target += period_ns as f64;
            }
            let jitter = self.next_jitter_ns();
            let done = (target as i64 + jitter).max(earliest as i64) as u64;
            self.clock_ns = done;
            Ok(done)
        }
    }

    #[test]
    fn test_cav_ladder_recovers_geometry_with_zero_cycle_slips() {
        let total_sectors = 2_295_104usize;
        let true_r_in = 23.88_f64;
        let true_r_out = 58.18_f64;
        let true_model =
            SpiralModel::from_radii(true_r_in, true_r_out, total_sectors, DEFAULT_DVD_BIT_LEN_NM);
        let mut drive = SimCavDrive {
            true_model,
            total_sectors,
            period_s: 60.0 / 3600.0,
            clock_ns: 1_000_000_000,
            last_lba: None,
            simulate_cache: true,
            clv_mode: false,
            rng: 42,
        };
        let progress = Arc::new(Mutex::new(CalibrationProgress {
            fraction: 0.0,
            stage: String::new(),
        }));
        let cancel = Arc::new(AtomicBool::new(false));
        let res = run_cav_ladder(&mut drive, total_sectors, &progress, &cancel)
            .expect("CAV ladder should succeed");
        assert!((res.inner_radius_mm - true_r_in).abs() < 0.015);
        assert!((res.outer_radius_mm - true_r_out).abs() < 0.015);
        assert!(res.residual_rms_deg < 1.5);
    }

    #[test]
    fn test_cav_ladder_detects_clv_drive() {
        let total_sectors = 2_295_104usize;
        let true_model = SpiralModel::from_radii(24.0, 58.0, total_sectors, DEFAULT_DVD_BIT_LEN_NM);
        let mut drive = SimCavDrive {
            true_model,
            total_sectors,
            period_s: 60.0 / 2400.0,
            clock_ns: 1_000_000_000,
            last_lba: None,
            simulate_cache: false,
            clv_mode: true,
            rng: 99,
        };
        let progress = Arc::new(Mutex::new(CalibrationProgress {
            fraction: 0.0,
            stage: String::new(),
        }));
        let cancel = Arc::new(AtomicBool::new(false));
        let err = run_cav_ladder(&mut drive, total_sectors, &progress, &cancel)
            .expect_err("CLV drive must be rejected cleanly");
        assert!(err.contains("CLV"));
    }

    #[test]
    fn test_multihyp_one_burn_photo_recovery_with_tilt_mirror_glare_inversion() {
        let presets = builtin_presets();
        let mut settings = RenderSettings::from_preset(&presets[0]);
        settings.inner_radius_mm = 24.0;
        settings.outer_radius_mm = 58.0;
        settings.total_sectors = 2_295_104;
        settings.calibration_mode = true;
        settings.calibration_pattern = CalibrationPatternMode::CoarsePitchSweep;

        let true_r_in = 23.82_f64;
        let true_r_out = 58.35_f64;
        let nom_model = SpiralModel::from_radii(
            settings.inner_radius_mm,
            settings.outer_radius_mm,
            settings.total_sectors,
            settings.channel_bit_length_nm,
        );
        let true_model = SpiralModel::from_radii(
            true_r_in,
            true_r_out,
            settings.total_sectors,
            settings.channel_bit_length_nm,
        );
        let bands = build_band_layout(CalibrationPatternMode::CoarsePitchSweep, settings.total_sectors);
        let theta_mids: Vec<f64> = bands.iter().map(|b| nom_model.theta_at_bit(b.n_mid)).collect();
        let total_bits = (settings.total_sectors as f64) * DVD_SECTOR_BITS;
        let margin_in = 0.025 * total_bits;
        let margin_out = 0.975 * total_bits;
        let step_n = (margin_out - margin_in) / (bands.len() as f64);

        let w = 1024usize;
        let h = 1024usize;
        let cx = 520.0_f64;
        let cy = 504.0_f64;
        let semi_a = 420.0_f64;
        let tilt_rad = 12.0_f64.to_radians();
        let semi_b = semi_a * tilt_rad.cos();
        let rot = 0.35_f64;
        let cr = rot.cos();
        let sr = rot.sin();

        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f64) - cx;
                let dy = (y as f64) - cy;
                let lx = (cr * dx + sr * dy) / semi_a;
                let ly = (-sr * dx + cr * dy) / semi_b;
                let r_norm = lx.hypot(ly);
                let idx = (y * w + x) * 3;
                if r_norm > 1.0 {
                    let bg = (210.0 + 18.0 * ((x as f64) * 0.15).sin() * ((y as f64) * 0.15).cos()) as u8;
                    rgb[idx] = bg;
                    rgb[idx + 1] = bg.saturating_sub(6);
                    rgb[idx + 2] = bg.saturating_sub(14);
                    continue;
                }
                let r_mm = r_norm * DISC_PHYSICAL_RADIUS_MM;
                let img_th = ly.atan2(lx);
                let phys_th = -img_th;
                let glare = 28.0 * (2.0 * img_th + 0.7).cos();
                let mut luma = 55.0 + glare;

                if r_mm >= true_r_in && r_mm <= true_r_out {
                    let n_phys = true_model.bit_at_radius_mm(r_mm);
                    let th_nom_enc = nom_model.theta_at_bit(n_phys);
                    let th_true_disc = true_model.theta_at_bit(n_phys);
                    let th_grid = phys_th - (th_true_disc - th_nom_enc);
                    if n_phys >= margin_in && n_phys < margin_out {
                        let bi = (((n_phys - margin_in) / step_n).floor() as usize).min(bands.len() - 1);
                        let b = &bands[bi];
                        if n_phys >= b.n_pat_start && n_phys <= b.n_pat_end {
                            let d_th_nom = nom_model.theta_at_bit(n_phys) - theta_mids[bi];
                            let psi = th_grid + b.s_hyp * d_th_nom;
                            let pit = if chiral_wave_u8(psi) > 0 { 0.0 } else { 1.0 };
                            luma = 40.0 + 130.0 * pit + glare;
                        }
                    }
                } else if r_mm < 7.5 {
                    luma = 215.0;
                }
                let v = luma.clamp(0.0, 255.0) as u8;
                rgb[idx] = v;
                rgb[idx + 1] = v;
                rgb[idx + 2] = v;
            }
        }

        let buf = RgbImageBuf { width: w, height: h, rgb };
        let det = auto_detect_disc(&buf);
        assert!((det.cx - cx).abs() < 4.0 && (det.cy - cy).abs() < 4.0);
        assert!((det.semi_a - semi_a).abs() < 5.0);

        let rep = analyze_calibration_photo(&buf, Some(det), &settings)
            .expect("1-click multihyp photo analysis should succeed");
        assert!(rep.mirrored);
        assert!((rep.calibration.inner_radius_mm - true_r_in).abs() < 0.15);
        assert!((rep.calibration.outer_radius_mm - true_r_out).abs() < 0.15);
    }

    #[test]
    fn test_fine_20_band_refinement_locks_sub_degree_accuracy() {
        let presets = builtin_presets();
        let mut settings = RenderSettings::from_preset(&presets[0]);
        settings.inner_radius_mm = 24.0;
        settings.outer_radius_mm = 58.0;
        settings.total_sectors = 2_295_104;
        settings.calibration_mode = true;
        settings.calibration_pattern = CalibrationPatternMode::MultiZoneSpokes;

        let true_r_in = 23.985_f64;
        let true_r_out = 58.025_f64;
        let nom_model = SpiralModel::from_radii(
            settings.inner_radius_mm,
            settings.outer_radius_mm,
            settings.total_sectors,
            settings.channel_bit_length_nm,
        );
        let true_model = SpiralModel::from_radii(
            true_r_in,
            true_r_out,
            settings.total_sectors,
            settings.channel_bit_length_nm,
        );
        let bands = build_band_layout(CalibrationPatternMode::MultiZoneSpokes, settings.total_sectors);
        let total_bits = (settings.total_sectors as f64) * DVD_SECTOR_BITS;
        let margin_in = 0.025 * total_bits;
        let margin_out = 0.975 * total_bits;
        let step_n = (margin_out - margin_in) / (bands.len() as f64);

        let w = 1024usize;
        let h = 1024usize;
        let cx = 512.0_f64;
        let cy = 512.0_f64;
        let semi_a = 430.0_f64;
        let semi_b = 430.0_f64;
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let lx = ((x as f64) - cx) / semi_a;
                let ly = ((y as f64) - cy) / semi_b;
                let r_norm = lx.hypot(ly);
                let idx = (y * w + x) * 3;
                if r_norm > 1.0 {
                    rgb[idx] = 220;
                    rgb[idx + 1] = 220;
                    rgb[idx + 2] = 220;
                    continue;
                }
                let r_mm = r_norm * DISC_PHYSICAL_RADIUS_MM;
                let phys_th = ly.atan2(lx);
                let mut luma = 50.0_f64;
                if r_mm >= true_r_in && r_mm <= true_r_out {
                    let n_phys = true_model.bit_at_radius_mm(r_mm);
                    let th_grid = phys_th - (true_model.theta_at_bit(n_phys) - nom_model.theta_at_bit(n_phys));
                    if n_phys >= margin_in && n_phys < margin_out {
                        let bi = (((n_phys - margin_in) / step_n).floor() as usize).min(bands.len() - 1);
                        let b = &bands[bi];
                        if n_phys >= b.n_pat_start && n_phys <= b.n_pat_end {
                            luma = if chiral_wave_u8(th_grid) > 0 { 190.0 } else { 40.0 };
                        }
                    }
                }
                let v = luma.clamp(0.0, 255.0) as u8;
                rgb[idx] = v;
                rgb[idx + 1] = v;
                rgb[idx + 2] = v;
            }
        }
        let buf = RgbImageBuf { width: w, height: h, rgb };
        let det = auto_detect_disc(&buf);
        let rep = analyze_calibration_photo(&buf, Some(det), &settings)
            .expect("Step 2 fine 20-band photo analysis should succeed");
        assert!(!rep.mirrored);
        assert!((rep.calibration.inner_radius_mm - true_r_in).abs() < 0.02);
        assert!((rep.calibration.outer_radius_mm - true_r_out).abs() < 0.02);
        assert!(rep.calibration.residual_rms_deg < 1.0);
    }
}
