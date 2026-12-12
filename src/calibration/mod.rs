pub mod scsi;
pub mod solver;
pub mod visual;

use crate::models::{CalibrationProgress, CalibrationResult};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
#[cfg(windows)]
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

pub fn detect_optical_drives() -> Vec<String> {
    scsi::platform::list_optical_drives()
}

pub fn calibration_config_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("laserdiscart_calibration.cfg")))
        .unwrap_or_else(|| PathBuf::from("laserdiscart_calibration.cfg"))
}

pub fn media_profile_path(media_id: &str) -> Option<PathBuf> {
    let clean: String = media_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' })
        .collect();
    let trimmed = clean.trim_matches('_');
    if trimmed.len() < 3 {
        return None;
    }
    Some(calibration_config_path().with_file_name(format!("cal_{trimmed}.cfg")))
}

pub fn save_calibration_to_path(path: &std::path::Path, res: &CalibrationResult) -> Result<(), String> {
    let knots_str = visual::format_phase_knots(&res.phase_corr_knots);
    let mut text = format!(
        "drive_model={}\nrpm={:.2}\nsteps_used={}\ntotal_sectors={}\ninner_radius_mm={:.6}\nouter_radius_mm={:.6}\npitch_um={:.6}\npitch_linear={:.8}\npitch_quadratic={:.8}\npitch_cubic={:.8}\nresidual_rms_deg={:.4}\n",
        res.drive_model, res.rpm, res.steps_used, res.total_sectors,
        res.inner_radius_mm, res.outer_radius_mm, res.pitch_um,
        res.pitch_linear, res.pitch_quadratic, res.pitch_cubic, res.residual_rms_deg
    );
    if !knots_str.is_empty() {
        text.push_str(&format!("phase_knots={knots_str}\n"));
    }
    std::fs::write(path, text).map_err(|e| format!("Не удалось сохранить калибровку: {e}"))
}

pub fn save_calibration_file(res: &CalibrationResult) -> Result<PathBuf, String> {
    let path = calibration_config_path();
    save_calibration_to_path(&path, res)?;
    Ok(path)
}

pub fn load_calibration_from_path(path: &std::path::Path) -> Option<CalibrationResult> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut map = std::collections::HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    let phase_corr_knots = map.get("phase_knots").map(|s| visual::parse_phase_knots(s)).unwrap_or_default();
    let res = CalibrationResult {
        drive_model: map.get("drive_model").cloned().unwrap_or_else(|| "Custom".to_string()),
        rpm: map.get("rpm").and_then(|s| s.parse().ok()).unwrap_or(0.0),
        steps_used: map.get("steps_used").and_then(|s| s.parse().ok()).unwrap_or(0),
        total_sectors: map.get("total_sectors").and_then(|s| s.parse().ok()).unwrap_or(0),
        inner_radius_mm: map.get("inner_radius_mm")?.parse().ok()?,
        outer_radius_mm: map.get("outer_radius_mm")?.parse().ok()?,
        pitch_um: map.get("pitch_um").and_then(|s| s.parse().ok()).unwrap_or(0.74),
        pitch_linear: map.get("pitch_linear").and_then(|s| s.parse().ok()).unwrap_or(0.0),
        pitch_quadratic: map.get("pitch_quadratic").and_then(|s| s.parse().ok()).unwrap_or(0.0),
        pitch_cubic: map.get("pitch_cubic").and_then(|s| s.parse().ok()).unwrap_or(0.0),
        residual_rms_deg: map.get("residual_rms_deg").and_then(|s| s.parse().ok()).unwrap_or(0.0),
        phase_corr_knots,
    };
    if !(15.0..=50.0).contains(&res.inner_radius_mm)
        || !(35.0..=59.5).contains(&res.outer_radius_mm)
        || res.residual_rms_deg > 45.0
    {
        return None;
    }
    Some(res)
}

pub fn load_saved_calibration() -> Option<CalibrationResult> {
    load_calibration_from_path(&calibration_config_path())
}

#[cfg(windows)]
fn set_stage(p: &Arc<Mutex<CalibrationProgress>>, frac: f32, msg: impl Into<String>) {
    if let Ok(mut g) = p.lock() {
        g.fraction = frac.clamp(0.0, 1.0);
        g.stage = msg.into();
    }
}

#[cfg(not(windows))]
pub fn run_auto_calibration(
    _drive_letter: &str,
    _fallback_sectors: usize,
    _progress: &Arc<Mutex<CalibrationProgress>>,
    _cancel: &Arc<AtomicBool>,
) -> Result<CalibrationResult, String> {
    Err("Автокалибровка по SCSI-таймингу привода доступна только в Windows.".to_string())
}

#[cfg(windows)]
pub fn run_auto_calibration(
    drive_letter: &str,
    fallback_sectors: usize,
    progress: &Arc<Mutex<CalibrationProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<CalibrationResult, String> {
    use crate::geometry::SpiralGeometry;
    use crate::models::{builtin_presets, DiscMediaType, RenderSettings};
    use scsi::platform::{HighPriorityGuard, OpticalDrive};
    use solver::{
        disambiguate_period_harmonic, eliminate_dual_rpm_latency, estimate_and_remove_latency_slope, extract_burst_phase,
        extract_validated_phase_spline, fit_local_station_sectors_per_rev, percentile,
        predict_next_safe_lba, solve_full_poly_lm, solve_full_poly_lm_warm,
        solve_local_frequency_profile, solve_stage1_coherence, unwrap_and_fit_uv,
        LocalStationFreq, PhaseObs, NOMINAL_B_MM, NOMINAL_B_NM, SEC_MM_NOM,
    };
    use std::time::Instant;

    let _prio_guard = HighPriorityGuard::enter();
    let t_epoch = Instant::now();
    let mut diag_log = String::with_capacity(6144);

    set_stage(progress, 0.02, format!("Открытие привода {drive_letter}..."));
    let mut drv = OpticalDrive::open(drive_letter)?;
    let model = drv.inquiry_model();
    let phys_info = drv.read_dvd_physical_info();
    let phys_sectors = phys_info
        .as_ref()
        .map(|p| p.data_end_psn.saturating_sub(p.data_start_psn).saturating_add(1) as usize)
        .unwrap_or(0);
    let raw_media_id = phys_info
        .as_ref()
        .map(|p| p.media_id.clone())
        .unwrap_or_default();
    let media_tag = if raw_media_id.is_empty() {
        String::new()
    } else {
        format!(" • {raw_media_id}")
    };
    let total_sectors = match drv.read_capacity() {
        Ok(c) if c > 200_000 => c,
        _ => if phys_sectors > 200_000 { phys_sectors } else { fallback_sectors.max(2_295_104) },
    };
    diag_log.push_str(&format!("LaserDiscArt v7.0 Auto-Calibration\nDrive: {model}{media_tag}\nTotal sectors: {total_sectors}\n"));

    drv.set_streaming_cav(0, total_sectors as u32);
    drv.set_cd_speed(0xFFFF);

    set_stage(progress, 0.04, "Поиск записанной области на диске...");
    let mut max_readable = 0usize;
    for pct in [99usize, 97, 94, 90, 85, 78, 70, 62, 54, 46, 38, 30, 22, 15] {
        let probe = (((total_sectors * pct) / 100) / 16) * 16;
        if probe >= 160_000 && drv.read12_fua(probe, 1).is_ok() {
            max_readable = probe;
            break;
        }
    }
    if max_readable < 160_000 {
        return Err("На диске недостаточно записанных данных для калибровки. Запишите любой образ (минимум 15% охвата) в ImgBurn и повторите.".to_string());
    }

    let align16 = |lba: usize| -> usize {
        ((lba / 16) * 16).clamp(32, max_readable.saturating_sub(32))
    };
    let evictor_for = |a: usize, b: usize| -> usize {
        if a >= 4160 && a.abs_diff(b) < 2048 {
            return align16(a - 4096);
        }
        if a >= 4160 && (a - 4096).abs_diff(b) >= 2048 {
            return align16(a - 4096);
        }
        let hi = a.max(b).saturating_add(4096);
        if hi < max_readable.saturating_sub(32) {
            return align16(hi);
        }
        align16(a.min(b).saturating_sub(4096))
    };

    let n_start = align16(48_000);
    let n_end = align16(max_readable.saturating_sub(16_000));
    if n_end <= n_start + 80_000 {
        return Err("Недостаточный диапазон записанных секторов на диске.".to_string());
    }
    if drv.read12_fua(n_start, 1).is_err() {
        return Err("Не удалось прочитать опорный сектор LBA 48000. Убедитесь, что диск записан и читается.".to_string());
    }

    set_stage(progress, 0.06, "Проверка кэша привода (FUA) и границы ECC-блока...");
    let mut fua_honored = true;
    if let (Ok(_), Ok(t0), Ok(t1), Ok(t2)) = (
        drv.read12_fua(n_start, 1),
        drv.read12_fua(n_start, 1),
        drv.read12_fua(n_start, 1),
        drv.read12_fua(n_start, 1),
    ) {
        let dt_min = t1
            .duration_since(t0)
            .as_secs_f64()
            .min(t2.duration_since(t1).as_secs_f64());
        fua_honored = dt_min >= 0.0035;
    }
    diag_log.push_str(&format!("FUA honored: {fua_honored}\nReadable range: {n_start}..{n_end}\n"));

    let read_sec = |drv: &mut OpticalDrive, lba: usize| -> Result<f64, String> {
        let inst = drv.read12_fua(lba, 1)?;
        Ok(inst.duration_since(t_epoch).as_secs_f64())
    };

    let measure_true_period = |drv: &mut OpticalDrive,
                               z_lba: usize,
                               fua_ok: &mut bool,
                               cancel: &Arc<AtomicBool>|
     -> Result<(f64, f64), String> {
        let z = align16(z_lba);
        let evict = evictor_for(z, z + 80);

        let mut prev_med = 0.0_f64;
        for attempt in 0..5 {
            if cancel.load(Ordering::Relaxed) {
                return Err("Калибровка отменена.".to_string());
            }
            let mut ts = Vec::with_capacity(7);
            for _ in 0..7 {
                if !*fua_ok {
                    let _ = read_sec(drv, evict);
                }
                ts.push(read_sec(drv, z)?);
            }
            let dts: Vec<f64> = ts.windows(2).map(|w| w[1] - w[0]).collect();
            let med = percentile(&dts, 50.0);
            if med < 0.0035 {
                *fua_ok = false;
                continue;
            }
            if attempt > 0 && (med - prev_med).abs() / med < 0.003 {
                break;
            }
            prev_med = med;
        }

        let mut ts = Vec::with_capacity(20);
        for _ in 0..20 {
            if cancel.load(Ordering::Relaxed) {
                return Err("Калибровка отменена.".to_string());
            }
            if !*fua_ok {
                let _ = read_sec(drv, evict);
            }
            ts.push(read_sec(drv, z)?);
        }
        let dts: Vec<f64> = ts.windows(2).map(|w| w[1] - w[0]).collect();
        let q25 = percentile(&dts, 25.0);
        if q25 < 0.0035 {
            return Err("Привод возвращает данные из кэша даже при сбросе буфера.".to_string());
        }
        let near: Vec<f64> = dts
            .iter()
            .copied()
            .filter(|&d| (d - q25).abs() <= 0.12 * q25)
            .collect();
        let t_base = if near.len() >= 3 {
            percentile(&near, 50.0)
        } else {
            q25
        };
        let t_wall = *ts.last().unwrap_or(&0.0);

        let mut small_k_dts = Vec::with_capacity(3);
        for &k in &[16usize, 48, 80] {
            let b = z + k;
            if b >= max_readable.saturating_sub(32) {
                continue;
            }
            let mut pairs = Vec::with_capacity(6);
            for _ in 0..6 {
                if !*fua_ok {
                    let _ = read_sec(drv, evict);
                }
                let Ok(ta) = read_sec(drv, z) else { continue; };
                if !*fua_ok {
                    let _ = read_sec(drv, evict);
                }
                let Ok(tb) = read_sec(drv, b) else { continue; };
                if tb > ta {
                    pairs.push(tb - ta);
                }
            }
            if pairs.len() >= 4 {
                small_k_dts.push((k, pairs));
            }
        }

        let t_true = disambiguate_period_harmonic(&ts, t_base, z, &small_k_dts);
        Ok((t_true, t_wall))
    };

    let speed_candidates: [(u16, &str); 6] = [
        (0xFFFF, "MAX"),
        (16620, "12x"),
        (11080, "8x"),
        (8310, "6x"),
        (5540, "4x"),
        (3324, "2.4x"),
    ];
    let scan_lbas = [
        n_start,
        align16(n_start + (n_end - n_start) / 2),
        n_end,
    ];
    let mut best_speed = 0xFFFFu16;
    let mut best_speed_lbl = "MAX";
    let mut best_flatness = f64::INFINITY;
    let mut best_med_period = 0.016_f64;
    let mut cav_speed_profiles: Vec<(u16, &str, f64, f64)> = Vec::new();

    for (si, &(spd, lbl)) in speed_candidates.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("Калибровка отменена.".to_string());
        }
        set_stage(
            progress,
            0.06 + 0.08 * (si as f32 / speed_candidates.len() as f32),
            format!("Автоподбор CAV-скоростей ({}/{}: {lbl})...", si + 1, speed_candidates.len()),
        );
        drv.set_streaming_cav(if spd == 0xFFFF { 0 } else { spd as u32 }, total_sectors as u32);
        drv.set_cd_speed(spd);
        let mut ps = Vec::with_capacity(3);
        for &lba in &scan_lbas {
            if let Ok((p, _)) = measure_true_period(&mut drv, lba, &mut fua_honored, cancel) {
                ps.push(p);
            }
        }
        if ps.len() == 3 {
            let med = percentile(&ps, 50.0);
            let flat = ps.iter().map(|&p| (p - med).abs() / med).fold(0.0_f64, f64::max);
            diag_log.push_str(&format!(
                "Speed {lbl} ({spd} KB/s): T=[{:.5}, {:.5}, {:.5}]s ({:.0} RPM), flatness={:.4}%\n",
                ps[0], ps[1], ps[2], 60.0 / med, flat * 100.0
            ));
            if flat < 0.0045 {
                cav_speed_profiles.push((spd, lbl, med, flat));
            }
            if flat < best_flatness {
                best_flatness = flat;
                best_speed = spd;
                best_speed_lbl = lbl;
                best_med_period = med;
            }
        }
    }

    let alt_cav_speed: Option<(u16, &str, f64)> = cav_speed_profiles
        .iter()
        .filter(|&&(spd, _, med, _)| {
            spd != best_speed && (med - best_med_period).abs() / med.max(best_med_period) >= 0.14
        })
        .min_by(|a, b| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
        .map(|&(spd, lbl, med, _)| (spd, lbl, med));

    drv.set_streaming_cav(if best_speed == 0xFFFF { 0 } else { best_speed as u32 }, total_sectors as u32);
    drv.set_cd_speed(best_speed);
    diag_log.push_str(&format!(
        "Selected speed: {best_speed_lbl} ({best_speed} KB/s), flatness={:.4}%, alt_dual_rpm={:?}\n",
        best_flatness * 100.0,
        alt_cav_speed.map(|x| x.1)
    ));

    let measure_phase_burst_once = |drv: &mut OpticalDrive,
                                    a_lba: usize,
                                    b_lba: usize,
                                    period_s: f64,
                                    cycles: usize,
                                    fua_ok: bool|
     -> Option<(f64, f64, f64)> {
        let a = align16(a_lba);
        let b = align16(b_lba);
        let need_evict = !fua_ok && a.abs_diff(b) < 3072;
        let evict = if need_evict { evictor_for(a, b) } else { 0 };

        for _ in 0..2 {
            let _ = read_sec(drv, a);
            let _ = read_sec(drv, b);
        }

        let mut ta = Vec::with_capacity(cycles + 1);
        let mut tb = Vec::with_capacity(cycles);
        for _ in 0..cycles {
            if need_evict {
                let _ = read_sec(drv, evict);
            }
            let t_a = read_sec(drv, a).ok()?;
            ta.push(t_a);
            if need_evict {
                let _ = read_sec(drv, evict);
            }
            let t_b = read_sec(drv, b).ok()?;
            tb.push(t_b);
        }
        if need_evict {
            let _ = read_sec(drv, evict);
        }
        let t_a_last = read_sec(drv, a).ok()?;
        ta.push(t_a_last);

        extract_burst_phase(&ta, &tb, period_s)
    };

    let measure_phase_burst = |drv: &mut OpticalDrive,
                               a_lba: usize,
                               b_lba: usize,
                               period_s: f64,
                               cycles: usize,
                               fua_ok: bool|
     -> Option<(f64, f64, f64)> {
        let r1 = measure_phase_burst_once(drv, a_lba, b_lba, period_s, cycles, fua_ok);
        match r1 {
            Some(v1) if v1.1 <= 0.025 => Some(v1),
            Some(v1) => {
                if let Some(v2) = measure_phase_burst_once(drv, a_lba, b_lba, period_s, cycles, fua_ok) {
                    if v2.1 < v1.1 { Some(v2) } else { Some(v1) }
                } else {
                    Some(v1)
                }
            }
            None => measure_phase_burst_once(drv, a_lba, b_lba, period_s, cycles, fua_ok),
        }
    };

    let probe_fracs = [0.0_f64, 0.25, 0.50, 0.75, 1.0];
    let probe_lbas: Vec<usize> = probe_fracs
        .iter()
        .map(|&f| align16(n_start + (((n_end - n_start) as f64) * f) as usize))
        .collect();
    let mut probe_pts: Vec<(usize, f64, f64)> = Vec::with_capacity(5);

    for (idx, &lba) in probe_lbas.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("Калибровка отменена.".to_string());
        }
        set_stage(
            progress,
            0.14 + 0.06 * (idx as f32 / 5.0),
            format!("Анализ профиля шпинделя ({}/5, LBA {})...", idx + 1, lba),
        );
        if let Ok((p, tw)) = measure_true_period(&mut drv, lba, &mut fua_honored, cancel) {
            probe_pts.push((lba, p, tw));
        }
    }
    if probe_pts.len() < 2 {
        return Err("Не удалось стабильно измерить период вращения шпинделя.".to_string());
    }

    let res_end = measure_true_period(&mut drv, probe_lbas[0], &mut fua_honored, cancel).ok();
    let t0_wall = probe_pts[0].2;
    let drift_per_sec = match res_end {
        Some((p_end, tw_end)) if probe_pts[0].0 == probe_lbas[0] && (tw_end - t0_wall) > 0.1 => {
            (p_end - probe_pts[0].1) / (tw_end - t0_wall)
        }
        _ => 0.0,
    };

    let corr_periods: Vec<(usize, f64, f64)> = probe_pts
        .iter()
        .map(|&(lba, p, tw)| (lba, p - drift_per_sec * (tw - t0_wall), p))
        .collect();
    let cp_vals: Vec<f64> = corr_periods.iter().map(|x| x.1).collect();
    let cp_med = percentile(&cp_vals, 50.0);
    let cav_agree_cnt = cp_vals
        .iter()
        .filter(|&&p| (p - cp_med).abs() / cp_med < 0.0035)
        .count();
    let is_full_cav = cav_agree_cnt + 1 >= cp_vals.len() && cp_vals.len() >= 3;

    let mut cav_spans: Vec<(usize, usize, f64)> = Vec::new();
    let mut ci = 0usize;
    while ci < corr_periods.len() {
        let mut cj = ci;
        while cj + 1 < corr_periods.len()
            && (corr_periods[cj + 1].1 - corr_periods[ci].1).abs() / corr_periods[ci].1 < 0.004
        {
            cj += 1;
        }
        if cj > ci {
            cav_spans.push((corr_periods[ci].0, corr_periods[cj].0, corr_periods[cj].2));
        }
        ci = cj + 1;
    }

    let ecc_offset = 16usize;
    let mut obs: Vec<PhaseObs> = Vec::with_capacity(192);
    let mut local_stations: Vec<LocalStationFreq> = Vec::with_capacity(14);

    // Stage 1 (v7.0): 12 local differential stations across the disc (dn <= 4096, dr < 0.08 mm)
    // Zero PLL latency bias, works identically on CAV, P-CAV, Z-CLV, and CLV, immune to cycle slips.
    let local_deltas = [32usize, 96, 256, 768, 2048, 4096];
    let num_local_zones = 12usize;
    let mut zone_t_map: Vec<(usize, f64)> = Vec::new();
    let mut cur_t = res_end.map(|x| x.0).unwrap_or(cp_med);

    for zi in 0..num_local_zones {
        if cancel.load(Ordering::Relaxed) {
            return Err("Калибровка отменена.".to_string());
        }
        let frac = (zi as f64) * (0.96 / ((num_local_zones - 1) as f64));
        let z = align16(n_start + (((n_end - n_start) as f64) * frac) as usize);
        let mut p_approx = if is_full_cav {
            cur_t
        } else {
            measure_true_period(&mut drv, z, &mut fua_honored, cancel)
                .map(|x| x.0)
                .unwrap_or(cp_med)
        };
        zone_t_map.push((z, p_approx));

        let mut st_pairs: Vec<(usize, f64, f64)> = Vec::with_capacity(local_deltas.len());
        for (di, &dn) in local_deltas.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("Калибровка отменена.".to_string());
            }
            let b = align16(z + dn);
            if b >= max_readable.saturating_sub(32) {
                continue;
            }
            let prog = 0.20 + 0.34 * ((zi * local_deltas.len() + di) as f32 / (num_local_zones * local_deltas.len()) as f32);
            set_stage(
                progress,
                prog,
                format!(
                    "Этап 1/3 • Локальный профиль Ω(n) v7.0 (станция {}/{}, dN={}, {:.0} об/мин)...",
                    zi + 1,
                    num_local_zones,
                    dn,
                    60.0 / p_approx
                ),
            );
            if let Some((phi, sigma, tf)) = measure_phase_burst(&mut drv, z, b, p_approx, 14, fua_honored) {
                let actual_dn = b.saturating_sub(z);
                st_pairs.push((actual_dn, phi, sigma));
                obs.push(PhaseObs {
                    na: z + ecc_offset,
                    nb: b + ecc_offset,
                    phi,
                    sigma,
                });
                p_approx = tf;
                if is_full_cav {
                    cur_t = tf;
                }
            }
        }
        if let Some(st) = fit_local_station_sectors_per_rev(z + ecc_offset, &st_pairs) {
            diag_log.push_str(&format!(
                "Local station LBA {}: S={:.5} +/- {:.5} sec/rev\n",
                st.lba, st.sectors_per_rev, st.sigma_spr
            ));
            local_stations.push(st);
        }
    }

    set_stage(progress, 0.55, "Этап 2/3 • Бессрывный расчёт профиля S(n)...");
    let cov_frac = (max_readable as f64) / (total_sectors as f64);
    let local_poly_order = if local_stations.len() >= 10 && cov_frac >= 0.70 { 2 } else { 0 };
    let local_warm = solve_local_frequency_profile(&local_stations, total_sectors, local_poly_order);
    let (mut u, mut v) = if let Some(lp) = local_warm {
        diag_log.push_str(&format!(
            "Local profile warm-start: r_in={:.5}, r_out={:.5}, p1={:.7}, p2={:.7}\n",
            lp[0], lp[1], lp[2], lp[3]
        ));
        let u0 = lp[0] / NOMINAL_B_MM;
        let total_len = (total_sectors as f64) * SEC_MM_NOM;
        let pitch_mm = std::f64::consts::PI * (lp[1] * lp[1] - lp[0] * lp[0]) / total_len;
        (u0, pitch_mm / NOMINAL_B_MM)
    } else {
        solve_stage1_coherence(&obs)?
    };

    let (r_in, r_out, p1, p2, p3, _rms_deg, inliers, speed_mode) = if is_full_cav {
        let mut live_params = local_warm.unwrap_or_else(|| {
            let r_in_0 = u * NOMINAL_B_MM;
            let pitch_mm_0 = v * NOMINAL_B_MM;
            let total_len = (total_sectors as f64) * SEC_MM_NOM;
            let r_out_0 = (r_in_0 * r_in_0 + (pitch_mm_0 * total_len) / std::f64::consts::PI).sqrt();
            [r_in_0, r_out_0, 0.0, 0.0, 0.0]
        });

        // Stage 2: Overlapping medium-baseline chain + Fisher-gated progression (zero cycle slip)
        let mut dn = 6144usize;
        let mut step_k = 0usize;
        while n_start + dn < n_end {
            if cancel.load(Ordering::Relaxed) {
                return Err("Калибровка отменена.".to_string());
            }
            let b = align16(n_start + dn);
            set_stage(
                progress,
                0.56 + 0.14 * ((step_k as f32) / 12.0).min(1.0),
                format!("Этап 2/3 • Прогрессивный захват фазы RTK (dN={dn})..."),
            );
            if let Some((phi, sigma, tf)) = measure_phase_burst(&mut drv, n_start, b, cur_t, 18, fua_honored) {
                cur_t = tf;
                obs.push(PhaseObs {
                    na: n_start + ecc_offset,
                    nb: b + ecc_offset,
                    phi,
                    sigma,
                });
                let live_order = if dn < 120_000 { 0 } else if dn < 400_000 { 1 } else if dn < 850_000 { 2 } else { 3 };
                let (ri, ro, c1, c2, c3, _, _) = solve_full_poly_lm_warm(&obs, total_sectors, live_params, live_order);
                live_params = [ri, ro, c1, c2, c3];
            }
            let next_order = if dn < 120_000 { 0 } else if dn < 400_000 { 1 } else if dn < 850_000 { 2 } else { 3 };
            let next_b = predict_next_safe_lba(&obs, total_sectors, &live_params, next_order, n_start, b, n_end);
            dn = next_b.saturating_sub(n_start).max(dn + 2048);
            step_k += 1;
        }

        // Stage 3: Overlapping chain anchors (medium-range pairs avoid full-stroke PLL jump!)
        let chain_n = 16usize;
        let chain_lbas: Vec<usize> = (0..=chain_n)
            .map(|i| align16(n_start + (((n_end - n_start) as f64) * (i as f64 / chain_n as f64)) as usize))
            .collect();
        let mut speed1_anchors: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
        for i in 0..chain_n {
            if cancel.load(Ordering::Relaxed) {
                return Err("Калибровка отменена.".to_string());
            }
            let a = chain_lbas[i];
            let b = chain_lbas[i + 1];
            set_stage(
                progress,
                0.70 + 0.14 * (i as f32 / chain_n as f32),
                format!("Этап 3/3 • Цепочка средних баз ({}/{}, LBA {}→{})...", i + 1, chain_n, a, b),
            );
            if let Some((phi, sigma, tf)) = measure_phase_burst(&mut drv, a, b, cur_t, 20, fua_honored) {
                cur_t = tf;
                obs.push(PhaseObs { na: a + ecc_offset, nb: b + ecc_offset, phi, sigma });
                if i % 3 == 0 {
                    speed1_anchors.push((a, b, phi, sigma, tf));
                }
            }
        }

        // Optional Dual-RPM Latency Elimination pass if a second stable CAV speed exists
        let mut dual_rpm_used = false;
        if let Some((spd2, lbl2, mut t2_cur)) = alt_cav_speed {
            set_stage(progress, 0.86, format!("Этап 3/3 • Dual-RPM компенсация задержки ({lbl2})..."));
            drv.set_streaming_cav(if spd2 == 0xFFFF { 0 } else { spd2 as u32 }, total_sectors as u32);
            drv.set_cd_speed(spd2);
            let mut dual_obs: Vec<PhaseObs> = Vec::new();
            let mut dual_anchors: Vec<(usize, usize, f64, f64)> = Vec::new();
            for &(a, b, phi1, sig1, t1) in &speed1_anchors {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Калибровка отменена.".to_string());
                }
                if let Some((phi2, sig2, tf2)) = measure_phase_burst(&mut drv, a, b, t2_cur, 18, fua_honored) {
                    t2_cur = tf2;
                    if let Some((phi_g, sig_g, dl_ms)) = eliminate_dual_rpm_latency(phi1, sig1, t1, phi2, sig2, tf2) {
                        diag_log.push_str(&format!(
                            "Dual-RPM LBA {a}->{b}: dL={dl_ms:+.3} ms, sig_geom={:.2} deg\n",
                            sig_g.to_degrees()
                        ));
                        dual_anchors.push((a + ecc_offset, b + ecc_offset, dl_ms, sig_g));
                        dual_obs.push(PhaseObs {
                            na: a + ecc_offset,
                            nb: b + ecc_offset,
                            phi: phi_g,
                            sigma: sig_g,
                        });
                    }
                }
            }
            if dual_anchors.len() >= 2 {
                if let Some(slope_ms_mm) = estimate_and_remove_latency_slope(&mut obs, &dual_anchors, cur_t) {
                    diag_log.push_str(&format!(
                        "Dual-RPM latency slope removed from all {} obs: {slope_ms_mm:+.4} ms/mm\n",
                        obs.len()
                    ));
                }
                obs.extend(dual_obs);
                dual_rpm_used = true;
            }
            drv.set_streaming_cav(if best_speed == 0xFFFF { 0 } else { best_speed as u32 }, total_sectors as u32);
            drv.set_cd_speed(best_speed);
        }

        set_stage(progress, 0.94, "Точная оптимизация Levenberg-Marquardt (r_in, r_out, p1..p3)...");
        let poly_order = if cov_frac >= 0.75 {
            3
        } else if cov_frac >= 0.45 {
            2
        } else {
            0
        };
        let (ri, ro, c1, c2, c3, rms, inl) = solve_full_poly_lm_warm(&obs, total_sectors, live_params, poly_order);
        let tag = match (fua_honored, dual_rpm_used) {
            (true, true) => format!("CAV v7.0 Dual-RPM ({best_speed_lbl})"),
            (true, false) => format!("CAV v7.0 Local+Chain ({best_speed_lbl})"),
            (false, true) => format!("CAV v7.0 Dual-RPM Cache-Bypass ({best_speed_lbl})"),
            (false, false) => format!("CAV v7.0 Local+Chain Cache-Bypass ({best_speed_lbl})"),
        };
        (ri, ro, c1, c2, c3, rms, inl, tag)
    } else {
        for (si, &(s_start, s_end, t_span)) in cav_spans.iter().enumerate() {
            let span_len = s_end.saturating_sub(s_start);
            if span_len < 10_000 {
                continue;
            }
            let mut t_live = measure_true_period(&mut drv, s_start, &mut fua_honored, cancel)
                .map(|x| x.0)
                .unwrap_or(t_span);
            let mut dn = 6144usize;
            while s_start + dn < s_end {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Калибровка отменена.".to_string());
                }
                let b = align16(s_start + dn);
                set_stage(
                    progress,
                    0.56 + 0.24 * ((si + 1) as f32 / cav_spans.len().max(1) as f32),
                    format!("Этап 2/3 • Захват фазы CAV-сегмента (dN={dn})..."),
                );
                if let Some((phi, sigma, tf)) = measure_phase_burst(&mut drv, s_start, b, t_live, 18, fua_honored) {
                    t_live = tf;
                    obs.push(PhaseObs {
                        na: s_start + ecc_offset,
                        nb: b + ecc_offset,
                        phi,
                        sigma,
                    });
                    let (nu, nv) = unwrap_and_fit_uv(&obs, u, v);
                    u = nu;
                    v = nv;
                }
                let next_dn = (((dn as f64) * 1.6) as usize / 16) * 16;
                dn = next_dn.max(dn + 2048);
            }
        }

        set_stage(progress, 0.92, "Точная оптимизация Levenberg-Marquardt по локальным станциям...");
        let long_cnt = obs
            .iter()
            .filter(|o| o.nb.saturating_sub(o.na) >= 24_000)
            .count();
        let poly_order = if long_cnt >= 6 {
            if cov_frac >= 0.75 { 3 } else { 2 }
        } else if local_stations.len() >= 10 {
            2
        } else {
            0
        };
        let (ri, ro, c1, c2, c3, rms, inl) = if let Some(lp) = local_warm {
            solve_full_poly_lm_warm(&obs, total_sectors, lp, poly_order)
        } else {
            solve_full_poly_lm(&obs, total_sectors, u, v, poly_order)
        };
        let tag = if !cav_spans.is_empty() {
            format!("P-CAV/Z-CLV v7.0 Local-Ω ({best_speed_lbl})")
        } else {
            format!("CLV v7.0 Local-Ω ({best_speed_lbl})")
        };
        (ri, ro, c1, c2, c3, rms, inl, tag)
    };

    let (phase_corr_knots, final_rms_deg, loocv_rms_deg) =
        extract_validated_phase_spline(&obs, total_sectors, &[r_in, r_out, p1, p2, p3]);
    let rms_deg = final_rms_deg;

    let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
    s.inner_radius_mm = r_in;
    s.outer_radius_mm = r_out;
    s.total_sectors = total_sectors;
    s.channel_bit_length_nm = NOMINAL_B_NM;
    s.pitch_linear = p1;
    s.pitch_quadratic = p2;
    s.pitch_cubic = p3;
    s.phase_corr_knots = phase_corr_knots.clone();
    let geo = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
    let pitch_um = geo.avg_pitch_um();
    let avg_rpm = if cp_med > 0.0 { 60.0 / cp_med } else { 0.0 };

    diag_log.push_str(&format!(
        "Mode: {speed_mode}\nResult: r_in={r_in:.6} mm, r_out={r_out:.6} mm, pitch={pitch_um:.6} um\np1={p1:.8}, p2={p2:.8}, p3={p3:.8}\nLocal stations: {}, Inliers: {inliers}/{}\nResidual RMS: {rms_deg:.4} deg (LOOCV: {loocv_rms_deg:.4} deg, spline knots: {})\n",
        local_stations.len(), obs.len(), phase_corr_knots.len()
    ));
    let report_path = calibration_config_path().with_file_name("laserdiscart_calibration_report.txt");
    let _ = std::fs::write(&report_path, &diag_log);

    if !(21.5..=26.5).contains(&r_in) || !(50.0..=59.5).contains(&r_out) || rms_deg > 25.0 || inliers < 10 {
        return Err(format!(
            "Калибровка дала физически некорректный результат (r_in={r_in:.3} мм, r_out={r_out:.3} мм, RMS={rms_deg:.1}°, точек={inliers}). Повторите калибровку."
        ));
    }

    let cal_res = CalibrationResult {
        drive_model: format!("{model}{media_tag} [{speed_mode}]"),
        rpm: avg_rpm,
        steps_used: inliers,
        total_sectors,
        inner_radius_mm: r_in,
        outer_radius_mm: r_out,
        pitch_um,
        pitch_linear: p1,
        pitch_quadratic: p2,
        pitch_cubic: p3,
        residual_rms_deg: rms_deg,
        phase_corr_knots,
    };
    if let Some(mp) = media_profile_path(&raw_media_id) {
        let _ = save_calibration_to_path(&mp, &cal_res);
    }

    set_stage(progress, 1.0, "Калибровка v7.0 успешно завершена!");
    Ok(cal_res)
}
