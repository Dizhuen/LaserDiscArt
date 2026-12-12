use crate::geometry::SpiralGeometry;
use crate::models::{builtin_presets, DiscMediaType, RenderSettings};

pub const NOMINAL_B_NM: f64 = 133.33;
pub const NOMINAL_B_MM: f64 = NOMINAL_B_NM * 1e-6;
pub const M_BITS: f64 = crate::models::DVD_CHANNEL_BITS_PER_SECTOR as f64; // 38_688 channel bits per DVD sector (26 sync frames * 1488)

pub fn theta_uv(n: f64, u: f64, v: f64) -> f64 {
    let inner = (u * u + (v / std::f64::consts::PI) * M_BITS * n).max(1e-9);
    (2.0 * std::f64::consts::PI / v) * (inner.sqrt() - u)
}

pub fn wrap_pi(a: f64) -> f64 {
    let mut x = (a + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI) - std::f64::consts::PI;
    if x < -std::f64::consts::PI {
        x += 2.0 * std::f64::consts::PI;
    }
    x
}

pub fn fit_uv_pairs(
    pairs: &[(usize, usize, f64)],
    u_init: f64,
    v_init: f64,
    weights: Option<&[f64]>,
) -> (f64, f64) {
    let (u0, v0) = (24.0 / NOMINAL_B_MM, 0.00074 / NOMINAL_B_MM);
    let (mut u, mut v) = (u_init, v_init);
    let (eps_u, eps_v) = (1.0, 1e-4);

    let min_a = pairs.iter().map(|&(a, _, _)| a).min().unwrap_or(0);
    let max_b = pairs.iter().map(|&(_, b, _)| b).max().unwrap_or(0);
    let span = max_b.saturating_sub(min_a);

    let w_u = if pairs.len() >= 6 { 1e-10 } else { 1e-8 };
    let w_v = if span < 120_000 || pairs.len() < 10 {
        100.0
    } else if span < 400_000 {
        1.0
    } else {
        1e-4
    };

    for _ in 0..20 {
        let mut h00 = w_u;
        let mut h01 = 0.0;
        let mut h11 = w_v;
        let mut g0 = -w_u * (u - u0);
        let mut g1 = -w_v * (v - v0);

        for (idx, &(na, nb, yi)) in pairs.iter().enumerate() {
            let wi = weights.and_then(|w| w.get(idx).copied()).unwrap_or(1.0);
            if wi <= 0.0 {
                continue;
            }
            let fa = (na + 1) as f64;
            let fb = (nb + 1) as f64;
            let f = theta_uv(fb, u, v) - theta_uv(fa, u, v);
            let r = yi - f;
            let ju = ((theta_uv(fb, u + eps_u, v) - theta_uv(fa, u + eps_u, v)) - f) / eps_u;
            let jv = ((theta_uv(fb, u, v + eps_v) - theta_uv(fa, u, v + eps_v)) - f) / eps_v;
            h00 += wi * ju * ju;
            h01 += wi * ju * jv;
            h11 += wi * jv * jv;
            g0 += wi * ju * r;
            g1 += wi * jv * r;
        }
        let det = h00 * h11 - h01 * h01;
        if det.abs() < 1e-18 {
            break;
        }
        let du = (h11 * g0 - h01 * g1) / det;
        let dv = (h00 * g1 - h01 * g0) / det;
        u = (u + du.clamp(-2500.0, 2500.0)).clamp(21.5 / NOMINAL_B_MM, 26.5 / NOMINAL_B_MM);
        v = (v + dv.clamp(-0.25, 0.25)).clamp(0.00066 / NOMINAL_B_MM, 0.00084 / NOMINAL_B_MM);
        if du.abs() < 1e-5 && dv.abs() < 1e-8 {
            break;
        }
    }
    (u, v)
}

pub fn fit_uv_irls(pairs: &[(usize, usize, f64)], u_init: f64, v_init: f64) -> (f64, f64, usize) {
    let (mut u, mut v) = fit_uv_pairs(pairs, u_init, v_init, None);
    let mut inliers = pairs.len();
    for _ in 0..4 {
        let mut weights = Vec::with_capacity(pairs.len());
        let mut active = 0usize;
        for &(na, nb, yi) in pairs {
            let f = theta_uv((nb + 1) as f64, u, v) - theta_uv((na + 1) as f64, u, v);
            let res_deg = (yi - f).abs().to_degrees();
            let w = if res_deg > 35.0 {
                0.0
            } else if res_deg <= 6.0 {
                1.0
            } else {
                6.0 / res_deg
            };
            if w > 0.0 {
                active += 1;
            }
            weights.push(w);
        }
        if active < 6 {
            break;
        }
        inliers = active;
        let (nu, nv) = fit_uv_pairs(pairs, u, v, Some(&weights));
        u = nu;
        v = nv;
    }
    (u, v, inliers)
}

pub fn solve_local_zone_observations(
    raw_obs: &[(usize, usize, f64)],
) -> Result<(f64, f64, Vec<(usize, usize, f64)>, usize), String> {
    if raw_obs.len() < 6 {
        return Err(format!(
            "Слишком мало устойчивых измерений ({}). Проверьте читаемость диска в приводе.",
            raw_obs.len()
        ));
    }

    let mut sorted = raw_obs.to_vec();
    sorted.sort_by_key(|&(a, b, _)| (b.saturating_sub(a), a));

    let (mut u, mut v) = (24.0 / NOMINAL_B_MM, 0.00074 / NOMINAL_B_MM);
    let mut pairs: Vec<(usize, usize, f64)> = Vec::with_capacity(sorted.len());

    for (na, nb, meas_phi) in sorted {
        let pred = theta_uv((nb + 1) as f64, u, v) - theta_uv((na + 1) as f64, u, v);
        let diff = wrap_pi(meas_phi - pred);
        if pairs.len() >= 12 && diff.abs().to_degrees() > 75.0 {
            continue;
        }
        pairs.push((na, nb, pred + diff));
        let (nu, nv) = fit_uv_pairs(&pairs, u, v, None);
        u = nu;
        v = nv;
    }

    if pairs.len() < 6 {
        return Err(format!(
            "После фильтрации осталось недостаточно согласованных измерений ({}).",
            pairs.len()
        ));
    }

    let (u_final, v_final, inliers) = fit_uv_irls(&pairs, u, v);
    let inlier_pairs: Vec<(usize, usize, f64)> = pairs
        .into_iter()
        .filter(|&(na, nb, yi)| {
            let f = theta_uv((nb + 1) as f64, u_final, v_final) - theta_uv((na + 1) as f64, u_final, v_final);
            (yi - f).abs().to_degrees() <= 35.0
        })
        .collect();

    Ok((u_final, v_final, inlier_pairs, inliers))
}

pub fn refine_pitch_drift(
    pairs: &[(usize, usize, f64)],
    total_sectors: usize,
    r_in: f64,
    r_out: f64,
    allow_poly: bool,
) -> (f64, f64, f64, f64, f64) {
    let eval_rms = |rin: f64, rout: f64, p1: f64, p2: f64| -> f64 {
        let mut s = RenderSettings::from_preset(&builtin_presets()[0]);
        s.inner_radius_mm = rin;
        s.outer_radius_mm = rout;
        s.total_sectors = total_sectors;
        s.channel_bit_length_nm = NOMINAL_B_NM;
        s.pitch_linear = p1;
        s.pitch_quadratic = p2;
        s.pitch_cubic = 0.0;
        let g = SpiralGeometry::new(DiscMediaType::DvdPlusR, &s);
        let sec_mm = M_BITS * NOMINAL_B_MM;
        let mut ss = 0.0;
        for &(na, nb, yi) in pairs {
            let (_, tha) = g.arc_length_to_polar((na + 1) as f64 * sec_mm);
            let (_, thb) = g.arc_length_to_polar((nb + 1) as f64 * sec_mm);
            let r = yi - (thb - tha);
            ss += r * r;
        }
        (ss / pairs.len().max(1) as f64).sqrt().to_degrees()
    };

    let base_rms = eval_rms(r_in, r_out, 0.0, 0.0);
    if !allow_poly || base_rms < 1.5 || pairs.len() < 12 {
        return (r_in, r_out, 0.0, 0.0, base_rms);
    }

    let mut best = [r_in, r_out, 0.0, 0.0];
    let mut best_rms = base_rms;
    let mut steps = [0.005, 0.005, 5e-5, 5e-5];
    for _ in 0..8 {
        let mut improved = false;
        for dim in 0..4 {
            for sign in [-1.0, 1.0] {
                let mut cand = best;
                cand[dim] += sign * steps[dim];
                if cand[2].abs() > 0.01 || cand[3].abs() > 0.01 {
                    continue;
                }
                let rms = eval_rms(cand[0], cand[1], cand[2], cand[3]);
                if rms < best_rms {
                    best = cand;
                    best_rms = rms;
                    improved = true;
                }
            }
        }
        if !improved {
            for st in &mut steps {
                *st *= 0.5;
            }
        }
    }
    (best[0], best[1], best[2], best[3], best_rms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_local_zone_solver_clean() {
        let u_true = 24.19 / NOMINAL_B_MM;
        let v_true = 0.000749 / NOMINAL_B_MM;
        let zones = [80_000usize, 300_000, 550_000, 800_000, 1_050_000, 1_300_000, 1_550_000, 1_800_000, 2_050_000];
        let deltas = [32usize, 80, 176, 368, 752, 1520, 3056, 6128];
        let mut raw = Vec::new();
        for &z in &zones {
            for &dn in &deltas {
                let n = z + dn;
                let dth = theta_uv((n + 1) as f64, u_true, v_true) - theta_uv((z + 1) as f64, u_true, v_true);
                raw.push((z, n, dth.rem_euclid(2.0 * std::f64::consts::PI)));
            }
        }
        let (u, v, _, inliers) = solve_local_zone_observations(&raw).expect("solver failed");
        assert!(inliers >= 60);
        assert!((u * NOMINAL_B_MM - 24.19).abs() < 0.001, "r_in={}", u * NOMINAL_B_MM);
        assert!((v * NOMINAL_B_MM * 1000.0 - 0.749).abs() < 0.0001, "pitch={}", v * NOMINAL_B_MM * 1000.0);
    }

    #[test]
    fn test_theta_uv_matches_spiral_geometry() {
        let presets = builtin_presets();
        let akita = &presets[0];
        let s = RenderSettings::from_preset(akita);
        let g = SpiralGeometry::new(akita.media_type, &s);
        let u = s.inner_radius_mm / NOMINAL_B_MM;
        let v = g.base_pitch_mm / NOMINAL_B_MM;
        let sec_mm = M_BITS * NOMINAL_B_MM;
        for &lba in &[80_000usize, 500_000, 1_200_000, 2_000_000] {
            let (_, th_geo) = g.arc_length_to_polar((lba as f64) * sec_mm);
            let th_sol = theta_uv(lba as f64, u, v);
            assert!((th_geo - th_sol).abs().to_degrees() < 0.25, "lba={lba}: geo={th_geo}, sol={th_sol}");
        }
        let total_len_mm = (akita.total_sectors as f64) * sec_mm;
        let r_out = (24.0f64 * 24.0 + (0.00074 * total_len_mm) / std::f64::consts::PI).sqrt();
        assert!((r_out - 58.005291).abs() < 0.002, "r_out={r_out}");
    }

    #[test]
    fn test_local_zone_solver_extreme_geometry_with_outliers() {
        let u_true = 24.85 / NOMINAL_B_MM;
        let v_true = 0.000775 / NOMINAL_B_MM;
        let zones = [80_000usize, 280_000, 480_000, 680_000, 880_000, 1_080_000, 1_280_000, 1_480_000, 1_680_000, 1_880_000, 2_080_000];
        let deltas = [32usize, 80, 176, 368, 752, 1520, 3056, 6128];
        let mut raw = Vec::new();
        let mut idx = 0usize;
        for &z in &zones {
            for &dn in &deltas {
                idx += 1;
                if idx % 7 == 0 {
                    continue;
                }
                let n = z + dn;
                let mut dth = theta_uv((n + 1) as f64, u_true, v_true) - theta_uv((z + 1) as f64, u_true, v_true);
                let jitter_deg = ((idx * 37) % 15) as f64 * 0.5 - 3.5;
                dth += jitter_deg.to_radians();
                if idx % 19 == 0 {
                    dth += 115.0f64.to_radians();
                }
                raw.push((z, n, dth.rem_euclid(2.0 * std::f64::consts::PI)));
            }
        }
        let (u, v, _, _) = solve_local_zone_observations(&raw).expect("robust solver failed");
        assert!((u * NOMINAL_B_MM - 24.85).abs() < 0.015, "r_in={}", u * NOMINAL_B_MM);
        assert!((v * NOMINAL_B_MM * 1000.0 - 0.775).abs() < 0.001, "pitch={}", v * NOMINAL_B_MM * 1000.0);
    }

    #[test]
    fn test_global_cav_pairs_compatibility() {
        let u_true = 24.19 / NOMINAL_B_MM;
        let v_true = 0.000749 / NOMINAL_B_MM;
        let n_ref = 80_000usize;
        let deltas = [48usize, 112, 240, 480, 960, 1920, 3840, 7680, 15360, 30720, 61440, 122880, 245760, 450000, 750000, 1_100_000, 1_500_000, 1_900_000, 2_100_000];
        let mut raw = Vec::new();
        for &dn in &deltas {
            let n = n_ref + dn;
            let dth = theta_uv((n + 1) as f64, u_true, v_true) - theta_uv((n_ref + 1) as f64, u_true, v_true);
            raw.push((n_ref, n, dth.rem_euclid(2.0 * std::f64::consts::PI)));
        }
        let (u, v, _, _) = solve_local_zone_observations(&raw).expect("cav solver failed");
        assert!((u * NOMINAL_B_MM - 24.19).abs() < 0.001, "r_in={}", u * NOMINAL_B_MM);
        assert!((v * NOMINAL_B_MM * 1000.0 - 0.749).abs() < 0.0001, "pitch={}", v * NOMINAL_B_MM * 1000.0);
    }

    #[test]
    fn test_theta_uv_matches_spiral_geometry() {
        let presets = builtin_presets();
        let akita = &presets[0];
        let s = RenderSettings::from_preset(akita);
        let g = SpiralGeometry::new(akita.media_type, &s);
        let u = s.inner_radius_mm / NOMINAL_B_MM;
        let v = g.base_pitch_mm / NOMINAL_B_MM;
        let sec_mm = M_BITS * NOMINAL_B_MM;
        for &lba in &[80_000usize, 500_000, 1_200_000, 2_000_000] {
            let (_, th_geo) = g.arc_length_to_polar((lba as f64) * sec_mm);
            let th_sol = theta_uv(lba as f64, u, v);
            assert!((th_geo - th_sol).abs().to_degrees() < 0.25, "lba={lba}: geo={th_geo}, sol={th_sol}");
        }
        let total_len_mm = (akita.total_sectors as f64) * sec_mm;
        let r_out = (24.0f64 * 24.0 + (0.00074 * total_len_mm) / std::f64::consts::PI).sqrt();
        assert!((r_out - 58.005291).abs() < 0.002, "r_out={r_out}");
    }
}
