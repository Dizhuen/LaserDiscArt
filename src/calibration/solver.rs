use crate::geometry::SpiralGeometry;
use crate::models::{builtin_presets, DiscMediaType, RenderSettings};

pub const NOMINAL_B_NM: f64 = 133.33;
pub const NOMINAL_B_MM: f64 = NOMINAL_B_NM * 1e-6;
pub const M_BITS: f64 = crate::models::DVD_CHANNEL_BITS_PER_SECTOR as f64; // 38_688 channel bits per DVD sector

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
        u = (u + du.clamp(-2500.0, 2500.0)).clamp(22.8 / NOMINAL_B_MM, 25.2 / NOMINAL_B_MM);
        v = (v + dv.clamp(-0.25, 0.25)).clamp(0.000705 / NOMINAL_B_MM, 0.000775 / NOMINAL_B_MM);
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

fn coherence_search_for_mult(raw_obs: &[(usize, usize, f64)], mult: f64) -> (f64, f64, f64) {
    let coarse_obs: Vec<(usize, usize, f64)> = raw_obs
        .iter()
        .copied()
        .filter(|&(a, b, _)| b.saturating_sub(a) <= 1600)
        .collect();
    let stage_a_obs = if coarse_obs.len() >= 8 { &coarse_obs[..] } else { raw_obs };

    let mut best_score = f64::NEG_INFINITY;
    let (mut best_r, mut best_p) = (24.0f64, 0.740f64);
    for ir in 0..=66 {
        let r_in = 23.0 + (ir as f64) * 0.03;
        let u = r_in / NOMINAL_B_MM;
        for ip in 0..=60 {
            let p_um = 0.710 + (ip as f64) * 0.001;
            let v = (p_um / 1000.0) / NOMINAL_B_MM;
            let mut sc = 0.0;
            for &(na, nb, phi) in stage_a_obs {
                let pred = theta_uv((nb + 1) as f64, u, v) - theta_uv((na + 1) as f64, u, v);
                sc += (mult * phi - pred).cos();
            }
            if sc > best_score {
                best_score = sc;
                best_r = r_in;
                best_p = p_um;
            }
        }
    }

    let (r0, p0) = (best_r, best_p);
    best_score = f64::NEG_INFINITY;
    for ir in -25..=25 {
        let r_in = (r0 + (ir as f64) * 0.0025).clamp(22.8, 25.2);
        let u = r_in / NOMINAL_B_MM;
        for ip in -25..=25 {
            let p_um = (p0 + (ip as f64) * 0.00012).clamp(0.705, 0.775);
            let v = (p_um / 1000.0) / NOMINAL_B_MM;
            let mut sc = 0.0;
            for &(na, nb, phi) in raw_obs {
                let pred = theta_uv((nb + 1) as f64, u, v) - theta_uv((na + 1) as f64, u, v);
                sc += (mult * phi - pred).cos();
            }
            if sc > best_score {
                best_score = sc;
                best_r = r_in;
                best_p = p_um;
            }
        }
    }

    let (r0, p0) = (best_r, best_p);
    best_score = f64::NEG_INFINITY;
    for ir in -15..=15 {
        let r_in = (r0 + (ir as f64) * 0.0003).clamp(22.8, 25.2);
        let u = r_in / NOMINAL_B_MM;
        for ip in -15..=15 {
            let p_um = (p0 + (ip as f64) * 0.000015).clamp(0.705, 0.775);
            let v = (p_um / 1000.0) / NOMINAL_B_MM;
            let mut sc = 0.0;
            for &(na, nb, phi) in raw_obs {
                let pred = theta_uv((nb + 1) as f64, u, v) - theta_uv((na + 1) as f64, u, v);
                sc += (mult * phi - pred).cos();
            }
            if sc > best_score {
                best_score = sc;
                best_r = r_in;
                best_p = p_um;
            }
        }
    }

    let mean_cos = best_score / (raw_obs.len().max(1) as f64);
    (best_r, best_p, mean_cos)
}

pub fn solve_local_zone_observations(
    raw_obs: &[(usize, usize, f64)],
) -> Result<(f64, f64, Vec<(usize, usize, f64)>, usize), String> {
    if raw_obs.len() < 8 {
        return Err(format!(
            "Слишком мало устойчивых измерений ({}). Проверьте читаемость диска в приводе.",
            raw_obs.len()
        ));
    }

    let (r1, p1, coh1) = coherence_search_for_mult(raw_obs, 1.0);
    let (r2, p2, coh2) = coherence_search_for_mult(raw_obs, 2.0);
    let (best_r, best_p, mult, best_coh) = if coh2 > coh1 + 0.12 {
        (r2, p2, 2.0, coh2)
    } else {
        (r1, p1, 1.0, coh1)
    };

    if best_coh < 0.25 {
        return Err(format!(
            "Фазовые измерения несогласованы (когерентность {:.2}, собрано {} точек). Повторите калибровку.",
            best_coh, raw_obs.len()
        ));
    }

    let u_peak = best_r / NOMINAL_B_MM;
    let v_peak = (best_p / 1000.0) / NOMINAL_B_MM;

    let mut pairs: Vec<(usize, usize, f64)> = Vec::with_capacity(raw_obs.len());
    for &(na, nb, phi) in raw_obs {
        let pred = theta_uv((nb + 1) as f64, u_peak, v_peak) - theta_uv((na + 1) as f64, u_peak, v_peak);
        let diff = wrap_pi(mult * phi - pred);
        if diff.abs().to_degrees() <= 45.0 {
            pairs.push((na, nb, pred + diff));
        }
    }

    if pairs.len() < 8 {
        return Err(format!(
            "После фильтрации осталось недостаточно согласованных точек ({} из {}, когерентность {:.2}).",
            pairs.len(), raw_obs.len(), best_coh
        ));
    }

    let (u_final, v_final, inliers) = fit_uv_irls(&pairs, u_peak, v_peak);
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
    fn test_local_zone_solver_extreme_geometry_with_outliers() {
        let u_true = 24.65 / NOMINAL_B_MM;
        let v_true = 0.000762 / NOMINAL_B_MM;
        let zones = [80_000usize, 280_000, 480_000, 680_000, 880_000, 1_080_000, 1_280_000, 1_480_000, 1_680_000, 1_880_000, 2_080_000];
        let deltas = [32usize, 80, 176, 368, 752, 1520, 3056, 6128];
        let mut raw = Vec::new();
        let mut idx = 0usize;
        for &z in &zones {
            for &dn in &deltas {
                idx += 1;
                let n = z + dn;
                let mut dth = theta_uv((n + 1) as f64, u_true, v_true) - theta_uv((z + 1) as f64, u_true, v_true);
                if idx % 3 == 0 {
                    dth += ((idx * 97) % 360) as f64 * std::f64::consts::PI / 180.0;
                } else {
                    let jitter_deg = ((idx * 37) % 21) as f64 - 10.0;
                    dth += jitter_deg.to_radians();
                }
                raw.push((z, n, dth.rem_euclid(2.0 * std::f64::consts::PI)));
            }
        }
        let (u, v, _, _) = solve_local_zone_observations(&raw).expect("robust solver failed");
        assert!((u * NOMINAL_B_MM - 24.65).abs() < 0.02, "r_in={}", u * NOMINAL_B_MM);
        assert!((v * NOMINAL_B_MM * 1000.0 - 0.762).abs() < 0.001, "pitch={}", v * NOMINAL_B_MM * 1000.0);
    }

    #[test]
    fn test_2t_harmonic_auto_recovery() {
        let u_true = 24.12 / NOMINAL_B_MM;
        let v_true = 0.000744 / NOMINAL_B_MM;
        let zones = [80_000usize, 350_000, 650_000, 950_000, 1_250_000, 1_550_000, 1_850_000, 2_050_000];
        let deltas = [32usize, 80, 176, 368, 752, 1520, 3056, 6128];
        let mut raw = Vec::new();
        for (i, &z) in zones.iter().enumerate() {
            for (j, &dn) in deltas.iter().enumerate() {
                let n = z + dn;
                let dth = theta_uv((n + 1) as f64, u_true, v_true) - theta_uv((z + 1) as f64, u_true, v_true);
                let half_phi = 0.5 * dth + if (i + j) % 2 == 1 { std::f64::consts::PI } else { 0.0 };
                raw.push((z, n, half_phi.rem_euclid(2.0 * std::f64::consts::PI)));
            }
        }
        let (u, v, _, _) = solve_local_zone_observations(&raw).expect("2T solver failed");
        assert!((u * NOMINAL_B_MM - 24.12).abs() < 0.002, "r_in={}", u * NOMINAL_B_MM);
        assert!((v * NOMINAL_B_MM * 1000.0 - 0.744).abs() < 0.0002, "pitch={}", v * NOMINAL_B_MM * 1000.0);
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
