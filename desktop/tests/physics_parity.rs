use std::f64::consts::PI;

use interstellar_desktop::sims::binary::{
    OrbitState, compute_binary_state, eggleton_roche_radius, peters_mathews_rate, step_binary_orbit,
};
use interstellar_desktop::sims::blackhole::compute_kerr_telemetry;
use interstellar_desktop::sims::lens_cluster::{
    compute_lens_telemetry, eval_fermat_potential, eval_lens_field, eval_nfw_functions,
    eval_point_mass_exact, solve_lensed_images,
};
use interstellar_desktop::sims::pulsar::{
    compute_apparent_radius, compute_max_visible_angle, compute_pulsar_telemetry,
    compute_surface_redshift, compute_visible_surface_fraction,
};
use interstellar_desktop::sims::starflight::{
    compute_brachistochrone_rapidity_and_coord_time, compute_starflight_telemetry,
    kinematics_from_rapidity,
};
use interstellar_desktop::sims::supernova::{
    compute_supernova_telemetry, eval_dual_hg, eval_hg, eval_sedov_taylor,
};
use interstellar_desktop::sims::warp::{compute_warp_telemetry, eval_shape, eval_warp_metric};
use interstellar_desktop::sims::wormhole::{compute_wormhole_telemetry, eval_wormhole_r};

#[test]
fn blackhole_kerr_telem_parity() {
    let schw = compute_kerr_telemetry(0.0, 20.0, 0.0);
    assert!((schw.horizon_r - 2.0).abs() < 1e-6);
    assert!((schw.isco_r - 6.0).abs() < 1e-6);
    assert!((schw.photon_prograde_r - 3.0).abs() < 1e-6);
    assert!(schw.time_dilation > 1.0);

    let ext = compute_kerr_telemetry(0.998, 20.0, 0.14);
    assert!(ext.horizon_r > 1.0 && ext.horizon_r < 1.1);
    assert!(ext.isco_r < 1.3);
    assert!(ext.orbital_velocity_c > 0.0 && ext.orbital_velocity_c < 1.0);
    assert!(ext.shadow_angular_deg > 10.0 && ext.shadow_angular_deg < 45.0);
}

#[test]
fn wormhole_metric_parity() {
    for l in [0.0_f64, 0.5, 2.0, 12.0] {
        let r_pos = eval_wormhole_r(l, 0, 2.0, 0.5, 1.0);
        let r_neg = eval_wormhole_r(-l, 0, 2.0, 0.5, 1.0);
        assert!((r_pos - r_neg).abs() < 1e-12);
        assert!(r_pos >= 2.0);
    }
    assert!((eval_wormhole_r(0.0, 1, 2.2, 0.0, 1.0) - 2.2).abs() < 1e-12);

    let tel_a = compute_wormhole_telemetry(0, 2.2, 0.6, 1.4, 15.0);
    let tel_t = compute_wormhole_telemetry(0, 2.2, 0.6, 1.4, 0.1);
    let tel_b = compute_wormhole_telemetry(0, 2.2, 0.6, 1.4, -15.0);
    assert_eq!(tel_a.region, "Universe A");
    assert_eq!(tel_t.region, "Throat");
    assert_eq!(tel_b.region, "Universe B");
    assert!(tel_a.r_of_l > tel_t.r_of_l);
}

#[test]
fn binary_bh_inspiral_parity() {
    let r1 = eggleton_roche_radius(10.0, 0.5, 0.5);
    assert!((r1 - 3.79).abs() < 0.15);
    assert!(peters_mathews_rate(10.0, 0.25) < 0.0);

    let st = compute_binary_state(1.0, 12.0, 0.5);
    assert!((st.eta - 0.25).abs() < 1e-12);
    assert!(st.omega > 0.0 && st.v_orbital_c < 1.0);
    assert!(st.time_to_merger_m > 0.0);

    let mut orb = OrbitState {
        current_sep: 12.0,
        phase: 0.0,
        in_ringdown: false,
        ringdown_timer: 0.0,
        ringdown_factor: 0.0,
    };
    for _ in 0..100 {
        step_binary_orbit(&mut orb, 1.0, 12.0, 1, 1.0, 0.05);
    }
    assert!(
        orb.current_sep < 12.0,
        "2.5PN inspiral must shrink separation"
    );
    assert!(orb.phase.is_finite());
}

#[test]
fn warp_drive_metric_parity() {
    let core = eval_shape(0.0, 2.0, 3.0);
    let outside = eval_shape(12.0, 2.0, 3.0);
    assert!((core.f - 1.0).abs() < 1e-4);
    assert!(outside.f < 1e-4);

    let alc = eval_warp_metric([2.0, 0.0, 0.8], 0, 2.0, 3.0, 2.5, 1.0);
    let nat = eval_warp_metric([2.0, 0.0, 0.8], 1, 2.0, 3.0, 2.5, 1.0);
    let len = eval_warp_metric([2.0, 0.0, 0.8], 2, 2.0, 3.0, 2.5, 1.0);
    assert!(alc.theta.abs() > 0.0);
    assert!(alc.t00 < 0.0);
    assert!(
        (nat.theta - 0.0).abs() < 1e-12,
        "Natario metric is expansion-free"
    );
    assert!(nat.t00.is_finite() && len.t00.is_finite());

    let tel = compute_warp_telemetry(0, 2.0, 3.0, 2.5);
    assert_eq!(tel.metric_label, "Alcubierre");
    assert!(tel.has_horizon);
    assert!(tel.peak_york > 0.0);
}

#[test]
fn supernova_sedov_and_hg_parity() {
    let e_breakout = eval_sedov_taylor(0.002);
    assert_eq!(e_breakout.regime_label, "Shock Breakout");
    assert!(e_breakout.shock_radius_ly > 0.0 && e_breakout.shock_radius_ly < 0.01);

    let e_early = eval_sedov_taylor(20_000.0);
    let e_late = eval_sedov_taylor(640_000.0);
    // Deep in Sedov-Taylor regime, R ~ t^(2/5), so 32^(2/5) = 4.0
    let ratio = e_late.shock_radius_ly / e_early.shock_radius_ly;
    assert!(
        (ratio - 4.0).abs() < 0.25,
        "unexpected expansion ratio: {ratio}"
    );
    assert!(e_early.expansion_velocity_kms > e_late.expansion_velocity_kms);

    assert!(eval_hg(1.0, 0.65) > eval_hg(-1.0, 0.65));
    assert!(eval_dual_hg(1.0, 0.65) > eval_dual_hg(0.0, 0.65));

    let tel = compute_supernova_telemetry(972.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.0, 2);
    assert_eq!(tel.palette_label, "Chandra / JWST");
    assert!(tel.optical_depth > 0.0);
    assert!(tel.central_temp_k > 1000.0);
}

#[test]
fn pulsar_gr_lightbending_parity() {
    let z = compute_surface_redshift(0.21);
    assert!((z - ((1.0 / (1.0 - 0.42_f64).sqrt()) - 1.0)).abs() < 1e-9);
    assert!((compute_apparent_radius(0.21, true) - 1.0 / 0.58_f64.sqrt()).abs() < 1e-9);
    assert!((compute_apparent_radius(0.21, false) - 1.0).abs() < 1e-12);

    let psi_gr = compute_max_visible_angle(0.21, true);
    let psi_flat = compute_max_visible_angle(0.21, false);
    assert!(psi_gr > PI * 0.5);
    assert!((psi_flat - PI * 0.5).abs() < 1e-12);
    assert!(compute_visible_surface_fraction(0.21, true) > 0.5);
    assert!((compute_visible_surface_fraction(0.21, false) - 0.5).abs() < 1e-12);

    let tel = compute_pulsar_telemetry(0.21, 33.0, 1.0, 1, 45.0);
    assert!((tel.spin_freq_hz - (1000.0 / 33.0)).abs() < 1e-9);
    assert!(tel.omega_vis > 0.0);
}

#[test]
fn starflight_cancellation_free_sr_parity() {
    let k = kinematics_from_rapidity(7.65);
    let expected_one_minus_beta = (-7.65_f64).exp() / 7.65_f64.cosh();
    assert!((k.one_minus_beta - expected_one_minus_beta).abs() < 1e-14);
    assert!(k.gamma > 1000.0);
    assert!(k.doppler_fwd > 2000.0);

    let (eta_b, coord_t, phase) = compute_brachistochrone_rapidity_and_coord_time(1.35, 1.0);
    assert!(eta_b > 0.0 && coord_t > 1.35);
    assert_eq!(phase, "accel");

    let tel = compute_starflight_telemetry(0, 1.472219, 1.0, 0.0, 1, 1.0);
    assert!((tel.true_beta - 1.472219_f64.tanh()).abs() < 1e-7);
    assert!(tel.cmb_peak_temp_k > 2.7255);
}

#[test]
fn lens_cluster_gravitational_lensing_parity() {
    let pm = eval_lens_field(2.1, 0.0, 0, 2.1, 0.0, 0.0, 0.0, 0.0, 0.0);
    assert!(pm.lambda_t.abs() < 2e-3 && pm.det_a.abs() < 2e-3);

    let ex = eval_point_mass_exact(0.35, 2.1);
    let solved = solve_lensed_images(0, 2.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35 * 2.1, 0.0);
    assert_eq!(solved.images.len(), 2);
    assert!((solved.total_mag - ex.mu_tot).abs() < 0.05);
    assert!((solved.time_delay_days - ex.time_delay_days).abs() < 0.35);

    let cross = compute_lens_telemetry(1, 1.85, 0.34, 0.08, 18.0, -28.0, 0.0, 0.07, 0.05);
    assert!(cross.multiplicity_label.contains("Quad"));
    assert!(cross.total_magnification > 8.0);

    let nfw_1 = eval_nfw_functions(1.0);
    assert!((nfw_1.f - (1.0 / 3.0)).abs() < 1e-12);
    assert!((nfw_1.g - (1.0 - std::f64::consts::LN_2)).abs() < 1e-12);

    let fermat_bench = solve_lensed_images(1, 2.20, 0.38, 0.12, 24.0, -35.0, 0.0, 0.10, 0.05);
    assert!(fermat_bench.images.len() >= 4);
    let h = 1e-5;
    for im in &fermat_bench.images {
        let gx = (eval_fermat_potential(
            im.x + h,
            im.y,
            0.10,
            0.05,
            1,
            2.20,
            0.38,
            0.12,
            24.0,
            -35.0,
            0.0,
        ) - eval_fermat_potential(
            im.x - h,
            im.y,
            0.10,
            0.05,
            1,
            2.20,
            0.38,
            0.12,
            24.0,
            -35.0,
            0.0,
        )) / (2.0 * h);
        let gy = (eval_fermat_potential(
            im.x,
            im.y + h,
            0.10,
            0.05,
            1,
            2.20,
            0.38,
            0.12,
            24.0,
            -35.0,
            0.0,
        ) - eval_fermat_potential(
            im.x,
            im.y - h,
            0.10,
            0.05,
            1,
            2.20,
            0.38,
            0.12,
            24.0,
            -35.0,
            0.0,
        )) / (2.0 * h);
        assert!(gx.hypot(gy) < 5e-4);
    }

    let sub256_a = interstellar_desktop::sims::lens_cluster::generate_subhalo_catalog(256);
    let sub256_b = interstellar_desktop::sims::lens_cluster::generate_subhalo_catalog(256);
    assert_eq!(sub256_a.len(), 256);
    assert!((sub256_a[0].x - (-1.25)).abs() < 1e-12);
    assert!((sub256_a[100].b_frac - sub256_b[100].b_frac).abs() < 1e-12);
    assert!(sub256_a.iter().all(|s| {
        s.x.is_finite()
            && s.y.is_finite()
            && s.z.is_finite()
            && s.b_frac.is_finite()
            && s.temp_k.is_finite()
    }));

    let custom_clump = interstellar_desktop::sims::lens_cluster::CustomClump {
        x: 0.9,
        y: -0.6,
        z: 0.0,
        b_frac: 0.14,
        core_frac: 0.10,
        ellip: 0.14,
        angle_rad: 0.3,
        temp_k: 4400.0,
    };
    let px = 1.05;
    let py = -0.72;
    let eval_cat = interstellar_desktop::sims::lens_cluster::eval_lens_field_with_catalog;
    let f_cat = eval_cat(
        px,
        py,
        2,
        2.85,
        0.28,
        0.08,
        -14.0,
        32.0,
        1.0,
        256,
        &[custom_clump],
    );
    assert!(f_cat.ax.is_finite() && f_cat.ay.is_finite());
    let ax_up = eval_cat(
        px,
        py + h,
        2,
        2.85,
        0.28,
        0.08,
        -14.0,
        32.0,
        1.0,
        256,
        &[custom_clump],
    )
    .ax;
    let ax_dn = eval_cat(
        px,
        py - h,
        2,
        2.85,
        0.28,
        0.08,
        -14.0,
        32.0,
        1.0,
        256,
        &[custom_clump],
    )
    .ax;
    let ay_rt = eval_cat(
        px + h,
        py,
        2,
        2.85,
        0.28,
        0.08,
        -14.0,
        32.0,
        1.0,
        256,
        &[custom_clump],
    )
    .ay;
    let ay_lt = eval_cat(
        px - h,
        py,
        2,
        2.85,
        0.28,
        0.08,
        -14.0,
        32.0,
        1.0,
        256,
        &[custom_clump],
    )
    .ay;
    let curl_256 = ((ax_up - ax_dn) / (2.0 * h) - (ay_rt - ay_lt) / (2.0 * h)).abs();
    assert!(
        curl_256 < 1e-4,
        "256-subhalo + custom clump curl={curl_256}"
    );
}

#[test]
fn tde_hills_limit_fallback_and_precession_parity() {
    use interstellar_desktop::sims::tde::{compute_kerr_radii, compute_tde_telemetry};

    let (r_hor_0, r_isco_0, r_ibco_0) = compute_kerr_radii(0.0);
    assert!((r_hor_0 - 2.0).abs() < 1e-6);
    assert!((r_isco_0 - 6.0).abs() < 1e-4);
    assert!((r_ibco_0 - 4.0).abs() < 1e-4);

    let peak = compute_tde_telemetry(2.0, 1.0, 1.8, 0.42, 0.72);
    let late = compute_tde_telemetry(2.0, 1.0, 1.8, 0.84, 0.72);
    assert!(!peak.swallowed_direct);
    assert!(peak.eddington_ratio > late.eddington_ratio * 2.5);

    let deep = compute_tde_telemetry(3.2, 1.0, 4.5, 0.55, 0.78);
    let graze = compute_tde_telemetry(3.2, 1.0, 1.0, 0.55, 0.78);
    assert!(deep.precess_deg > graze.precess_deg);

    let hills_ok = compute_tde_telemetry(35.0, 1.0, 1.0, 0.50, 0.0);
    assert!(!hills_ok.swallowed_direct);
    let schw_hills = compute_tde_telemetry(45.0, 1.0, 1.0, 0.50, 0.0);
    assert!(schw_hills.swallowed_direct);
    assert!((hills_ok.hills_mass_m6 - (47.1_f64 / 4.0).powf(1.5)).abs() < 1e-3);
}

#[test]
fn live_js_rust_physics_and_preset_oracle_parity() {
    use std::collections::HashMap;
    use std::path::Path;
    use std::process::Command;

    use interstellar_desktop::sims::all_preset_oracle_rows;
    use interstellar_desktop::sims::tde::{compute_kerr_radii, compute_tde_telemetry};

    let oracle_script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .join("scripts")
        .join("export-physics-oracle.mjs");

    let output = match Command::new("node")
        .arg(&oracle_script)
        .arg("--kv")
        .output()
    {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if std::env::var_os("CI").is_some() {
                panic!("`node` binary is required in CI for JS<->Rust physics oracle parity test");
            }
            eprintln!("Skipping JS->Rust oracle parity test: `node` binary not found in PATH");
            return;
        }
        Err(err) => panic!("failed to spawn node oracle: {err}"),
    };
    assert!(
        output.status.success(),
        "export-physics-oracle.mjs failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    type PresetKey = (String, usize, String);
    type PresetValues = (f64, f64, String, f64);

    let stdout = String::from_utf8(output.stdout).expect("UTF-8 oracle output");
    let mut js_metrics: HashMap<String, f64> = HashMap::new();
    let mut js_presets: HashMap<PresetKey, PresetValues> = HashMap::new();
    let mut js_preset_fields: HashMap<PresetKey, HashMap<String, f64>> = HashMap::new();

    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("metric:") {
            let (k, v) = rest.split_once('=').expect("metric key=val");
            let val: f64 = v
                .parse()
                .unwrap_or_else(|e| panic!("bad metric float `{k}={v}`: {e}"));
            js_metrics.insert(k.to_string(), val);
        } else if let Some(rest) = line.strip_prefix("preset:") {
            let (lhs, rhs) = rest.split_once('=').expect("preset key=val");
            let parts_lhs: Vec<&str> = lhs.splitn(3, ':').collect();
            assert_eq!(parts_lhs.len(), 3, "malformed preset key `{lhs}`");
            let sim = parts_lhs[0].to_string();
            let index: usize = parts_lhs[1].parse().expect("preset index");
            let id = parts_lhs[2].to_string();

            let parts_rhs: Vec<&str> = rhs.split(',').collect();
            assert_eq!(parts_rhs.len(), 4, "malformed preset rhs `{rhs}`");
            let exposure: f64 = parts_rhs[0].parse().expect("preset exposure");
            let fov_deg: f64 = parts_rhs[1].parse().expect("preset fovDeg");
            let key_name = parts_rhs[2].to_string();
            let key_val: f64 = parts_rhs[3].parse().expect("preset keyValue");
            js_presets.insert((sim, index, id), (exposure, fov_deg, key_name, key_val));
        } else if let Some(rest) = line.strip_prefix("preset_field:") {
            let (lhs, rhs) = rest.split_once('=').expect("preset_field key=val");
            let parts_lhs: Vec<&str> = lhs.splitn(4, ':').collect();
            assert_eq!(parts_lhs.len(), 4, "malformed preset_field key `{lhs}`");
            let sim = parts_lhs[0].to_string();
            let index: usize = parts_lhs[1].parse().expect("preset_field index");
            let id = parts_lhs[2].to_string();
            let field = parts_lhs[3].to_string();
            let val: f64 = rhs
                .parse()
                .unwrap_or_else(|e| panic!("bad preset_field float `{lhs}={rhs}`: {e}"));
            js_preset_fields
                .entry((sim, index, id))
                .or_default()
                .insert(field, val);
        }
    }

    let bh_schw = compute_kerr_telemetry(0.0, 20.0, 0.0);
    let bh_ext = compute_kerr_telemetry(0.998, 20.0, 0.14);
    let wh_a = compute_wormhole_telemetry(0, 2.2, 0.6, 1.4, 15.0);
    let wh_b = compute_wormhole_telemetry(0, 2.2, 0.6, 1.4, -15.0);
    let bin_state = compute_binary_state(1.0, 12.0, 0.5);
    let bin_roche = eggleton_roche_radius(10.0, 0.5, 0.5);
    let bin_pm_rate = peters_mathews_rate(10.0, 0.25);
    let warp_shape = eval_shape(0.0, 2.0, 3.0);
    let warp_alc = eval_warp_metric([2.0, 0.0, 0.8], 0, 2.0, 3.0, 2.5, 1.0);
    let warp_nat = eval_warp_metric([2.0, 0.0, 0.8], 1, 2.0, 3.0, 2.5, 1.0);
    let warp_twin = eval_warp_metric([2.0, 0.0, 0.8], 3, 2.0, 3.0, 2.5, 1.0);
    let warp_tel = compute_warp_telemetry(0, 2.0, 3.0, 2.5);
    let sn_break = eval_sedov_taylor(0.002);
    let sn_veil = eval_sedov_taylor(11000.0);
    let sn_hg = eval_dual_hg(0.5, 0.65);
    let sn_tel = compute_supernova_telemetry(972.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.0, 2);
    let pul_z = compute_surface_redshift(0.21);
    let pul_r_app = compute_apparent_radius(0.21, true);
    let pul_psi_max = compute_max_visible_angle(0.21, true);
    let pul_frac = compute_visible_surface_fraction(0.21, true);
    let pul_tel = compute_pulsar_telemetry(0.21, 33.0, 1.0, 1, 45.0);
    let sf_kin = kinematics_from_rapidity(7.65);
    let (sf_brach_eta, sf_brach_t, _) = compute_brachistochrone_rapidity_and_coord_time(1.35, 1.0);
    let sf_tel = compute_starflight_telemetry(0, 1.472219, 1.0, 0.0, 1, 1.0);
    let lc_nfw = eval_nfw_functions(1.0);
    let lc_cross = compute_lens_telemetry(1, 1.85, 0.34, 0.08, 18.0, -28.0, 0.0, 0.07, 0.05);
    let (tde_schw_hor, tde_schw_isco, tde_schw_ibco) = compute_kerr_radii(0.0);
    let (_, _, tde_kerr_ibco) = compute_kerr_radii(0.95);
    let tde_peak = compute_tde_telemetry(2.0, 1.0, 1.8, 0.42, 0.72);
    let tde_hills = compute_tde_telemetry(35.0, 1.0, 1.0, 0.50, 0.0);

    let rust_metrics: [(&str, f64); 59] = [
        ("blackhole.schw.horizonR", bh_schw.horizon_r),
        ("blackhole.schw.iscoR", bh_schw.isco_r),
        ("blackhole.schw.photonProgradeR", bh_schw.photon_prograde_r),
        ("blackhole.ext.horizonR", bh_ext.horizon_r),
        ("blackhole.ext.iscoR", bh_ext.isco_r),
        ("blackhole.ext.shadowAngularDeg", bh_ext.shadow_angular_deg),
        ("wormhole.a.rOfL", wh_a.r_of_l),
        ("wormhole.a.drdl", wh_a.drdl),
        ("wormhole.b.rOfL", wh_b.r_of_l),
        ("wormhole.b.apparentThroatDeg", wh_b.apparent_throat_deg),
        ("binary.state.eta", bin_state.eta),
        ("binary.state.omega", bin_state.omega),
        ("binary.state.vOrbitalC", bin_state.v_orbital_c),
        ("binary.state.timeToMergerM", bin_state.time_to_merger_m),
        ("binary.roche", bin_roche),
        ("binary.pmRate", bin_pm_rate),
        ("warp.shape.f", warp_shape.f),
        ("warp.alc.theta", warp_alc.theta),
        ("warp.alc.t00", warp_alc.t00),
        ("warp.nat.theta", warp_nat.theta),
        ("warp.nat.t00", warp_nat.t00),
        ("warp.twin.theta", warp_twin.theta),
        ("warp.twin.t00", warp_twin.t00),
        ("warp.tel.peakYork", warp_tel.peak_york),
        ("warp.tel.peakEnergyDensity", warp_tel.peak_energy_density),
        ("warp.tel.gForward", warp_tel.g_forward),
        ("supernova.breakout.rLy", sn_break.shock_radius_ly),
        ("supernova.breakout.vKms", sn_break.expansion_velocity_kms),
        ("supernova.veil.rLy", sn_veil.shock_radius_ly),
        ("supernova.veil.vKms", sn_veil.expansion_velocity_kms),
        ("supernova.dualHg", sn_hg),
        ("supernova.tel.opticalDepth", sn_tel.optical_depth),
        ("supernova.tel.centralTempK", sn_tel.central_temp_k),
        ("pulsar.surfaceRedshift", pul_z),
        ("pulsar.apparentRadius", pul_r_app),
        ("pulsar.maxVisibleAngle", pul_psi_max),
        ("pulsar.visibleFraction", pul_frac),
        ("pulsar.tel.spinFreqHz", pul_tel.spin_freq_hz),
        ("pulsar.tel.omegaVis", pul_tel.omega_vis),
        ("starflight.kin.oneMinusBeta", sf_kin.one_minus_beta),
        ("starflight.kin.gamma", sf_kin.gamma),
        ("starflight.kin.dopplerFwd", sf_kin.doppler_fwd),
        ("starflight.brach.eta", sf_brach_eta),
        ("starflight.brach.coordTimeYr", sf_brach_t),
        ("starflight.tel.trueBeta", sf_tel.true_beta),
        ("starflight.tel.cmbPeakTempK", sf_tel.cmb_peak_temp_k),
        ("lens.nfw.F", lc_nfw.f),
        ("lens.nfw.g", lc_nfw.g),
        ("lens.cross.totalMag", lc_cross.total_magnification),
        ("lens.cross.timeDelayDays", lc_cross.time_delay_days),
        ("tde.schw.horizonR", tde_schw_hor),
        ("tde.schw.iscoR", tde_schw_isco),
        ("tde.schw.ibcoR", tde_schw_ibco),
        ("tde.kerr.ibcoR", tde_kerr_ibco),
        ("tde.peak.rTidalRg", tde_peak.r_tidal_rg),
        ("tde.peak.precessDeg", tde_peak.precess_deg),
        ("tde.peak.eddingtonRatio", tde_peak.eddington_ratio),
        ("tde.hills.hillsMassM6", tde_hills.hills_mass_m6),
        (
            "tde.hills.swallowedDirect",
            if tde_hills.swallowed_direct { 1.0 } else { 0.0 },
        ),
    ];

    assert_eq!(
        js_metrics.len(),
        rust_metrics.len(),
        "metric count mismatch"
    );
    for (key, rust_val) in rust_metrics {
        let js_val = *js_metrics
            .get(key)
            .unwrap_or_else(|| panic!("missing JS oracle metric `{key}`"));
        let scale = js_val.abs().max(rust_val.abs()).max(1.0);
        let diff = (js_val - rust_val).abs();
        assert!(
            diff <= scale * 1e-4,
            "JS<->Rust physics oracle drift for `{key}`: js={js_val} rust={rust_val} diff={diff}"
        );
    }

    let rust_presets = all_preset_oracle_rows();
    assert_eq!(
        js_presets.len(),
        rust_presets.len(),
        "preset count mismatch"
    );
    for row in rust_presets {
        let key = (row.sim.to_string(), row.index, row.id.to_string());
        let (js_exp, js_fov, js_kname, js_kval) = js_presets
            .get(&key)
            .unwrap_or_else(|| panic!("missing JS preset {:?}", key));
        assert_eq!(
            js_kname, row.key_name,
            "preset key_name mismatch for {:?}",
            key
        );
        for (field, j, r) in [
            ("exposure", *js_exp, row.exposure),
            ("fov_deg", *js_fov, row.fov_deg),
            (row.key_name, *js_kval, row.key_value),
        ] {
            let scale = j.abs().max(r.abs()).max(1.0);
            let diff = (j - r).abs();
            assert!(
                diff <= scale * 1e-4,
                "JS<->Rust preset `{:?}` field `{field}` drift: js={j} rust={r} diff={diff}",
                key
            );
        }
    }

    // Parse all 9 Rust PRESETS literal arrays directly so EVERY shared numeric parameter
    // and camera pose field across all 54 presets is verified against JS without altering desktop/src/.
    fn parse_rust_preset_fields(src: &str, sim: &str) -> HashMap<PresetKey, HashMap<String, f64>> {
        let start = src
            .find("const PRESETS:")
            .unwrap_or_else(|| panic!("const PRESETS not found for {sim}"));
        let after_eq = src[start..]
            .find('=')
            .map(|i| start + i + 1)
            .expect("PRESETS '='");
        let arr_start = src[after_eq..]
            .find('[')
            .map(|i| after_eq + i)
            .expect("PRESETS '['");
        let mut depth = 0usize;
        let mut arr_end = arr_start;
        for (offset, ch) in src[arr_start..].char_indices() {
            match ch {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        arr_end = arr_start + offset + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        let body = &src[arr_start..arr_end];

        let mut out: HashMap<PresetKey, HashMap<String, f64>> = HashMap::new();
        let mut brace_depth = 0usize;
        let mut cur_id: Option<String> = None;
        let mut cur_fields: HashMap<String, f64> = HashMap::new();
        let mut index = 0usize;

        for raw_line in body.lines() {
            let line = raw_line.split("//").next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let opens = line.matches('{').count();
            let closes = line.matches('}').count();

            if brace_depth == 2
                && let Some(rest) = line.strip_prefix("id:")
            {
                let id = rest.trim().trim_end_matches(',').trim_matches('"');
                cur_id = Some(id.to_string());
            } else if brace_depth == 1
                && opens == 0
                && let Some((k, v_raw)) = line.split_once(':')
            {
                let key = k.trim();
                let val_str = v_raw.trim().trim_end_matches(',');
                if val_str == "true" {
                    cur_fields.insert(key.to_string(), 1.0);
                } else if val_str == "false" {
                    cur_fields.insert(key.to_string(), 0.0);
                } else if let Some(inner) =
                    val_str.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
                {
                    for (i, part) in inner.split(',').enumerate() {
                        let cleaned = part
                            .trim()
                            .trim_end_matches("_f32")
                            .trim_end_matches("_f64");
                        if let Ok(num) = cleaned.parse::<f64>() {
                            cur_fields.insert(format!("{key}[{i}]"), num);
                        }
                    }
                } else {
                    let cleaned = val_str
                        .trim_end_matches("_f32")
                        .trim_end_matches("_f64")
                        .trim_end_matches("_i32")
                        .trim_end_matches("f32")
                        .trim_end_matches("f64")
                        .replace('_', "");
                    if let Ok(num) = cleaned.parse::<f64>() {
                        cur_fields.insert(key.to_string(), num);
                    }
                }
            }

            brace_depth = brace_depth + opens - closes;
            if brace_depth == 0 && closes > 0 {
                if let Some(id) = cur_id.take() {
                    out.insert(
                        (sim.to_string(), index, id),
                        std::mem::take(&mut cur_fields),
                    );
                    index += 1;
                } else {
                    cur_fields.clear();
                }
            }
        }
        assert_eq!(
            index, 6,
            "expected 6 parsed Rust presets for {sim}, got {index}"
        );
        out
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let rust_preset_files = [
        (
            "blackhole",
            manifest_dir.join("src/sims/blackhole/presets.rs"),
        ),
        (
            "wormhole",
            manifest_dir.join("src/sims/wormhole/presets.rs"),
        ),
        ("binary", manifest_dir.join("src/sims/binary/presets.rs")),
        ("warp", manifest_dir.join("src/sims/warp/presets.rs")),
        (
            "supernova",
            manifest_dir.join("src/sims/supernova/presets.rs"),
        ),
        ("pulsar", manifest_dir.join("src/sims/pulsar/presets.rs")),
        (
            "starflight",
            manifest_dir.join("src/sims/starflight/presets.rs"),
        ),
        (
            "lens-cluster",
            manifest_dir.join("src/sims/lens_cluster/presets.rs"),
        ),
        ("tde", manifest_dir.join("src/sims/tde/presets.rs")),
    ];

    let mut total_shared_fields = 0usize;
    let mut drifts: Vec<String> = Vec::new();
    for (sim, file_path) in rust_preset_files {
        let src = std::fs::read_to_string(&file_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", file_path.display()));
        let rust_map = parse_rust_preset_fields(&src, sim);
        for (key, rust_fields) in rust_map {
            let js_fields = js_preset_fields
                .get(&key)
                .unwrap_or_else(|| panic!("missing JS preset_field map for {:?}", key));
            let mut sim_shared = 0usize;
            for (field, &r_val) in &rust_fields {
                if let Some(&j_val) = js_fields.get(field) {
                    sim_shared += 1;
                    total_shared_fields += 1;
                    let scale = j_val.abs().max(r_val.abs()).max(1.0);
                    let diff = (j_val - r_val).abs();
                    if diff > scale * 1e-4 {
                        drifts.push(format!(
                            "{} [{}] `{}` `{field}`: js={j_val} rust={r_val} diff={diff}",
                            key.0, key.1, key.2
                        ));
                    }
                }
            }
            assert!(
                sim_shared >= 18,
                "too few shared preset fields parsed for {:?}: {sim_shared}",
                key
            );
        }
    }
    assert!(
        drifts.is_empty(),
        "JS<->Rust full preset/camera parity drifts ({}/{} fields):\n{}",
        drifts.len(),
        total_shared_fields,
        drifts.join("\n")
    );
    assert!(
        total_shared_fields >= 1100,
        "expected >= 1100 verified JS<->Rust preset/camera fields across 54 presets, got {total_shared_fields}"
    );
}
