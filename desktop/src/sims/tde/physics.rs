use std::f32::consts::PI;

pub(super) const DEG2RAD: f32 = PI / 180.0;
pub(super) const RAD2DEG: f32 = 180.0 / PI;

pub(super) const MIN_RADIUS: f32 = 3.2;
pub(super) const MAX_RADIUS: f32 = 68.0;
pub(super) const MIN_ELEVATION: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_ELEVATION: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_ROLL: f32 = -90.0 * DEG2RAD;
pub(super) const MAX_ROLL: f32 = 90.0 * DEG2RAD;
pub(super) const MIN_FOV: f32 = 22.0 * DEG2RAD;
pub(super) const MAX_FOV: f32 = 85.0 * DEG2RAD;

pub(super) const SPRING_OMEGA: f32 = 13.5;
pub(super) const AUTO_ORBIT_SPEED: f32 = 0.042;
pub(super) const AUTO_BREATH_AMP: f32 = 0.010;
pub(super) const AUTO_BREATH_FREQ: f32 = 0.22;
pub(super) const INTERACTION_COOLDOWN: f32 = 2.4;

pub(super) const RT_COEFF_SOLAR: f32 = 47.1;
// IBCO direct-capture Hills mass at a = 0, beta = 1: (47.1 / 4.0)^1.5 = 40.405044
pub(super) const HILLS_COEFF_M6: f32 = 40.405_045;
pub(super) const T_FB_DAYS_SOLAR: f32 = 41.0;
pub(super) const MDOT_EDD_SOLAR: f32 = 133.0;

pub(super) const TDE_PARTICLE_COUNT: u32 = 65_536;
pub(super) const SPLAT_GRID_X: u32 = 128;
pub(super) const SPLAT_GRID_Y: u32 = 48;
pub(super) const SPLAT_GRID_Z: u32 = 128;
pub(super) const SPLAT_TOTAL_VOXELS: u32 = SPLAT_GRID_X * SPLAT_GRID_Y * SPLAT_GRID_Z;

pub struct TdeTelemetry {
    pub r_tidal_rg: f64,
    pub r_peri_rg: f64,
    pub hills_mass_m6: f64,
    pub swallowed_direct: bool,
    pub precess_deg: f64,
    pub precess_rad_vis: f64,
    pub fallback_time_days: f64,
    pub eddington_ratio: f64,
    pub horizon_r: f64,
    pub isco_r: f64,
    pub ibco_r: f64,
    pub rp_vis: f64,
    pub ecc: f64,
    pub shock_pos_local: [f64; 3],
    pub shock_temp_k: f64,
    pub core_pos_local: [f64; 3],
    pub core_radius_vis: f64,
}

pub fn compute_kerr_radii(spin: f64) -> (f64, f64, f64) {
    let a = spin.clamp(0.0, 0.998);
    let a2 = a * a;
    let horizon_r = 1.0 + (1.0 - a2).max(0.0).sqrt();
    let c1 = (1.0 - a2).max(1e-7).cbrt();
    let c2 = (1.0 + a).cbrt() + (1.0 - a).max(1e-7).cbrt();
    let z1 = 1.0 + c1 * c2;
    let z2 = (3.0 * a2 + z1 * z1).sqrt();
    let isco_r = 3.0 + z2 - ((3.0 - z1) * (3.0 + z1 + 2.0 * z2)).max(0.0).sqrt();
    let ibco_r = 2.0 - a + 2.0 * (1.0 - a).max(0.0).sqrt();
    (horizon_r, isco_r, ibco_r)
}

pub fn compute_tde_telemetry(
    bh_mass_m6: f64,
    star_mass_solar: f64,
    beta: f64,
    tde_phase: f64,
    spin: f64,
) -> TdeTelemetry {
    let m6 = bh_mass_m6.clamp(0.2, 150.0);
    let m_star = star_mass_solar.clamp(0.1, 15.0);
    let b = beta.clamp(0.4, 7.0);
    let phase = tde_phase.clamp(0.02, 1.0);
    let a = spin.clamp(0.0, 0.998);
    let (horizon_r, isco_r, ibco_r) = compute_kerr_radii(a);
    let r_star = m_star.powf(0.8);

    let r_tidal_rg = (RT_COEFF_SOLAR as f64) * m6.powf(-2.0 / 3.0) * (r_star / m_star.cbrt());
    let r_peri_rg = (r_tidal_rg / b).max(0.5);

    let hills_mass_m6 = (HILLS_COEFF_M6 as f64)
        * r_star.powf(1.5)
        * m_star.powf(-0.5)
        * (4.0 / ibco_r.max(1.0)).powf(1.5);
    let swallowed_direct = r_peri_rg <= ibco_r;

    let r_prec_eff = r_peri_rg.max(horizon_r * 1.45);
    let precess_rad_phys =
        ((6.0 * std::f64::consts::PI) / r_prec_eff) * (1.0 - (4.0 * a) / (3.0 * r_prec_eff.sqrt()));
    let precess_deg = (precess_rad_phys * (RAD2DEG as f64)).clamp(8.0, 170.0);
    let precess_rad_vis = (0.32 + 0.0115 * precess_deg).clamp(0.35, 2.25);

    let fallback_time_days = (T_FB_DAYS_SOLAR as f64) * m6.sqrt() * (r_star.powf(1.5) / m_star);
    let peak_edd = (MDOT_EDD_SOLAR as f64)
        * m6.powf(-1.5)
        * (m_star * m_star / r_star.powf(1.5))
        * b.powf(0.25);

    let tau_norm = (phase / 0.42).max(0.15);
    let lightcurve_factor = if phase <= 0.42 {
        (phase / 0.42).clamp(0.02, 1.0).powf(1.65)
    } else {
        tau_norm.powf(-5.0 / 3.0)
    };
    let eddington_ratio = if swallowed_direct {
        0.02
    } else {
        (peak_edd * lightcurve_factor).max(0.01)
    };

    let rp_vis = (horizon_r * 1.55).max(8.4 / b.powf(0.56));
    let ecc = (0.68 + 0.06 * b.min(2.5) - 0.14 * phase).clamp(0.46, 0.84);
    let semi_latus = rp_vis * (1.0 + ecc);

    let half_prec = 0.5 * precess_rad_vis;
    let shock_angle = -std::f64::consts::PI + half_prec;
    let r_shock_vis = semi_latus / (1.0 + ecc * shock_angle.cos()).max(0.18);
    let shock_pos_local = [
        r_shock_vis * shock_angle.cos(),
        0.0,
        r_shock_vis * shock_angle.sin(),
    ];

    let shock_vel_c = ((2.0 / r_prec_eff.max(2.2)).sqrt() * half_prec.sin()).clamp(0.02, 0.58);
    let shock_temp_k = (16000.0 + 48000.0 * shock_vel_c * b.powf(0.25)).clamp(14000.0, 42000.0);

    let core_anomaly = 1.35 - phase * 2.95;
    let r_core_vis = semi_latus / (1.0 + ecc * core_anomaly.cos()).max(0.22);
    let core_pos_local = [
        r_core_vis * core_anomaly.cos(),
        0.0,
        r_core_vis * core_anomaly.sin(),
    ];
    let core_radius_vis = (0.78 * m_star.powf(0.15) * (1.0 - 0.55 * phase)).clamp(0.22, 1.25);

    TdeTelemetry {
        r_tidal_rg,
        r_peri_rg,
        hills_mass_m6,
        swallowed_direct,
        precess_deg,
        precess_rad_vis,
        fallback_time_days,
        eddington_ratio,
        horizon_r,
        isco_r,
        ibco_r,
        rp_vis,
        ecc,
        shock_pos_local,
        shock_temp_k,
        core_pos_local,
        core_radius_vis,
    }
}
