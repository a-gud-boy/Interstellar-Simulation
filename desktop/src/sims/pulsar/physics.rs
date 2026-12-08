use std::f64::consts::{PI, TAU};

pub(super) const MAG_VOL_SIZE: u32 = 96;
pub(super) const PWN_PARTICLE_COUNT: u32 = 32_768;
pub(super) const PWN_GRID_X: u32 = 96;
pub(super) const PWN_GRID_Y: u32 = 32;
pub(super) const PWN_GRID_Z: u32 = 96;

pub(super) const DEG2RAD: f32 = std::f32::consts::PI / 180.0;

pub(super) const SCHWARZSCHILD_RADIUS_1_4_KM: f64 = 4.13455;
pub(super) const C_KMS: f64 = 299792.458;
pub(super) const COMPACTNESS_MIN: f64 = 0.12;
pub(super) const COMPACTNESS_MAX: f64 = 0.30;
pub(super) const BETA_EQ_MAX: f64 = 0.38;
pub(super) const CHI_MAX: f64 = 0.45;

pub(super) const MIN_DISTANCE: f32 = 2.2;
pub(super) const MAX_DISTANCE: f32 = 36.0;
pub(super) const MAX_PIVOT_RADIUS: f32 = 0.5;
pub(super) const MIN_ELEVATION: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_ELEVATION: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_LOOK_PITCH: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_LOOK_PITCH: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_ROLL: f32 = -90.0 * DEG2RAD;
pub(super) const MAX_ROLL: f32 = 90.0 * DEG2RAD;
pub(super) const MIN_FOV: f32 = 22.0 * DEG2RAD;
pub(super) const MAX_FOV: f32 = 85.0 * DEG2RAD;

pub(super) const SPRING_OMEGA: f32 = 13.5;
pub(super) const AUTO_ORBIT_SPEED: f32 = 0.042;
pub(super) const AUTO_BREATH_AMP: f32 = 0.010;
pub(super) const AUTO_BREATH_FREQ: f32 = 0.20;
pub(super) const INTERACTION_COOLDOWN: f32 = 2.4;

pub struct PulsarTelemetry {
    pub compactness: f64,
    pub stellar_radius_km: f64,
    pub schwarzschild_radius: f64,
    pub spin_a: f64,
    pub chi: f64,
    pub beta_eq: f64,
    pub surface_redshift_z: f64,
    pub apparent_radius: f64,
    pub max_visible_angle_rad: f64,
    pub visible_surface_fraction: f64,
    pub r_light_cyl_km: f64,
    pub r_light_cyl_norm: f64,
    pub r_light_cyl_vis: f64,
    pub spin_freq_hz: f64,
    pub omega_vis: f64,
    pub lensing_strength: f64,
    pub obliquity_rad: f64,
}

pub fn compute_surface_redshift(compactness: f64) -> f64 {
    let u = compactness.clamp(0.0, 0.33);
    1.0 / (1.0 - 2.0 * u).sqrt() - 1.0
}

pub fn compute_apparent_radius(compactness: f64, lensing_on: bool) -> f64 {
    if !lensing_on {
        return 1.0;
    }
    let u = compactness.clamp(0.0, 0.33);
    1.0 / (1.0 - 2.0 * u).sqrt()
}

pub fn compute_max_visible_angle(compactness: f64, lensing_on: bool) -> f64 {
    if !lensing_on {
        return PI * 0.5;
    }
    let u = compactness.clamp(0.0, 0.33);
    let steps = 64usize;
    let dt = 1.0 / steps as f64;
    let mut sum = 0.0;
    for i in 0..steps {
        let t = (i as f64 + 0.5) * dt;
        let t2 = t * t;
        let radicand = ((2.0 - t2) - 2.0 * u * (3.0 - 3.0 * t2 + t2 * t2)).max(1e-12);
        sum += (2.0 / radicand.sqrt()) * dt;
    }
    sum
}

pub fn compute_visible_surface_fraction(compactness: f64, lensing_on: bool) -> f64 {
    if !lensing_on {
        return 0.5;
    }
    let psi_max = compute_max_visible_angle(compactness, true);
    0.5 * (1.0 - psi_max.min(PI).cos())
}

pub fn compute_pulsar_telemetry(
    compactness: f64,
    spin_period_ms: f64,
    spin_visual_speed: f64,
    lensing_mode: i32,
    obliquity_deg: f64,
) -> PulsarTelemetry {
    let u = compactness.clamp(COMPACTNESS_MIN, COMPACTNESS_MAX);
    let p_ms = spin_period_ms.max(0.1);
    let vis_speed = spin_visual_speed.max(0.0);
    let p_sec = p_ms / 1000.0;

    let stellar_radius_km = SCHWARZSCHILD_RADIUS_1_4_KM / (2.0 * u);
    let schwarzschild_radius = 2.0 * u;

    let beta_eq = ((TAU * stellar_radius_km) / (C_KMS * p_sec)).clamp(0.0, BETA_EQ_MAX);
    let chi = ((0.35 * beta_eq) / u).clamp(0.0, CHI_MAX);
    let spin_a = chi * u;
    let spin_freq_hz = 1000.0 / p_ms;
    let omega_vis = vis_speed * (0.45 + 0.55 * (1.0 + spin_freq_hz / 10.0).ln()).clamp(0.35, 3.2);

    let r_light_cyl_km = (C_KMS * p_sec) / TAU;
    let r_light_cyl_norm = r_light_cyl_km / stellar_radius_km;
    let r_light_cyl_vis = (2.8 + 1.55 * (1.0 + p_ms / 1.5).ln()).clamp(3.4, 10.8);

    let lensing_on = lensing_mode != 0;
    let lensing_strength = if lensing_on { 1.0 } else { 0.0 };
    let obliquity_rad = obliquity_deg.clamp(0.0, 90.0).to_radians();

    let surface_redshift_z = compute_surface_redshift(u);
    let apparent_radius = compute_apparent_radius(u, lensing_on);
    let max_visible_angle_rad = compute_max_visible_angle(u, lensing_on);
    let visible_surface_fraction = compute_visible_surface_fraction(u, lensing_on);

    PulsarTelemetry {
        compactness: u,
        stellar_radius_km,
        schwarzschild_radius,
        spin_a,
        chi,
        beta_eq,
        surface_redshift_z,
        apparent_radius,
        max_visible_angle_rad,
        visible_surface_fraction,
        r_light_cyl_km,
        r_light_cyl_norm,
        r_light_cyl_vis,
        spin_freq_hz,
        omega_vis,
        lensing_strength,
        obliquity_rad,
    }
}
