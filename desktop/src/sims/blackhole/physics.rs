use crate::sims::camera::{CameraBounds, DEG2RAD};

pub(super) const MRI_RAD_SIZE: u32 = 96;
pub(super) const MRI_VERT_SIZE: u32 = 24;
pub(super) const MRI_PHI_SIZE: u32 = 96;

pub(super) const CAMERA_BOUNDS: CameraBounds = CameraBounds {
    min_radius: 2.8,
    max_radius: 70.0,
    min_elevation: -85.0 * DEG2RAD,
    max_elevation: 85.0 * DEG2RAD,
    min_roll: -90.0 * DEG2RAD,
    max_roll: 90.0 * DEG2RAD,
    min_fov: 22.0 * DEG2RAD,
    max_fov: 85.0 * DEG2RAD,
    spring_omega: 13.5,
    interaction_cooldown: 2.4,
    auto_orbit_speed: 0.045,
    auto_breath_amp: 0.010,
    auto_breath_freq: 0.22,
};

pub(super) fn compute_kerr_radii_f32(spin: f32) -> (f32, f32, f32) {
    let a = spin.clamp(0.0, 0.998);
    let a2 = a * a;
    let r_plus = 1.0 + (1.0 - a2).max(1e-6).sqrt();
    let c1 = (1.0 - a2).max(1e-7).cbrt();
    let c2 = (1.0 + a).cbrt() + (1.0 - a).max(1e-7).cbrt();
    let z1 = 1.0 + c1 * c2;
    let z2 = (3.0 * a2 + z1 * z1).sqrt();
    let r_isco = 3.0 + z2 - ((3.0 - z1) * (3.0 + z1 + 2.0 * z2)).max(0.0).sqrt();
    (a, r_plus, r_isco)
}

pub struct KerrTelemetry {
    pub r_over_m: f64,
    pub r_over_rs: f64,
    pub isco_r: f64,
    pub horizon_r: f64,
    pub photon_prograde_r: f64,
    pub photon_retrograde_r: f64,
    pub time_dilation: f64,
    pub orbital_velocity_c: f64,
    pub shadow_angular_deg: f64,
}

pub fn compute_kerr_telemetry(
    spin: f64,
    radius_euclidean: f64,
    elevation_rad: f64,
) -> KerrTelemetry {
    let a = if spin.is_finite() {
        spin.clamp(0.0, 0.998)
    } else {
        0.0
    };
    let a2 = a * a;
    let horizon_r = 1.0 + (1.0 - a2).max(0.0).sqrt();

    let one_minus_a2 = (1.0 - a2).max(0.0);
    let z1 = 1.0 + one_minus_a2.cbrt() * ((1.0 + a).cbrt() + (1.0 - a).max(0.0).cbrt());
    let z2 = (3.0 * a2 + z1 * z1).sqrt();
    let isco_r = 3.0 + z2 - ((3.0 - z1) * (3.0 + z1 + 2.0 * z2)).max(0.0).sqrt();

    let photon_prograde_r = 2.0 * (1.0 + ((2.0 / 3.0) * (-a).clamp(-1.0, 1.0).acos()).cos());
    let photon_retrograde_r = 2.0 * (1.0 + ((2.0 / 3.0) * a.clamp(-1.0, 1.0).acos()).cos());

    let big_r = radius_euclidean.max(horizon_r + 0.02);
    let y = big_r * elevation_rad.sin();
    let u = big_r * big_r - a2;
    let r2 = 0.5 * (u + (u * u + 4.0 * a2 * y * y).max(0.0).sqrt());
    let r = r2.sqrt().max(horizon_r + 0.02);

    let cos_theta = (y / r).clamp(-1.0, 1.0);
    let sin2_theta = (1.0 - cos_theta * cos_theta).max(0.0);

    let sigma = r * r + a2 * cos_theta * cos_theta;
    let delta = (r * r - 2.0 * r + a2).max(1e-5);
    let big_a = (r * r + a2) * (r * r + a2) - a2 * delta * sin2_theta;

    let alpha_zamo = ((sigma * delta) / big_a.max(1e-6)).clamp(1e-6, 1.0).sqrt();
    let time_dilation = 1.0 / alpha_zamo;

    let r_orb = r.max(photon_prograde_r + 1e-3);
    let r_orb2 = r_orb * r_orb;
    let delta_eq = (r_orb2 - 2.0 * r_orb + a2).max(1e-6);
    let a_eq = (r_orb2 + a2) * (r_orb2 + a2) - a2 * delta_eq;
    let omega_kepler = 1.0 / (r_orb.powf(1.5) + a);
    let omega_frame = (2.0 * a * r_orb) / a_eq.max(1e-6);
    let orbital_velocity_c =
        ((a_eq / (r_orb2 * delta_eq.sqrt())) * (omega_kepler - omega_frame)).clamp(0.0, 0.9999);

    let b_crit_mean = 3.0 * 3.0_f64.sqrt() * (1.0 - 0.065 * a2);
    let sin_half_shadow = ((b_crit_mean * alpha_zamo) / r).clamp(0.0, 1.0);
    let mut half_angle_rad = sin_half_shadow.asin();
    if r < 3.0 && a < 0.5 {
        half_angle_rad = std::f64::consts::PI - half_angle_rad;
    }
    let shadow_angular_deg = 2.0 * half_angle_rad * (180.0 / std::f64::consts::PI);

    KerrTelemetry {
        r_over_m: r,
        r_over_rs: r * 0.5,
        isco_r,
        horizon_r,
        photon_prograde_r,
        photon_retrograde_r,
        time_dilation,
        orbital_velocity_c,
        shadow_angular_deg,
    }
}

pub fn format_thousands(n: i32) -> String {
    let neg = n < 0;
    let s = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if neg {
        out.push('-');
    }
    out.chars().rev().collect()
}
