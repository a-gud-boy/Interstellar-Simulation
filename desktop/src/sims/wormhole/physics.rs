use std::f32::consts::PI;

pub(super) const DEG2RAD: f32 = PI / 180.0;

pub(super) const MIN_L: f32 = -35.0;
pub(super) const MAX_L: f32 = 35.0;
pub(super) const MIN_ELEVATION: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_ELEVATION: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_LOOK_PITCH: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_LOOK_PITCH: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_ROLL: f32 = -90.0 * DEG2RAD;
pub(super) const MAX_ROLL: f32 = 90.0 * DEG2RAD;
pub(super) const MIN_FOV: f32 = 22.0 * DEG2RAD;
pub(super) const MAX_FOV: f32 = 85.0 * DEG2RAD;

pub(super) const SPRING_OMEGA: f32 = 13.5;
pub(super) const AUTO_ORBIT_SPEED: f32 = 0.045;
pub(super) const AUTO_BREATH_AMP: f32 = 0.010;
pub(super) const AUTO_BREATH_FREQ: f32 = 0.22;
pub(super) const INTERACTION_COOLDOWN: f32 = 2.4;

pub fn eval_wormhole_r(l: f64, metric_type: i32, rho: f64, a: f64, big_m: f64) -> f64 {
    if metric_type == 1 {
        return (rho * rho + l * l).sqrt();
    }
    let abs_l = l.abs();
    if abs_l <= a {
        return rho;
    }
    let x = (2.0 * (abs_l - a)) / (std::f64::consts::PI * big_m.max(1e-6));
    rho + big_m * (x * x.atan() - 0.5 * (1.0 + x * x).ln())
}

pub struct WormholeTelemetry {
    pub l: f64,
    pub r_of_l: f64,
    pub drdl: f64,
    pub region: &'static str,
    pub throat_radius: f64,
    pub apparent_throat_deg: f64,
}

pub fn compute_wormhole_telemetry(
    metric_type: i32,
    throat_radius: f64,
    throat_length: f64,
    lensing_width: f64,
    l_val: f64,
) -> WormholeTelemetry {
    let l = if l_val.is_finite() { l_val } else { 0.0 };
    let rho = throat_radius.max(0.25);
    let a = throat_length.max(0.0);
    let big_m = lensing_width.max(0.05);

    let (r_of_l, drdl) = if metric_type == 1 {
        let r = (rho * rho + l * l).sqrt();
        (r, l / r.max(1e-8))
    } else {
        let abs_l = l.abs();
        if abs_l <= a {
            (rho, 0.0)
        } else {
            let x = (2.0 * (abs_l - a)) / (std::f64::consts::PI * big_m);
            let r = rho + big_m * (x * x.atan() - 0.5 * (1.0 + x * x).ln());
            let sign_l = if l >= 0.0 { 1.0 } else { -1.0 };
            let slope = sign_l * (2.0 / std::f64::consts::PI) * x.atan();
            (r, slope)
        }
    };

    let throat_boundary = if metric_type == 0 { a.max(0.35) } else { 0.35 };
    let region = if l.abs() <= throat_boundary {
        "Throat"
    } else if l > 0.0 {
        "Universe A"
    } else {
        "Universe B"
    };

    let sin_half = (rho / r_of_l.max(1e-6)).clamp(0.0, 1.0);
    let apparent_throat_deg = 2.0 * sin_half.asin() * (180.0 / std::f64::consts::PI);

    WormholeTelemetry {
        l,
        r_of_l,
        drdl,
        region,
        throat_radius: rho,
        apparent_throat_deg,
    }
}
