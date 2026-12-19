pub(super) const DEG2RAD: f32 = std::f32::consts::PI / 180.0;

const C_MS: f64 = 299792458.0;
const G0_MS2: f64 = 9.80665;
const SECONDS_PER_YEAR: f64 = 31557600.0;
const ACCEL_1G_PER_YR: f64 = (G0_MS2 * SECONDS_PER_YEAR) / C_MS;
const T_CMB_K: f64 = 2.7255;
pub(super) const MAX_RAPIDITY: f64 = 7.65;
const BRACHISTOCHRONE_HALF_TAU_BASE_YR: f64 = 3.2;
pub(super) const FLIGHT_PERIOD_Z: f32 = 34.0 * 16.0;

pub(super) const MIN_LOOK_PITCH: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_LOOK_PITCH: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_ROLL: f32 = -90.0 * DEG2RAD;
pub(super) const MAX_ROLL: f32 = 90.0 * DEG2RAD;
pub(super) const MIN_FOV: f32 = 8.0 * DEG2RAD;
pub(super) const MAX_FOV: f32 = 95.0 * DEG2RAD;

pub(super) const SPRING_OMEGA: f32 = 13.5;
pub(super) const AUTO_PAN_YAW_AMP: f32 = 18.0 * DEG2RAD;
pub(super) const AUTO_PAN_PITCH_AMP: f32 = 5.0 * DEG2RAD;
pub(super) const AUTO_PAN_YAW_FREQ: f32 = 0.24;
pub(super) const AUTO_PAN_PITCH_FREQ: f32 = 0.37;
pub(super) const INTERACTION_COOLDOWN: f32 = 2.4;

#[derive(Clone, Copy, Debug)]
pub struct Kinematics {
    pub rapidity: f64,
    pub beta: f64,
    pub gamma: f64,
    pub one_minus_beta: f64,
    pub doppler_fwd: f64,
    pub doppler_aft: f64,
    pub headlight_half_angle_deg: f64,
    pub terrell_rotation_deg: f64,
}

pub fn kinematics_from_rapidity(rapidity: f64) -> Kinematics {
    let eta = rapidity.clamp(0.0, MAX_RAPIDITY);
    let beta = eta.tanh();
    let gamma = eta.cosh();
    let one_minus_beta = (-eta).exp() / gamma;
    let doppler_fwd = eta.exp();
    let doppler_aft = (-eta).exp();
    let headlight_half_angle_deg = beta.clamp(-1.0, 1.0).acos().to_degrees();
    let terrell_rotation_deg = beta.clamp(-1.0, 1.0).asin().to_degrees();
    Kinematics {
        rapidity: eta,
        beta,
        gamma,
        one_minus_beta,
        doppler_fwd,
        doppler_aft,
        headlight_half_angle_deg,
        terrell_rotation_deg,
    }
}

#[derive(Clone, Debug)]
pub struct StarflightTelemetry {
    pub effective_rapidity: f64,
    pub eff_beta: f64,
    pub eff_gamma: f64,
    pub eff_one_minus_beta: f64,
    pub true_rapidity: f64,
    pub true_beta: f64,
    pub true_gamma: f64,
    pub true_doppler_fwd: f64,
    pub true_doppler_aft: f64,
    pub cmb_peak_temp_k: f64,
    pub coord_time_yr: f64,
    pub distance_ly: f64,
    pub visual_pace: f64,
    pub phase_label: &'static str,
    pub aberration_strength: f64,
}

fn compute_brachistochrone_full(
    proper_time_yr: f64,
    accel_g: f64,
) -> (f64, f64, f64, &'static str) {
    let tau = proper_time_yr.max(0.0);
    let safe_accel = accel_g.max(0.05);
    let half_tau = (BRACHISTOCHRONE_HALF_TAU_BASE_YR / safe_accel).max(0.25);
    let alpha = safe_accel * ACCEL_1G_PER_YR;

    let integrate_half_leg = |dur: f64| -> (f64, f64) {
        let d = dur.max(0.0);
        let tau_cap = MAX_RAPIDITY / alpha;
        if d <= tau_cap {
            let eta = alpha * d;
            (eta.sinh() / alpha, (eta.cosh() - 1.0) / alpha)
        } else {
            let coast = d - tau_cap;
            (
                MAX_RAPIDITY.sinh() / alpha + MAX_RAPIDITY.cosh() * coast,
                (MAX_RAPIDITY.cosh() - 1.0) / alpha + MAX_RAPIDITY.sinh() * coast,
            )
        }
    };

    let (full_half_t, full_half_x) = integrate_half_leg(half_tau);
    if tau <= 0.0 {
        return (0.0, 0.0, 0.0, "accel");
    }

    let n_full_half = (tau / half_tau).floor() as i64;
    let tau_in_half = (tau - (n_full_half as f64) * half_tau).max(0.0);
    let is_odd_half = (n_full_half % 2) == 1;

    let (phase, tau_leg, partial_t, partial_x) = if tau_in_half == 0.0 && is_odd_half {
        ("accel", half_tau, 0.0, 0.0)
    } else if is_odd_half {
        let rem_tau = (half_tau - tau_in_half).max(0.0);
        let (rem_t, rem_x) = integrate_half_leg(rem_tau);
        ("decel", rem_tau, full_half_t - rem_t, full_half_x - rem_x)
    } else {
        let (prog_t, prog_x) = integrate_half_leg(tau_in_half);
        ("accel", tau_in_half, prog_t, prog_x)
    };

    let rapidity = (alpha * tau_leg).min(MAX_RAPIDITY);
    let coord_time_yr = (n_full_half as f64) * full_half_t + partial_t;
    let distance_ly = (n_full_half as f64) * full_half_x + partial_x;
    (rapidity, coord_time_yr, distance_ly, phase)
}

pub fn compute_brachistochrone_rapidity_and_coord_time(
    proper_time_yr: f64,
    accel_g: f64,
) -> (f64, f64, &'static str) {
    let (rapidity, coord_time_yr, _, phase) = compute_brachistochrone_full(proper_time_yr, accel_g);
    (rapidity, coord_time_yr, phase)
}

#[allow(clippy::too_many_arguments)]
pub fn compute_starflight_telemetry(
    flight_mode: i32,
    rapidity_state: f64,
    proper_accel_g: f64,
    proper_time_yr: f64,
    aberration_mode: i32,
    cmb_temp_scale: f64,
) -> StarflightTelemetry {
    let safe_accel = proper_accel_g.clamp(0.05, 20.0);
    let tau = proper_time_yr.max(0.0);
    let (rapidity, coord_time_yr, distance_ly, phase_label) = if flight_mode == 1 {
        compute_brachistochrone_full(tau, safe_accel)
    } else {
        let eta = rapidity_state.clamp(0.0, MAX_RAPIDITY);
        (eta, tau * eta.cosh(), tau * eta.sinh(), "cruise")
    };

    let aberration_strength = if aberration_mode == 0 { 0.0 } else { 1.0 };
    let effective_rapidity = if aberration_mode == 0 { 0.0 } else { rapidity };
    let eff_kin = kinematics_from_rapidity(effective_rapidity);
    let true_kin = kinematics_from_rapidity(rapidity);
    let visual_pace = 1.6 + (11.5 * true_kin.rapidity.min(3.5)) / 3.5 + 0.8 * true_kin.beta;
    let scale = cmb_temp_scale.max(0.1);

    StarflightTelemetry {
        effective_rapidity: eff_kin.rapidity,
        eff_beta: eff_kin.beta,
        eff_gamma: eff_kin.gamma,
        eff_one_minus_beta: eff_kin.one_minus_beta,
        true_rapidity: true_kin.rapidity,
        true_beta: true_kin.beta,
        true_gamma: true_kin.gamma,
        true_doppler_fwd: true_kin.doppler_fwd,
        true_doppler_aft: true_kin.doppler_aft,
        cmb_peak_temp_k: T_CMB_K * scale * eff_kin.doppler_fwd,
        coord_time_yr,
        distance_ly,
        visual_pace,
        phase_label,
        aberration_strength,
    }
}
