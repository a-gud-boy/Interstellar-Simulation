use std::f32::consts::PI;

pub(super) const DEG2RAD: f32 = PI / 180.0;
pub(super) const RAD2DEG: f32 = 180.0 / PI;

pub(super) const MIN_RADIUS: f32 = 5.0;
pub(super) const MAX_RADIUS: f32 = 95.0;
pub(super) const MIN_ELEVATION: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_ELEVATION: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_ROLL: f32 = -90.0 * DEG2RAD;
pub(super) const MAX_ROLL: f32 = 90.0 * DEG2RAD;
pub(super) const MIN_FOV: f32 = 22.0 * DEG2RAD;
pub(super) const MAX_FOV: f32 = 85.0 * DEG2RAD;

pub(super) const SPRING_OMEGA: f32 = 13.5;
pub(super) const AUTO_ORBIT_SPEED: f32 = 0.042;
pub(super) const AUTO_BREATH_AMP: f32 = 0.009;
pub(super) const AUTO_BREATH_FREQ: f32 = 0.22;
pub(super) const INTERACTION_COOLDOWN: f32 = 2.4;

pub(super) const TIDAL_SIZE: u32 = 384;

const CLAMP_MIN_Q: f64 = 0.05;
const CLAMP_MAX_Q: f64 = 1.0;
const CLAMP_MIN_SEP: f64 = 1.4;
const CLAMP_MAX_SEP: f64 = 24.0;
const FIDUCIAL_TOTAL_MASS_SEC: f64 = 2.9553e-4;
const RINGDOWN_DURATION_SEC: f64 = 1.8;
const PLUNGE_SEP_THRESHOLD: f64 = 1.65;

pub fn eggleton_roche_radius(d: f64, m_self: f64, m_other: f64) -> f64 {
    if m_self <= 0.0 {
        return 0.0;
    }
    if m_other <= 0.0 {
        return d;
    }
    let q = m_self / m_other;
    let q13 = q.cbrt();
    let q23 = q13 * q13;
    d * ((0.49 * q23) / (0.6 * q23 + (1.0 + q13).ln()))
}

pub fn peters_mathews_rate(d: f64, eta: f64) -> f64 {
    let safe_d = d.max(1.0);
    -(64.0 / 5.0) * (eta / (safe_d * safe_d * safe_d))
}

pub fn peters_mathews_time_to_merger(d: f64, eta: f64) -> f64 {
    let safe_d = d.max(0.0);
    let safe_eta = eta.max(1e-8);
    (5.0 / (256.0 * safe_eta)) * safe_d.powi(4)
}

#[derive(Clone, Debug)]
pub struct BinaryState {
    pub q: f64,
    pub d: f64,
    pub m1: f64,
    pub m2: f64,
    pub eta: f64,
    pub chirp_mass: f64,
    pub omega: f64,
    pub gw_wave_omega: f64,
    pub v_orbital_c: f64,
    pub f_gw_dimless: f64,
    pub f_gw_hz: f64,
    pub phase_rad: f64,
    pub gw_phase_rad: f64,
    pub c1: [f64; 3],
    pub c2: [f64; 3],
    pub v1: [f64; 3],
    pub v2: [f64; 3],
    pub r_h1: f64,
    pub r_h2: f64,
    pub phi_saddle: f64,
    pub roche_l1: f64,
    pub roche_l2: f64,
    pub r_cavity: f64,
    pub time_to_merger_m: f64,
    pub ringdown_factor: f64,
}

pub fn compute_binary_state(mass_ratio: f64, separation: f64, phase_rad: f64) -> BinaryState {
    let q = mass_ratio.clamp(CLAMP_MIN_Q, CLAMP_MAX_Q);
    let d = separation.clamp(CLAMP_MIN_SEP, CLAMP_MAX_SEP);

    let m1 = 1.0 / (1.0 + q);
    let m2 = q / (1.0 + q);
    let eta = m1 * m2;
    let chirp_mass = eta.max(0.0).powf(0.6);

    let sqrt_d = d.sqrt();
    let omega = 1.0 / (d * sqrt_d + 0.5 * (3.0 - eta) * sqrt_d);
    let v_orbital_c = omega.cbrt().min(0.99);

    let f_gw_dimless = omega / std::f64::consts::PI;
    let f_gw_hz = f_gw_dimless / FIDUCIAL_TOTAL_MASS_SEC;
    let gw_phase_rad = 2.0 * phase_rad;
    let gw_wave_omega = (omega * 2.8).clamp(0.10, 0.42);

    let r1 = m2 * d;
    let r2 = m1 * d;
    let c_phi = phase_rad.cos();
    let s_phi = phase_rad.sin();

    let c1 = [-r1 * c_phi, 0.0, r1 * s_phi];
    let c2 = [r2 * c_phi, 0.0, -r2 * s_phi];
    let v1 = [omega * c1[2], 0.0, -omega * c1[0]];
    let v2 = [omega * c2[2], 0.0, -omega * c2[0]];

    let r_h1 = 0.5 * m1;
    let r_h2 = 0.5 * m2;
    let phi_saddle = (1.0 + 2.0 * eta.max(0.0).sqrt()) / (2.0 * d);
    let roche_l1 = eggleton_roche_radius(d, m1, m2);
    let roche_l2 = eggleton_roche_radius(d, m2, m1);
    let r_cavity = d * (1.65 + 0.55 * (4.0 * eta).max(0.0).sqrt());

    BinaryState {
        q,
        d,
        m1,
        m2,
        eta,
        chirp_mass,
        omega,
        gw_wave_omega,
        v_orbital_c,
        f_gw_dimless,
        f_gw_hz,
        phase_rad,
        gw_phase_rad,
        c1,
        c2,
        v1,
        v2,
        r_h1,
        r_h2,
        phi_saddle,
        roche_l1,
        roche_l2,
        r_cavity,
        time_to_merger_m: peters_mathews_time_to_merger(d, eta.max(1e-4)),
        ringdown_factor: 0.0,
    }
}

#[derive(Clone, Debug)]
pub struct OrbitState {
    pub current_sep: f64,
    pub phase: f64,
    pub in_ringdown: bool,
    pub ringdown_timer: f64,
    pub ringdown_factor: f64,
}

pub fn step_binary_orbit(
    orbit: &mut OrbitState,
    mass_ratio: f64,
    target_separation: f64,
    inspiral_mode: i32,
    time_warp: f64,
    dt_sec: f64,
) {
    let tw = time_warp.clamp(0.0, 4.0);
    let dt = dt_sec.max(0.0);
    let geo_dt = dt * 15.0 * tw;
    let target_sep = target_separation.clamp(CLAMP_MIN_SEP, CLAMP_MAX_SEP);

    let q = mass_ratio.clamp(CLAMP_MIN_Q, CLAMP_MAX_Q);
    let m1 = 1.0 / (1.0 + q);
    let m2 = q / (1.0 + q);
    let eta = m1 * m2;

    if inspiral_mode == 1 {
        if orbit.in_ringdown {
            orbit.ringdown_timer += dt * tw;
            let u = (orbit.ringdown_timer / RINGDOWN_DURATION_SEC).clamp(0.0, 1.0);
            orbit.ringdown_factor = (std::f64::consts::PI * u).sin();
            let bin = compute_binary_state(q, PLUNGE_SEP_THRESHOLD, orbit.phase);
            orbit.phase = (orbit.phase + bin.omega * geo_dt) % (2.0 * std::f64::consts::PI);
            if orbit.ringdown_timer >= RINGDOWN_DURATION_SEC {
                orbit.in_ringdown = false;
                orbit.ringdown_timer = 0.0;
                orbit.ringdown_factor = 0.0;
                orbit.current_sep = target_sep;
            }
        } else {
            let d0 = orbit.current_sep.clamp(PLUNGE_SEP_THRESHOLD, CLAMP_MAX_SEP);
            let k1 = peters_mathews_rate(d0, eta) * 0.35;
            let d_mid = (d0 + 0.5 * geo_dt * k1).max(1.2);
            let k2 = peters_mathews_rate(d_mid, eta) * 0.35;
            let d_next = d0 + geo_dt * k2;

            let bin_mid = compute_binary_state(q, d_mid, orbit.phase);
            orbit.phase = (orbit.phase + bin_mid.omega * geo_dt) % (2.0 * std::f64::consts::PI);

            if d_next < PLUNGE_SEP_THRESHOLD {
                orbit.current_sep = PLUNGE_SEP_THRESHOLD;
                orbit.in_ringdown = true;
                orbit.ringdown_timer = 0.0;
                orbit.ringdown_factor = 0.0;
            } else {
                orbit.current_sep = d_next;
            }
        }
    } else {
        orbit.in_ringdown = false;
        orbit.ringdown_timer = 0.0;
        orbit.ringdown_factor = 0.0;
        orbit.current_sep = target_sep;
        let bin = compute_binary_state(q, target_sep, orbit.phase);
        orbit.phase = (orbit.phase + bin.omega * geo_dt) % (2.0 * std::f64::consts::PI);
    }
}
