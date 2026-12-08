use std::f32::consts::PI;

pub(super) const DEG2RAD: f32 = PI / 180.0;

pub(super) const MIN_DISTANCE: f32 = 0.0;
pub(super) const MAX_DISTANCE: f32 = 32.0;
pub(super) const MAX_PIVOT_RADIUS: f32 = 24.0;
pub(super) const MIN_ELEVATION: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_ELEVATION: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_LOOK_PITCH: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_LOOK_PITCH: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_ROLL: f32 = -90.0 * DEG2RAD;
pub(super) const MAX_ROLL: f32 = 90.0 * DEG2RAD;
pub(super) const MIN_FOV: f32 = 24.0 * DEG2RAD;
pub(super) const MAX_FOV: f32 = 90.0 * DEG2RAD;

pub(super) const SPRING_OMEGA: f32 = 13.5;
pub(super) const AUTO_ORBIT_SPEED: f32 = 0.042;
pub(super) const AUTO_BREATH_AMP: f32 = 0.010;
pub(super) const AUTO_BREATH_FREQ: f32 = 0.20;
pub(super) const INTERACTION_COOLDOWN: f32 = 2.4;

pub(super) const XI_0: f64 = 1.1517;
pub(super) const E0_ERG: f64 = 1.0e51;
pub(super) const M_H_G: f64 = 1.6735575e-24;
pub(super) const MU_IONIZED: f64 = 0.61;
pub(super) const RHO0_CGS: f64 = 1.0 * 1.4 * 1.6735575e-24;
pub(super) const M_EJ_G: f64 = 3.0 * 1.98847e33;
pub(super) const LY_CM: f64 = 9.4607304725808e17;
pub(super) const LY_TO_AU: f64 = 63241.077;
pub(super) const YR_S: f64 = 31557600.0;
pub(super) const K_B: f64 = 1.380649e-16;
pub(super) const INV_4_PI: f64 = 1.0 / (4.0 * std::f64::consts::PI);

pub const AGE_MIN_YR: f64 = 0.0005;
pub const AGE_MAX_YR: f64 = 18000.0;
pub const REMNANT_LUT_SIZE: u32 = 80;
pub(super) const REMNANT_LUT_HALF_EXTENT_NORM: f32 = 1.50;
pub(super) const EVOLVE_DURATION_SEC: f32 = 22.0;
pub(super) const EVOLVE_END_AGE_YR: f64 = 12000.0;

pub fn age_to_norm(age_years: f64) -> f64 {
    let age = age_years.clamp(AGE_MIN_YR, AGE_MAX_YR);
    ((age / AGE_MIN_YR).ln() / (AGE_MAX_YR / AGE_MIN_YR).ln()).clamp(0.0, 1.0)
}

pub fn norm_to_age(norm: f64) -> f64 {
    let t = norm.clamp(0.0, 1.0);
    AGE_MIN_YR * (AGE_MAX_YR / AGE_MIN_YR).powf(t)
}

pub struct SedovTaylorEval {
    pub age_years: f64,
    pub shock_radius_ly: f64,
    pub expansion_velocity_kms: f64,
    pub shock_temp_k: f64,
    pub world_shock_radius: f64,
    pub shock_age_norm: f64,
    pub regime_label: &'static str,
}

pub fn eval_sedov_taylor(age_years: f64) -> SedovTaylorEval {
    let age_yr = age_years.max(1e-4);
    let t_sec = age_yr * YR_S;
    let v_ej = ((2.0 * E0_ERG) / M_EJ_G).sqrt();
    let r_free = v_ej * t_sec;
    let r_st = XI_0 * ((E0_ERG * t_sec * t_sec) / RHO0_CGS).powf(0.2);

    let r_free2 = r_free * r_free;
    let r_st2 = r_st * r_st;
    let denom2 = (r_free2 + r_st2).max(1e-30);
    let r_shock_cm = (r_free * r_st) / denom2.sqrt();
    let v_shock_cms = (r_shock_cm / t_sec) * ((r_st2 + 0.4 * r_free2) / denom2);

    let shock_radius_ly = r_shock_cm / LY_CM;
    let expansion_velocity_kms = v_shock_cms / 1.0e5;
    let shock_temp_k = (3.0 / 16.0) * ((MU_IONIZED * M_H_G) / K_B) * v_shock_cms * v_shock_cms;
    let shock_age_norm = age_to_norm(age_yr);
    let world_shock_radius = (1.55 + 3.05 * shock_age_norm.powf(0.72)).clamp(1.55, 4.65);

    let ratio = r_free / r_st.max(1.0);
    let regime_label = if age_yr < 0.05 {
        "Shock Breakout"
    } else if ratio < 0.65 {
        "Free Expansion"
    } else if ratio < 1.65 {
        "Transition"
    } else {
        "Sedov–Taylor"
    };

    SedovTaylorEval {
        age_years: age_yr,
        shock_radius_ly,
        expansion_velocity_kms,
        shock_temp_k,
        world_shock_radius,
        shock_age_norm,
        regime_label,
    }
}

pub fn eval_hg(cos_theta: f64, g: f64) -> f64 {
    let gc = g.clamp(-0.95, 0.95);
    let mu = cos_theta.clamp(-1.0, 1.0);
    let denom = (1.0 + gc * gc - 2.0 * gc * mu).max(1e-4);
    ((1.0 - gc * gc) * INV_4_PI) / (denom * denom.sqrt())
}

pub fn eval_dual_hg(cos_theta: f64, g: f64) -> f64 {
    let g1 = g.clamp(-0.95, 0.95);
    let g2 = (-0.35 * g1).clamp(-0.55, 0.55);
    0.82 * eval_hg(cos_theta, g1) + 0.18 * eval_hg(cos_theta, g2)
}

pub(super) fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(super) fn gaussian(x: f64, center: f64, width: f64) -> f64 {
    let u = (x - center) / width.max(1e-4);
    (-(u * u).min(40.0)).exp()
}

pub struct SupernovaTelemetry {
    pub shock_radius_ly: f64,
    pub expansion_velocity_kms: f64,
    pub optical_depth: f64,
    pub central_temp_k: f64,
    pub world_shock_radius: f64,
    pub shock_age_norm: f64,
    pub regime_label: &'static str,
    pub palette_label: &'static str,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_supernova_telemetry(
    shock_age: f64,
    dust_opacity: f64,
    bok_density: f64,
    cavity_glow: f64,
    shell_thickness: f64,
    emission_gain: f64,
    star_luminosity: f64,
    palette_mode: i32,
) -> SupernovaTelemetry {
    let st = eval_sedov_taylor(shock_age);
    let r_max = st.world_shock_radius * 1.68;
    let steps = 64;
    let dr = r_max / steps as f64;
    let dust_op = dust_opacity.clamp(0.0, 3.0);
    let bok = bok_density.clamp(0.0, 2.5);
    let cav = cavity_glow.clamp(0.0, 3.0);
    let thick = shell_thickness.clamp(0.3, 2.5);
    let gain = emission_gain.clamp(0.1, 3.0);

    let mut optical_depth = 0.0_f64;
    for i in 0..steps {
        let r = (i as f64 + 0.5) * dr;
        let u = (r / st.world_shock_radius.max(1e-4)).max(0.0);
        let pwn_cavity = smoothstep(0.04, 0.16, u) * (1.0 - smoothstep(0.32, 0.58, u)) * cav;
        let oiii = gaussian(u, 0.68, 0.16 * thick);
        let h_alpha = gaussian(u, 0.92, 0.14 * thick);
        let sii = gaussian(u, 1.04, 0.10 * thick);
        let dust_env = smoothstep(0.76, 1.00, u) * (1.0 - smoothstep(1.22, 1.44, u)) * dust_op;
        let bok_env = smoothstep(0.82, 1.02, u) * (1.0 - smoothstep(1.18, 1.38, u)) * dust_op * bok;
        let gas = (0.14 * pwn_cavity + 0.45 * oiii + 0.85 * h_alpha + 0.58 * sii) * gain;
        let sigma_scat = 0.06 * gas + 0.36 * dust_env + 0.38 * bok_env;
        let sigma_abs = 0.02 * gas + 0.24 * dust_env + 0.52 * bok_env;
        optical_depth += (sigma_scat + sigma_abs) * dr;
    }

    let star_lum = star_luminosity.clamp(0.05, 5.0);
    let central_temp_k =
        125000.0 * (1000.0 / st.age_years.max(0.002)).powf(0.14) * star_lum.powf(0.25);

    let palette_label = match palette_mode {
        0 => "Hubble SHO",
        2 => "Chandra / JWST",
        _ => "True Color",
    };

    SupernovaTelemetry {
        shock_radius_ly: st.shock_radius_ly,
        expansion_velocity_kms: st.expansion_velocity_kms,
        optical_depth,
        central_temp_k,
        world_shock_radius: st.world_shock_radius,
        shock_age_norm: st.shock_age_norm,
        regime_label: st.regime_label,
        palette_label,
    }
}

pub(super) struct LifecycleMorphology {
    pub(super) bipolar_power: f32,
    pub(super) jet_power: f32,
    pub(super) ring_strength: f32,
    pub(super) curtain_weight: f32,
    pub(super) dust_opacity: f32,
    pub(super) bok_density: f32,
    pub(super) star_luminosity: f32,
    pub(super) cavity_glow: f32,
    pub(super) filament_contrast: f32,
    pub(super) shell_thickness: f32,
    pub(super) emission_gain: f32,
}

pub(super) fn eval_lifecycle_morphology(age_years: f64) -> LifecycleMorphology {
    let n = age_to_norm(age_years);
    let w_break = 1.0 - smoothstep(0.08, 0.34, n);
    let w_ring = smoothstep(0.18, 0.52, n) * (1.0 - smoothstep(0.66, 0.80, n));
    let w_crab = smoothstep(0.68, 0.82, n) * (1.0 - smoothstep(0.88, 0.95, n));
    let w_veil = smoothstep(0.88, 0.97, n);
    let w_rem = 1.0 - w_break - w_ring - w_crab - w_veil;

    let bipolar_power =
        (0.95 * w_break + 1.35 * w_ring + 0.55 * w_crab + 0.35 * w_veil + 0.65 * w_rem)
            .clamp(0.25, 1.6) as f32;
    let jet_power = (1.65 * w_break
        + 0.55 * smoothstep(0.28, 0.60, n) * (1.0 - smoothstep(0.68, 0.88, n))
        + 0.85 * w_crab)
        .clamp(0.0, 1.8) as f32;
    let ring_strength = (1.30 * w_break + 1.85 * w_ring + 0.20 * w_crab).clamp(0.0, 2.0) as f32;
    let curtain_weight = (0.15 * w_ring + 0.15 * w_crab + 1.0 * w_veil).clamp(0.0, 1.0) as f32;

    let star_luminosity =
        (2.35 + (0.65 - 2.35) * smoothstep(0.10, 0.96, n) + 0.55 * w_crab).clamp(0.5, 2.5) as f32;
    let cavity_glow = (1.15 * w_break + 0.85 * w_ring + 1.35 * w_crab + 0.25 * w_veil + 0.7 * w_rem)
        .clamp(0.2, 1.8) as f32;
    let dust_opacity =
        (0.45 * w_break + 0.58 * w_ring + 0.55 * w_crab + 0.25 * w_veil + 0.50 * w_rem)
            .clamp(0.2, 1.2) as f32;
    let bok_density =
        (0.35 * w_break + 0.45 * w_ring + 0.48 * w_crab + 0.15 * w_veil + 0.40 * w_rem)
            .clamp(0.1, 1.0) as f32;
    let filament_contrast = (1.35 + 0.28 * smoothstep(0.45, 0.96, n)).clamp(1.1, 1.7) as f32;
    let shell_thickness = (0.95 + (0.58 - 0.95) * smoothstep(0.70, 0.97, n)).clamp(0.5, 1.2) as f32;
    let emission_gain = (1.20 + 0.15 * smoothstep(0.75, 0.97, n)).clamp(1.0, 1.5) as f32;

    LifecycleMorphology {
        bipolar_power,
        jet_power,
        ring_strength,
        curtain_weight,
        dust_opacity,
        bok_density,
        star_luminosity,
        cavity_glow,
        filament_contrast,
        shell_thickness,
        emission_gain,
    }
}
