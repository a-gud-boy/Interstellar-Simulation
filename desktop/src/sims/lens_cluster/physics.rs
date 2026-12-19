pub(super) const DEG2RAD: f32 = std::f32::consts::PI / 180.0;

pub const LENS_MODEL_LABELS: [&str; 3] = ["Point Mass", "SIE Elliptical", "NFW Cluster"];

pub const MASS_PER_ARCSEC2_1E12_MSUN: f64 = 0.2279;
pub const TIME_DELAY_DAYS_PER_ARCSEC2: f64 = 72.24;
pub(super) const POINT_SOFTENING_FRAC: f64 = 0.015;
pub(super) const SIE_CORE_FRAC: f64 = 0.035;
pub(super) const NFW_CORE_FRAC: f64 = 0.04;
pub(super) const NFW_RS_RATIO: f64 = 2.6;
pub(super) const PROC_SUBHALO_BFRAC_BUDGET: f64 = 0.42;
pub(super) const NFW_FOUR_KS: f64 = 1.5588027073065065;

pub const MAX_SUBHALOS: usize = 256;
pub const MAX_CUSTOM_CLUMPS: usize = 32;
pub const MAX_SOURCE_GALAXIES: usize = 32;
pub const LUMINOUS_CATALOG_CAP: usize = 18;
pub const FIELD_GRID_SIZE: u32 = 512;

#[derive(Debug, Clone, Copy)]
pub struct SubhaloDef {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub b_frac: f64,
    pub core_frac: f64,
    pub ellip: f64,
    pub angle_rad: f64,
    pub temp_k: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct CustomClump {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub b_frac: f64,
    pub core_frac: f64,
    pub ellip: f64,
    pub angle_rad: f64,
    pub temp_k: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct SourceGalaxyDef {
    pub x: f64,
    pub y: f64,
    pub scale: f64,
    pub pa_rad: f64,
    pub incl_or_q: f64,
    pub extra: f64,
    pub kind: i32,
    pub weight: f64,
    pub tint: [f64; 3],
    pub temp_k: f64,
}

pub(super) struct Mulberry32 {
    pub(super) state: u32,
}

impl Mulberry32 {
    fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
        t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t))) ^ t;
        let out = t ^ (t >> 14);
        (out as f64) / 4_294_967_296.0
    }
}

pub(super) const SUBHALOS: [SubhaloDef; 6] = [
    SubhaloDef {
        x: -1.25,
        y: 0.72,
        z: 0.45,
        b_frac: 0.24,
        core_frac: 0.14,
        ellip: 0.22,
        angle_rad: 0.42,
        temp_k: 4100.0,
    },
    SubhaloDef {
        x: 1.48,
        y: -0.58,
        z: -0.55,
        b_frac: 0.22,
        core_frac: 0.14,
        ellip: 0.28,
        angle_rad: -0.65,
        temp_k: 3850.0,
    },
    SubhaloDef {
        x: 0.55,
        y: 1.42,
        z: 0.65,
        b_frac: 0.18,
        core_frac: 0.12,
        ellip: 0.18,
        angle_rad: 1.10,
        temp_k: 4350.0,
    },
    SubhaloDef {
        x: -1.62,
        y: -1.05,
        z: -0.40,
        b_frac: 0.20,
        core_frac: 0.13,
        ellip: 0.30,
        angle_rad: -0.25,
        temp_k: 3700.0,
    },
    SubhaloDef {
        x: 2.15,
        y: 1.10,
        z: -0.75,
        b_frac: 0.16,
        core_frac: 0.12,
        ellip: 0.24,
        angle_rad: 0.80,
        temp_k: 4500.0,
    },
    SubhaloDef {
        x: -0.42,
        y: -1.85,
        z: 0.60,
        b_frac: 0.17,
        core_frac: 0.13,
        ellip: 0.20,
        angle_rad: -1.05,
        temp_k: 3950.0,
    },
];

pub fn generate_subhalo_catalog(count: usize) -> Vec<SubhaloDef> {
    let n = count.min(MAX_SUBHALOS);
    let mut out = Vec::with_capacity(n);
    let hero = n.min(SUBHALOS.len());
    out.extend_from_slice(&SUBHALOS[..hero]);
    if n <= SUBHALOS.len() {
        return out;
    }

    let mut rng = Mulberry32::new(0x4c45_4e53);
    let mut raw_proc_sum = 0.0_f64;
    for i in SUBHALOS.len()..n {
        let u_rad = rng.next_f64();
        let angle = rng.next_f64() * std::f64::consts::TAU;
        let z_rand = rng.next_f64();
        let u_mass = rng.next_f64();
        let core_u = rng.next_f64();
        let ellip_u = rng.next_f64();
        let pa_u = rng.next_f64();
        let temp_u = rng.next_f64();

        let r = 0.45 + 3.15 * u_rad.powf(0.72);
        let x = r * angle.cos();
        let y = r * angle.sin();
        let z = (z_rand * 2.0 - 1.0) * 1.15;
        let b_frac = 0.010 + 0.035 * u_mass.powf(2.2);
        raw_proc_sum += b_frac;
        let core_frac = 0.06 + 0.08 * core_u;
        let ellip = 0.08 + 0.28 * ellip_u;
        let angle_rad = (pa_u - 0.5) * std::f64::consts::TAU;
        let temp_k = if i < LUMINOUS_CATALOG_CAP {
            3500.0 + 1200.0 * temp_u
        } else {
            -1.0
        };

        out.push(SubhaloDef {
            x,
            y,
            z,
            b_frac,
            core_frac,
            ellip,
            angle_rad,
            temp_k,
        });
    }
    if raw_proc_sum > PROC_SUBHALO_BFRAC_BUDGET {
        let scale = PROC_SUBHALO_BFRAC_BUDGET / raw_proc_sum;
        for sh in out.iter_mut().skip(hero) {
            sh.b_frac *= scale;
        }
    }
    out
}

pub fn generate_source_galaxy_catalog() -> Vec<SourceGalaxyDef> {
    let mut catalog = vec![
        SourceGalaxyDef {
            x: -0.78,
            y: 0.86,
            scale: 0.72,
            pa_rad: -0.85,
            incl_or_q: 0.56,
            extra: 0.40,
            kind: 0,
            weight: 1.0,
            tint: [0.30, 0.62, 1.48],
            temp_k: 4800.0,
        },
        SourceGalaxyDef {
            x: 0.92,
            y: 0.52,
            scale: 0.44,
            pa_rad: 0.70,
            incl_or_q: 0.58,
            extra: 1.75,
            kind: 1,
            weight: 1.0,
            tint: [1.0, 1.0, 1.0],
            temp_k: 2650.0,
        },
        SourceGalaxyDef {
            x: 0.16,
            y: -0.14,
            scale: 0.42,
            pa_rad: 1.30,
            incl_or_q: 0.72,
            extra: 0.32,
            kind: 0,
            weight: 1.0,
            tint: [0.95, 0.46, 0.78],
            temp_k: 3900.0,
        },
        SourceGalaxyDef {
            x: -3.85,
            y: -2.55,
            scale: 0.78,
            pa_rad: -0.42,
            incl_or_q: 0.55,
            extra: 0.30,
            kind: 2,
            weight: 1.0,
            tint: [0.38, 0.72, 1.35],
            temp_k: 4400.0,
        },
        SourceGalaxyDef {
            x: 4.10,
            y: 2.35,
            scale: 0.62,
            pa_rad: 0.95,
            incl_or_q: 0.74,
            extra: 1.25,
            kind: 3,
            weight: 1.0,
            tint: [1.0, 1.0, 1.0],
            temp_k: 3600.0,
        },
    ];

    let mut rng = Mulberry32::new(0x5352_4347);
    for _i in 5..24 {
        let r = 1.65 + 3.45 * rng.next_f64().sqrt();
        let ang = rng.next_f64() * std::f64::consts::TAU;
        let x = (r * ang.cos()).clamp(-4.85, 4.85);
        let y = (r * ang.sin()).clamp(-4.85, 4.85);
        let is_ellip = rng.next_f64() < 0.38;
        let scale = 0.18 + 0.34 * rng.next_f64();
        let pa_rad = (rng.next_f64() - 0.5) * std::f64::consts::TAU;
        let incl_or_q = 0.45 + 0.45 * rng.next_f64();
        let extra = if is_ellip {
            0.85 + 0.95 * rng.next_f64()
        } else {
            0.18 + 0.42 * rng.next_f64()
        };
        let weight = 0.45 + 0.40 * rng.next_f64();
        let tint_roll = rng.next_f64();
        let tint = if is_ellip {
            [1.0, 1.0, 1.0]
        } else if tint_roll < 0.5 {
            [0.34, 0.68, 1.42]
        } else if tint_roll < 0.8 {
            [0.76, 0.58, 1.28]
        } else {
            [1.15, 0.62, 0.82]
        };
        let temp_k = if is_ellip {
            2700.0 + 1300.0 * rng.next_f64()
        } else {
            3800.0 + 1400.0 * rng.next_f64()
        };

        catalog.push(SourceGalaxyDef {
            x,
            y,
            scale,
            pa_rad,
            incl_or_q,
            extra,
            kind: if is_ellip { 3 } else { 2 },
            weight,
            tint,
            temp_k,
        });
    }
    catalog
}

pub struct NfwFunctions {
    pub g: f64,
    pub f: f64,
    pub h_psi: f64,
}

pub fn eval_nfw_functions(raw_x: f64) -> NfwFunctions {
    let x = raw_x.max(1e-4);
    let ln_half_x = (0.5 * x).ln();
    let d = x - 1.0;

    let (c, f) = if d.abs() < 0.02 {
        let c_val =
            1.0 + d * (-2.0 / 3.0 + d * (7.0 / 15.0 + d * (-12.0 / 35.0 + d * (83.0 / 315.0))));
        let f_val =
            (2.0 / 3.0 + d * (-7.0 / 15.0 + d * (12.0 / 35.0 - d * (83.0 / 315.0)))) / (2.0 + d);
        (c_val, f_val)
    } else if x < 1.0 {
        let one_minus_x2 = 1.0 - x * x;
        let sq = one_minus_x2.sqrt();
        let c_val = (1.0 / x).acosh() / sq;
        let f_val = (c_val - 1.0) / one_minus_x2;
        (c_val, f_val)
    } else {
        let x2_minus_1 = x * x - 1.0;
        let sq = x2_minus_1.sqrt();
        let c_val = (1.0 / x).acos() / sq;
        let f_val = (1.0 - c_val) / x2_minus_1;
        (c_val, f_val)
    };

    let g = ln_half_x + c;
    let h_psi = ln_half_x * ln_half_x + (x * x - 1.0) * c * c;
    NfwFunctions { g, f, h_psi }
}

#[derive(Default)]
pub(super) struct LensAcc {
    pub(super) psi: f64,
    pub(super) ax: f64,
    pub(super) ay: f64,
    pub(super) psi_xx: f64,
    pub(super) psi_yy: f64,
    pub(super) psi_xy: f64,
}

pub(super) fn add_softened_sie(
    acc: &mut LensAcc,
    tx: f64,
    ty: f64,
    b: f64,
    q: f64,
    s: f64,
    angle_rad: f64,
) {
    let c = angle_rad.cos();
    let si = angle_rad.sin();
    let xp = c * tx + si * ty;
    let yp = -si * tx + c * ty;

    let q_clamped = q.clamp(0.25, 1.0);
    let q2 = q_clamped * q_clamped;
    let qp2 = 1.0 - q2;
    let psi_k = (q2 * (s * s + xp * xp) + yp * yp + 1e-12).sqrt();

    let (axp, ayp, d_psi, pxxp, pyyp, pxyp) = if qp2 < 1e-6 {
        let denom = (psi_k + s).max(1e-7);
        let inv_d = 1.0 / denom;
        let inv_psi = 1.0 / psi_k.max(1e-7);
        let ax = b * xp * inv_d;
        let ay = b * yp * inv_d;
        let dp = b * (psi_k - s - s * (0.5 * denom / s.max(1e-6)).ln());
        let pxx = b * inv_d * (1.0 - xp * xp * inv_psi * inv_d);
        let pyy = b * inv_d * (1.0 - yp * yp * inv_psi * inv_d);
        let pxy = -b * xp * yp * inv_psi * inv_d * inv_d;
        (ax, ay, dp, pxx, pyy, pxy)
    } else {
        let qp = qp2.sqrt();
        let ps = (psi_k + s).max(1e-7);
        let pqs = (psi_k + q2 * s).max(1e-7);
        let b_sqrt_q = b * q_clamped.sqrt();
        let ax = (b_sqrt_q / qp) * ((qp * xp) / ps).atan();
        let ay = (b_sqrt_q / qp) * ((qp * yp) / pqs).clamp(-0.999999, 0.999999).atanh();

        let d_k = (xp * xp + yp * yp + (1.0 + q2) * s * s + 2.0 * s * psi_k).max(1e-9);
        let inv_psi_dk = 1.0 / (psi_k * d_k).max(1e-10);
        let ref_dk = ((1.0 + q2) * s * s + 2.0 * s * q_clamped * s).max(1e-12);
        let dp = xp * ax + yp * ay - 0.5 * b_sqrt_q * s * (d_k / ref_dk).max(1e-12).ln();

        let pxx = b_sqrt_q * (q2 * s * s + yp * yp + s * psi_k) * inv_psi_dk;
        let pyy = b_sqrt_q * (xp * xp + s * s + s * psi_k) * inv_psi_dk;
        let pxy = -b_sqrt_q * xp * yp * inv_psi_dk;
        (ax, ay, dp, pxx, pyy, pxy)
    };

    acc.psi += d_psi;
    acc.ax += c * axp - si * ayp;
    acc.ay += si * axp + c * ayp;

    let c2 = c * c;
    let s2 = si * si;
    let cs = c * si;
    acc.psi_xx += c2 * pxxp - 2.0 * cs * pxyp + s2 * pyyp;
    acc.psi_yy += s2 * pxxp + 2.0 * cs * pxyp + c2 * pyyp;
    acc.psi_xy += cs * (pxxp - pyyp) + (c2 - s2) * pxyp;
}

#[derive(Debug, Clone, Copy)]
pub struct LensField {
    pub psi: f64,
    pub ax: f64,
    pub ay: f64,
    pub psi_xx: f64,
    pub psi_yy: f64,
    pub psi_xy: f64,
    pub kappa: f64,
    pub gamma1: f64,
    pub gamma2: f64,
    pub gamma: f64,
    pub det_a: f64,
    pub lambda_t: f64,
    pub lambda_r: f64,
    pub mu: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn eval_lens_field(
    tx: f64,
    ty: f64,
    lens_model: i32,
    einstein_radius: f64,
    ellipticity: f64,
    ext_shear: f64,
    lens_angle_deg: f64,
    shear_angle_deg: f64,
    subhalo_strength: f64,
) -> LensField {
    eval_lens_field_with_catalog(
        tx,
        ty,
        lens_model,
        einstein_radius,
        ellipticity,
        ext_shear,
        lens_angle_deg,
        shear_angle_deg,
        subhalo_strength,
        SUBHALOS.len(),
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn eval_lens_field_with_catalog(
    tx: f64,
    ty: f64,
    lens_model: i32,
    einstein_radius: f64,
    ellipticity: f64,
    ext_shear: f64,
    lens_angle_deg: f64,
    shear_angle_deg: f64,
    subhalo_strength: f64,
    subhalo_count: usize,
    custom_clumps: &[CustomClump],
) -> LensField {
    let theta_e = einstein_radius.max(0.25);
    let ellip = ellipticity.clamp(0.0, 0.72);
    let shear = ext_shear.clamp(0.0, 0.40);
    let lens_angle_rad = lens_angle_deg.to_radians();
    let shear_angle_rad = shear_angle_deg.to_radians();
    let subhalo = subhalo_strength.clamp(0.0, 3.0);

    let mut acc = LensAcc::default();

    if lens_model == 0 {
        let eps = POINT_SOFTENING_FRAC * theta_e;
        let r2 = tx * tx + ty * ty + eps * eps;
        let te2 = theta_e * theta_e;
        let inv_r2 = 1.0 / r2;
        let inv_r4 = inv_r2 * inv_r2;

        acc.psi += 0.5 * te2 * (r2 / (eps * eps).max(1e-12)).ln();
        acc.ax += te2 * tx * inv_r2;
        acc.ay += te2 * ty * inv_r2;
        acc.psi_xx += te2 * (r2 - 2.0 * tx * tx) * inv_r4;
        acc.psi_yy += te2 * (r2 - 2.0 * ty * ty) * inv_r4;
        acc.psi_xy += -2.0 * te2 * tx * ty * inv_r4;
    } else if lens_model == 1 {
        let q = (1.0 - ellip).clamp(0.25, 1.0);
        let s = SIE_CORE_FRAC * theta_e;
        add_softened_sie(&mut acc, tx, ty, theta_e, q, s, lens_angle_rad);
    } else {
        let c = lens_angle_rad.cos();
        let si = lens_angle_rad.sin();
        let xp = c * tx + si * ty;
        let yp = -si * tx + c * ty;

        let q = (1.0 - ellip).clamp(0.30, 1.0);
        let q2 = q * q;
        let q4 = q2 * q2;
        let rs = NFW_RS_RATIO * theta_e;
        let core = NFW_CORE_FRAC * theta_e;
        let four_ks = NFW_FOUR_KS;

        let r2 = q2 * xp * xp + yp * yp + core * core;
        let r = r2.sqrt();
        let u = r / rs;
        let nfw = eval_nfw_functions(u);

        let psi_norm = 0.5 * four_ks * rs * rs;
        let a1 = four_ks * (nfw.g / (u * u));
        let kappa_rad = 0.5 * four_ks * nfw.f;
        let a2 = (2.0 * (kappa_rad - a1)) / r2.max(1e-9);

        acc.psi += psi_norm * nfw.h_psi;
        let axp = a1 * q2 * xp;
        let ayp = a1 * yp;
        acc.ax += c * axp - si * ayp;
        acc.ay += si * axp + c * ayp;

        let pxxp = q2 * a1 + q4 * xp * xp * a2;
        let pyyp = a1 + yp * yp * a2;
        let pxyp = q2 * xp * yp * a2;

        let c2 = c * c;
        let s2 = si * si;
        let cs = c * si;
        acc.psi_xx += c2 * pxxp - 2.0 * cs * pxyp + s2 * pyyp;
        acc.psi_yy += s2 * pxxp + 2.0 * cs * pxyp + c2 * pyyp;
        acc.psi_xy += cs * (pxxp - pyyp) + (c2 - s2) * pxyp;

        if subhalo > 1e-5 {
            let cluster_scale = theta_e / 2.85;
            let catalog = generate_subhalo_catalog(subhalo_count);
            for sh in &catalog {
                let sx0 = sh.x * cluster_scale;
                let sy0 = sh.y * cluster_scale;
                let b_sh = sh.b_frac * theta_e * subhalo;
                let s_sh = sh.core_frac * theta_e;
                let q_sh = (1.0 - sh.ellip).clamp(0.45, 1.0);
                add_softened_sie(&mut acc, tx - sx0, ty - sy0, b_sh, q_sh, s_sh, sh.angle_rad);
            }
        }
    }

    for clump in custom_clumps.iter().take(MAX_CUSTOM_CLUMPS) {
        let b_c = clump.b_frac * theta_e;
        let s_c = clump.core_frac * theta_e;
        let q_c = (1.0 - clump.ellip).clamp(0.45, 1.0);
        add_softened_sie(
            &mut acc,
            tx - clump.x,
            ty - clump.y,
            b_c,
            q_c,
            s_c,
            clump.angle_rad,
        );
    }

    if shear > 1e-6 {
        let g1 = shear * (2.0 * shear_angle_rad).cos();
        let g2 = shear * (2.0 * shear_angle_rad).sin();
        acc.psi += 0.5 * (g1 * (tx * tx - ty * ty) + 2.0 * g2 * tx * ty);
        acc.ax += g1 * tx + g2 * ty;
        acc.ay += g2 * tx - g1 * ty;
        acc.psi_xx += g1;
        acc.psi_yy -= g1;
        acc.psi_xy += g2;
    }

    let kappa = 0.5 * (acc.psi_xx + acc.psi_yy);
    let gamma1 = 0.5 * (acc.psi_xx - acc.psi_yy);
    let gamma2 = acc.psi_xy;
    let gamma = gamma1.hypot(gamma2);

    let a11 = 1.0 - acc.psi_xx;
    let a22 = 1.0 - acc.psi_yy;
    let a12 = -acc.psi_xy;
    let det_a = a11 * a22 - a12 * a12;
    let lambda_t = 1.0 - kappa - gamma;
    let lambda_r = 1.0 - kappa + gamma;
    let mu = 1.0 / det_a.abs().max(1e-3);

    LensField {
        psi: acc.psi,
        ax: acc.ax,
        ay: acc.ay,
        psi_xx: acc.psi_xx,
        psi_yy: acc.psi_yy,
        psi_xy: acc.psi_xy,
        kappa,
        gamma1,
        gamma2,
        gamma,
        det_a,
        lambda_t,
        lambda_r,
        mu,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn eval_fermat_potential(
    tx: f64,
    ty: f64,
    sx: f64,
    sy: f64,
    lens_model: i32,
    einstein_radius: f64,
    ellipticity: f64,
    ext_shear: f64,
    lens_angle_deg: f64,
    shear_angle_deg: f64,
    subhalo_strength: f64,
) -> f64 {
    let field = eval_lens_field(
        tx,
        ty,
        lens_model,
        einstein_radius,
        ellipticity,
        ext_shear,
        lens_angle_deg,
        shear_angle_deg,
        subhalo_strength,
    );
    let dx = tx - sx;
    let dy = ty - sy;
    0.5 * (dx * dx + dy * dy) - field.psi
}

#[derive(Debug, Clone, Copy)]
pub struct PointMassExact {
    pub u: f64,
    pub theta_plus: f64,
    pub theta_minus: f64,
    pub mu_tot: f64,
    pub mu_plus: f64,
    pub mu_minus: f64,
    pub time_delay_days: f64,
}

pub fn eval_point_mass_exact(u_norm: f64, theta_e: f64) -> PointMassExact {
    let u = u_norm.abs().max(1e-4);
    let sq = (u * u + 4.0).sqrt();
    let theta_plus = 0.5 * theta_e * (u + sq);
    let theta_minus = 0.5 * theta_e * (u - sq);
    let mu_tot = (u * u + 2.0) / (u * sq);
    let mu_plus = 0.5 * (mu_tot + 1.0);
    let mu_minus = 0.5 * (1.0 - mu_tot);
    let d_tau_dimless = 0.5 * u * sq + ((sq + u) / (sq - u)).ln();
    let delta_tau_arcsec2 = theta_e * theta_e * d_tau_dimless;
    PointMassExact {
        u,
        theta_plus,
        theta_minus,
        mu_tot,
        mu_plus,
        mu_minus,
        time_delay_days: TIME_DELAY_DAYS_PER_ARCSEC2 * delta_tau_arcsec2,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LensedImage {
    pub x: f64,
    pub y: f64,
    pub mu: f64,
    pub parity: i32,
    pub tau: f64,
}

pub struct SolvedImages {
    pub is_einstein_ring: bool,
    pub images: Vec<LensedImage>,
    pub total_mag: f64,
    pub time_delay_days: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn solve_lensed_images(
    lens_model: i32,
    einstein_radius: f64,
    ellipticity: f64,
    ext_shear: f64,
    lens_angle_deg: f64,
    shear_angle_deg: f64,
    subhalo_strength: f64,
    source_x: f64,
    source_y: f64,
) -> SolvedImages {
    let theta_e = einstein_radius.max(0.25);
    let sx = source_x;
    let sy = source_y;
    let offset = sx.hypot(sy);

    if lens_model == 0 && ext_shear < 1e-4 && offset < 0.02 * theta_e {
        let u_eff = (offset / theta_e).max(0.015);
        let ex = eval_point_mass_exact(u_eff, theta_e);
        return SolvedImages {
            is_einstein_ring: true,
            images: vec![
                LensedImage {
                    x: theta_e,
                    y: 0.0,
                    mu: ex.mu_plus,
                    parity: 1,
                    tau: eval_fermat_potential(
                        theta_e,
                        0.0,
                        sx,
                        sy,
                        lens_model,
                        theta_e,
                        ellipticity,
                        ext_shear,
                        lens_angle_deg,
                        shear_angle_deg,
                        subhalo_strength,
                    ),
                },
                LensedImage {
                    x: -theta_e,
                    y: 0.0,
                    mu: ex.mu_minus.abs(),
                    parity: -1,
                    tau: eval_fermat_potential(
                        -theta_e,
                        0.0,
                        sx,
                        sy,
                        lens_model,
                        theta_e,
                        ellipticity,
                        ext_shear,
                        lens_angle_deg,
                        shear_angle_deg,
                        subhalo_strength,
                    ),
                },
            ],
            total_mag: ex.mu_tot,
            time_delay_days: 0.0,
        };
    }

    const N: usize = 40;
    let extent = 3.1 * theta_e;
    let step = (2.0 * extent) / (N as f64 - 1.0);
    let mut rx_grid = vec![0.0_f64; N * N];
    let mut ry_grid = vec![0.0_f64; N * N];
    let mut err2_grid = vec![0.0_f64; N * N];

    for iy in 0..N {
        let ty = -extent + (iy as f64) * step;
        for ix in 0..N {
            let tx = -extent + (ix as f64) * step;
            let f = eval_lens_field(
                tx,
                ty,
                lens_model,
                theta_e,
                ellipticity,
                ext_shear,
                lens_angle_deg,
                shear_angle_deg,
                subhalo_strength,
            );
            let rx = tx - f.ax - sx;
            let ry = ty - f.ay - sy;
            let idx = iy * N + ix;
            rx_grid[idx] = rx;
            ry_grid[idx] = ry;
            err2_grid[idx] = rx * rx + ry * ry;
        }
    }

    let mut seeds: Vec<(f64, f64, f64)> = Vec::new();
    for iy in 0..(N - 1) {
        for ix in 0..(N - 1) {
            let i00 = iy * N + ix;
            let i10 = i00 + 1;
            let i01 = i00 + N;
            let i11 = i01 + 1;
            let rx_min = rx_grid[i00]
                .min(rx_grid[i10])
                .min(rx_grid[i01])
                .min(rx_grid[i11]);
            let rx_max = rx_grid[i00]
                .max(rx_grid[i10])
                .max(rx_grid[i01])
                .max(rx_grid[i11]);
            let ry_min = ry_grid[i00]
                .min(ry_grid[i10])
                .min(ry_grid[i01])
                .min(ry_grid[i11]);
            let ry_max = ry_grid[i00]
                .max(ry_grid[i10])
                .max(ry_grid[i01])
                .max(ry_grid[i11]);
            if rx_min <= 0.0 && rx_max >= 0.0 && ry_min <= 0.0 && ry_max >= 0.0 {
                let cx = -extent + (ix as f64 + 0.5) * step;
                let cy = -extent + (iy as f64 + 0.5) * step;
                let v = err2_grid[i00]
                    .min(err2_grid[i10])
                    .min(err2_grid[i01])
                    .min(err2_grid[i11]);
                seeds.push((cx, cy, v));
            }
        }
    }

    for iy in 0..N {
        for ix in 0..N {
            let v = err2_grid[iy * N + ix];
            let mut is_local_min = true;
            for dy in -1_isize..=1 {
                if !is_local_min {
                    break;
                }
                for dx in -1_isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = ix as isize + dx;
                    let ny = iy as isize + dy;
                    if nx >= 0
                        && nx < N as isize
                        && ny >= 0
                        && ny < N as isize
                        && err2_grid[(ny as usize) * N + (nx as usize)] < v
                    {
                        is_local_min = false;
                        break;
                    }
                }
            }
            if is_local_min {
                seeds.push((
                    -extent + (ix as f64) * step,
                    -extent + (iy as f64) * step,
                    v,
                ));
            }
        }
    }

    for r_frac in [0.45_f64, 0.85, 1.0, 1.18, 1.5] {
        let r_seed = r_frac * theta_e;
        for k in 0..24 {
            let ang = (k as f64) * std::f64::consts::TAU / 24.0;
            seeds.push((sx + r_seed * ang.cos(), sy + r_seed * ang.sin(), 1.0));
        }
    }
    seeds.sort_by(|a, b| a.2.total_cmp(&b.2));

    let mut found: Vec<LensedImage> = Vec::new();
    let res_tol2 = (1e-4 * theta_e) * (1e-4 * theta_e);
    let merge_dist2 = (0.04 * theta_e) * (0.04 * theta_e);

    for &(s_tx, s_ty, _) in &seeds {
        let mut tx = s_tx;
        let mut ty = s_ty;
        let mut converged = false;

        for _ in 0..20 {
            let f = eval_lens_field(
                tx,
                ty,
                lens_model,
                theta_e,
                ellipticity,
                ext_shear,
                lens_angle_deg,
                shear_angle_deg,
                subhalo_strength,
            );
            let rx = tx - f.ax - sx;
            let ry = ty - f.ay - sy;
            if rx * rx + ry * ry < res_tol2 {
                converged = true;
                break;
            }
            let a11 = 1.0 - f.psi_xx;
            let a22 = 1.0 - f.psi_yy;
            let a12 = -f.psi_xy;
            let det = a11 * a22 - a12 * a12;
            if det.abs() < 1e-8 {
                break;
            }
            let dtx = (a22 * rx - a12 * ry) / det;
            let dty = (-a12 * rx + a11 * ry) / det;
            let step_len = dtx.hypot(dty);
            let max_step = 0.75 * step;
            let scale = if step_len > max_step {
                max_step / step_len
            } else {
                1.0
            };
            tx -= dtx * scale;
            ty -= dty * scale;
            if tx.hypot(ty) > 4.5 * theta_e {
                break;
            }
        }

        if !converged {
            continue;
        }
        let f_final = eval_lens_field(
            tx,
            ty,
            lens_model,
            theta_e,
            ellipticity,
            ext_shear,
            lens_angle_deg,
            shear_angle_deg,
            subhalo_strength,
        );
        let rx = tx - f_final.ax - sx;
        let ry = ty - f_final.ay - sy;
        if rx * rx + ry * ry >= res_tol2 {
            continue;
        }

        if found
            .iter()
            .any(|im| (tx - im.x) * (tx - im.x) + (ty - im.y) * (ty - im.y) < merge_dist2)
        {
            continue;
        }

        let abs_mu = 1.0 / f_final.det_a.abs().max(1e-3);
        if abs_mu < 0.04 {
            continue;
        }

        let tau = eval_fermat_potential(
            tx,
            ty,
            sx,
            sy,
            lens_model,
            theta_e,
            ellipticity,
            ext_shear,
            lens_angle_deg,
            shear_angle_deg,
            subhalo_strength,
        );
        found.push(LensedImage {
            x: tx,
            y: ty,
            mu: abs_mu.min(85.0),
            parity: if f_final.det_a >= 0.0 { 1 } else { -1 },
            tau,
        });
    }

    let mut total_mag = 0.0_f64;
    let mut tau_min = f64::INFINITY;
    let mut tau_max = f64::NEG_INFINITY;
    for im in &found {
        total_mag += im.mu;
        if im.tau < tau_min {
            tau_min = im.tau;
        }
        if im.tau > tau_max {
            tau_max = im.tau;
        }
    }
    total_mag = total_mag.clamp(1.0, 250.0);
    let delta_tau = if found.len() >= 2 {
        (tau_max - tau_min).max(0.0)
    } else {
        0.0
    };

    SolvedImages {
        is_einstein_ring: false,
        images: found,
        total_mag,
        time_delay_days: TIME_DELAY_DAYS_PER_ARCSEC2 * delta_tau,
    }
}

pub struct LensTelemetry {
    pub lens_model_label: &'static str,
    pub einstein_radius_arcsec: f64,
    pub enclosed_mass_1e12_msun: f64,
    pub total_magnification: f64,
    pub multiplicity_label: String,
    pub time_delay_days: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_lens_telemetry(
    lens_model: i32,
    einstein_radius: f64,
    ellipticity: f64,
    ext_shear: f64,
    lens_angle_deg: f64,
    shear_angle_deg: f64,
    subhalo_strength: f64,
    source_x: f64,
    source_y: f64,
) -> LensTelemetry {
    let idx = (lens_model as usize).min(LENS_MODEL_LABELS.len() - 1);
    let lens_model_label = LENS_MODEL_LABELS[idx];
    let theta_e = einstein_radius.max(0.25);

    let solved = solve_lensed_images(
        lens_model,
        theta_e,
        ellipticity,
        ext_shear,
        lens_angle_deg,
        shear_angle_deg,
        subhalo_strength,
        source_x,
        source_y,
    );
    let image_count = if solved.is_einstein_ring {
        1
    } else {
        solved.images.len()
    };
    let multiplicity_label = if solved.is_einstein_ring {
        "Ring".to_string()
    } else if image_count == 2 {
        "2 (Double)".to_string()
    } else if image_count == 3 {
        "3 (Cusp)".to_string()
    } else if image_count == 4 {
        "4 (Quad)".to_string()
    } else if image_count >= 5 {
        format!("{image_count} (Cluster)")
    } else {
        format!("{} (Single)", image_count.max(1))
    };

    let subhalo_boost = if lens_model == 2 {
        1.0 + 0.08 * subhalo_strength
    } else {
        1.0
    };
    let enclosed_mass_1e12_msun = MASS_PER_ARCSEC2_1E12_MSUN * theta_e * theta_e * subhalo_boost;

    LensTelemetry {
        lens_model_label,
        einstein_radius_arcsec: theta_e,
        enclosed_mass_1e12_msun,
        total_magnification: solved.total_mag,
        multiplicity_label,
        time_delay_days: solved.time_delay_days,
    }
}
