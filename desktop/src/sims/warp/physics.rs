use std::f32::consts::PI;

pub(super) const DEG2RAD: f32 = PI / 180.0;
pub(super) const INV_16_PI: f64 = 1.0 / (16.0 * std::f64::consts::PI);
pub(super) const INV_32_PI: f64 = 1.0 / (32.0 * std::f64::consts::PI);
pub(super) const RAD2DEG_64: f64 = 180.0 / std::f64::consts::PI;

pub(super) const MIN_RADIUS: f32 = 3.5;
pub(super) const MAX_RADIUS: f32 = 45.0;
pub(super) const MIN_ELEVATION: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_ELEVATION: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_LOOK_PITCH: f32 = -85.0 * DEG2RAD;
pub(super) const MAX_LOOK_PITCH: f32 = 85.0 * DEG2RAD;
pub(super) const MIN_ROLL: f32 = -90.0 * DEG2RAD;
pub(super) const MAX_ROLL: f32 = 90.0 * DEG2RAD;
pub(super) const MIN_FOV: f32 = 22.0 * DEG2RAD;
pub(super) const MAX_FOV: f32 = 90.0 * DEG2RAD;
pub(super) const MIN_BRIDGE_FOV: f32 = 28.0 * DEG2RAD;
pub(super) const MAX_BRIDGE_FOV: f32 = 90.0 * DEG2RAD;
pub(super) const BRIDGE_POS: [f32; 3] = [0.0, 0.0, -0.15];

pub(super) const SPRING_OMEGA: f32 = 13.5;
pub(super) const FRAME_BLEND_OMEGA: f32 = 9.0;
pub(super) const AUTO_ORBIT_SPEED: f32 = 0.042;
pub(super) const AUTO_BREATH_AMP: f32 = 0.009;
pub(super) const AUTO_BREATH_FREQ: f32 = 0.22;
pub(super) const INTERACTION_COOLDOWN: f32 = 2.4;

pub fn safe_tanh(u: f64) -> f64 {
    u.clamp(-15.0, 15.0).tanh()
}

pub fn safe_sech2(u: f64) -> f64 {
    if u.abs() > 15.0 {
        0.0
    } else {
        let c = u.cosh();
        1.0 / (c * c)
    }
}

pub struct ShapeEval {
    pub f: f64,
    pub df: f64,
    pub d2f: f64,
    pub df_over_r: f64,
}

pub fn eval_shape(r: f64, big_r: f64, sigma: f64) -> ShapeEval {
    let safe_r = r.max(0.0);
    let safe_bubble_r = big_r.max(0.2);
    let safe_sigma = sigma.max(0.1);
    let sr = safe_sigma * safe_bubble_r;
    let tanh_sr = safe_tanh(sr).max(1e-8);
    let sech2_sr = safe_sech2(sr);

    let u_plus = safe_sigma * (safe_r + safe_bubble_r);
    let u_minus = safe_sigma * (safe_r - safe_bubble_r);
    let th_p = safe_tanh(u_plus);
    let th_m = safe_tanh(u_minus);
    let s2_p = safe_sech2(u_plus);
    let s2_m = safe_sech2(u_minus);

    let f = (th_p - th_m) / (2.0 * tanh_sr);
    let df = (safe_sigma / (2.0 * tanh_sr)) * (s2_p - s2_m);
    let d2f = ((safe_sigma * safe_sigma) / tanh_sr) * (-s2_p * th_p + s2_m * th_m);

    let df_over_r = if safe_r < 1e-3 {
        let f4_0 = 8.0 * safe_sigma.powi(4) * sech2_sr * (3.0 * sech2_sr - 1.0);
        -2.0 * safe_sigma * safe_sigma * sech2_sr + (f4_0 * safe_r * safe_r) / 6.0
    } else {
        df / safe_r
    };

    ShapeEval {
        f,
        df,
        d2f,
        df_over_r,
    }
}

pub(super) fn eval_lentz_radius(x: f64, y: f64, z: f64, big_r: f64) -> (f64, f64, f64) {
    let p = 1.38;
    let eps = 0.12 * big_r;
    let eps2 = eps * eps;
    let rho2 = x * x + y * y;
    let a = rho2 + eps2;
    let b = z * z + eps2;
    let half_p = 0.5 * p;
    let ap = a.powf(half_p);
    let bp = b.powf(half_p);
    let sum = ap + bp;
    let r_l = sum.powf(1.0 / p);
    let r_l_1mp = r_l.powf(1.0 - p);
    let g_rho = r_l_1mp * a.powf(half_p - 1.0);
    let g_z = r_l_1mp * b.powf(half_p - 1.0);
    (r_l, g_rho, g_z)
}

pub struct WarpMetricEval {
    pub theta: f64,
    pub t00: f64,
}

pub fn eval_warp_metric(
    pos: [f64; 3],
    metric_type: i32,
    big_r: f64,
    sigma: f64,
    vs: f64,
    frame_blend: f64,
) -> WarpMetricEval {
    let (x, y, z) = (pos[0], pos[1], pos[2]);
    let big_r = big_r.clamp(0.2, 20.0);
    let sigma = sigma.clamp(0.1, 20.0);
    let vs = vs.clamp(0.0, 10.0);
    let _shift_z = -(1.0 - frame_blend.clamp(0.0, 1.0)) * vs;

    if metric_type == 1 {
        if metric_type == 3 {
            const TWIN_FAR: f64 = 0.62 + 0.56 - 0.18 * 0.62 * 0.56;
            let eval_twin = |px: f64, py: f64, pz: f64| -> [f64; 3] {
                let (bx_o, by_o, bz_o) = (0.18 * big_r, 0.05 * big_r, 0.56 * big_r);
                let (sx_o, sy_o, sz_o) = (-0.14 * big_r, -0.04 * big_r, -0.66 * big_r);
                let d_bow = (((px - bx_o) * 1.15).powi(2)
                    + ((py - by_o) * 1.15).powi(2)
                    + ((pz - bz_o) * 0.92).powi(2))
                .sqrt();
                let d_stern = (((px - sx_o) * 0.92).powi(2)
                    + ((py - sy_o) * 0.92).powi(2)
                    + ((pz - sz_o) * 1.08).powi(2))
                .sqrt();
                let sh_bow = eval_shape(d_bow, 0.68 * big_r, sigma * 1.15);
                let sh_stern = eval_shape(d_stern, 0.78 * big_r, sigma * 0.95);
                let w_bow = 0.62 * (1.0 - sh_bow.f);
                let w_stern = 0.56 * (1.0 - sh_stern.f);
                let combined = (w_bow + w_stern - 0.18 * w_bow * w_stern).clamp(0.0, 1.15);
                let inv_db = 1.0 / d_bow.max(0.12 * big_r);
                let inv_ds = 1.0 / d_stern.max(0.12 * big_r);
                let div_bow = -0.24 * vs * sh_bow.df * inv_db;
                let div_stern = 0.18 * vs * sh_stern.df * inv_ds;
                let az_mix = 0.06 * vs * (sh_bow.df - sh_stern.df);
                [
                    (div_bow + div_stern) * px - az_mix * py,
                    (div_bow + div_stern) * py + az_mix * px,
                    vs * (combined / TWIN_FAR - 1.0),
                ]
            };
            let h = (0.015 * big_r).max(0.012);
            let inv2h = 0.5 / h;
            let xp = eval_twin(x + h, y, z);
            let xm = eval_twin(x - h, y, z);
            let yp = eval_twin(x, y + h, z);
            let ym = eval_twin(x, y - h, z);
            let zp = eval_twin(x, y, z + h);
            let zm = eval_twin(x, y, z - h);

            let j00 = (xp[0] - xm[0]) * inv2h;
            let j10 = (xp[1] - xm[1]) * inv2h;
            let j20 = (xp[2] - xm[2]) * inv2h;
            let j01 = (yp[0] - ym[0]) * inv2h;
            let j11 = (yp[1] - ym[1]) * inv2h;
            let j21 = (yp[2] - ym[2]) * inv2h;
            let j02 = (zp[0] - zm[0]) * inv2h;
            let j12 = (zp[1] - zm[1]) * inv2h;
            let j22 = (zp[2] - zm[2]) * inv2h;

            let k = j00 + j11 + j22;
            let theta = -k;
            let k01 = 0.5 * (j01 + j10);
            let k02 = 0.5 * (j02 + j20);
            let k12 = 0.5 * (j12 + j21);
            let k_sq_sum =
                j00 * j00 + j11 * j11 + j22 * j22 + 2.0 * (k01 * k01 + k02 * k02 + k12 * k12);
            return WarpMetricEval {
                theta,
                t00: (k * k - k_sq_sum) * INV_16_PI,
            };
        }

        let r = (x * x + y * y + z * z).sqrt();
        let shape = eval_shape(r, big_r, sigma);
        let h = shape.df_over_r;
        let dh_over_r = if r < 2e-3 {
            let sech2_sr = safe_sech2(sigma * big_r);
            (8.0 / 3.0) * sigma.powi(4) * sech2_sr * (3.0 * sech2_sr - 1.0)
        } else {
            (shape.d2f - h) / (r * r)
        };
        let rho2 = x * x + y * y;
        let half_vs = 0.5 * vs;

        let j00 = half_vs * (dh_over_r * x * x * z + h * z);
        let j01 = half_vs * dh_over_r * x * y * z;
        let j02 = -2.0 * vs * h * x - half_vs * dh_over_r * x * rho2;
        let j10 = half_vs * dh_over_r * x * y * z;
        let j11 = half_vs * (dh_over_r * y * y * z + h * z);
        let j12 = -2.0 * vs * h * y - half_vs * dh_over_r * y * rho2;
        let j20 = half_vs * (dh_over_r * x * z * z + h * x);
        let j21 = half_vs * (dh_over_r * y * z * z + h * y);
        let j22 = -vs * h * z - half_vs * dh_over_r * z * rho2;

        let k00 = j00;
        let k11 = j11;
        let k22 = j22;
        let k01 = 0.5 * (j01 + j10);
        let k02 = 0.5 * (j02 + j20);
        let k12 = 0.5 * (j12 + j21);
        let k_sq_sum =
            k00 * k00 + k11 * k11 + k22 * k22 + 2.0 * (k01 * k01 + k02 * k02 + k12 * k12);
        return WarpMetricEval {
            theta: 0.0,
            t00: -k_sq_sum * INV_16_PI,
        };
    }

    if metric_type == 2 {
        let (r_l, g_rho, g_z) = eval_lentz_radius(x, y, z, big_r);
        let shape = eval_shape(r_l, big_r, sigma);
        let inv_rl = 1.0 / r_l.max(1e-3);
        let th_arg = (2.0 * z) / big_r;
        let th = safe_tanh(th_arg);
        let s2 = safe_sech2(th_arg);
        let tilt_coeff = -0.28 * vs;
        let q = tilt_coeff * shape.df * th * inv_rl;
        let dq_drl = tilt_coeff * th * (shape.d2f - shape.df * inv_rl) * inv_rl;
        let dq_dx = dq_drl * g_rho * x;
        let dq_dy = dq_drl * g_rho * y;
        let dq_dz = dq_drl * g_z * z + tilt_coeff * shape.df * inv_rl * (2.0 / big_r) * s2;

        let j00 = q + x * dq_dx;
        let j01 = y * dq_dx;
        let j02 = -vs * shape.df * g_rho * x;
        let j10 = x * dq_dy;
        let j11 = q + y * dq_dy;
        let j12 = -vs * shape.df * g_rho * y;
        let j20 = x * dq_dz;
        let j21 = y * dq_dz;
        let j22 = -vs * shape.df * g_z * z;

        let k = j00 + j11 + j22;
        let theta = -k;
        let k00 = j00;
        let k11 = j11;
        let k22 = j22;
        let k01 = 0.5 * (j01 + j10);
        let k02 = 0.5 * (j02 + j20);
        let k12 = 0.5 * (j12 + j21);
        let k_sq_sum =
            k00 * k00 + k11 * k11 + k22 * k22 + 2.0 * (k01 * k01 + k02 * k02 + k12 * k12);
        return WarpMetricEval {
            theta,
            t00: (k * k - k_sq_sum) * INV_16_PI,
        };
    }

    if metric_type == 3 {
        const TWIN_FAR: f64 = 0.62 + 0.56 - 0.18 * 0.62 * 0.56;
        let eval_twin = |px: f64, py: f64, pz: f64| -> [f64; 3] {
            let (bx_o, by_o, bz_o) = (0.18 * big_r, 0.05 * big_r, 0.56 * big_r);
            let (sx_o, sy_o, sz_o) = (-0.14 * big_r, -0.04 * big_r, -0.66 * big_r);
            let d_bow = (((px - bx_o) * 1.15).powi(2)
                + ((py - by_o) * 1.15).powi(2)
                + ((pz - bz_o) * 0.92).powi(2))
            .sqrt();
            let d_stern = (((px - sx_o) * 0.92).powi(2)
                + ((py - sy_o) * 0.92).powi(2)
                + ((pz - sz_o) * 1.08).powi(2))
            .sqrt();
            let sh_bow = eval_shape(d_bow, 0.68 * big_r, sigma * 1.15);
            let sh_stern = eval_shape(d_stern, 0.78 * big_r, sigma * 0.95);
            let w_bow = 0.62 * (1.0 - sh_bow.f);
            let w_stern = 0.56 * (1.0 - sh_stern.f);
            let combined = (w_bow + w_stern - 0.18 * w_bow * w_stern).clamp(0.0, 1.15);
            let inv_db = 1.0 / d_bow.max(0.12 * big_r);
            let inv_ds = 1.0 / d_stern.max(0.12 * big_r);
            let div_bow = -0.24 * vs * sh_bow.df * inv_db;
            let div_stern = 0.18 * vs * sh_stern.df * inv_ds;
            let az_mix = 0.06 * vs * (sh_bow.df - sh_stern.df);
            [
                (div_bow + div_stern) * px - az_mix * py,
                (div_bow + div_stern) * py + az_mix * px,
                vs * (combined / TWIN_FAR - 1.0),
            ]
        };
        let h = (0.015 * big_r).max(0.012);
        let inv2h = 0.5 / h;
        let xp = eval_twin(x + h, y, z);
        let xm = eval_twin(x - h, y, z);
        let yp = eval_twin(x, y + h, z);
        let ym = eval_twin(x, y - h, z);
        let zp = eval_twin(x, y, z + h);
        let zm = eval_twin(x, y, z - h);

        let j00 = (xp[0] - xm[0]) * inv2h;
        let j10 = (xp[1] - xm[1]) * inv2h;
        let j20 = (xp[2] - xm[2]) * inv2h;
        let j01 = (yp[0] - ym[0]) * inv2h;
        let j11 = (yp[1] - ym[1]) * inv2h;
        let j21 = (yp[2] - ym[2]) * inv2h;
        let j02 = (zp[0] - zm[0]) * inv2h;
        let j12 = (zp[1] - zm[1]) * inv2h;
        let j22 = (zp[2] - zm[2]) * inv2h;

        let k = j00 + j11 + j22;
        let theta = -k;
        let k01 = 0.5 * (j01 + j10);
        let k02 = 0.5 * (j02 + j20);
        let k12 = 0.5 * (j12 + j21);
        let k_sq_sum =
            j00 * j00 + j11 * j11 + j22 * j22 + 2.0 * (k01 * k01 + k02 * k02 + k12 * k12);
        return WarpMetricEval {
            theta,
            t00: (k * k - k_sq_sum) * INV_16_PI,
        };
    }

    let r = (x * x + y * y + z * z).sqrt();
    let shape = eval_shape(r, big_r, sigma);
    let theta = vs * z * shape.df_over_r;
    let rho2 = x * x + y * y;
    let t00 = -vs * vs * rho2 * shape.df_over_r * shape.df_over_r * INV_32_PI;
    WarpMetricEval { theta, t00 }
}

pub struct WarpTelemetry {
    pub warp_velocity: f64,
    pub peak_york: f64,
    pub g_forward: f64,
    pub g_aft: f64,
    pub has_horizon: bool,
    pub horizon_angle_deg: f64,
    pub peak_energy_density: f64,
    pub metric_label: &'static str,
}

pub fn compute_warp_telemetry(metric_type: i32, big_r: f64, sigma: f64, vs: f64) -> WarpTelemetry {
    let big_r = big_r.clamp(0.2, 20.0);
    let sigma = sigma.clamp(0.1, 20.0);
    let vs = vs.clamp(0.0, 10.0);

    let (metric_label, peak_york, peak_energy_density) = if metric_type == 0 {
        let wall = eval_shape(big_r, big_r, sigma);
        (
            "Alcubierre",
            vs * wall.df.abs(),
            -vs * vs * wall.df * wall.df * INV_32_PI,
        )
    } else if metric_type == 1 {
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let samples = [
            [big_r, 0.0, 0.0],
            [0.0, 0.0, big_r],
            [big_r * s2, 0.0, big_r * s2],
        ];
        let mut peak_t00 = 0.0_f64;
        for p in samples {
            let m = eval_warp_metric(p, 1, big_r, sigma, vs, 1.0);
            if m.t00.abs() > peak_t00.abs() {
                peak_t00 = m.t00;
            }
        }
        ("Natário", 0.0, peak_t00)
    } else if metric_type == 2 {
        let samples = [
            [big_r, 0.0, 0.0],
            [0.0, 0.0, big_r],
            [0.0, 0.0, -big_r],
            [0.45 * big_r, 0.0, 0.55 * big_r],
            [0.55 * big_r, 0.0, 0.45 * big_r],
            [0.85 * big_r, 0.0, 0.15 * big_r],
        ];
        let mut peak_y = 0.0_f64;
        let mut peak_t00 = 0.0_f64;
        for p in samples {
            let m = eval_warp_metric(p, 2, big_r, sigma, vs, 1.0);
            if m.theta.abs() > peak_y {
                peak_y = m.theta.abs();
            }
            if m.t00.abs() > peak_t00.abs() {
                peak_t00 = m.t00;
            }
        }
        ("Lentz", peak_y, peak_t00)
    } else {
        let wall = eval_shape(0.68 * big_r, 0.68 * big_r, sigma * 1.15);
        (
            "Twin",
            vs * wall.df.abs() * 0.85,
            -vs * vs * wall.df * wall.df * INV_32_PI * 0.72,
        )
    };

    let g_forward = 1.0 + vs;
    let has_horizon = vs >= 1.0;
    let g_aft = if has_horizon { 0.0 } else { 1.0 - vs };
    let horizon_angle_deg = if has_horizon {
        2.0 * (1.0 / vs).clamp(0.0, 1.0).acos() * RAD2DEG_64
    } else {
        0.0
    };

    WarpTelemetry {
        warp_velocity: vs,
        peak_york,
        g_forward,
        g_aft,
        has_horizon,
        horizon_angle_deg,
        peak_energy_density,
        metric_label,
    }
}
