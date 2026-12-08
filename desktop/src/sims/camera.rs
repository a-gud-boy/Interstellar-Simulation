//! Shared spherical orbit + critically-damped flight camera utilities for desktop sims.

use super::{SimInput, ease_out_cubic, step_critically_damped, wrap_angle_delta};

pub const DEG2RAD: f32 = std::f32::consts::PI / 180.0;

#[derive(Copy, Clone, Debug)]
pub struct CameraBounds {
    pub min_radius: f32,
    pub max_radius: f32,
    pub min_elevation: f32,
    pub max_elevation: f32,
    pub min_roll: f32,
    pub max_roll: f32,
    pub min_fov: f32,
    pub max_fov: f32,
    pub spring_omega: f32,
    pub interaction_cooldown: f32,
    pub auto_orbit_speed: f32,
    pub auto_breath_amp: f32,
    pub auto_breath_freq: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct CameraPose {
    pub radius: f32,
    pub elevation_deg: f32,
    pub azimuth_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct CameraFlight {
    pub elapsed: f32,
    pub duration: f32,
    pub start_log_r: f32,
    pub end_log_r: f32,
    pub start_el: f32,
    pub end_el: f32,
    pub start_az: f32,
    pub end_az: f32,
    pub start_roll: f32,
    pub end_roll: f32,
    pub start_fov: f32,
    pub end_fov: f32,
}

pub struct OrbitCamera {
    pub bounds: CameraBounds,
    pub log_radius: f32,
    pub elevation: f32,
    pub azimuth: f32,
    pub roll: f32,
    pub fov: f32,

    pub target_log_radius: f32,
    pub target_elevation: f32,
    pub target_azimuth: f32,
    pub target_roll: f32,
    pub target_fov: f32,

    pub vel_log_radius: f32,
    pub vel_elevation: f32,
    pub vel_azimuth: f32,
    pub vel_roll: f32,
    pub vel_fov: f32,

    pub flight: Option<CameraFlight>,
    pub auto_orbit_time: f32,
    pub auto_base_elevation: f32,
    pub interaction_cooldown: f32,

    pub pos: [f32; 3],
    pub basis: [f32; 9],
    pub moved: bool,
    pub prev_sig: Option<[f32; 10]>,
}

impl OrbitCamera {
    pub fn from_pose(pose: CameraPose, bounds: CameraBounds) -> Self {
        let r0 = pose.radius.clamp(bounds.min_radius, bounds.max_radius);
        let el0 = (pose.elevation_deg * DEG2RAD).clamp(bounds.min_elevation, bounds.max_elevation);
        let az0 = pose.azimuth_deg * DEG2RAD;
        let roll0 = (pose.roll_deg * DEG2RAD).clamp(bounds.min_roll, bounds.max_roll);
        let fov0 = (pose.fov_deg * DEG2RAD).clamp(bounds.min_fov, bounds.max_fov);
        let log_r = r0.ln();

        let mut cam = Self {
            bounds,
            log_radius: log_r,
            elevation: el0,
            azimuth: az0,
            roll: roll0,
            fov: fov0,
            target_log_radius: log_r,
            target_elevation: el0,
            target_azimuth: az0,
            target_roll: roll0,
            target_fov: fov0,
            vel_log_radius: 0.0,
            vel_elevation: 0.0,
            vel_azimuth: 0.0,
            vel_roll: 0.0,
            vel_fov: 0.0,
            flight: None,
            auto_orbit_time: 0.0,
            auto_base_elevation: el0,
            interaction_cooldown: 0.0,
            pos: [0.0, 0.0, r0],
            basis: [0.0; 9],
            moved: true,
            prev_sig: None,
        };
        cam.recompute_basis();
        cam
    }

    pub fn radius(&self) -> f32 {
        self.log_radius.exp()
    }

    pub fn fly_to_pose(&mut self, pose: CameraPose, duration: f32) {
        let b = self.bounds;
        let dest_r = pose.radius.clamp(b.min_radius, b.max_radius);
        let dest_log_r = dest_r.ln();
        let dest_el = (pose.elevation_deg * DEG2RAD).clamp(b.min_elevation, b.max_elevation);
        let dest_az_raw = pose.azimuth_deg * DEG2RAD;
        let dest_az = self.azimuth + wrap_angle_delta(dest_az_raw - self.azimuth);
        let dest_roll = (pose.roll_deg * DEG2RAD).clamp(b.min_roll, b.max_roll);
        let dest_fov = (pose.fov_deg * DEG2RAD).clamp(b.min_fov, b.max_fov);

        if duration <= 0.0 {
            self.flight = None;
            self.log_radius = dest_log_r;
            self.target_log_radius = dest_log_r;
            self.elevation = dest_el;
            self.target_elevation = dest_el;
            self.azimuth = dest_az_raw;
            self.target_azimuth = dest_az_raw;
            self.roll = dest_roll;
            self.target_roll = dest_roll;
            self.fov = dest_fov;
            self.target_fov = dest_fov;
            self.vel_log_radius = 0.0;
            self.vel_elevation = 0.0;
            self.vel_azimuth = 0.0;
            self.vel_roll = 0.0;
            self.vel_fov = 0.0;
            self.auto_base_elevation = dest_el;
            self.auto_orbit_time = 0.0;
            self.interaction_cooldown = 0.0;
            self.recompute_basis();
            self.moved = true;
            return;
        }

        self.flight = Some(CameraFlight {
            elapsed: 0.0,
            duration,
            start_log_r: self.log_radius,
            end_log_r: dest_log_r,
            start_el: self.elevation,
            end_el: dest_el,
            start_az: self.azimuth,
            end_az: dest_az,
            start_roll: self.roll,
            end_roll: dest_roll,
            start_fov: self.fov,
            end_fov: dest_fov,
        });
        self.vel_log_radius = 0.0;
        self.vel_elevation = 0.0;
        self.vel_azimuth = 0.0;
        self.vel_roll = 0.0;
        self.vel_fov = 0.0;
        self.interaction_cooldown = 0.0;
    }

    pub fn cancel_flight(&mut self) {
        if self.flight.take().is_some() {
            self.target_log_radius = self.log_radius;
            self.target_elevation = self.elevation;
            self.target_azimuth = self.azimuth;
            self.target_roll = self.roll;
            self.target_fov = self.fov;
        }
    }

    pub fn mark_interaction(&mut self) {
        self.cancel_flight();
        self.interaction_cooldown = self.bounds.interaction_cooldown;
        self.auto_base_elevation = self.target_elevation;
        self.auto_orbit_time = 0.0;
    }

    pub fn update(&mut self, dt: f32, paused: bool, auto_orbit: bool, input: &SimInput) {
        let b = self.bounds;
        let cdt = dt.clamp(0.0, 0.05);
        let scale = 1.0 / input.viewport_w.min(input.viewport_h).max(320.0);
        let mut interacting = false;

        if input.primary_drag || input.secondary_drag {
            interacting = true;
            let dx = input.drag_delta[0];
            let dy = input.drag_delta[1];
            if dx.abs() > 0.0 || dy.abs() > 0.0 {
                if input.secondary_drag || input.shift_down {
                    self.target_roll =
                        (self.target_roll + dx * scale * 2.2).clamp(b.min_roll, b.max_roll);
                } else {
                    self.target_azimuth -= dx * scale * 3.1;
                    self.target_elevation = (self.target_elevation + dy * scale * 2.4)
                        .clamp(b.min_elevation, b.max_elevation);
                }
                self.mark_interaction();
            } else {
                self.cancel_flight();
                self.interaction_cooldown = b.interaction_cooldown;
            }
        }

        if input.scroll_y.abs() > 0.0 {
            interacting = true;
            let delta = input.scroll_y.clamp(-240.0, 240.0);
            self.target_log_radius = (self.target_log_radius + delta * 0.00115)
                .clamp(b.min_radius.ln(), b.max_radius.ln());
            self.mark_interaction();
        }

        if input.any_key_held() {
            interacting = true;
            self.cancel_flight();
            let orbit_rate = 0.85 * cdt;
            let elev_rate = 0.65 * cdt;
            let zoom_rate = 0.72 * cdt;
            let roll_rate = 0.75 * cdt;

            if input.key_a || input.key_left {
                self.target_azimuth -= orbit_rate;
            }
            if input.key_d || input.key_right {
                self.target_azimuth += orbit_rate;
            }
            if input.key_up {
                self.target_elevation =
                    (self.target_elevation + elev_rate).clamp(b.min_elevation, b.max_elevation);
            }
            if input.key_down {
                self.target_elevation =
                    (self.target_elevation - elev_rate).clamp(b.min_elevation, b.max_elevation);
            }
            if input.key_w {
                self.target_log_radius = (self.target_log_radius - zoom_rate)
                    .clamp(b.min_radius.ln(), b.max_radius.ln());
            }
            if input.key_s {
                self.target_log_radius = (self.target_log_radius + zoom_rate)
                    .clamp(b.min_radius.ln(), b.max_radius.ln());
            }
            if input.key_q {
                self.target_roll = (self.target_roll - roll_rate).clamp(b.min_roll, b.max_roll);
            }
            if input.key_e {
                self.target_roll = (self.target_roll + roll_rate).clamp(b.min_roll, b.max_roll);
            }
            self.interaction_cooldown = b.interaction_cooldown;
            self.auto_base_elevation = self.target_elevation;
        }

        if let Some(mut f) = self.flight.take() {
            f.elapsed += cdt;
            let t = (f.elapsed / f.duration).clamp(0.0, 1.0);
            let e = ease_out_cubic(t);

            self.log_radius = f.start_log_r + (f.end_log_r - f.start_log_r) * e;
            self.elevation = f.start_el + (f.end_el - f.start_el) * e;
            self.azimuth = f.start_az + (f.end_az - f.start_az) * e;
            self.roll = f.start_roll + (f.end_roll - f.start_roll) * e;
            self.fov = f.start_fov + (f.end_fov - f.start_fov) * e;

            self.target_log_radius = self.log_radius;
            self.target_elevation = self.elevation;
            self.target_azimuth = self.azimuth;
            self.target_roll = self.roll;
            self.target_fov = self.fov;

            if t >= 1.0 {
                self.auto_base_elevation = self.elevation;
                self.auto_orbit_time = 0.0;
            } else {
                self.flight = Some(f);
            }
        } else {
            if self.interaction_cooldown > 0.0 && !interacting {
                self.interaction_cooldown = (self.interaction_cooldown - cdt).max(0.0);
            }

            if auto_orbit && !paused && !interacting && self.interaction_cooldown <= 0.0 {
                self.auto_orbit_time += cdt;
                let ramp = (self.auto_orbit_time / 1.5).clamp(0.0, 1.0);
                self.target_azimuth += b.auto_orbit_speed * ramp * cdt;
                self.target_elevation = (self.auto_base_elevation
                    + (self.auto_orbit_time * b.auto_breath_freq).sin() * b.auto_breath_amp * ramp)
                    .clamp(b.min_elevation, b.max_elevation);
            }

            if cdt > 0.0 {
                (self.log_radius, self.vel_log_radius) = step_critically_damped(
                    self.log_radius,
                    self.vel_log_radius,
                    self.target_log_radius,
                    b.spring_omega,
                    cdt,
                );
                (self.elevation, self.vel_elevation) = step_critically_damped(
                    self.elevation,
                    self.vel_elevation,
                    self.target_elevation,
                    b.spring_omega,
                    cdt,
                );
                (self.azimuth, self.vel_azimuth) = step_critically_damped(
                    self.azimuth,
                    self.vel_azimuth,
                    self.target_azimuth,
                    b.spring_omega,
                    cdt,
                );
                (self.roll, self.vel_roll) = step_critically_damped(
                    self.roll,
                    self.vel_roll,
                    self.target_roll,
                    b.spring_omega,
                    cdt,
                );
                (self.fov, self.vel_fov) = step_critically_damped(
                    self.fov,
                    self.vel_fov,
                    self.target_fov,
                    b.spring_omega,
                    cdt,
                );
            }
        }

        self.recompute_basis();
    }

    pub fn recompute_basis(&mut self) {
        let r = self.log_radius.exp();
        let cos_el = self.elevation.cos();
        let sin_el = self.elevation.sin();
        let cos_az = self.azimuth.cos();
        let sin_az = self.azimuth.sin();

        let px = r * cos_el * sin_az;
        let py = r * sin_el;
        let pz = r * cos_el * cos_az;
        self.pos = [px, py, pz];

        let inv_r = 1.0 / r.max(1e-6);
        let fx = -px * inv_r;
        let fy = -py * inv_r;
        let fz = -pz * inv_r;

        let mut r0x = -fz;
        let r0y = 0.0_f32;
        let mut r0z = fx;
        let r0_len = r0x.hypot(r0z);
        if r0_len < 1e-6 {
            r0x = cos_az;
            r0z = -sin_az;
        } else {
            r0x /= r0_len;
            r0z /= r0_len;
        }

        let mut u0x = r0y * fz - r0z * fy;
        let mut u0y = r0z * fx - r0x * fz;
        let mut u0z = r0x * fy - r0y * fx;
        let u0_len = (u0x * u0x + u0y * u0y + u0z * u0z).sqrt().max(1e-6);
        u0x /= u0_len;
        u0y /= u0_len;
        u0z /= u0_len;

        let cos_r = self.roll.cos();
        let sin_r = self.roll.sin();

        let rx = cos_r * r0x + sin_r * u0x;
        let ry = cos_r * r0y + sin_r * u0y;
        let rz = cos_r * r0z + sin_r * u0z;

        let ux = -sin_r * r0x + cos_r * u0x;
        let uy = -sin_r * r0y + cos_r * u0y;
        let uz = -sin_r * r0z + cos_r * u0z;

        self.basis = [rx, ry, rz, ux, uy, uz, fx, fy, fz];

        let sig = [px, py, pz, rx, ry, rz, ux, uy, uz, self.fov];
        if let Some(prev) = self.prev_sig {
            let mut max_diff = 0.0_f32;
            for i in 0..sig.len() {
                max_diff = max_diff.max((sig[i] - prev[i]).abs());
            }
            self.moved = max_diff > 1e-6;
            if self.moved {
                self.prev_sig = Some(sig);
            }
        } else {
            self.moved = true;
            self.prev_sig = Some(sig);
        }
    }
}
