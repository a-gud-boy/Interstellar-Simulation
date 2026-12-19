pub mod physics;
pub mod presets;

pub use physics::*;
pub use presets::*;

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};

use crate::renderer::post::{PostFrameParams, PostTuning, TaaCameraFrame};
use crate::renderer::profiler::{GpuPassProfiler, PassCategory};
use crate::renderer::{SharedGpuAssets, WarpPipelines};
use crate::sims::{
    ControlItem, ControlKind, ControlSection, HudMetadata, PresetMeta, SimId, SimInput, Simulation,
    SpecialActionUi, StepOutcome, TelemetryCell, control_keys, ease_out_cubic,
    step_critically_damped, wrap_angle_delta,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WarpUniforms {
    resolution_time_frame: [f32; 4],
    jitter_fov_mode: [f32; 4],
    cam_pos_metric: [f32; 4],
    cam_right_vs: [f32; 4],
    cam_up_r: [f32; 4],
    cam_fwd_sigma: [f32; 4],
    physics_params: [f32; 4],
    sky_params: [f32; 4],
    quality_params: [f32; 4],
}

fn ease_in_out_cubic(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    if x < 0.5 {
        4.0 * x * x * x
    } else {
        1.0 - (-2.0 * x + 2.0).powi(3) * 0.5
    }
}

#[derive(Clone, Copy)]
struct Basis {
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
}

fn apply_local_look(
    r0: [f32; 3],
    u0: [f32; 3],
    f0: [f32; 3],
    look_yaw: f32,
    look_pitch: f32,
    roll: f32,
) -> Basis {
    let cy = look_yaw.cos();
    let sy = look_yaw.sin();
    let fy = [
        cy * f0[0] + sy * r0[0],
        cy * f0[1] + sy * r0[1],
        cy * f0[2] + sy * r0[2],
    ];
    let ry = [
        cy * r0[0] - sy * f0[0],
        cy * r0[1] - sy * f0[1],
        cy * r0[2] - sy * f0[2],
    ];

    let cp = look_pitch.cos();
    let sp = look_pitch.sin();
    let f = [
        cp * fy[0] + sp * u0[0],
        cp * fy[1] + sp * u0[1],
        cp * fy[2] + sp * u0[2],
    ];
    let up_p = [
        -sp * fy[0] + cp * u0[0],
        -sp * fy[1] + cp * u0[1],
        -sp * fy[2] + cp * u0[2],
    ];

    let cr = roll.cos();
    let sr = roll.sin();
    let r = [
        cr * ry[0] + sr * up_p[0],
        cr * ry[1] + sr * up_p[1],
        cr * ry[2] + sr * up_p[2],
    ];
    let u = [
        -sr * ry[0] + cr * up_p[0],
        -sr * ry[1] + cr * up_p[1],
        -sr * ry[2] + cr * up_p[2],
    ];

    Basis {
        right: r,
        up: u,
        forward: f,
    }
}

fn basis_to_quat(b: Basis) -> [f32; 4] {
    let (m00, m01, m02) = (b.right[0], b.up[0], -b.forward[0]);
    let (m10, m11, m12) = (b.right[1], b.up[1], -b.forward[1]);
    let (m20, m21, m22) = (b.right[2], b.up[2], -b.forward[2]);
    let trace = m00 + m11 + m22;
    let (qx, qy, qz, qw) = if trace > 0.0 {
        let s = 0.5 / (trace + 1.0).sqrt();
        ((m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, 0.25 / s)
    } else if m00 > m11 && m00 > m22 {
        let s = 2.0 * (1.0 + m00 - m11 - m22).max(1e-12).sqrt();
        (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = 2.0 * (1.0 + m11 - m00 - m22).max(1e-12).sqrt();
        ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = 2.0 * (1.0 + m22 - m00 - m11).max(1e-12).sqrt();
        ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    let inv = 1.0 / (qx * qx + qy * qy + qz * qz + qw * qw).sqrt().max(1e-12);
    [qx * inv, qy * inv, qz * inv, qw * inv]
}

fn slerp_bases(a: Basis, b: Basis, t: f32) -> Basis {
    let qa = basis_to_quat(a);
    let mut qb = basis_to_quat(b);
    let mut dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if dot < 0.0 {
        dot = -dot;
        qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
    }
    let (mut qx, mut qy, mut qz, mut qw) = if dot > 0.9995 {
        (
            qa[0] + t * (qb[0] - qa[0]),
            qa[1] + t * (qb[1] - qa[1]),
            qa[2] + t * (qb[2] - qa[2]),
            qa[3] + t * (qb[3] - qa[3]),
        )
    } else {
        let theta0 = dot.clamp(-1.0, 1.0).acos();
        let sin_theta0 = theta0.sin();
        let theta = theta0 * t;
        let sin_theta = theta.sin();
        let s0 = theta.cos() - (dot * sin_theta) / sin_theta0;
        let s1 = sin_theta / sin_theta0;
        (
            s0 * qa[0] + s1 * qb[0],
            s0 * qa[1] + s1 * qb[1],
            s0 * qa[2] + s1 * qb[2],
            s0 * qa[3] + s1 * qb[3],
        )
    };
    let inv = 1.0 / (qx * qx + qy * qy + qz * qz + qw * qw).sqrt().max(1e-12);
    qx *= inv;
    qy *= inv;
    qz *= inv;
    qw *= inv;
    let (xx, yy, zz) = (qx * qx, qy * qy, qz * qz);
    let (xy, xz, yz) = (qx * qy, qx * qz, qy * qz);
    let (wx, wy, wz) = (qw * qx, qw * qy, qw * qz);
    Basis {
        right: [1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)],
        up: [2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)],
        forward: [
            -(2.0 * (xz + wy)),
            -(2.0 * (yz - wx)),
            -(1.0 - 2.0 * (xx + yy)),
        ],
    }
}

struct WarpFlight {
    elapsed: f32,
    duration: f32,
    start_log_r: f32,
    start_el: f32,
    start_az: f32,
    start_roll: f32,
    start_fov: f32,
    start_yaw: f32,
    start_pitch: f32,
    start_blend: f32,
    end_log_r: f32,
    end_el: f32,
    end_az: f32,
    end_roll: f32,
    end_fov: f32,
    end_yaw: f32,
    end_pitch: f32,
    end_blend: f32,
}

struct WarpCamera {
    camera_mode: i32,
    frame_blend: f32,
    target_frame_blend: f32,
    vel_frame_blend: f32,

    log_radius: f32,
    elevation: f32,
    azimuth: f32,
    roll: f32,
    fov: f32,
    look_yaw: f32,
    look_pitch: f32,

    target_log_radius: f32,
    target_elevation: f32,
    target_azimuth: f32,
    target_roll: f32,
    target_fov: f32,
    target_look_yaw: f32,
    target_look_pitch: f32,

    vel_log_radius: f32,
    vel_elevation: f32,
    vel_azimuth: f32,
    vel_roll: f32,
    vel_fov: f32,
    vel_look_yaw: f32,
    vel_look_pitch: f32,

    flight: Option<WarpFlight>,
    auto_orbit_time: f32,
    auto_base_elevation: f32,
    interaction_cooldown: f32,

    pos: [f32; 3],
    basis: Basis,
    moved: bool,
    prev_sig: Option<[f32; 15]>,
}

impl WarpCamera {
    fn from_preset(p: &WarpPreset) -> Self {
        let mode0 = if p.camera_mode == 1 { 1 } else { 0 };
        let r0 = p.radius.clamp(MIN_RADIUS, MAX_RADIUS);
        let el0 = (p.elevation_deg * DEG2RAD).clamp(MIN_ELEVATION, MAX_ELEVATION);
        let az0 = p.azimuth_deg * DEG2RAD;
        let roll0 = (p.roll_deg * DEG2RAD).clamp(MIN_ROLL, MAX_ROLL);
        let fov0 = (p.fov_deg * DEG2RAD).clamp(MIN_FOV, MAX_FOV);
        let yaw0 = p.look_yaw_deg * DEG2RAD;
        let pitch0 = (p.look_pitch_deg * DEG2RAD).clamp(MIN_LOOK_PITCH, MAX_LOOK_PITCH);
        let blend0 = if mode0 == 1 { 1.0 } else { 0.0 };

        let mut cam = Self {
            camera_mode: mode0,
            frame_blend: blend0,
            target_frame_blend: blend0,
            vel_frame_blend: 0.0,
            log_radius: r0.ln(),
            elevation: el0,
            azimuth: az0,
            roll: roll0,
            fov: fov0,
            look_yaw: yaw0,
            look_pitch: pitch0,
            target_log_radius: r0.ln(),
            target_elevation: el0,
            target_azimuth: az0,
            target_roll: roll0,
            target_fov: fov0,
            target_look_yaw: yaw0,
            target_look_pitch: pitch0,
            vel_log_radius: 0.0,
            vel_elevation: 0.0,
            vel_azimuth: 0.0,
            vel_roll: 0.0,
            vel_fov: 0.0,
            vel_look_yaw: 0.0,
            vel_look_pitch: 0.0,
            flight: None,
            auto_orbit_time: 0.0,
            auto_base_elevation: el0,
            interaction_cooldown: 0.0,
            pos: [0.0, 0.0, r0],
            basis: Basis {
                right: [1.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                forward: [0.0, 0.0, -1.0],
            },
            moved: true,
            prev_sig: None,
        };
        cam.recompute_basis();
        cam
    }

    fn set_mode(&mut self, mode: i32) {
        let next = if mode == 1 { 1 } else { 0 };
        self.camera_mode = next;
        self.target_frame_blend = if next == 1 { 1.0 } else { 0.0 };
        self.flight = None;
        if next == 1 {
            self.target_look_yaw = 0.0;
            self.target_look_pitch = 0.0;
            self.target_roll = 0.0;
            self.target_fov = 60.0 * DEG2RAD;
        } else {
            self.target_look_yaw = 0.0;
            self.target_look_pitch = 0.0;
            self.target_fov = 48.0 * DEG2RAD;
        }
    }

    fn fly_to(&mut self, p: &WarpPreset, duration: f32) {
        let dest_mode = if p.camera_mode == 1 { 1 } else { 0 };
        self.camera_mode = dest_mode;
        let dest_r = p.radius.clamp(MIN_RADIUS, MAX_RADIUS);
        let dest_el = (p.elevation_deg * DEG2RAD).clamp(MIN_ELEVATION, MAX_ELEVATION);
        let dest_az_raw = p.azimuth_deg * DEG2RAD;
        let dest_az = self.azimuth + wrap_angle_delta(dest_az_raw - self.azimuth);
        let dest_roll = (p.roll_deg * DEG2RAD).clamp(MIN_ROLL, MAX_ROLL);
        let dest_fov = (p.fov_deg * DEG2RAD).clamp(MIN_FOV, MAX_FOV);
        let dest_yaw_raw = p.look_yaw_deg * DEG2RAD;
        let dest_yaw = self.look_yaw + wrap_angle_delta(dest_yaw_raw - self.look_yaw);
        let dest_pitch = (p.look_pitch_deg * DEG2RAD).clamp(MIN_LOOK_PITCH, MAX_LOOK_PITCH);
        let dest_blend = if dest_mode == 1 { 1.0 } else { 0.0 };

        self.flight = Some(WarpFlight {
            elapsed: 0.0,
            duration: duration.max(0.01),
            start_log_r: self.log_radius,
            start_el: self.elevation,
            start_az: self.azimuth,
            start_roll: self.roll,
            start_fov: self.fov,
            start_yaw: self.look_yaw,
            start_pitch: self.look_pitch,
            start_blend: self.frame_blend,
            end_log_r: dest_r.ln(),
            end_el: dest_el,
            end_az: dest_az,
            end_roll: dest_roll,
            end_fov: dest_fov,
            end_yaw: dest_yaw,
            end_pitch: dest_pitch,
            end_blend: dest_blend,
        });
        self.vel_log_radius = 0.0;
        self.vel_elevation = 0.0;
        self.vel_azimuth = 0.0;
        self.vel_roll = 0.0;
        self.vel_fov = 0.0;
        self.vel_look_yaw = 0.0;
        self.vel_look_pitch = 0.0;
        self.vel_frame_blend = 0.0;
        self.interaction_cooldown = 0.0;
    }

    fn cancel_flight(&mut self) {
        if self.flight.take().is_some() {
            self.target_log_radius = self.log_radius;
            self.target_elevation = self.elevation;
            self.target_azimuth = self.azimuth;
            self.target_roll = self.roll;
            self.target_fov = self.fov;
            self.target_look_yaw = self.look_yaw;
            self.target_look_pitch = self.look_pitch;
            self.target_frame_blend = if self.camera_mode == 1 { 1.0 } else { 0.0 };
        }
    }

    fn mark_interaction(&mut self) {
        self.cancel_flight();
        self.interaction_cooldown = INTERACTION_COOLDOWN;
        self.auto_base_elevation = self.target_elevation;
        self.auto_orbit_time = 0.0;
    }

    fn update(&mut self, dt: f32, paused: bool, auto_orbit: bool, input: &SimInput) {
        let cdt = dt.clamp(0.0, 0.05);
        let scale = 1.0 / input.viewport_w.min(input.viewport_h).max(320.0);
        let mut interacting = false;

        if input.primary_drag || input.secondary_drag {
            interacting = true;
            let dx = input.drag_delta[0];
            let dy = input.drag_delta[1];
            if dx.abs() > 0.0 || dy.abs() > 0.0 {
                if input.secondary_drag {
                    self.target_roll =
                        (self.target_roll + dx * scale * 2.2).clamp(MIN_ROLL, MAX_ROLL);
                } else if input.shift_down || self.camera_mode == 1 {
                    self.target_look_yaw += dx * scale * 2.6;
                    self.target_look_pitch = (self.target_look_pitch - dy * scale * 2.2)
                        .clamp(MIN_LOOK_PITCH, MAX_LOOK_PITCH);
                } else {
                    self.target_azimuth += dx * scale * 3.1;
                    self.target_elevation = (self.target_elevation + dy * scale * 2.4)
                        .clamp(MIN_ELEVATION, MAX_ELEVATION);
                }
                self.mark_interaction();
            } else {
                self.cancel_flight();
                self.interaction_cooldown = INTERACTION_COOLDOWN;
            }
        }

        if input.scroll_y.abs() > 0.0 {
            interacting = true;
            let delta = input.scroll_y.clamp(-240.0, 240.0);
            if self.camera_mode == 1 {
                self.target_fov =
                    (self.target_fov + delta * 0.0009).clamp(MIN_BRIDGE_FOV, MAX_BRIDGE_FOV);
            } else {
                self.target_log_radius = (self.target_log_radius + delta * 0.00115)
                    .clamp(MIN_RADIUS.ln(), MAX_RADIUS.ln());
            }
            self.mark_interaction();
        }

        if input.any_key_held() {
            interacting = true;
            self.cancel_flight();
            let orbit_rate = 0.85 * cdt;
            let elev_rate = 0.65 * cdt;
            let look_rate = 1.05 * cdt;
            let zoom_rate = 0.72 * cdt;
            let fov_rate = 0.52 * cdt;
            let roll_rate = 0.75 * cdt;

            if self.camera_mode == 1 {
                if input.key_a || input.key_left {
                    self.target_look_yaw -= look_rate;
                }
                if input.key_d || input.key_right {
                    self.target_look_yaw += look_rate;
                }
                if input.key_up {
                    self.target_look_pitch =
                        (self.target_look_pitch + look_rate).clamp(MIN_LOOK_PITCH, MAX_LOOK_PITCH);
                }
                if input.key_down {
                    self.target_look_pitch =
                        (self.target_look_pitch - look_rate).clamp(MIN_LOOK_PITCH, MAX_LOOK_PITCH);
                }
                if input.key_w {
                    self.target_fov =
                        (self.target_fov - fov_rate).clamp(MIN_BRIDGE_FOV, MAX_BRIDGE_FOV);
                }
                if input.key_s {
                    self.target_fov =
                        (self.target_fov + fov_rate).clamp(MIN_BRIDGE_FOV, MAX_BRIDGE_FOV);
                }
            } else {
                if input.key_a || input.key_left {
                    self.target_azimuth += orbit_rate;
                }
                if input.key_d || input.key_right {
                    self.target_azimuth -= orbit_rate;
                }
                if input.key_up {
                    self.target_elevation =
                        (self.target_elevation + elev_rate).clamp(MIN_ELEVATION, MAX_ELEVATION);
                }
                if input.key_down {
                    self.target_elevation =
                        (self.target_elevation - elev_rate).clamp(MIN_ELEVATION, MAX_ELEVATION);
                }
                if input.key_w {
                    self.target_log_radius = (self.target_log_radius - zoom_rate)
                        .clamp(MIN_RADIUS.ln(), MAX_RADIUS.ln());
                }
                if input.key_s {
                    self.target_log_radius = (self.target_log_radius + zoom_rate)
                        .clamp(MIN_RADIUS.ln(), MAX_RADIUS.ln());
                }
            }
            if input.key_q {
                self.target_roll = (self.target_roll - roll_rate).clamp(MIN_ROLL, MAX_ROLL);
            }
            if input.key_e {
                self.target_roll = (self.target_roll + roll_rate).clamp(MIN_ROLL, MAX_ROLL);
            }
            self.interaction_cooldown = INTERACTION_COOLDOWN;
            self.auto_base_elevation = self.target_elevation;
        }

        if let Some(mut f) = self.flight.take() {
            f.elapsed += cdt;
            let t = (f.elapsed / f.duration).clamp(0.0, 1.0);
            let e = ease_out_cubic(t);
            let eb = ease_in_out_cubic(t);

            self.log_radius = f.start_log_r + (f.end_log_r - f.start_log_r) * e;
            self.elevation = f.start_el + (f.end_el - f.start_el) * e;
            self.azimuth = f.start_az + (f.end_az - f.start_az) * e;
            self.roll = f.start_roll + (f.end_roll - f.start_roll) * e;
            self.fov = f.start_fov + (f.end_fov - f.start_fov) * e;
            self.look_yaw = f.start_yaw + (f.end_yaw - f.start_yaw) * e;
            self.look_pitch = f.start_pitch + (f.end_pitch - f.start_pitch) * e;
            self.frame_blend = f.start_blend + (f.end_blend - f.start_blend) * eb;

            self.target_log_radius = self.log_radius;
            self.target_elevation = self.elevation;
            self.target_azimuth = self.azimuth;
            self.target_roll = self.roll;
            self.target_fov = self.fov;
            self.target_look_yaw = self.look_yaw;
            self.target_look_pitch = self.look_pitch;
            self.target_frame_blend = f.end_blend;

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
            if self.camera_mode == 0
                && auto_orbit
                && !paused
                && !interacting
                && self.interaction_cooldown <= 0.0
            {
                self.auto_orbit_time += cdt;
                let ramp = (self.auto_orbit_time / 1.5).clamp(0.0, 1.0);
                self.target_azimuth += AUTO_ORBIT_SPEED * ramp * cdt;
                self.target_elevation = (self.auto_base_elevation
                    + (self.auto_orbit_time * AUTO_BREATH_FREQ).sin() * AUTO_BREATH_AMP * ramp)
                    .clamp(MIN_ELEVATION, MAX_ELEVATION);
            }

            if cdt > 0.0 {
                (self.log_radius, self.vel_log_radius) = step_critically_damped(
                    self.log_radius,
                    self.vel_log_radius,
                    self.target_log_radius,
                    SPRING_OMEGA,
                    cdt,
                );
                (self.elevation, self.vel_elevation) = step_critically_damped(
                    self.elevation,
                    self.vel_elevation,
                    self.target_elevation,
                    SPRING_OMEGA,
                    cdt,
                );
                (self.azimuth, self.vel_azimuth) = step_critically_damped(
                    self.azimuth,
                    self.vel_azimuth,
                    self.target_azimuth,
                    SPRING_OMEGA,
                    cdt,
                );
                (self.roll, self.vel_roll) = step_critically_damped(
                    self.roll,
                    self.vel_roll,
                    self.target_roll,
                    SPRING_OMEGA,
                    cdt,
                );
                (self.fov, self.vel_fov) = step_critically_damped(
                    self.fov,
                    self.vel_fov,
                    self.target_fov,
                    SPRING_OMEGA,
                    cdt,
                );
                (self.look_yaw, self.vel_look_yaw) = step_critically_damped(
                    self.look_yaw,
                    self.vel_look_yaw,
                    self.target_look_yaw,
                    SPRING_OMEGA,
                    cdt,
                );
                (self.look_pitch, self.vel_look_pitch) = step_critically_damped(
                    self.look_pitch,
                    self.vel_look_pitch,
                    self.target_look_pitch,
                    SPRING_OMEGA,
                    cdt,
                );
                (self.frame_blend, self.vel_frame_blend) = step_critically_damped(
                    self.frame_blend,
                    self.vel_frame_blend,
                    self.target_frame_blend,
                    FRAME_BLEND_OMEGA,
                    cdt,
                );
            }
        }

        self.recompute_basis();
    }

    fn compute_chase_pose(&self) -> ([f32; 3], Basis) {
        let r = self.log_radius.exp();
        let cos_el = self.elevation.cos();
        let sin_el = self.elevation.sin();
        let cos_az = self.azimuth.cos();
        let sin_az = self.azimuth.sin();

        let px = -r * cos_el * sin_az;
        let py = r * sin_el;
        let pz = r * cos_el * cos_az;

        let inv_r = 1.0 / r.max(1e-6);
        let f0 = [-px * inv_r, -py * inv_r, -pz * inv_r];

        let mut r0x = -f0[2];
        let mut r0z = f0[0];
        let r0_len = r0x.hypot(r0z);
        if r0_len < 1e-6 {
            r0x = cos_az;
            r0z = sin_az;
        } else {
            r0x /= r0_len;
            r0z /= r0_len;
        }
        let r0 = [r0x, 0.0, r0z];

        let u0x = -r0z * f0[1];
        let u0y = r0z * f0[0] - r0x * f0[2];
        let u0z = r0x * f0[1];
        let u0_len = (u0x * u0x + u0y * u0y + u0z * u0z).sqrt().max(1e-6);
        let u0 = [u0x / u0_len, u0y / u0_len, u0z / u0_len];

        let basis = apply_local_look(r0, u0, f0, self.look_yaw, self.look_pitch, self.roll);
        ([px, py, pz], basis)
    }

    fn compute_bridge_pose(&self) -> ([f32; 3], Basis) {
        let r0 = [-1.0, 0.0, 0.0];
        let u0 = [0.0, 1.0, 0.0];
        let f0 = [0.0, 0.0, 1.0];
        let basis = apply_local_look(r0, u0, f0, self.look_yaw, self.look_pitch, self.roll);
        (BRIDGE_POS, basis)
    }

    fn recompute_basis(&mut self) {
        let t = self.frame_blend.clamp(0.0, 1.0);
        let (pos, basis) = if t <= 1e-5 {
            self.compute_chase_pose()
        } else if t >= 1.0 - 1e-5 {
            self.compute_bridge_pose()
        } else {
            let (c_pos, c_b) = self.compute_chase_pose();
            let (b_pos, b_b) = self.compute_bridge_pose();
            let st = ease_in_out_cubic(t);
            let pos = [
                c_pos[0] + (b_pos[0] - c_pos[0]) * st,
                c_pos[1] + (b_pos[1] - c_pos[1]) * st,
                c_pos[2] + (b_pos[2] - c_pos[2]) * st,
            ];
            (pos, slerp_bases(c_b, b_b, st))
        };

        self.pos = pos;
        self.basis = basis;

        let sig = [
            pos[0],
            pos[1],
            pos[2],
            basis.right[0],
            basis.right[1],
            basis.right[2],
            basis.up[0],
            basis.up[1],
            basis.up[2],
            basis.forward[0],
            basis.forward[1],
            basis.forward[2],
            self.fov,
            self.camera_mode as f32,
            self.frame_blend,
        ];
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

const METRIC_GRID_SIZE: u32 = 96;
const REDUCE_PARTIALS_COUNT: u64 = 216;
const REDUCE_RING_LEN: usize = 2;

const REDUCE_MAP_IDLE: u8 = 0;
const REDUCE_MAP_PENDING: u8 = 1;
const REDUCE_MAP_READY: u8 = 2;
const REDUCE_MAP_FAILED: u8 = 3;

#[derive(Copy, Clone, PartialEq, Eq)]
enum ReduceSlotState {
    Idle,
    CopyEncoded,
    Mapping,
}

struct ReduceStagingSlot {
    buffer: Arc<wgpu::Buffer>,
    map_state: Arc<AtomicU8>,
    state: ReduceSlotState,
}

pub struct WarpDriveSim {
    active_preset: Option<usize>,

    metric_type: i32,
    camera_mode: i32,
    warp_velocity: f32,
    bubble_radius: f32,
    wall_thickness: f32,
    doppler_strength: f32,
    wall_shimmer: f32,
    caustic_glow: f32,
    star_streaks: f32,
    flow_speed: f32,
    energy_slice_overlay: i32,

    exposure: f32,
    bloom_intensity: f32,
    anamorphic_intensity: f32,
    sky_intensity: f32,
    sky_mode: i32,
    sky_rot: [f32; 2],
    quality: i32,
    resolution_scale: f32,

    paused: bool,
    auto_orbit: bool,
    sim_time: f32,

    camera: WarpCamera,
    pipelines: WarpPipelines,
    ubo: wgpu::Buffer,
    bind_group: wgpu::BindGroup,

    bake_ubo: wgpu::Buffer,
    vol_meta_ubo: wgpu::Buffer,
    _shift_vol_tex: wgpu::Texture,
    _energy_vol_tex: wgpu::Texture,
    vol_bg: wgpu::BindGroup,
    bake_bg: wgpu::BindGroup,
    _reduce_partials_buf: wgpu::Buffer,
    reduce_result_buf: wgpu::Buffer,
    reduce_ring: Vec<ReduceStagingSlot>,
    reduce_write_idx: usize,
    pending_reduce_copy: bool,
    reduce_bg: wgpu::BindGroup,
    last_metric_sig: Option<[f32; 4]>,
    last_slice_overlay: i32,
    last_integral: [f32; 4],
}

impl WarpDriveSim {
    pub fn new(assets: &mut SharedGpuAssets) -> Self {
        let p = &PRESETS[2]; // Default preset is 'superluminal' (index 2)
        let pipelines = assets.get_or_create_warp_pipelines();
        let ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-ubo"),
            size: std::mem::size_of::<WarpUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = assets.build_standard_bind_group("warp-bg", &ubo, None);

        let bake_ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-bake-ubo"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vol_meta_ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-vol-meta-ubo"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_vol = |label: &str| {
            assets.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: METRIC_GRID_SIZE,
                    height: METRIC_GRID_SIZE,
                    depth_or_array_layers: METRIC_GRID_SIZE,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let shift_vol_tex = make_vol("warp-shift-vol-3d");
        let shift_vol_view = shift_vol_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let energy_vol_tex = make_vol("warp-energy-vol-3d");
        let energy_vol_view = energy_vol_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let reduce_partials_buf = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-reduce-partials"),
            size: REDUCE_PARTIALS_COUNT * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let reduce_result_buf = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-reduce-result"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut reduce_ring = Vec::with_capacity(REDUCE_RING_LEN);
        for idx in 0..REDUCE_RING_LEN {
            let buffer = Arc::new(assets.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("warp-reduce-staging-{idx}")),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            reduce_ring.push(ReduceStagingSlot {
                buffer,
                map_state: Arc::new(AtomicU8::new(REDUCE_MAP_IDLE)),
                state: ReduceSlotState::Idle,
            });
        }

        let vol_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("warp-vol-bg"),
            layout: &pipelines.vol_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vol_meta_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shift_vol_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&energy_vol_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&assets.s_linear_clamp),
                },
            ],
        });
        let bake_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("warp-bake-bg"),
            layout: &pipelines.bake_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bake_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shift_vol_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&energy_vol_view),
                },
            ],
        });
        let reduce_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("warp-reduce-bg"),
            layout: &pipelines.reduce_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bake_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shift_vol_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&energy_vol_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: reduce_partials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: reduce_result_buf.as_entire_binding(),
                },
            ],
        });

        Self {
            active_preset: Some(2),
            metric_type: p.metric_type,
            camera_mode: p.camera_mode,
            warp_velocity: p.warp_velocity,
            bubble_radius: p.bubble_radius,
            wall_thickness: p.wall_thickness,
            doppler_strength: p.doppler_strength,
            wall_shimmer: p.wall_shimmer,
            caustic_glow: p.caustic_glow,
            star_streaks: p.star_streaks,
            flow_speed: p.flow_speed,
            energy_slice_overlay: 0,
            exposure: p.exposure,
            bloom_intensity: p.bloom,
            anamorphic_intensity: p.anamorphic,
            sky_intensity: p.sky_intensity,
            sky_mode: p.sky_mode,
            sky_rot: p.sky_rot,
            quality: 1,
            resolution_scale: 1.0,
            paused: false,
            auto_orbit: p.auto_orbit,
            sim_time: 0.0,
            camera: WarpCamera::from_preset(p),
            pipelines,
            ubo,
            bind_group,
            bake_ubo,
            vol_meta_ubo,
            _shift_vol_tex: shift_vol_tex,
            _energy_vol_tex: energy_vol_tex,
            vol_bg,
            bake_bg,
            _reduce_partials_buf: reduce_partials_buf,
            reduce_result_buf,
            reduce_ring,
            reduce_write_idx: 0,
            pending_reduce_copy: false,
            reduce_bg,
            last_metric_sig: None,
            last_slice_overlay: -1,
            last_integral: [0.0; 4],
        }
    }

    pub fn last_energy_integral(&self) -> [f32; 4] {
        self.last_integral
    }

    pub fn poll_energy_integral(&mut self, assets: &SharedGpuAssets) -> [f32; 4] {
        let mut any_in_flight = false;
        for slot in &mut self.reduce_ring {
            if slot.state == ReduceSlotState::CopyEncoded {
                slot.map_state.store(REDUCE_MAP_PENDING, Ordering::Release);
                let map_state = slot.map_state.clone();
                slot.buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        let next = if res.is_ok() {
                            REDUCE_MAP_READY
                        } else {
                            REDUCE_MAP_FAILED
                        };
                        map_state.store(next, Ordering::Release);
                    });
                slot.state = ReduceSlotState::Mapping;
            }
            if slot.state == ReduceSlotState::Mapping {
                any_in_flight = true;
            }
        }
        if any_in_flight {
            let _ = assets.device.poll(wgpu::PollType::Poll);
            for slot in &mut self.reduce_ring {
                if slot.state != ReduceSlotState::Mapping {
                    continue;
                }
                let st = slot.map_state.load(Ordering::Acquire);
                if st != REDUCE_MAP_READY && st != REDUCE_MAP_FAILED {
                    continue;
                }
                if st == REDUCE_MAP_READY {
                    if let Ok(view) = slot.buffer.slice(..).get_mapped_range() {
                        let vals: &[f32] = bytemuck::cast_slice(&view);
                        if vals.len() >= 4 {
                            self.last_integral.copy_from_slice(&vals[..4]);
                        }
                    }
                    slot.buffer.unmap();
                }
                slot.map_state.store(REDUCE_MAP_IDLE, Ordering::Release);
                slot.state = ReduceSlotState::Idle;
            }
        }
        self.last_integral
    }

    fn build_uniforms(
        &self,
        render_width: u32,
        render_height: u32,
        frame_index: u32,
        jitter: [f32; 2],
    ) -> WarpUniforms {
        WarpUniforms {
            resolution_time_frame: [
                render_width as f32,
                render_height as f32,
                self.sim_time,
                frame_index as f32,
            ],
            jitter_fov_mode: [
                jitter[0],
                jitter[1],
                self.camera.fov,
                self.camera_mode as f32,
            ],
            cam_pos_metric: [
                self.camera.pos[0],
                self.camera.pos[1],
                self.camera.pos[2],
                self.metric_type as f32,
            ],
            cam_right_vs: [
                self.camera.basis.right[0],
                self.camera.basis.right[1],
                self.camera.basis.right[2],
                self.warp_velocity,
            ],
            cam_up_r: [
                self.camera.basis.up[0],
                self.camera.basis.up[1],
                self.camera.basis.up[2],
                self.bubble_radius,
            ],
            cam_fwd_sigma: [
                self.camera.basis.forward[0],
                self.camera.basis.forward[1],
                self.camera.basis.forward[2],
                self.wall_thickness,
            ],
            physics_params: [
                self.doppler_strength,
                self.wall_shimmer,
                self.caustic_glow,
                self.star_streaks,
            ],
            sky_params: [
                self.sky_intensity,
                self.sky_mode as f32,
                self.sky_rot[0],
                self.sky_rot[1],
            ],
            quality_params: [
                self.quality as f32,
                self.flow_speed,
                self.camera.frame_blend,
                0.0,
            ],
        }
    }
}

impl Simulation for WarpDriveSim {
    fn id(&self) -> SimId {
        SimId::WarpDrive
    }

    fn taa_camera_frame(&self) -> Option<TaaCameraFrame> {
        Some(TaaCameraFrame::from_axes(
            self.camera.basis.right,
            self.camera.basis.up,
            self.camera.basis.forward,
            self.camera.pos,
            self.camera.fov,
        ))
    }

    fn post_params(&self, camera_moved: bool, sim_time: f32) -> PostFrameParams {
        PostFrameParams {
            exposure: self.exposure,
            bloom_intensity: self.bloom_intensity,
            anamorphic_intensity: self.anamorphic_intensity,
            paused: self.paused,
            camera_moved,
            sim_time,
            resolution_scale: self.resolution_scale,
            tuning: PostTuning::default(),
        }
    }

    fn presets(&self) -> &'static [PresetMeta] {
        const METAS: [PresetMeta; 6] = [
            PRESETS[0].meta,
            PRESETS[1].meta,
            PRESETS[2].meta,
            PRESETS[3].meta,
            PRESETS[4].meta,
            PRESETS[5].meta,
        ];
        &METAS
    }

    fn active_preset_index(&self) -> Option<usize> {
        self.active_preset
    }

    fn apply_preset(&mut self, index: usize) {
        if let Some(p) = PRESETS.get(index) {
            self.active_preset = Some(index);
            self.camera_mode = p.camera_mode;
            self.metric_type = p.metric_type;
            self.warp_velocity = p.warp_velocity;
            self.bubble_radius = p.bubble_radius;
            self.wall_thickness = p.wall_thickness;
            self.doppler_strength = p.doppler_strength;
            self.wall_shimmer = p.wall_shimmer;
            self.caustic_glow = p.caustic_glow;
            self.star_streaks = p.star_streaks;
            self.flow_speed = p.flow_speed;
            self.exposure = p.exposure;
            self.bloom_intensity = p.bloom;
            self.anamorphic_intensity = p.anamorphic;
            self.sky_intensity = p.sky_intensity;
            self.sky_mode = p.sky_mode;
            self.sky_rot = p.sky_rot;
            self.auto_orbit = p.auto_orbit;
            self.camera.fly_to(p, 1.2);
        }
    }

    fn control_sections(&self) -> &'static [ControlSection] {
        const SECTIONS: &[ControlSection] = &[
            ControlSection {
                id: "metric",
                title: "WARP METRIC & VELOCITY",
                default_open: true,
                items: &[
                    ControlItem {
                        key: "metricType",
                        label: "Spacetime Metric",
                        kind: ControlKind::Segmented {
                            options: &[
                                (0, "Alcubierre"),
                                (1, "Natário"),
                                (2, "Lentz"),
                                (3, "Twin"),
                            ],
                        },
                    },
                    ControlItem {
                        key: "cameraMode",
                        label: "Observer Frame",
                        kind: ControlKind::Segmented {
                            options: &[(0, "External Chase"), (1, "Inside Bridge")],
                        },
                    },
                    ControlItem {
                        key: "warpVelocity",
                        label: "Warp Velocity (v_s/c)",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 5.0,
                            step: 0.05,
                            hints: Some(["Subluminal", "5.0c FTL"]),
                        },
                    },
                    ControlItem {
                        key: "bubbleRadius",
                        label: "Bubble Radius (R)",
                        kind: ControlKind::Range {
                            min: 1.5,
                            max: 6.0,
                            step: 0.1,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "wallThickness",
                        label: "Wall Sharpness (σ)",
                        kind: ControlKind::Range {
                            min: 0.8,
                            max: 6.5,
                            step: 0.1,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "dopplerStrength",
                        label: "Relativistic Doppler",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 1.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                ],
            },
            ControlSection {
                id: "exotic",
                title: "EXOTIC WALL & STARFIELD",
                default_open: true,
                items: &[
                    ControlItem {
                        key: "wallShimmer",
                        label: "Exotic Wall Shimmer",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "causticGlow",
                        label: "Bow Caustic Glow",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "starStreaks",
                        label: "Interstellar Dust Streaks",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.0,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "flowSpeed",
                        label: "Plasma Flow Speed",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "energySliceOverlay",
                        label: "3D T₀₀ Slice",
                        kind: ControlKind::Segmented {
                            options: &[(0, "Off"), (1, "Equatorial T₀₀")],
                        },
                    },
                ],
            },
            ControlSection {
                id: "optics",
                title: "OPTICS, SKY & QUALITY",
                default_open: true,
                items: &[
                    ControlItem {
                        key: control_keys::EXPOSURE,
                        label: "Exposure",
                        kind: ControlKind::Range {
                            min: 0.3,
                            max: 3.0,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: control_keys::BLOOM_INTENSITY,
                        label: "HDR Bloom",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 1.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: control_keys::ANAMORPHIC_INTENSITY,
                        label: "Anamorphic Streak",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 1.2,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: control_keys::SKY_INTENSITY,
                        label: "Sky Brightness",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 3.0,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: control_keys::SKY_MODE,
                        label: "Background Sky Source",
                        kind: ControlKind::Select {
                            options: &[
                                (0, "Hybrid 4K + Micro-Stars"),
                                (1, "4K NASA/ESO Map"),
                                (2, "Procedural Deep Field"),
                            ],
                        },
                    },
                    ControlItem {
                        key: control_keys::QUALITY,
                        label: "Ray-Trace Quality",
                        kind: ControlKind::Segmented {
                            options: &[(0, "Medium"), (1, "High"), (2, "Ultra Cinema")],
                        },
                    },
                    ControlItem {
                        key: control_keys::RESOLUTION_SCALE,
                        label: "Render Resolution",
                        kind: ControlKind::Segmented {
                            options: &[(50, "0.5×"), (75, "0.75×"), (100, "1.0×")],
                        },
                    },
                ],
            },
        ];
        SECTIONS
    }

    fn get_f32(&self, key: &str) -> f32 {
        match key {
            "warpVelocity" => self.warp_velocity,
            "bubbleRadius" => self.bubble_radius,
            "wallThickness" => self.wall_thickness,
            "dopplerStrength" => self.doppler_strength,
            "wallShimmer" => self.wall_shimmer,
            "causticGlow" => self.caustic_glow,
            "starStreaks" => self.star_streaks,
            "flowSpeed" => self.flow_speed,
            control_keys::EXPOSURE => self.exposure,
            control_keys::BLOOM_INTENSITY => self.bloom_intensity,
            control_keys::ANAMORPHIC_INTENSITY => self.anamorphic_intensity,
            control_keys::SKY_INTENSITY => self.sky_intensity,
            _ => 0.0,
        }
    }

    fn set_f32(&mut self, key: &str, val: f32) -> bool {
        let mut reset_primary = true;
        match key {
            "warpVelocity" => self.warp_velocity = val,
            "bubbleRadius" => self.bubble_radius = val,
            "wallThickness" => self.wall_thickness = val,
            "dopplerStrength" => self.doppler_strength = val,
            "wallShimmer" => self.wall_shimmer = val,
            "causticGlow" => self.caustic_glow = val,
            "starStreaks" => self.star_streaks = val,
            "flowSpeed" => self.flow_speed = val,
            control_keys::EXPOSURE => {
                self.exposure = val;
                reset_primary = false;
            }
            control_keys::BLOOM_INTENSITY => {
                self.bloom_intensity = val;
                reset_primary = false;
            }
            control_keys::ANAMORPHIC_INTENSITY => {
                self.anamorphic_intensity = val;
                reset_primary = false;
            }
            control_keys::SKY_INTENSITY => self.sky_intensity = val,
            _ => {}
        }
        if reset_primary {
            self.active_preset = None;
        }
        reset_primary
    }

    fn get_i32(&self, key: &str) -> i32 {
        match key {
            "metricType" => self.metric_type,
            "cameraMode" => self.camera_mode,
            "energySliceOverlay" => self.energy_slice_overlay,
            control_keys::SKY_MODE => self.sky_mode,
            control_keys::QUALITY => self.quality,
            control_keys::RESOLUTION_SCALE => (self.resolution_scale * 100.0).round() as i32,
            _ => 0,
        }
    }

    fn set_i32(&mut self, key: &str, val: i32) -> bool {
        match key {
            "metricType" => {
                self.metric_type = val.clamp(0, 3);
                self.active_preset = None;
            }
            "cameraMode" => {
                self.camera_mode = if val == 1 { 1 } else { 0 };
                self.camera.set_mode(self.camera_mode);
                self.active_preset = None;
            }
            "energySliceOverlay" => {
                self.energy_slice_overlay = if val != 0 { 1 } else { 0 };
            }
            control_keys::SKY_MODE => self.sky_mode = val,
            control_keys::QUALITY => self.quality = val,
            control_keys::RESOLUTION_SCALE => {
                self.resolution_scale = (val as f32 / 100.0).clamp(0.5, 1.0)
            }
            _ => {}
        }
        true
    }

    fn format_value(&self, key: &str) -> String {
        match key {
            "warpVelocity" => format!("{:.2} c", self.warp_velocity),
            "bubbleRadius" => format!("{:.1} M", self.bubble_radius),
            "wallThickness" => format!("{:.1}", self.wall_thickness),
            "dopplerStrength" => format!("{:.2}×", self.doppler_strength),
            "wallShimmer" => format!("{:.2}", self.wall_shimmer),
            "causticGlow" => format!("{:.2}", self.caustic_glow),
            "starStreaks" => format!("{:.2}", self.star_streaks),
            "flowSpeed" => format!("{:.2}×", self.flow_speed),
            control_keys::EXPOSURE => format!("{:.2}", self.exposure),
            control_keys::BLOOM_INTENSITY => format!("{:.2}", self.bloom_intensity),
            control_keys::ANAMORPHIC_INTENSITY => format!("{:.2}", self.anamorphic_intensity),
            control_keys::SKY_INTENSITY => format!("{:.2}", self.sky_intensity),
            _ => String::new(),
        }
    }

    fn paused(&self) -> bool {
        self.paused
    }

    fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    fn auto_orbit(&self) -> bool {
        self.auto_orbit
    }

    fn toggle_auto_orbit(&mut self) {
        self.auto_orbit = !self.auto_orbit;
    }

    fn reset_camera(&mut self) {
        let idx = self.active_preset.unwrap_or(2);
        let p = &PRESETS[idx];
        self.camera_mode = p.camera_mode;
        self.camera.fly_to(p, 1.0);
    }

    fn trigger_special_action(&mut self) {
        self.camera_mode = if self.camera_mode == 1 { 0 } else { 1 };
        self.camera.set_mode(self.camera_mode);
        self.active_preset = None;
    }

    fn hud_metadata(
        &self,
        assets: &SharedGpuAssets,
        fps: f32,
        sample_count: u32,
        max_samples: u32,
    ) -> HudMetadata {
        let tel = compute_warp_telemetry(
            self.metric_type,
            self.bubble_radius as f64,
            self.sigma_safe(),
            self.warp_velocity as f64,
        );
        let preset_badge = self
            .active_preset
            .and_then(|i| PRESETS.get(i))
            .map(|p| p.meta.full_name.to_string())
            .unwrap_or_else(|| "Custom".to_string());
        let secondary_badge = if assets.sky_map_loaded {
            "4K Milky Way".to_string()
        } else {
            "Procedural Sky".to_string()
        };
        let york_str = if tel.peak_york.abs() < 1e-4 {
            "0.00".to_string()
        } else {
            format!("±{:.2}", tel.peak_york.abs())
        };
        let horizon_str = if tel.has_horizon {
            format!("{:.1}°", tel.horizon_angle_deg)
        } else {
            "None".to_string()
        };
        let peak_t00 = if self.last_integral[2] > 1e-6 {
            if self.last_integral[0] < -self.last_integral[1] {
                -(self.last_integral[2] as f64)
            } else {
                self.last_integral[2] as f64
            }
        } else {
            tel.peak_energy_density
        };
        let t00_str = if peak_t00.abs() < 1e-12 {
            "0.00e+0".to_string()
        } else {
            format!("{:.2e}", peak_t00)
        };
        let int_str = if self.last_integral[0].abs() > 1e-4 {
            format!(" · ∫T₀₀⁻ {:.1}", self.last_integral[0])
        } else {
            String::new()
        };
        let haz_str = if self.last_integral[3] > 1e-3 {
            format!(" · Blueshift {:.2}", self.last_integral[3])
        } else {
            String::new()
        };

        HudMetadata {
            brand_title: "ALCUBIERRE WARP",
            preset_badge,
            secondary_badge,
            secondary_badge_warm: false,
            drawer_title: "WARP PHYSICS & OPTICS",
            drawer_subtitle: format!(
                "{} · T_00 {}{}{}",
                tel.metric_label, t00_str, int_str, haz_str
            ),
            hint_text: "Drag to orbit/look · Scroll to zoom · T Bridge/Chase · Space Still · H HUD",
            telemetry: [
                TelemetryCell {
                    label: "WARP SPEED",
                    unit: "vs/c",
                    value: format!("{:.2} c", tel.warp_velocity),
                },
                TelemetryCell {
                    label: "PEAK YORK",
                    unit: "θmax",
                    value: york_str,
                },
                TelemetryCell {
                    label: "DOPPLER",
                    unit: "gfwd/gaft",
                    value: format!("{:.2} / {:.2}", tel.g_forward, tel.g_aft.max(0.0)),
                },
                TelemetryCell {
                    label: "CAUSAL HORIZON",
                    unit: "θH",
                    value: horizon_str,
                },
                TelemetryCell {
                    label: "CAMERA MODE",
                    unit: "",
                    value: if self.camera_mode == 1 {
                        "Inside Bridge".to_string()
                    } else {
                        "External Chase".to_string()
                    },
                },
                TelemetryCell {
                    label: "FRAME",
                    unit: "FPS · AA",
                    value: format!("{} · {}/{}", fps.round() as u32, sample_count, max_samples),
                },
            ],
            special_action: Some(SpecialActionUi {
                label: if self.camera_mode == 1 {
                    "Chase"
                } else {
                    "Bridge"
                },
                key_hint: "T",
                active: self.camera_mode == 1,
            }),
            orbit_toggle_label: "Orbit",
        }
    }

    fn step(&mut self, dt: f32, input: &SimInput) -> StepOutcome {
        if !self.paused {
            self.sim_time += dt.clamp(0.0, 0.05);
        }
        self.camera.update(dt, self.paused, self.auto_orbit, input);
        StepOutcome {
            camera_moved: self.camera.moved,
            sim_time: self.sim_time,
            reset_accumulation: false,
        }
    }

    fn rebuild_bind_groups(&mut self, assets: &mut SharedGpuAssets) {
        self.bind_group = assets.build_standard_bind_group("warp-bg", &self.ubo, None);
    }

    fn supports_cursor_probe(&self) -> bool {
        true
    }

    fn encode_frame_profiled(
        &mut self,
        assets: &SharedGpuAssets,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        render_width: u32,
        render_height: u32,
        frame_index: u32,
        jitter: [f32; 2],
        _dt: f32,
        _hard_reset: bool,
        profiler: Option<&mut GpuPassProfiler>,
    ) {
        self.encode_frame_inner(
            assets,
            encoder,
            scene_view,
            render_width,
            render_height,
            frame_index,
            jitter,
            profiler,
            None,
        );
    }

    fn encode_frame_timed(
        &mut self,
        assets: &SharedGpuAssets,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        render_width: u32,
        render_height: u32,
        frame_index: u32,
        jitter: [f32; 2],
        _dt: f32,
        _hard_reset: bool,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        self.encode_frame_inner(
            assets,
            encoder,
            scene_view,
            render_width,
            render_height,
            frame_index,
            jitter,
            None,
            timestamp_writes,
        );
    }
}

impl WarpDriveSim {
    #[allow(clippy::too_many_arguments)]
    fn encode_frame_inner(
        &mut self,
        assets: &SharedGpuAssets,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        render_width: u32,
        render_height: u32,
        frame_index: u32,
        jitter: [f32; 2],
        mut profiler: Option<&mut GpuPassProfiler>,
        fallback_render_ts: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let _ = self.poll_energy_integral(assets);

        let r = self.bubble_radius.max(0.5);
        let sigma = self.wall_thickness.max(0.3);
        let v_s = self.warp_velocity.max(0.0);
        let metric_f = (self.metric_type.clamp(0, 3)) as f32;
        let metric_sig = [metric_f, r, sigma, v_s];
        let metric_changed = self
            .last_metric_sig
            .is_none_or(|prev| (0..4).any(|k| (prev[k] - metric_sig[k]).abs() > 1e-5));
        let extent = (r * 1.9 + 4.0 / sigma.max(0.35)).max(6.6);
        let slice_on = if self.energy_slice_overlay != 0 { 1 } else { 0 };

        if metric_changed || slice_on != self.last_slice_overlay {
            let meta: [f32; 8] = [
                extent,
                r,
                sigma,
                v_s,
                slice_on as f32,
                metric_f,
                METRIC_GRID_SIZE as f32,
                0.0,
            ];
            assets
                .queue
                .write_buffer(&self.vol_meta_ubo, 0, bytemuck::cast_slice(&meta));
            self.last_slice_overlay = slice_on;
        }

        if metric_changed {
            let bake_u: [f32; 8] = [
                extent,
                r,
                sigma,
                v_s,
                METRIC_GRID_SIZE as f32,
                metric_f,
                0.0,
                0.0,
            ];
            assets
                .queue
                .write_buffer(&self.bake_ubo, 0, bytemuck::cast_slice(&bake_u));
            self.last_metric_sig = Some(metric_sig);

            {
                let ts = profiler
                    .as_deref_mut()
                    .and_then(|p| p.compute_timestamp_writes_for(PassCategory::Raymarch));
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("warp-metric-bake-and-reduce"),
                    timestamp_writes: ts,
                });
                cp.set_pipeline(&self.pipelines.bake_pipeline);
                cp.set_bind_group(0, &self.bake_bg, &[]);
                let wg = METRIC_GRID_SIZE / 4;
                cp.dispatch_workgroups(wg, wg, wg);

                cp.set_pipeline(&self.pipelines.reduce_tiles_pipeline);
                cp.set_bind_group(0, &self.reduce_bg, &[]);
                cp.dispatch_workgroups(6, 6, 6);

                cp.set_pipeline(&self.pipelines.reduce_final_pipeline);
                cp.set_bind_group(0, &self.reduce_bg, &[]);
                cp.dispatch_workgroups(1, 1, 1);
            }
            self.pending_reduce_copy = true;
        }

        if self.pending_reduce_copy {
            let ring_len = self.reduce_ring.len();
            let chosen = (0..ring_len)
                .map(|i| (self.reduce_write_idx + i) % ring_len)
                .find(|&idx| self.reduce_ring[idx].state == ReduceSlotState::Idle);
            if let Some(idx) = chosen {
                encoder.copy_buffer_to_buffer(
                    &self.reduce_result_buf,
                    0,
                    &self.reduce_ring[idx].buffer,
                    0,
                    16,
                );
                self.reduce_ring[idx].state = ReduceSlotState::CopyEncoded;
                self.reduce_write_idx = (idx + 1) % ring_len;
                self.pending_reduce_copy = false;
            }
        }

        let ubo_data = self.build_uniforms(render_width, render_height, frame_index, jitter);
        assets
            .queue
            .write_buffer(&self.ubo, 0, bytemuck::bytes_of(&ubo_data));
        let render_ts = profiler
            .and_then(|p| p.timestamp_writes_for(PassCategory::Raymarch))
            .or(fallback_render_ts);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("warp-raytrace"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: render_ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipelines.render_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, &self.vol_bg, &[]);
        pass.set_bind_group(2, assets.cursor_probe.bind_group(), &[]);
        pass.draw(0..3, 0..1);
    }

    fn sigma_safe(&self) -> f64 {
        self.wall_thickness as f64
    }
}
