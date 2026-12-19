pub mod physics;
pub mod presets;

pub use physics::*;
pub use presets::*;

use bytemuck::{Pod, Zeroable};

use crate::renderer::post::{PostFrameParams, PostTuning, TaaCameraFrame};
use crate::renderer::profiler::{GpuPassProfiler, PassCategory};
use crate::renderer::{PulsarPipelines, SharedGpuAssets};
use crate::sims::{
    ControlItem, ControlKind, ControlSection, HudMetadata, PresetMeta, SimId, SimInput, Simulation,
    StepOutcome, TelemetryCell, control_keys, ease_out_cubic, step_critically_damped,
    wrap_angle_delta,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PulsarMagBakeUniforms {
    obl_twist_lc_dens: [f32; 4],
    mag_half_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PwnSimUniforms {
    time_dt_spin_pwn: [f32; 4],
    jet_lc_reset_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PulsarUniforms {
    resolution_time_frame: [f32; 4],
    jitter_fov_lensing: [f32; 4],
    cam_pos_compactness: [f32; 4],
    cam_right_spin_a: [f32; 4],
    cam_up_beta_eq: [f32; 4],
    cam_fwd_phase: [f32; 4],
    magnet_params: [f32; 4],
    beam_pwn_params: [f32; 4],
    sky_params: [f32; 4],
    quality_params: [f32; 4],
    extra_params: [f32; 4],
}

fn clamp_pivot(p: [f32; 3]) -> [f32; 3] {
    let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    if len > MAX_PIVOT_RADIUS {
        let s = MAX_PIVOT_RADIUS / len;
        [p[0] * s, p[1] * s, p[2] * s]
    } else {
        p
    }
}

#[derive(Clone, Copy)]
struct PulsarPose {
    pos: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
}

fn compute_pulsar_pose(
    distance: f32,
    pivot: [f32; 3],
    azimuth: f32,
    elevation: f32,
    roll: f32,
    look_yaw: f32,
    look_pitch: f32,
) -> PulsarPose {
    let safe_dist = distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
    let (sel, cel) = elevation.sin_cos();
    let (saz, caz) = azimuth.sin_cos();

    let f0 = [cel * saz, -sel, -cel * caz];
    let r0 = [caz, 0.0, saz];
    let u0 = [sel * saz, cel, -sel * caz];

    let pos = [
        pivot[0] - f0[0] * safe_dist,
        pivot[1] - f0[1] * safe_dist,
        pivot[2] - f0[2] * safe_dist,
    ];

    let (sy, cy) = look_yaw.sin_cos();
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

    let (sp, cp) = look_pitch.sin_cos();
    let forward = [
        cp * fy[0] + sp * u0[0],
        cp * fy[1] + sp * u0[1],
        cp * fy[2] + sp * u0[2],
    ];
    let u_p = [
        -sp * fy[0] + cp * u0[0],
        -sp * fy[1] + cp * u0[1],
        -sp * fy[2] + cp * u0[2],
    ];

    let (sr, cr) = roll.sin_cos();
    let right = [
        cr * ry[0] + sr * u_p[0],
        cr * ry[1] + sr * u_p[1],
        cr * ry[2] + sr * u_p[2],
    ];
    let up = [
        -sr * ry[0] + cr * u_p[0],
        -sr * ry[1] + cr * u_p[1],
        -sr * ry[2] + cr * u_p[2],
    ];

    PulsarPose {
        pos,
        right,
        up,
        forward,
    }
}

struct PulsarFlight {
    elapsed: f32,
    duration: f32,
    start_dist: f32,
    start_pivot: [f32; 3],
    start_el: f32,
    start_az: f32,
    start_roll: f32,
    start_fov: f32,
    start_yaw: f32,
    start_pitch: f32,
    end_dist: f32,
    end_pivot: [f32; 3],
    end_el: f32,
    end_az: f32,
    end_roll: f32,
    end_fov: f32,
    end_yaw: f32,
    end_pitch: f32,
}

struct PulsarCamera {
    distance: f32,
    pivot: [f32; 3],
    elevation: f32,
    azimuth: f32,
    roll: f32,
    fov: f32,
    look_yaw: f32,
    look_pitch: f32,

    target_distance: f32,
    target_pivot: [f32; 3],
    target_elevation: f32,
    target_azimuth: f32,
    target_roll: f32,
    target_fov: f32,
    target_look_yaw: f32,
    target_look_pitch: f32,

    vel_distance: f32,
    vel_pivot: [f32; 3],
    vel_elevation: f32,
    vel_azimuth: f32,
    vel_roll: f32,
    vel_fov: f32,
    vel_look_yaw: f32,
    vel_look_pitch: f32,

    flight: Option<PulsarFlight>,
    auto_orbit_time: f32,
    auto_base_elevation: f32,
    interaction_cooldown: f32,

    pose: PulsarPose,
    moved: bool,
    prev_sig: Option<[f32; 13]>,
}

impl PulsarCamera {
    fn from_preset(p: &PulsarPreset) -> Self {
        let d0 = p.distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
        let piv0 = clamp_pivot(p.pivot);
        let el0 = (p.elevation_deg * DEG2RAD).clamp(MIN_ELEVATION, MAX_ELEVATION);
        let az0 = p.azimuth_deg * DEG2RAD;
        let roll0 = (p.roll_deg * DEG2RAD).clamp(MIN_ROLL, MAX_ROLL);
        let fov0 = (p.fov_deg * DEG2RAD).clamp(MIN_FOV, MAX_FOV);
        let yaw0 = p.look_yaw_deg * DEG2RAD;
        let pitch0 = (p.look_pitch_deg * DEG2RAD).clamp(MIN_LOOK_PITCH, MAX_LOOK_PITCH);

        let mut cam = Self {
            distance: d0,
            pivot: piv0,
            elevation: el0,
            azimuth: az0,
            roll: roll0,
            fov: fov0,
            look_yaw: yaw0,
            look_pitch: pitch0,
            target_distance: d0,
            target_pivot: piv0,
            target_elevation: el0,
            target_azimuth: az0,
            target_roll: roll0,
            target_fov: fov0,
            target_look_yaw: yaw0,
            target_look_pitch: pitch0,
            vel_distance: 0.0,
            vel_pivot: [0.0; 3],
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
            pose: compute_pulsar_pose(d0, piv0, az0, el0, roll0, yaw0, pitch0),
            moved: true,
            prev_sig: None,
        };
        cam.recompute_basis();
        cam
    }

    fn fly_to(&mut self, p: &PulsarPreset, duration: f32) {
        let dest_dist = p.distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
        let dest_pivot = clamp_pivot(p.pivot);
        let dest_el = (p.elevation_deg * DEG2RAD).clamp(MIN_ELEVATION, MAX_ELEVATION);
        let dest_az = self.azimuth + wrap_angle_delta(p.azimuth_deg * DEG2RAD - self.azimuth);
        let dest_roll = (p.roll_deg * DEG2RAD).clamp(MIN_ROLL, MAX_ROLL);
        let dest_fov = (p.fov_deg * DEG2RAD).clamp(MIN_FOV, MAX_FOV);
        let dest_yaw = self.look_yaw + wrap_angle_delta(p.look_yaw_deg * DEG2RAD - self.look_yaw);
        let dest_pitch = (p.look_pitch_deg * DEG2RAD).clamp(MIN_LOOK_PITCH, MAX_LOOK_PITCH);

        if duration <= 0.0 {
            self.flight = None;
            self.distance = dest_dist;
            self.target_distance = dest_dist;
            self.pivot = dest_pivot;
            self.target_pivot = dest_pivot;
            self.elevation = dest_el;
            self.target_elevation = dest_el;
            self.azimuth = dest_az;
            self.target_azimuth = dest_az;
            self.roll = dest_roll;
            self.target_roll = dest_roll;
            self.fov = dest_fov;
            self.target_fov = dest_fov;
            self.look_yaw = dest_yaw;
            self.target_look_yaw = dest_yaw;
            self.look_pitch = dest_pitch;
            self.target_look_pitch = dest_pitch;
            self.vel_distance = 0.0;
            self.vel_pivot = [0.0; 3];
            self.vel_elevation = 0.0;
            self.vel_azimuth = 0.0;
            self.vel_roll = 0.0;
            self.vel_fov = 0.0;
            self.vel_look_yaw = 0.0;
            self.vel_look_pitch = 0.0;
            self.auto_base_elevation = dest_el;
            self.auto_orbit_time = 0.0;
            self.interaction_cooldown = 0.0;
            self.recompute_basis();
            self.moved = true;
        } else {
            self.flight = Some(PulsarFlight {
                elapsed: 0.0,
                duration,
                start_dist: self.distance,
                start_pivot: self.pivot,
                start_el: self.elevation,
                start_az: self.azimuth,
                start_roll: self.roll,
                start_fov: self.fov,
                start_yaw: self.look_yaw,
                start_pitch: self.look_pitch,
                end_dist: dest_dist,
                end_pivot: dest_pivot,
                end_el: dest_el,
                end_az: dest_az,
                end_roll: dest_roll,
                end_fov: dest_fov,
                end_yaw: dest_yaw,
                end_pitch: dest_pitch,
            });
            self.vel_distance = 0.0;
            self.vel_pivot = [0.0; 3];
            self.vel_elevation = 0.0;
            self.vel_azimuth = 0.0;
            self.vel_roll = 0.0;
            self.vel_fov = 0.0;
            self.vel_look_yaw = 0.0;
            self.vel_look_pitch = 0.0;
            self.interaction_cooldown = 0.0;
        }
    }

    fn cancel_flight(&mut self) {
        if self.flight.take().is_some() {
            self.target_distance = self.distance;
            self.target_pivot = self.pivot;
            self.target_elevation = self.elevation;
            self.target_azimuth = self.azimuth;
            self.target_roll = self.roll;
            self.target_fov = self.fov;
            self.target_look_yaw = self.look_yaw;
            self.target_look_pitch = self.look_pitch;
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
                } else if input.shift_down {
                    self.target_look_yaw += dx * scale * 2.5;
                    self.target_look_pitch = (self.target_look_pitch - dy * scale * 2.1)
                        .clamp(MIN_LOOK_PITCH, MAX_LOOK_PITCH);
                } else {
                    self.target_azimuth += dx * scale * 3.0;
                    self.target_elevation = (self.target_elevation + dy * scale * 2.3)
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
            let factor = (delta * 0.00115).exp();
            self.target_distance =
                (self.target_distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
            self.mark_interaction();
        }

        if input.any_key_held() {
            interacting = true;
            self.cancel_flight();
            let orbit_rate = 0.85 * cdt;
            let elev_rate = 0.65 * cdt;
            let roll_rate = 0.75 * cdt;
            let zoom_factor = (0.75 * cdt).exp();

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
                self.target_distance =
                    (self.target_distance / zoom_factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
            }
            if input.key_s {
                self.target_distance =
                    (self.target_distance * zoom_factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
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

            self.distance =
                (f.start_dist + (f.end_dist - f.start_dist) * e).clamp(MIN_DISTANCE, MAX_DISTANCE);
            for i in 0..3 {
                self.pivot[i] = f.start_pivot[i] + (f.end_pivot[i] - f.start_pivot[i]) * e;
            }
            self.elevation = f.start_el + (f.end_el - f.start_el) * e;
            self.azimuth = f.start_az + (f.end_az - f.start_az) * e;
            self.roll = f.start_roll + (f.end_roll - f.start_roll) * e;
            self.fov = f.start_fov + (f.end_fov - f.start_fov) * e;
            self.look_yaw = f.start_yaw + (f.end_yaw - f.start_yaw) * e;
            self.look_pitch = f.start_pitch + (f.end_pitch - f.start_pitch) * e;

            self.target_distance = self.distance;
            self.target_pivot = self.pivot;
            self.target_elevation = self.elevation;
            self.target_azimuth = self.azimuth;
            self.target_roll = self.roll;
            self.target_fov = self.fov;
            self.target_look_yaw = self.look_yaw;
            self.target_look_pitch = self.look_pitch;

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
                self.target_azimuth += AUTO_ORBIT_SPEED * ramp * cdt;
                self.target_elevation = (self.auto_base_elevation
                    + (self.auto_orbit_time * AUTO_BREATH_FREQ).sin() * AUTO_BREATH_AMP * ramp)
                    .clamp(MIN_ELEVATION, MAX_ELEVATION);
            }

            if cdt > 0.0 {
                let (nd, vd) = step_critically_damped(
                    self.distance,
                    self.vel_distance,
                    self.target_distance,
                    SPRING_OMEGA,
                    cdt,
                );
                self.distance = nd.clamp(MIN_DISTANCE, MAX_DISTANCE);
                self.vel_distance = vd;

                for i in 0..3 {
                    let (np, vp) = step_critically_damped(
                        self.pivot[i],
                        self.vel_pivot[i],
                        self.target_pivot[i],
                        SPRING_OMEGA,
                        cdt,
                    );
                    self.pivot[i] = np;
                    self.vel_pivot[i] = vp;
                }

                let (ne, ve) = step_critically_damped(
                    self.elevation,
                    self.vel_elevation,
                    self.target_elevation,
                    SPRING_OMEGA,
                    cdt,
                );
                self.elevation = ne;
                self.vel_elevation = ve;

                let (na, va) = step_critically_damped(
                    self.azimuth,
                    self.vel_azimuth,
                    self.target_azimuth,
                    SPRING_OMEGA,
                    cdt,
                );
                self.azimuth = na;
                self.vel_azimuth = va;

                let (nr, vr) = step_critically_damped(
                    self.roll,
                    self.vel_roll,
                    self.target_roll,
                    SPRING_OMEGA,
                    cdt,
                );
                self.roll = nr;
                self.vel_roll = vr;

                let (nf, vf) = step_critically_damped(
                    self.fov,
                    self.vel_fov,
                    self.target_fov,
                    SPRING_OMEGA,
                    cdt,
                );
                self.fov = nf;
                self.vel_fov = vf;

                let (ny, vy) = step_critically_damped(
                    self.look_yaw,
                    self.vel_look_yaw,
                    self.target_look_yaw,
                    SPRING_OMEGA,
                    cdt,
                );
                self.look_yaw = ny;
                self.vel_look_yaw = vy;

                let (np, vp) = step_critically_damped(
                    self.look_pitch,
                    self.vel_look_pitch,
                    self.target_look_pitch,
                    SPRING_OMEGA,
                    cdt,
                );
                self.look_pitch = np;
                self.vel_look_pitch = vp;
            }
        }

        self.recompute_basis();
    }

    fn recompute_basis(&mut self) {
        self.pose = compute_pulsar_pose(
            self.distance,
            self.pivot,
            self.azimuth,
            self.elevation,
            self.roll,
            self.look_yaw,
            self.look_pitch,
        );
        let sig = [
            self.pose.pos[0],
            self.pose.pos[1],
            self.pose.pos[2],
            self.pose.right[0],
            self.pose.right[1],
            self.pose.right[2],
            self.pose.up[0],
            self.pose.up[1],
            self.pose.up[2],
            self.pose.forward[0],
            self.pose.forward[1],
            self.pose.forward[2],
            self.fov,
        ];
        if let Some(prev) = self.prev_sig {
            let mut max_diff = 0.0_f32;
            for i in 0..13 {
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

pub struct PulsarSim {
    active_preset: Option<usize>,
    lensing_mode: i32,
    compactness: f32,
    spin_period_ms: f32,
    spin_visual_speed: f32,
    spin_phase: f32,

    obliquity_deg: f32,
    twist_shear: f32,
    beam_intensity: f32,
    plasma_density: f32,
    pwn_visibility: f32,
    polar_cap_temp_k: f32,
    crust_temp_k: f32,
    beam_cone_half_angle: f32,
    magnetar_crack_glow: f32,
    pwn_jet_power: f32,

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
    camera: PulsarCamera,

    pipelines: PulsarPipelines,
    ubo: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    mag_bake_ubo: wgpu::Buffer,
    mag_meta_ubo: wgpu::Buffer,
    pwn_sim_ubo: wgpu::Buffer,
    _mag_vol_tex: wgpu::Texture,
    _pwn_vol_tex: wgpu::Texture,
    _pwn_particles_buf: wgpu::Buffer,
    _pwn_splat_buf: wgpu::Buffer,
    mag_bake_bg: wgpu::BindGroup,
    pwn_bg: wgpu::BindGroup,
    extra_bg: wgpu::BindGroup,
    last_mag_sig: Option<[f32; 4]>,
    pwn_ready: bool,
}

impl PulsarSim {
    pub fn pwn_particles_buffer(&self) -> &wgpu::Buffer {
        &self._pwn_particles_buf
    }

    pub fn pwn_particle_count(&self) -> u32 {
        PWN_PARTICLE_COUNT
    }

    pub fn new(assets: &mut SharedGpuAssets) -> Self {
        let p = &PRESETS[0];
        let pipelines = assets.get_or_create_pulsar_pipelines();
        let ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pulsar-ubo"),
            size: std::mem::size_of::<PulsarUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = assets.build_standard_bind_group("pulsar-bg", &ubo, None);

        let mag_bake_ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pulsar-mag-bake-ubo"),
            size: std::mem::size_of::<PulsarMagBakeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mag_meta_ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pulsar-mag-meta-ubo"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pwn_sim_ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pulsar-pwn-sim-ubo"),
            size: std::mem::size_of::<PwnSimUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mag_vol_tex = assets.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pulsar-mag-vol-3d"),
            size: wgpu::Extent3d {
                width: MAG_VOL_SIZE,
                height: MAG_VOL_SIZE,
                depth_or_array_layers: MAG_VOL_SIZE,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let mag_vol_view = mag_vol_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let pwn_vol_tex = assets.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pulsar-pwn-vol-3d"),
            size: wgpu::Extent3d {
                width: PWN_GRID_X,
                height: PWN_GRID_Y,
                depth_or_array_layers: PWN_GRID_Z,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let pwn_vol_view = pwn_vol_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let pwn_particles_buf = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pulsar-pwn-particles"),
            size: (PWN_PARTICLE_COUNT * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pwn_splat_buf = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pulsar-pwn-splat"),
            size: (PWN_GRID_X * PWN_GRID_Y * PWN_GRID_Z * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mag_bake_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pulsar-mag-bake-bg"),
            layout: &pipelines.mag_bake_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: mag_bake_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&assets.volume_noise_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&assets.s_volume_repeat),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&mag_vol_view),
                },
            ],
        });

        let pwn_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pulsar-pwn-bg"),
            layout: &pipelines.pwn_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pwn_sim_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pwn_particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pwn_splat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&pwn_vol_view),
                },
            ],
        });

        let extra_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pulsar-extra-bg"),
            layout: &pipelines.extra_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: mag_meta_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&mag_vol_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&pwn_vol_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&pipelines.s_mag_clamp),
                },
            ],
        });

        let mut sim = Self {
            active_preset: Some(0),
            lensing_mode: p.lensing_mode,
            compactness: p.compactness,
            spin_period_ms: p.spin_period_ms,
            spin_visual_speed: p.spin_visual_speed,
            spin_phase: 0.0,
            obliquity_deg: p.obliquity_deg,
            twist_shear: p.twist_shear,
            beam_intensity: p.beam_intensity,
            plasma_density: p.plasma_density,
            pwn_visibility: p.pwn_visibility,
            polar_cap_temp_k: p.polar_cap_temp_k,
            crust_temp_k: p.crust_temp_k,
            beam_cone_half_angle: p.beam_cone_half_angle,
            magnetar_crack_glow: p.magnetar_crack_glow,
            pwn_jet_power: p.pwn_jet_power,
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
            camera: PulsarCamera::from_preset(p),
            pipelines,
            ubo,
            bind_group,
            mag_bake_ubo,
            mag_meta_ubo,
            pwn_sim_ubo,
            _mag_vol_tex: mag_vol_tex,
            _pwn_vol_tex: pwn_vol_tex,
            _pwn_particles_buf: pwn_particles_buf,
            _pwn_splat_buf: pwn_splat_buf,
            mag_bake_bg,
            pwn_bg,
            extra_bg,
            last_mag_sig: None,
            pwn_ready: false,
        };
        sim.bootstrap_pwn(assets);
        sim
    }

    fn bootstrap_pwn(&mut self, assets: &SharedGpuAssets) {
        let tel = self.telemetry();
        let u = PwnSimUniforms {
            time_dt_spin_pwn: [0.0, 0.025, self.spin_visual_speed, self.pwn_visibility],
            jet_lc_reset_pad: [
                self.pwn_jet_power,
                tel.r_light_cyl_vis as f32,
                0.0,
                PWN_PARTICLE_COUNT as f32,
            ],
        };
        assets
            .queue
            .write_buffer(&self.pwn_sim_ubo, 0, bytemuck::bytes_of(&u));
        let mut enc = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pulsar-pwn-boot"),
            });
        let wg_p = PWN_PARTICLE_COUNT.div_ceil(128);
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pulsar-pwn-boot-sim"),
                timestamp_writes: None,
            });
            p.set_bind_group(0, &self.pwn_bg, &[]);
            p.set_pipeline(&self.pipelines.pwn_init_pipeline);
            p.dispatch_workgroups(wg_p, 1, 1);
            p.set_pipeline(&self.pipelines.pwn_step_pipeline);
            for _ in 0..16 {
                p.dispatch_workgroups(wg_p, 1, 1);
            }
        }
        enc.clear_buffer(&self._pwn_splat_buf, 0, None);
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pulsar-pwn-boot-splat"),
                timestamp_writes: None,
            });
            p.set_bind_group(0, &self.pwn_bg, &[]);
            p.set_pipeline(&self.pipelines.pwn_splat_pipeline);
            p.dispatch_workgroups(wg_p, 1, 1);
            p.set_pipeline(&self.pipelines.pwn_resolve_pipeline);
            p.dispatch_workgroups(
                PWN_GRID_X.div_ceil(4),
                PWN_GRID_Y.div_ceil(4),
                PWN_GRID_Z.div_ceil(4),
            );
        }
        assets.queue.submit([enc.finish()]);
        self.pwn_ready = true;
    }

    fn telemetry(&self) -> PulsarTelemetry {
        compute_pulsar_telemetry(
            self.compactness as f64,
            self.spin_period_ms as f64,
            self.spin_visual_speed as f64,
            self.lensing_mode,
            self.obliquity_deg as f64,
        )
    }

    fn build_uniforms(
        &self,
        render_width: u32,
        render_height: u32,
        frame_index: u32,
        jitter: [f32; 2],
        is_progressive: bool,
    ) -> PulsarUniforms {
        let tel = self.telemetry();
        PulsarUniforms {
            resolution_time_frame: [
                render_width as f32,
                render_height as f32,
                self.sim_time,
                frame_index as f32,
            ],
            jitter_fov_lensing: [
                jitter[0],
                jitter[1],
                self.camera.fov,
                tel.lensing_strength as f32,
            ],
            cam_pos_compactness: [
                self.camera.pose.pos[0],
                self.camera.pose.pos[1],
                self.camera.pose.pos[2],
                tel.compactness as f32,
            ],
            cam_right_spin_a: [
                self.camera.pose.right[0],
                self.camera.pose.right[1],
                self.camera.pose.right[2],
                tel.spin_a as f32,
            ],
            cam_up_beta_eq: [
                self.camera.pose.up[0],
                self.camera.pose.up[1],
                self.camera.pose.up[2],
                tel.beta_eq as f32,
            ],
            cam_fwd_phase: [
                self.camera.pose.forward[0],
                self.camera.pose.forward[1],
                self.camera.pose.forward[2],
                self.spin_phase,
            ],
            magnet_params: [
                tel.obliquity_rad as f32,
                self.twist_shear,
                tel.r_light_cyl_vis as f32,
                self.plasma_density,
            ],
            beam_pwn_params: [
                self.beam_intensity,
                self.pwn_visibility,
                self.polar_cap_temp_k,
                self.crust_temp_k,
            ],
            sky_params: [
                self.sky_intensity,
                self.sky_mode as f32,
                self.sky_rot[0],
                self.sky_rot[1],
            ],
            quality_params: [
                self.quality as f32,
                self.spin_visual_speed,
                if is_progressive { 1.0 } else { 0.0 },
                tel.surface_redshift_z as f32,
            ],
            extra_params: [
                self.beam_cone_half_angle,
                self.magnetar_crack_glow,
                self.pwn_jet_power,
                0.0,
            ],
        }
    }
}

impl Simulation for PulsarSim {
    fn id(&self) -> SimId {
        SimId::Pulsar
    }

    fn supports_cursor_probe(&self) -> bool {
        true
    }

    fn post_tuning(&self) -> PostTuning {
        PostTuning::pulsar()
    }

    fn taa_camera_frame(&self) -> Option<TaaCameraFrame> {
        Some(TaaCameraFrame::from_axes(
            self.camera.pose.right,
            self.camera.pose.up,
            self.camera.pose.forward,
            self.camera.pose.pos,
            self.camera.fov,
        ))
    }

    fn post_params(&self, camera_moved: bool, sim_time: f32) -> PostFrameParams {
        let tel = self.telemetry();
        let motion = camera_moved || (!self.paused && tel.omega_vis > 0.0);
        PostFrameParams {
            exposure: self.exposure,
            bloom_intensity: self.bloom_intensity,
            anamorphic_intensity: self.anamorphic_intensity,
            paused: self.paused,
            camera_moved: motion,
            sim_time,
            resolution_scale: self.resolution_scale,
            tuning: PostTuning::pulsar(),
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
            self.lensing_mode = p.lensing_mode;
            self.compactness = p.compactness;
            self.spin_period_ms = p.spin_period_ms;
            self.spin_visual_speed = p.spin_visual_speed;
            self.obliquity_deg = p.obliquity_deg;
            self.twist_shear = p.twist_shear;
            self.beam_intensity = p.beam_intensity;
            self.plasma_density = p.plasma_density;
            self.pwn_visibility = p.pwn_visibility;
            self.polar_cap_temp_k = p.polar_cap_temp_k;
            self.crust_temp_k = p.crust_temp_k;
            self.beam_cone_half_angle = p.beam_cone_half_angle;
            self.magnetar_crack_glow = p.magnetar_crack_glow;
            self.pwn_jet_power = p.pwn_jet_power;
            self.exposure = p.exposure;
            self.bloom_intensity = p.bloom;
            self.anamorphic_intensity = p.anamorphic;
            self.sky_intensity = p.sky_intensity;
            self.sky_mode = p.sky_mode;
            self.sky_rot = p.sky_rot;
            self.auto_orbit = p.auto_orbit;
            self.camera.fly_to(p, 1.1);
        }
    }

    fn control_sections(&self) -> &'static [ControlSection] {
        const SECTIONS: &[ControlSection] = &[
            ControlSection {
                id: "spacetime",
                title: "SPACETIME & SPIN",
                default_open: true,
                items: &[
                    ControlItem {
                        key: control_keys::LENSING_MODE,
                        label: "Spacetime Curvature",
                        kind: ControlKind::Segmented {
                            options: &[(1, "GR Curved"), (0, "Flat Space")],
                        },
                    },
                    ControlItem {
                        key: "compactness",
                        label: "Compactness (M/R)",
                        kind: ControlKind::Range {
                            min: 0.12,
                            max: 0.30,
                            step: 0.005,
                            hints: Some(["0.12 (17.2 km)", "0.30 (6.9 km)"]),
                        },
                    },
                    ControlItem {
                        key: "spinPeriodMs",
                        label: "Spin Period (P)",
                        kind: ControlKind::Range {
                            min: 1.4,
                            max: 500.0,
                            step: 0.1,
                            hints: Some(["1.4 ms (MSP)", "500 ms (Magnetar)"]),
                        },
                    },
                    ControlItem {
                        key: "spinVisualSpeed",
                        label: "Spin Visual Speed",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                ],
            },
            ControlSection {
                id: "magnetosphere",
                title: "MAGNETOSPHERE & PWN",
                default_open: true,
                items: &[
                    ControlItem {
                        key: "obliquityDeg",
                        label: "Magnetic Obliquity (α)",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 90.0,
                            step: 1.0,
                            hints: Some(["0° Aligned", "90° Orthogonal"]),
                        },
                    },
                    ControlItem {
                        key: "twistShear",
                        label: "Magnetospheric Twist",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "beamIntensity",
                        label: "Lighthouse Beam Gain",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "plasmaDensity",
                        label: "Pair-Plasma Density",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "pwnVisibility",
                        label: "PWN Torus & Jets",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.0,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "magnetarCrackGlow",
                        label: "Magnetar Shear Arcs",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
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
                            options: &[(0, "4K Milky Way"), (1, "Procedural")],
                        },
                    },
                    ControlItem {
                        key: control_keys::QUALITY,
                        label: "Ray-Trace Quality",
                        kind: ControlKind::Segmented {
                            options: &[(0, "Performance"), (1, "Balanced"), (2, "Cinema")],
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
            "compactness" => self.compactness,
            "spinPeriodMs" => self.spin_period_ms,
            "spinVisualSpeed" => self.spin_visual_speed,
            "obliquityDeg" => self.obliquity_deg,
            "twistShear" => self.twist_shear,
            "beamIntensity" => self.beam_intensity,
            "plasmaDensity" => self.plasma_density,
            "pwnVisibility" => self.pwn_visibility,
            "magnetarCrackGlow" => self.magnetar_crack_glow,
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
            "compactness" => self.compactness = val,
            "spinPeriodMs" => self.spin_period_ms = val,
            "spinVisualSpeed" => self.spin_visual_speed = val,
            "obliquityDeg" => self.obliquity_deg = val,
            "twistShear" => self.twist_shear = val,
            "beamIntensity" => self.beam_intensity = val,
            "plasmaDensity" => self.plasma_density = val,
            "pwnVisibility" => self.pwn_visibility = val,
            "magnetarCrackGlow" => self.magnetar_crack_glow = val,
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
            control_keys::LENSING_MODE => self.lensing_mode,
            control_keys::SKY_MODE => self.sky_mode,
            control_keys::QUALITY => self.quality,
            control_keys::RESOLUTION_SCALE => (self.resolution_scale * 100.0).round() as i32,
            _ => 0,
        }
    }

    fn set_i32(&mut self, key: &str, val: i32) -> bool {
        match key {
            control_keys::LENSING_MODE => {
                self.lensing_mode = if val == 0 { 0 } else { 1 };
                self.active_preset = None;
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
            "compactness" => format!("{:.3}", self.compactness),
            "spinPeriodMs" => {
                if self.spin_period_ms < 10.0 {
                    format!("{:.2} ms", self.spin_period_ms)
                } else {
                    format!("{:.1} ms", self.spin_period_ms)
                }
            }
            "spinVisualSpeed" => format!("{:.2}×", self.spin_visual_speed),
            "obliquityDeg" => format!("{}°", self.obliquity_deg.round() as i32),
            "twistShear" => format!("{:.2}", self.twist_shear),
            "beamIntensity" => format!("{:.2}", self.beam_intensity),
            "plasmaDensity" => format!("{:.2}", self.plasma_density),
            "pwnVisibility" => format!("{:.2}", self.pwn_visibility),
            "magnetarCrackGlow" => format!("{:.2}", self.magnetar_crack_glow),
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
        let idx = self.active_preset.unwrap_or(0);
        self.camera.fly_to(&PRESETS[idx], 1.0);
    }

    fn hud_metadata(
        &self,
        assets: &SharedGpuAssets,
        fps: f32,
        sample_count: u32,
        max_samples: u32,
    ) -> HudMetadata {
        let tel = self.telemetry();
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

        let curv_label = if self.lensing_mode == 0 {
            "Flat Space"
        } else {
            "GR Curved"
        };

        let lc_km_str = if tel.r_light_cyl_km >= 10000.0 {
            format!("{:.1}k km", tel.r_light_cyl_km / 1000.0)
        } else {
            format!("{} km", tel.r_light_cyl_km.round() as i64)
        };
        let lc_norm_str = if tel.r_light_cyl_norm >= 100.0 {
            format!("{} R*", tel.r_light_cyl_norm.round() as i64)
        } else {
            format!("{:.1} R*", tel.r_light_cyl_norm)
        };
        let spin_freq_str = if tel.spin_freq_hz >= 10.0 {
            format!("{:.1} Hz", tel.spin_freq_hz)
        } else {
            format!("{:.2} Hz", tel.spin_freq_hz)
        };

        HudMetadata {
            brand_title: "MAGNETAR & PULSAR",
            preset_badge,
            secondary_badge,
            secondary_badge_warm: true,
            drawer_title: "MAGNETOSPHERE & GR OPTICS",
            drawer_subtitle: format!(
                "{} · M/R {:.3} · z {:.3}",
                curv_label, tel.compactness, tel.surface_redshift_z
            ),
            hint_text: "Drag to orbit · Right-drag roll · Scroll zoom · Space 128× Still · H HUD",
            telemetry: [
                TelemetryCell {
                    label: "REDSHIFT",
                    unit: "z",
                    value: format!("{:.3}", tel.surface_redshift_z),
                },
                TelemetryCell {
                    label: "VISIBLE CRUST",
                    unit: "f_vis",
                    value: format!("{:.1}%", tel.visible_surface_fraction * 100.0),
                },
                TelemetryCell {
                    label: "LIGHT CYLINDER",
                    unit: "R_LC",
                    value: format!("{lc_km_str} / {lc_norm_str}"),
                },
                TelemetryCell {
                    label: "SPIN FREQ",
                    unit: "f_spin",
                    value: spin_freq_str,
                },
                TelemetryCell {
                    label: "COMPACTNESS",
                    unit: "M/R",
                    value: format!("{:.3} · {:.1} km", tel.compactness, tel.stellar_radius_km),
                },
                TelemetryCell {
                    label: "FRAME",
                    unit: "FPS · AA",
                    value: format!("{} · {}/{}", fps.round() as u32, sample_count, max_samples),
                },
            ],
            special_action: None,
            orbit_toggle_label: "Orbit",
        }
    }

    fn step(&mut self, dt: f32, input: &SimInput) -> StepOutcome {
        let cdt = dt.clamp(0.0, 0.05);
        let tel = self.telemetry();
        if !self.paused {
            self.sim_time += cdt;
            self.spin_phase =
                (self.spin_phase + cdt * tel.omega_vis as f32).rem_euclid(std::f32::consts::TAU);
        }
        self.camera.update(cdt, self.paused, self.auto_orbit, input);
        StepOutcome {
            camera_moved: self.camera.moved,
            sim_time: self.sim_time,
            reset_accumulation: false,
        }
    }

    fn rebuild_bind_groups(&mut self, assets: &mut SharedGpuAssets) {
        self.bind_group = assets.build_standard_bind_group("pulsar-bg", &self.ubo, None);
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
        dt: f32,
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
            dt,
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
        dt: f32,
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
            dt,
            None,
            timestamp_writes,
        );
    }
}

impl PulsarSim {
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
        dt: f32,
        mut profiler: Option<&mut GpuPassProfiler>,
        fallback_render_ts: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let clamped_dt = if dt.is_finite() {
            dt.clamp(0.001, 0.05)
        } else {
            0.018
        };
        let tel = self.telemetry();
        let obl_rad = tel.obliquity_rad as f32;
        let twist = self.twist_shear.max(0.0);
        let r_lc_vis = (tel.r_light_cyl_vis as f32).max(1.5);
        let p_dens = self.plasma_density.max(0.0);
        let r_mag_outer = (r_lc_vis * 1.14).max((r_lc_vis * 1.45).min(10.5));
        let mag_half = (r_mag_outer * 1.04).max(3.8);
        let pwn_half_xz = (r_lc_vis * 2.45).max(9.5);
        let mag_sig = [obl_rad, twist, r_lc_vis, p_dens];
        let need_mag_bake = self
            .last_mag_sig
            .is_none_or(|prev| (0..4).any(|k| (prev[k] - mag_sig[k]).abs() > 1e-4));
        let pwn_vis = self.pwn_visibility.max(0.0);
        let need_pwn_step = !self.paused && pwn_vis > 0.001;

        if need_mag_bake {
            let bake_u = PulsarMagBakeUniforms {
                obl_twist_lc_dens: mag_sig,
                mag_half_pad: [mag_half, 0.0, 0.0, 0.0],
            };
            assets
                .queue
                .write_buffer(&self.mag_bake_ubo, 0, bytemuck::bytes_of(&bake_u));
        }
        if need_pwn_step {
            let pwn_u = PwnSimUniforms {
                time_dt_spin_pwn: [
                    self.sim_time,
                    clamped_dt,
                    self.spin_visual_speed.max(0.0),
                    pwn_vis,
                ],
                jet_lc_reset_pad: [
                    self.pwn_jet_power.max(0.0),
                    r_lc_vis,
                    0.0,
                    PWN_PARTICLE_COUNT as f32,
                ],
            };
            assets
                .queue
                .write_buffer(&self.pwn_sim_ubo, 0, bytemuck::bytes_of(&pwn_u));
        }

        let wg_p = PWN_PARTICLE_COUNT.div_ceil(128);
        if need_mag_bake || need_pwn_step {
            let ts = profiler
                .as_deref_mut()
                .and_then(|p| p.compute_timestamp_writes_for(PassCategory::Raymarch));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pulsar-mag-and-pwn-step"),
                timestamp_writes: ts,
            });
            if need_mag_bake {
                pass.set_pipeline(&self.pipelines.mag_bake_pipeline);
                pass.set_bind_group(0, &self.mag_bake_bg, &[]);
                let wg = MAG_VOL_SIZE.div_ceil(4);
                pass.dispatch_workgroups(wg, wg, wg);
                self.last_mag_sig = Some(mag_sig);
            }
            if need_pwn_step {
                pass.set_pipeline(&self.pipelines.pwn_step_pipeline);
                pass.set_bind_group(0, &self.pwn_bg, &[]);
                pass.dispatch_workgroups(wg_p, 1, 1);
            }
        }

        if need_pwn_step {
            encoder.clear_buffer(&self._pwn_splat_buf, 0, None);
            let ts = profiler
                .as_deref_mut()
                .and_then(|p| p.compute_timestamp_writes_for(PassCategory::Raymarch));
            let mut p = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pulsar-pwn-splat-resolve"),
                timestamp_writes: ts,
            });
            p.set_bind_group(0, &self.pwn_bg, &[]);
            p.set_pipeline(&self.pipelines.pwn_splat_pipeline);
            p.dispatch_workgroups(wg_p, 1, 1);
            p.set_pipeline(&self.pipelines.pwn_resolve_pipeline);
            p.dispatch_workgroups(
                PWN_GRID_X.div_ceil(4),
                PWN_GRID_Y.div_ceil(4),
                PWN_GRID_Z.div_ceil(4),
            );
        }

        let meta = [
            mag_half,
            pwn_half_xz,
            2.4_f32,
            if self.pwn_ready { 1.0 } else { 0.0 },
        ];
        assets
            .queue
            .write_buffer(&self.mag_meta_ubo, 0, bytemuck::cast_slice(&meta));

        let is_progressive = self.paused && !self.camera.moved;
        let ubo_data = self.build_uniforms(
            render_width,
            render_height,
            frame_index,
            jitter,
            is_progressive,
        );
        assets
            .queue
            .write_buffer(&self.ubo, 0, bytemuck::bytes_of(&ubo_data));
        let render_ts = profiler
            .and_then(|p| p.timestamp_writes_for(PassCategory::Raymarch))
            .or(fallback_render_ts);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pulsar-raytrace"),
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
        pass.set_bind_group(1, &self.extra_bg, &[]);
        pass.set_bind_group(2, assets.cursor_probe.bind_group(), &[]);
        pass.draw(0..3, 0..1);
    }
}
