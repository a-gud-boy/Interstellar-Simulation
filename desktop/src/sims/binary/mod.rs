pub mod physics;
pub mod presets;

pub use physics::*;
pub use presets::*;

use std::f32::consts::TAU;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::renderer::post::{PostFrameParams, PostTuning, TaaCameraFrame};
use crate::renderer::profiler::{GpuPassProfiler, PassCategory};
use crate::renderer::{SharedGpuAssets, SimBglKind};
use crate::shaders;
use crate::sims::blackhole::format_thousands;
use crate::sims::{
    ControlSection, HudMetadata, PresetMeta, SimId, SimInput, Simulation, StepOutcome,
    TelemetryCell, control_keys, ease_out_cubic, step_critically_damped, wrap_angle_delta,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TidalUniforms {
    sep_q_omega_dens: [f32; 4],
    bridge_outer_half_t: [f32; 4],
    dt_reset_roche: [f32; 4],
    cav_ringdown_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BinaryUniforms {
    resolution_time_frame: [f32; 4],
    jitter_fov_phase: [f32; 4],
    cam_pos_rel_mode: [f32; 4],
    cam_right_lensing: [f32; 4],
    cam_up_disk_temp: [f32; 4],
    cam_forward_disk_dens: [f32; 4],
    disk_params: [f32; 4],
    gw_sky_params: [f32; 4],
    modes_pad: [i32; 4],
    binary_mass_sep: [f32; 4],
    binary_c1_omega: [f32; 4],
    binary_c2_gw_omega: [f32; 4],
    binary_v1_rh1: [f32; 4],
    binary_v2_rh2: [f32; 4],
    field_ray_consts: [f32; 4],
    flow_consts: [f32; 4],
    rot_trig_sky_trig: [f32; 4],
    sky_y_ringdown: [f32; 4],
}

struct CameraFlight {
    elapsed: f32,
    duration: f32,
    start_log_r: f32,
    start_el: f32,
    start_az: f32,
    start_roll: f32,
    start_fov: f32,
    end_log_r: f32,
    end_el: f32,
    end_az: f32,
    end_roll: f32,
    end_fov: f32,
}

struct BinaryCamera {
    log_radius: f32,
    elevation: f32,
    azimuth: f32,
    roll: f32,
    fov: f32,

    target_log_radius: f32,
    target_elevation: f32,
    target_azimuth: f32,
    target_roll: f32,
    target_fov: f32,

    vel_log_radius: f32,
    vel_elevation: f32,
    vel_azimuth: f32,
    vel_roll: f32,
    vel_fov: f32,

    flight: Option<CameraFlight>,
    auto_orbit_time: f32,
    auto_base_elevation: f32,
    interaction_cooldown: f32,

    pos: [f32; 3],
    basis: [f32; 9],
    moved: bool,
    prev_sig: Option<[f32; 10]>,
}

impl BinaryCamera {
    fn from_preset(p: &BinaryPreset) -> Self {
        let r0 = p.radius.clamp(MIN_RADIUS, MAX_RADIUS);
        let el0 = (p.elevation_deg * DEG2RAD).clamp(MIN_ELEVATION, MAX_ELEVATION);
        let az0 = p.azimuth_deg * DEG2RAD;
        let roll0 = (p.roll_deg * DEG2RAD).clamp(MIN_ROLL, MAX_ROLL);
        let fov0 = (p.fov_deg * DEG2RAD).clamp(MIN_FOV, MAX_FOV);
        let mut cam = Self {
            log_radius: r0.ln(),
            elevation: el0,
            azimuth: az0,
            roll: roll0,
            fov: fov0,
            target_log_radius: r0.ln(),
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

    fn inclination_deg(&self) -> f32 {
        (90.0 - (self.elevation * RAD2DEG).abs()).clamp(5.0, 90.0)
    }

    fn set_inclination_deg(&mut self, incl_deg: f32) {
        let safe_incl = incl_deg.clamp(5.0, 90.0);
        let sign = if self.elevation < -1e-4 { -1.0 } else { 1.0 };
        let target_el = (sign * (90.0 - safe_incl) * DEG2RAD).clamp(MIN_ELEVATION, MAX_ELEVATION);
        self.flight = None;
        self.auto_base_elevation = target_el;
        self.target_elevation = target_el;
    }

    fn fly_to(&mut self, p: &BinaryPreset, duration: f32) {
        let dest_r = p.radius.clamp(MIN_RADIUS, MAX_RADIUS);
        let dest_log_r = dest_r.ln();
        let dest_el = (p.elevation_deg * DEG2RAD).clamp(MIN_ELEVATION, MAX_ELEVATION);
        let dest_az_raw = p.azimuth_deg * DEG2RAD;
        let dest_az = self.azimuth + wrap_angle_delta(dest_az_raw - self.azimuth);
        let dest_roll = (p.roll_deg * DEG2RAD).clamp(MIN_ROLL, MAX_ROLL);
        let dest_fov = (p.fov_deg * DEG2RAD).clamp(MIN_FOV, MAX_FOV);

        self.flight = Some(CameraFlight {
            elapsed: 0.0,
            duration: duration.max(0.01),
            start_log_r: self.log_radius,
            start_el: self.elevation,
            start_az: self.azimuth,
            start_roll: self.roll,
            start_fov: self.fov,
            end_log_r: dest_log_r,
            end_el: dest_el,
            end_az: dest_az,
            end_roll: dest_roll,
            end_fov: dest_fov,
        });
        self.vel_log_radius = 0.0;
        self.vel_elevation = 0.0;
        self.vel_azimuth = 0.0;
        self.vel_roll = 0.0;
        self.vel_fov = 0.0;
        self.interaction_cooldown = 0.0;
    }

    fn cancel_flight(&mut self) {
        if self.flight.take().is_some() {
            self.target_log_radius = self.log_radius;
            self.target_elevation = self.elevation;
            self.target_azimuth = self.azimuth;
            self.target_roll = self.roll;
            self.target_fov = self.fov;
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
                if input.secondary_drag || input.shift_down {
                    self.target_roll =
                        (self.target_roll + dx * scale * 2.2).clamp(MIN_ROLL, MAX_ROLL);
                } else {
                    self.target_azimuth -= dx * scale * 3.1;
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
            self.target_log_radius =
                (self.target_log_radius + delta * 0.00115).clamp(MIN_RADIUS.ln(), MAX_RADIUS.ln());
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
                    (self.target_elevation + elev_rate).clamp(MIN_ELEVATION, MAX_ELEVATION);
            }
            if input.key_down {
                self.target_elevation =
                    (self.target_elevation - elev_rate).clamp(MIN_ELEVATION, MAX_ELEVATION);
            }
            if input.key_w {
                self.target_log_radius =
                    (self.target_log_radius - zoom_rate).clamp(MIN_RADIUS.ln(), MAX_RADIUS.ln());
            }
            if input.key_s {
                self.target_log_radius =
                    (self.target_log_radius + zoom_rate).clamp(MIN_RADIUS.ln(), MAX_RADIUS.ln());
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
            }
        }

        self.recompute_basis();
    }

    fn recompute_basis(&mut self) {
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

pub struct BinaryBhSim {
    active_preset: Option<usize>,

    mass_ratio: f32,
    separation: f32,
    orbital_inclination: f32,
    gw_amplitude: f32,
    inspiral_mode: i32,
    time_warp: f32,
    lensing: f32,
    rel_mode: f32,
    initial_phase_deg: f32,
    disk_temp: f32,
    disk_density: f32,
    bridge_intensity: f32,
    disk_thickness: f32,
    disk_outer_radius: f32,
    turbulence: f32,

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

    orbit: OrbitState,
    camera: BinaryCamera,

    tidal_init_pipeline: Arc<wgpu::ComputePipeline>,
    tidal_pipeline: Arc<wgpu::ComputePipeline>,
    tidal_ubo: wgpu::Buffer,
    _tidal_tex_a: wgpu::Texture,
    _tidal_tex_b: wgpu::Texture,
    tidal_views: [wgpu::TextureView; 2],
    tidal_bgs: [wgpu::BindGroup; 2],
    tidal_read_idx: usize,
    tidal_write_idx: usize,
    tidal_reset: bool,
    last_tidal_sig: Option<[f32; 5]>,

    pipeline: Arc<wgpu::RenderPipeline>,
    ubo: wgpu::Buffer,
    bin_bgs: [wgpu::BindGroup; 2],
}

impl BinaryBhSim {
    pub fn new(assets: &mut SharedGpuAssets) -> Self {
        let p = &PRESETS[0];

        let (tidal_bgl, tidal_init_pipeline, tidal_pipeline) =
            assets.get_or_create_tidal_pipelines();

        let tidal_ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tidal-ubo"),
            size: std::mem::size_of::<TidalUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_tidal_tex = |label: &str| {
            assets.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: TIDAL_SIZE,
                    height: TIDAL_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let tidal_tex_a = make_tidal_tex("tidal-field-a");
        let tidal_tex_b = make_tidal_tex("tidal-field-b");
        let tidal_views = [
            tidal_tex_a.create_view(&wgpu::TextureViewDescriptor::default()),
            tidal_tex_b.create_view(&wgpu::TextureViewDescriptor::default()),
        ];

        let tidal_bgs = [
            assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tidal-bg-0"),
                layout: tidal_bgl.as_ref(),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tidal_ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&tidal_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&assets.s_linear_clamp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&tidal_views[1]),
                    },
                ],
            }),
            assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tidal-bg-1"),
                layout: tidal_bgl.as_ref(),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tidal_ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&tidal_views[1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&assets.s_linear_clamp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&tidal_views[0]),
                    },
                ],
            }),
        ];

        let pipeline = assets.get_or_create_sim_pipeline(
            SimId::BinaryBh,
            "binary",
            SimBglKind::Binary,
            shaders::BINARY,
        );
        let ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("binary-ubo"),
            size: std::mem::size_of::<BinaryUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bin_bgs = [
            assets.build_standard_bind_group("binary-bg-0", &ubo, Some(&tidal_views[0])),
            assets.build_standard_bind_group("binary-bg-1", &ubo, Some(&tidal_views[1])),
        ];

        // Defer initial tidal warmup until first encoded frame so non-default presets
        // do not pay for a discarded 29-pass startup burst.
        Self {
            active_preset: Some(0),
            mass_ratio: p.mass_ratio,
            separation: p.separation,
            orbital_inclination: p.orbital_inclination,
            gw_amplitude: p.gw_amplitude,
            inspiral_mode: p.inspiral_mode,
            time_warp: p.time_warp,
            lensing: p.lensing,
            rel_mode: p.rel_mode,
            initial_phase_deg: p.initial_phase_deg,
            disk_temp: p.disk_temp,
            disk_density: p.disk_density,
            bridge_intensity: p.bridge_intensity,
            disk_thickness: p.disk_thickness,
            disk_outer_radius: p.disk_outer_radius,
            turbulence: p.turbulence,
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
            orbit: OrbitState {
                current_sep: p.separation as f64,
                phase: (p.initial_phase_deg as f64) * std::f64::consts::PI / 180.0,
                in_ringdown: false,
                ringdown_timer: 0.0,
                ringdown_factor: 0.0,
            },
            camera: BinaryCamera::from_preset(p),
            tidal_init_pipeline,
            tidal_pipeline,
            tidal_ubo,
            _tidal_tex_a: tidal_tex_a,
            _tidal_tex_b: tidal_tex_b,
            tidal_views,
            tidal_bgs,
            tidal_read_idx: 0,
            tidal_write_idx: 1,
            tidal_reset: true,
            last_tidal_sig: None,
            pipeline,
            ubo,
            bin_bgs,
        }
    }

    pub fn active_binary_state(&self) -> BinaryState {
        let sep = if self.inspiral_mode == 1 {
            self.orbit.current_sep
        } else {
            self.separation as f64
        };
        let mut s = compute_binary_state(self.mass_ratio as f64, sep, self.orbit.phase);
        s.ringdown_factor = self.orbit.ringdown_factor;
        s
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_tidal(
        &mut self,
        assets: &SharedGpuAssets,
        encoder: &mut wgpu::CommandEncoder,
        bin: &BinaryState,
        field_half_size: f32,
        dt_sec: f32,
        force_reset: bool,
        profiler: Option<&mut GpuPassProfiler>,
    ) {
        let substep_dt = if force_reset {
            0.024_f32
        } else {
            dt_sec.clamp(0.004, 0.033) * 0.5
        };
        let ubo = TidalUniforms {
            sep_q_omega_dens: [
                bin.d as f32,
                bin.q as f32,
                bin.omega as f32,
                self.disk_density,
            ],
            bridge_outer_half_t: [
                self.bridge_intensity,
                self.disk_outer_radius,
                field_half_size,
                self.sim_time,
            ],
            dt_reset_roche: [substep_dt, 0.0, bin.roche_l1 as f32, bin.roche_l2 as f32],
            cav_ringdown_pad: [bin.r_cavity as f32, bin.ringdown_factor as f32, 0.0, 0.0],
        };
        assets
            .queue
            .write_buffer(&self.tidal_ubo, 0, bytemuck::bytes_of(&ubo));

        let wg = TIDAL_SIZE.div_ceil(8);
        let ts = profiler.and_then(|p| p.compute_timestamp_writes_for(PassCategory::Raymarch));
        if force_reset {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tidal-reset-burst"),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&self.tidal_init_pipeline);
            pass.set_bind_group(0, &self.tidal_bgs[self.tidal_read_idx], &[]);
            pass.dispatch_workgroups(wg, wg, 1);
            std::mem::swap(&mut self.tidal_read_idx, &mut self.tidal_write_idx);

            pass.set_pipeline(&self.tidal_pipeline);
            for _ in 0..24 {
                pass.set_bind_group(0, &self.tidal_bgs[self.tidal_read_idx], &[]);
                pass.dispatch_workgroups(wg, wg, 1);
                std::mem::swap(&mut self.tidal_read_idx, &mut self.tidal_write_idx);
            }
        } else {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tidal-compute-pass"),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&self.tidal_pipeline);
            for _ in 0..2 {
                pass.set_bind_group(0, &self.tidal_bgs[self.tidal_read_idx], &[]);
                pass.dispatch_workgroups(wg, wg, 1);
                std::mem::swap(&mut self.tidal_read_idx, &mut self.tidal_write_idx);
            }
        }
        self.tidal_reset = false;
        self.last_tidal_sig = Some([
            bin.q as f32,
            self.disk_density,
            self.bridge_intensity,
            self.disk_outer_radius,
            field_half_size,
        ]);
    }

    fn build_uniforms(
        &self,
        bin: &BinaryState,
        field_half_size: f32,
        render_width: u32,
        render_height: u32,
        frame_index: u32,
        jitter: [f32; 2],
    ) -> BinaryUniforms {
        let b = self.camera.basis;
        let pos = self.camera.pos;
        let r_outer = self.disk_outer_radius.max(bin.r_cavity as f32 + 4.0);
        let cam_r = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
        let escape_r = (r_outer * 1.85).max(cam_r * 1.65).max(62.0);
        let tan_half_fov = (self.camera.fov.clamp(0.1, 2.8) * 0.5).tan();
        let max_disk_slab_y =
            (0.054 + 0.033 * r_outer * 1.30) * self.disk_thickness.max(0.15) * 2.75;

        let flow_cycle = 15.0_f32;
        let flow_time = self.sim_time * self.time_warp;
        let t_norm0 = flow_time / flow_cycle;
        let phase0 = t_norm0 - t_norm0.floor();
        let t_norm1 = t_norm0 + 0.5;
        let phase1 = t_norm1 - t_norm1.floor();

        BinaryUniforms {
            resolution_time_frame: [
                render_width as f32,
                render_height as f32,
                self.sim_time,
                frame_index as f32,
            ],
            jitter_fov_phase: [jitter[0], jitter[1], self.camera.fov, bin.phase_rad as f32],
            cam_pos_rel_mode: [pos[0], pos[1], pos[2], self.rel_mode],
            cam_right_lensing: [b[0], b[1], b[2], self.lensing],
            cam_up_disk_temp: [b[3], b[4], b[5], self.disk_temp],
            cam_forward_disk_dens: [b[6], b[7], b[8], self.disk_density],
            disk_params: [
                self.disk_thickness,
                self.disk_outer_radius,
                self.turbulence,
                self.bridge_intensity,
            ],
            gw_sky_params: [
                self.gw_amplitude,
                self.sky_intensity,
                self.sky_rot[0],
                self.sky_rot[1],
            ],
            modes_pad: [frame_index as i32, self.sky_mode, self.quality, 0],
            binary_mass_sep: [bin.m1 as f32, bin.m2 as f32, bin.d as f32, bin.eta as f32],
            binary_c1_omega: [
                bin.c1[0] as f32,
                bin.c1[1] as f32,
                bin.c1[2] as f32,
                bin.omega as f32,
            ],
            binary_c2_gw_omega: [
                bin.c2[0] as f32,
                bin.c2[1] as f32,
                bin.c2[2] as f32,
                bin.gw_wave_omega as f32,
            ],
            binary_v1_rh1: [
                bin.v1[0] as f32,
                bin.v1[1] as f32,
                bin.v1[2] as f32,
                bin.r_h1 as f32,
            ],
            binary_v2_rh2: [
                bin.v2[0] as f32,
                bin.v2[1] as f32,
                bin.v2[2] as f32,
                bin.r_h2 as f32,
            ],
            field_ray_consts: [field_half_size, escape_r, tan_half_fov, bin.r_cavity as f32],
            flow_consts: [
                0.5 - 0.5 * (TAU * phase0).cos(),
                (phase0 - 0.5) * flow_cycle,
                (phase1 - 0.5) * flow_cycle,
                flow_time * 0.038,
            ],
            rot_trig_sky_trig: [
                (bin.phase_rad as f32).cos(),
                (bin.phase_rad as f32).sin(),
                self.sky_rot[0].cos(),
                self.sky_rot[0].sin(),
            ],
            sky_y_ringdown: [
                self.sky_rot[1].cos(),
                self.sky_rot[1].sin(),
                bin.ringdown_factor as f32,
                max_disk_slab_y,
            ],
        }
    }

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
        let bin = self.active_binary_state();
        let field_half_size = (self.disk_outer_radius * 1.15).max(bin.d as f32 * 3.8);

        if self.disk_density <= 0.001 && self.bridge_intensity <= 0.001 {
            self.tidal_reset = true;
            self.last_tidal_sig = None;
        } else {
            let mut need_reset = self.tidal_reset || self.last_tidal_sig.is_none();
            if let Some(prev) = self.last_tidal_sig
                && ((bin.q as f32 - prev[0]).abs() > 1e-4
                    || (self.disk_outer_radius - prev[3]).abs() > 0.25
                    || (field_half_size - prev[4]).abs() > prev[4].max(1.0) * 0.18)
            {
                need_reset = true;
            }
            let is_progressive = self.paused && !self.camera.moved;
            if need_reset || (!is_progressive && dt > 0.0) {
                self.dispatch_tidal(
                    assets,
                    encoder,
                    &bin,
                    field_half_size,
                    if is_progressive { 0.0 } else { dt },
                    need_reset,
                    profiler.as_deref_mut(),
                );
            }
        }

        let ubo_data = self.build_uniforms(
            &bin,
            field_half_size,
            render_width,
            render_height,
            frame_index,
            jitter,
        );
        assets
            .queue
            .write_buffer(&self.ubo, 0, bytemuck::bytes_of(&ubo_data));
        let render_ts = profiler
            .and_then(|p| p.timestamp_writes_for(PassCategory::Raymarch))
            .or(fallback_render_ts);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("binary-raytrace"),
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
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bin_bgs[self.tidal_read_idx], &[]);
        pass.set_bind_group(1, assets.cursor_probe.bind_group(), &[]);
        pass.draw(0..3, 0..1);
    }
}

impl Simulation for BinaryBhSim {
    fn id(&self) -> SimId {
        SimId::BinaryBh
    }

    fn taa_camera_frame(&self) -> Option<TaaCameraFrame> {
        Some(TaaCameraFrame::from_basis9(
            self.camera.basis,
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
            self.mass_ratio = p.mass_ratio;
            self.separation = p.separation;
            self.orbital_inclination = p.orbital_inclination;
            self.gw_amplitude = p.gw_amplitude;
            self.inspiral_mode = p.inspiral_mode;
            self.time_warp = p.time_warp;
            self.lensing = p.lensing;
            self.rel_mode = p.rel_mode;
            self.initial_phase_deg = p.initial_phase_deg;
            self.disk_temp = p.disk_temp;
            self.disk_density = p.disk_density;
            self.bridge_intensity = p.bridge_intensity;
            self.disk_thickness = p.disk_thickness;
            self.disk_outer_radius = p.disk_outer_radius;
            self.turbulence = p.turbulence;
            self.exposure = p.exposure;
            self.bloom_intensity = p.bloom;
            self.anamorphic_intensity = p.anamorphic;
            self.sky_intensity = p.sky_intensity;
            self.sky_mode = p.sky_mode;
            self.sky_rot = p.sky_rot;
            self.auto_orbit = p.auto_orbit;
            self.orbit = OrbitState {
                current_sep: p.separation as f64,
                phase: (p.initial_phase_deg as f64) * std::f64::consts::PI / 180.0,
                in_ringdown: false,
                ringdown_timer: 0.0,
                ringdown_factor: 0.0,
            };
            self.tidal_reset = true;
            self.camera.fly_to(p, 1.2);
        }
    }

    fn control_sections(&self) -> &'static [ControlSection] {
        CONTROL_SECTIONS
    }

    fn get_f32(&self, key: &str) -> f32 {
        match key {
            "massRatio" => self.mass_ratio,
            "separation" => self.separation,
            "orbitalInclination" => self.orbital_inclination,
            "gwAmplitude" => self.gw_amplitude,
            "timeWarp" => self.time_warp,
            "lensingStrength" => self.lensing,
            "relativisticMode" => self.rel_mode,
            "diskTemp" => self.disk_temp,
            "diskDensity" => self.disk_density,
            "bridgeIntensity" => self.bridge_intensity,
            "diskThickness" => self.disk_thickness,
            "diskOuterRadius" => self.disk_outer_radius,
            "turbulence" => self.turbulence,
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
            "massRatio" => {
                self.mass_ratio = val;
                self.tidal_reset = true;
            }
            "separation" => {
                self.separation = val;
                self.orbit.current_sep = val as f64;
                self.orbit.in_ringdown = false;
                self.orbit.ringdown_timer = 0.0;
                self.orbit.ringdown_factor = 0.0;
                self.tidal_reset = true;
            }
            "orbitalInclination" => {
                self.orbital_inclination = val;
                self.camera.set_inclination_deg(val);
            }
            "gwAmplitude" => self.gw_amplitude = val,
            "timeWarp" => self.time_warp = val,
            "lensingStrength" => self.lensing = val,
            "relativisticMode" => self.rel_mode = val,
            "diskTemp" => self.disk_temp = val,
            "diskDensity" => self.disk_density = val,
            "bridgeIntensity" => self.bridge_intensity = val,
            "diskThickness" => self.disk_thickness = val,
            "diskOuterRadius" => {
                self.disk_outer_radius = val;
                self.tidal_reset = true;
            }
            "turbulence" => self.turbulence = val,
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
            "inspiralMode" => self.inspiral_mode,
            control_keys::SKY_MODE => self.sky_mode,
            control_keys::QUALITY => self.quality,
            control_keys::RESOLUTION_SCALE => (self.resolution_scale * 100.0).round() as i32,
            _ => 0,
        }
    }

    fn set_i32(&mut self, key: &str, val: i32) -> bool {
        match key {
            "inspiralMode" => {
                self.inspiral_mode = val;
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
            "massRatio" => format!("{:.2}", self.mass_ratio),
            "separation" => format!("{:.1} M", self.separation),
            "orbitalInclination" => format!("{:.1}°", self.orbital_inclination),
            "gwAmplitude" => format!("{:.2}×", self.gw_amplitude),
            "timeWarp" => format!("{:.2}×", self.time_warp),
            "lensingStrength" => format!("{:.2}", self.lensing),
            "relativisticMode" => format!("{}% Physical", (self.rel_mode * 100.0).round() as i32),
            "diskTemp" => format!("{} K", format_thousands(self.disk_temp.round() as i32)),
            "diskDensity" => format!("{:.2}", self.disk_density),
            "bridgeIntensity" => format!("{:.2}", self.bridge_intensity),
            "diskThickness" => format!("{:.2}×", self.disk_thickness),
            "diskOuterRadius" => format!("{:.1} M", self.disk_outer_radius),
            "turbulence" => format!("{:.2}", self.turbulence),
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
        let p = &PRESETS[idx];
        self.camera.fly_to(p, 1.0);
        self.orbital_inclination = p.orbital_inclination;
    }

    fn hud_metadata(
        &self,
        assets: &SharedGpuAssets,
        fps: f32,
        sample_count: u32,
        max_samples: u32,
    ) -> HudMetadata {
        let bin = self.active_binary_state();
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
        let deg = (bin.gw_phase_rad * 180.0 / std::f64::consts::PI).rem_euclid(360.0);

        HudMetadata {
            brand_title: "BINARY BH",
            preset_badge,
            secondary_badge,
            secondary_badge_warm: false,
            drawer_title: "BINARY PHYSICS & OPTICS",
            drawer_subtitle: format!(
                "m_1 {:.2} · m_2 {:.2} · r_cav {:.1} M",
                bin.m1, bin.m2, bin.r_cavity
            ),
            hint_text: "Drag to orbit · Scroll to zoom · Right-drag to tilt · Space for Cinema Still · H hides HUD",
            telemetry: [
                TelemetryCell {
                    label: "SEPARATION",
                    unit: "d/M",
                    value: format!("{:.2} M", bin.d),
                },
                TelemetryCell {
                    label: "GW FREQ",
                    unit: "f_GW",
                    value: format!("{:.1} Hz", bin.f_gw_hz),
                },
                TelemetryCell {
                    label: "CHIRP PHASE",
                    unit: "Φ_GW",
                    value: format!("{:.0}°", deg),
                },
                TelemetryCell {
                    label: "ORBITAL",
                    unit: "v/c",
                    value: format!("{:.3} c", bin.v_orbital_c),
                },
                TelemetryCell {
                    label: "MASS RATIO",
                    unit: "q",
                    value: format!("{:.2}", bin.q),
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
        if !self.paused {
            self.sim_time += cdt;
            step_binary_orbit(
                &mut self.orbit,
                self.mass_ratio as f64,
                self.separation as f64,
                self.inspiral_mode,
                self.time_warp as f64,
                cdt as f64,
            );
        }
        self.camera.update(cdt, self.paused, self.auto_orbit, input);
        let new_incl = (self.camera.inclination_deg() * 10.0).round() / 10.0;
        if (new_incl - self.orbital_inclination).abs() >= 0.09 {
            self.orbital_inclination = new_incl;
        }
        StepOutcome {
            camera_moved: self.camera.moved,
            sim_time: self.sim_time,
            reset_accumulation: false,
        }
    }

    fn rebuild_bind_groups(&mut self, assets: &mut SharedGpuAssets) {
        self.bin_bgs = [
            assets.build_standard_bind_group("binary-bg-0", &self.ubo, Some(&self.tidal_views[0])),
            assets.build_standard_bind_group("binary-bg-1", &self.ubo, Some(&self.tidal_views[1])),
        ];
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
