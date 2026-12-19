pub mod physics;
pub mod presets;

pub use physics::*;
pub use presets::*;

use bytemuck::{Pod, Zeroable};

use crate::renderer::post::{PostFrameParams, PostTuning, TaaCameraFrame};
use crate::renderer::profiler::{GpuPassProfiler, PassCategory};
use crate::renderer::{LensClusterPipelines, SharedGpuAssets};
use crate::sims::{
    ControlItem, ControlKind, ControlSection, HudMetadata, PresetMeta, SimId, SimInput, Simulation,
    SpecialActionUi, StepOutcome, TelemetryCell, control_keys, ease_out_cubic,
    step_critically_damped, wrap_angle_delta,
};

const MIN_RADIUS: f32 = 5.0;
const MAX_RADIUS: f32 = 36.0;
const MIN_ELEVATION: f32 = -82.0 * DEG2RAD;
const MAX_ELEVATION: f32 = 82.0 * DEG2RAD;
const MIN_ROLL: f32 = -90.0 * DEG2RAD;
const MAX_ROLL: f32 = 90.0 * DEG2RAD;
const MIN_FOV: f32 = 20.0 * DEG2RAD;
const MAX_FOV: f32 = 75.0 * DEG2RAD;
const SPRING_OMEGA: f32 = 13.5;
const AUTO_ORBIT_SPEED: f32 = 0.04;
const INTERACTION_COOLDOWN: f32 = 2.4;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LensBakeUniforms {
    grid_model_theta_e: [f32; 4],
    shape_params: [f32; 4],
    subhalo_counts: [f32; 4],
    cam_right_pad: [f32; 4],
    cam_up_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LensFieldMeta {
    extent_counts: [f32; 4],
    source_flags: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SubhaloEntryGpu {
    pos_b_frac: [f32; 4],
    shape_meta: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SourceGalaxyEntryGpu {
    pos_scale_pa: [f32; 4],
    incl_q_kind_wt: [f32; 4],
    tint_temp: [f32; 4],
}

fn compute_lens_plane_basis(ro: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let r_len = (ro[0] * ro[0] + ro[1] * ro[1] + ro[2] * ro[2])
        .sqrt()
        .max(1e-4);
    let fx = ro[0] / r_len;
    let fy = ro[1] / r_len;
    let fz = ro[2] / r_len;
    let raw_len = fz.hypot(-fx);
    let cr = if raw_len > 1e-4 {
        [fz / raw_len, 0.0, -fx / raw_len]
    } else {
        [1.0, 0.0, 0.0]
    };
    let cu = [
        fy * cr[2] - fz * cr[1],
        fz * cr[0] - fx * cr[2],
        fx * cr[1] - fy * cr[0],
    ];
    (cr, cu)
}

fn pack_subhalos_gpu(subhalo_count: usize, custom_clumps: &[CustomClump]) -> Vec<SubhaloEntryGpu> {
    let max_entries = MAX_CUSTOM_CLUMPS + MAX_SUBHALOS;
    let mut out = vec![SubhaloEntryGpu::zeroed(); max_entries];
    let mut cursor = 0;

    for c in custom_clumps.iter().take(MAX_CUSTOM_CLUMPS) {
        out[cursor] = SubhaloEntryGpu {
            pos_b_frac: [c.x as f32, c.y as f32, c.b_frac as f32, c.z as f32],
            shape_meta: [
                c.core_frac as f32,
                c.ellip as f32,
                c.angle_rad as f32,
                c.temp_k as f32,
            ],
        };
        cursor += 1;
    }

    let catalog = generate_subhalo_catalog(subhalo_count);
    for s in catalog {
        if cursor >= max_entries {
            break;
        }
        out[cursor] = SubhaloEntryGpu {
            pos_b_frac: [s.x as f32, s.y as f32, s.b_frac as f32, s.z as f32],
            shape_meta: [
                s.core_frac as f32,
                s.ellip as f32,
                s.angle_rad as f32,
                s.temp_k as f32,
            ],
        };
        cursor += 1;
    }
    out
}

fn pack_source_galaxies_gpu() -> (Vec<SourceGalaxyEntryGpu>, usize) {
    let catalog = generate_source_galaxy_catalog();
    let count = catalog.len().min(MAX_SOURCE_GALAXIES);
    let mut out = vec![SourceGalaxyEntryGpu::zeroed(); MAX_SOURCE_GALAXIES];
    for (i, g) in catalog.iter().take(count).enumerate() {
        out[i] = SourceGalaxyEntryGpu {
            pos_scale_pa: [g.x as f32, g.y as f32, g.scale as f32, g.pa_rad as f32],
            incl_q_kind_wt: [
                g.incl_or_q as f32,
                g.extra as f32,
                g.kind as f32,
                g.weight as f32,
            ],
            tint_temp: [
                g.tint[0] as f32,
                g.tint[1] as f32,
                g.tint[2] as f32,
                g.temp_k as f32,
            ],
        };
    }
    (out, count)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LensClusterUniforms {
    resolution_time_frame: [f32; 4],
    jitter_fov_prog: [f32; 4],
    cam_pos_unused: [f32; 4],
    cam_right_model: [f32; 4],
    cam_up_theta_e: [f32; 4],
    cam_fwd_ellip: [f32; 4],
    lens_shape_params: [f32; 4],
    source_params: [f32; 4],
    overlay_params: [f32; 4],
    cluster_optics_params: [f32; 4],
    sky_quality_params: [f32; 4],
}

#[derive(Clone, Copy)]

struct OrbitPose {
    pos: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
}

fn compute_orbit_pose(r: f32, azimuth: f32, elevation: f32, roll: f32) -> OrbitPose {
    let (cel, sel) = (elevation.cos(), elevation.sin());
    let (caz, saz) = (azimuth.cos(), azimuth.sin());
    let ux = cel * saz;
    let uy = sel;
    let uz = cel * caz;

    let (fx, fy, fz) = (-ux, -uy, -uz);
    let mut r0x = -fz;
    let mut r0z = fx;
    let r0_len = r0x.hypot(r0z);
    if r0_len < 1e-6 {
        r0x = caz;
        r0z = -saz;
    } else {
        r0x /= r0_len;
        r0z /= r0_len;
    }
    let mut u0x = -r0z * fy;
    let mut u0y = r0z * fx - r0x * fz;
    let mut u0z = r0x * fy;
    let u0_len = (u0x * u0x + u0y * u0y + u0z * u0z).sqrt().max(1e-6);
    u0x /= u0_len;
    u0y /= u0_len;
    u0z /= u0_len;

    let (cr, sr) = (roll.cos(), roll.sin());
    OrbitPose {
        pos: [ux * r, uy * r, uz * r],
        right: [cr * r0x + sr * u0x, sr * u0y, cr * r0z + sr * u0z],
        up: [-sr * r0x + cr * u0x, cr * u0y, -sr * r0z + cr * u0z],
        forward: [fx, fy, fz],
    }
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

struct LensCamera {
    log_r: f32,
    el: f32,
    az: f32,
    roll: f32,
    fov: f32,
    target_log_r: f32,
    target_el: f32,
    target_az: f32,
    target_roll: f32,
    target_fov: f32,
    vel_log_r: f32,
    vel_el: f32,
    vel_az: f32,
    vel_roll: f32,
    vel_fov: f32,
    flight: Option<CameraFlight>,
    auto_time: f32,
    auto_base_el: f32,
    cooldown: f32,
    pose: OrbitPose,
    moved: bool,
}

impl LensCamera {
    fn from_preset(p: &LensPreset) -> Self {
        let log_r = p.radius.clamp(MIN_RADIUS, MAX_RADIUS).ln();
        let el = (p.elevation_deg * DEG2RAD).clamp(MIN_ELEVATION, MAX_ELEVATION);
        let az = p.azimuth_deg * DEG2RAD;
        let roll = (p.roll_deg * DEG2RAD).clamp(MIN_ROLL, MAX_ROLL);
        let fov = (p.fov_deg * DEG2RAD).clamp(MIN_FOV, MAX_FOV);
        let pose = compute_orbit_pose(log_r.exp(), az, el, roll);
        Self {
            log_r,
            el,
            az,
            roll,
            fov,
            target_log_r: log_r,
            target_el: el,
            target_az: az,
            target_roll: roll,
            target_fov: fov,
            vel_log_r: 0.0,
            vel_el: 0.0,
            vel_az: 0.0,
            vel_roll: 0.0,
            vel_fov: 0.0,
            flight: None,
            auto_time: 0.0,
            auto_base_el: el,
            cooldown: 0.0,
            pose,
            moved: true,
        }
    }

    fn radius(&self) -> f32 {
        self.log_r.exp()
    }

    fn fly_to(&mut self, p: &LensPreset, duration: f32) {
        let dest_log_r = p.radius.clamp(MIN_RADIUS, MAX_RADIUS).ln();
        let dest_el = (p.elevation_deg * DEG2RAD).clamp(MIN_ELEVATION, MAX_ELEVATION);
        let dest_az_raw = p.azimuth_deg * DEG2RAD;
        let dest_az = self.az + wrap_angle_delta(dest_az_raw - self.az);
        let dest_roll = (p.roll_deg * DEG2RAD).clamp(MIN_ROLL, MAX_ROLL);
        let dest_fov = (p.fov_deg * DEG2RAD).clamp(MIN_FOV, MAX_FOV);

        if duration <= 0.0 {
            self.flight = None;
            self.log_r = dest_log_r;
            self.target_log_r = dest_log_r;
            self.el = dest_el;
            self.target_el = dest_el;
            self.az = dest_az_raw;
            self.target_az = dest_az_raw;
            self.roll = dest_roll;
            self.target_roll = dest_roll;
            self.fov = dest_fov;
            self.target_fov = dest_fov;
            self.vel_log_r = 0.0;
            self.vel_el = 0.0;
            self.vel_az = 0.0;
            self.vel_roll = 0.0;
            self.vel_fov = 0.0;
            self.auto_base_el = dest_el;
            self.auto_time = 0.0;
            self.cooldown = 0.0;
            self.pose = compute_orbit_pose(self.radius(), self.az, self.el, self.roll);
            self.moved = true;
            return;
        }

        self.flight = Some(CameraFlight {
            elapsed: 0.0,
            duration,
            start_log_r: self.log_r,
            start_el: self.el,
            start_az: self.az,
            start_roll: self.roll,
            start_fov: self.fov,
            end_log_r: dest_log_r,
            end_el: dest_el,
            end_az: dest_az,
            end_roll: dest_roll,
            end_fov: dest_fov,
        });
        self.vel_log_r = 0.0;
        self.vel_el = 0.0;
        self.vel_az = 0.0;
        self.vel_roll = 0.0;
        self.vel_fov = 0.0;
        self.cooldown = 0.0;
    }

    fn mark_user_interaction(&mut self) {
        if let Some(_f) = self.flight.take() {
            self.target_log_r = self.log_r;
            self.target_el = self.el;
            self.target_az = self.az;
            self.target_roll = self.roll;
            self.target_fov = self.fov;
        }
        self.cooldown = INTERACTION_COOLDOWN;
        self.auto_base_el = self.target_el;
        self.auto_time = 0.0;
    }

    fn update(
        &mut self,
        dt: f32,
        paused: bool,
        auto_orbit: bool,
        input: &SimInput,
        drag_mode: bool,
    ) {
        let min_dim = input.viewport_w.min(input.viewport_h).max(320.0);
        let scale = 1.0 / min_dim;

        if !drag_mode && !input.shift_down && input.primary_drag {
            self.target_az -= input.drag_delta[0] * scale * 2.8;
            self.target_el = (self.target_el + input.drag_delta[1] * scale * 2.2)
                .clamp(MIN_ELEVATION, MAX_ELEVATION);
            self.mark_user_interaction();
        }
        if input.secondary_drag {
            self.target_roll =
                (self.target_roll + input.drag_delta[0] * scale * 2.2).clamp(MIN_ROLL, MAX_ROLL);
            self.mark_user_interaction();
        }
        if input.scroll_y.abs() > 1e-4 {
            let delta = (input.scroll_y * 12.0).clamp(-240.0, 240.0);
            self.target_log_r =
                (self.target_log_r + delta * 0.0011).clamp(MIN_RADIUS.ln(), MAX_RADIUS.ln());
            self.mark_user_interaction();
        }

        if input.any_key_held() {
            let mut key_moved = false;
            if input.key_w {
                self.target_log_r =
                    (self.target_log_r - 0.85 * dt).clamp(MIN_RADIUS.ln(), MAX_RADIUS.ln());
                key_moved = true;
            }
            if input.key_s {
                self.target_log_r =
                    (self.target_log_r + 0.85 * dt).clamp(MIN_RADIUS.ln(), MAX_RADIUS.ln());
                key_moved = true;
            }
            if input.key_a || input.key_left {
                self.target_az -= 0.95 * dt;
                key_moved = true;
            }
            if input.key_d || input.key_right {
                self.target_az += 0.95 * dt;
                key_moved = true;
            }
            if input.key_up {
                self.target_el = (self.target_el + 0.72 * dt).clamp(MIN_ELEVATION, MAX_ELEVATION);
                key_moved = true;
            }
            if input.key_down {
                self.target_el = (self.target_el - 0.72 * dt).clamp(MIN_ELEVATION, MAX_ELEVATION);
                key_moved = true;
            }
            if input.key_q {
                self.target_roll = (self.target_roll - 1.05 * dt).clamp(MIN_ROLL, MAX_ROLL);
                key_moved = true;
            }
            if input.key_e {
                self.target_roll = (self.target_roll + 1.05 * dt).clamp(MIN_ROLL, MAX_ROLL);
                key_moved = true;
            }
            if key_moved {
                self.mark_user_interaction();
            }
        }

        let prev = (self.log_r, self.el, self.az, self.roll, self.fov);
        if let Some(mut f) = self.flight.take() {
            f.elapsed += dt;
            let u = (f.elapsed / f.duration.max(1e-4)).clamp(0.0, 1.0);
            let e = ease_out_cubic(u);
            self.log_r = f.start_log_r + (f.end_log_r - f.start_log_r) * e;
            self.target_log_r = self.log_r;
            self.el = f.start_el + (f.end_el - f.start_el) * e;
            self.target_el = self.el;
            self.az = f.start_az + (f.end_az - f.start_az) * e;
            self.target_az = self.az;
            self.roll = f.start_roll + (f.end_roll - f.start_roll) * e;
            self.target_roll = self.roll;
            self.fov = f.start_fov + (f.end_fov - f.start_fov) * e;
            self.target_fov = self.fov;
            if u < 1.0 {
                self.flight = Some(f);
            } else {
                self.auto_base_el = self.el;
                self.auto_time = 0.0;
            }
        } else {
            if self.cooldown > 0.0 {
                self.cooldown = (self.cooldown - dt).max(0.0);
            } else if !paused && auto_orbit && !input.primary_drag && !input.secondary_drag {
                self.auto_time += dt;
                self.target_az += AUTO_ORBIT_SPEED * dt;
                self.target_el = (self.auto_base_el + (self.auto_time * 0.25).sin() * 0.012)
                    .clamp(MIN_ELEVATION, MAX_ELEVATION);
            }

            let (nlr, vlr) = step_critically_damped(
                self.log_r,
                self.vel_log_r,
                self.target_log_r,
                SPRING_OMEGA,
                dt,
            );
            let (nel, vel) =
                step_critically_damped(self.el, self.vel_el, self.target_el, SPRING_OMEGA, dt);
            let (naz, vaz) =
                step_critically_damped(self.az, self.vel_az, self.target_az, SPRING_OMEGA, dt);
            let (nro, vro) = step_critically_damped(
                self.roll,
                self.vel_roll,
                self.target_roll,
                SPRING_OMEGA,
                dt,
            );
            let (nfo, vfo) =
                step_critically_damped(self.fov, self.vel_fov, self.target_fov, SPRING_OMEGA, dt);
            self.log_r = nlr;
            self.vel_log_r = vlr;
            self.el = nel;
            self.vel_el = vel;
            self.az = naz;
            self.vel_az = vaz;
            self.roll = nro;
            self.vel_roll = vro;
            self.fov = nfo;
            self.vel_fov = vfo;
        }

        self.moved = (self.log_r - prev.0).abs() > 1e-6
            || (self.el - prev.1).abs() > 1e-6
            || (self.az - prev.2).abs() > 1e-6
            || (self.roll - prev.3).abs() > 1e-6
            || (self.fov - prev.4).abs() > 1e-6;
        self.pose = compute_orbit_pose(self.radius(), self.az, self.el, self.roll);
    }
}

pub struct LensClusterSim {
    active_preset: Option<usize>,
    lens_model: i32,
    einstein_radius: f32,
    ellipticity: f32,
    ext_shear: f32,
    lens_angle_deg: f32,
    shear_angle_deg: f32,
    subhalo_strength: f32,
    subhalo_count: i32,
    custom_clumps: Vec<CustomClump>,
    clumps_version: u64,
    source_x: f32,
    source_y: f32,
    source_scale: f32,
    quasar_core: f32,
    source_orbit_speed: f32,
    extra_field_galaxies: f32,
    show_caustics: i32,
    show_fermat: i32,
    drag_mode_idx: i32,
    cluster_light: f32,
    icm_glow: f32,
    sky_intensity: f32,
    sky_mode: i32,
    quality: i32,
    resolution_scale: f32,
    exposure: f32,
    bloom_intensity: f32,
    anamorphic_intensity: f32,

    paused: bool,
    auto_orbit: bool,
    sim_time: f32,
    orbit_angle: f32,
    orbit_angle_init: bool,
    camera: LensCamera,

    pipelines: LensClusterPipelines,
    ubo: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    bake_ubo: wgpu::Buffer,
    field_meta_ubo: wgpu::Buffer,
    subhalo_buf: wgpu::Buffer,
    _source_galaxy_buf: wgpu::Buffer,
    caustic_accum_buf: wgpu::Buffer,
    field_map_tex: wgpu::Texture,
    _aux_map_tex: wgpu::Texture,
    caustic_map_tex: wgpu::Texture,
    bake_field_bg: wgpu::BindGroup,
    splat_caustics_bg: wgpu::BindGroup,
    resolve_caustics_bg: wgpu::BindGroup,
    extra_bg: wgpu::BindGroup,
    source_galaxy_count: usize,
    last_upload_sig: Option<(i32, u64)>,
    last_bake_sig: Option<[f32; 15]>,
    caustics_dirty: bool,
}

impl LensClusterSim {
    pub fn new(assets: &mut SharedGpuAssets) -> Self {
        let p = &PRESETS[2]; // Default preset is jwst_cluster
        let pipelines = assets.get_or_create_lens_cluster_pipelines();
        let ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens-cluster-ubo"),
            size: std::mem::size_of::<LensClusterUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = assets.build_standard_bind_group("lens-cluster-bg", &ubo, None);

        let bake_ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens-bake-ubo"),
            size: std::mem::size_of::<LensBakeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let field_meta_ubo = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens-field-meta-ubo"),
            size: std::mem::size_of::<LensFieldMeta>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let subhalo_buf = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens-subhalos-storage"),
            size: ((MAX_CUSTOM_CLUMPS + MAX_SUBHALOS) * std::mem::size_of::<SubhaloEntryGpu>())
                as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (source_entries, source_galaxy_count) = pack_source_galaxies_gpu();
        let source_galaxy_buf = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens-source-galaxies-storage"),
            size: (MAX_SOURCE_GALAXIES * std::mem::size_of::<SourceGalaxyEntryGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        assets
            .queue
            .write_buffer(&source_galaxy_buf, 0, bytemuck::cast_slice(&source_entries));

        let caustic_accum_buf = assets.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens-caustic-accum"),
            size: (FIELD_GRID_SIZE as u64) * (FIELD_GRID_SIZE as u64) * 2 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_map = |label: &str, format: wgpu::TextureFormat| {
            let tex = assets.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: FIELD_GRID_SIZE,
                    height: FIELD_GRID_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };

        let (field_map_tex, field_map_view) =
            make_map("lens-field-map", wgpu::TextureFormat::Rgba32Float);
        let (aux_map_tex, aux_map_view) =
            make_map("lens-aux-map", wgpu::TextureFormat::Rgba32Float);
        let (caustic_map_tex, caustic_map_view) =
            make_map("lens-caustic-map", wgpu::TextureFormat::Rgba16Float);

        let bake_field_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lens-bake-field-bg"),
            layout: &pipelines.bake_field_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bake_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: subhalo_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&field_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&aux_map_view),
                },
            ],
        });
        let splat_caustics_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lens-splat-caustics-bg"),
            layout: &pipelines.splat_caustics_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bake_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&field_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&aux_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: caustic_accum_buf.as_entire_binding(),
                },
            ],
        });
        let resolve_caustics_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lens-resolve-caustics-bg"),
            layout: &pipelines.resolve_caustics_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bake_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: caustic_accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&caustic_map_view),
                },
            ],
        });
        let extra_bg = assets.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lens-cluster-extra-bg"),
            layout: &pipelines.extra_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: field_meta_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&field_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&aux_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&caustic_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: subhalo_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: source_galaxy_buf.as_entire_binding(),
                },
            ],
        });

        let mut sim = Self {
            active_preset: Some(2),
            lens_model: p.lens_model,
            einstein_radius: p.einstein_radius,
            ellipticity: p.ellipticity,
            ext_shear: p.ext_shear,
            lens_angle_deg: p.lens_angle_deg,
            shear_angle_deg: p.shear_angle_deg,
            subhalo_strength: p.subhalo_strength,
            subhalo_count: 64,
            custom_clumps: Vec::new(),
            clumps_version: 0,
            source_x: p.source_x,
            source_y: p.source_y,
            source_scale: p.source_scale,
            quasar_core: p.quasar_core,
            source_orbit_speed: p.source_orbit_speed,
            extra_field_galaxies: p.extra_field_galaxies,
            show_caustics: p.show_caustics,
            show_fermat: p.show_fermat,
            drag_mode_idx: 0,
            cluster_light: p.cluster_light,
            icm_glow: p.icm_glow,
            sky_intensity: p.sky_intensity,
            sky_mode: p.sky_mode,
            quality: 1,
            resolution_scale: 1.0,
            exposure: p.exposure,
            bloom_intensity: p.bloom,
            anamorphic_intensity: p.anamorphic,
            paused: false,
            auto_orbit: p.auto_orbit,
            sim_time: 0.0,
            orbit_angle: 0.0,
            orbit_angle_init: false,
            camera: LensCamera::from_preset(p),
            pipelines,
            ubo,
            bind_group,
            bake_ubo,
            field_meta_ubo,
            subhalo_buf,
            _source_galaxy_buf: source_galaxy_buf,
            caustic_accum_buf,
            field_map_tex,
            _aux_map_tex: aux_map_tex,
            caustic_map_tex,
            bake_field_bg,
            splat_caustics_bg,
            resolve_caustics_bg,
            extra_bg,
            source_galaxy_count,
            last_upload_sig: None,
            last_bake_sig: None,
            caustics_dirty: true,
        };

        let mut init_enc = assets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("init-lens-field-bake"),
            });
        sim.ensure_field_baked(assets, &mut init_enc, None);
        assets.queue.submit([init_enc.finish()]);

        sim
    }

    fn ensure_field_baked(
        &mut self,
        assets: &SharedGpuAssets,
        encoder: &mut wgpu::CommandEncoder,
        mut profiler: Option<&mut GpuPassProfiler>,
    ) {
        let catalog_count = self.subhalo_count.clamp(0, MAX_SUBHALOS as i32) as usize;
        let custom_count = self.custom_clumps.len().min(MAX_CUSTOM_CLUMPS);

        if self.last_upload_sig != Some((self.subhalo_count, self.clumps_version)) {
            let packed = pack_subhalos_gpu(catalog_count, &self.custom_clumps);
            let active_count = (custom_count + catalog_count).min(packed.len());
            if active_count > 0 {
                assets.queue.write_buffer(
                    &self.subhalo_buf,
                    0,
                    bytemuck::cast_slice(&packed[..active_count]),
                );
            }
            self.last_upload_sig = Some((self.subhalo_count, self.clumps_version));
        }

        let theta_e = self.einstein_radius.max(0.25);
        let ellip = self.ellipticity.clamp(0.0, 0.72);
        let ext_shear = self.ext_shear.clamp(0.0, 0.40);
        let lens_angle_rad = self.lens_angle_deg * DEG2RAD;
        let shear_angle_rad = self.shear_angle_deg * DEG2RAD;
        let subhalo_strength = self.subhalo_strength.clamp(0.0, 3.0);

        let (c_right, c_up) = compute_lens_plane_basis(self.camera.pose.pos);
        let needs_cam_basis = custom_count > 0
            || (self.lens_model == 2 && subhalo_strength > 1e-4 && catalog_count > 0);
        let field_half_extent = (5.8 * theta_e).max(10.0);

        let sig = [
            self.lens_model as f32,
            theta_e,
            ellip,
            ext_shear,
            lens_angle_rad,
            shear_angle_rad,
            subhalo_strength,
            catalog_count as f32,
            self.clumps_version as f32,
            if needs_cam_basis { c_right[0] } else { 1.0 },
            if needs_cam_basis { c_right[1] } else { 0.0 },
            if needs_cam_basis { c_right[2] } else { 0.0 },
            if needs_cam_basis { c_up[0] } else { 0.0 },
            if needs_cam_basis { c_up[1] } else { 1.0 },
            if needs_cam_basis { c_up[2] } else { 0.0 },
        ];

        let mut lens_params_changed = self.last_bake_sig.is_none();
        let mut cam_basis_changed = false;
        if let Some(prev) = self.last_bake_sig {
            if sig[..9]
                .iter()
                .zip(prev[..9].iter())
                .any(|(a, b)| (a - b).abs() > 1e-5)
            {
                lens_params_changed = true;
            } else if needs_cam_basis {
                let cam_tol = if self.camera.moved { 0.012 } else { 1e-4 };
                cam_basis_changed = sig[9..]
                    .iter()
                    .zip(prev[9..].iter())
                    .any(|(a, b)| (a - b).abs() > cam_tol);
            }
        }

        let need_field_bake = lens_params_changed || cam_basis_changed;
        let need_caustics =
            lens_params_changed || (self.show_caustics != 0 && (need_field_bake || self.caustics_dirty));

        if !need_field_bake && !need_caustics {
            return;
        }

        let wg = FIELD_GRID_SIZE.div_ceil(8);

        if need_field_bake {
            self.last_bake_sig = Some(sig);
            self.caustics_dirty = true;

            let bake_ubo = LensBakeUniforms {
                grid_model_theta_e: [
                    FIELD_GRID_SIZE as f32,
                    field_half_extent,
                    self.lens_model as f32,
                    theta_e,
                ],
                shape_params: [ellip, ext_shear, lens_angle_rad, shear_angle_rad],
                subhalo_counts: [
                    subhalo_strength,
                    custom_count as f32,
                    catalog_count as f32,
                    0.0,
                ],
                cam_right_pad: [c_right[0], c_right[1], c_right[2], 0.0],
                cam_up_pad: [c_up[0], c_up[1], c_up[2], 0.0],
            };
            assets
                .queue
                .write_buffer(&self.bake_ubo, 0, bytemuck::bytes_of(&bake_ubo));

            let meta_ubo = LensFieldMeta {
                extent_counts: [
                    field_half_extent,
                    FIELD_GRID_SIZE as f32,
                    custom_count as f32,
                    catalog_count.min(LUMINOUS_CATALOG_CAP) as f32,
                ],
                source_flags: [
                    self.source_galaxy_count as f32,
                    catalog_count as f32,
                    subhalo_strength,
                    0.0,
                ],
            };
            assets
                .queue
                .write_buffer(&self.field_meta_ubo, 0, bytemuck::bytes_of(&meta_ubo));

            {
                let ts = profiler
                    .as_deref_mut()
                    .and_then(|p| p.compute_timestamp_writes_for(PassCategory::Raymarch));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("lens-bake-field-pass"),
                    timestamp_writes: ts,
                });
                pass.set_pipeline(&self.pipelines.bake_field_pipeline);
                pass.set_bind_group(0, &self.bake_field_bg, &[]);
                pass.dispatch_workgroups(wg, wg, 1);
            }
        }

        if need_caustics {
            encoder.clear_buffer(&self.caustic_accum_buf, 0, None);

            {
                let ts = profiler
                    .as_deref_mut()
                    .and_then(|p| p.compute_timestamp_writes_for(PassCategory::Raymarch));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("lens-splat-caustics-pass"),
                    timestamp_writes: ts,
                });
                pass.set_pipeline(&self.pipelines.splat_caustics_pipeline);
                pass.set_bind_group(0, &self.splat_caustics_bg, &[]);
                pass.dispatch_workgroups(wg, wg, 1);
            }

            {
                let ts =
                    profiler.and_then(|p| p.compute_timestamp_writes_for(PassCategory::Raymarch));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("lens-resolve-caustics-pass"),
                    timestamp_writes: ts,
                });
                pass.set_pipeline(&self.pipelines.resolve_caustics_pipeline);
                pass.set_bind_group(0, &self.resolve_caustics_bg, &[]);
                pass.dispatch_workgroups(wg, wg, 1);
            }
            self.caustics_dirty = false;
        }
    }

    pub fn field_map_texture(&self) -> &wgpu::Texture {
        &self.field_map_tex
    }

    pub fn caustic_map_texture(&self) -> &wgpu::Texture {
        &self.caustic_map_tex
    }

    pub fn add_custom_clump(&mut self, x: f64, y: f64, b_frac: f64) {
        if self.custom_clumps.len() >= MAX_CUSTOM_CLUMPS {
            self.custom_clumps.remove(0);
        }
        self.custom_clumps.push(CustomClump {
            x,
            y,
            z: 0.0,
            b_frac,
            core_frac: 0.10,
            ellip: 0.14,
            angle_rad: ((self.custom_clumps.len() as f64) * 0.72) % std::f64::consts::PI,
            temp_k: 4400.0,
        });
        self.clumps_version = self.clumps_version.wrapping_add(1);
        self.last_bake_sig = None;
    }

    fn telemetry(&self) -> LensTelemetry {
        compute_lens_telemetry(
            self.lens_model,
            self.einstein_radius as f64,
            self.ellipticity as f64,
            self.ext_shear as f64,
            self.lens_angle_deg as f64,
            self.shear_angle_deg as f64,
            self.subhalo_strength as f64,
            self.source_x as f64,
            self.source_y as f64,
        )
    }

    fn build_uniforms(
        &self,
        render_width: u32,
        render_height: u32,
        frame_index: u32,
        jitter: [f32; 2],
        is_progressive: bool,
    ) -> LensClusterUniforms {
        LensClusterUniforms {
            resolution_time_frame: [
                render_width as f32,
                render_height as f32,
                self.sim_time,
                frame_index as f32,
            ],
            jitter_fov_prog: [
                jitter[0],
                jitter[1],
                self.camera.fov,
                if is_progressive { 1.0 } else { 0.0 },
            ],
            cam_pos_unused: [
                self.camera.pose.pos[0],
                self.camera.pose.pos[1],
                self.camera.pose.pos[2],
                0.0,
            ],
            cam_right_model: [
                self.camera.pose.right[0],
                self.camera.pose.right[1],
                self.camera.pose.right[2],
                self.lens_model as f32,
            ],
            cam_up_theta_e: [
                self.camera.pose.up[0],
                self.camera.pose.up[1],
                self.camera.pose.up[2],
                self.einstein_radius,
            ],
            cam_fwd_ellip: [
                self.camera.pose.forward[0],
                self.camera.pose.forward[1],
                self.camera.pose.forward[2],
                self.ellipticity,
            ],
            lens_shape_params: [
                self.ext_shear,
                self.lens_angle_deg * DEG2RAD,
                self.shear_angle_deg * DEG2RAD,
                self.subhalo_strength,
            ],
            source_params: [
                self.source_x,
                self.source_y,
                self.source_scale,
                self.quasar_core,
            ],
            overlay_params: [
                if self.show_caustics != 0 { 1.0 } else { 0.0 },
                if self.show_fermat != 0 { 1.0 } else { 0.0 },
                self.drag_mode_idx as f32,
                self.extra_field_galaxies,
            ],
            cluster_optics_params: [
                self.cluster_light,
                self.icm_glow,
                self.sky_intensity,
                self.sky_mode as f32,
            ],
            sky_quality_params: [0.48, 0.22, self.quality as f32, 0.0],
        }
    }
}

impl Simulation for LensClusterSim {
    fn id(&self) -> SimId {
        SimId::LensCluster
    }

    fn post_tuning(&self) -> PostTuning {
        PostTuning::lens_cluster()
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
        let motion = camera_moved || (!self.paused && self.source_orbit_speed > 1e-4);
        PostFrameParams {
            exposure: self.exposure,
            bloom_intensity: self.bloom_intensity,
            anamorphic_intensity: self.anamorphic_intensity,
            paused: self.paused,
            camera_moved: motion,
            sim_time,
            resolution_scale: self.resolution_scale,
            tuning: PostTuning::lens_cluster(),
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
            self.lens_model = p.lens_model;
            self.einstein_radius = p.einstein_radius;
            self.ellipticity = p.ellipticity;
            self.ext_shear = p.ext_shear;
            self.lens_angle_deg = p.lens_angle_deg;
            self.shear_angle_deg = p.shear_angle_deg;
            self.subhalo_strength = p.subhalo_strength;
            self.source_x = p.source_x;
            self.source_y = p.source_y;
            self.source_scale = p.source_scale;
            self.quasar_core = p.quasar_core;
            self.source_orbit_speed = p.source_orbit_speed;
            self.extra_field_galaxies = p.extra_field_galaxies;
            self.show_caustics = p.show_caustics;
            self.show_fermat = p.show_fermat;
            self.drag_mode_idx = 0;
            self.custom_clumps.clear();
            self.clumps_version = self.clumps_version.wrapping_add(1);
            self.cluster_light = p.cluster_light;
            self.icm_glow = p.icm_glow;
            self.sky_intensity = p.sky_intensity;
            self.sky_mode = p.sky_mode;
            self.exposure = p.exposure;
            self.bloom_intensity = p.bloom;
            self.anamorphic_intensity = p.anamorphic;
            self.auto_orbit = p.auto_orbit;
            self.orbit_angle_init = false;
            self.camera.fly_to(p, 1.05);
        }
    }

    fn control_sections(&self) -> &'static [ControlSection] {
        const SECTIONS: &[ControlSection] = &[
            ControlSection {
                id: "lens",
                title: "GRAVITATIONAL LENS POTENTIAL",
                default_open: true,
                items: &[
                    ControlItem {
                        key: "lensModel",
                        label: "Mass Model",
                        kind: ControlKind::Segmented {
                            options: &[(0, "Point Mass"), (1, "SIE Ellip"), (2, "NFW Cluster")],
                        },
                    },
                    ControlItem {
                        key: "einsteinRadius",
                        label: "Einstein Radius θ_E",
                        kind: ControlKind::Range {
                            min: 0.4,
                            max: 5.0,
                            step: 0.05,
                            hints: Some(["0.4″ (Micro)", "5.0″ (Massive)"]),
                        },
                    },
                    ControlItem {
                        key: "ellipticity",
                        label: "Halo Ellipticity (e)",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 0.68,
                            step: 0.01,
                            hints: Some(["0.00 (Circular)", "0.68 (Quad)"]),
                        },
                    },
                    ControlItem {
                        key: "extShear",
                        label: "External Shear (γ_ext)",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 0.30,
                            step: 0.01,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "lensAngleDeg",
                        label: "Lens Orientation",
                        kind: ControlKind::Range {
                            min: -90.0,
                            max: 90.0,
                            step: 1.0,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "subhaloStrength",
                        label: "Cluster Subhalos",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.2,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "subhaloCount",
                        label: "Subhalo Catalog Size",
                        kind: ControlKind::Segmented {
                            options: &[
                                (6, "6"),
                                (32, "32"),
                                (64, "64"),
                                (128, "128"),
                                (256, "256"),
                            ],
                        },
                    },
                    ControlItem {
                        key: "clearClumps",
                        label: "Interactive Mass Clumps (M)",
                        kind: ControlKind::Action {
                            button_label: "Clear Clumps",
                        },
                    },
                ],
            },
            ControlSection {
                id: "source",
                title: "SOURCE PLANE & CAUSTIC OVERLAYS",
                default_open: true,
                items: &[
                    ControlItem {
                        key: "dragMode",
                        label: "Pointer Mode (T / M)",
                        kind: ControlKind::Segmented {
                            options: &[(0, "Orbit View"), (1, "Drag Source"), (2, "Place Mass")],
                        },
                    },
                    ControlItem {
                        key: "sourceX",
                        label: "Source Offset X (β_x)",
                        kind: ControlKind::Range {
                            min: -3.2,
                            max: 3.2,
                            step: 0.01,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "sourceY",
                        label: "Source Offset Y (β_y)",
                        kind: ControlKind::Range {
                            min: -3.2,
                            max: 3.2,
                            step: 0.01,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "sourceScale",
                        label: "Source Galaxy Size",
                        kind: ControlKind::Range {
                            min: 0.15,
                            max: 1.4,
                            step: 0.02,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "quasarCore",
                        label: "Quasar Core Luminosity",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "showCaustics",
                        label: "Critical Curves & Caustics",
                        kind: ControlKind::Segmented {
                            options: &[(0, "Off"), (1, "Show Curves")],
                        },
                    },
                    ControlItem {
                        key: "showFermat",
                        label: "Fermat Time Contours",
                        kind: ControlKind::Segmented {
                            options: &[(0, "Off"), (1, "Show τ(θ)")],
                        },
                    },
                ],
            },
            ControlSection {
                id: "optics",
                title: "CLUSTER LIGHT, OPTICS & QUALITY",
                default_open: true,
                items: &[
                    ControlItem {
                        key: "clusterLight",
                        label: "Cluster Galaxies Light",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
                    ControlItem {
                        key: "icmGlow",
                        label: "X-Ray ICM Gas Glow",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
                            step: 0.05,
                            hints: None,
                        },
                    },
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
                        label: "Deep Sky Brightness",
                        kind: ControlKind::Range {
                            min: 0.0,
                            max: 2.5,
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
                        label: "ICM Volume Quality",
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
            "einsteinRadius" => self.einstein_radius,
            "ellipticity" => self.ellipticity,
            "extShear" => self.ext_shear,
            "lensAngleDeg" => self.lens_angle_deg,
            "subhaloStrength" => self.subhalo_strength,
            "sourceX" => self.source_x,
            "sourceY" => self.source_y,
            "sourceScale" => self.source_scale,
            "sourceOrbitSpeed" => self.source_orbit_speed,
            "quasarCore" => self.quasar_core,
            "clusterLight" => self.cluster_light,
            "icmGlow" => self.icm_glow,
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
            "einsteinRadius" => self.einstein_radius = val.clamp(0.4, 5.0),
            "ellipticity" => self.ellipticity = val.clamp(0.0, 0.68),
            "extShear" => self.ext_shear = val.clamp(0.0, 0.30),
            "lensAngleDeg" => self.lens_angle_deg = val.clamp(-90.0, 90.0),
            "subhaloStrength" => self.subhalo_strength = val.clamp(0.0, 2.2),
            "sourceX" => {
                self.source_x = val.clamp(-3.2, 3.2);
                self.source_orbit_speed = 0.0;
            }
            "sourceY" => {
                self.source_y = val.clamp(-3.2, 3.2);
                self.source_orbit_speed = 0.0;
            }
            "sourceScale" => self.source_scale = val.clamp(0.15, 1.4),
            "sourceOrbitSpeed" => {
                self.source_orbit_speed = val.clamp(0.0, 3.0);
                reset_primary = false;
            }
            "quasarCore" => self.quasar_core = val.clamp(0.0, 2.5),
            "clusterLight" => self.cluster_light = val.clamp(0.0, 2.5),
            "icmGlow" => self.icm_glow = val.clamp(0.0, 2.5),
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
            control_keys::SKY_INTENSITY => self.sky_intensity = val.clamp(0.0, 2.5),
            _ => {}
        }
        if reset_primary {
            self.active_preset = None;
        }
        reset_primary
    }

    fn get_i32(&self, key: &str) -> i32 {
        match key {
            "lensModel" => self.lens_model,
            "subhaloCount" => self.subhalo_count,
            "dragMode" => self.drag_mode_idx,
            "showCaustics" => self.show_caustics,
            "showFermat" => self.show_fermat,
            control_keys::SKY_MODE => self.sky_mode,
            control_keys::QUALITY => self.quality,
            control_keys::RESOLUTION_SCALE => (self.resolution_scale * 100.0).round() as i32,
            _ => 0,
        }
    }

    fn set_i32(&mut self, key: &str, val: i32) -> bool {
        match key {
            "lensModel" => {
                self.lens_model = val.clamp(0, 2);
                self.active_preset = None;
                true
            }
            "subhaloCount" => {
                self.subhalo_count = val.clamp(0, MAX_SUBHALOS as i32);
                self.active_preset = None;
                true
            }
            "clearClumps" => {
                self.custom_clumps.clear();
                self.clumps_version = self.clumps_version.wrapping_add(1);
                true
            }
            "dragMode" => {
                self.drag_mode_idx = val.clamp(0, 2);
                false
            }
            "showCaustics" => {
                self.show_caustics = if val != 0 { 1 } else { 0 };
                true
            }
            "showFermat" => {
                self.show_fermat = if val != 0 { 1 } else { 0 };
                true
            }
            control_keys::SKY_MODE => {
                self.sky_mode = val;
                true
            }
            control_keys::QUALITY => {
                self.quality = val.clamp(0, 2);
                true
            }
            control_keys::RESOLUTION_SCALE => {
                self.resolution_scale = (val as f32 / 100.0).clamp(0.5, 1.0);
                true
            }
            _ => false,
        }
    }

    fn format_value(&self, key: &str) -> String {
        match key {
            "einsteinRadius" => format!("{:.2}″", self.einstein_radius),
            "ellipticity" => format!("{:.2}", self.ellipticity),
            "extShear" => format!("{:.2}", self.ext_shear),
            "lensAngleDeg" => format!("{}°", self.lens_angle_deg.round() as i32),
            "subhaloStrength" => format!("{:.2}×", self.subhalo_strength),
            "sourceX" => format!("{:+.2}″", self.source_x),
            "sourceY" => format!("{:+.2}″", self.source_y),
            "sourceScale" => format!("{:.2}″", self.source_scale),
            "quasarCore" => format!("{:.2}", self.quasar_core),
            "clusterLight" => format!("{:.2}", self.cluster_light),
            "icmGlow" => format!("{:.2}", self.icm_glow),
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
        self.source_x = p.source_x;
        self.source_y = p.source_y;
        self.source_orbit_speed = p.source_orbit_speed;
        self.orbit_angle_init = false;
        self.camera.fly_to(p, 0.9);
    }

    fn trigger_special_action(&mut self) {
        self.drag_mode_idx = if self.drag_mode_idx == 1 { 0 } else { 1 };
    }

    fn hud_metadata(
        &self,
        assets: &SharedGpuAssets,
        fps: f32,
        sample_count: u32,
        max_samples: u32,
    ) -> HudMetadata {
        let mut tel = self.telemetry();
        let mut clump_mass_frac = 0.0_f64;
        for c in &self.custom_clumps {
            clump_mass_frac += c.b_frac * c.b_frac * 0.65;
        }
        tel.enclosed_mass_1e12_msun += MASS_PER_ARCSEC2_1E12_MSUN
            * tel.einstein_radius_arcsec
            * tel.einstein_radius_arcsec
            * clump_mass_frac;

        let preset_badge = self
            .active_preset
            .and_then(|i| PRESETS.get(i))
            .map(|p| p.meta.full_name.to_string())
            .unwrap_or_else(|| "Custom".to_string());
        let secondary_badge = if self.drag_mode_idx == 2 {
            "Place Mass (M)".to_string()
        } else if self.drag_mode_idx == 1 {
            "Drag Source (β)".to_string()
        } else if assets.sky_map_loaded {
            "4K Milky Way".to_string()
        } else {
            "Procedural Sky".to_string()
        };

        let mag_str = if tel.total_magnification >= 100.0 {
            format!("{}×", tel.total_magnification.round() as i64)
        } else {
            format!("{:.1}×", tel.total_magnification)
        };
        let mass_str = if tel.enclosed_mass_1e12_msun >= 10.0 {
            format!("{:.1}", tel.enclosed_mass_1e12_msun)
        } else {
            format!("{:.2}", tel.enclosed_mass_1e12_msun)
        };

        HudMetadata {
            brand_title: "LENS OBSERVATORY",
            preset_badge,
            secondary_badge,
            secondary_badge_warm: self.drag_mode_idx != 0,
            drawer_title: "LENS POTENTIAL & DEEP FIELD",
            drawer_subtitle: format!(
                "{} · θ_E {:.2}″ · z 0.39→1.45",
                tel.lens_model_label, tel.einstein_radius_arcsec
            ),
            hint_text: "Drag Orbit · Shift+Drag / T Drag Source · Scroll Zoom · Space 128× Still · H HUD",
            telemetry: [
                TelemetryCell {
                    label: "MAG",
                    unit: "μ_tot",
                    value: mag_str,
                },
                TelemetryCell {
                    label: "IMAGES",
                    unit: "N",
                    value: tel.multiplicity_label,
                },
                TelemetryCell {
                    label: "EINSTEIN",
                    unit: "θ_E",
                    value: format!("{:.2}″", tel.einstein_radius_arcsec),
                },
                TelemetryCell {
                    label: "MASS",
                    unit: "10¹²M☉",
                    value: mass_str,
                },
                TelemetryCell {
                    label: "DELAY",
                    unit: "Δt",
                    value: format!("{:.1} d", tel.time_delay_days),
                },
                TelemetryCell {
                    label: "FRAME",
                    unit: "FPS · AA",
                    value: format!("{} · {}/{}", fps.round() as u32, sample_count, max_samples),
                },
            ],
            special_action: Some(SpecialActionUi {
                label: match self.drag_mode_idx {
                    1 => "Drag Source",
                    2 => "Place Mass",
                    _ => "Orbit View",
                },
                key_hint: "T",
                active: self.drag_mode_idx != 0,
            }),
            orbit_toggle_label: "Orbit",
        }
    }

    fn step(&mut self, dt: f32, input: &SimInput) -> StepOutcome {
        let cdt = dt.clamp(0.0, 0.05);
        let mut source_moved = false;
        let mut clump_placed = false;

        if self.drag_mode_idx == 2
            && !input.shift_down
            && let Some([px, py]) = input.primary_click_pos
        {
            let w = input.viewport_w.max(1.0);
            let h = input.viewport_h.max(1.0);
            let ndc_x = (px / w) * 2.0 - 1.0;
            let ndc_y = 1.0 - (py / h) * 2.0;
            let aspect = w / h;
            let tan_half_fov = (0.5 * self.camera.fov).tan();
            let b = &self.camera.pose;
            let rdx = b.forward[0]
                + b.right[0] * ndc_x * aspect * tan_half_fov
                + b.up[0] * ndc_y * tan_half_fov;
            let rdy = b.forward[1]
                + b.right[1] * ndc_x * aspect * tan_half_fov
                + b.up[1] * ndc_y * tan_half_fov;
            let rdz = b.forward[2]
                + b.right[2] * ndc_x * aspect * tan_half_fov
                + b.up[2] * ndc_y * tan_half_fov;
            let rd_len = (rdx * rdx + rdy * rdy + rdz * rdz).sqrt().max(1e-6);
            let rd = [rdx / rd_len, rdy / rd_len, rdz / rd_len];
            let ro = b.pos;
            let t_impact = -(ro[0] * rd[0] + ro[1] * rd[1] + ro[2] * rd[2]);
            let ix = (ro[0] + rd[0] * t_impact).clamp(-8.0, 8.0) as f64;
            let iy = (ro[1] + rd[1] * t_impact).clamp(-8.0, 8.0) as f64;
            let iz = (ro[2] + rd[2] * t_impact).clamp(-4.0, 4.0) as f64;
            if self.custom_clumps.len() >= MAX_CUSTOM_CLUMPS {
                self.custom_clumps.remove(0);
            }
            self.custom_clumps.push(CustomClump {
                x: ix,
                y: iy,
                z: iz,
                b_frac: 0.28,
                core_frac: 0.10,
                ellip: 0.14,
                angle_rad: ((self.custom_clumps.len() as f64) * 0.72) % std::f64::consts::PI,
                temp_k: 4400.0,
            });
            self.clumps_version = self.clumps_version.wrapping_add(1);
            clump_placed = true;
        }

        if input.primary_drag && (self.drag_mode_idx == 1 || input.shift_down) {
            let h = input.viewport_h.max(320.0);
            let arcsec_per_px = (2.0 * self.camera.radius() * (0.5 * self.camera.fov).tan()) / h;
            let (cr, sr) = (self.camera.roll.cos(), self.camera.roll.sin());
            let vx = input.drag_delta[0] * arcsec_per_px;
            let vy = -input.drag_delta[1] * arcsec_per_px;
            let dsx = vx * cr - vy * sr;
            let dsy = vx * sr + vy * cr;
            if dsx.abs() > 1e-6 || dsy.abs() > 1e-6 {
                self.source_x = (self.source_x + dsx).clamp(-3.2, 3.2);
                self.source_y = (self.source_y + dsy).clamp(-3.2, 3.2);
                self.source_orbit_speed = 0.0;
                source_moved = true;
            }
        }

        if !self.paused {
            self.sim_time += cdt;
            if self.source_orbit_speed > 1e-4 {
                if !self.orbit_angle_init {
                    self.orbit_angle = self.source_y.atan2(self.source_x);
                    self.orbit_angle_init = true;
                }
                let base_r = self.source_x.hypot(self.source_y).max(0.14);
                self.orbit_angle += self.source_orbit_speed * cdt;
                self.source_x = (base_r * self.orbit_angle.cos()).clamp(-3.2, 3.2);
                self.source_y = (base_r * self.orbit_angle.sin() * 0.72).clamp(-3.2, 3.2);
            }
        }

        self.camera.update(
            cdt,
            self.paused,
            self.auto_orbit,
            input,
            self.drag_mode_idx != 0,
        );
        StepOutcome {
            camera_moved: self.camera.moved || source_moved || clump_placed,
            sim_time: self.sim_time,
            reset_accumulation: source_moved || clump_placed,
        }
    }

    fn rebuild_bind_groups(&mut self, assets: &mut SharedGpuAssets) {
        self.bind_group = assets.build_standard_bind_group("lens-cluster-bg", &self.ubo, None);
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

impl LensClusterSim {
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
        self.ensure_field_baked(assets, encoder, profiler.as_deref_mut());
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
            label: Some("lens-cluster-raytrace"),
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
