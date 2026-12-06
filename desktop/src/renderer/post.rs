use std::time::Instant;

use bytemuck::{Pod, Zeroable};

use crate::renderer::profiler::{GpuPassProfiler, PassCategory};
use crate::shaders;

pub const BLOOM_MIP_COUNT: usize = 6;
pub const MAX_PROGRESSIVE_SAMPLES: u32 = 128;
pub const MAX_RENDER_DPR: f32 = 1.5;

pub const AUTO_EXP_MIN_LOG_LUM: f32 = -10.0;
pub const AUTO_EXP_LOG_LUM_RANGE: f32 = 18.0;
pub const AUTO_EXP_LOW_PERCENTILE: f32 = 0.50;
pub const AUTO_EXP_HIGH_PERCENTILE: f32 = 0.96;
pub const AUTO_EXP_KEY_VALUE: f32 = 0.18;
pub const AUTO_EXP_SPEED_BRIGHT: f32 = 3.0;
pub const AUTO_EXP_SPEED_DARK: f32 = 1.1;
pub const AUTO_EXP_MIN_EXPOSURE: f32 = 0.15;
pub const AUTO_EXP_MAX_EXPOSURE: f32 = 6.0;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HistogramUniforms {
    dims_log_range: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ExposureUniforms {
    log_range_low_high: [f32; 4],
    key_dt_tau: [f32; 4],
    min_max_reset_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ExposureState {
    pub adapted_exposure: f32,
    pub adapted_luma: f32,
    pub target_exposure: f32,
    pub flags: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BloomPrefilterUniforms {
    texel_thresh_knee: [f32; 4],
    clamp_max_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct AnamorphicUniforms {
    texel_thresh_spread: [f32; 4],
    pass_pad: [f32; 4],
    tint_inner_edge: [f32; 4],
    tint_outer_mix: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CompositeUniforms {
    res_exposure_bloom: [f32; 4],
    ana_time_frame_pad: [f32; 4],
    weights_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CinemaAccumUniforms {
    dims_reset_pad: [u32; 4],
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TaaCameraFrame {
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub forward: [f32; 3],
    pub pos: [f32; 3],
    pub has_pos: bool,
    pub fov_y: f32,
}

impl TaaCameraFrame {
    pub fn from_basis9(basis: [f32; 9], pos: [f32; 3], fov_y: f32) -> Self {
        let len_sq = pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2];
        Self {
            right: [basis[0], basis[1], basis[2]],
            up: [basis[3], basis[4], basis[5]],
            forward: [basis[6], basis[7], basis[8]],
            pos,
            has_pos: len_sq > 1e-8,
            fov_y: fov_y.clamp(0.1, 2.8),
        }
    }

    pub fn from_axes(
        right: [f32; 3],
        up: [f32; 3],
        forward: [f32; 3],
        pos: [f32; 3],
        fov_y: f32,
    ) -> Self {
        let len_sq = pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2];
        Self {
            right,
            up,
            forward,
            pos,
            has_pos: len_sq > 1e-8,
            fov_y: fov_y.clamp(0.1, 2.8),
        }
    }

    pub fn rotation_only(right: [f32; 3], up: [f32; 3], forward: [f32; 3], fov_y: f32) -> Self {
        Self {
            right,
            up,
            forward,
            pos: [0.0; 3],
            has_pos: false,
            fov_y: fov_y.clamp(0.1, 2.8),
        }
    }

    fn is_finite(&self) -> bool {
        self.right.iter().all(|v| v.is_finite())
            && self.up.iter().all(|v| v.is_finite())
            && self.forward.iter().all(|v| v.is_finite())
            && self.pos.iter().all(|v| v.is_finite())
            && self.fov_y.is_finite()
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TaaUniforms {
    pub texel_blend_prog: [f32; 4],
    pub reproj_params: [f32; 4],
    pub reproj_col0_dx: [f32; 4],
    pub reproj_col1_dy: [f32; 4],
    pub reproj_col2_dz: [f32; 4],
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn compute_taa_uniforms(
    width: u32,
    height: u32,
    blend_factor: f32,
    is_progressive: bool,
    cur: Option<TaaCameraFrame>,
    prev: Option<TaaCameraFrame>,
) -> TaaUniforms {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let aspect = w / h;
    let mut out = TaaUniforms {
        texel_blend_prog: [
            1.0 / w,
            1.0 / h,
            blend_factor,
            if is_progressive { 1.0 } else { 0.0 },
        ],
        reproj_params: [aspect, 1.0, 1.0, 0.0],
        reproj_col0_dx: [1.0, 0.0, 0.0, 0.0],
        reproj_col1_dy: [0.0, 1.0, 0.0, 0.0],
        reproj_col2_dz: [0.0, 0.0, 1.0, 0.0],
    };

    if is_progressive || blend_factor >= 0.999 {
        return out;
    }
    let (Some(c), Some(p)) = (cur, prev) else {
        return out;
    };
    if !c.is_finite() || !p.is_finite() {
        return out;
    }

    let tan_cur = (c.fov_y.clamp(0.1, 2.8) * 0.5).tan();
    let tan_prev = (p.fov_y.clamp(0.1, 2.8) * 0.5).tan();
    if tan_cur <= 1e-5 || tan_prev <= 1e-5 {
        return out;
    }

    let cos_fwd = dot3(p.forward, c.forward);
    if cos_fwd < 0.25 {
        return out;
    }

    let m00 = dot3(p.right, c.right);
    let m01 = dot3(p.up, c.right);
    let m02 = dot3(p.forward, c.right);

    let m10 = dot3(p.right, c.up);
    let m11 = dot3(p.up, c.up);
    let m12 = dot3(p.forward, c.up);

    let m20 = dot3(p.right, c.forward);
    let m21 = dot3(p.up, c.forward);
    let m22 = dot3(p.forward, c.forward);

    let mut dx = 0.0_f32;
    let mut dy = 0.0_f32;
    let mut dz = 0.0_f32;
    if c.has_pos && p.has_pos {
        let focus_dist = -dot3(c.pos, c.forward);
        let dp = [
            c.pos[0] - p.pos[0],
            c.pos[1] - p.pos[1],
            c.pos[2] - p.pos[2],
        ];
        let dp_len = dot3(dp, dp).sqrt();
        if focus_dist > 1e-3 && dp_len > focus_dist * 2.0 {
            return out;
        }
        if focus_dist > 1e-3 && dp_len > 1e-6 {
            let inv_focus = 1.0 / focus_dist;
            dx = dot3(p.right, dp) * inv_focus;
            dy = dot3(p.up, dp) * inv_focus;
            dz = dot3(p.forward, dp) * inv_focus;
        }
    }

    out.reproj_params = [aspect, tan_cur, 1.0 / tan_prev, 1.0];
    out.reproj_col0_dx = [m00, m01, m02, dx];
    out.reproj_col1_dy = [m10, m11, m12, dy];
    out.reproj_col2_dz = [m20, m21, m22, dz];
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostTuning {
    pub bloom_threshold: f32,
    pub bloom_knee: f32,
    pub bloom_clamp: f32,
    pub upsample_radius: f32,
    pub upsample_weight: f32,
    pub ana_threshold: f32,
    pub ana_inner_tint: [f32; 3],
    pub ana_edge_start: f32,
    pub ana_outer_tint: [f32; 3],
    pub ana_mix_weight: f32,
    pub bloom_weight: f32,
    pub ana_weight: f32,
}

impl Default for PostTuning {
    fn default() -> Self {
        Self {
            bloom_threshold: 1.30,
            bloom_knee: 0.45,
            bloom_clamp: 11.0,
            upsample_radius: 1.05,
            upsample_weight: 0.66,
            ana_threshold: 1.85,
            ana_inner_tint: [1.04, 0.96, 0.87],
            ana_edge_start: 0.18,
            ana_outer_tint: [0.76, 0.90, 1.16],
            ana_mix_weight: 0.42,
            bloom_weight: 0.085,
            ana_weight: 0.22,
        }
    }
}

impl PostTuning {
    pub fn pulsar() -> Self {
        Self {
            bloom_threshold: 1.25,
            bloom_knee: 0.45,
            bloom_clamp: 16.0,
            upsample_radius: 0.88,
            upsample_weight: 0.52,
            ana_threshold: 1.85,
            ana_inner_tint: [0.96, 0.99, 1.05],
            ana_edge_start: 0.16,
            ana_outer_tint: [0.60, 0.86, 1.24],
            ana_mix_weight: 0.48,
            bloom_weight: 0.095,
            ana_weight: 0.28,
        }
    }

    pub fn starflight() -> Self {
        Self {
            bloom_threshold: 1.15,
            bloom_knee: 0.45,
            bloom_clamp: 16.0,
            upsample_radius: 1.05,
            upsample_weight: 0.66,
            ana_threshold: 2.45,
            ana_inner_tint: [1.02, 0.99, 0.96],
            ana_edge_start: 0.18,
            ana_outer_tint: [0.84, 0.92, 1.08],
            ana_mix_weight: 0.35,
            bloom_weight: 0.105,
            ana_weight: 0.14,
        }
    }

    pub fn lens_cluster() -> Self {
        Self {
            bloom_threshold: 1.20,
            bloom_knee: 0.45,
            bloom_clamp: 15.0,
            upsample_radius: 1.00,
            upsample_weight: 0.62,
            ana_threshold: 2.10,
            ana_inner_tint: [1.05, 0.96, 0.90],
            ana_edge_start: 0.17,
            ana_outer_tint: [0.78, 0.88, 1.18],
            ana_mix_weight: 0.40,
            bloom_weight: 0.095,
            ana_weight: 0.18,
        }
    }

    pub fn tde() -> Self {
        Self {
            bloom_threshold: 1.22,
            bloom_knee: 0.45,
            bloom_clamp: 15.0,
            upsample_radius: 1.02,
            upsample_weight: 0.64,
            ana_threshold: 1.92,
            ana_inner_tint: [1.05, 0.94, 0.92],
            ana_edge_start: 0.17,
            ana_outer_tint: [0.74, 0.88, 1.20],
            ana_mix_weight: 0.44,
            bloom_weight: 0.092,
            ana_weight: 0.24,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PostFrameParams {
    pub exposure: f32,
    pub bloom_intensity: f32,
    pub anamorphic_intensity: f32,
    pub paused: bool,
    pub camera_moved: bool,
    pub sim_time: f32,
    pub resolution_scale: f32,
    pub tuning: PostTuning,
}

pub struct RenderTarget {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

impl RenderTarget {
    pub fn new(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        extra_usage: wgpu::TextureUsages,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | extra_usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            width: w,
            height: h,
        }
    }
}

pub fn halton(index: u32, base: u32) -> f32 {
    let mut result = 0.0_f32;
    let mut f = 1.0_f32 / base as f32;
    let mut i = index;
    while i > 0 {
        result += f * (i % base) as f32;
        i /= base;
        f /= base as f32;
    }
    result
}

pub struct PostPipeline {
    pub scene_hdr_format: wgpu::TextureFormat,
    pub scene_storage_required: bool,
    pub hdr_format: wgpu::TextureFormat,
    pub composite_format: wgpu::TextureFormat,
    pub target_format: wgpu::TextureFormat,
    pub shader_f16: bool,

    pub render_width: u32,
    pub render_height: u32,
    pub window_width: u32,
    pub window_height: u32,
    pub scale_factor: f32,
    pub max_render_dpr: f32,
    pub resolution_scale: f32,

    pub frame_index: u32,
    pub sample_count: u32,
    pub taa_read_idx: usize,
    pub taa_write_idx: usize,
    hard_reset: bool,
    post_dirty: bool,
    was_progressive: bool,
    last_tuning: Option<PostTuning>,
    pub glass_blur_dirty: bool,
    pub auto_exposure: bool,
    pub exposure_ev_bias: f32,
    auto_exposure_snap: bool,
    last_adapt_instant: Option<Instant>,

    taa_bgl: wgpu::BindGroupLayout,
    single_src_post_bgl: wgpu::BindGroupLayout,
    bloom_sampled_compute_bgl: wgpu::BindGroupLayout,
    bloom_up_compute_bgl: wgpu::BindGroupLayout,
    ana_compute_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,
    blit_bgl: wgpu::BindGroupLayout,
    histogram_bgl: wgpu::BindGroupLayout,
    cinema_accum_bgl: wgpu::BindGroupLayout,

    taa_pipeline: wgpu::RenderPipeline,
    bloom_pre_pipeline: wgpu::ComputePipeline,
    bloom_down_pipeline: wgpu::ComputePipeline,
    bloom_up_pipeline: wgpu::ComputePipeline,
    ana_pipeline: wgpu::ComputePipeline,
    comp_pipeline: wgpu::RenderPipeline,
    glass_blur_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    histogram_pipeline: wgpu::ComputePipeline,
    exposure_pipeline: wgpu::ComputePipeline,
    cinema_accum_pipeline: wgpu::ComputePipeline,

    taa_ubo: wgpu::Buffer,
    bloom_pre_ubo: wgpu::Buffer,
    bloom_down_ubos: Vec<wgpu::Buffer>,
    bloom_up_ubos: Vec<wgpu::Buffer>,
    ana_ubo_0: wgpu::Buffer,
    ana_ubo_1: wgpu::Buffer,
    comp_ubo: wgpu::Buffer,
    glass_ubo_0: wgpu::Buffer,
    glass_ubo_1: wgpu::Buffer,
    histogram_ubo: wgpu::Buffer,
    exposure_ubo: wgpu::Buffer,
    cinema_accum_ubo_add: wgpu::Buffer,
    cinema_accum_ubo_reset: wgpu::Buffer,
    histogram_buf: wgpu::Buffer,
    exposure_state_buf: wgpu::Buffer,
    cinema_accum_buf: Option<wgpu::Buffer>,
    cinema_accum_bgs: Option<[[wgpu::BindGroup; 2]; 2]>,
    cinema_accum_dims: (u32, u32),
    cinema_accum_samples: u32,
    cinema_idle_frames: u32,
    cur_taa_cam: Option<TaaCameraFrame>,
    prev_taa_cam: Option<TaaCameraFrame>,

    pub scene_rt: RenderTarget,
    pub taa_rts: [RenderTarget; 2],
    pub bloom_down_rts: Vec<RenderTarget>,
    pub bloom_up_rts: Vec<RenderTarget>,
    pub ana_rt_a: RenderTarget,
    pub ana_rt_b: RenderTarget,
    pub composite_rt: RenderTarget,
    pub glass_temp_rt: RenderTarget,
    pub glass_backdrop_rt: RenderTarget,

    taa_bgs: [wgpu::BindGroup; 2],
    bloom_pre_bgs: [wgpu::BindGroup; 2],
    bloom_down_bgs: Vec<Option<wgpu::BindGroup>>,
    bloom_up_bgs: Vec<wgpu::BindGroup>,
    ana_bg_0: wgpu::BindGroup,
    ana_bg_1: wgpu::BindGroup,
    comp_bgs: [wgpu::BindGroup; 2],
    glass_bg_0: wgpu::BindGroup,
    glass_bg_1: wgpu::BindGroup,
    blit_bg: wgpu::BindGroup,
    histogram_bgs: [wgpu::BindGroup; 2],
    exposure_bg: wgpu::BindGroup,

    s_linear_clamp: wgpu::Sampler,
}

impl PostPipeline {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        s_linear_clamp: wgpu::Sampler,
        target_format: wgpu::TextureFormat,
        window_width: u32,
        window_height: u32,
        scale_factor: f32,
        max_render_dpr: f32,
        resolution_scale: f32,
    ) -> Self {
        Self::new_with_f16(
            device,
            queue,
            s_linear_clamp,
            target_format,
            window_width,
            window_height,
            scale_factor,
            max_render_dpr,
            resolution_scale,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_f16(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        s_linear_clamp: wgpu::Sampler,
        target_format: wgpu::TextureFormat,
        window_width: u32,
        window_height: u32,
        scale_factor: f32,
        max_render_dpr: f32,
        resolution_scale: f32,
        force_f16: Option<bool>,
    ) -> Self {
        let device_has_f16 = device.features().contains(wgpu::Features::SHADER_F16);
        let shader_f16 = match force_f16 {
            Some(requested) => requested && device_has_f16,
            None => device_has_f16,
        };
        let scene_hdr_format = if device
            .features()
            .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
        {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        let hdr_format = wgpu::TextureFormat::Rgba16Float;
        let composite_format = wgpu::TextureFormat::Rgba8Unorm;

        let make_mod = |label, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let src_bloom_pre = shaders::apply_shader_f16(shaders::POST_BLOOM_PREFILTER, shader_f16);
        let src_bloom_down = shaders::apply_shader_f16(shaders::POST_BLOOM_DOWNSAMPLE, shader_f16);
        let src_bloom_up = shaders::apply_shader_f16(shaders::POST_BLOOM_UPSAMPLE, shader_f16);
        let src_ana = shaders::apply_shader_f16(shaders::POST_ANAMORPHIC, shader_f16);

        let mod_taa = make_mod("post-taa", shaders::POST_TAA);
        let mod_bloom_pre = make_mod("post-bloom-pre", src_bloom_pre.as_ref());
        let mod_bloom_down = make_mod("post-bloom-down", src_bloom_down.as_ref());
        let mod_bloom_up = make_mod("post-bloom-up", src_bloom_up.as_ref());
        let mod_ana = make_mod("post-ana", src_ana.as_ref());
        let mod_comp = make_mod("post-comp", shaders::POST_COMPOSITE);
        let mod_hist = make_mod("post-histogram", shaders::POST_HISTOGRAM);
        let mod_exp = make_mod("post-exposure", shaders::POST_EXPOSURE);
        let mod_cinema = make_mod("post-cinema-accum", shaders::POST_CINEMA_ACCUM);
        let mod_glass = make_mod("glass-blur", shaders::GLASS_BLUR);
        let mod_blit = make_mod("blit", shaders::BLIT);

        let taa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa-bgl"),
            entries: &[
                ubo_entry(0),
                tex2d_entry(1),
                tex2d_entry(2),
                sampler_entry(3),
            ],
        });

        let single_src_post_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("single-src-post-bgl"),
                entries: &[ubo_entry(0), tex2d_entry(1), sampler_entry(2)],
            });

        let bloom_sampled_compute_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bloom-sampled-compute-bgl"),
                entries: &[
                    ubo_stage_entry(0, wgpu::ShaderStages::COMPUTE),
                    tex2d_compute_filterable_entry(1),
                    sampler_compute_entry(2),
                    storage_tex_write_entry(3, hdr_format),
                ],
            });

        let bloom_up_compute_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bloom-up-compute-bgl"),
                entries: &[
                    ubo_stage_entry(0, wgpu::ShaderStages::COMPUTE),
                    tex2d_compute_entry(1),
                    tex2d_compute_entry(2),
                    storage_tex_write_entry(3, hdr_format),
                ],
            });

        let ana_compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ana-compute-bgl"),
            entries: &[
                ubo_stage_entry(0, wgpu::ShaderStages::COMPUTE),
                tex2d_compute_entry(1),
                storage_tex_write_entry(2, hdr_format),
            ],
        });

        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("comp-bgl"),
            entries: &[
                ubo_entry(0),
                tex2d_entry(1),
                tex2d_entry(2),
                tex2d_entry(3),
                sampler_entry(4),
                storage_entry(5, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });

        let histogram_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("histogram-bgl"),
            entries: &[
                ubo_stage_entry(0, wgpu::ShaderStages::COMPUTE),
                tex2d_compute_entry(1),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
            ],
        });

        let exposure_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exposure-bgl"),
            entries: &[
                ubo_stage_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
            ],
        });

        let cinema_accum_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cinema-accum-bgl"),
            entries: &[
                ubo_stage_entry(0, wgpu::ShaderStages::COMPUTE),
                tex2d_compute_entry(1),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
                storage_tex_write_entry(3, hdr_format),
            ],
        });

        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit-bgl"),
            entries: &[tex2d_entry(0), sampler_entry(1)],
        });

        let taa_pipeline = make_fs_pipe(device, "taa-pipe", &taa_bgl, &mod_taa, hdr_format);
        let bloom_pre_pipeline = make_cs_pipe(
            device,
            "bloom-pre-pipe",
            &bloom_sampled_compute_bgl,
            &mod_bloom_pre,
            "cs_main",
        );
        let bloom_down_pipeline = make_cs_pipe(
            device,
            "bloom-down-pipe",
            &bloom_sampled_compute_bgl,
            &mod_bloom_down,
            "cs_main",
        );
        let bloom_up_pipeline = make_cs_pipe(
            device,
            "bloom-up-pipe",
            &bloom_up_compute_bgl,
            &mod_bloom_up,
            "cs_main",
        );
        let ana_pipeline = make_cs_pipe(
            device,
            "ana-pipe",
            &ana_compute_bgl,
            &mod_ana,
            "cs_main",
        );
        let comp_pipeline =
            make_fs_pipe(device, "comp-pipe", &comp_bgl, &mod_comp, composite_format);
        let glass_blur_pipeline = make_fs_pipe(
            device,
            "glass-blur-pipe",
            &single_src_post_bgl,
            &mod_glass,
            composite_format,
        );
        let blit_pipeline = make_fs_pipe(device, "blit-pipe", &blit_bgl, &mod_blit, target_format);
        let histogram_pipeline =
            make_cs_pipe(device, "histogram-pipe", &histogram_bgl, &mod_hist, "cs_main");
        let exposure_pipeline =
            make_cs_pipe(device, "exposure-pipe", &exposure_bgl, &mod_exp, "cs_main");
        let cinema_accum_pipeline = make_cs_pipe(
            device,
            "cinema-accum-pipe",
            &cinema_accum_bgl,
            &mod_cinema,
            "cs_main",
        );

        let make_ubo = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let taa_ubo = make_ubo("taa-ubo", std::mem::size_of::<TaaUniforms>() as u64);
        let bloom_pre_ubo = make_ubo("bloom-pre-ubo", 32);
        let bloom_down_ubos = (0..BLOOM_MIP_COUNT)
            .map(|i| make_ubo(&format!("bloom-down-ubo-{i}"), 16))
            .collect::<Vec<_>>();
        let bloom_up_ubos = (0..(BLOOM_MIP_COUNT - 1))
            .map(|i| make_ubo(&format!("bloom-up-ubo-{i}"), 16))
            .collect::<Vec<_>>();
        let ana_ubo_0 = make_ubo(
            "ana-ubo-0",
            std::mem::size_of::<AnamorphicUniforms>() as u64,
        );
        let ana_ubo_1 = make_ubo(
            "ana-ubo-1",
            std::mem::size_of::<AnamorphicUniforms>() as u64,
        );
        let comp_ubo = make_ubo("comp-ubo", std::mem::size_of::<CompositeUniforms>() as u64);
        let glass_ubo_0 = make_ubo("glass-ubo-0", 16);
        let glass_ubo_1 = make_ubo("glass-ubo-1", 16);
        let histogram_ubo = make_ubo("histogram-ubo", std::mem::size_of::<HistogramUniforms>() as u64);
        let exposure_ubo = make_ubo("exposure-ubo", std::mem::size_of::<ExposureUniforms>() as u64);
        let cinema_accum_ubo_add = make_ubo(
            "cinema-accum-ubo-add",
            std::mem::size_of::<CinemaAccumUniforms>() as u64,
        );
        let cinema_accum_ubo_reset = make_ubo(
            "cinema-accum-ubo-reset",
            std::mem::size_of::<CinemaAccumUniforms>() as u64,
        );
        let histogram_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post-histogram-buf"),
            size: 256 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let exposure_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post-exposure-state-buf"),
            size: std::mem::size_of::<ExposureState>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &exposure_state_buf,
            0,
            bytemuck::bytes_of(&ExposureState {
                adapted_exposure: 1.0,
                adapted_luma: AUTO_EXP_KEY_VALUE,
                target_exposure: 1.0,
                flags: 0.0,
            }),
        );
        let exposure_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("exposure-bg"),
            layout: &exposure_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: exposure_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: histogram_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: exposure_state_buf.as_entire_binding(),
                },
            ],
        });

        let (render_width, render_height) = compute_render_dims(
            window_width,
            window_height,
            scale_factor,
            max_render_dpr,
            resolution_scale,
        );

        let targets = create_targets(
            device,
            queue,
            scene_hdr_format,
            false,
            hdr_format,
            composite_format,
            render_width,
            render_height,
            window_width,
            window_height,
        );
        let bgs = create_bind_groups(
            device,
            &taa_bgl,
            &single_src_post_bgl,
            &bloom_sampled_compute_bgl,
            &bloom_up_compute_bgl,
            &ana_compute_bgl,
            &comp_bgl,
            &blit_bgl,
            &histogram_bgl,
            &s_linear_clamp,
            &taa_ubo,
            &bloom_pre_ubo,
            &bloom_down_ubos,
            &bloom_up_ubos,
            &ana_ubo_0,
            &ana_ubo_1,
            &comp_ubo,
            &glass_ubo_0,
            &glass_ubo_1,
            &histogram_ubo,
            &histogram_buf,
            &exposure_state_buf,
            &targets,
        );

        let pipeline = Self {
            scene_hdr_format,
            scene_storage_required: false,
            hdr_format,
            composite_format,
            target_format,
            shader_f16,
            render_width,
            render_height,
            window_width: window_width.max(1),
            window_height: window_height.max(1),
            scale_factor: scale_factor.max(1.0),
            max_render_dpr: max_render_dpr.max(1.0),
            resolution_scale: resolution_scale.clamp(0.25, 1.0),
            frame_index: 0,
            sample_count: 0,
            taa_read_idx: 0,
            taa_write_idx: 1,
            hard_reset: true,
            post_dirty: true,
            was_progressive: false,
            last_tuning: None,
            glass_blur_dirty: true,
            auto_exposure: false,
            exposure_ev_bias: 0.0,
            auto_exposure_snap: true,
            last_adapt_instant: None,
            taa_bgl,
            single_src_post_bgl,
            bloom_sampled_compute_bgl,
            bloom_up_compute_bgl,
            ana_compute_bgl,
            comp_bgl,
            blit_bgl,
            histogram_bgl,
            cinema_accum_bgl,
            taa_pipeline,
            bloom_pre_pipeline,
            bloom_down_pipeline,
            bloom_up_pipeline,
            ana_pipeline,
            comp_pipeline,
            glass_blur_pipeline,
            blit_pipeline,
            histogram_pipeline,
            exposure_pipeline,
            cinema_accum_pipeline,
            taa_ubo,
            bloom_pre_ubo,
            bloom_down_ubos,
            bloom_up_ubos,
            ana_ubo_0,
            ana_ubo_1,
            comp_ubo,
            glass_ubo_0,
            glass_ubo_1,
            histogram_ubo,
            exposure_ubo,
            cinema_accum_ubo_add,
            cinema_accum_ubo_reset,
            histogram_buf,
            exposure_state_buf,
            cinema_accum_buf: None,
            cinema_accum_bgs: None,
            cinema_accum_dims: (0, 0),
            cinema_accum_samples: 0,
            cinema_idle_frames: 0,
            cur_taa_cam: None,
            prev_taa_cam: None,
            scene_rt: targets.scene_rt,
            taa_rts: targets.taa_rts,
            bloom_down_rts: targets.bloom_down_rts,
            bloom_up_rts: targets.bloom_up_rts,
            ana_rt_a: targets.ana_rt_a,
            ana_rt_b: targets.ana_rt_b,
            composite_rt: targets.composite_rt,
            glass_temp_rt: targets.glass_temp_rt,
            glass_backdrop_rt: targets.glass_backdrop_rt,
            taa_bgs: bgs.taa_bgs,
            bloom_pre_bgs: bgs.bloom_pre_bgs,
            bloom_down_bgs: bgs.bloom_down_bgs,
            bloom_up_bgs: bgs.bloom_up_bgs,
            ana_bg_0: bgs.ana_bg_0,
            ana_bg_1: bgs.ana_bg_1,
            comp_bgs: bgs.comp_bgs,
            glass_bg_0: bgs.glass_bg_0,
            glass_bg_1: bgs.glass_bg_1,
            blit_bg: bgs.blit_bg,
            histogram_bgs: bgs.histogram_bgs,
            exposure_bg,
            s_linear_clamp,
        };
        pipeline.write_size_invariant_ubos(queue);
        pipeline
    }

    fn write_size_invariant_ubos(&self, queue: &wgpu::Queue) {
        for i in 1..BLOOM_MIP_COUNT {
            let src = &self.bloom_down_rts[i - 1];
            let df: [f32; 4] = [
                1.0 / src.width as f32,
                1.0 / src.height as f32,
                if i == 1 { 1.0 } else { 0.0 },
                0.0,
            ];
            queue.write_buffer(&self.bloom_down_ubos[i], 0, bytemuck::cast_slice(&df));
        }
        self.write_bloom_upsample_ubos(queue, &self.last_tuning.unwrap_or_default());
        let gw = self.glass_backdrop_rt.width as f32;
        let gh = self.glass_backdrop_rt.height as f32;
        let g0: [f32; 4] = [1.0 / gw, 0.0, 1.0, 0.0];
        let g1: [f32; 4] = [0.0, 1.0 / gh, 1.25, 0.0];
        queue.write_buffer(&self.glass_ubo_0, 0, bytemuck::cast_slice(&g0));
        queue.write_buffer(&self.glass_ubo_1, 0, bytemuck::cast_slice(&g1));
    }

    fn write_bloom_upsample_ubos(&self, queue: &wgpu::Queue, tuning: &PostTuning) {
        for i in 0..(BLOOM_MIP_COUNT - 1) {
            let low_src = if i == BLOOM_MIP_COUNT - 2 {
                &self.bloom_down_rts[i + 1]
            } else {
                &self.bloom_up_rts[i + 1]
            };
            let uf: [f32; 4] = [
                1.0 / low_src.width as f32,
                1.0 / low_src.height as f32,
                tuning.upsample_radius,
                tuning.upsample_weight,
            ];
            queue.write_buffer(&self.bloom_up_ubos[i], 0, bytemuck::cast_slice(&uf));
        }
    }

    pub fn reset_accumulation(&mut self, hard: bool) {
        self.sample_count = 0;
        self.post_dirty = true;
        if hard {
            self.hard_reset = true;
            self.prev_taa_cam = None;
        }
    }

    pub fn set_camera_frame(&mut self, cam: Option<TaaCameraFrame>) {
        self.cur_taa_cam = cam.filter(TaaCameraFrame::is_finite);
    }

    pub fn reset_reprojection(&mut self) {
        self.prev_taa_cam = None;
    }

    pub fn release_cinema_accum(&mut self) {
        self.cinema_accum_bgs = None;
        self.cinema_accum_buf = None;
        self.cinema_accum_dims = (0, 0);
        self.cinema_accum_samples = 0;
        self.cinema_idle_frames = 0;
    }

    pub fn cinema_accum_samples(&self) -> u32 {
        self.cinema_accum_samples
    }

    pub fn cinema_accum_buffer(&self) -> Option<&wgpu::Buffer> {
        self.cinema_accum_buf.as_ref()
    }

    fn ensure_cinema_accum(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let w = self.render_width.max(1);
        let h = self.render_height.max(1);
        if self.cinema_accum_buf.is_some()
            && self.cinema_accum_bgs.is_some()
            && self.cinema_accum_dims == (w, h)
        {
            return true;
        }

        let byte_size = (w as u64) * (h as u64) * 16;
        let limits = device.limits();
        let max_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if byte_size == 0 || byte_size > max_bytes {
            self.release_cinema_accum();
            return false;
        }

        self.release_cinema_accum();
        let accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("cinema-accum-buf-{w}x{h}")),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let ubo_add = CinemaAccumUniforms {
            dims_reset_pad: [w, h, 0, 0],
        };
        let ubo_reset = CinemaAccumUniforms {
            dims_reset_pad: [w, h, 1, 0],
        };
        queue.write_buffer(&self.cinema_accum_ubo_add, 0, bytemuck::bytes_of(&ubo_add));
        queue.write_buffer(
            &self.cinema_accum_ubo_reset,
            0,
            bytemuck::bytes_of(&ubo_reset),
        );

        let make_bg = |write_idx: usize, reset: bool| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!(
                    "cinema-accum-bg-{write_idx}-{}",
                    if reset { "reset" } else { "add" }
                )),
                layout: &self.cinema_accum_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: if reset {
                            self.cinema_accum_ubo_reset.as_entire_binding()
                        } else {
                            self.cinema_accum_ubo_add.as_entire_binding()
                        },
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.scene_rt.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: accum_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.taa_rts[write_idx].view),
                    },
                ],
            })
        };

        let bgs = [
            [make_bg(0, false), make_bg(0, true)],
            [make_bg(1, false), make_bg(1, true)],
        ];
        self.cinema_accum_buf = Some(accum_buf);
        self.cinema_accum_bgs = Some(bgs);
        self.cinema_accum_dims = (w, h);
        true
    }

    pub fn encode_cinema_accum(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        reset: bool,
    ) -> bool {
        self.encode_cinema_accum_timed(device, queue, encoder, reset, None)
    }

    pub fn encode_cinema_accum_timed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        reset: bool,
        profiler: Option<&mut GpuPassProfiler>,
    ) -> bool {
        if !self.ensure_cinema_accum(device, queue) {
            return false;
        }
        let effective_reset = reset || self.cinema_accum_samples == 0;
        let bg_idx = if effective_reset { 1 } else { 0 };
        let Some(bgs) = &self.cinema_accum_bgs else {
            return false;
        };
        let ts = profiler.and_then(|p| p.compute_timestamp_writes_for(PassCategory::Taa));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cinema-accum"),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&self.cinema_accum_pipeline);
            pass.set_bind_group(0, &bgs[self.taa_write_idx][bg_idx], &[]);
            pass.dispatch_workgroups(
                self.render_width.div_ceil(16),
                self.render_height.div_ceil(16),
                1,
            );
        }

        self.cinema_accum_samples = if effective_reset {
            1
        } else {
            self.cinema_accum_samples.saturating_add(1)
        };
        self.cinema_idle_frames = 0;
        std::mem::swap(&mut self.taa_read_idx, &mut self.taa_write_idx);
        true
    }

    pub fn mark_post_dirty(&mut self) {
        self.post_dirty = true;
    }

    pub fn set_auto_exposure(&mut self, enabled: bool) {
        if self.auto_exposure != enabled {
            self.auto_exposure = enabled;
            if enabled {
                self.auto_exposure_snap = true;
            } else {
                self.last_adapt_instant = None;
            }
            self.post_dirty = true;
        }
    }

    pub fn set_exposure_ev_bias(&mut self, ev_bias: f32) {
        let clamped = ev_bias.clamp(-3.0, 3.0);
        if (self.exposure_ev_bias - clamped).abs() > 1e-5 {
            self.exposure_ev_bias = clamped;
            self.post_dirty = true;
        }
    }

    pub fn exposure_state_buffer(&self) -> &wgpu::Buffer {
        &self.exposure_state_buf
    }

    pub fn encode_auto_exposure_step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        snap: bool,
    ) {
        self.encode_auto_exposure_step_timed(queue, encoder, dt, snap, None);
    }

    fn encode_auto_exposure_step_timed(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        snap: bool,
        mut profiler: Option<&mut GpuPassProfiler>,
    ) {
        let src = &self.taa_rts[self.taa_read_idx];
        let hist_ubo = HistogramUniforms {
            dims_log_range: [
                src.width as f32,
                src.height as f32,
                AUTO_EXP_MIN_LOG_LUM,
                1.0 / AUTO_EXP_LOG_LUM_RANGE,
            ],
        };
        queue.write_buffer(&self.histogram_ubo, 0, bytemuck::bytes_of(&hist_ubo));

        let exp_ubo = ExposureUniforms {
            log_range_low_high: [
                AUTO_EXP_MIN_LOG_LUM,
                AUTO_EXP_LOG_LUM_RANGE,
                AUTO_EXP_LOW_PERCENTILE,
                AUTO_EXP_HIGH_PERCENTILE,
            ],
            key_dt_tau: [
                AUTO_EXP_KEY_VALUE,
                dt,
                AUTO_EXP_SPEED_BRIGHT,
                AUTO_EXP_SPEED_DARK,
            ],
            min_max_reset_pad: [
                AUTO_EXP_MIN_EXPOSURE,
                AUTO_EXP_MAX_EXPOSURE,
                if snap { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        queue.write_buffer(&self.exposure_ubo, 0, bytemuck::bytes_of(&exp_ubo));

        encoder.clear_buffer(&self.histogram_buf, 0, None);

        {
            let ts_hist = profiler
                .as_deref_mut()
                .and_then(|p| p.compute_timestamp_writes_for(PassCategory::Composite));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("auto-exposure-histogram"),
                timestamp_writes: ts_hist,
            });
            pass.set_pipeline(&self.histogram_pipeline);
            pass.set_bind_group(0, &self.histogram_bgs[self.taa_read_idx], &[]);
            pass.dispatch_workgroups(src.width.div_ceil(16), src.height.div_ceil(16), 1);
        }

        {
            let ts_exp = profiler
                .and_then(|p| p.compute_timestamp_writes_for(PassCategory::Composite));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("auto-exposure-adapt"),
                timestamp_writes: ts_exp,
            });
            pass.set_pipeline(&self.exposure_pipeline);
            pass.set_bind_group(0, &self.exposure_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        window_width: u32,
        window_height: u32,
        scale_factor: f32,
        max_render_dpr: f32,
        resolution_scale: f32,
    ) -> bool {
        let win_w = window_width.max(1);
        let win_h = window_height.max(1);
        let dpr = scale_factor.max(1.0);
        let cap = max_render_dpr.max(1.0);
        let scale = resolution_scale.clamp(0.25, 1.0);
        let (next_rw, next_rh) = compute_render_dims(win_w, win_h, dpr, cap, scale);

        if next_rw == self.render_width
            && next_rh == self.render_height
            && win_w == self.window_width
            && win_h == self.window_height
            && (dpr - self.scale_factor).abs() < 1e-4
            && (cap - self.max_render_dpr).abs() < 1e-4
            && (scale - self.resolution_scale).abs() < 1e-4
        {
            return false;
        }

        self.render_width = next_rw;
        self.render_height = next_rh;
        self.window_width = win_w;
        self.window_height = win_h;
        self.scale_factor = dpr;
        self.max_render_dpr = cap;
        self.resolution_scale = scale;

        let targets = create_targets(
            device,
            queue,
            self.scene_hdr_format,
            self.scene_storage_required,
            self.hdr_format,
            self.composite_format,
            next_rw,
            next_rh,
            win_w,
            win_h,
        );
        let bgs = create_bind_groups(
            device,
            &self.taa_bgl,
            &self.single_src_post_bgl,
            &self.bloom_sampled_compute_bgl,
            &self.bloom_up_compute_bgl,
            &self.ana_compute_bgl,
            &self.comp_bgl,
            &self.blit_bgl,
            &self.histogram_bgl,
            &self.s_linear_clamp,
            &self.taa_ubo,
            &self.bloom_pre_ubo,
            &self.bloom_down_ubos,
            &self.bloom_up_ubos,
            &self.ana_ubo_0,
            &self.ana_ubo_1,
            &self.comp_ubo,
            &self.glass_ubo_0,
            &self.glass_ubo_1,
            &self.histogram_ubo,
            &self.histogram_buf,
            &self.exposure_state_buf,
            &targets,
        );

        self.scene_rt = targets.scene_rt;
        self.taa_rts = targets.taa_rts;
        self.bloom_down_rts = targets.bloom_down_rts;
        self.bloom_up_rts = targets.bloom_up_rts;
        self.ana_rt_a = targets.ana_rt_a;
        self.ana_rt_b = targets.ana_rt_b;
        self.composite_rt = targets.composite_rt;
        self.glass_temp_rt = targets.glass_temp_rt;
        self.glass_backdrop_rt = targets.glass_backdrop_rt;

        self.taa_bgs = bgs.taa_bgs;
        self.bloom_pre_bgs = bgs.bloom_pre_bgs;
        self.bloom_down_bgs = bgs.bloom_down_bgs;
        self.bloom_up_bgs = bgs.bloom_up_bgs;
        self.ana_bg_0 = bgs.ana_bg_0;
        self.ana_bg_1 = bgs.ana_bg_1;
        self.comp_bgs = bgs.comp_bgs;
        self.glass_bg_0 = bgs.glass_bg_0;
        self.glass_bg_1 = bgs.glass_bg_1;
        self.blit_bg = bgs.blit_bg;
        self.histogram_bgs = bgs.histogram_bgs;

        self.last_tuning = None;
        self.glass_blur_dirty = true;
        self.release_cinema_accum();
        self.write_size_invariant_ubos(queue);
        self.reset_accumulation(true);
        true
    }

    pub fn set_scene_storage_required(&mut self, device: &wgpu::Device, required: bool) {
        if self.scene_storage_required == required {
            return;
        }
        self.scene_storage_required = required;
        let effective_scene_fmt = if required {
            wgpu::TextureFormat::Rgba16Float
        } else {
            self.scene_hdr_format
        };
        let extra_usage = wgpu::TextureUsages::COPY_DST
            | if required {
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::empty()
            };
        self.scene_rt = RenderTarget::new(
            device,
            "scene-rt",
            self.render_width,
            self.render_height,
            effective_scene_fmt,
            extra_usage,
        );
        self.taa_bgs = std::array::from_fn(|read_idx| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("taa-bg-{read_idx}")),
                layout: &self.taa_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.taa_ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.scene_rt.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.taa_rts[read_idx].view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.s_linear_clamp),
                    },
                ],
            })
        });
        self.release_cinema_accum();
        self.reset_accumulation(true);
    }

    /// Computes whether the primary raytrace pass should run this frame, and if so returns
    /// `(jitter_x, jitter_y, blend_factor, is_progressive)` and increments `frame_index`/`sample_count`.
    /// Returns `run_raytrace = false` if progressive accumulation reached `max_samples` (only regrade if `post_dirty`).
    pub fn plan_frame(&mut self, params: &PostFrameParams) -> FramePlan {
        self.plan_frame_with_max_samples(params, MAX_PROGRESSIVE_SAMPLES)
    }

    pub fn plan_frame_with_max_samples(
        &mut self,
        params: &PostFrameParams,
        max_samples: u32,
    ) -> FramePlan {
        let cap = max_samples.max(1);
        let is_progressive = params.paused && !params.camera_moved;
        if is_progressive != self.was_progressive {
            self.sample_count = 0;
            self.was_progressive = is_progressive;
            self.post_dirty = true;
        }
        if params.camera_moved {
            self.post_dirty = true;
        }

        if is_progressive {
            if self.sample_count < cap {
                self.frame_index = self.frame_index.wrapping_add(1);
                self.sample_count += 1;
                let jitter_x = if self.sample_count == 1 {
                    0.0
                } else {
                    halton(self.sample_count, 2) - 0.5
                };
                let jitter_y = if self.sample_count == 1 {
                    0.0
                } else {
                    halton(self.sample_count, 3) - 0.5
                };
                let blend_factor = if self.hard_reset {
                    1.0
                } else {
                    1.0 / self.sample_count as f32
                };
                self.hard_reset = false;
                FramePlan {
                    run_raytrace: true,
                    run_post: true,
                    jitter: [jitter_x, jitter_y],
                    blend_factor,
                    is_progressive: true,
                }
            } else if self.post_dirty {
                FramePlan {
                    run_raytrace: false,
                    run_post: true,
                    jitter: [0.0, 0.0],
                    blend_factor: 0.0,
                    is_progressive: true,
                }
            } else {
                FramePlan {
                    run_raytrace: false,
                    run_post: false,
                    jitter: [0.0, 0.0],
                    blend_factor: 0.0,
                    is_progressive: true,
                }
            }
        } else {
            self.frame_index = self.frame_index.wrapping_add(1);
            let blend_factor = if self.hard_reset || self.sample_count == 0 {
                self.sample_count = 1;
                self.hard_reset = false;
                1.0
            } else if params.camera_moved {
                self.sample_count = 1;
                0.28
            } else {
                self.sample_count = (self.sample_count + 1).min(16);
                0.14
            };
            let jitter_idx = (self.frame_index % 16) + 1;
            let (jitter_x, jitter_y) = if blend_factor >= 0.999 {
                (0.0, 0.0)
            } else {
                (halton(jitter_idx, 2) - 0.5, halton(jitter_idx, 3) - 0.5)
            };
            FramePlan {
                run_raytrace: true,
                run_post: true,
                jitter: [jitter_x, jitter_y],
                blend_factor,
                is_progressive: false,
            }
        }
    }

    pub fn encode_taa(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        plan: &FramePlan,
    ) {
        self.encode_taa_timed(device, queue, encoder, plan, None);
    }

    pub fn encode_taa_timed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        plan: &FramePlan,
        mut profiler: Option<&mut GpuPassProfiler>,
    ) {
        if plan.is_progressive {
            if self.encode_cinema_accum_timed(
                device,
                queue,
                encoder,
                plan.blend_factor >= 0.999,
                profiler.as_deref_mut(),
            ) {
                self.prev_taa_cam = self.cur_taa_cam;
                return;
            }
        } else {
            self.cinema_accum_samples = 0;
            if self.cinema_accum_buf.is_some() {
                self.cinema_idle_frames = self.cinema_idle_frames.saturating_add(1);
                if self.cinema_idle_frames >= 120 {
                    self.release_cinema_accum();
                }
            }
        }

        let ubo = compute_taa_uniforms(
            self.render_width,
            self.render_height,
            plan.blend_factor,
            plan.is_progressive,
            self.cur_taa_cam,
            self.prev_taa_cam,
        );
        queue.write_buffer(&self.taa_ubo, 0, bytemuck::bytes_of(&ubo));

        let output_view = &self.taa_rts[self.taa_write_idx].view;
        let bg = &self.taa_bgs[self.taa_read_idx];
        let ts = profiler.and_then(|p| p.timestamp_writes_for(PassCategory::Taa));
        run_fs_pass_timed(encoder, "taa-pass", output_view, &self.taa_pipeline, bg, ts);

        std::mem::swap(&mut self.taa_read_idx, &mut self.taa_write_idx);
        self.prev_taa_cam = self.cur_taa_cam;
    }

    pub fn encode_post_and_composite(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &PostFrameParams,
        update_glass_blur: bool,
    ) {
        self.encode_post_and_composite_timed(queue, encoder, params, update_glass_blur, None);
    }

    pub fn encode_post_and_composite_timed(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &PostFrameParams,
        update_glass_blur: bool,
        mut profiler: Option<&mut GpuPassProfiler>,
    ) {
        let tuning = &params.tuning;
        let need_bloom = params.bloom_intensity > 0.001;
        let need_ana = params.anamorphic_intensity > 0.001;

        let tuning_changed = self.last_tuning != Some(params.tuning);
        if need_bloom || need_ana {
            if tuning_changed {
                let pre_ubo = BloomPrefilterUniforms {
                    texel_thresh_knee: [
                        1.0 / self.render_width as f32,
                        1.0 / self.render_height as f32,
                        tuning.bloom_threshold,
                        tuning.bloom_knee,
                    ],
                    clamp_max_pad: [tuning.bloom_clamp, 0.0, 0.0, 0.0],
                };
                queue.write_buffer(&self.bloom_pre_ubo, 0, bytemuck::bytes_of(&pre_ubo));

                let src0 = &self.bloom_down_rts[1];
                let a0 = AnamorphicUniforms {
                    texel_thresh_spread: [
                        1.0 / src0.width as f32,
                        1.0 / src0.height as f32,
                        tuning.ana_threshold,
                        1.05,
                    ],
                    pass_pad: [0.0; 4],
                    tint_inner_edge: [
                        tuning.ana_inner_tint[0],
                        tuning.ana_inner_tint[1],
                        tuning.ana_inner_tint[2],
                        tuning.ana_edge_start,
                    ],
                    tint_outer_mix: [
                        tuning.ana_outer_tint[0],
                        tuning.ana_outer_tint[1],
                        tuning.ana_outer_tint[2],
                        tuning.ana_mix_weight,
                    ],
                };
                queue.write_buffer(&self.ana_ubo_0, 0, bytemuck::bytes_of(&a0));

                let a1 = AnamorphicUniforms {
                    texel_thresh_spread: [
                        1.0 / self.ana_rt_a.width as f32,
                        1.0 / self.ana_rt_a.height as f32,
                        0.0,
                        1.15,
                    ],
                    pass_pad: [1.0, 0.0, 0.0, 0.0],
                    tint_inner_edge: a0.tint_inner_edge,
                    tint_outer_mix: a0.tint_outer_mix,
                };
                queue.write_buffer(&self.ana_ubo_1, 0, bytemuck::bytes_of(&a1));
                self.write_bloom_upsample_ubos(queue, tuning);
                self.last_tuning = Some(params.tuning);
            }

            let ts_bloom = profiler
                .as_deref_mut()
                .and_then(|p| p.compute_timestamp_writes_for(PassCategory::Bloom));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bloom-and-anamorphic"),
                timestamp_writes: ts_bloom,
            });

            // 1. Bloom prefilter
            let pre_dst = &self.bloom_down_rts[0];
            pass.set_pipeline(&self.bloom_pre_pipeline);
            pass.set_bind_group(0, &self.bloom_pre_bgs[self.taa_read_idx], &[]);
            pass.dispatch_workgroups(pre_dst.width.div_ceil(8), pre_dst.height.div_ceil(8), 1);

            // 2. 6-level Jimenez 13-tap Downsample Chain
            let max_down = if need_bloom { BLOOM_MIP_COUNT - 1 } else { 1 };
            for i in 1..=max_down {
                let dst = &self.bloom_down_rts[i];
                if let Some(bg) = &self.bloom_down_bgs[i] {
                    pass.set_pipeline(&self.bloom_down_pipeline);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(dst.width.div_ceil(8), dst.height.div_ceil(8), 1);
                }
            }

            // 3. 9-tap tent upsample chain
            if need_bloom {
                for i in (0..=(BLOOM_MIP_COUNT - 2)).rev() {
                    let dst = &self.bloom_up_rts[i];
                    pass.set_pipeline(&self.bloom_up_pipeline);
                    pass.set_bind_group(0, &self.bloom_up_bgs[i], &[]);
                    pass.dispatch_workgroups(dst.width.div_ceil(16), dst.height.div_ceil(16), 1);
                }
            }

            // 4. 2-pass horizontal anamorphic optical streak
            if need_ana {
                pass.set_pipeline(&self.ana_pipeline);
                pass.set_bind_group(0, &self.ana_bg_0, &[]);
                pass.dispatch_workgroups(self.ana_rt_a.width.div_ceil(64), self.ana_rt_a.height, 1);

                pass.set_bind_group(0, &self.ana_bg_1, &[]);
                pass.dispatch_workgroups(self.ana_rt_b.width.div_ceil(64), self.ana_rt_b.height, 1);
            }
        }

        // 4.5 Auto-Exposure Histogram + Eye Adaptation (when enabled)
        if self.auto_exposure {
            let now = Instant::now();
            let dt = match self.last_adapt_instant {
                Some(prev) => now.duration_since(prev).as_secs_f32().clamp(0.0, 0.1),
                None => 1.0 / 60.0,
            };
            self.last_adapt_instant = Some(now);
            let snap = self.auto_exposure_snap;
            self.auto_exposure_snap = false;
            self.encode_auto_exposure_step_timed(
                queue,
                encoder,
                dt,
                snap,
                profiler.as_deref_mut(),
            );
        } else {
            self.last_adapt_instant = None;
        }

        // 5. AgX Composite -> composite_rt (Rgba8Unorm)
        let comp_ubo = CompositeUniforms {
            res_exposure_bloom: [
                self.render_width as f32,
                self.render_height as f32,
                params.exposure,
                params.bloom_intensity,
            ],
            ana_time_frame_pad: [
                params.anamorphic_intensity,
                params.sim_time,
                (self.frame_index & 255) as f32,
                0.0,
            ],
            weights_pad: [
                tuning.bloom_weight,
                tuning.ana_weight,
                if self.auto_exposure { 1.0 } else { 0.0 },
                if self.auto_exposure {
                    self.exposure_ev_bias.exp2()
                } else {
                    1.0
                },
            ],
        };
        queue.write_buffer(&self.comp_ubo, 0, bytemuck::bytes_of(&comp_ubo));
        let ts_comp = profiler.and_then(|p| p.timestamp_writes_for(PassCategory::Composite));
        run_fs_pass_timed(
            encoder,
            "composite-pass",
            &self.composite_rt.view,
            &self.comp_pipeline,
            &self.comp_bgs[self.taa_read_idx],
            ts_comp,
        );

        self.post_dirty = false;

        if update_glass_blur {
            self.encode_glass_blur(encoder);
        } else {
            self.glass_blur_dirty = true;
        }
    }

    pub fn encode_glass_blur(&mut self, encoder: &mut wgpu::CommandEncoder) {
        run_fs_pass(
            encoder,
            "glass-blur-h",
            &self.glass_temp_rt.view,
            &self.glass_blur_pipeline,
            &self.glass_bg_0,
        );
        run_fs_pass(
            encoder,
            "glass-blur-v",
            &self.glass_backdrop_rt.view,
            &self.glass_blur_pipeline,
            &self.glass_bg_1,
        );
        self.glass_blur_dirty = false;
    }

    pub fn draw_blit_into_pass(&self, rpass: &mut wgpu::RenderPass<'_>) {
        rpass.set_pipeline(&self.blit_pipeline);
        rpass.set_bind_group(0, &self.blit_bg, &[]);
        rpass.draw(0..3, 0..1);
    }

    pub fn encode_blit_to_target(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
    ) {
        run_fs_pass(
            encoder,
            "blit-composite",
            target_view,
            &self.blit_pipeline,
            &self.blit_bg,
        );
    }
}

pub struct FramePlan {
    pub run_raytrace: bool,
    pub run_post: bool,
    pub jitter: [f32; 2],
    pub blend_factor: f32,
    pub is_progressive: bool,
}

fn compute_render_dims(
    window_width: u32,
    window_height: u32,
    scale_factor: f32,
    max_render_dpr: f32,
    scale: f32,
) -> (u32, u32) {
    let dpr = scale_factor.max(1.0);
    let cap = max_render_dpr.max(1.0);
    let dpr_scale = if dpr > cap { cap / dpr } else { 1.0 };
    let eff = (scale.clamp(0.25, 1.0) * dpr_scale).clamp(0.2, 1.0);
    let rw = ((window_width as f32) * eff).round().max(64.0) as u32;
    let rh = ((window_height as f32) * eff).round().max(64.0) as u32;
    (rw, rh)
}

struct Targets {
    scene_rt: RenderTarget,
    taa_rts: [RenderTarget; 2],
    bloom_down_rts: Vec<RenderTarget>,
    bloom_up_rts: Vec<RenderTarget>,
    ana_rt_a: RenderTarget,
    ana_rt_b: RenderTarget,
    composite_rt: RenderTarget,
    glass_temp_rt: RenderTarget,
    glass_backdrop_rt: RenderTarget,
}

#[allow(clippy::too_many_arguments)]
fn create_targets(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene_hdr_format: wgpu::TextureFormat,
    scene_storage_required: bool,
    taa_hdr_format: wgpu::TextureFormat,
    composite_format: wgpu::TextureFormat,
    render_w: u32,
    render_h: u32,
    win_w: u32,
    win_h: u32,
) -> Targets {
    let effective_scene_fmt = if scene_storage_required {
        wgpu::TextureFormat::Rgba16Float
    } else {
        scene_hdr_format
    };
    let scene_extra_usage = wgpu::TextureUsages::COPY_DST
        | if scene_storage_required {
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
        } else {
            wgpu::TextureUsages::empty()
        };
    let scene_rt = RenderTarget::new(
        device,
        "scene-rt",
        render_w,
        render_h,
        effective_scene_fmt,
        scene_extra_usage,
    );
    let taa_rts = [
        RenderTarget::new(
            device,
            "taa-rt-0",
            render_w,
            render_h,
            taa_hdr_format,
            wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        ),
        RenderTarget::new(
            device,
            "taa-rt-1",
            render_w,
            render_h,
            taa_hdr_format,
            wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        ),
    ];

    let mut bloom_down_rts = Vec::with_capacity(BLOOM_MIP_COUNT);
    let mut bloom_up_rts = Vec::with_capacity(BLOOM_MIP_COUNT - 1);
    let mut mip_w = (render_w >> 1).max(1);
    let mut mip_h = (render_h >> 1).max(1);
    for i in 0..BLOOM_MIP_COUNT {
        bloom_down_rts.push(RenderTarget::new(
            device,
            &format!("bloom-down-{i}"),
            mip_w,
            mip_h,
            taa_hdr_format,
            wgpu::TextureUsages::STORAGE_BINDING,
        ));
        if i < BLOOM_MIP_COUNT - 1 {
            let up_extra = if i == 0 {
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::STORAGE_BINDING
            };
            bloom_up_rts.push(RenderTarget::new(
                device,
                &format!("bloom-up-{i}"),
                mip_w,
                mip_h,
                taa_hdr_format,
                up_extra,
            ));
        }
        mip_w = (mip_w >> 1).max(1);
        mip_h = (mip_h >> 1).max(1);
    }

    let ana_w = (render_w >> 2).max(1);
    let ana_h = (render_h >> 2).max(1);
    let ana_rt_a = RenderTarget::new(
        device,
        "ana-rt-a",
        ana_w,
        ana_h,
        taa_hdr_format,
        wgpu::TextureUsages::STORAGE_BINDING,
    );
    let ana_rt_b = RenderTarget::new(
        device,
        "ana-rt-b",
        ana_w,
        ana_h,
        taa_hdr_format,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );

    let composite_rt = RenderTarget::new(
        device,
        "composite-rt",
        render_w,
        render_h,
        composite_format,
        wgpu::TextureUsages::COPY_SRC,
    );

    let glass_w = (win_w / 4).max(64);
    let glass_h = (win_h / 4).max(64);
    let glass_temp_rt = RenderTarget::new(
        device,
        "glass-temp-rt",
        glass_w,
        glass_h,
        composite_format,
        wgpu::TextureUsages::empty(),
    );
    let glass_backdrop_rt = RenderTarget::new(
        device,
        "glass-backdrop-rt",
        glass_w,
        glass_h,
        composite_format,
        wgpu::TextureUsages::empty(),
    );

    // Clear taa_rts, bloom_up_rts[0], ana_rt_b, composite_rt, glass_backdrop_rt once on resize
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("clear-rts"),
    });
    for view in [
        &taa_rts[0].view,
        &taa_rts[1].view,
        &bloom_up_rts[0].view,
        &ana_rt_b.view,
        &composite_rt.view,
        &glass_backdrop_rt.view,
    ] {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clear-rt"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    queue.submit([encoder.finish()]);

    Targets {
        scene_rt,
        taa_rts,
        bloom_down_rts,
        bloom_up_rts,
        ana_rt_a,
        ana_rt_b,
        composite_rt,
        glass_temp_rt,
        glass_backdrop_rt,
    }
}

struct BindGroups {
    taa_bgs: [wgpu::BindGroup; 2],
    bloom_pre_bgs: [wgpu::BindGroup; 2],
    bloom_down_bgs: Vec<Option<wgpu::BindGroup>>,
    bloom_up_bgs: Vec<wgpu::BindGroup>,
    ana_bg_0: wgpu::BindGroup,
    ana_bg_1: wgpu::BindGroup,
    comp_bgs: [wgpu::BindGroup; 2],
    glass_bg_0: wgpu::BindGroup,
    glass_bg_1: wgpu::BindGroup,
    blit_bg: wgpu::BindGroup,
    histogram_bgs: [wgpu::BindGroup; 2],
}

#[allow(clippy::too_many_arguments)]
fn create_bind_groups(
    device: &wgpu::Device,
    taa_bgl: &wgpu::BindGroupLayout,
    single_src_bgl: &wgpu::BindGroupLayout,
    bloom_sampled_compute_bgl: &wgpu::BindGroupLayout,
    bloom_up_compute_bgl: &wgpu::BindGroupLayout,
    ana_compute_bgl: &wgpu::BindGroupLayout,
    comp_bgl: &wgpu::BindGroupLayout,
    blit_bgl: &wgpu::BindGroupLayout,
    histogram_bgl: &wgpu::BindGroupLayout,
    s_linear: &wgpu::Sampler,
    taa_ubo: &wgpu::Buffer,
    bloom_pre_ubo: &wgpu::Buffer,
    bloom_down_ubos: &[wgpu::Buffer],
    bloom_up_ubos: &[wgpu::Buffer],
    ana_ubo_0: &wgpu::Buffer,
    ana_ubo_1: &wgpu::Buffer,
    comp_ubo: &wgpu::Buffer,
    glass_ubo_0: &wgpu::Buffer,
    glass_ubo_1: &wgpu::Buffer,
    histogram_ubo: &wgpu::Buffer,
    histogram_buf: &wgpu::Buffer,
    exposure_state_buf: &wgpu::Buffer,
    t: &Targets,
) -> BindGroups {
    let make_taa_bg = |read_idx: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("taa-bg-{read_idx}")),
            layout: taa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: taa_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.scene_rt.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&t.taa_rts[read_idx].view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(s_linear),
                },
            ],
        })
    };

    let make_bloom_pre_bg = |read_idx: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("bloom-pre-bg-{read_idx}")),
            layout: bloom_sampled_compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bloom_pre_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.taa_rts[read_idx].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(s_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_down_rts[0].view),
                },
            ],
        })
    };

    let make_comp_bg = |read_idx: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("comp-bg-{read_idx}")),
            layout: comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: comp_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.taa_rts[read_idx].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_up_rts[0].view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&t.ana_rt_b.view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(s_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: exposure_state_buf.as_entire_binding(),
                },
            ],
        })
    };

    let make_histogram_bg = |read_idx: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("histogram-bg-{read_idx}")),
            layout: histogram_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: histogram_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.taa_rts[read_idx].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: histogram_buf.as_entire_binding(),
                },
            ],
        })
    };

    let taa_bgs = [make_taa_bg(0), make_taa_bg(1)];
    let bloom_pre_bgs = [make_bloom_pre_bg(0), make_bloom_pre_bg(1)];
    let comp_bgs = [make_comp_bg(0), make_comp_bg(1)];
    let histogram_bgs = [make_histogram_bg(0), make_histogram_bg(1)];

    let mut bloom_down_bgs = vec![None];
    for (i, ubo) in bloom_down_ubos.iter().enumerate().skip(1) {
        bloom_down_bgs.push(Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("bloom-down-bg-{i}")),
            layout: bloom_sampled_compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_down_rts[i - 1].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(s_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_down_rts[i].view),
                },
            ],
        })));
    }

    let mut bloom_up_bgs = Vec::with_capacity(BLOOM_MIP_COUNT - 1);
    for (i, ubo) in bloom_up_ubos.iter().enumerate().take(BLOOM_MIP_COUNT - 1) {
        let low_src = if i == BLOOM_MIP_COUNT - 2 {
            &t.bloom_down_rts[i + 1].view
        } else {
            &t.bloom_up_rts[i + 1].view
        };
        let high_src = &t.bloom_down_rts[i].view;
        bloom_up_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("bloom-up-bg-{i}")),
            layout: bloom_up_compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(low_src),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(high_src),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&t.bloom_up_rts[i].view),
                },
            ],
        }));
    }

    let ana_bg_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ana-bg-0"),
        layout: ana_compute_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ana_ubo_0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&t.bloom_down_rts[1].view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&t.ana_rt_a.view),
            },
        ],
    });
    let ana_bg_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ana-bg-1"),
        layout: ana_compute_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ana_ubo_1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&t.ana_rt_a.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&t.ana_rt_b.view),
            },
        ],
    });

    let glass_bg_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glass-bg-0"),
        layout: single_src_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: glass_ubo_0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&t.composite_rt.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(s_linear),
            },
        ],
    });
    let glass_bg_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glass-bg-1"),
        layout: single_src_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: glass_ubo_1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&t.glass_temp_rt.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(s_linear),
            },
        ],
    });

    let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("blit-bg"),
        layout: blit_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&t.composite_rt.view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(s_linear),
            },
        ],
    });

    BindGroups {
        taa_bgs,
        bloom_pre_bgs,
        bloom_down_bgs,
        bloom_up_bgs,
        ana_bg_0,
        ana_bg_1,
        comp_bgs,
        glass_bg_0,
        glass_bg_1,
        blit_bg,
        histogram_bgs,
    }
}

pub fn run_fs_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    dst_view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    run_fs_pass_timed(encoder, label, dst_view, pipeline, bind_group, None);
}

pub fn run_fs_pass_timed(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    dst_view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: dst_view,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        depth_stencil_attachment: None,
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn ubo_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    ubo_stage_entry(binding, wgpu::ShaderStages::FRAGMENT)
}

fn ubo_stage_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex2d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn tex2d_compute_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn tex2d_compute_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_compute_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage_tex_write_entry(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

pub fn make_fs_pipe(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}-layout")),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn make_cs_pipe(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}-layout")),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}
