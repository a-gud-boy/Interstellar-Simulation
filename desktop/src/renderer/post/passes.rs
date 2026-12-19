use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(super) struct HistogramUniforms {
    pub(super) dims_log_range: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(super) struct ExposureUniforms {
    pub(super) log_range_low_high: [f32; 4],
    pub(super) key_dt_tau: [f32; 4],
    pub(super) min_max_reset_pad: [f32; 4],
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
pub(super) struct BloomPrefilterUniforms {
    pub(super) texel_thresh_knee: [f32; 4],
    pub(super) clamp_max_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(super) struct AnamorphicUniforms {
    pub(super) texel_thresh_spread: [f32; 4],
    pub(super) pass_pad: [f32; 4],
    pub(super) tint_inner_edge: [f32; 4],
    pub(super) tint_outer_mix: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(super) struct CompositeUniforms {
    pub(super) res_exposure_bloom: [f32; 4],
    pub(super) ana_time_frame_pad: [f32; 4],
    pub(super) weights_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(super) struct CinemaAccumUniforms {
    pub(super) dims_reset_pad: [u32; 4],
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

    pub(super) fn is_finite(&self) -> bool {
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

pub(super) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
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

pub(super) fn ubo_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    ubo_stage_entry(binding, wgpu::ShaderStages::FRAGMENT)
}

pub(super) fn ubo_stage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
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

pub(super) fn storage_entry(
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

pub(super) fn tex2d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

pub(super) fn tex2d_compute_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

pub(super) fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

pub(super) fn tex2d_compute_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

pub(super) fn sampler_compute_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

pub(super) fn storage_tex_write_entry(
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
    make_fs_pipe_cached(device, label, bgl, module, target_format, None)
}

pub fn make_fs_pipe_cached(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    cache: Option<&wgpu::PipelineCache>,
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
        cache,
    })
}

pub(super) fn make_cs_pipe(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    cache: Option<&wgpu::PipelineCache>,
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
        cache,
    })
}
