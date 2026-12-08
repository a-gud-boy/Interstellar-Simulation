use std::sync::mpsc;

pub fn optional_device_features(
    adapter: &wgpu::Adapter,
    include_timestamps: bool,
) -> wgpu::Features {
    let available = adapter.features();
    let mut required = wgpu::Features::empty();
    if available.contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
        required |= wgpu::Features::RG11B10UFLOAT_RENDERABLE;
    }
    if include_timestamps && available.contains(wgpu::Features::TIMESTAMP_QUERY) {
        required |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if available.contains(wgpu::Features::SHADER_F16) {
        required |= wgpu::Features::SHADER_F16;
    }
    required
}

pub fn request_device_with_fallback(
    adapter: &wgpu::Adapter,
    label: &str,
    include_timestamps: bool,
) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
    let make_desc = |features: wgpu::Features| wgpu::DeviceDescriptor {
        label: Some(label),
        required_features: features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    };

    let primary = optional_device_features(adapter, include_timestamps);
    match pollster::block_on(adapter.request_device(&make_desc(primary))) {
        Ok(pair) => Ok(pair),
        Err(first_err) => {
            let without_f16 = primary & !wgpu::Features::SHADER_F16;
            if primary.contains(wgpu::Features::SHADER_F16) {
                eprintln!(
                    "[wgpu] Device creation with SHADER_F16 failed ({first_err}); retrying without SHADER_F16"
                );
                if let Ok(pair) =
                    pollster::block_on(adapter.request_device(&make_desc(without_f16)))
                {
                    return Ok(pair);
                }
            }
            if !without_f16.is_empty() {
                eprintln!(
                    "[wgpu] Device creation with optional features {:?} failed ({first_err}); retrying with baseline features",
                    without_f16
                );
                return pollster::block_on(
                    adapter.request_device(&make_desc(wgpu::Features::empty())),
                );
            }
            Err(first_err)
        }
    }
}

pub fn format_adapter_label(info: &wgpu::AdapterInfo) -> String {
    let backend = match info.backend {
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Dx12 => "DX12",
        wgpu::Backend::Gl => "OpenGL",
        wgpu::Backend::BrowserWebGpu => "WebGPU",
        wgpu::Backend::Noop => "Noop",
    };
    if info.name.is_empty() {
        format!("Native wgpu · {backend}")
    } else {
        format!("Native wgpu · {backend} ({})", info.name)
    }
}

pub(super) fn make_standard_sim_bgl(
    device: &wgpu::Device,
    label: &str,
    with_tidal: bool,
) -> wgpu::BindGroupLayout {
    let stage = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
    let mut entries = vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: stage,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: stage,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: stage,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        tex2d_stage(3, stage),
        tex2d_stage(4, stage),
        wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: stage,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        tex2d_stage(6, stage),
        wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: stage,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        tex2d_stage(8, stage),
    ];

    if with_tidal {
        entries.push(tex2d_stage(9, stage));
    }

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

pub(super) fn make_wormhole_sim_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wormhole-sim-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            tex2d_compute(3),
            tex2d_compute(4),
            tex2d_compute(5),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            tex2d_compute(7),
        ],
    })
}

pub(super) fn tex2d_compute(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

pub(super) fn tex2d_frag(binding: u32) -> wgpu::BindGroupLayoutEntry {
    tex2d_stage(binding, wgpu::ShaderStages::FRAGMENT)
}

fn tex2d_stage(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

pub fn readback_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let unpadded_bytes_per_row = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("capture-staging"),
        size: (padded_bytes_per_row as u64) * (height as u64),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("capture-copy"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().expect("Failed to map readback buffer");

    let mapped = slice
        .get_mapped_range()
        .expect("Failed to get mapped buffer view");
    let mut out = vec![0u8; (width * height * 4) as usize];
    for y in 0..height as usize {
        let src_start = y * padded_bytes_per_row as usize;
        let dst_start = y * (width as usize * 4);
        out[dst_start..dst_start + (width as usize * 4)]
            .copy_from_slice(&mapped[src_start..src_start + (width as usize * 4)]);
    }
    drop(mapped);
    staging.unmap();
    out
}
