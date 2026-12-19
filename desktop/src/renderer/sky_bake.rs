use super::{SharedGpuAssets, VOLUME_SIZE, post};
use crate::{assets::sky, shaders};

impl SharedGpuAssets {
    fn bake_gpu_sky_with_mips(
        &mut self,
        universe: u32,
        label: &str,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        use wgpu::util::DeviceExt;

        let pipeline_cache = self.pipeline_cache.as_ref().map(|c| c.cache());
        let (sky_bake_bgl, sky_bake_pipeline) = self.sky_bake.get_or_insert_with(|| {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("sky-bake-wgsl"),
                    source: wgpu::ShaderSource::Wgsl(shaders::SKY_BAKE.into()),
                });
            let bgl = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("sky-bake-bgl"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                });
            let pipeline = post::make_fs_pipe_cached(
                &self.device,
                "sky-bake-pipe",
                &bgl,
                &shader,
                wgpu::TextureFormat::Rgba8Unorm,
                pipeline_cache,
            );
            (bgl, pipeline)
        });

        let mip_level_count = (width.max(height) as f32).log2().floor() as u32 + 1;
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let mip0_view = tex.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: 0,
            mip_level_count: Some(1),
            ..Default::default()
        });
        let ubo = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{label}-ubo")),
                contents: bytemuck::cast_slice(&[universe, 0u32, 0u32, 0u32]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}-bg")),
            layout: sky_bake_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            }],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&format!("{label}-bake-enc")),
            });
        post::run_fs_pass(
            &mut encoder,
            "sky-bake-pass",
            &mip0_view,
            sky_bake_pipeline,
            &bg,
        );

        for level in 1..mip_level_count {
            let src_view = tex.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level - 1,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let dst_view = tex.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let mip_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{label}-mip-{level}")),
                layout: &self.mipmap_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.s_linear_clamp),
                    },
                ],
            });
            post::run_fs_pass(
                &mut encoder,
                "sky-mipmap-pass",
                &dst_view,
                &self.mipmap_pipeline,
                &mip_bg,
            );
        }

        self.queue.submit([encoder.finish()]);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    pub fn ensure_procedural_sky_a(&mut self) -> bool {
        if self.proc_sky_ready {
            return false;
        }
        let (tex, view) = self.bake_gpu_sky_with_mips(0, "proc-sky-map", 2048, 1024);
        self.proc_sky_tex = tex;
        self.proc_sky_view = view;
        self.proc_sky_ready = true;
        true
    }

    pub fn ensure_exotic_sky_b(&mut self) -> &wgpu::TextureView {
        if self.exotic_sky_b_view.is_none() {
            let (tex, view) = self.bake_gpu_sky_with_mips(1, "exotic-nebula-b-map", 2048, 1024);
            self.exotic_sky_b_tex = Some(tex);
            self.exotic_sky_b_view = Some(view);
        }
        self.exotic_sky_b_view.as_ref().unwrap()
    }

    pub(super) fn install_sky_data(&mut self, real_img: &sky::RgbaImageData) {
        let (real_tex, real_view) = upload_rgba8_sky_with_mips(
            &self.device,
            &self.queue,
            &self.mipmap_bgl,
            &self.mipmap_pipeline,
            &self.s_linear_clamp,
            "real-sky-map",
            real_img,
        );
        self.real_sky_tex = Some(real_tex);
        self.real_sky_view = real_view;
        self.sky_map_loaded = true;
        self.sky_dimensions = (real_img.width, real_img.height);
    }
}

pub(super) fn bake_volume_noise(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline_cache: Option<&wgpu::PipelineCache>,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("volume-noise-3d"),
        size: wgpu::Extent3d {
            width: VOLUME_SIZE,
            height: VOLUME_SIZE,
            depth_or_array_layers: VOLUME_SIZE,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

    let noise_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("noise-bake-wgsl"),
        source: wgpu::ShaderSource::Wgsl(shaders::NOISE_BAKE.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("noise-bake-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba8Unorm,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("noise-bake-layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("noise-bake-pipe"),
        layout: Some(&layout),
        module: &noise_mod,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: pipeline_cache,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("noise-bake-bg"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&view),
        }],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("bake-3d-noise"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bake-3d-noise-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(
            VOLUME_SIZE.div_ceil(8),
            VOLUME_SIZE.div_ceil(8),
            VOLUME_SIZE.div_ceil(4),
        );
    }
    queue.submit([encoder.finish()]);
    (tex, view)
}

pub(super) fn upload_rgba8_sky_with_mips(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mipmap_bgl: &wgpu::BindGroupLayout,
    mipmap_pipeline: &wgpu::RenderPipeline,
    s_linear_clamp: &wgpu::Sampler,
    label: &str,
    img: &sky::RgbaImageData,
) -> (wgpu::Texture, wgpu::TextureView) {
    let mip_level_count = (img.width.max(img.height) as f32).log2().floor() as u32 + 1;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: img.width,
            height: img.height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &img.pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(img.width * 4),
            rows_per_image: Some(img.height),
        },
        wgpu::Extent3d {
            width: img.width,
            height: img.height,
            depth_or_array_layers: 1,
        },
    );

    if mip_level_count > 1 {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mipmap-gen"),
        });
        for level in 1..mip_level_count {
            let src_view = tex.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level - 1,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let dst_view = tex.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mipmap-bg"),
                layout: mipmap_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(s_linear_clamp),
                    },
                ],
            });
            post::run_fs_pass(&mut encoder, "mipmap-pass", &dst_view, mipmap_pipeline, &bg);
        }
        queue.submit([encoder.finish()]);
    }

    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}
