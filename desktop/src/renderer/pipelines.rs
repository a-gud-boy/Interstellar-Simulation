use std::sync::Arc;

use super::device::tex2d_frag;
use super::{SharedGpuAssets, SimBglKind, post};
use crate::{shaders, sims::SimId};

#[derive(Clone)]
pub struct WormholeComputePipelines {
    pub output_bgl: Arc<wgpu::BindGroupLayout>,
    pub primary: Arc<wgpu::ComputePipeline>,
    pub refine: Arc<wgpu::ComputePipeline>,
}

#[derive(Clone)]
pub struct LensClusterPipelines {
    pub bake_field_bgl: Arc<wgpu::BindGroupLayout>,
    pub bake_field_pipeline: Arc<wgpu::ComputePipeline>,
    pub splat_caustics_bgl: Arc<wgpu::BindGroupLayout>,
    pub splat_caustics_pipeline: Arc<wgpu::ComputePipeline>,
    pub resolve_caustics_bgl: Arc<wgpu::BindGroupLayout>,
    pub resolve_caustics_pipeline: Arc<wgpu::ComputePipeline>,
    pub extra_bgl: Arc<wgpu::BindGroupLayout>,
    pub render_pipeline: Arc<wgpu::RenderPipeline>,
}

#[derive(Clone)]
pub struct SupernovaPipelines {
    pub bake_bgl: Arc<wgpu::BindGroupLayout>,
    pub bake_pipeline: Arc<wgpu::ComputePipeline>,
    pub extra_bgl: Arc<wgpu::BindGroupLayout>,
    pub render_pipeline: Arc<wgpu::RenderPipeline>,
}

#[derive(Clone)]
pub struct StarflightPipelines {
    pub cull_bgl: Arc<wgpu::BindGroupLayout>,
    pub cull_pipeline: Arc<wgpu::ComputePipeline>,
    pub quad_bgl: Arc<wgpu::BindGroupLayout>,
    pub quad_pipeline: Arc<wgpu::RenderPipeline>,
    pub extra_bgl: Arc<wgpu::BindGroupLayout>,
    pub render_pipeline: Arc<wgpu::RenderPipeline>,
}

#[derive(Clone)]
pub struct BlackholePipelines {
    pub disk_sim_bgl: Arc<wgpu::BindGroupLayout>,
    pub disk_init_pipeline: Arc<wgpu::ComputePipeline>,
    pub disk_step_pipeline: Arc<wgpu::ComputePipeline>,
    pub s_disk_wrap: Arc<wgpu::Sampler>,
    pub group2_bgl: Arc<wgpu::BindGroupLayout>,
    pub primary_pipeline: Arc<wgpu::ComputePipeline>,
    pub refine_pipeline: Arc<wgpu::ComputePipeline>,
}

#[derive(Clone)]
pub struct PulsarPipelines {
    pub s_mag_clamp: Arc<wgpu::Sampler>,
    pub mag_bake_bgl: Arc<wgpu::BindGroupLayout>,
    pub mag_bake_pipeline: Arc<wgpu::ComputePipeline>,
    pub pwn_bgl: Arc<wgpu::BindGroupLayout>,
    pub pwn_init_pipeline: Arc<wgpu::ComputePipeline>,
    pub pwn_step_pipeline: Arc<wgpu::ComputePipeline>,
    pub pwn_clear_pipeline: Arc<wgpu::ComputePipeline>,
    pub pwn_splat_pipeline: Arc<wgpu::ComputePipeline>,
    pub pwn_resolve_pipeline: Arc<wgpu::ComputePipeline>,
    pub extra_bgl: Arc<wgpu::BindGroupLayout>,
    pub render_pipeline: Arc<wgpu::RenderPipeline>,
}

#[derive(Clone)]
pub struct WarpPipelines {
    pub bake_bgl: Arc<wgpu::BindGroupLayout>,
    pub bake_pipeline: Arc<wgpu::ComputePipeline>,
    pub reduce_bgl: Arc<wgpu::BindGroupLayout>,
    pub reduce_tiles_pipeline: Arc<wgpu::ComputePipeline>,
    pub reduce_final_pipeline: Arc<wgpu::ComputePipeline>,
    pub vol_bgl: Arc<wgpu::BindGroupLayout>,
    pub render_pipeline: Arc<wgpu::RenderPipeline>,
}

#[derive(Clone)]
pub struct TdePipelines {
    pub particles_bgl: Arc<wgpu::BindGroupLayout>,
    pub particles_init_pipeline: Arc<wgpu::ComputePipeline>,
    pub particles_step_pipeline: Arc<wgpu::ComputePipeline>,
    pub splat_clear_bgl: Arc<wgpu::BindGroupLayout>,
    pub splat_clear_pipeline: Arc<wgpu::ComputePipeline>,
    pub splat_deposit_bgl: Arc<wgpu::BindGroupLayout>,
    pub splat_deposit_pipeline: Arc<wgpu::ComputePipeline>,
    pub splat_resolve_bgl: Arc<wgpu::BindGroupLayout>,
    pub splat_resolve_pipeline: Arc<wgpu::ComputePipeline>,
    pub extra_bgl: Arc<wgpu::BindGroupLayout>,
    pub render_pipeline: Arc<wgpu::RenderPipeline>,
}

impl SharedGpuAssets {
    pub fn get_or_create_sim_pipeline(
        &mut self,
        id: SimId,
        label: &str,
        kind: SimBglKind,
        wgsl: &str,
    ) -> Arc<wgpu::RenderPipeline> {
        if let Some(existing) = self.sim_pipelines.get(&id) {
            return existing.clone();
        }
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("{label}-wgsl")),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let pipe = match kind {
            SimBglKind::Standard => Arc::new(post::make_fs_pipe_cached(
                &self.device,
                &format!("{label}-pipe"),
                &self.standard_sim_bgl,
                &shader,
                self.scene_hdr_format,
                self.wgpu_pipeline_cache(),
            )),
            SimBglKind::StandardWithProbe => {
                let layout = self
                    .device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(&format!("{label}-pipe-layout")),
                        bind_group_layouts: &[
                            Some(&self.standard_sim_bgl),
                            Some(self.cursor_probe.bgl()),
                        ],
                        immediate_size: 0,
                    });
                Arc::new(
                    self.device
                        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                            label: Some(&format!("{label}-pipe")),
                            layout: Some(&layout),
                            vertex: wgpu::VertexState {
                                module: &shader,
                                entry_point: Some("vs_main"),
                                compilation_options: Default::default(),
                                buffers: &[],
                            },
                            fragment: Some(wgpu::FragmentState {
                                module: &shader,
                                entry_point: Some("fs_main"),
                                compilation_options: Default::default(),
                                targets: &[Some(wgpu::ColorTargetState {
                                    format: self.scene_hdr_format,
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
                            cache: self.wgpu_pipeline_cache(),
                        }),
                )
            }
            SimBglKind::Binary => {
                let layout = self
                    .device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(&format!("{label}-pipe-layout")),
                        bind_group_layouts: &[
                            Some(&self.binary_sim_bgl),
                            Some(self.cursor_probe.bgl()),
                        ],
                        immediate_size: 0,
                    });
                Arc::new(
                    self.device
                        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                            label: Some(&format!("{label}-pipe")),
                            layout: Some(&layout),
                            vertex: wgpu::VertexState {
                                module: &shader,
                                entry_point: Some("vs_main"),
                                compilation_options: Default::default(),
                                buffers: &[],
                            },
                            fragment: Some(wgpu::FragmentState {
                                module: &shader,
                                entry_point: Some("fs_main"),
                                compilation_options: Default::default(),
                                targets: &[Some(wgpu::ColorTargetState {
                                    format: self.scene_hdr_format,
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
                            cache: self.wgpu_pipeline_cache(),
                        }),
                )
            }
        };
        self.sim_pipelines.insert(id, pipe.clone());
        pipe
    }

    pub fn get_or_create_blackhole_pipelines(&mut self) -> BlackholePipelines {
        if let Some(existing) = &self.blackhole_pipelines {
            return existing.clone();
        }
        let s_disk_wrap = Arc::new(self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bh-mri-disk-wrap"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        }));

        let disk_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("blackhole-disk-sim-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::BLACKHOLE_DISK_SIM.into()),
            });
        let disk_sim_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("bh-disk-sim-bgl"),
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let sim_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("bh-disk-sim-layout"),
                bind_group_layouts: &[Some(disk_sim_bgl.as_ref())],
                immediate_size: 0,
            });
        let disk_init_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("bh-disk-init-pipe"),
                layout: Some(&sim_layout),
                module: &disk_mod,
                entry_point: Some("cs_init"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));
        let disk_step_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("bh-disk-step-pipe"),
                layout: Some(&sim_layout),
                module: &disk_mod,
                entry_point: Some("cs_step"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let bh_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("blackhole-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::BLACKHOLE.into()),
            });
        let group2_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("bh-group2-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            },
        ));
        let bh_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("blackhole-compute-layout"),
                bind_group_layouts: &[
                    Some(&self.standard_sim_bgl),
                    Some(self.cursor_probe.bgl()),
                    Some(group2_bgl.as_ref()),
                ],
                immediate_size: 0,
            });
        let primary_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("blackhole-primary-pipe"),
                layout: Some(&bh_layout),
                module: &bh_mod,
                entry_point: Some("cs_primary"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));
        let refine_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("blackhole-refine-pipe"),
                layout: Some(&bh_layout),
                module: &bh_mod,
                entry_point: Some("cs_refine"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let bundle = BlackholePipelines {
            disk_sim_bgl,
            disk_init_pipeline,
            disk_step_pipeline,
            s_disk_wrap,
            group2_bgl,
            primary_pipeline,
            refine_pipeline,
        };
        self.blackhole_pipelines = Some(bundle.clone());
        bundle
    }

    pub fn get_or_create_wormhole_compute_pipelines(&mut self) -> WormholeComputePipelines {
        if let Some(existing) = &self.wormhole_compute_pipelines {
            return existing.clone();
        }
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wormhole-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::WORMHOLE.into()),
            });
        let output_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("wormhole-out-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wormhole-compute-layout"),
                bind_group_layouts: &[
                    Some(&self.wormhole_sim_bgl),
                    Some(output_bgl.as_ref()),
                    Some(self.cursor_probe.bgl()),
                ],
                immediate_size: 0,
            });
        let primary = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("wormhole-primary-pipe"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("cs_primary"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));
        let refine = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("wormhole-refine-pipe"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("cs_refine"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));
        let bundle = WormholeComputePipelines {
            output_bgl,
            primary,
            refine,
        };
        self.wormhole_compute_pipelines = Some(bundle.clone());
        bundle
    }

    pub fn get_or_create_tidal_pipelines(
        &mut self,
    ) -> (
        Arc<wgpu::BindGroupLayout>,
        Arc<wgpu::ComputePipeline>,
        Arc<wgpu::ComputePipeline>,
    ) {
        if let (Some(bgl), Some(init_pipe), Some(pipe)) = (
            &self.tidal_bgl,
            &self.tidal_init_pipeline,
            &self.tidal_pipeline,
        ) {
            return (bgl.clone(), init_pipe.clone(), pipe.clone());
        }
        let tidal_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tidal-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::TIDAL.into()),
            });
        let tidal_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("tidal-bgl"),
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
                            view_dimension: wgpu::TextureViewDimension::D2,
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let tidal_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tidal-layout"),
                bind_group_layouts: &[Some(tidal_bgl.as_ref())],
                immediate_size: 0,
            });
        let tidal_init_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("tidal-init-pipe"),
                layout: Some(&tidal_layout),
                module: &tidal_mod,
                entry_point: Some("cs_init"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));
        let tidal_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("tidal-pipe"),
                layout: Some(&tidal_layout),
                module: &tidal_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));
        self.tidal_bgl = Some(tidal_bgl.clone());
        self.tidal_init_pipeline = Some(tidal_init_pipeline.clone());
        self.tidal_pipeline = Some(tidal_pipeline.clone());
        (tidal_bgl, tidal_init_pipeline, tidal_pipeline)
    }

    pub fn get_or_create_lens_cluster_pipelines(&mut self) -> LensClusterPipelines {
        if let Some(existing) = &self.lens_cluster_pipelines {
            return existing.clone();
        }
        let bake_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("lens-field-bake-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::LENS_FIELD_BAKE.into()),
            });
        let render_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("lens-cluster-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::LENS_CLUSTER.into()),
            });

        let bake_field_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("lens-bake-field-bgl"),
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
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let bake_field_layout =
            self.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("lens-bake-field-layout"),
                    bind_group_layouts: &[Some(bake_field_bgl.as_ref())],
                    immediate_size: 0,
                });
        let bake_field_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("lens-bake-field-pipe"),
                layout: Some(&bake_field_layout),
                module: &bake_mod,
                entry_point: Some("cs_bake_field"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let splat_caustics_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("lens-splat-caustics-bgl"),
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
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let splat_caustics_layout =
            self.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("lens-splat-caustics-layout"),
                    bind_group_layouts: &[Some(splat_caustics_bgl.as_ref())],
                    immediate_size: 0,
                });
        let splat_caustics_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("lens-splat-caustics-pipe"),
                layout: Some(&splat_caustics_layout),
                module: &bake_mod,
                entry_point: Some("cs_splat_caustics"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let resolve_caustics_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("lens-resolve-caustics-bgl"),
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
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let resolve_caustics_layout =
            self.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("lens-resolve-caustics-layout"),
                    bind_group_layouts: &[Some(resolve_caustics_bgl.as_ref())],
                    immediate_size: 0,
                });
        let resolve_caustics_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("lens-resolve-caustics-pipe"),
                layout: Some(&resolve_caustics_layout),
                module: &bake_mod,
                entry_point: Some("cs_resolve_caustics"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let extra_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("lens-cluster-extra-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    tex2d_frag(3),
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            },
        ));

        let render_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("lens-cluster-pipe-layout"),
                bind_group_layouts: &[
                    Some(&self.standard_sim_bgl),
                    Some(extra_bgl.as_ref()),
                    Some(self.cursor_probe.bgl()),
                ],
                immediate_size: 0,
            });
        let render_pipeline = Arc::new(self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("lens-cluster-pipe"),
                layout: Some(&render_layout),
                vertex: wgpu::VertexState {
                    module: &render_mod,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_mod,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.scene_hdr_format,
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
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let bundle = LensClusterPipelines {
            bake_field_bgl,
            bake_field_pipeline,
            splat_caustics_bgl,
            splat_caustics_pipeline,
            resolve_caustics_bgl,
            resolve_caustics_pipeline,
            extra_bgl,
            render_pipeline,
        };
        self.lens_cluster_pipelines = Some(bundle.clone());
        bundle
    }

    pub fn get_or_create_supernova_pipelines(&mut self) -> SupernovaPipelines {
        if let Some(existing) = &self.supernova_pipelines {
            return existing.clone();
        }
        let bake_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("supernova-bake-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::SUPERNOVA_BAKE.into()),
            });
        let render_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("supernova-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::SUPERNOVA.into()),
            });

        let bake_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("supernova-remnant-bake-bgl"),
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let bake_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("supernova-bake-layout"),
                bind_group_layouts: &[Some(bake_bgl.as_ref())],
                immediate_size: 0,
            });
        let bake_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("supernova-remnant-bake-pipe"),
                layout: Some(&bake_layout),
                module: &bake_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let extra_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("supernova-extra-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            },
        ));
        let render_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("supernova-pipe-layout"),
                bind_group_layouts: &[
                    Some(&self.standard_sim_bgl),
                    Some(extra_bgl.as_ref()),
                    Some(self.cursor_probe.bgl()),
                ],
                immediate_size: 0,
            });
        let render_pipeline = Arc::new(self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("supernova-pipe"),
                layout: Some(&render_layout),
                vertex: wgpu::VertexState {
                    module: &render_mod,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_mod,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.scene_hdr_format,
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
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let bundle = SupernovaPipelines {
            bake_bgl,
            bake_pipeline,
            extra_bgl,
            render_pipeline,
        };
        self.supernova_pipelines = Some(bundle.clone());
        bundle
    }

    pub fn get_or_create_pulsar_pipelines(&mut self) -> PulsarPipelines {
        if let Some(existing) = &self.pulsar_pipelines {
            return existing.clone();
        }
        let s_mag_clamp = Arc::new(self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pulsar-mag-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        }));

        let mag_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pulsar-mag-bake-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::PULSAR_MAG_BAKE.into()),
            });
        let mag_bake_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("pulsar-mag-bake-bgl"),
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let mag_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pulsar-mag-bake-layout"),
                bind_group_layouts: &[Some(mag_bake_bgl.as_ref())],
                immediate_size: 0,
            });
        let mag_bake_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("pulsar-mag-bake-pipe"),
                layout: Some(&mag_layout),
                module: &mag_mod,
                entry_point: Some("cs_bake"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let pwn_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pulsar-pwn-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::PULSAR_PWN.into()),
            });
        let pwn_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("pulsar-pwn-bgl"),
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
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let pwn_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pulsar-pwn-layout"),
                bind_group_layouts: &[Some(pwn_bgl.as_ref())],
                immediate_size: 0,
            });
        let mk_pwn = |entry: &str, lbl: &str| {
            Arc::new(
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(lbl),
                        layout: Some(&pwn_layout),
                        module: &pwn_mod,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        cache: self.wgpu_pipeline_cache(),
                    }),
            )
        };
        let pwn_init_pipeline = mk_pwn("cs_init_pwn", "pulsar-pwn-init");
        let pwn_step_pipeline = mk_pwn("cs_step_pwn", "pulsar-pwn-step");
        let pwn_clear_pipeline = mk_pwn("cs_clear_pwn", "pulsar-pwn-clear");
        let pwn_splat_pipeline = mk_pwn("cs_splat_pwn", "pulsar-pwn-splat");
        let pwn_resolve_pipeline = mk_pwn("cs_resolve_pwn", "pulsar-pwn-resolve");

        let extra_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("pulsar-extra-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            },
        ));

        let render_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pulsar-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::PULSAR.into()),
            });
        let render_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pulsar-pipe-layout"),
                bind_group_layouts: &[
                    Some(&self.standard_sim_bgl),
                    Some(extra_bgl.as_ref()),
                    Some(self.cursor_probe.bgl()),
                ],
                immediate_size: 0,
            });
        let render_pipeline = Arc::new(self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("pulsar-pipe"),
                layout: Some(&render_layout),
                vertex: wgpu::VertexState {
                    module: &render_mod,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_mod,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.scene_hdr_format,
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
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let bundle = PulsarPipelines {
            s_mag_clamp,
            mag_bake_bgl,
            mag_bake_pipeline,
            pwn_bgl,
            pwn_init_pipeline,
            pwn_step_pipeline,
            pwn_clear_pipeline,
            pwn_splat_pipeline,
            pwn_resolve_pipeline,
            extra_bgl,
            render_pipeline,
        };
        self.pulsar_pipelines = Some(bundle.clone());
        bundle
    }

    pub fn get_or_create_warp_pipelines(&mut self) -> WarpPipelines {
        if let Some(existing) = &self.warp_pipelines {
            return existing.clone();
        }
        let bake_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("warp-metric-bake-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::WARP_METRIC_BAKE.into()),
            });
        let bake_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("warp-bake-bgl"),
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
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let bake_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("warp-bake-layout"),
                bind_group_layouts: &[Some(bake_bgl.as_ref())],
                immediate_size: 0,
            });
        let bake_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("warp-bake-pipe"),
                layout: Some(&bake_layout),
                module: &bake_mod,
                entry_point: Some("cs_bake"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let reduce_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("warp-energy-reduce-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::WARP_ENERGY_REDUCE.into()),
            });
        let reduce_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("warp-reduce-bgl"),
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
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let reduce_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("warp-reduce-layout"),
                bind_group_layouts: &[Some(reduce_bgl.as_ref())],
                immediate_size: 0,
            });
        let reduce_tiles_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("warp-reduce-tiles-pipe"),
                layout: Some(&reduce_layout),
                module: &reduce_mod,
                entry_point: Some("cs_reduce_tiles"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));
        let reduce_final_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("warp-reduce-final-pipe"),
                layout: Some(&reduce_layout),
                module: &reduce_mod,
                entry_point: Some("cs_reduce_final"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let vol_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("warp-vol-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            },
        ));

        let render_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("warp-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::WARP.into()),
            });
        let render_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("warp-pipe-layout"),
                bind_group_layouts: &[
                    Some(&self.standard_sim_bgl),
                    Some(vol_bgl.as_ref()),
                    Some(self.cursor_probe.bgl()),
                ],
                immediate_size: 0,
            });
        let render_pipeline = Arc::new(self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("warp-pipe"),
                layout: Some(&render_layout),
                vertex: wgpu::VertexState {
                    module: &render_mod,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_mod,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.scene_hdr_format,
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
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let bundle = WarpPipelines {
            bake_bgl,
            bake_pipeline,
            reduce_bgl,
            reduce_tiles_pipeline,
            reduce_final_pipeline,
            vol_bgl,
            render_pipeline,
        };
        self.warp_pipelines = Some(bundle.clone());
        bundle
    }

    pub fn get_or_create_starflight_pipelines(&mut self) -> StarflightPipelines {
        if let Some(existing) = &self.starflight_pipelines {
            return existing.clone();
        }
        let cat_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("star-catalog-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::STAR_CATALOG.into()),
            });
        let render_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("starflight-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::STARFLIGHT.into()),
            });

        let cull_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("star-catalog-cull-bgl"),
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
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            },
        ));
        let cull_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("star-catalog-cull-layout"),
                bind_group_layouts: &[Some(cull_bgl.as_ref())],
                immediate_size: 0,
            });
        let cull_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("star-catalog-cull-pipe"),
                layout: Some(&cull_layout),
                module: &cat_mod,
                entry_point: Some("cs_transform_cull"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let quad_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("star-catalog-quad-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let quad_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("star-catalog-quad-layout"),
                bind_group_layouts: &[Some(quad_bgl.as_ref())],
                immediate_size: 0,
            });
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let quad_pipeline = Arc::new(self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("star-catalog-quad-pipe"),
                layout: Some(&quad_layout),
                vertex: wgpu::VertexState {
                    module: &cat_mod,
                    entry_point: Some("vs_star"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &cat_mod,
                    entry_point: Some("fs_star"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(additive),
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
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let extra_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("starflight-extra-bgl"),
                entries: &[tex2d_frag(0)],
            },
        ));
        let render_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("starflight-pipe-layout"),
                bind_group_layouts: &[
                    Some(&self.standard_sim_bgl),
                    Some(extra_bgl.as_ref()),
                    Some(self.cursor_probe.bgl()),
                ],
                immediate_size: 0,
            });
        let render_pipeline = Arc::new(self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("starflight-pipe"),
                layout: Some(&render_layout),
                vertex: wgpu::VertexState {
                    module: &render_mod,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_mod,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.scene_hdr_format,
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
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let bundle = StarflightPipelines {
            cull_bgl,
            cull_pipeline,
            quad_bgl,
            quad_pipeline,
            extra_bgl,
            render_pipeline,
        };
        self.starflight_pipelines = Some(bundle.clone());
        bundle
    }

    pub fn get_or_create_tde_pipelines(&mut self) -> TdePipelines {
        if let Some(existing) = &self.tde_pipelines {
            return existing.clone();
        }
        let part_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tde-particles-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::TDE_PARTICLES.into()),
            });
        let splat_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tde-splat-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::TDE_SPLAT.into()),
            });
        let render_mod = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tde-wgsl"),
                source: wgpu::ShaderSource::Wgsl(shaders::TDE.into()),
            });

        let particles_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("tde-particles-bgl"),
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
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            },
        ));
        let part_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tde-particles-layout"),
                bind_group_layouts: &[Some(particles_bgl.as_ref())],
                immediate_size: 0,
            });
        let particles_init_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("tde-particles-init-pipe"),
                layout: Some(&part_layout),
                module: &part_mod,
                entry_point: Some("cs_init"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));
        let particles_step_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("tde-particles-step-pipe"),
                layout: Some(&part_layout),
                module: &part_mod,
                entry_point: Some("cs_step"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let splat_clear_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("tde-splat-clear-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            },
        ));
        let splat_clear_layout =
            self.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("tde-splat-clear-layout"),
                    bind_group_layouts: &[Some(splat_clear_bgl.as_ref())],
                    immediate_size: 0,
                });
        let splat_clear_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("tde-splat-clear-pipe"),
                layout: Some(&splat_clear_layout),
                module: &splat_mod,
                entry_point: Some("cs_clear_splat"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let splat_deposit_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("tde-splat-deposit-bgl"),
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
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let splat_deposit_layout =
            self.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("tde-splat-deposit-layout"),
                    bind_group_layouts: &[Some(splat_deposit_bgl.as_ref())],
                    immediate_size: 0,
                });
        let splat_deposit_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("tde-splat-deposit-pipe"),
                layout: Some(&splat_deposit_layout),
                module: &splat_mod,
                entry_point: Some("cs_splat_particles"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let splat_resolve_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("tde-splat-resolve-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            },
        ));
        let splat_resolve_layout =
            self.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("tde-splat-resolve-layout"),
                    bind_group_layouts: &[Some(splat_resolve_bgl.as_ref())],
                    immediate_size: 0,
                });
        let splat_resolve_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("tde-splat-resolve-pipe"),
                layout: Some(&splat_resolve_layout),
                module: &splat_mod,
                entry_point: Some("cs_resolve_voxels"),
                compilation_options: Default::default(),
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let extra_bgl = Arc::new(self.device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("tde-extra-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            },
        ));
        let render_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tde-pipe-layout"),
                bind_group_layouts: &[
                    Some(&self.standard_sim_bgl),
                    Some(extra_bgl.as_ref()),
                    Some(self.cursor_probe.bgl()),
                ],
                immediate_size: 0,
            });
        let render_pipeline = Arc::new(self.device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("tde-pipe"),
                layout: Some(&render_layout),
                vertex: wgpu::VertexState {
                    module: &render_mod,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_mod,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.scene_hdr_format,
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
                cache: self.wgpu_pipeline_cache(),
            },
        ));

        let bundle = TdePipelines {
            particles_bgl,
            particles_init_pipeline,
            particles_step_pipeline,
            splat_clear_bgl,
            splat_clear_pipeline,
            splat_deposit_bgl,
            splat_deposit_pipeline,
            splat_resolve_bgl,
            splat_resolve_pipeline,
            extra_bgl,
            render_pipeline,
        };
        self.tde_pipelines = Some(bundle.clone());
        bundle
    }

    pub fn build_standard_bind_group(
        &self,
        label: &str,
        ubo: &wgpu::Buffer,
        extra_tidal_view: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&self.volume_noise_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&self.s_volume_repeat),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&self.real_sky_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&self.proc_sky_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&self.s_sky_aniso),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&self.blackbody_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(&self.s_linear_clamp),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&self.blue_noise_view),
            },
        ];

        let layout = if let Some(tidal_view) = extra_tidal_view {
            entries.push(wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(tidal_view),
            });
            &self.binary_sim_bgl
        } else {
            &self.standard_sim_bgl
        };

        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    }

    pub fn build_wormhole_bind_group(&mut self, ubo: &wgpu::Buffer) -> wgpu::BindGroup {
        self.ensure_exotic_sky_b();
        let b_view = self.exotic_sky_b_view.as_ref().unwrap();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wormhole-bg"),
            layout: &self.wormhole_sim_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.volume_noise_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.s_volume_repeat),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.real_sky_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.proc_sky_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.s_sky_aniso),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.blue_noise_view),
                },
            ],
        })
    }
}
