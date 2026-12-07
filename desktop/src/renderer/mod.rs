pub mod adaptive_tiles;
pub mod cursor_probe;
pub mod post;
pub mod profiler;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use crate::assets::{luts, sky};
use crate::shaders;
use crate::sims::SimId;

pub const VOLUME_SIZE: u32 = 128;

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

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SimBglKind {
    Standard,
    StandardWithProbe,
    Binary,
}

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

pub struct SharedGpuAssets {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_info: wgpu::AdapterInfo,
    pub adapter_label: String,
    pub scene_hdr_format: wgpu::TextureFormat,
    pub shader_f16: bool,

    pub s_linear_clamp: wgpu::Sampler,
    pub s_volume_repeat: wgpu::Sampler,
    pub s_sky_aniso: wgpu::Sampler,

    mipmap_bgl: wgpu::BindGroupLayout,
    mipmap_pipeline: wgpu::RenderPipeline,

    pub volume_noise_tex: wgpu::Texture,
    pub volume_noise_view: wgpu::TextureView,

    pub blackbody_tex: wgpu::Texture,
    pub blackbody_view: wgpu::TextureView,

    pub blue_noise_tex: wgpu::Texture,
    pub blue_noise_view: wgpu::TextureView,

    pub proc_sky_tex: wgpu::Texture,
    pub proc_sky_view: wgpu::TextureView,
    pub proc_sky_ready: bool,

    pub real_sky_tex: Option<wgpu::Texture>,
    pub real_sky_view: wgpu::TextureView,
    pub sky_map_loaded: bool,
    pub sky_dimensions: (u32, u32),

    pub exotic_sky_b_tex: Option<wgpu::Texture>,
    pub exotic_sky_b_view: Option<wgpu::TextureView>,

    pub standard_sim_bgl: wgpu::BindGroupLayout,
    pub binary_sim_bgl: wgpu::BindGroupLayout,
    pub wormhole_sim_bgl: wgpu::BindGroupLayout,
    pub cursor_probe: cursor_probe::CursorProbe,

    sim_pipelines: HashMap<SimId, Arc<wgpu::RenderPipeline>>,
    blackhole_pipelines: Option<BlackholePipelines>,
    wormhole_compute_pipelines: Option<WormholeComputePipelines>,
    lens_cluster_pipelines: Option<LensClusterPipelines>,
    supernova_pipelines: Option<SupernovaPipelines>,
    pulsar_pipelines: Option<PulsarPipelines>,
    warp_pipelines: Option<WarpPipelines>,
    starflight_pipelines: Option<StarflightPipelines>,
    tde_pipelines: Option<TdePipelines>,
    tidal_bgl: Option<Arc<wgpu::BindGroupLayout>>,
    tidal_init_pipeline: Option<Arc<wgpu::ComputePipeline>>,
    tidal_pipeline: Option<Arc<wgpu::ComputePipeline>>,

    sky_rx: Option<Receiver<sky::RgbaImageData>>,
}

impl SharedGpuAssets {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_info: wgpu::AdapterInfo,
        sync_sky: bool,
        prestarted_sky_rx: Option<Receiver<sky::RgbaImageData>>,
        sky_wake: Option<Box<dyn FnOnce() + Send>>,
    ) -> Self {
        let adapter_label = format_adapter_label(&adapter_info);
        let shader_f16 = device.features().contains(wgpu::Features::SHADER_F16);
        let scene_hdr_format = if device
            .features()
            .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
        {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            wgpu::TextureFormat::Rgba16Float
        };

        let s_linear_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear-clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let s_volume_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("volume-repeat"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            ..Default::default()
        });

        let s_sky_aniso = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky-aniso"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        // Mipmap generator pipeline
        let mipmap_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mipmap-wgsl"),
            source: wgpu::ShaderSource::Wgsl(shaders::MIPMAP.into()),
        });
        let mipmap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mipmap-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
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
        });
        let mipmap_pipeline = post::make_fs_pipe(
            &device,
            "mipmap-pipe",
            &mipmap_bgl,
            &mipmap_mod,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        // Bake 128^3 3D volume noise via GPU compute shader
        let (volume_noise_tex, volume_noise_view) = bake_volume_noise(&device, &queue);

        // Static physical LUTs
        let (blackbody_tex, blackbody_view) =
            luts::create_blackbody_lut_texture(&device, &queue, 512);
        let (blue_noise_tex, blue_noise_view) =
            luts::create_blue_noise_texture(&device, &queue, 128);

        // Placeholder 1x1 dark sky texture (proc_sky_a and exotic_sky_b are synthesized lazily on demand)
        let placeholder_img = sky::RgbaImageData {
            width: 1,
            height: 1,
            pixels: vec![3, 5, 10, 255],
        };
        let (proc_sky_tex, proc_sky_view) = upload_rgba8_sky_with_mips(
            &device,
            &queue,
            &mipmap_bgl,
            &mipmap_pipeline,
            &s_linear_clamp,
            "placeholder-sky-map",
            &placeholder_img,
        );

        let standard_sim_bgl = make_standard_sim_bgl(&device, "standard-sim-bgl", false);
        let binary_sim_bgl = make_standard_sim_bgl(&device, "binary-sim-bgl", true);
        let wormhole_sim_bgl = make_wormhole_sim_bgl(&device);
        let cursor_probe = cursor_probe::CursorProbe::new(&device, &queue);

        let mut assets = Self {
            device,
            queue,
            adapter_info,
            adapter_label,
            scene_hdr_format,
            shader_f16,
            s_linear_clamp,
            s_volume_repeat,
            s_sky_aniso,
            mipmap_bgl,
            mipmap_pipeline,
            volume_noise_tex,
            volume_noise_view,
            blackbody_tex,
            blackbody_view,
            blue_noise_tex,
            blue_noise_view,
            proc_sky_tex,
            proc_sky_view: proc_sky_view.clone(),
            proc_sky_ready: false,
            real_sky_tex: None,
            real_sky_view: proc_sky_view,
            sky_map_loaded: false,
            sky_dimensions: (1, 1),
            exotic_sky_b_tex: None,
            exotic_sky_b_view: None,
            standard_sim_bgl,
            binary_sim_bgl,
            wormhole_sim_bgl,
            cursor_probe,
            sim_pipelines: HashMap::new(),
            blackhole_pipelines: None,
            wormhole_compute_pipelines: None,
            lens_cluster_pipelines: None,
            supernova_pipelines: None,
            pulsar_pipelines: None,
            warp_pipelines: None,
            starflight_pipelines: None,
            tde_pipelines: None,
            tidal_bgl: None,
            tidal_init_pipeline: None,
            tidal_pipeline: None,
            sky_rx: None,
        };

        if sync_sky {
            let real_img = sky::decode_real_milkyway_4k();
            assets.install_sky_data(&real_img);
        } else if let Some(rx) = prestarted_sky_rx {
            assets.sky_rx = Some(rx);
        } else {
            let (tx, rx) = mpsc::channel();
            assets.sky_rx = Some(rx);
            thread::spawn(move || {
                let real_sky = sky::decode_real_milkyway_4k();
                let _ = tx.send(real_sky);
                if let Some(wake) = sky_wake {
                    wake();
                }
            });
        }

        assets
    }

    pub fn is_sky_loading(&self) -> bool {
        self.sky_rx.is_some()
    }

    /// Returns `true` if new sky textures were uploaded on this tick (caller should rebuild bind groups).
    pub fn poll_background_sky(&mut self) -> bool {
        let Some(rx) = &self.sky_rx else {
            return false;
        };
        match rx.try_recv() {
            Ok(real_sky) => {
                self.sky_rx = None;
                self.install_sky_data(&real_sky);
                true
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.sky_rx = None;
                false
            }
        }
    }

    pub fn ensure_procedural_sky_a(&mut self) -> bool {
        if self.proc_sky_ready {
            return false;
        }
        let proc_img = sky::synthesize_procedural_sky_a(2048, 1024);
        let (tex, view) = upload_rgba8_sky_with_mips(
            &self.device,
            &self.queue,
            &self.mipmap_bgl,
            &self.mipmap_pipeline,
            &self.s_linear_clamp,
            "proc-sky-map",
            &proc_img,
        );
        self.proc_sky_tex = tex;
        self.proc_sky_view = view;
        self.proc_sky_ready = true;
        true
    }

    pub fn ensure_exotic_sky_b(&mut self) -> &wgpu::TextureView {
        if self.exotic_sky_b_view.is_none() {
            let img = sky::synthesize_exotic_nebula_b(2048, 1024);
            let (tex, view) = upload_rgba8_sky_with_mips(
                &self.device,
                &self.queue,
                &self.mipmap_bgl,
                &self.mipmap_pipeline,
                &self.s_linear_clamp,
                "exotic-nebula-b-map",
                &img,
            );
            self.exotic_sky_b_tex = Some(tex);
            self.exotic_sky_b_view = Some(view);
        }
        self.exotic_sky_b_view.as_ref().unwrap()
    }

    fn install_sky_data(&mut self, real_img: &sky::RgbaImageData) {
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
            SimBglKind::Standard => Arc::new(post::make_fs_pipe(
                &self.device,
                &format!("{label}-pipe"),
                &self.standard_sim_bgl,
                &shader,
                self.scene_hdr_format,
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
                            cache: None,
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
                            cache: None,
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
                cache: None,
            },
        ));
        let disk_step_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("bh-disk-step-pipe"),
                layout: Some(&sim_layout),
                module: &disk_mod,
                entry_point: Some("cs_step"),
                compilation_options: Default::default(),
                cache: None,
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
                cache: None,
            },
        ));
        let refine_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("blackhole-refine-pipe"),
                layout: Some(&bh_layout),
                module: &bh_mod,
                entry_point: Some("cs_refine"),
                compilation_options: Default::default(),
                cache: None,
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
                cache: None,
            },
        ));
        let refine = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("wormhole-refine-pipe"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("cs_refine"),
                compilation_options: Default::default(),
                cache: None,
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
                cache: None,
            },
        ));
        let tidal_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("tidal-pipe"),
                layout: Some(&tidal_layout),
                module: &tidal_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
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
                        cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
            },
        ));
        let reduce_final_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("warp-reduce-final-pipe"),
                layout: Some(&reduce_layout),
                module: &reduce_mod,
                entry_point: Some("cs_reduce_final"),
                compilation_options: Default::default(),
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
            },
        ));
        let particles_step_pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("tde-particles-step-pipe"),
                layout: Some(&part_layout),
                module: &part_mod,
                entry_point: Some("cs_step"),
                compilation_options: Default::default(),
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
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
                cache: None,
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

fn bake_volume_noise(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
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
        cache: None,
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
        let wg = VOLUME_SIZE.div_ceil(4);
        pass.dispatch_workgroups(wg, wg, wg);
    }
    queue.submit([encoder.finish()]);
    (tex, view)
}

fn upload_rgba8_sky_with_mips(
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

fn make_standard_sim_bgl(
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

fn make_wormhole_sim_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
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

fn tex2d_compute(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn tex2d_frag(binding: u32) -> wgpu::BindGroupLayoutEntry {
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
