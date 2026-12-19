pub mod adaptive_tiles;
pub mod cursor_probe;
pub mod device;
pub mod pipelines;
pub mod post;
pub mod profiler;
mod sky_bake;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use crate::assets::{luts, sky};
use crate::shaders;
use crate::sims::SimId;
use device::{make_standard_sim_bgl, make_wormhole_sim_bgl};
use sky_bake::{bake_volume_noise, upload_rgba8_sky_with_mips};

pub use device::{
    AsyncRgbaReadbackRing, PersistentPipelineCache, encode_rgba8_readback_into,
    format_adapter_label, map_rgba8_readback_buffer, optional_device_features,
    readback_rgba8_texture, request_device_with_fallback,
};
pub use pipelines::*;

pub const VOLUME_SIZE: u32 = 128;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SimBglKind {
    Standard,
    StandardWithProbe,
    Binary,
}

pub struct SharedGpuAssets {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_info: wgpu::AdapterInfo,
    pub adapter_label: String,
    pub scene_hdr_format: wgpu::TextureFormat,
    pub shader_f16: bool,
    pub pipeline_cache: Option<PersistentPipelineCache>,

    pub s_linear_clamp: wgpu::Sampler,
    pub s_volume_repeat: wgpu::Sampler,
    pub s_sky_aniso: wgpu::Sampler,

    pub(super) mipmap_bgl: wgpu::BindGroupLayout,
    pub(super) mipmap_pipeline: wgpu::RenderPipeline,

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

    pub(super) sim_pipelines: HashMap<SimId, Arc<wgpu::RenderPipeline>>,
    pub(super) blackhole_pipelines: Option<BlackholePipelines>,
    pub(super) wormhole_compute_pipelines: Option<WormholeComputePipelines>,
    pub(super) lens_cluster_pipelines: Option<LensClusterPipelines>,
    pub(super) supernova_pipelines: Option<SupernovaPipelines>,
    pub(super) pulsar_pipelines: Option<PulsarPipelines>,
    pub(super) warp_pipelines: Option<WarpPipelines>,
    pub(super) starflight_pipelines: Option<StarflightPipelines>,
    pub(super) tde_pipelines: Option<TdePipelines>,
    pub(super) tidal_bgl: Option<Arc<wgpu::BindGroupLayout>>,
    pub(super) tidal_init_pipeline: Option<Arc<wgpu::ComputePipeline>>,
    pub(super) tidal_pipeline: Option<Arc<wgpu::ComputePipeline>>,
    pub(super) sky_bake: Option<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,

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
        let pipeline_cache = PersistentPipelineCache::load_or_create(&device, &adapter_info);
        let pipeline_cache_ref = pipeline_cache.as_ref().map(|c| c.cache());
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
        let mipmap_pipeline = post::make_fs_pipe_cached(
            &device,
            "mipmap-pipe",
            &mipmap_bgl,
            &mipmap_mod,
            wgpu::TextureFormat::Rgba8Unorm,
            pipeline_cache_ref,
        );

        // Bake 128^3 3D volume noise via GPU compute shader
        let (volume_noise_tex, volume_noise_view) =
            bake_volume_noise(&device, &queue, pipeline_cache_ref);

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
            pipeline_cache,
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
            sky_bake: None,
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

    pub fn wgpu_pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref().map(|c| c.cache())
    }

    pub fn save_pipeline_cache(&self) {
        if let Some(cache) = &self.pipeline_cache {
            let _ = cache.save();
        }
    }

    pub fn save_pipeline_cache_async(&self) {
        if let Some(cache) = &self.pipeline_cache {
            cache.save_async();
        }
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
}
