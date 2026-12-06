pub const APP_VERSION: &str = "0.1.5.1 beta";

pub mod assets;
pub mod recorder;
pub mod renderer;
pub mod settings;
pub mod sims;
pub mod ui;

pub mod shaders {
    use std::borrow::Cow;

    pub const SHADER_F16_ALIAS_BLOCK_F32: &str =
        "// @shader-f16-aliases\nalias Half = f32;\nalias Half3 = vec3<f32>;\nalias Half4 = vec4<f32>;";
    pub const SHADER_F16_ALIAS_BLOCK_F16: &str =
        "enable f16;\n// @shader-f16-aliases (f16)\nalias Half = f16;\nalias Half3 = vec3<f16>;\nalias Half4 = vec4<f16>;";

    pub const FULLSCREEN_VERT: &str = include_str!("../../shared/shaders/fullscreen_vert.wgsl");
    pub const MIPMAP: &str = include_str!("../../shared/shaders/mipmap.wgsl");
    pub const NOISE_BAKE: &str = include_str!("../../shared/shaders/noise_bake.wgsl");
    pub const SKY_BAKE: &str = include_str!("../../shared/shaders/sky_bake.wgsl");
    pub const TILE_CLASSIFY: &str = include_str!("../../shared/shaders/tile_classify.wgsl");
    pub const POST_TAA: &str = include_str!("../../shared/shaders/post_taa.wgsl");
    pub const POST_BLOOM_PREFILTER: &str =
        include_str!("../../shared/shaders/post_bloom_prefilter.wgsl");
    pub const POST_BLOOM_DOWNSAMPLE: &str =
        include_str!("../../shared/shaders/post_bloom_downsample.wgsl");
    pub const POST_BLOOM_UPSAMPLE: &str =
        include_str!("../../shared/shaders/post_bloom_upsample.wgsl");
    pub const POST_ANAMORPHIC: &str = include_str!("../../shared/shaders/post_anamorphic.wgsl");
    pub const POST_COMPOSITE: &str = include_str!("../../shared/shaders/post_composite.wgsl");
    pub const POST_HISTOGRAM: &str = include_str!("../../shared/shaders/post_histogram.wgsl");
    pub const POST_EXPOSURE: &str = include_str!("../../shared/shaders/post_exposure.wgsl");
    pub const POST_CINEMA_ACCUM: &str =
        include_str!("../../shared/shaders/post_cinema_accum.wgsl");
    pub const GLASS_BLUR: &str = include_str!("../shaders/glass_blur.wgsl");
    pub const BLIT: &str = include_str!("../shaders/blit.wgsl");

    pub const BLACKHOLE: &str = include_str!("../../sims/blackhole/src/shaders/blackhole.wgsl");
    pub const BLACKHOLE_DISK_SIM: &str =
        include_str!("../../sims/blackhole/src/shaders/blackhole_disk_sim.wgsl");
    pub const WORMHOLE: &str = include_str!("../../sims/wormhole/src/shaders/wormhole.wgsl");
    pub const BINARY: &str = include_str!("../../sims/binary/src/shaders/binary.wgsl");
    pub const TIDAL: &str = include_str!("../../sims/binary/src/shaders/tidal.wgsl");
    pub const WARP: &str = include_str!("../../sims/warp/src/shaders/warp.wgsl");
    pub const WARP_METRIC_BAKE: &str =
        include_str!("../../sims/warp/src/shaders/warp_metric_bake.wgsl");
    pub const WARP_ENERGY_REDUCE: &str =
        include_str!("../../sims/warp/src/shaders/warp_energy_reduce.wgsl");
    pub const SUPERNOVA: &str = include_str!("../../sims/supernova/src/shaders/supernova.wgsl");
    pub const SUPERNOVA_BAKE: &str =
        include_str!("../../sims/supernova/src/shaders/supernova_bake.wgsl");
    pub const PULSAR: &str = include_str!("../../sims/pulsar/src/shaders/pulsar.wgsl");
    pub const PULSAR_MAG_BAKE: &str =
        include_str!("../../sims/pulsar/src/shaders/pulsar_mag_bake.wgsl");
    pub const PULSAR_PWN: &str = include_str!("../../sims/pulsar/src/shaders/pulsar_pwn.wgsl");
    pub const STARFLIGHT: &str = include_str!("../../sims/starflight/src/shaders/starflight.wgsl");
    pub const STAR_CATALOG: &str =
        include_str!("../../sims/starflight/src/shaders/star_catalog.wgsl");
    pub const LENS_CLUSTER: &str =
        include_str!("../../sims/lens-cluster/src/shaders/lens-cluster.wgsl");
    pub const LENS_FIELD_BAKE: &str =
        include_str!("../../sims/lens-cluster/src/shaders/lens_field_bake.wgsl");
    pub const TDE: &str = include_str!("../../sims/tde/src/shaders/tde.wgsl");
    pub const TDE_PARTICLES: &str =
        include_str!("../../sims/tde/src/shaders/tde_particles.wgsl");
    pub const TDE_SPLAT: &str = include_str!("../../sims/tde/src/shaders/tde_splat.wgsl");

    pub fn supports_shader_f16(src: &str) -> bool {
        src.contains(SHADER_F16_ALIAS_BLOCK_F32)
    }

    pub fn apply_shader_f16(src: &'static str, enable_f16: bool) -> Cow<'static, str> {
        if enable_f16 && src.contains(SHADER_F16_ALIAS_BLOCK_F32) {
            Cow::Owned(src.replacen(SHADER_F16_ALIAS_BLOCK_F32, SHADER_F16_ALIAS_BLOCK_F16, 1))
        } else {
            Cow::Borrowed(src)
        }
    }

    pub fn post_f16_capable() -> &'static [(&'static str, &'static str)] {
        &[
            ("post_bloom_prefilter", POST_BLOOM_PREFILTER),
            ("post_bloom_downsample", POST_BLOOM_DOWNSAMPLE),
            ("post_bloom_upsample", POST_BLOOM_UPSAMPLE),
            ("post_anamorphic", POST_ANAMORPHIC),
        ]
    }

    pub fn all_named() -> &'static [(&'static str, &'static str)] {
        &[
            ("fullscreen_vert", FULLSCREEN_VERT),
            ("mipmap", MIPMAP),
            ("noise_bake", NOISE_BAKE),
            ("sky_bake", SKY_BAKE),
            ("tile_classify", TILE_CLASSIFY),
            ("post_taa", POST_TAA),
            ("post_bloom_prefilter", POST_BLOOM_PREFILTER),
            ("post_bloom_downsample", POST_BLOOM_DOWNSAMPLE),
            ("post_bloom_upsample", POST_BLOOM_UPSAMPLE),
            ("post_anamorphic", POST_ANAMORPHIC),
            ("post_composite", POST_COMPOSITE),
            ("post_histogram", POST_HISTOGRAM),
            ("post_exposure", POST_EXPOSURE),
            ("post_cinema_accum", POST_CINEMA_ACCUM),
            ("glass_blur", GLASS_BLUR),
            ("blit", BLIT),
            ("blackhole", BLACKHOLE),
            ("blackhole_disk_sim", BLACKHOLE_DISK_SIM),
            ("wormhole", WORMHOLE),
            ("binary", BINARY),
            ("tidal", TIDAL),
            ("warp", WARP),
            ("warp_metric_bake", WARP_METRIC_BAKE),
            ("warp_energy_reduce", WARP_ENERGY_REDUCE),
            ("supernova", SUPERNOVA),
            ("supernova_bake", SUPERNOVA_BAKE),
            ("pulsar", PULSAR),
            ("pulsar_mag_bake", PULSAR_MAG_BAKE),
            ("pulsar_pwn", PULSAR_PWN),
            ("starflight", STARFLIGHT),
            ("star_catalog", STAR_CATALOG),
            ("lens_cluster", LENS_CLUSTER),
            ("lens_field_bake", LENS_FIELD_BAKE),
            ("tde", TDE),
            ("tde_particles", TDE_PARTICLES),
            ("tde_splat", TDE_SPLAT),
        ]
    }
}
