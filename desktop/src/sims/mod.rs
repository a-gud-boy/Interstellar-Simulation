pub mod binary;
pub mod blackhole;
pub mod camera;
pub mod control_keys;
pub mod lens_cluster;
pub mod pulsar;
pub mod registry;
pub mod starflight;
pub mod supernova;
pub mod tde;
pub mod warp;
pub mod wormhole;

use egui::Color32;

use crate::renderer::SharedGpuAssets;
use crate::renderer::post::{PostFrameParams, PostTuning, TaaCameraFrame};
use crate::renderer::profiler::{GpuPassProfiler, PassCategory};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SimId {
    Blackhole,
    Wormhole,
    BinaryBh,
    WarpDrive,
    Supernova,
    Pulsar,
    Starflight,
    LensCluster,
    Tde,
}

impl SimId {
    pub const ALL: [SimId; 9] = [
        SimId::Blackhole,
        SimId::Wormhole,
        SimId::BinaryBh,
        SimId::WarpDrive,
        SimId::Supernova,
        SimId::Pulsar,
        SimId::Starflight,
        SimId::LensCluster,
        SimId::Tde,
    ];

    pub fn switch_label(self) -> &'static str {
        registry::registry_entry(self).switch_label
    }

    pub fn cli_name(self) -> &'static str {
        registry::registry_entry(self).cli_name
    }

    pub fn window_title(self) -> &'static str {
        registry::registry_entry(self).window_title
    }

    pub fn from_cli_name(s: &str) -> Option<Self> {
        registry::resolve_sim_id(s)
    }
}

#[derive(Copy, Clone, Debug)]
pub struct SimTheme {
    pub glass_bg: Color32,
    pub glass_bg_elevated: Color32,
    pub glass_border: Color32,
    pub glass_border_strong: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,
    pub accent: Color32,
    pub accent_bright: Color32,
    pub accent_soft: Color32,
    pub accent_border: Color32,
    pub warm: Option<(Color32, Color32, Color32)>, // (text/dot, soft, border)
    pub slider_track: Color32,
}

impl SimTheme {
    pub fn for_sim(id: SimId) -> Self {
        let glass_bg = Color32::from_rgba_unmultiplied(10, 12, 17, 224);
        let glass_bg_elevated = Color32::from_rgba_unmultiplied(13, 16, 23, 244);
        let glass_border = Color32::from_rgba_unmultiplied(235, 240, 248, 28);
        let glass_border_strong = Color32::from_rgba_unmultiplied(235, 240, 248, 56);
        let text_primary = Color32::from_rgb(0xf2, 0xf5, 0xfa);
        let text_secondary = Color32::from_rgb(0xa6, 0xb3, 0xc6);
        let text_muted = Color32::from_rgb(0x78, 0x85, 0x9a);
        let slider_track = Color32::from_rgba_unmultiplied(235, 240, 248, 46);

        match id {
            SimId::Blackhole => Self {
                glass_bg,
                glass_bg_elevated,
                glass_border,
                glass_border_strong,
                text_primary,
                text_secondary,
                text_muted,
                accent: Color32::from_rgb(0xf0, 0xb3, 0x5a),
                accent_bright: Color32::from_rgb(0xf7, 0xca, 0x82),
                accent_soft: Color32::from_rgba_unmultiplied(240, 179, 90, 38),
                accent_border: Color32::from_rgba_unmultiplied(240, 179, 90, 130),
                warm: None,
                slider_track,
            },
            SimId::Wormhole => Self {
                glass_bg,
                glass_bg_elevated,
                glass_border,
                glass_border_strong,
                text_primary,
                text_secondary,
                text_muted,
                accent: Color32::from_rgb(0x4a, 0xd4, 0xc4),
                accent_bright: Color32::from_rgb(0x96, 0xf2, 0xe7),
                accent_soft: Color32::from_rgba_unmultiplied(74, 212, 196, 38),
                accent_border: Color32::from_rgba_unmultiplied(74, 212, 196, 130),
                warm: None,
                slider_track,
            },
            SimId::BinaryBh => Self {
                glass_bg,
                glass_bg_elevated,
                glass_border,
                glass_border_strong,
                text_primary,
                text_secondary,
                text_muted,
                accent: Color32::from_rgb(0xa7, 0x8b, 0xfa),
                accent_bright: Color32::from_rgb(0xc4, 0xb5, 0xfd),
                accent_soft: Color32::from_rgba_unmultiplied(167, 139, 250, 38),
                accent_border: Color32::from_rgba_unmultiplied(167, 139, 250, 133),
                warm: None,
                slider_track,
            },
            SimId::WarpDrive => Self {
                glass_bg,
                glass_bg_elevated,
                glass_border,
                glass_border_strong,
                text_primary,
                text_secondary,
                text_muted,
                accent: Color32::from_rgb(0x38, 0xbd, 0xf8),
                accent_bright: Color32::from_rgb(0x7d, 0xd3, 0xfc),
                accent_soft: Color32::from_rgba_unmultiplied(56, 189, 248, 38),
                accent_border: Color32::from_rgba_unmultiplied(56, 189, 248, 133),
                warm: None,
                slider_track,
            },
            SimId::Supernova => Self {
                glass_bg,
                glass_bg_elevated,
                glass_border,
                glass_border_strong,
                text_primary,
                text_secondary,
                text_muted,
                accent: Color32::from_rgb(0x2d, 0xd4, 0xbf),
                accent_bright: Color32::from_rgb(0x5e, 0xea, 0xd4),
                accent_soft: Color32::from_rgba_unmultiplied(45, 212, 191, 38),
                accent_border: Color32::from_rgba_unmultiplied(45, 212, 191, 133),
                warm: None,
                slider_track,
            },
            SimId::Pulsar => Self {
                glass_bg,
                glass_bg_elevated,
                glass_border,
                glass_border_strong,
                text_primary,
                text_secondary,
                text_muted,
                accent: Color32::from_rgb(0x38, 0xbd, 0xf8),
                accent_bright: Color32::from_rgb(0x67, 0xe8, 0xf9),
                accent_soft: Color32::from_rgba_unmultiplied(56, 189, 248, 38),
                accent_border: Color32::from_rgba_unmultiplied(56, 189, 248, 138),
                warm: Some((
                    Color32::from_rgb(0xfb, 0xbf, 0x24),
                    Color32::from_rgba_unmultiplied(251, 191, 36, 41),
                    Color32::from_rgba_unmultiplied(251, 191, 36, 122),
                )),
                slider_track,
            },
            SimId::Starflight => Self {
                glass_bg,
                glass_bg_elevated,
                glass_border,
                glass_border_strong,
                text_primary,
                text_secondary,
                text_muted,
                accent: Color32::from_rgb(0x38, 0xbd, 0xf8),
                accent_bright: Color32::from_rgb(0x7d, 0xd3, 0xfc),
                accent_soft: Color32::from_rgba_unmultiplied(56, 189, 248, 38),
                accent_border: Color32::from_rgba_unmultiplied(56, 189, 248, 143),
                warm: Some((
                    Color32::from_rgb(0xfb, 0xbf, 0x24),
                    Color32::from_rgba_unmultiplied(251, 191, 36, 41),
                    Color32::from_rgba_unmultiplied(251, 191, 36, 122),
                )),
                slider_track,
            },
            SimId::LensCluster => Self {
                glass_bg,
                glass_bg_elevated,
                glass_border,
                glass_border_strong,
                text_primary,
                text_secondary,
                text_muted,
                accent: Color32::from_rgb(0xf4, 0x72, 0xb6),
                accent_bright: Color32::from_rgb(0xf9, 0xa8, 0xd4),
                accent_soft: Color32::from_rgba_unmultiplied(244, 114, 182, 38),
                accent_border: Color32::from_rgba_unmultiplied(244, 114, 182, 138),
                warm: Some((
                    Color32::from_rgb(0xfb, 0xbf, 0x24),
                    Color32::from_rgba_unmultiplied(251, 191, 36, 41),
                    Color32::from_rgba_unmultiplied(251, 191, 36, 122),
                )),
                slider_track,
            },
            SimId::Tde => Self {
                glass_bg,
                glass_bg_elevated,
                glass_border,
                glass_border_strong,
                text_primary,
                text_secondary,
                text_muted,
                accent: Color32::from_rgb(0xfb, 0x71, 0x85),
                accent_bright: Color32::from_rgb(0xfd, 0xa4, 0xaf),
                accent_soft: Color32::from_rgba_unmultiplied(251, 113, 133, 38),
                accent_border: Color32::from_rgba_unmultiplied(251, 113, 133, 138),
                warm: Some((
                    Color32::from_rgb(0xfb, 0xbf, 0x24),
                    Color32::from_rgba_unmultiplied(251, 191, 36, 41),
                    Color32::from_rgba_unmultiplied(251, 191, 36, 122),
                )),
                slider_track,
            },
        }
    }
}

#[derive(Clone, Copy)]
pub struct PresetMeta {
    pub id: &'static str,
    pub full_name: &'static str,
    pub short_label: &'static str,
    pub hotkey: &'static str,
}

#[derive(Clone, Copy)]
pub enum ControlKind {
    Range {
        min: f32,
        max: f32,
        step: f32,
        hints: Option<[&'static str; 2]>,
    },
    Select {
        options: &'static [(i32, &'static str)],
    },
    Segmented {
        options: &'static [(i32, &'static str)],
    },
    Action {
        button_label: &'static str,
    },
}

#[derive(Clone, Copy)]
pub struct ControlItem {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: ControlKind,
}

#[derive(Clone, Copy)]
pub struct ControlSection {
    pub id: &'static str,
    pub title: &'static str,
    pub default_open: bool,
    pub items: &'static [ControlItem],
}

#[derive(Clone)]
pub struct TelemetryCell {
    pub label: &'static str,
    pub unit: &'static str,
    pub value: String,
}

#[derive(Clone)]
pub struct SpecialActionUi {
    pub label: &'static str,
    pub key_hint: &'static str,
    pub active: bool,
}

#[derive(Clone)]
pub struct HudMetadata {
    pub brand_title: &'static str,
    pub preset_badge: String,
    pub secondary_badge: String,
    pub secondary_badge_warm: bool,
    pub drawer_title: &'static str,
    pub drawer_subtitle: String,
    pub hint_text: &'static str,
    pub telemetry: [TelemetryCell; 6],
    pub special_action: Option<SpecialActionUi>,
    pub orbit_toggle_label: &'static str,
}

#[derive(Default, Clone, Debug)]
pub struct SimInput {
    pub viewport_w: f32,
    pub viewport_h: f32,
    pub primary_drag: bool,
    pub secondary_drag: bool,
    pub shift_down: bool,
    pub drag_delta: [f32; 2],
    pub primary_click_pos: Option<[f32; 2]>,
    pub scroll_y: f32,
    pub key_w: bool,
    pub key_s: bool,
    pub key_a: bool,
    pub key_d: bool,
    pub key_q: bool,
    pub key_e: bool,
    pub key_up: bool,
    pub key_down: bool,
    pub key_left: bool,
    pub key_right: bool,
}

impl SimInput {
    pub fn any_key_held(&self) -> bool {
        self.key_w
            || self.key_s
            || self.key_a
            || self.key_d
            || self.key_q
            || self.key_e
            || self.key_up
            || self.key_down
            || self.key_left
            || self.key_right
    }
}

pub struct StepOutcome {
    pub camera_moved: bool,
    pub sim_time: f32,
    pub reset_accumulation: bool,
}

pub trait Simulation {
    fn id(&self) -> SimId;
    fn theme(&self) -> SimTheme {
        SimTheme::for_sim(self.id())
    }
    fn post_tuning(&self) -> PostTuning {
        PostTuning::default()
    }
    fn post_params(&self, camera_moved: bool, sim_time: f32) -> PostFrameParams;

    fn presets(&self) -> &'static [PresetMeta];
    fn active_preset_index(&self) -> Option<usize>;
    fn apply_preset(&mut self, index: usize);

    fn control_sections(&self) -> &'static [ControlSection];
    fn get_f32(&self, key: &str) -> f32;
    /// Sets a float control. Returns `true` if primary ray-tracing accumulation must reset.
    fn set_f32(&mut self, key: &str, val: f32) -> bool;
    fn get_i32(&self, key: &str) -> i32;
    /// Sets an integer/select/segmented control. Returns `true` if primary accumulation must reset.
    fn set_i32(&mut self, key: &str, val: i32) -> bool;
    fn format_value(&self, key: &str) -> String;

    fn paused(&self) -> bool;
    fn set_paused(&mut self, paused: bool);
    fn auto_orbit(&self) -> bool;
    fn toggle_auto_orbit(&mut self);
    fn reset_camera(&mut self);
    fn trigger_special_action(&mut self) {}
    fn supports_cursor_probe(&self) -> bool {
        false
    }
    fn requires_scene_storage(&self) -> bool {
        false
    }
    fn taa_camera_frame(&self) -> Option<TaaCameraFrame> {
        None
    }

    fn hud_metadata(
        &self,
        assets: &SharedGpuAssets,
        fps: f32,
        sample_count: u32,
        max_samples: u32,
    ) -> HudMetadata;

    fn step(&mut self, dt: f32, input: &SimInput) -> StepOutcome;
    fn rebuild_bind_groups(&mut self, assets: &mut SharedGpuAssets);
    #[allow(clippy::too_many_arguments)]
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
        hard_reset: bool,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    );

    #[allow(clippy::too_many_arguments)]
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
        hard_reset: bool,
        profiler: Option<&mut GpuPassProfiler>,
    ) {
        let ts = profiler.and_then(|p| p.timestamp_writes_for(PassCategory::Raymarch));
        self.encode_frame_timed(
            assets,
            encoder,
            scene_view,
            render_width,
            render_height,
            frame_index,
            jitter,
            dt,
            hard_reset,
            ts,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_frame(
        &mut self,
        assets: &SharedGpuAssets,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        render_width: u32,
        render_height: u32,
        frame_index: u32,
        jitter: [f32; 2],
        dt: f32,
        hard_reset: bool,
    ) {
        self.encode_frame_timed(
            assets,
            encoder,
            scene_view,
            render_width,
            render_height,
            frame_index,
            jitter,
            dt,
            hard_reset,
            None,
        );
    }
}

#[derive(Clone, Debug)]
pub struct PresetOracleRow {
    pub sim: &'static str,
    pub index: usize,
    pub id: &'static str,
    pub exposure: f64,
    pub fov_deg: f64,
    pub key_name: &'static str,
    pub key_value: f64,
}

pub fn all_preset_oracle_rows() -> Vec<PresetOracleRow> {
    let mut rows = Vec::with_capacity(54);
    rows.extend(blackhole::preset_oracle_rows());
    rows.extend(wormhole::preset_oracle_rows());
    rows.extend(binary::preset_oracle_rows());
    rows.extend(warp::preset_oracle_rows());
    rows.extend(supernova::preset_oracle_rows());
    rows.extend(pulsar::preset_oracle_rows());
    rows.extend(starflight::preset_oracle_rows());
    rows.extend(lens_cluster::preset_oracle_rows());
    rows.extend(tde::preset_oracle_rows());
    rows
}

pub fn create_simulation(id: SimId, assets: &mut SharedGpuAssets) -> Box<dyn Simulation> {
    match id {
        SimId::Blackhole => Box::new(blackhole::BlackholeSim::new(assets)),
        SimId::Wormhole => Box::new(wormhole::WormholeSim::new(assets)),
        SimId::BinaryBh => Box::new(binary::BinaryBhSim::new(assets)),
        SimId::WarpDrive => Box::new(warp::WarpDriveSim::new(assets)),
        SimId::Supernova => Box::new(supernova::SupernovaSim::new(assets)),
        SimId::Pulsar => Box::new(pulsar::PulsarSim::new(assets)),
        SimId::Starflight => Box::new(starflight::StarflightSim::new(assets)),
        SimId::LensCluster => Box::new(lens_cluster::LensClusterSim::new(assets)),
        SimId::Tde => Box::new(tde::TdeSim::new(assets)),
    }
}

pub fn step_critically_damped(
    current: f32,
    velocity: f32,
    target: f32,
    omega: f32,
    dt: f32,
) -> (f32, f32) {
    let diff = current - target;
    let exp = (-omega * dt).exp();
    let next = target + (diff + (velocity + omega * diff) * dt) * exp;
    let next_vel = (velocity - omega * (velocity + omega * diff) * dt) * exp;
    if (next - target).abs() < 1e-6 && next_vel.abs() < 1e-6 {
        (target, 0.0)
    } else {
        (next, next_vel)
    }
}

pub fn wrap_angle_delta(delta: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let mut d = (delta + std::f32::consts::PI).rem_euclid(tau);
    if d < 0.0 {
        d += tau;
    }
    d - std::f32::consts::PI
}

pub fn ease_out_cubic(t: f32) -> f32 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}
