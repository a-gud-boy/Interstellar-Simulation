use interstellar_desktop::APP_VERSION;
use interstellar_desktop::renderer::post::MAX_RENDER_DPR;
use interstellar_desktop::sims::SimId;
use std::path::PathBuf;

pub const DEFAULT_MAX_FPS: u32 = 165;

pub fn needs_procedural_sky(sim_id: SimId, sky_mode: i32) -> bool {
    match sim_id {
        SimId::Starflight | SimId::LensCluster => sky_mode >= 1,
        _ => sky_mode == 2,
    }
}

pub struct CliArgs {
    pub start_sim: Option<SimId>,
    pub width: u32,
    pub height: u32,
    pub vsync: bool,
    pub vsync_explicit: bool,
    pub max_fps: u32,
    pub max_fps_explicit: bool,
    pub max_dpr: f32,
    pub max_dpr_explicit: bool,
    pub smoke_frames: Option<u32>,
    pub export_parity: Option<PathBuf>,
    pub parity_sims: Option<String>,
}

pub fn parse_bool_flag(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" => Some(true),
        "off" | "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

pub fn parse_sim_arg(val: &str) -> Result<Option<SimId>, String> {
    let key = val.trim().to_ascii_lowercase();
    if matches!(key.as_str(), "home" | "hub" | "index" | "observatory") {
        return Ok(None);
    }
    SimId::from_cli_name(val)
        .map(Some)
        .ok_or_else(|| val.to_string())
}

pub fn parse_cli_args() -> CliArgs {
    let mut out = CliArgs {
        start_sim: None,
        width: 1280,
        height: 720,
        vsync: true,
        vsync_explicit: false,
        max_fps: DEFAULT_MAX_FPS,
        max_fps_explicit: false,
        max_dpr: MAX_RENDER_DPR,
        max_dpr_explicit: false,
        smoke_frames: None,
        export_parity: None,
        parity_sims: None,
    };
    let mut width_explicit = false;
    let mut height_explicit = false;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        if arg == "--home" || arg == "--hub" {
            out.start_sim = None;
        } else if arg == "--sim" {
            if let Some(val) = it.next() {
                if val.contains(',') || val.eq_ignore_ascii_case("all") {
                    out.parity_sims = Some(val);
                } else {
                    match parse_sim_arg(&val) {
                        Ok(sim) => out.start_sim = sim,
                        Err(bad) => {
                            eprintln!(
                                "[interstellar-desktop] Unknown --sim '{bad}', opening homepage."
                            );
                        }
                    }
                }
            }
        } else if let Some(val) = arg.strip_prefix("--sim=") {
            if val.contains(',') || val.eq_ignore_ascii_case("all") {
                out.parity_sims = Some(val.to_string());
            } else if let Ok(sim) = parse_sim_arg(val) {
                out.start_sim = sim;
            }
        } else if arg == "--export-parity" {
            if let Some(val) = it.next() {
                out.export_parity = Some(PathBuf::from(val));
            }
        } else if let Some(val) = arg.strip_prefix("--export-parity=") {
            out.export_parity = Some(PathBuf::from(val));
        } else if arg == "--width" {
            if let Some(val) = it.next()
                && let Ok(w) = val.parse::<u32>()
            {
                out.width = w.clamp(640, 7680);
                width_explicit = true;
            }
        } else if let Some(val) = arg.strip_prefix("--width=") {
            if let Ok(w) = val.parse::<u32>() {
                out.width = w.clamp(640, 7680);
                width_explicit = true;
            }
        } else if arg == "--height" {
            if let Some(val) = it.next()
                && let Ok(h) = val.parse::<u32>()
            {
                out.height = h.clamp(360, 4320);
                height_explicit = true;
            }
        } else if let Some(val) = arg.strip_prefix("--height=") {
            if let Ok(h) = val.parse::<u32>() {
                out.height = h.clamp(360, 4320);
                height_explicit = true;
            }
        } else if arg == "--vsync" {
            if let Some(val) = it.next()
                && let Some(b) = parse_bool_flag(&val)
            {
                out.vsync = b;
                out.vsync_explicit = true;
            }
        } else if let Some(val) = arg.strip_prefix("--vsync=") {
            if let Some(b) = parse_bool_flag(val) {
                out.vsync = b;
                out.vsync_explicit = true;
            }
        } else if arg == "--max-fps" {
            if let Some(val) = it.next()
                && let Ok(n) = val.parse::<u32>()
            {
                out.max_fps = n.clamp(15, 1000);
                out.max_fps_explicit = true;
            }
        } else if let Some(val) = arg.strip_prefix("--max-fps=") {
            if let Ok(n) = val.parse::<u32>() {
                out.max_fps = n.clamp(15, 1000);
                out.max_fps_explicit = true;
            }
        } else if arg == "--max-dpr" {
            if let Some(val) = it.next()
                && let Ok(d) = val.parse::<f32>()
            {
                out.max_dpr = d.clamp(1.0, 4.0);
                out.max_dpr_explicit = true;
            }
        } else if let Some(val) = arg.strip_prefix("--max-dpr=") {
            if let Ok(d) = val.parse::<f32>() {
                out.max_dpr = d.clamp(1.0, 4.0);
                out.max_dpr_explicit = true;
            }
        } else if arg == "--smoke-frames" {
            if let Some(val) = it.next()
                && let Ok(n) = val.parse::<u32>()
            {
                out.smoke_frames = Some(n.max(1));
            }
        } else if let Some(val) = arg.strip_prefix("--smoke-frames=") {
            if let Ok(n) = val.parse::<u32>() {
                out.smoke_frames = Some(n.max(1));
            }
        } else if arg == "--version" || arg == "-V" {
            println!("Interstellar Desktop {APP_VERSION}");
            std::process::exit(0);
        } else if arg == "--help" || arg == "-h" {
            println!(
                "Interstellar Desktop {APP_VERSION} — Relativistic GPU Simulator Suite\n\n\
                 USAGE:\n  interstellar-desktop [OPTIONS]\n\n\
                 OPTIONS:\n  \
                   --home, --hub           Open Observatory Homepage (default)\n  \
                   --sim <name>            home | blackhole | wormhole | binary | warp | supernova | pulsar | starflight | lens-cluster | tde\n  \
                   --width <px>            Initial window width (default: 1280)\n  \
                   --height <px>           Initial window height (default: 720)\n  \
                   --vsync <on|off>        Initial VSync mode (default: on)\n  \
                   --max-fps <n>           Maximum frame rate cap (default: {DEFAULT_MAX_FPS})\n  \
                   --max-dpr <f>           Render target DPR cap (default: {MAX_RENDER_DPR:.1})\n  \
                   --smoke-frames <n>      Render N live windowed frames and exit cleanly\n  \
                   --export-parity <dir>   Headless clean-canvas PNG export for parity diffing\n  \
                   --version, -V           Print version information\n"
            );
            std::process::exit(0);
        }
    }
    if out.export_parity.is_some() {
        if !width_explicit {
            out.width = 960;
        }
        if !height_explicit {
            out.height = 540;
        }
    }
    out
}

pub fn pick_present_mode(present_modes: &[wgpu::PresentMode], vsync: bool) -> wgpu::PresentMode {
    if vsync {
        wgpu::PresentMode::Fifo
    } else if present_modes.contains(&wgpu::PresentMode::Mailbox) {
        wgpu::PresentMode::Mailbox
    } else if present_modes.contains(&wgpu::PresentMode::Immediate) {
        wgpu::PresentMode::Immediate
    } else {
        wgpu::PresentMode::Fifo
    }
}

pub fn formatted_home_title() -> String {
    format!("Interstellar Observatory · v{}", APP_VERSION)
}

pub fn formatted_window_title(sim: SimId) -> String {
    format!("{} · v{}", sim.window_title(), APP_VERSION)
}
