# Changelog

All notable changes to **Interstellar Simulation** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [v0.1.5.0-beta] - 2026-12-04

- **WebGPU-Only Cutover & Single-Source WGSL Unification (Web + Native Rust Desktop)**:
  - Archived the final dual-backend (WebGL2 + WebGPU) state under tag `v1-dual-backend`, then removed the entire WebGL2/GLSL rendering stack (22 files, ~16.9k LOC: `SharedWebGLPostPipeline.js`, `common.glsl.js`, `post.glsl.js`, all 9 `WebGLRenderer.js`, and all 10 GLSL shaders).
  - Standardized engine naming across the web suite: renamed `SharedWebGPUPostPipeline.js` → `SharedPostPipeline.js`, all 9 `WebGPURenderer.js` → `Renderer.js`, `launchChromeDualCDP` → `launchChromeCDP`, and shared helpers (`createPassProfiler`, `createBlackbodyLUT`, `createBlueNoiseLUT`, `loadSkyTexture`, etc.).
  - Removed legacy `?backend=` URL routing/preservation, `--webgl2`/`--webgpu` flags from `./launch.sh`, Controls drawer backend toggles, homepage backend switcher, and `backend`/`switchBackend` debug handle APIs; bumped PWA `sw.js` cache to `v5`.
  - Added a rich WebGPU-unavailable fallback experience: structured diagnostic `#webgpu-error` overlay (`NO_NAVIGATOR_GPU`, `NO_ADAPTER`, `DEVICE_LOST`, `INIT_FAILED`) with browser/Vulkan tips and Native Desktop app links across all 9 simulators, plus a subtle non-blocking `#webgpu-compat-banner` on the Observatory Homepage when `navigator.gpu` is absent.
  - Repurposed `scripts/parity-diff.mjs` (`node scripts/run-tests.mjs --parity`) to measure **WebGPU vs Native Rust Desktop (`wgpu`)** PSNR/SSIM parity directly, updated all physics/browser/Firefox QA suites, removed obsolete roadmaps from `docs/` (keeping `docs/ideas.md`), updated all docs and agent rules, and bumped web and native desktop versions to `0.1.5.0 beta` (`desktop/Cargo.toml` `0.1.5-beta.0`).

## [v0.1.4.5-beta] - 2026-12-02

- **Smoked Obsidian Liquid Glass UI (Web + Native Rust Desktop)**:
  - Added a shared pure-SVG optical refraction engine (`shared/ui/liquidGlass.js`) computing Snell's Law convex squircle bezel displacement maps with subtle RGB chromatic dispersion (`#lg-refract-pill`, `#lg-refract-sheet`) for Chromium `backdrop-filter: url(#...)`, passive delegated pointer specular tracking, and graceful frosted/solid fallbacks for Firefox, Safari, `reduced-glass`, and `prefers-reduced-transparency`.
  - Redesigned the Observatory Homepage (`home/styles.css`, `home/app.js`, `sw.js` `v4`) around floating Liquid Glass capsule navigation, illuminated CTA and stage selector rail, atmospheric cosmic radial washes, concentric `26px` catalog plates with Fresnel specular rims, and `28px` elevated Dossier & Shortcuts dialogs.
  - Upgraded the shared In-Sim HUD (`shared/ui/base.css`, `shared/engine/SimAppShell.js`) across all 9 simulators with Liquid Glass telemetry vessels, circular Home orb, floating capsule controls and command dock, glass droplet sliders, and concentric Help/Profiler/Tour overlays.
  - Brought Liquid Glass parity to the native Rust `wgpu` + `egui` desktop app (`desktop/shaders/glass_blur.wgsl`, `desktop/src/ui/theme.rs`, `desktop/src/ui/controls/widgets.rs`, `desktop/src/ui/hud/dock.rs`, `desktop/src/ui/home/cards.rs`) with smoked-glass chroma/luminance lift, Fresnel specular top rims, concentric capsule geometry, and droplet sliders, and bumped web and native desktop versions to `0.1.4.5 beta` (`desktop/Cargo.toml` `0.1.4-beta.5`).

## [v0.1.4.4-beta] - 2026-12-02

- **Precision Astronomical Instrument Redesign (Web + Native Rust Desktop)**:
  - Unified both the web Observatory Homepage / Shared In-Sim HUD (`index.html`, `home/*`, `shared/ui/*`) and the native Rust `wgpu` + `egui` desktop UI (`desktop/src/ui/*`, `desktop/src/sims/mod.rs`) around matte obsidian carbon surfaces (`#08090c` / `#0d1017`), crisp `1px` optical hairlines, tight `2px`–`4px` architectural radii, `2px` top spectral rules, and machined rectangular range sliders while preserving per-simulator spectral accents.
  - Vendored SIL OFL **Space Grotesk** and **IBM Plex Sans** fonts for both web (`shared/assets/fonts/*.woff2`, `shared/ui/fonts.css`, `sw.js` `v3`) and native desktop (`desktop/assets/fonts/*.ttf`) alongside system/math glyph fallbacks.
  - Redesigned the Observatory Homepage opening stage with a borderless single-line header (`IntersectionObserver` scroll separation on web, zero idle `rAF`), monumental horizon-anchored display title, lower-edge 9-engine **Optical Engine Selector Rail**, scrollable filterable catalog, and refined Quick-Inspect Dossier & Shortcuts modals.
  - Expanded desktop `CATALOG` in `desktop/src/ui/home/mod.rs` from 8 to all 9 simulators (adding `TDE Shred`), aligned packaging licenses to `GPL-3.0-only`, and bumped web and native desktop versions to `0.1.4.4 beta` (`desktop/Cargo.toml` `0.1.4-beta.4`).

## [v0.1.4.3-beta] - 2026-11-28

- **Universal In-Sim Help Menu (`?` / `F1`, Web + Native Rust Desktop)**:
  - Added a dedicated Observatory-glass **Help** pill (`#btn-help-menu`) and modal dialog (`shared/ui/helpMenu.js`, wired via `shared/engine/SimAppShell.js` and styled in `shared/ui/base.css`) present across all 9 web simulators (`blackhole`, `wormhole`, `binary`, `warp`, `supernova`, `pulsar`, `starflight`, `lens-cluster`, `tde`).
  - Implemented full 1:1 native Rust `egui` Help Menu parity (`desktop/src/ui/hud/help.rs`, `desktop/src/ui/hud/topbar.rs`, `desktop/src/ui/theme.rs`, `desktop/src/main.rs`) across all 9 desktop simulators.
  - Features 3 contextual tabs (**Controls & Keys** with per-sim camera bindings & universal shortcuts, **Physics & Presets** with governing metric equation, specs, clickable 6-preset switcher, and Physics Tour launcher, and **Observatory & Tips** with workflow guidance and Quick Actions), plus `KeyC` Controls drawer toggle parity on web and `?` / `F1` / `Esc` keyboard support.
  - Updated Observatory Homepage controls reference (`index.html`, `desktop/src/ui/home/dossier.rs`), bumped PWA service worker cache (`sw.js` `v2`), and bumped web and native desktop versions to `0.1.4.3 beta` (`desktop/Cargo.toml` `0.1.4-beta.3`).

## [v0.1.4.2-beta] - 2026-11-28

- **9th Engine — Tidal Disruption Event (`sims/tde`, WebGL2, WebGPU & Native Rust Desktop)**:
  - Added relativistic Kerr–Newman tidal disruption ray-tracer (`u(M_BH, a*)` Hills radius, relativistic apsidal precession, self-intersection nozzle shock, fallback debris stream, and multi-temperature accretion disk) with 6 observatory presets (`Deep Plunge Disruption`, `Kerr Spin Precession`, `Hills Horizon Limit`, `Fallback Accretion Flare`, `Sub-Eddington Tail`, `IMBH Optical Tidal`), live `KeyT` time-stream toggle, and `home/previews/tde.webp`.
- **Observatory Platform, Touring, Audio & Recording (Web + Desktop)**:
  - Upgraded the Observatory Homepage (`index.html`, `home/app.js`) into a zero-GPU static launcher, added Guided Physics Tours (`shared/physicsTour.json`, `desktop/src/ui/hud/tour.rs`), shareable `#s=` URL state (`shared/engine/urlState.js`), persistent display/DPR profiles (`shared/engine/graphicsProfile.js`, `desktop/src/settings.rs`), Cinema Frame Sequence / Video Recorder (`shared/engine/cinemaRecorder.js`, `desktop/src/recorder.rs`), and interactive WebAudio gravitational/EM sonification (`KeyM`, `shared/engine/sonification.js`).
- **Live GPU Telemetry, Visual Parity Bench, PWA & Packaging**:
  - Added hardware-timed live GPU Pass Profiler overlay (`KeyG`, `shared/engine/gpuProfiler.js`, `desktop/src/renderer/profiler.rs`), cross-backend PSNR/SSIM/MAE parity harness (`scripts/parity-diff.mjs`, `desktop --export-parity`), lightweight PWA manifest + lazy-cache service worker (`manifest.webmanifest`, `sw.js`, `shared/engine/pwaRegister.js`), and multi-platform desktop packaging (`packaging/`, `scripts/render-packaging.mjs`).
  - Bumped web and native desktop versions to `0.1.4.2 beta` (`desktop/Cargo.toml` `0.1.4-beta.2`).

## [v0.1.4.1-beta] - 2026-11-28

- **Gravitational Lens & Cluster Caustic Ray-Tracer (`sims/lens-cluster`, WebGL2, WebGPU & Native Rust Desktop)**:
  - Added the 8th Observatory engine featuring exact Point-Mass, SIE elliptical, and NFW + subhalo dark-matter cluster halos, analytical magnification caustics (`det A = 1 / |μ|`), Fermat arrival-time contours, and interactive source-plane dragging (`T` toggles Drag Source ↔ Orbit View; `Shift+Drag` moves the background galaxy) with 6 observatory presets (`Perfect Einstein Ring`, `Einstein Cross`, `JWST Giant Cluster Arcs`, `Fold Caustic Merger`, `Microlensing Flash`, `Caustic & Fermat Bench`).
  - Integrated `lens-cluster` into unified metadata (`shared/sims.json`, `desktop/src/sims/registry.rs`, `home/catalogData.js`), `home/previews/lens-cluster.webp`, `shared/shaders/postConfig.js`, and CI/QA harnesses (`physics_check.mjs`, `physics_parity.rs`, `headless_render.rs`).
- **Canonical App Icon & Multi-Platform Desktop Branding**:
  - Designed the vector Observatory app icon (`shared/assets/app-icon.svg`) and added `scripts/generate-icons.mjs` to derive `shared/assets/app-icon-256.png`, `favicon.ico`, `desktop/assets/app-icon.ico`, and `desktop/assets/AppIcon.icns`.
  - Wired icons across web (`index.html`), native Windows PE resources (`desktop/build.rs`), macOS `.app` bundle (`desktop/build-macos.sh`), and Linux Wayland/X11 + `hicolor`/`.desktop` integration (`desktop/src/assets/icon.rs`, `desktop/src/main.rs`), and added `shared/tests/shared_check.mjs` + CI workflow path coverage.
- **Observatory Switcher & Topbar Polish**:
  - Updated the shared web switcher (`shared/ui/simSwitcher.js`, `shared/ui/base.css`) and native desktop topbar (`desktop/src/ui/hud/topbar.rs`), and bumped web and native desktop versions to `0.1.4.1 beta`.

## [v0.1.4.0-beta] - 2026-11-28

- **Full-Lifecycle Supernova Overhaul (WebGL2, WebGPU & Native Rust Desktop)**:
  - Replaced the uniform remnant nebula with a logarithmic full-lifecycle core-collapse detonation (`0.0005 yr` / ~4.4 hr) through aged Sedov–Taylor remnant (`18,000 yr`), driven by a new **Detonate / Stop (`T`)** live ~22 s evolution sweep and sub-year to light-year telemetry (`AU` / `ly`).
  - Added 3-octave Rayleigh–Taylor filament sculpting, turbulent boiling fireball with breakout dust sublimation and UV blast-wave shell, helical MHD bipolar jets with Mach bow-shock caps, SN 1987A clumpy beaded circumstellar ring, Chandra-style concentric synchrotron PWN torus, Veil folded silk shock curtains, forward blast-wave rim, and sculpted dark Bok pillars with Wrenninge multi-scattering rims.
  - Added 6 lifecycle presets (`Shock Breakout`, `SN 1987A Ring`, `Crab Filament Shell`, `Veil Shock Curtains`, `Hubble SHO Pillars`, `Pulsar Cathedral`), live **Bipolar Asymmetry** (`bipolarPower`) and **Relativistic Jets** (`jetPower`) controls (176-byte UBO across GLSL, WGSL, and Rust), and a third **`Chandra / JWST`** composite spectral palette alongside **Hubble SHO** and **True Color**.
  - Updated unified Observatory metadata (`shared/sims.json`, `desktop/src/sims/registry.rs`, `home/catalogData.js`), regenerated `home/previews/supernova.webp`, and bumped web + desktop app version to `0.1.4.0 beta`.

## [v0.1.3.1-beta] - 2026-11-27

- Performance Roadmap Phase P1 (Shared Runtime & Canvas):
  - Added converged-idle frame gating, default `1.5×` render DPR cap + `0.75×` interactive drag scale, zero-allocation hot loops, cached camera bases, 85 ms HUD telemetry throttling, and CSS compositing cleanup across all 7 simulators.
- Performance Roadmap Phase P2 (Post-Processing, Hybrid HDR & LUTs):
  - Switched shared scene/bloom/anamorphic targets to `rg11b10ufloat` / `r11f_g11f_b10f` while keeping `rgba16float` TAA history, hoisted static post UBOs, added pre-baked LUTs (`scripts/bake-luts.mjs`, `shared/assets/physicalLutsData.js`), GPU procedural sky bake (`shared/shaders/sky_bake.wgsl`), and non-blocking sky loading.
- Performance Roadmap Phase P3 (Per-Simulator Optimizations):
  - Applied algorithmic, shader, and engine optimizations across all 7 simulators (`blackhole`, `warp`, `supernova`, `starflight`, `pulsar`, `wormhole`, `binary`) with full WebGL2, WebGPU, and canonical `.wgsl` parity.
- Performance Roadmap Phase P4 (Native Rust Desktop):
  - Added default `1.5×` render DPR cap + `0.75×` drag scale, hybrid `Rg11b10Ufloat`/`Rgba16Float` HDR targets, converged `ControlFlow::Wait`/`WaitUntil` idle power mode, dirty-gated glass blur, merged single-pass swapchain blit + `egui`, removed the 48 MiB `'static OnceLock` sky RAM cache, parallelized blue-noise LUT generation, added async homepage WebP preview decoding, cached per-sim pipelines, hoisted static post UBOs, deduplicated `egui` text shaping, and enabled `panic = "abort"` in `[profile.release]`.

## [v0.1.3.0-beta] - 2026-11-27

- Organization Roadmap Phase O1:
  - Added GPL-3.0 `LICENSE`, `CHANGELOG.md`, `CONTRIBUTING.md`, and `.gitattributes` (LF normalization).
  - Removed unused `glam` and `serde` dependencies from `desktop/Cargo.toml` and refreshed `desktop/Cargo.lock`.
  - Resolved all `cargo clippy --all-targets -- -D warnings` diagnostics and formatted `desktop/` with `rustfmt`.
  - Expanded `.github/workflows/web-ci.yml` with Linux Rust `fmt`, `clippy`, `physics_parity`, and `shader_validation` checks, added `shader_validation` to `.github/workflows/build-macos.yml`, and added native Linux & Windows release builds in `.github/workflows/release-desktop.yml`.
- Organization Roadmap Phases O2–O6:
  - Single-source `.wgsl` files with `scripts/sync-wgsl.mjs --check/--write` keeping all 10 `.wgsl.js` wrappers in lockstep.
  - Unified simulator metadata source of truth (`shared/sims.json`) with `scripts/sync-metadata.mjs --check/--write` generating `shared/simRegistry.js`, `home/catalogData.js`, `desktop/src/sims/registry.rs`, and dynamic flag discovery in `launch.sh`.
  - Migrated all 7 web simulators into canonical `sims/<id>/` directories with standardized 5-file `src/engine/{CameraController,Physics,Presets,WebGLRenderer,WebGPURenderer}.js` layouts, canonical Rust slugs (`binary.rs`, `warp.rs`), and relocated `docs/ideas.md`.
  - Extracted shared web engine and QA modules (`shared/engine/{SharedWebGLPostPipeline,SharedWebGPUPostPipeline,SimAppShell,BaseCamera}.js` and `shared/testing/firefoxQaRunner.mjs`) with extended `shared/tests/shared_check.mjs` contract checks.
  - Modularized `desktop/src/ui/` into `mod.rs`, `theme.rs`, `home/{mod,cards,dossier}.rs`, `hud/{mod,topbar,dock}.rs`, and `controls/{mod,widgets}.rs`.

## [v0.1.2.1-beta] - 2026-11-25

- Overhauled the Observatory Homepage layout, category filtering, and quick-inspect dossiers (`index.html`, `home/`, `desktop/src/ui/home.rs`).
- Fixed HUD centering and responsive alignment across web and desktop simulators.

## [v0.1.2-beta] - 2026-11-25

- Added the Observatory Homepage (`index.html`, `home/`, and native `desktop/` home screen) as the default landing experience with zero idle GPU usage and `?sim=<alias>` deep-link routing.
- Added WebP simulator preview assets (`home/previews/*.webp`) and headless rendering tests (`desktop/tests/headless_render.rs`).

## [v0.1.1-beta] - 2026-11-24

- Reorganized shared web assets, shaders, and UI components under `shared/`.
- Unified web and desktop verification under `scripts/run-tests.mjs` and added Git/agent verification hooks.
- Bumped native desktop crate to `0.1.1-beta`.

## [v0.1.0-beta] - 2026-11-24

- Initial native Rust (`wgpu` + `egui`) desktop suite (`desktop/`) with 1:1 parity across all 7 simulators and GitHub Actions macOS Universal Binary packaging.
- Completed 7 dual-backend **WebGL2 + WebGPU** relativistic simulators: Black Hole (**Gargantua**), Traversable Wormhole, Binary Black Hole Inspiral, Alcubierre/Natário/Lentz Warp Drive, Volumetric Supernova Remnant, Magnetar/Millisecond Pulsar, and Relativistic Starflight.
