# Changelog

All notable changes to **Interstellar Simulation** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [v0.1.6.2-beta] - 2026-12-23

- **Gargantua Black Hole Adaptive-Tile Pixelation Hotfix (WebGPU + Native Rust `wgpu` Desktop)**:
  - **Eliminated 8×8 Pixelated Disk Tile Blocks (`sims/blackhole/src/shaders/blackhole.wgsl`)**: Removed the `|| isRefine` detail downgrade in `traceBlackholeGeodesic()` so adaptive-refinement tiles (`cs_refine`) evaluate the exact same fine 3D turbulence and concentric ring shading as `cs_primary` instead of overwriting high-contrast disk tiles with brighter, low-detail 8×8 squares.
  - **Removed Sub-Sample & Radial Detail Discontinuities**: Unified detail evaluation across jittered disk sub-samples (removing `s > 0 && quality < 2` and lowering the transmittance cutoff from `0.32` back to `0.08`), restricted 3D detail-texture skipping (`skipDetailTex`) to negligible vertical/radial weights (`absYNorm > 1.32 || radialEnv < 0.025`) while keeping `concentricLanes` continuous across the disk, and tightened volumetric disk stepping (`diskHStep` / `targetDs`) for smoother moving-camera frames.
  - **Release Hygiene**: Regenerated `sims/blackhole/src/shaders/blackhole.wgsl.js`, bumped PWA service worker cache (`sw.js`) to `v11`, refreshed `desktop/Cargo.lock` and desktop packaging manifests (`AppImage`, `Flatpak`, `Homebrew`, `Winget`), and bumped web and desktop versions to `0.1.6.2 beta` (`desktop/Cargo.toml` `0.1.6-beta.2`).

## [v0.1.6.1-beta] - 2026-12-23

- **Traversable Wormhole Sky Sharpness & Deflection Hotfix (WebGPU + Native Rust `wgpu` Desktop)**:
  - **Eliminated Exterior Sky Blur, Petal Seams & Diagonal Anisotropic Streaks (`sims/wormhole/src/shaders/wormhole.wgsl`)**: Removed the synthetic component-wise `sign(dUV + 1e-6) * ringFootprint` gradient floor in `shadeWormholeSky()` that previously pushed exterior sky fetches to coarse MIP levels (`4–5`) and forced collinear diagonal filter footprints, replacing it with true wrapped 2×2 quad gradients clamped to `[-0.045, 0.045]` (matching `blackhole.wgsl`) and an isotropic fallback strictly on Universe A/B horizon seams.
  - **True Gravitational Deflection Winding & Turning-Point Precision**: Subtracted the flat-space polar sweep `acos(clamp(plOut, -1.0, 1.0))` for same-side rays so `tr.winding`, adaptive-tile `curvHint`, and cursor-probe `THROAT RING` classification reflect genuine gravitational deflection instead of flat-space viewing angle, and tightened `findDnegTurningL()` Newton convergence from `1e-5` to `1e-7` to remove the subtle radial iteration step.
  - **Release Hygiene**: Regenerated `sims/wormhole/src/shaders/wormhole.wgsl.js`, bumped PWA service worker cache (`sw.js`) to `v10`, refreshed `desktop/Cargo.lock` and desktop packaging manifests (`AppImage`, `Flatpak`, `Homebrew`, `Winget`), and bumped web and desktop versions to `0.1.6.1 beta` (`desktop/Cargo.toml` `0.1.6-beta.1`).

## [v0.1.6.0-beta] - 2026-12-23

- **Major Performance, Relativistic Physics, Native Desktop, Deduplication & Verification Upgrade (WebGPU + Native Rust `wgpu` Desktop)**:
  - **Per-Simulator GPU/CPU Speedups & Physics Fidelity (All 9 Engines)**:
    - **`sims/blackhole`**: Overhauled Kerr–Schild raymarching and volumetric disk sampling (`2.0×–3.9×` GPU FPS gain across all 6 presets; Gargantua `58.7 → 152.4 FPS`, Miller's `15.9 → 62.5 FPS` at `1440×810`), replaced approximate polarization with exact Kerr **Walker–Penrose** parallel transport (`max |Δκ| = 1.27e-9`), and freed 13 VGPRs via workgroup-cached probe scratch.
    - **`sims/lens-cluster`**: Accelerated `computeLensTelemetry()` by **`35.8×–43.0×`** (`52.15 → 1.21 ms` at 64 subhalos, `154.95 → 4.33 ms` at 256 subhalos) while fixing high-subhalo mass normalization, eliminated redundant orbit rebakes (`232 → 7–11` bakes, lifting Firefox FPS `+62%` to `~150 FPS` and Chrome to `169 FPS`).
    - **`sims/wormhole`**: Replaced iterative throat integrals with exact Carlson `R_F` (`< 9e-7` rad) + 8-point Gauss–Legendre quadrature, reduced flagged adaptive tiles **`3.05×`** (`10.1% → 3.3%`), and hoisted trigonometric sky shading.
    - **`sims/warp`**: Replaced 32 finite-difference 3D texture fetches per step with exact analytic `f, f', f''` for Alcubierre/Natário/Lentz metrics, reconciled Twin bubble origins, fixed the `T₀₀` flat-core hole, and added non-blocking desktop `AtomicU8` energy-reduction readbacks (`95.5 → 157.0 FPS` Chrome).
    - **`sims/starflight`**: Added workgroup atomic compaction (`128×` fewer global atomics) and early flux culling for the 65,536-star catalog, pre-baked `icrsToSkyFrame` into `star_catalog.bin`, added smooth 3-tier relativistic wrap and hollow-cylinder Ring Gate culling (`2.7×–5.7×` Firefox FPS gain).
    - **`sims/tde`**: Replaced 6.29M `atomicStore` clears with `clearBuffer`, switched `tde_splat.wgsl` to 1-tap scatter (`8×` fewer atomics), cut reset passes `22 → 6`, fixed `maxSlabY` & jet early-out, and synchronized physical Kerr `precessRadVis` precession across Web and Desktop.
    - **`sims/supernova` & `sims/pulsar`**: Fixed all four WGSL `pow(neg, 2.0)` undefined-behavior sites and Crab/Magnetar `minR2 < 77.44` shock-ring clipping (with regression tests), skipped `51.7%` / `56–84%` empty bake voxels, added dual shell+jet clipping, and gated PWN compute passes with analytic corona fallbacks.
    - **`sims/binary`**: Guarded `initFluidState`, removed slider/2.5PN 28-pass fluid reset hitches, added exact 3D tangential + radial GW gradient (`maxErr = 1.82e-13`), and wired live Doppler probe `gApprox`.
  - **Shared Shaders, Web Engine & Liquid Glass HUD**:
    - Optimized `shared/shaders/noise_bake.wgsl` (zero `%` modulo ops, `var<workgroup> sLattice` cutting coarse Worley hashes **`108×`**, `56%` fewer `pcg3d` calls), `post_bloom_prefilter` (`4×` fewer threads), hardware-bilinear `post_bloom_upsample`, 256-wide `post_anamorphic`, and `2×2`-strided `post_histogram`.
    - Collapsed `shared/ui/liquidGlass.js` SVG displacement filter chains from `11 → 1` primitive, eliminated `2×` buffer copies in `buildStoreZipBlob`, and added lazy loading for below-the-fold homepage catalog previews (`258.1 KB` initial payload).
  - **Native Rust `wgpu` Desktop Performance, VRAM & Modularity**:
    - Added triple-buffered async `CinemaRecorder` with parallel fast-PNG worker encoding, compile-time pre-baked blackbody (`4 KB`) & blue-noise (`64 KB`) LUTs (`include_bytes!`), persistent `PipelineCache` across 33+ pipelines, lazy `cinema_accum_buf` & idle `drag_cache` VRAM release, and a unified 128-slot `GpuPassProfiler` wired onto compute simulator passes.
    - Pruned unused `wgpu` GL/EGL/WGL features (`−1.92 MB` / `−9.24%` release binary to `18.8 MB`, 0 warnings), completed per-sim `{mod,physics,presets}.rs` splits for `blackhole`, `wormhole`, `binary`, and `starflight`, rolled out `control_keys` across all 9 sims, and split `desktop/tests/shader_validation_suites/post_and_compute.rs` into focused submodules.
  - **Codebase Deduplication, Oracles, CI & Hooks**:
    - Removed **`−9,005` net LOC** via shared `shared/ui/controlsHudBuilder.js`, `shared/engine/BaseCamera.js` orbit/input primitives, and `shared/testing/browserQaRunner.mjs` across all 9 simulators.
    - Expanded `desktop/tests/physics_parity.rs` to verify all **1,494** JS↔Rust preset & camera fields (strictly failing in CI if `node` is absent), parallelized `scripts/run-tests.mjs --physics` (`3.57s → 1.20s`, **`2.97×`** faster), removed duplicate `main`-push macOS CI runs, fixed `shared/engine/` and `--lib` verification hooks, and verified `9/9` Chrome X11 QA (`226/226`), `9/9` Firefox Wayland NVIDIA QA (`114/114`), and `9/9` WebGPU ↔ Desktop parity (`43.05–50.74 dB` PSNR, `0.9875–0.9980` SSIM).
  - Bumped PWA service worker cache (`sw.js`) to `v9`, refreshed `desktop/Cargo.lock`, packaging manifests, and Flatpak cargo sources, and bumped web and desktop versions to `0.1.6.0 beta` (`desktop/Cargo.toml` `0.1.6-beta.0`).

## [v0.1.5.3-beta] - 2026-12-08

- **Cross-Engine Parity, Desktop Safety, Oracles, Packaging & Architecture Modularization (WebGPU + Native Rust `wgpu` Desktop)**:
  - **All-9-Sim Physics, Uniform & Visual Parity**: Synchronized Kerr–Schild, Morris–Thorne, Binary BH 2.5PN/tidal hydrodynamics, Alcubierre/Natário/Lentz warp, Supernova remnant, Magnetar/Pulsar, Relativistic Starflight, Lens Cluster, and Tidal Disruption Event equations, compute bakes, cursor probes, and Physics Tour / registry metadata (`scripts/sync-metadata.mjs`), refreshed `home/previews/{supernova,tde}.webp` (`scripts/capture-previews.mjs`), and verified `9/9` live WebGPU vs. Native Desktop visual parity (`44.69–50.76 dB` PSNR, `0.988–0.998` SSIM).
  - **Desktop Sandbox Safety, Windows DXC & HUD Hygiene**: Hardened `desktop/src/assets/icon.rs` with `is_packaged_linux_sandbox()` (`APPIMAGE`/`FLATPAK_ID`) guards and quoted `.desktop` paths, bundled Windows SDK `dxcompiler.dll`/`dxil.dll` in Windows release builds, verified full-viewport HUD dock bounds across all 9 simulators in `desktop/tests/headless_render.rs`, and added `pwn_particles_buffer` `COPY_SRC` support for GPU physics validation.
  - **Cross-Platform Oracles, CI & Multi-Platform Packaging**: Added the live 59-metric + 54-preset JS↔Rust oracle (`scripts/export-physics-oracle.mjs`, `desktop/tests/physics_parity.rs`), stale-binary auto-rebuilding in `scripts/parity-diff.mjs`, offline Flatpak crate vendoring (`scripts/generate-flatpak-cargo-sources.mjs`, 354 crates in `packaging/flatpak/cargo-sources.json`), auto NVIDIA/Mesa detection in `launch.sh`, and synchronized versioned manifests via `scripts/render-packaging.mjs`.
  - **Web & Desktop Architecture Modularization**:
    - Extracted shared `shared/engine/BaseWebGPURenderer.js` across all 9 `sims/*/src/engine/Renderer.js` subclasses.
    - Split `shared/ui/base.css` into `shared/ui/css/{tokens,layout,controls,overlays,responsive}.css` (bumped PWA `sw.js` cache to `v8`) and extracted `shared/engine/shell/{diagnostics,graphicsPrefs,cinemaCapture,inputWiring}.js` from `shared/engine/SimAppShell.js`.
    - Modularized `desktop/` into shared `sims/{camera,control_keys}.rs`, `renderer/{device,sky_bake,pipelines}.rs`, `renderer/post/{mod,passes,targets}.rs`, `app/{mod,cli,screenshot,input,export}.rs`, per-simulator `{mod,physics,presets}.rs` modules for `lens_cluster`, `pulsar`, `supernova`, `tde`, and `warp`, and `desktop/tests/shader_validation_suites/`.
  - Bumped web and desktop versions to `0.1.5.3 beta` (`desktop/Cargo.toml` `0.1.5-beta.3`).

## [v0.1.5.2-beta] - 2026-12-07

- **Visual, Performance, Responsive HUD & CI Stability Fixes (WebGPU + Native Rust `wgpu` Desktop)**:
  - **TDE Overexposure & Smoked-Glass Dock Legibility**: Rebalanced `tde.wgsl` emission, `self_intersection` preset (`exposure 0.64`, `bloom 0.34`, `shockIntensity 1.10`, `radius 30.0`), and the `tde` optical post profile across Web and Desktop (`shared/shaders/postConfig.js`, `desktop/src/renderer/post.rs`, `desktop/src/sims/tde.rs`), while deepening smoked-obsidian glass backing and text-shadow contrast in `shared/ui/base.css`.
  - **Responsive HUD & Tour Layout**: Added mutual exclusion between the Controls drawer and Physics Tour card below `1280px` (`shared/engine/SimAppShell.js`) and raised `.tour-card` clearance above the wrapped bottom dock in `shared/ui/base.css` to eliminate overlapping panels at `900px–1200px` viewports.
  - **Black Hole Real-Time FPS & GPU Profiler Timing**: Separated dark-shadow interior curvature from the outer photon-ring silhouette in `sims/blackhole/src/shaders/blackhole.wgsl`, added dynamic real-time vs. paused/Cinema tile-refinement thresholds (`shared/engine/adaptiveTilePass.js`, `desktop/src/renderer/adaptive_tiles.rs`, `sims/blackhole/src/engine/Renderer.js`, `desktop/src/sims/blackhole.rs`) boosting real-time frame rates from ~13 FPS to ~40 FPS, and added `computeTimestampWritesFor()` in `shared/engine/gpuProfiler.js` so compute raymarch & MRI passes report live GPU milliseconds instead of `0.00 ms`.
  - **Warp Drive `2.5c` Wall Banding**: Added blue-noise initial ray jitter and direct `uEnergyVol` sampling per volume substep in `sims/warp/src/shaders/warp.wgsl`, eliminating concentric zebra-stripe banding on the Alcubierre warp wall.
  - **Binary BH Telemetry & Chrome Deprecation**: Wired live `orbitalVelocityC` (`vOrbitalC`), `m1`, `m2`, and `rCavity` in `sims/binary/src/main.js` (fixing `--` readout) and updated `createImageBitmap` in `shared/assets/skyLoader.js` to `imageOrientation: 'from-image'` for zero Chromium console warnings.
  - **Homepage, Accessibility & Math Typography**: Added zero-`innerHTML` `shared/ui/mathFormat.js` for clean `<sub>`/`<sup>` rendering across Physics Tour, Homepage, and TDE controls, fixed the hero CTA `aria-label` (100/100/100 Lighthouse Accessibility / Best Practices / SEO), wired per-simulator accent colors into `#sim-dossier`, and removed redundant `T` unit suffix in `sims/lens-cluster`.
  - **CI & Windows Release Stability**: Serialized headless `wgpu` tests in `desktop/tests/shader_validation.rs` (plus `-- --test-threads=1` in CI workflows and `scripts/run-tests.mjs`) to prevent concurrent DX12 WARP / Vulkan driver crashes (`0xc0000005` on Windows), formatted the `desktop/` crate with `cargo fmt`, bumped PWA `sw.js` cache to `v7`, regenerated packaging manifests, and bumped web and desktop versions to `0.1.5.2 beta` (`desktop/Cargo.toml` `0.1.5-beta.2`).

## [v0.1.5.1-beta] - 2026-12-07

- **Post-WebGL2 WebGPU Compute Pipeline Upgrades (Phases 1–16, WebGPU + Native Rust `wgpu` Desktop)**:
  - **Shared Compute Post-Processing & Engine**:
    - Added 2-pass compute **Physical Auto-Exposure** (`post_histogram.wgsl` 256-bin `var<workgroup>` log2 luminance histogram + `post_exposure.wgsl` temporal eye adaptation) with `Auto Exposure` + EV bias controls synced across all 9 web & desktop simulators.
    - Converted bloom prefilter, 6-level downsample/upsample, and 2-pass anamorphic streaks to `@compute` shaders using `var<workgroup>` tile/row halos (`texture_storage_2d<rgba16float, write>`) with exact per-profile optical tuning parity between web and desktop.
    - Added lossless `rgba32float` storage-buffer **Cinema Accumulation** (`post_cinema_accum.wgsl`) with one-click 128-sample Halton-jittered **Cinema Capture** PNG export (`Shift+P`), **Motion-Vector Reprojected TAA** (`post_taa.wgsl` dual-depth camera reprojection, Catmull–Rom history sampling & disocclusion rejection), runtime-gated **`shader-f16`** post-pipeline acceleration across all 9 web & desktop simulators, and a shared **`dispatchWorkgroupsIndirect` Tile-Based Adaptive Supersampling** framework (`tile_classify.wgsl`, `adaptiveTilePass.js`, `adaptive_tiles.rs`).
    - Added the **Interactive Scientific Cursor Probe** (`KeyX`, 64-byte storage buffer + non-stalling 2-slot `MAP_READ` ring) rolled out across all 9 simulators on both Web and Desktop.
  - **Per-Simulator Compute Physics & Rendering Upgrades**:
    - **`sims/lens-cluster`**: Replaced hardcoded 6-subhalo switch with `var<storage, read>` catalogs (up to 256 NFW subhalos + 32 interactive `Place Mass` clumps + 24 background source galaxies) and a 3-pass `512²` `@compute` deflection/Jacobian (`rgba32float`) & marching-squares caustic baker (`lens_field_bake.wgsl`).
    - **`sims/supernova`**: Added an `80³` `@compute` 3D density, temperature & radial shadow-transmittance LUT (`supernova_bake.wgsl`) replacing the inner 6-step shadow loop with single hardware-trilinear lookups.
    - **`sims/starflight`**: Packed **65,536 real astronomical stars** from the ESA Hipparcos Main Catalog (down to $V = 8.62$) plus 14 nearby faint white/brown dwarfs into `sims/starflight/assets/star_catalog.bin` (`scripts/build-star-catalog.mjs`), driven by a compute SR aberration/Doppler/beaming cull pass (`star_catalog.wgsl`) with instanced quads, 600 pc 3D parallax, and a `Real Catalog` HUD toggle.
    - **`sims/binary`**: Upgraded `tidal.wgsl` from analytic equilibrium relaxation to a real `384²` ping-pong 2D semi-Lagrangian compressible fluid solver driven by the live binary gravitational potential, resolving spiral density waves, L1 bridges, mini-disks, and post-merger shockwaves.
    - **`sims/tde`**: Added 65,536 GPU-simulated Kerr–Paczyński–Wiita debris parcels (`tde_particles.wgsl`) splatted into a `128×48×128` 3D voxel density/shock/velocity grid (`tde_splat.wgsl`) sampled by `tde.wgsl`.
    - **`sims/blackhole`**: Added a persistent compute-evolved `96×24×96` sheared 3D MRI accretion volume (`blackhole_disk_sim.wgsl`), indirect photon-ring tile supersampling, and optional EHT-style Stokes `(I, Q, U)` polarization + B-field tick overlay.
    - **`sims/pulsar`**: Added a lazy-baked `96³` 3D magnetosphere/separatrix volume (`pulsar_mag_bake.wgsl`) and 32,768 storage-buffer PWN wind particles splatted into a `96×32×96` synchrotron torus volume (`pulsar_pwn.wgsl`).
    - **`sims/warp`**: Added a `96³` compute-baked 3D shift-vector & energy-density volume (`warp_metric_bake.wgsl`) supporting a 4th asymmetric **Twin** multi-bubble metric, an equatorial `3D T₀₀ Slice` overlay, and a compute reduction pass (`warp_energy_reduce.wgsl`) streaming live `∫T₀₀⁻` and horizon blueshift hazard readouts to the HUD.
    - **`sims/wormhole`**: Migrated ray-marching to compute + indirect throat photon-sphere supersampling and added linear-light prefiltered Universe A + B sky mipmaps (`shared/shaders/mipmap.wgsl`) with anisotropic `textureSampleGrad` sampling.
  - Bumped PWA service worker cache (`sw.js`) to `v6`, regenerated desktop packaging manifests, and bumped web and native desktop versions to `0.1.5.1 beta` (`desktop/Cargo.toml` `0.1.5-beta.1`).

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
