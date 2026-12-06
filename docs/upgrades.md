# Post-WebGL2 WebGPU Upgrade Roadmap

> **Baseline:** `v0.1.5.0-beta` (WebGPU-only web suite + native Rust `wgpu` desktop app sharing single-source `.wgsl` shaders).
> **Scope:** Concrete architectural, visual, physics, and performance upgrades unlocked now that WebGL2 / GLSL ES 3.00 parity constraints have been removed.

---

## Current Baseline Audit

Even after removing the WebGL2 backend, the rendering stack still carries several WebGL2-era compromises:

- **Minimal compute usage:** Out of 20 `.wgsl` modules across `shared/shaders/` and `sims/*/src/shaders/`, only two use `@compute` (`shared/shaders/noise_bake.wgsl` and `sims/binary/src/shaders/tidal.wgsl`).
- **No storage buffers or workgroup memory:** Zero shaders currently use `var<storage>` or `var<workgroup>`, and zero use optional `f16` ALU acceleration.
- **Fragment-bound ray-marching:** All 9 simulators execute their full geodesic/volumetric ray-march in fragment shaders backed solely by fixed `var<uniform>` structs, one static shared 3D noise texture (`uVolumeNoise`), and 2D LUT/sky textures.
- **Raster-heavy post-processing:** `shared/engine/SharedPostPipeline.js` runs 15+ full-screen fragment render passes per frame with static scalar exposure (`post_composite.wgsl`) and non-reprojected TAA (`post_taa.wgsl`).

### Architectural Guardrails for All Upgrades

1. **Single-Source WGSL & Desktop `wgpu` Parity:** Every standard WebGPU feature below (`@compute`, `var<storage>`, `var<workgroup>`, `texture_storage_2d`, `texture_3d`, `dispatchWorkgroupsIndirect`, `MAP_READ` readback rings) is supported natively in Rust `wgpu` (`desktop/`). Keep `.wgsl` shaders canonical and regenerate `.wgsl.js` wrappers via `node scripts/sync-wgsl.mjs --write`.
2. **Optional Feature Gating:** Gate non-core GPU features (such as `shader-f16` or `subgroups`) behind runtime `device.features.has(...)` detection with automatic `f32` fallbacks so Firefox, Chrome, Linux/Wayland, Windows, and macOS stay universally supported.
3. **Zero-Bundler Static Web Compatibility:** Keep browser-side additions pure ES modules with zero build step and GitHub Pages compatibility.

---

## 1. Shared Engine & Post-Processing Upgrades (All 9 Sims + Desktop)

### 1.1 Physical Auto-Exposure via Compute Luminance Histogram
- **Current bottleneck:** `shared/shaders/post_composite.wgsl` multiplies HDR radiance by a fixed manual `exposure` uniform (`u.res_exposure_bloom.z`). Extreme dynamic-range swings (diving near a photon ring, boosting `starflight` to high $\gamma$, or viewing bright `supernova` shocks) either clip highlights or crush shadows without manual slider tuning.
- **WebGPU upgrade:**
  - Add a 2-pass compute luminance histogram:
    1. **Histogram pass (`@compute`):** Accumulate log2 luminance bins per 16×16 tile in `var<workgroup>` atomic counters, then merge into a 256-bin `var<storage, read_write>` histogram buffer.
    2. **Adaptation pass (`@compute`, 1 workgroup):** Compute percentile-trimmed log-average luminance and smoothly adapt exposure over `dt` (eye-adaptation tau up/down) into a 16-byte storage buffer read by `post_composite.wgsl`.
  - Expose an optional **Auto Exposure** toggle alongside manual EV compensation in the shared HUD.
- **Impact / Effort:** High visual polish across all 9 sims · Low–Medium effort.

### 1.2 Compute Post-Processing with `var<workgroup>` Shared Memory
- **Current bottleneck:** `shared/engine/SharedPostPipeline.js` dispatches 14 separate fragment passes for bloom prefilter, 6-level Jimenez downsample, 5-level tent upsample, and 2-pass anamorphic streaks, incurring full rasterizer setup and repeated texture bandwidth per pass.
- **WebGPU upgrade:**
  - Convert bloom downsample/upsample and separable anamorphic passes to `@compute` shaders writing `texture_storage_2d<rgba16float, write>`.
  - Load tile halos into `var<workgroup>` shared memory so neighboring taps avoid redundant global texture fetches, and fuse multi-mip reductions per dispatch (Single-Pass Downsampler pattern).
- **Impact / Effort:** Noticeable frame-time reduction on high-DPI / 4K displays · Medium effort.

### 1.3 Motion-Vector Reprojected TAA & Lossless `rgba32float` Cinema Accumulation
- **Current bottleneck:** `shared/shaders/post_taa.wgsl` samples `uHistoryTex` at the exact same `in.uv` with no motion reprojection, forcing aggressive history resets/variance clamping whenever the camera orbits or parameters animate. Progressive static accumulation is also bounded by `rgba16float` precision.
- **WebGPU upgrade:**
  - Emit per-pixel 2D screen-space motion vectors (derived from previous-frame camera reprojection and/or ray-hit world-space velocity) into a lightweight `rg16float` target alongside HDR radiance so `post_taa.wgsl` warps history samples cleanly during camera movement.
  - Add an optional `rgba32float` storage-buffer accumulation mode for paused / high-resolution "Cinema Capture" stills (128+ unbiased jittered samples with zero half-float banding).
- **Impact / Effort:** Eliminates orbit ghosting/shimmering and enables publication-grade still exports · Medium effort.

### 1.4 Interactive Scientific Cursor Probe (Async GPU Readback)
- **Current bottleneck:** HUD readouts only show global camera/preset parameters; users cannot inspect physical quantities at a specific point on screen.
- **WebGPU upgrade:**
  - Bind a tiny 64-byte `var<storage, read_write>` probe buffer to the ray-march pass.
  - The invocation matching the hovered pixel writes exact local quantities—e.g., gravitational redshift $g$, impact parameter $b$, Kretschmann scalar, plasma temperature $T$, optical depth $\tau$, or lensing magnification $\mu$—and reads them back asynchronously using a non-stalling 2-slot `MAP_READ` ring (mirroring `shared/engine/gpuProfiler.js`).
- **Impact / Effort:** Unique educational/scientific feature across all 9 sims · Low–Medium effort.

### 1.5 Tile-Based Adaptive Supersampling (`dispatchWorkgroupsIndirect`)
- **Current bottleneck:** Fragment ray-marchers (`warp` up to 720 steps, `binary` 400, `blackhole` 360) spend uniform sample budgets on flat background sky and razor-thin high-curvature features (photon rings, Einstein rings, caustics, wormhole throat rims).
- **WebGPU upgrade:**
  - Move primary ray-marching into an 8×8 `@compute` pass.
  - Have each workgroup measure local radiance/deflection-angle variance in `var<workgroup>` memory and atomically append high-curvature tile coordinates to a `var<storage, read_write>` worklist + indirect dispatch argument buffer.
  - Run a second `dispatchWorkgroupsIndirect` refinement pass that shoots 4×–8× stratified sub-pixel rays *only* on flagged tiles.
- **Impact / Effort:** Dramatically sharper photon rings and caustics at a fraction of brute-force supersampling cost · High effort.

### 1.6 Optional `shader-f16` Acceleration
- **Current bottleneck:** All math (including volumetric noise blending, color space transforms, and post-processing) executes in `f32`, increasing VGPR pressure in long shaders like `pulsar.wgsl` (1,459 lines) and `starflight.wgsl` (1,438 lines).
- **WebGPU upgrade:**
  - Feature-detect `shader-f16` on adapter/device creation.
  - Keep relativistic geodesic RK4 integration and world coordinates in `f32`, while running volumetric shading, spectral blending, and post-processing kernels in `f16` when supported (with automatic `f32` shader variant fallback).
- **Impact / Effort:** 1.2×–1.8× shader throughput boost on modern NVIDIA, AMD, and Apple Silicon GPUs · Medium effort.

---

## 2. Per-Simulator WebGPU-Unlocked Upgrades

### 2.1 Gravitational Lensing Observatory (`sims/lens-cluster`)
- **Key file:** `sims/lens-cluster/src/shaders/lens-cluster.wgsl`
- **Current WebGL2-era bottleneck:** `getSubhaloData()` hardcodes **6** subhalos inside a `switch (idx)` statement, and background galaxies/caustics evaluate inline loops (`20`–`28` iterations) for every pixel on every frame.
- **WebGPU upgrade:**
  - Replace hardcoded subhalos and background sources with dynamic **`var<storage, read>` catalogs** supporting hundreds of NFW subhalos, galaxies, and interactive drag-and-drop mass clumps.
  - Add a **compute deflection & Jacobian pre-pass** writing $(\alpha_x, \alpha_y, \kappa, \gamma)$ into a `texture_storage_2d<rgba32float, write>` whenever lens parameters change, plus exact critical-curve and source-plane caustic extraction via compute marching/splatting.
  - Enables true **multi-plane gravitational lensing** without $O(N)$ per-pixel ray cost.

### 2.2 Tidal Disruption Event (`sims/tde`)
- **Key file:** `sims/tde/src/shaders/tde.wgsl`
- **Current WebGL2-era bottleneck:** `evalTidalDebris()` models the disrupted stellar stream with an analytic procedural curve rather than evolving actual debris trajectories.
- **WebGPU upgrade:**
  - Simulate **50k–200k stellar debris parcels** directly on the GPU in a `var<storage, read_write>` particle buffer, integrating Kerr geodesics + pressure/shock-heating (SPH-lite or grid-based P2G) each frame via `@compute`.
  - Splat particle density, velocity, and shock temperature into a **3D voxel grid (`texture_3d`)** sampled by the Kerr ray-marcher.
  - Apsidal precession, stream self-intersection nozzle shocks, fallback accretion, and circularization emerge from real GPU dynamics instead of scripted envelopes.

### 2.3 Supernova Remnant & Nebula (`sims/supernova`)
- **Key file:** `sims/supernova/src/shaders/supernova.wgsl`
- **Current WebGL2-era bottleneck:** `evalShadowExtinction()` runs a 6-step shadow march *inside* the 160-step primary ray-march loop (`160 × 6` noise evaluations per pixel), limiting resolution and volumetric detail.
- **WebGPU upgrade:**
  - Run a compute pre-pass (triggered on age/turbulence/preset changes) that bakes a **3D volumetric density, emissivity, and radial/spherical shadow-transmittance LUT** into a `texture_3d`.
  - Replacing the inner shadow ray-march with a single hardware-trilinear `texture_3d` lookup frees enough GPU budget to render much sharper Rayleigh–Taylor filaments, dusty Bok pillars, pulsar-wind cavities, and richer multi-scattering at higher FPS.

### 2.4 Binary Black Hole Inspiral (`sims/binary`)
- **Key files:** `sims/binary/src/shaders/tidal.wgsl`, `sims/binary/src/shaders/binary.wgsl`
- **Current WebGL2-era bottleneck:** `tidal.wgsl` already runs as a compute shader (`texture_storage_2d<rgba16float, write>`), but its physics was kept as a simple relaxation toward an analytic 6-segment Bezier `evalEquilibrium()` to stay in parity with the old WebGL2 ping-pong FBO fallback.
- **WebGPU upgrade:**
  - Replace the equilibrium relaxation in `tidal.wgsl` with a **real 2D/3D GPU-advected fluid or particle circumbinary disk** (semi-Lagrangian Navier–Stokes velocity/density/temperature grids or storage-buffer SPH under the live binary gravitational potential).
  - Unlocks genuine spiral density waves, L1 tidal bridge stripping, mini-disk accretion streams, and post-merger shockwaves.

### 2.5 Relativistic Starflight (`sims/starflight`)
- **Key file:** `sims/starflight/src/shaders/starflight.wgsl`
- **Current WebGL2-era bottleneck:** `evalSpectralStarLayer()` synthesizes procedural 3D hash-grid stars rather than real astronomical objects.
- **WebGPU upgrade:**
  - Pack a compact **real astronomical catalog** (e.g., Hipparcos / bright Gaia subset: 50k–100k real stars with 3D Cartesian coordinates, effective temperature $T_{\text{eff}}$, and absolute magnitude, ~1–2 MB binary) into a `var<storage, read>` buffer.
  - Transform and cull stars in a compute pass (applying exact Lorentz aberration, relativistic Doppler/Planck chromaticity shift, beaming, and true 3D parallax) and render them via instanced quads or compute splatting—letting users literally fly *through* Orion, Sirius, and the Pleiades in 3D at $0.999c$.

### 2.6 Gargantua Black Hole (`sims/blackhole`)
- **Key file:** `sims/blackhole/src/shaders/blackhole.wgsl`
- **Current WebGL2-era bottleneck:** `evalDiskVolume()` advects static shared 3D noise inline across up to 360 Kerr–Schild geodesic steps.
- **WebGPU upgrade:**
  - **Sheared 3D MRI accretion volume:** Maintain a persistent compute-evolved 3D accretion disk density/temperature/magnetic-field volume (`texture_3d`) with true Keplerian differential shear and turbulent clumps instead of static procedural noise advection.
  - **Adaptive photon-ring supersampling:** Use tile-based indirect compute refinement (Section 1.5) to resolve razor-sharp $n=1$ and $n=2$ photon sub-rings cleanly.
  - **Synchrotron Polarization Mode:** Parallel-transport linear polarization vectors (Stokes $I, Q, U$) along geodesics for an optional EHT-style magnetic-field tick overlay.

### 2.7 Magnetar / Millisecond Pulsar (`sims/pulsar`)
- **Key file:** `sims/pulsar/src/shaders/pulsar.wgsl`
- **Current WebGL2-era bottleneck:** At 1,459 lines, `pulsar.wgsl` evaluates magnetosphere geometry, `6 × 6` field-band substeps, and relativistic beams analytically inside a 225-step fragment loop.
- **WebGPU upgrade:**
  - Compute-bake the **3D retarded-dipole / force-free magnetosphere, separatrix current sheets, and pair-cascade plasma density** into a co-rotating `texture_3d` (rebuilt only when inclination $\alpha$, spin period, or light-cylinder radius changes).
  - Add a storage-buffer **pulsar wind nebula (PWN) particle emitter** feeding the striped wind and synchrotron torus, sharply cutting fragment ALU cost while elevating visual sharpness.

### 2.8 Alcubierre / Natário / Lentz Warp Drive (`sims/warp`)
- **Key file:** `sims/warp/src/shaders/warp.wgsl`
- **Current WebGL2-era bottleneck:** `evalShape()` evaluates fixed analytic `tanh` warp-bubble profiles inline over up to 720 geodesic steps.
- **WebGPU upgrade:**
  - Pre-bake arbitrary **3D shift-vector $\vec{\beta}(x,y,z)$ and metric-gradient volumes** into a `texture_3d` via compute—enabling custom, asymmetric, or multi-bubble metrics at constant lookup cost per geodesic step.
  - Add a compute reduction pass that integrates the live **weak/null energy condition ($T_{00}$) violation** across the bubble wall and accumulates blueshift-horizon photon energy density for the HUD and 3D slice overlay.

### 2.9 Traversable Wormhole (`sims/wormhole`)
- **Key file:** `sims/wormhole/src/shaders/wormhole.wgsl`
- **Current WebGL2-era bottleneck:** Uniform ray-march budgets across all pixels (up to 320 steps) despite extreme ray winding and magnification right along the throat photon sphere ($b \approx b_0$).
- **WebGPU upgrade:**
  - Pair **tile-adaptive compute supersampling** around the throat photon sphere with **prefiltered dual-universe sky mipmaps/cubemaps** so high-order Einstein rings and inverted secondary images inside the throat stay crisp and alias-free during traversal.

---

## 3. Single-Pass Execution Phases

Each phase below is scoped to be designed, implemented (WebGPU + single-source WGSL + native Rust `desktop/` `wgpu` parity), and verified within **one single agent pass**. Per repository invariants, every simulator-specific phase edits **only one** directory under `sims/<id>/` (plus its matching `desktop/` module).

### Quick Phase Matrix

| Phase | Track | Status | Target Scope | Prerequisites | Est. Complexity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Shared | Completed | Compute Auto-Exposure (Histogram + Eye Adaptation) | None | Low–Medium |
| **Phase 2** | Shared | Completed | Interactive Scientific Cursor Probe + `blackhole` Pilot | None | Low–Medium |
| **Phase 3** | Shared | Completed | Compute Bloom & Anamorphic Streaks (`var<workgroup>`) | None | Medium |
| **Phase 4** | Shared | Completed | Lossless `rgba32float` Cinema Accumulation & Export | None | Low–Medium |
| **Phase 5** | Shared | Completed | Motion-Vector Reprojected TAA | None | Medium–High |
| **Phase 6** | Shared | Completed | Optional `shader-f16` Gating & Post-Pipeline Variant | None | Medium |
| **Phase 7** | Shared | Completed | Tile-Based Indirect Supersampling Framework + `wormhole` Pilot | None | High |
| **Phase 8** | Per-Sim | Completed | `sims/lens-cluster` — Storage Halo Catalog & Compute Deflection/Caustic Map | None | Medium |
| **Phase 9** | Per-Sim | Completed | `sims/supernova` — Compute-Baked 3D Density & Shadow-Transmittance LUT | None | Medium |
| **Phase 10** | Per-Sim | Completed | `sims/starflight` — Real Hipparcos/Gaia 3D Star Catalog (`var<storage>`) | None | Medium–High |
| **Phase 11** | Per-Sim | Completed | `sims/binary` — GPU Fluid/Advected Circumbinary Disk in `tidal.wgsl` | None | High |
| **Phase 12** | Per-Sim | Completed | `sims/tde` — GPU Compute Kerr Debris Particles + 3D Voxel Splatting | None | High |
| **Phase 13** | Per-Sim | Completed | `sims/blackhole` — Sheared 3D MRI Volume, Photon-Ring Refinement & Stokes Overlay | Phase 7 (optional) | High |
| **Phase 14** | Per-Sim | Completed | `sims/pulsar` — Compute-Baked 3D Magnetosphere LUT + PWN Particles | None | Medium–High |
| **Phase 15** | Per-Sim | Completed | `sims/warp` — Compute-Baked 3D Shift-Vector Volume & Live $T_{00}$ Integral | None | Medium |
| **Phase 16** | Polish | Completed | `sims/wormhole` Dual-Universe Mips + Fleet-Wide Cursor Probe Rollout | Phase 2 | Low–Medium |

---

### Track A — Shared Pipeline & Engine Passes (`shared/` + `desktop/`)

#### Phase 1: Compute Auto-Exposure (Luminance Histogram + Eye Adaptation) — [Completed]
- **Prerequisites:** None.
- **Scope:** `shared/shaders/post_histogram.wgsl` (new), `shared/shaders/post_exposure.wgsl` (new), `shared/shaders/post_composite.wgsl`, `shared/engine/SharedPostPipeline.js`, shared HUD exposure toggle, and `desktop/` post-processing pipeline.
- **Deliverables:**
  1. 256-bin log2 luminance histogram compute pass using `var<workgroup>` atomics merging into a `var<storage, read_write>` buffer.
  2. Single-workgroup temporal eye-adaptation pass writing smoothed auto-exposure gain into a 16-byte storage buffer read by `post_composite.wgsl`.
  3. HUD toggle (`Auto Exposure` + EV bias) synced between web and `desktop/` `egui` UI.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop`, `cargo clippy --manifest-path desktop/Cargo.toml --all-targets -- -D warnings`.

#### Phase 2: Interactive Scientific Cursor Probe (Shared Infrastructure + `blackhole` Pilot) — [Completed]
- **Prerequisites:** None.
- **Scope:** `shared/engine/cursorProbe.js` (new), `shared/ui/` probe readout pill, `sims/blackhole/src/shaders/blackhole.wgsl`, `sims/blackhole/src/engine/Renderer.js`, and `desktop/` probe ring + `blackhole` shader binding.
- **Deliverables:**
  1. Reusable 64-byte `var<storage, read_write>` probe buffer + non-stalling 2-slot `MAP_READ` ring (modeled on `shared/engine/gpuProfiler.js`).
  2. Pilot binding in `blackhole.wgsl` writing local redshift $g$, impact parameter $b$, plasma temperature $T$, and optical depth $\tau$ for the hovered pixel.
  3. Toggleable on-screen cursor telemetry pill in web and desktop UI.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop`, plus `sims/blackhole/tests/browser_qa.mjs` (when display/GPU available).

#### Phase 3: Compute Bloom & Anamorphic Streaks (`var<workgroup>`) — [Completed]
- **Prerequisites:** None.
- **Scope:** `shared/shaders/post_bloom_prefilter.wgsl`, `post_bloom_downsample.wgsl`, `post_bloom_upsample.wgsl`, `post_anamorphic.wgsl`, `shared/engine/SharedPostPipeline.js`, and `desktop/` bloom/anamorphic passes.
- **Deliverables:**
  1. Convert bloom prefilter, downsample/upsample chain, and 2-pass anamorphic streaks from fragment render passes to `@compute` passes writing `texture_storage_2d<rgba16float, write>`.
  2. Cache tile halos in `var<workgroup>` shared memory to eliminate redundant global texture fetches and reduce pass transitions.
  3. Preserve optical profile weights (`shared/shaders/postConfig.js`) and visual parity within tight PSNR/SSIM tolerance.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop`, and `node scripts/run-tests.mjs --parity` (when GPU available).

#### Phase 4: Lossless `rgba32float` Cinema Accumulation & High-Res Export — [Completed]
- **Prerequisites:** None.
- **Scope:** `shared/shaders/post_cinema_accum.wgsl` (new), `shared/engine/SharedPostPipeline.js`, `shared/ui/` screenshot/capture control, and `desktop/` screenshot capture path.
- **Deliverables:**
  1. Optional `rgba32float` (`array<vec4f>`) storage-buffer accumulation pass for paused or triggered multi-sample (128+ sample) captures, bypassing `rgba16float` precision floors.
  2. One-click "Cinema Capture" PNG export in web and desktop UI that runs N Halton-jittered samples cleanly without blocking interactivity.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop`.

#### Phase 5: Motion-Vector Reprojected TAA — [Completed]
- **Prerequisites:** None.
- **Scope:** `shared/shaders/post_taa.wgsl`, `shared/engine/SharedPostPipeline.js`, camera previous-view-projection matrix plumbing in `shared/engine/SimAppShell.js`, and `desktop/` TAA pass.
- **Deliverables:**
  1. Pass previous-frame camera basis / view-projection into TAA (plus optional `rg16float` motion-vector target for dynamic surfaces) so `post_taa.wgsl` reprojects `uHistoryTex` instead of sampling at static `in.uv`.
  2. Velocity-aware variance clipping & disocclusion rejection to eliminate orbit ghosting across all 9 sims.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop`, and visual orbit check.

#### Phase 6: Optional `shader-f16` Infrastructure & Post-Pipeline Variant — [Completed]
- **Prerequisites:** None (best landed after Phase 3 if modifying compute bloom, or standalone on current post shaders).
- **Scope:** `shared/engine/SharedPostPipeline.js`, `shared/engine/SimAppShell.js`, `shared/shaders/post.wgsl.js`, `scripts/sync-wgsl.mjs`, and `desktop/` device feature negotiation.
- **Deliverables:**
  1. Runtime `shader-f16` capability detection on WebGPU and `wgpu` adapters with automatic fallback to `f32`.
  2. Optional `enable f16;` shader variant generation for post-processing kernels (keeping geodesic math strictly `f32`).
  3. Unit/shader validation verifying both `f32` fallback and `f16` compilation paths.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop`.

#### Phase 7: Tile-Based Adaptive Supersampling Framework (`dispatchWorkgroupsIndirect`) — [Completed]
- **Prerequisites:** None.
- **Scope:** `shared/engine/adaptiveTilePass.js` (new), `shared/shaders/tile_classify.wgsl` (new), `sims/wormhole/src/shaders/wormhole.wgsl`, `sims/wormhole/src/engine/Renderer.js`, and `desktop/` indirect dispatch helper + `wormhole`.
- **Deliverables:**
  1. Shared 8×8 tile-gradient classifier (`var<workgroup>` variance check) populating a `var<storage, read_write>` tile worklist and indirect dispatch arguments buffer.
  2. Pilot migration of `sims/wormhole` to a compute ray-march + `dispatchWorkgroupsIndirect` 4× sub-pixel refinement pass focused on the throat photon sphere ($b \approx b_0$).
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop --sim wormhole`.

---

### Track B — Per-Simulator WebGPU Passes (1 Simulator per Pass, Independent)

> **Note:** Phases 8–12, 14, and 15 have **no prerequisite phases** and can be executed in any order whenever you want a high-impact simulator upgrade.

#### Phase 8 (`sims/lens-cluster`): Storage Halo Catalog & Compute Deflection/Caustic Map — [Completed]
- **Prerequisites:** None.
- **Scope:** `sims/lens-cluster/src/shaders/lens-cluster.wgsl`, `lens_field_bake.wgsl` (new), `sims/lens-cluster/src/engine/{Physics,Presets,Renderer}.js`, `ControlsHUD.js`, and `desktop/` lens-cluster module.
- **Deliverables:**
  1. Move subhalo and background-galaxy definitions out of the hardcoded 6-case `getSubhaloData()` switch into `var<storage, read>` buffers (supporting 64–256+ NFW subhalos and interactive mass placement).
  2. Add a `@compute` pre-pass baking 2D deflection + Jacobian $(\alpha_x, \alpha_y, \kappa, \gamma)$ and exact critical-curve/caustic overlays into `texture_storage_2d<rgba32float, write>` whenever lens parameters change.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop --sim lens-cluster`.

#### Phase 9 (`sims/supernova`): Compute-Baked 3D Density & Shadow-Transmittance LUT — [Completed]
- **Prerequisites:** None.
- **Scope:** `sims/supernova/src/shaders/supernova_bake.wgsl` (new), `supernova.wgsl`, `sims/supernova/src/engine/Renderer.js`, and `desktop/` supernova module.
- **Deliverables:**
  1. Add a `@compute` pre-pass writing a `texture_3d` storing shell density, emissivity temperature, and pre-integrated radial/central shadow transmittance (re-baked only when age, turbulence, or preset changes).
  2. Replace the nested 6-step `evalShadowExtinction()` loop inside the 160-step ray-march with single hardware-trilinear lookups, reinvesting headroom into sharper Rayleigh–Taylor filaments and Bok pillars.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop --sim supernova`.

#### Phase 10 (`sims/starflight`): Real Astronomical 3D Star Catalog (`var<storage>`) — [Completed]
- **Prerequisites:** None.
- **Scope:** `sims/starflight/assets/` (compact binary Hipparcos/bright-Gaia catalog), `sims/starflight/src/shaders/star_catalog.wgsl` (new), `starflight.wgsl`, `sims/starflight/src/engine/Renderer.js`, `ControlsHUD.js`, and `desktop/` starflight module.
- **Deliverables:**
  1. Pack 50k–100k real bright stars (3D ICRS coordinates, $T_{\text{eff}}$, absolute magnitude) into a compact binary asset loaded into a `var<storage, read>` buffer (also embedded in `desktop/`).
  2. Compute transform/cull pass applying exact Lorentz aberration, relativistic Doppler/Planck chromaticity shift, beaming, and true 3D parallax, composited via instanced quads or compute splatting with a HUD toggle (`Real Catalog` vs. procedural deep field).
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop --sim starflight`.

#### Phase 11 (`sims/binary`): Real GPU-Advected Circumbinary Disk in `tidal.wgsl` — [Completed]
- **Prerequisites:** None.
- **Scope:** `sims/binary/src/shaders/tidal.wgsl`, `binary.wgsl`, `sims/binary/src/engine/{Physics,Renderer}.js`, and `desktop/` binary module.
- **Deliverables:**
  1. Replace the analytic 6-segment Bezier `evalEquilibrium()` relaxation in `tidal.wgsl` with a 2D semi-Lagrangian fluid / velocity-density-temperature compute simulation (ping-pong `texture_storage_2d` or storage grid) driven by the live binary gravitational potential.
  2. Resolve real spiral density waves, L1 tidal bridge stripping, mini-disk inflows, and post-merger shockwaves.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop --sim binary`.

#### Phase 12 (`sims/tde`): GPU Compute Kerr Geodesic Debris Stream & 3D Voxel Splatting — [Completed]
- **Prerequisites:** None.
- **Scope:** `sims/tde/src/shaders/tde_particles.wgsl` (new), `tde_splat.wgsl` (new), `tde.wgsl`, `sims/tde/src/engine/{Physics,Renderer}.js`, and `desktop/` tde module.
- **Deliverables:**
  1. Allocate a `var<storage, read_write>` particle buffer (50k–200k bound/unbound stellar debris parcels) integrated each step in Kerr spacetime via `@compute`, with local density/shock-heating estimation.
  2. Splat particle density, velocity, and nozzle-shock temperature into a `texture_3d` sampled by `tde.wgsl`, replacing purely procedural `evalTidalDebris()` with emergent apsidal precession and self-intersection shocks.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop --sim tde`.

#### Phase 13 (`sims/blackhole`): Sheared 3D MRI Accretion Volume, Photon-Ring Refinement & Polarization — [Completed]
- **Prerequisites:** Optional Phase 7 (for indirect photon-ring refinement; MRI volume & Stokes overlay can land standalone).
- **Scope:** `sims/blackhole/src/shaders/blackhole_disk_sim.wgsl` (new), `blackhole.wgsl`, `sims/blackhole/src/engine/Renderer.js`, `ControlsHUD.js`, and `desktop/` blackhole module.
- **Deliverables:**
  1. Persistent compute-evolved 3D accretion volume (`texture_3d`) with true Keplerian differential shear and turbulent clumps replacing static noise advection.
  2. Optional EHT-style synchrotron Stokes $(I, Q, U)$ polarization mode with magnetic-field tick visualization in the HUD.
  3. Wire into Phase 7's indirect tile refinement (if landed) for razor-sharp $n=1, 2$ photon sub-rings.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop --sim blackhole`.

#### Phase 14 (`sims/pulsar`): Compute-Baked 3D Magnetosphere Volume & PWN Wind Particles — [Completed]
- **Prerequisites:** None.
- **Scope:** `sims/pulsar/src/shaders/pulsar_mag_bake.wgsl` (new), `pulsar_pwn.wgsl` (new), `pulsar.wgsl`, `sims/pulsar/src/engine/Renderer.js`, and `desktop/` pulsar module.
- **Deliverables:**
  1. Compute-bake the 3D retarded-dipole/force-free magnetosphere, separatrix current sheets, and pair-cascade plasma density into a co-rotating `texture_3d` (rebuilt only on inclination/period/preset changes), trimming inline loop cost in `pulsar.wgsl`.
  2. Add a storage-buffer pulsar wind nebula (PWN) particle stream feeding the striped wind and synchrotron torus.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop --sim pulsar`.

#### Phase 15 (`sims/warp`): Compute-Baked 3D Shift-Vector Volume & Live $T_{00}$ Integral — [Completed]
- **Prerequisites:** None.
- **Scope:** `sims/warp/src/shaders/warp_metric_bake.wgsl` (new), `warp_energy_reduce.wgsl` (new), `warp.wgsl`, `sims/warp/src/engine/{Physics,Renderer}.js`, `ControlsHUD.js`, and `desktop/` warp module.
- **Deliverables:**
  1. Pre-bake arbitrary 3D shift-vector $\vec{\beta}(x,y,z)$ and metric gradients into a `texture_3d` via compute—supporting custom/asymmetric/multi-bubble warp metrics at constant lookup cost per geodesic step.
  2. Add a compute reduction pass integrating live weak/null energy condition ($T_{00}$) violation and horizon blueshift energy density for the HUD readout and 3D slice overlay.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop --sim warp`.

#### Phase 16 (Polish): `sims/wormhole` Dual-Universe Mips & Fleet-Wide Cursor Probe Rollout — [Completed]
- **Prerequisites:** Phase 2 (for cursor probe rollout).
- **Scope:** `sims/wormhole/src/shaders/wormhole.wgsl` + `Renderer.js` (prefiltered dual-universe sky mipmaps/cubemaps), plus lightweight cursor-probe writes in remaining sims (`wormhole`, `binary`, `warp`, `supernova`, `pulsar`, `starflight`, `lens-cluster`, `tde`) if not already wired during Phases 8–15.
- **Deliverables:**
  1. Prefiltered Universe A + B sky mipmaps in `sims/wormhole` eliminating aliasing inside high-order throat Einstein rings.
  2. Uniform scientific cursor-probe readouts across all 9 simulators on both web and `desktop/`.
- **Verification:** `node scripts/sync-wgsl.mjs --check`, `node scripts/run-tests.mjs --physics --desktop`.
