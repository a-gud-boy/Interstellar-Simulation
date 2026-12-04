---
trigger: glob
globs: "**/sims/blackhole/**"
---

# `sims/blackhole/` (Gargantua — Kerr–Schild Black Hole)

## Unique Modules & Shaders
- `src/engine/CameraController.js`: Spherical orbit camera (`r ∈ [2.8, 70]`) and `computeKerrTelemetry(spin, radiusEuclidean, elevationRad)` (exact horizon $r_+$, BPT ISCO, ergosphere, gravitational redshift).
- `src/engine/Presets.js`: 6 presets — `gargantua`, `relativistic`, `schwarzschild`, `millers`, `m87`, `quasar`.
- `src/shaders/blackhole.wgsl` (`blackhole.wgsl.js`): 3D Cartesian Outgoing Kerr–Schild ($G=c=M=1$, spin $+Y$, disk $X$-$Z$), ZAMO tetrad, volumetric MHD disk + Novikov–Thorne temperature + CIE-1931 blackbody LUT + Blandford–Znajek polar jets.
- Debug handle: `window.__GARGANTUA__` (`src/main.js`).

## Uniform & Binding Contract
- **WebGPU (`BlackholeUniforms`)**: `ArrayBuffer(304)` = **304 bytes** (`19 × vec4`):
  - `f[0..31]` (`vec4f` × 8): resolution/time/frame, jitter/fov/spin, camPos/relMode, camRight/lensing, camUp/diskTemp, camForward/diskDens, diskParams, jet/skyParams.
  - `i[32..35]` (`modes_pad: vec4i`): `frameIndex`, `skyMode`, `quality`, `0`.
  - `f[36..75]` (`vec4f` × 10): CPU-precomputed `zamoE0..zamoE3`, `camKS_l_2H`, `kerrConsts` (`rPlus`, `rIsco`, `rOuter`, `tanHalfFov`), `rayConsts` (`escapeR`, `captureR`, `maxDiskSlabY`, `rPeak`), `flowConsts`, `optConsts`, `skyTrig`.
- **Bindings**: WGSL `@binding(0..8)` (9 contiguous): uniform, `uVolumeNoise`, `sVolume`, `uSkyMap`, `uProcSkyMap`, `sSky`, `uBlackbodyLut`, `sLut`, `uBlueNoise`.

## Known Quirks
- Because `Renderer.js` (and `desktop/`) precomputes the 4D Lorentzian Gram–Schmidt ZAMO tetrad and Kerr constants on CPU (`writeBlackholeFrameConstants`), keep `Physics.js`, `Renderer.js`, `blackhole.wgsl`, and `desktop/` in sync.
- `physics_check.mjs` enforces all 9 WGSL bindings, every `BlackholeUniforms` field name, and `BLACKBODY_T_MIN`/`MAX` (`800..40000 K`).
