---
trigger: glob
globs: "shared/shaders/**, shared/engine/SharedPostPipeline.js, **/src/shaders/**, **/src/engine/Renderer.js"
---

# Single-Source WGSL & Cross-Platform Parity

All 9 simulators run exclusively on **WebGPU** (`Renderer.js`, `SharedPostPipeline.js`, `*.wgsl` / `*.wgsl.js`) and share canonical `.wgsl` shader files 1:1 with the **Native Rust Desktop (`wgpu`)** app (`desktop/`).

## Mandatory Rules

1. **Canonical `.wgsl` Single Source of Truth**:
   - Edit raw `.wgsl` files (`sims/<id>/src/shaders/*.wgsl`, `shared/shaders/*.wgsl`), never hand-edit generated `.wgsl.js` wrappers.
   - Run `node scripts/sync-wgsl.mjs --write` after editing any `.wgsl` file (verified by `node scripts/sync-wgsl.mjs --check`).
   - Changes in `shared/shaders/` (`common.wgsl.js`, `post.wgsl.js`, `postConfig.js`) affect **all 9 web simulators and `desktop/`** — keep optical profiles and uniform structs synchronized across web and Rust.
2. **Uniform Alignment & Padding**:
   - Pack WGSL `var<uniform>` structs strictly as 16-byte aligned `vec4` members (`vec4f`/`vec4<f32>` or `vec4i`) with explicit trailing padding so total byte size is a multiple of 16.
   - Keep `ArrayBuffer` byte allocation, `Float32Array` / `Int32Array` write indices, Rust `#[repr(C)]` uniform structs, and WGSL struct member order in exact lockstep.
   - Consult the active simulation's own `.agents/rules/<sim>.md` file for its exact uniform struct sizes and typed-array offsets.
3. **WebGPU Per-Pass Uniform Isolation**: Use dedicated `GPUBuffer` instances per pass (e.g., per bloom mip level and each separable anamorphic pass). Never reuse one uniform buffer across multiple `device.queue.writeBuffer(...)` calls inside a single command submission, or earlier passes will read overwritten values.
4. **Locked Resource Bindings & NaN Safety**:
   - Keep WGSL `@group(0) @binding(N)` indices contiguous (`0..N-1`) and locked to the contract checked by `physics_check.mjs` and `desktop/tests/shader_validation.rs`.
   - Preserve IEEE NaN/Inf guards (`isBadFloat` / `sanitizeHdr` / safe hyperbolic clamps), strict WGSL uniformity (no bare `textureSample()` in non-uniform control flow), and `rg11b10ufloat` / `rgba16float` HDR safety.
5. **Mandatory Verification**: After editing any simulation shader or renderer file, run that simulation's contract suite; after editing `shared/shaders/`, run the full physics + desktop shader validation suites and confirm zero failures:
   ```bash
   node scripts/sync-wgsl.mjs --check
   node sims/<id>/tests/physics_check.mjs
   # or for shared/shaders/ / cross-platform changes:
   node scripts/run-tests.mjs --physics --desktop
   ```
