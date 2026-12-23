#!/usr/bin/env node
/**
 * Shared-layer contract & integrity test suite (`shared/tests/shared_check.mjs`):
 *  - Verifies JS syntax (`node --check`) across all `shared/` and `scripts/` modules
 *  - Verifies `simRegistry.js` uniqueness, directories, and alias resolution
 *  - Enforces single canonical `shared/assets/milkyway_4k.jpg` (no stray duplicate copies)
 *  - Validates WebGPU `physicalLuts.js`, `skyLoader.js`, `common.wgsl.js`, and `post.wgsl.js` profiles
 *  - Verifies all 9 simulator `index.html` files link `../../shared/ui/base.css` and declare canonical `data-current-sim`
 */

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');

let passed = 0;
let failed = 0;

function assert(cond, msg, detail = '') {
  if (cond) {
    passed++;
    console.log(`  [PASS] ${msg}${detail ? ` — ${detail}` : ''}`);
  } else {
    failed++;
    console.error(`  [FAIL] ${msg}${detail ? ` — ${detail}` : ''}`);
  }
}

function collectFiles(dir, predicate, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === '.git' || entry.name === 'target' || entry.name === 'screenshots') continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) collectFiles(full, predicate, out);
    else if (entry.isFile() && predicate(full, entry.name)) out.push(full);
  }
  return out;
}

console.log('\n=== 1. Shared & Script JS Syntax Verification ===');
const sharedJsFiles = [
  ...collectFiles(path.join(REPO_ROOT, 'shared'), (f) => f.endsWith('.js') || f.endsWith('.mjs')),
  ...collectFiles(path.join(REPO_ROOT, 'scripts'), (f) => f.endsWith('.js') || f.endsWith('.mjs')),
].sort();

assert(sharedJsFiles.length >= 10, `Discovered ${sharedJsFiles.length} JS/MJS modules under shared/ and scripts/`);
for (const full of sharedJsFiles) {
  const rel = path.relative(REPO_ROOT, full);
  try {
    execFileSync(process.execPath, ['--check', full], { stdio: 'pipe' });
    assert(true, `JS syntax OK: ${rel}`);
  } catch (err) {
    assert(false, `JS syntax ERROR: ${rel}`, err.stderr?.toString().trim() || err.message);
  }
}

console.log('\n=== 2. Simulator Registry & Canonical Asset Deduplication ===');
const { SIM_CATEGORIES, SIMULATORS, getSimById, resolveSimByAlias } = await import(
  path.join(REPO_ROOT, 'shared/simRegistry.js')
);

const ids = SIMULATORS.map((s) => s.id);
const dirs = SIMULATORS.map((s) => s.dir);
const handles = SIMULATORS.map((s) => s.debugHandle);
const allAliases = SIMULATORS.flatMap((s) => s.aliases);

assert(
  Array.isArray(SIM_CATEGORIES) &&
    SIM_CATEGORIES.length === 4 &&
    SIM_CATEGORIES.every((c) => typeof c.id === 'string' && typeof c.label === 'string') &&
    SIMULATORS.length === 9 &&
    new Set(ids).size === SIMULATORS.length &&
    new Set(dirs).size === SIMULATORS.length &&
    new Set(handles).size === SIMULATORS.length &&
    new Set(allAliases).size === allAliases.length &&
    SIMULATORS.every(
      (s) =>
        typeof s.index === 'string' &&
        typeof s.category === 'string' &&
        typeof s.categoryLabel === 'string' &&
        typeof s.tagline === 'string' &&
        typeof s.accent === 'string' &&
        typeof s.accentBright === 'string'
    ),
  `SIMULATORS & SIM_CATEGORIES declare ${SIMULATORS.length} unique IDs, categories, accents, taglines, and disjoint aliases`,
  ids.join(', ')
);

const missingDirs = dirs.filter((d) => !fs.existsSync(path.join(REPO_ROOT, d, 'index.html')));
assert(
  missingDirs.length === 0,
  `All ${SIMULATORS.length} simulator directories exist with index.html`,
  missingDirs.length ? `missing: ${missingDirs.join(', ')}` : `${SIMULATORS.length}/${SIMULATORS.length} OK`
);

assert(
  getSimById('pulsar')?.dir === 'sims/pulsar' &&
    resolveSimByAlias('gargantua')?.id === 'blackhole' &&
    resolveSimByAlias('bbh')?.id === 'binary' &&
    resolveSimByAlias('alcubierre')?.id === 'warp' &&
    resolveSimByAlias('snr')?.id === 'supernova' &&
    resolveSimByAlias('magnetar')?.id === 'pulsar' &&
    resolveSimByAlias('sf')?.id === 'starflight' &&
    resolveSimByAlias('lens')?.id === 'lens-cluster' &&
    resolveSimByAlias('tidal')?.id === 'tde' &&
    resolveSimByAlias('unknown', { strict: true }) === null &&
    resolveSimByAlias('')?.id === 'blackhole',
  'simRegistry resolveSimByAlias & getSimById resolve all aliases and strict fallback cleanly'
);

const milkywayFiles = collectFiles(REPO_ROOT, (_f, name) => name === 'milkyway_4k.jpg').map((f) =>
  path.relative(REPO_ROOT, f).split(path.sep).join('/')
);
const canonicalSkyPath = path.join(REPO_ROOT, 'shared/assets/milkyway_4k.jpg');
const skyBytes = fs.existsSync(canonicalSkyPath) ? fs.statSync(canonicalSkyPath).size : 0;
assert(
  milkywayFiles.length === 1 &&
    milkywayFiles[0] === 'shared/assets/milkyway_4k.jpg' &&
    skyBytes > 3_000_000,
  'Single canonical milkyway_4k.jpg at shared/assets/milkyway_4k.jpg (zero duplicate copies)',
  `files=[${milkywayFiles.join(', ')}], bytes=${skyBytes}`
);

console.log('\n=== 3. Shared HTML / CSS / Engine / Switcher Wiring Across All 9 Simulators ===');
const cssDir = path.join(REPO_ROOT, 'shared/ui/css');
const baseCss = [
  fs.readFileSync(path.join(REPO_ROOT, 'shared/ui/base.css'), 'utf8'),
  ...(fs.existsSync(cssDir)
    ? fs
        .readdirSync(cssDir)
        .filter((f) => f.endsWith('.css'))
        .sort()
        .map((f) => fs.readFileSync(path.join(cssDir, f), 'utf8'))
    : []),
].join('\n');
assert(
  baseCss.includes('.sim-canvas') &&
    baseCss.includes('.sim-switcher') &&
    baseCss.includes('.sim-switch-trigger') &&
    baseCss.includes('.sim-switch-popover') &&
    baseCss.includes('.help-modal-backdrop') &&
    baseCss.includes('.help-modal'),
  'shared/ui/base.css (+ css/*.css) defines .sim-canvas, .sim-switcher, .sim-switch-trigger, .sim-switch-popover, and .help-modal*'
);

const simAppShellSrc = fs.readFileSync(path.join(REPO_ROOT, 'shared/engine/SimAppShell.js'), 'utf8');
assert(
  simAppShellSrc.includes("'../ui/simSwitcher.js'") &&
    simAppShellSrc.includes("'../assets/skyLoader.js'") &&
    simAppShellSrc.includes("'../ui/helpMenu.js'") &&
    simAppShellSrc.includes('toggleHelp'),
  'shared/engine/SimAppShell.js imports ../ui/simSwitcher.js, ../ui/helpMenu.js, and ../assets/skyLoader.js'
);

const baseRendererSrc = fs.readFileSync(path.join(REPO_ROOT, 'shared/engine/BaseWebGPURenderer.js'), 'utf8');
for (const sim of SIMULATORS) {
  const html = fs.readFileSync(path.join(REPO_ROOT, sim.dir, 'index.html'), 'utf8');
  const mainJs = fs.readFileSync(path.join(REPO_ROOT, sim.dir, 'src/main.js'), 'utf8');
  const rendererJs = fs.readFileSync(path.join(REPO_ROOT, sim.dir, 'src/engine/Renderer.js'), 'utf8');
  const camJs = fs.readFileSync(path.join(REPO_ROOT, sim.dir, 'src/engine/CameraController.js'), 'utf8');
  const ffQaJs = fs.readFileSync(path.join(REPO_ROOT, sim.dir, 'tests/firefox_qa.mjs'), 'utf8');
  const ok =
    html.includes('../../shared/ui/base.css') &&
    html.includes('class="sim-canvas"') &&
    html.includes('id="webgpu-error"') &&
    html.includes(`data-current-sim="${sim.id}"`) &&
    !html.includes('sim-switch-link') &&
    mainJs.includes('../../../shared/engine/SimAppShell.js') &&
    rendererJs.includes('../../../../shared/engine/BaseWebGPURenderer.js') &&
    rendererJs.includes('extends BaseWebGPURenderer') &&
    baseRendererSrc.includes('./SharedPostPipeline.js') &&
    camJs.includes('../../../../shared/engine/BaseCamera.js') &&
    ffQaJs.includes('../../../shared/testing/firefoxQaRunner.mjs');
  assert(
    ok,
    `${sim.dir} cleanly wired to base.css, SimAppShell, BaseWebGPURenderer/SharedPostPipeline, BaseCamera, and firefoxQaRunner`
  );

  const engineDir = path.join(REPO_ROOT, sim.dir, 'src/engine');
  const expectedEngine = ['CameraController.js', 'Physics.js', 'Presets.js', 'Renderer.js'];
  const actualEngine = fs.readdirSync(engineDir).filter((f) => f.endsWith('.js')).sort();
  assert(
    JSON.stringify(actualEngine) === JSON.stringify(expectedEngine),
    `${sim.dir}/src/engine has canonical 4-file layout (${actualEngine.join(', ')})`
  );
}

const legacyWebglFiles = collectFiles(
  REPO_ROOT,
  (_f, name) =>
    name === 'WebGLRenderer.js' ||
    name === 'SharedWebGLPostPipeline.js' ||
    name.endsWith('.frag.js') ||
    name.endsWith('.glsl.js')
);
assert(
  legacyWebglFiles.length === 0,
  'Zero legacy WebGL2/GLSL renderer or shader files remain in repository',
  legacyWebglFiles.join(', ')
);

console.log('\n=== 3b. Shared Engine & Testing Export Contracts ===');
const baseCamMod = await import(path.join(REPO_ROOT, 'shared/engine/BaseCamera.js'));
const postPipeMod = await import(path.join(REPO_ROOT, 'shared/engine/SharedPostPipeline.js'));
const appShellMod = await import(path.join(REPO_ROOT, 'shared/engine/SimAppShell.js'));
const cdpMod = await import(path.join(REPO_ROOT, 'shared/testing/chromeCdp.mjs'));
const ffRunnerMod = await import(path.join(REPO_ROOT, 'shared/testing/firefoxQaRunner.mjs'));

assert(
  typeof baseCamMod.stepCriticallyDamped === 'function' &&
    typeof baseCamMod.stepCriticallyDampedInto === 'function' &&
    typeof baseCamMod.computeSphericalOrbitBasis === 'function' &&
    typeof baseCamMod.computeSphericalOrbitBasisInto === 'function' &&
    typeof baseCamMod.applyLocalLookTriad === 'function' &&
    typeof baseCamMod.applyLocalLookTriadInto === 'function' &&
    typeof baseCamMod.createCanvasRectCache === 'function' &&
    typeof baseCamMod.normalizeWheelDelta === 'function' &&
    typeof baseCamMod.clamp === 'function' &&
    typeof baseCamMod.wrapAngleDelta === 'function' &&
    typeof baseCamMod.easeOutCubic === 'function' &&
    typeof baseCamMod.easeInOutCubic === 'function' &&
    typeof postPipeMod.SharedPostPipeline === 'function' &&
    typeof appShellMod.createSimApp === 'function' &&
    typeof appShellMod.buildWebGPUErrorDiagnostic === 'function' &&
    typeof appShellMod.renderWebGPUErrorOverlay === 'function' &&
    typeof cdpMod.launchChromeCDP === 'function' &&
    typeof ffRunnerMod.runSimFirefoxQA === 'function',
  'shared/engine/*.js and shared/testing/*.mjs export all required WebGPU APIs'
);

// Verify zero-alloc BaseCamera helpers match allocating counterparts and cache canvas rects
{
  const pairOut = [0, 0];
  const pairRef = baseCamMod.stepCriticallyDamped(1.2, -0.4, 2.5, 13.5, 0.016);
  baseCamMod.stepCriticallyDampedInto(pairOut, 1.2, -0.4, 2.5, 13.5, 0.016);
  const posOut = [0, 0, 0];
  const matOut = new Float32Array(9);
  const orbRef = baseCamMod.computeSphericalOrbitBasis(0.7, 0.35, -0.15);
  baseCamMod.computeSphericalOrbitBasisInto(posOut, matOut, 0.7, 0.35, -0.15);
  const lookOut = new Float32Array(9);
  const lookRef = baseCamMod.applyLocalLookTriad(orbRef.right, orbRef.up, orbRef.forward, 0.4, -0.2, 0.1);
  baseCamMod.applyLocalLookTriadInto(lookOut, orbRef.right, orbRef.up, orbRef.forward, 0.4, -0.2, 0.1);

  let widthReads = 0;
  const mockCanvas = {
    get clientWidth() {
      widthReads++;
      return 1280;
    },
    clientHeight: 720,
    getBoundingClientRect: () => ({ width: 1280, height: 720 }),
  };
  const rectCache = baseCamMod.createCanvasRectCache(() => mockCanvas);
  const r1 = rectCache.getRect();
  const r2 = rectCache.getRect();
  rectCache.invalidate();
  const r3 = rectCache.getRect();
  rectCache.dispose();

  const approxEq = (a, b) => Math.abs(a - b) < 1e-5;
  assert(
    approxEq(pairOut[0], pairRef[0]) &&
      approxEq(pairOut[1], pairRef[1]) &&
      approxEq(posOut[0], orbRef.posUnit[0]) &&
      approxEq(matOut[0], orbRef.right[0]) &&
      approxEq(matOut[8], orbRef.forward[2]) &&
      approxEq(lookOut[0], lookRef.right[0]) &&
      approxEq(lookOut[8], lookRef.forward[2]) &&
      r1 === r2 &&
      r1.width === 1280 &&
      r1.height === 720 &&
      r3.width === 1280 &&
      widthReads === 2,
    'Zero-alloc BaseCamera helpers match references & createCanvasRectCache caches DOM reads'
  );
}

// Verify buildWebGPUErrorDiagnostic classifies NO_NAVIGATOR_GPU, NO_ADAPTER, and DEVICE_LOST
{
  const dMissing = appShellMod.buildWebGPUErrorDiagnostic(Object.assign(new Error('missing'), { code: 'NO_NAVIGATOR_GPU' }));
  const dAdapter = appShellMod.buildWebGPUErrorDiagnostic(Object.assign(new Error('No adapter'), { code: 'NO_ADAPTER' }));
  const dLost = appShellMod.buildWebGPUErrorDiagnostic('lost', { isDeviceLost: true, lostReason: 'destroyed' });
  assert(
    dMissing.code === 'NO_NAVIGATOR_GPU' &&
      dMissing.hints.length >= 2 &&
      dAdapter.code === 'NO_ADAPTER' &&
      dLost.code === 'DEVICE_LOST',
    'buildWebGPUErrorDiagnostic produces structured hints for missing WebGPU, null adapter, and device lost'
  );
}

// Verify all 9 CameraController.js use createCanvasRectCache without pointermove reflows
const camReflowFree = SIMULATORS.every((sim) => {
  const src = fs.readFileSync(path.join(REPO_ROOT, sim.dir, 'src/engine/CameraController.js'), 'utf8');
  return src.includes('createCanvasRectCache') && !src.includes('getBoundingClientRect');
});
const shellSubDir = path.join(REPO_ROOT, 'shared/engine/shell');
const appShellSrc = [
  fs.readFileSync(path.join(REPO_ROOT, 'shared/engine/SimAppShell.js'), 'utf8'),
  ...(fs.existsSync(shellSubDir)
    ? fs
        .readdirSync(shellSubDir)
        .filter((f) => f.endsWith('.js'))
        .sort()
        .map((f) => fs.readFileSync(path.join(shellSubDir, f), 'utf8'))
    : []),
].join('\n');
assert(
  camReflowFree &&
    appShellSrc.includes('fpsRing') &&
    !appShellSrc.includes('frameTimestamps.shift') &&
    appShellSrc.includes('reduced-glass') &&
    appShellSrc.includes('setInteractiveDragScale'),
  'All CameraController.js eliminate getBoundingClientRect reflows & SimAppShell uses O(1) fpsRing + perf toggles'
);

console.log('\n=== 4. Shared WebGPU Assets & Post Optics Profiles ===');
const lutsMod = await import(path.join(REPO_ROOT, 'shared/assets/physicalLuts.js'));
const skyMod = await import(path.join(REPO_ROOT, 'shared/assets/skyLoader.js'));
const commonWgsl = await import(path.join(REPO_ROOT, 'shared/shaders/common.wgsl.js'));
const { POST_OPTICS_PROFILES } = await import(path.join(REPO_ROOT, 'shared/shaders/postConfig.js'));
const postWgslMod = await import(path.join(REPO_ROOT, 'shared/shaders/post.wgsl.js'));

globalThis.GPUTextureUsage = globalThis.GPUTextureUsage || {
  TEXTURE_BINDING: 4,
  COPY_DST: 2,
  STORAGE_BINDING: 8,
  RENDER_ATTACHMENT: 16,
};
const gpuCalls = [];
const mockDevice = {
  createTexture: (desc) => ({ desc, createView: () => ({ id: 'mockView' }) }),
  queue: {
    writeTexture: (dst, _data, _layout, size) => {
      gpuCalls.push({ desc: dst.texture.desc, size });
    },
  },
};

const lutStartMs = performance.now();
const bb512 = lutsMod.getBlackbodyData(512);
const bn128 = lutsMod.getBlueNoiseData(128);
const lutElapsedMs = performance.now() - lutStartMs;
assert(
  lutElapsedMs < 50 &&
    bb512.halfData instanceof Uint16Array &&
    bb512.halfData.length === 512 * 4 &&
    bb512.byteData instanceof Uint8Array &&
    bb512.byteData.length === 512 * 4 &&
    bn128 instanceof Uint8Array &&
    bn128.length === 128 * 128 * 4 &&
    new Set(bn128.subarray(0, 256)).size > 32,
  'Pre-baked getBlackbodyData(512) & getBlueNoiseData(128) decode cleanly in <50ms',
  `${lutElapsedMs.toFixed(2)}ms`
);

const gpuBb = lutsMod.createBlackbodyLUT(mockDevice, 512);
const gpuBn = lutsMod.createBlueNoiseLUT(mockDevice, 128);
const phGpu = skyMod.createPlaceholderSkyTexture(mockDevice);
const texAGpu = skyMod.createProceduralSkyTexture(mockDevice, null, 64, 32);
const texBGpu = skyMod.createExoticNebulaTextureB(mockDevice, null, 64, 32);

assert(
  Boolean(gpuBb && gpuBn && phGpu && texAGpu && texBGpu) &&
    gpuCalls.length === 5 &&
    skyMod.DEFAULT_SKY_URL.endsWith('/shared/assets/milkyway_4k.jpg'),
  'physicalLuts.js and skyLoader.js support placeholders + single- and dual-universe WebGPU uploads'
);

assert(
  Array.isArray(postWgslMod.SHADER_F16_POST_KEYS) &&
    postWgslMod.SHADER_F16_POST_KEYS.length === 4 &&
    typeof postWgslMod.applyShaderF16Variant === 'function',
  'post.wgsl.js exports SHADER_F16_POST_KEYS (4) and applyShaderF16Variant'
);

const forbiddenGlsl = /\b(isnan|isinf|inversesqrt|dFdx|dFdy|gl_FragCoord|gl_VertexID|texelFetch|textureGrad)\s*\(/;
const computePostKeys = new Set([
  'HISTOGRAM_WGSL',
  'EXPOSURE_WGSL',
  'BLOOM_PREFILTER_WGSL',
  'BLOOM_DOWNSAMPLE_WGSL',
  'BLOOM_UPSAMPLE_WGSL',
  'ANAMORPHIC_WGSL',
  'CINEMA_ACCUM_WGSL',
]);
const f16KeySet = new Set(postWgslMod.SHADER_F16_POST_KEYS);
for (const profileName of Object.keys(POST_OPTICS_PROFILES)) {
  const p = POST_OPTICS_PROFILES[profileName];
  const wg = postWgslMod.createPostShadersWGSL(profileName, { shaderF16: false });
  const wgOk = Object.entries(wg).every(([k, s]) => {
    const expectedEntry = computePostKeys.has(k) ? '@compute' : '@fragment';
    const f16AliasOk = !f16KeySet.has(k) || (s.includes('alias Half = f32;') && !s.includes('enable f16;'));
    return typeof s === 'string' && s.includes(expectedEntry) && !forbiddenGlsl.test(s) && f16AliasOk;
  });
  const wg16 = postWgslMod.createPostShadersWGSL(profileName, { shaderF16: true });
  const wg16Ok = Object.entries(wg16).every(([k, s]) => {
    const expectedEntry = computePostKeys.has(k) ? '@compute' : '@fragment';
    const isPromoted = f16KeySet.has(k);
    const hasEnableF16 = s.includes('enable f16;');
    const f16BlockOk = isPromoted
      ? s.trimStart().startsWith('enable f16;\n') &&
        s.includes('alias Half = f16;') &&
        s.includes('alias Half3 = vec3<f16>;') &&
        s.includes('alias Half4 = vec4<f16>;')
      : !hasEnableF16;
    return typeof s === 'string' && s.includes(expectedEntry) && !forbiddenGlsl.test(s) && f16BlockOk;
  });
  const profileOk =
    Array.isArray(p.coreTint) &&
    p.coreTint.length === 3 &&
    p.coreTint.every(Number.isFinite) &&
    Array.isArray(p.outerTint) &&
    p.outerTint.length === 3 &&
    p.outerTint.every(Number.isFinite) &&
    Number.isFinite(p.fringeStart) &&
    Number.isFinite(p.fringeMix) &&
    Number.isFinite(p.bloomGain) &&
    Number.isFinite(p.anamorphicGain);
  const uniformOk =
    wg.ANAMORPHIC_WGSL.includes('tint_inner_edge') &&
    wg.ANAMORPHIC_WGSL.includes('tint_outer_mix') &&
    wg.COMPOSITE_WGSL.includes('weights_pad') &&
    wg.COMPOSITE_WGSL.includes('u.weights_pad.x') &&
    wg.COMPOSITE_WGSL.includes('u.weights_pad.y');
  assert(
    wgOk && wg16Ok && profileOk && uniformOk,
    `Post shader profile '${profileName}' passes f32 & f16 WGSL uniform & syntax contract`
  );
}

{
  const adapterWithF16 = {
    features: new Set(['rg11b10ufloat-renderable', 'timestamp-query', 'shader-f16']),
  };
  const adapterNoF16 = {
    features: new Set(['rg11b10ufloat-renderable']),
  };
  const f16List = postPipeMod.collectOptionalDeviceFeatures(adapterWithF16);
  const f32OptOutList = postPipeMod.collectOptionalDeviceFeatures(adapterWithF16, { allowShaderF16: false });
  const noF16List = postPipeMod.collectOptionalDeviceFeatures(adapterNoF16);

  const reqCalls = [];
  const flakyAdapter = {
    features: new Set(['rg11b10ufloat-renderable', 'shader-f16']),
    async requestDevice(desc) {
      reqCalls.push(desc?.requiredFeatures || []);
      if (desc?.requiredFeatures?.includes('shader-f16')) {
        throw new Error('Simulated shader-f16 device rejection');
      }
      return { features: new Set(desc?.requiredFeatures || []) };
    },
  };
  const fallbackDev = await postPipeMod.requestDeviceWithOptionalFeatures(flakyAdapter);

  assert(
    typeof postPipeMod.collectOptionalDeviceFeatures === 'function' &&
      typeof postPipeMod.supportsShaderF16 === 'function' &&
      typeof postPipeMod.requestDeviceWithOptionalFeatures === 'function' &&
      f16List.includes('shader-f16') &&
      !f32OptOutList.includes('shader-f16') &&
      !noF16List.includes('shader-f16') &&
      postPipeMod.supportsShaderF16(adapterWithF16) &&
      !postPipeMod.supportsShaderF16(adapterNoF16) &&
      reqCalls.length === 2 &&
      !postPipeMod.supportsShaderF16(fallbackDev) &&
      appShellSrc.includes('shaderF16') &&
      appShellSrc.includes('shaderF16Supported'),
    'SharedPostPipeline shader-f16 feature collection, fallback retry, and SimAppShell diagnostics valid'
  );
}

const postWgDefault = postWgslMod.createPostShadersWGSL('default');
const postContractOk =
  !postWgDefault.ANAMORPHIC_WGSL.includes('exp(') &&
  postWgDefault.COMPOSITE_WGSL.includes('r2 > 0.04') &&
  !postWgDefault.BLOOM_DOWNSAMPLE_WGSL.includes('isBadFloat');
const workgroupPostKeys = [
  'BLOOM_DOWNSAMPLE_WGSL',
  'ANAMORPHIC_WGSL',
];
const workgroupPostOk =
  postWgDefault.BLOOM_PREFILTER_WGSL.includes('@compute') &&
  postWgDefault.BLOOM_PREFILTER_WGSL.includes('@workgroup_size(8, 8, 1)') &&
  postWgDefault.BLOOM_PREFILTER_WGSL.includes('texture_storage_2d<rgba16float, write>') &&
  postWgDefault.BLOOM_UPSAMPLE_WGSL.includes('@compute') &&
  postWgDefault.BLOOM_UPSAMPLE_WGSL.includes('@workgroup_size(8, 8, 1)') &&
  postWgDefault.BLOOM_UPSAMPLE_WGSL.includes('textureSampleLevel') &&
  !postWgDefault.BLOOM_UPSAMPLE_WGSL.includes('var<workgroup>') &&
  postWgDefault.BLOOM_UPSAMPLE_WGSL.includes('texture_storage_2d<rgba16float, write>') &&
  postWgDefault.ANAMORPHIC_WGSL.includes('@workgroup_size(256, 1, 1)') &&
  workgroupPostKeys.every((k) => {
  const s = postWgDefault[k];
  return (
    typeof s === 'string' &&
    s.includes('@compute') &&
    s.includes('var<workgroup>') &&
    s.includes('workgroupBarrier') &&
    s.includes('texture_storage_2d<rgba16float, write>')
  );
});
assert(
  postContractOk &&
    workgroupPostOk &&
    postWgDefault.HISTOGRAM_WGSL.includes('var<workgroup>') &&
    postWgDefault.HISTOGRAM_WGSL.includes('atomicAdd') &&
    postWgDefault.HISTOGRAM_WGSL.includes('array<atomic<u32>, 256>') &&
    postWgDefault.EXPOSURE_WGSL.includes('var<workgroup>') &&
    postWgDefault.EXPOSURE_WGSL.includes('workgroupBarrier') &&
    postWgDefault.EXPOSURE_WGSL.includes('ExposureState') &&
    postWgDefault.COMPOSITE_WGSL.includes('uExposure') &&
    postWgDefault.COMPOSITE_WGSL.includes('@binding(5)') &&
    postWgDefault.CINEMA_ACCUM_WGSL.includes('array<vec4f>') &&
    postWgDefault.CINEMA_ACCUM_WGSL.includes('texture_storage_2d<rgba16float, write>') &&
    postWgDefault.CINEMA_ACCUM_WGSL.includes('textureLoad') &&
    postWgDefault.CINEMA_ACCUM_WGSL.includes('CinemaAccumUniforms') &&
    fs.readFileSync(path.join(REPO_ROOT, 'shared/engine/SharedPostPipeline.js'), 'utf8').includes('encodeCinemaAccum') &&
    fs.readFileSync(path.join(REPO_ROOT, 'shared/engine/SharedPostPipeline.js'), 'utf8').includes('releaseCinemaAccum') &&
    appShellSrc.includes('captureCinemaPNG') &&
    appShellSrc.includes('btn-cinema-capture') &&
    appShellSrc.includes('cinema-capture-indicator') &&
    appShellSrc.includes('autoExposure') &&
    appShellSrc.includes('exposureEvBias') &&
    appShellSrc.includes('ctrl-auto-exposure') &&
    appShellSrc.includes('ctrl-exposure-ev-bias'),
  'Post WGSL shaders & SimAppShell enforce compute auto-exposure, workgroup bloom/anamorphic, and cinema accum contracts'
);

const expectedGradTable = [
  [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
  [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
  [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
  [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1],
];
const gradMaskOk = expectedGradTable.every(([ex, ey, ez], idx) => {
  const shift = idx << 1;
  const gx = ((0x52552222 >>> shift) & 3) - 1;
  const gy = ((0x0a22550a >>> shift) & 3) - 1;
  const gz = ((0x250a0a55 >>> shift) & 3) - 1;
  return gx === ex && gy === ey && gz === ez;
});

assert(
  commonWgsl.MIPMAP_WGSL.includes('@fragment') &&
    commonWgsl.NOISE_BAKE_COMPUTE_WGSL.includes('@compute') &&
    commonWgsl.NOISE_BAKE_COMPUTE_WGSL.includes('0x52552222u') &&
    commonWgsl.SKY_BAKE_WGSL.includes('@fragment') &&
    commonWgsl.TILE_CLASSIFY_WGSL.includes('@compute') &&
    commonWgsl.TILE_CLASSIFY_WGSL.includes('var<workgroup>') &&
    commonWgsl.TILE_CLASSIFY_WGSL.includes('workgroupBarrier') &&
    commonWgsl.TILE_CLASSIFY_WGSL.includes('atomicAdd') &&
    commonWgsl.TILE_CLASSIFY_WGSL.includes('DispatchIndirectArgs') &&
    !forbiddenGlsl.test(commonWgsl.NOISE_BAKE_COMPUTE_WGSL) &&
    !forbiddenGlsl.test(commonWgsl.SKY_BAKE_WGSL) &&
    !forbiddenGlsl.test(commonWgsl.TILE_CLASSIFY_WGSL) &&
    gradMaskOk,
  'Shared common.wgsl.js shader contracts (including TILE_CLASSIFY_WGSL) valid'
);

console.log('\n=== 5. Observatory Homepage Contract, Catalog & Preview Assets ===');
const homeFiles = [
  'index.html',
  'home/styles.css',
  'home/app.js',
  'home/catalogData.js',
  'shared/tests/homepage_qa.mjs',
];
for (const rel of homeFiles) {
  const full = path.join(REPO_ROOT, rel);
  const exists = fs.existsSync(full) && fs.statSync(full).size > 0;
  assert(exists, `Homepage file exists and is non-empty: ${rel}`);
}

for (const rel of ['home/app.js', 'home/catalogData.js', 'shared/tests/homepage_qa.mjs']) {
  const full = path.join(REPO_ROOT, rel);
  try {
    execFileSync(process.execPath, ['--check', full], { stdio: 'pipe' });
    assert(true, `JS syntax OK: ${rel}`);
  } catch (err) {
    assert(false, `JS syntax ERROR: ${rel}`, err.stderr?.toString().trim() || err.message);
  }
}

const catalogMod = await import(path.join(REPO_ROOT, 'home/catalogData.js'));
const { CATEGORIES, SIM_CATALOG_META } = catalogMod;
const expectedCategoryIds = ['all', 'gr', 'exotic', 'astro', 'sr'];
assert(
  Array.isArray(CATEGORIES) &&
    expectedCategoryIds.every((cid) => CATEGORIES.some((c) => c.id === cid && typeof c.label === 'string' && c.label.length > 0)),
  'home/catalogData.js exports valid CATEGORIES',
  Array.isArray(CATEGORIES) ? CATEGORIES.map((c) => c.id).join(', ') : 'missing'
);

let totalPreviewBytes = 0;
let allPreviewsValid = true;
const previewDetails = [];
for (const sim of SIMULATORS) {
  const meta = SIM_CATALOG_META?.[sim.id];
  const expectedPreview = `./home/previews/${sim.id}.webp`;
  const metaOk =
    Boolean(meta) &&
    typeof meta.index === 'string' &&
    typeof meta.category === 'string' &&
    expectedCategoryIds.includes(meta.category) &&
    meta.category !== 'all' &&
    typeof meta.categoryLabel === 'string' &&
    meta.categoryLabel.length > 0 &&
    typeof meta.tagline === 'string' &&
    meta.tagline.length > 0 &&
    typeof meta.accent === 'string' &&
    /^#[0-9a-fA-F]{6}$/.test(meta.accent) &&
    meta.preview === expectedPreview &&
    typeof meta.previewAlt === 'string' &&
    meta.previewAlt.length > 0 &&
    typeof meta.equation === 'string' &&
    meta.equation.length > 0 &&
    typeof meta.metricName === 'string' &&
    meta.metricName.length > 0 &&
    Array.isArray(meta.highlights) &&
    meta.highlights.length === 3 &&
    Array.isArray(meta.specs) &&
    meta.specs.length === 3 &&
    meta.specs.every((s) => s && typeof s.label === 'string' && typeof s.value === 'string') &&
    Array.isArray(meta.presets) &&
    meta.presets.length >= 6 &&
    meta.presets.every((p) => p && typeof p.id === 'string' && typeof p.name === 'string' && typeof p.summary === 'string');

  assert(
    metaOk,
    `SIM_CATALOG_META['${sim.id}'] contract valid`,
    meta ? `presets=${meta.presets?.length ?? 0}, category=${meta.category}` : 'missing entry'
  );

  const webpRel = `home/previews/${sim.id}.webp`;
  const webpFull = path.join(REPO_ROOT, webpRel);
  let webpOk = false;
  let sizeBytes = 0;
  if (fs.existsSync(webpFull)) {
    const buf = fs.readFileSync(webpFull);
    sizeBytes = buf.length;
    totalPreviewBytes += sizeBytes;
    const isRiffWebp =
      buf.length >= 12 &&
      buf.subarray(0, 4).toString('ascii') === 'RIFF' &&
      buf.subarray(8, 12).toString('ascii') === 'WEBP';
    webpOk = isRiffWebp && sizeBytes > 0 && sizeBytes <= 160 * 1024;
  }
  if (!webpOk) allPreviewsValid = false;
  previewDetails.push(`${sim.id}:${(sizeBytes / 1024).toFixed(1)}KB`);
  assert(
    webpOk,
    `Preview WebP valid & lightweight (<=160 KB): ${webpRel}`,
    `${(sizeBytes / 1024).toFixed(1)} KB`
  );
}

assert(
  allPreviewsValid && totalPreviewBytes > 0 && totalPreviewBytes <= 900 * 1024,
  `Total size of all ${SIMULATORS.length} homepage preview WebPs is <= 900 KB`,
  `${(totalPreviewBytes / 1024).toFixed(1)} KB (${previewDetails.join(', ')})`
);

const rootHtml = fs.readFileSync(path.join(REPO_ROOT, 'index.html'), 'utf8');
const homeAppJs = fs.readFileSync(path.join(REPO_ROOT, 'home/app.js'), 'utf8');
const gpuInitPattern = /getContext\s*\(\s*['"]webgl|navigator\.gpu\.requestAdapter\s*\(/i;
assert(
  !gpuInitPattern.test(rootHtml) && !gpuInitPattern.test(homeAppJs) && !/<canvas\b/i.test(rootHtml),
  'Homepage (index.html + home/app.js) does NOT instantiate WebGL/WebGPU contexts or <canvas>'
);
assert(
  rootHtml.includes('./shared/simRegistry.js') &&
    rootHtml.includes('resolveSimByAlias') &&
    rootHtml.includes("params.get('sim')") &&
    rootHtml.includes('window.location.replace'),
  'Root index.html preserves fast-path ?sim= redirect routing via shared/simRegistry.js'
);

const appIconSvgPath = path.join(REPO_ROOT, 'shared/assets/app-icon.svg');
const appIconSvg = fs.existsSync(appIconSvgPath) ? fs.readFileSync(appIconSvgPath, 'utf8') : '';
const iconAssets = [
  'shared/assets/app-icon.svg',
  'shared/assets/app-icon-256.png',
  'favicon.ico',
  'desktop/assets/app-icon.ico',
  'desktop/assets/AppIcon.icns',
];
const missingIcons = iconAssets.filter((rel) => {
  const full = path.join(REPO_ROOT, rel);
  return !fs.existsSync(full) || fs.statSync(full).size === 0;
});
assert(
  missingIcons.length === 0 &&
    appIconSvg.includes('<svg') &&
    appIconSvg.includes('viewBox="0 0 512 512"') &&
    rootHtml.includes('./shared/assets/app-icon.svg') &&
    rootHtml.includes('./favicon.ico'),
  'Canonical SVG app icon and derived PNG/ICO/ICNS assets exist and are wired as default icon',
  missingIcons.length ? `missing=[${missingIcons.join(', ')}]` : `${iconAssets.length}/${iconAssets.length} OK`
);

console.log('\n=== 6. URL State, Graphics Profiles, Cinema Recorder, Physics Tour & Renderer DPR Cap ===');
const urlStateMod = await import(path.join(REPO_ROOT, 'shared/engine/urlState.js'));
const gfxMod = await import(path.join(REPO_ROOT, 'shared/engine/graphicsProfile.js'));
const recMod = await import(path.join(REPO_ROOT, 'shared/engine/cinemaRecorder.js'));
const tourDataMod = await import(path.join(REPO_ROOT, 'shared/ui/physicsTourData.js'));
const helpMod = await import(path.join(REPO_ROOT, 'shared/ui/helpMenu.js'));
const lgMod = await import(path.join(REPO_ROOT, 'shared/ui/liquidGlass.js'));

{
  const profile = lgMod.computeSnellBezelProfile(10, 1.5);
  const xUri = lgMod.buildBezelDisplacementSvgUri({ axis: 'x', bezelPct: 12, ior: 1.52 });
  const yUri = lgMod.buildBezelDisplacementSvgUri({ axis: 'y', bezelPct: 24, ior: 1.52 });
  assert(
    Array.isArray(profile) &&
      profile.length === 11 &&
      profile[0].deflection > 0.5 &&
      profile[profile.length - 1].deflection === 0 &&
      xUri.startsWith('data:image/svg+xml;charset=utf-8,') &&
      yUri.startsWith('data:image/svg+xml;charset=utf-8,') &&
      decodeURIComponent(xUri).includes('rgb(128,0,0)') &&
      decodeURIComponent(yUri).includes('rgb(0,128,0)') &&
      typeof lgMod.initLiquidGlass === 'function',
    'shared/ui/liquidGlass.js generates valid Snell-Law convex bezel SVG displacement maps with neutral center'
  );
}

{
  const allSimsHaveHelpProfile = SIMULATORS.every((s) => {
    const p = helpMod.SIM_HELP_PROFILES?.[s.id];
    return p && typeof p.signatureTitle === 'string' && Array.isArray(p.cameraBindings) && p.cameraBindings.length >= 5;
  });
  assert(
    typeof helpMod.createHelpMenu === 'function' &&
      helpMod.HELP_VERSION_LABEL === '0.1.6.2 beta' &&
      allSimsHaveHelpProfile,
    `helpMenu.js exports createHelpMenu & covers all ${SIMULATORS.length} simulators in SIM_HELP_PROFILES`
  );
}

{
  const shareUrl = urlStateMod.buildShareableUrl('https://example.org/sims/blackhole/', {
    presetId: 'millers',
    tourOpen: true,
    cameraState: { azimuthDeg: 42.125, elevationDeg: -6.5, moved: true, azimuthVel: 1.2 },
    state: { spin: 0.91, diskTemp: 6500, paused: true, resolutionScale: 0.75, skyRotation: [0.45, 0.24] },
    baseParams: { spin: 0.998, diskTemp: 6500, skyRotation: [0.45, 0.24] },
  });
  const parsedUrl = new URL(shareUrl);
  const restored = urlStateMod.parseUrlState(parsedUrl.search, parsedUrl.hash);
  const malformed = urlStateMod.parseUrlState('?preset=gargantua', '#s=%%%invalid%%%');
  assert(
    restored.hasState &&
      !parsedUrl.searchParams.has('backend') &&
      restored.presetId === 'millers' &&
      restored.tour === true &&
      restored.camera?.azimuthDeg === 42.125 &&
      restored.camera?.moved === undefined &&
      restored.camera?.azimuthVel === undefined &&
      restored.params?.spin === 0.91 &&
      restored.params?.diskTemp === undefined &&
      restored.params?.paused === undefined &&
      restored.params?.resolutionScale === undefined &&
      malformed.presetId === 'gargantua' &&
      malformed.camera === null &&
      rootHtml.includes('window.location.hash'),
    'urlState.js roundtrips camera/param deltas, strips transient keys, resists malformed hashes, and index.html forwards hash'
  );
}

{
  const store = new Map();
  const mockStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  };
  const emptyPrefs = gfxMod.loadGraphicsPrefs(mockStorage);
  store.set(gfxMod.PERF_DRAG_SCALE_KEY, '1');
  const legacyPrefs = gfxMod.loadGraphicsPrefs(mockStorage);
  gfxMod.saveGraphicsPrefs(
    {
      profileId: 'ultra',
      quality: 2,
      resolutionScale: 1.0,
      dprCap: 2.0,
      interactiveDragScale: false,
      reducedGlass: false,
    },
    mockStorage
  );
  const savedPrefs = gfxMod.loadGraphicsPrefs(mockStorage);
  assert(
    !emptyPrefs.hasStoredPrefs &&
      emptyPrefs.dprCap === 1.5 &&
      legacyPrefs.interactiveDragScale === true &&
      savedPrefs.hasStoredPrefs &&
      savedPrefs.profileId === 'ultra' &&
      savedPrefs.quality === 2 &&
      savedPrefs.dprCap === 2.0 &&
      gfxMod.clampDprCap(99) === 3.0 &&
      gfxMod.inferQualityProfile({ quality: 0, resolutionScale: 0.75, dprCap: 1.0 }) === 'eco',
    'graphicsProfile.js persists Eco/Balanced/Ultra + DPR cap cleanly and preserves fresh defaults'
  );
}

{
  const samplePayload = new TextEncoder().encode('hello-interstellar-zip');
  const crc = recMod.crc32(samplePayload);
  const zipBytes = recMod.buildStoreZip([
    { name: 'frame_0001.png', data: samplePayload },
    { name: 'manifest.json', data: new TextEncoder().encode('{"fps":30}') },
  ]);
  const dv = new DataView(zipBytes.buffer, zipBytes.byteOffset, zipBytes.byteLength);
  const eocdOffset = zipBytes.length - 22;
  const allSimsHaveEvo = SIMULATORS.every((s) => typeof recMod.EVOLUTION_PROFILES[s.id] === 'string');
  assert(
    crc !== 0 &&
      dv.getUint32(0, true) === 0x04034b50 &&
      dv.getUint32(eocdOffset, true) === 0x06054b50 &&
      dv.getUint16(eocdOffset + 8, true) === 2 &&
      allSimsHaveEvo,
    'cinemaRecorder.js builds valid STORE PKZIP archives and defines evolution profiles for all 9 sims',
    `zipBytes=${zipBytes.length}`
  );
}

{
  let totalTours = 0;
  let allToursValid = true;
  for (const sim of SIMULATORS) {
    const meta = SIM_CATALOG_META[sim.id];
    for (const preset of meta.presets) {
      const tour = tourDataMod.getPresetTour(sim.id, preset.id);
      totalTours++;
      const valid =
        Boolean(tour) &&
        typeof tour.headline === 'string' &&
        tour.headline.length > 0 &&
        typeof tour.summary === 'string' &&
        tour.summary.length > 0 &&
        typeof tour.formula === 'string' &&
        tour.formula.length > 0 &&
        Array.isArray(tour.callouts) &&
        tour.callouts.length >= 3 &&
        tour.callouts.every(
          (c) =>
            c.x >= 0.1 &&
            c.x <= 0.9 &&
            c.y >= 0.15 &&
            c.y <= 0.85 &&
            typeof c.title === 'string' &&
            typeof c.metric === 'string' &&
            typeof c.detail === 'string'
        );
      if (!valid) allToursValid = false;
    }
  }
  assert(
    totalTours === 54 && allToursValid,
    `physicsTourData.js covers all ${totalTours} simulator presets (9×6) with valid callouts`
  );
}

{
  const baseSupportsMaxDpr =
    baseRendererSrc.includes('this.maxDpr = maxDpr') && baseRendererSrc.includes('maxDpr = this.maxDpr');
  const allRenderersExtendBase = SIMULATORS.every((sim) => {
    const gpu = fs.readFileSync(path.join(REPO_ROOT, sim.dir, 'src/engine/Renderer.js'), 'utf8');
    return gpu.includes('extends BaseWebGPURenderer');
  });
  assert(
    baseSupportsMaxDpr && allRenderersExtendBase,
    `All ${SIMULATORS.length} WebGPU Renderer.js modules inherit dynamic maxDpr resize() from BaseWebGPURenderer`
  );
}

console.log('\n=== 7. Sonification, GPU Pass Profiler, Parity Diff, PWA & Packaging ===');
const sonificationMod = await import(path.join(REPO_ROOT, 'shared/engine/sonification.js'));
const gpuProfilerMod = await import(path.join(REPO_ROOT, 'shared/engine/gpuProfiler.js'));
const cursorProbeMod = await import(path.join(REPO_ROOT, 'shared/engine/cursorProbe.js'));
const cursorProbeUiMod = await import(path.join(REPO_ROOT, 'shared/ui/cursorProbeOverlay.js'));
const pwaMod = await import(path.join(REPO_ROOT, 'shared/engine/pwaRegister.js'));
const parityMod = await import(path.join(REPO_ROOT, 'scripts/parity-diff.mjs'));

{
  const binLow = sonificationMod.computeBinaryAudioParams({ d: 10.0, eta: 0.25, ringdownFactor: 0.0, fGwHz: 18 }, { paused: false, gwAmplitude: 1.0 });
  const binHigh = sonificationMod.computeBinaryAudioParams({ d: 3.0, eta: 0.25, ringdownFactor: 0.85, fGwHz: 240 }, { paused: false, gwAmplitude: 1.0 });
  const binPaused = sonificationMod.computeBinaryAudioParams({ d: 4.0 }, { paused: true });
  const pAligned = sonificationMod.computePulsarAudioParams({ obliquityRad: Math.PI / 4, spinPeriodMs: 33.0, omegaVis: 2.0 }, { spinPhase: 0.0, obliquityDeg: 45, beamConeHalfAngle: 0.25, beamIntensity: 1.4 }, { pos: [Math.SQRT1_2, Math.SQRT1_2, 0] });
  const pMisaligned = sonificationMod.computePulsarAudioParams({ obliquityRad: Math.PI / 4, spinPeriodMs: 33.0, omegaVis: 2.0 }, { spinPhase: Math.PI, obliquityDeg: 45, beamConeHalfAngle: 0.25, beamIntensity: 1.4 }, { pos: [Math.SQRT1_2, Math.SQRT1_2, 0] });
  const engine = sonificationMod.createSonificationEngine({ simId: 'binary' });
  assert(
    binHigh.freqHz > binLow.freqHz &&
      binPaused.active === false &&
      binPaused.gain === 0 &&
      pAligned.peakPulse > pMisaligned.peakPulse &&
      typeof engine.toggle === 'function' &&
      engine.getState().enabled === false,
    'sonification.js models monotonic binary GW chirps, pulsar beam sweeps, and safe headless creation'
  );
  engine.dispose();
}

{
  const prof = gpuProfilerMod.createPassProfiler(null);
  prof.setEnabled(true);
  prof.beginFrame();
  prof.endFrame(null);
  const metrics = prof.getMetrics();
  prof.dispose();

  const allExposeProfiler =
    baseRendererSrc.includes('getProfilerMetrics') &&
    SIMULATORS.every((sim) => {
      const gpu = fs.readFileSync(path.join(REPO_ROOT, sim.dir, 'src/engine/Renderer.js'), 'utf8');
      return gpu.includes('extends BaseWebGPURenderer');
    });
  assert(
    metrics.hardwareSupported === false &&
      metrics.history.length === 1 &&
      typeof gpuProfilerMod.createPassProfiler === 'function' &&
      allExposeProfiler,
    `gpuProfiler.js CPU fallback + rolling history work and all ${SIMULATORS.length} Renderer.js expose getProfilerMetrics()`
  );
}

{
  const probe = cursorProbeMod.createCursorProbe(null);
  probe.setEnabled(true);
  probe.setCursorNormalized(0.35, 0.5, true);
  probe.prepareFrame(1280, 720, 1);
  const reading = probe.getReading();
  probe.dispose();

  const diskFmt = cursorProbeUiMod.formatCursorProbeReading('blackhole', {
    valid: true,
    metrics0: [1.18, 6.42, 6800, 0.45],
    metrics1: [5.9, 24.5, 8024, 6.4],
    worldHit: [1.0, 0.0, 6.3, 1.0],
    pixelX: 435,
    pixelY: 360,
    frameIndex: 1,
  });
  const horFmt = cursorProbeUiMod.formatCursorProbeReading('blackhole', {
    valid: true,
    metrics0: [0.0, 1.1, 0.0, 0.0],
    metrics1: [1.06, 90.0, 0.0, 1.09],
    worldHit: [0.0, 0.0, 1.09, 2.0],
    pixelX: 640,
    pixelY: 360,
    frameIndex: 2,
  });
  assert(
    cursorProbeMod.CURSOR_PROBE_BYTES === 64 &&
      cursorProbeMod.CURSOR_PROBE_REQ_BYTES === 16 &&
      reading.enabled === true &&
      reading.active === true &&
      diskFmt.region === 'ACCRETION DISK' &&
      diskFmt.cells[0].value === '1.180' &&
      diskFmt.cells[2].value.includes('6,800') &&
      horFmt.region === 'EVENT HORIZON' &&
      horFmt.cells[0].value.includes('∞'),
    'cursorProbe.js & cursorProbeOverlay.js enforce 64-byte contract and blackhole formatting'
  );
}

{
  // Synthesize minimal 16x16 RGBA PNG buffers in pure Node to test decodePngRgba + computeParityMetrics
  const crcTable = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crcTable[i] = c >>> 0;
  }
  const crc32 = (buf) => {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const pngChunk = (type, data) => {
    const lenBuf = Buffer.alloc(4);
    lenBuf.writeUInt32BE(data.length, 0);
    const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const crcBuf = Buffer.alloc(4);
    crcBuf.writeUInt32BE(crc32(body), 0);
    return Buffer.concat([lenBuf, body, crcBuf]);
  };
  const encodeTestPng = (w, h, rgba) => {
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(w, 0);
    ihdr.writeUInt32BE(h, 4);
    ihdr[8] = 8;
    ihdr[9] = 6;
    const raw = Buffer.alloc(h * (w * 4 + 1));
    for (let y = 0; y < h; y++) {
      raw[y * (w * 4 + 1)] = 0; // filter 0
      Buffer.from(rgba.buffer, y * w * 4, w * 4).copy(raw, y * (w * 4 + 1) + 1);
    }
    return Buffer.concat([
      Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
      pngChunk('IHDR', ihdr),
      pngChunk('IDAT', zlib.deflateSync(raw)),
      pngChunk('IEND', Buffer.alloc(0)),
    ]);
  };

  const w = 16;
  const h = 16;
  const rgbaA = new Uint8Array(w * h * 4);
  const rgbaB = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const k = i * 4;
    rgbaA[k] = (i * 11) & 0xff;
    rgbaA[k + 1] = 80;
    rgbaA[k + 2] = 160;
    rgbaA[k + 3] = 255;
    rgbaB[k] = Math.min(255, rgbaA[k] + 2);
    rgbaB[k + 1] = 80;
    rgbaB[k + 2] = 160;
    rgbaB[k + 3] = 255;
  }
  const decodedA = parityMod.decodePngRgba(encodeTestPng(w, h, rgbaA));
  const decodedB = parityMod.decodePngRgba(encodeTestPng(w, h, rgbaB));
  const identical = parityMod.computeParityMetrics(decodedA.data, decodedA.data, w, h);
  const shifted = parityMod.computeParityMetrics(decodedA.data, decodedB.data, w, h);
  assert(
    decodedA.width === w &&
      decodedA.height === h &&
      identical.psnr === Infinity &&
      identical.ssim === 1 &&
      identical.mae === 0 &&
      Number.isFinite(shifted.psnr) &&
      shifted.psnr > 40 &&
      shifted.mae > 0 &&
      shifted.mae <= 1,
    'parity-diff.mjs decodes PNG scanlines cleanly and computes exact PSNR/SSIM/MAE metrics',
    `shiftedPSNR=${shifted.psnr.toFixed(2)}dB, mae=${shifted.mae.toFixed(3)}`
  );
}

{
  const manifestPath = path.join(REPO_ROOT, 'manifest.webmanifest');
  const swPath = path.join(REPO_ROOT, 'sw.js');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  const swSrc = fs.readFileSync(swPath, 'utf8');
  const precacheMatch = swSrc.match(/const SHELL_PRECACHE\s*=\s*\[([\s\S]*?)\];/);
  const precacheBlock = precacheMatch ? precacheMatch[1] : '';
  const precachesHeavyAsset =
    precacheBlock.includes('milkyway_4k') || precacheBlock.includes('.webp') || precacheBlock.includes('physicalLutsData');
  const allManifestIconsExist =
    Array.isArray(manifest.icons) &&
    manifest.icons.length >= 2 &&
    manifest.icons.every((ic) => fs.existsSync(path.join(REPO_ROOT, ic.src)));
  assert(
    manifest.start_url === './' &&
      manifest.scope === './' &&
      allManifestIconsExist &&
      Boolean(precacheMatch) &&
      !precachesHeavyAsset &&
      swSrc.includes('milkyway_4k.jpg') &&
      typeof pwaMod.registerObservatorySw === 'function' &&
      rootHtml.includes('manifest.webmanifest'),
    'PWA manifest.webmanifest, sw.js (zero heavy asset install precache), and pwaRegister.js are valid'
  );
}

{
  let packOk = false;
  let packDetail = '';
  try {
    execFileSync(process.execPath, [path.join(REPO_ROOT, 'scripts/render-packaging.mjs'), '--check'], {
      stdio: 'pipe',
    });
    packOk = true;
  } catch (err) {
    packDetail = err.stderr?.toString().trim() || err.message;
  }
  const appImageScript = path.join(REPO_ROOT, 'packaging/linux/build-appimage.sh');
  assert(
    packOk && fs.existsSync(appImageScript),
    'Desktop packaging manifests (AppImage, Flatpak, Homebrew Cask, Winget) match Cargo.toml version',
    packDetail
  );
}

// Verify Phase 5 Motion-Vector Reprojected TAA contracts & projection math
{
  const taaWg = postWgDefault.TAA_WGSL;
  const taaWgslOk =
    taaWg.includes('struct TaaUniforms') &&
    taaWg.includes('reproj_params') &&
    taaWg.includes('reproj_col0_dx') &&
    taaWg.includes('projectPrevRay') &&
    taaWg.includes('sampleHistoryCatmullRomComp') &&
    taaWg.includes('clipDist') &&
    taaWg.includes('disocc');
  const postJsSrc = fs.readFileSync(path.join(REPO_ROOT, 'shared/engine/SharedPostPipeline.js'), 'utf8');
  const plumbingOk =
    typeof postPipeMod.computeTaaReprojection === 'function' &&
    postJsSrc.includes('setCameraFrame(') &&
    postJsSrc.includes('resetReprojection(') &&
    postJsSrc.includes("makeUbo('taa-ubo', 80)") &&
    appShellSrc.includes('setCameraFrame?.(camData)') &&
    appShellSrc.includes('resetReprojection?.()');

  const out = new Float32Array(20);
  const theta = Math.atan(0.25);
  const sinT = Math.sin(theta);
  const cosT = Math.cos(theta);
  const fovY = Math.PI * 0.5;
  const camPrev = {
    valid: true,
    basis: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
    pos: new Float32Array([0, 0, -10]),
    hasPos: true,
    fovY,
  };
  const camYawOnly = {
    valid: true,
    basis: new Float32Array([cosT, 0, -sinT, 0, 1, 0, sinT, 0, cosT]),
    pos: new Float32Array([0, 0, -10]),
    hasPos: false,
    fovY,
  };
  postPipeMod.computeTaaReprojection(out, 128, 128, 0.28, false, camYawOnly, camPrev);
  const yawOk =
    out[7] === 1.0 &&
    Math.abs(out[4] - 1.0) < 1e-5 &&
    Math.abs(out[5] - 1.0) < 1e-5 &&
    Math.abs(out[6] - 1.0) < 1e-5 &&
    Math.abs(out[16] - sinT) < 1e-5 &&
    Math.abs(out[18] - cosT) < 1e-5 &&
    Math.abs(out[11]) < 1e-6 &&
    Math.abs(out[19]) < 1e-6;

  // Orbital motion around origin: focus-plane offset cancels yaw rotation at center (col2 + uDelta == [0, 0, 1])
  const camOrbit = {
    valid: true,
    basis: new Float32Array([cosT, 0, -sinT, 0, 1, 0, sinT, 0, cosT]),
    pos: new Float32Array([-10 * sinT, 0, -10 * cosT]),
    hasPos: true,
    fovY,
  };
  postPipeMod.computeTaaReprojection(out, 128, 128, 0.28, false, camOrbit, camPrev);
  const orbitOk =
    out[7] === 1.0 &&
    Math.abs(out[16] + out[11]) < 1e-5 &&
    Math.abs(out[17] + out[15]) < 1e-5 &&
    Math.abs(out[18] + out[19] - 1.0) < 1e-5;

  // Hard reset & camera cut (>75 deg flip) disable reprojection cleanly
  postPipeMod.computeTaaReprojection(out, 128, 128, 1.0, false, camOrbit, camPrev);
  const resetDisabled = out[7] === 0.0;
  const camFlip = {
    valid: true,
    basis: new Float32Array([-1, 0, 0, 0, 1, 0, 0, 0, -1]),
    pos: new Float32Array([0, 0, 10]),
    hasPos: true,
    fovY,
  };
  postPipeMod.computeTaaReprojection(out, 128, 128, 0.28, false, camFlip, camPrev);
  const cutDisabled = out[7] === 0.0;

  assert(
    taaWgslOk && plumbingOk && yawOk && orbitOk && resetDisabled && cutDisabled,
    'Motion-vector reprojected TAA shader, camera plumbing, yaw/orbit math & cut guards pass'
  );
}

// Verify Phase 7 AdaptiveTilePass & SharedPostPipeline sceneStorage contracts
{
  const { AdaptiveTilePass, ADAPTIVE_TILE_SIZE, createAdaptiveTilePass } = await import(
    path.join(REPO_ROOT, 'shared/engine/adaptiveTilePass.js')
  );
  globalThis.GPUShaderStage = globalThis.GPUShaderStage || { COMPUTE: 4, FRAGMENT: 2, VERTEX: 1 };
  globalThis.GPUBufferUsage = globalThis.GPUBufferUsage || {
    MAP_READ: 1,
    COPY_SRC: 4,
    COPY_DST: 8,
    UNIFORM: 64,
    STORAGE: 128,
    INDIRECT: 256,
  };
  globalThis.GPUTextureUsage = {
    COPY_SRC: 1,
    COPY_DST: 2,
    TEXTURE_BINDING: 4,
    STORAGE_BINDING: 8,
    RENDER_ATTACHMENT: 16,
    ...(globalThis.GPUTextureUsage || {}),
  };

  const createdBuffers = [];
  const writtenBuffers = [];
  const dispatched = [];
  const copied = [];
  const mockDevice = {
    features: new Set(['rg11b10ufloat-renderable']),
    createShaderModule: (d) => ({ d }),
    createBindGroupLayout: (d) => ({ d }),
    createPipelineLayout: (d) => ({ d }),
    createComputePipeline: (d) => ({ d }),
    createBindGroup: (d) => ({ d }),
    createBuffer: (desc) => {
      const b = { ...desc, destroy() {} };
      createdBuffers.push(b);
      return b;
    },
    queue: {
      writeBuffer: (buf, offset, data) => {
        writtenBuffers.push({ label: buf.label, offset, byteLength: data.byteLength });
      },
    },
  };
  const mockEncoder = {
    copyBufferToBuffer: (src, _so, dst, _do, size) => copied.push({ src: src.label, dst: dst.label, size }),
    beginComputePass: () => ({
      setPipeline() {},
      setBindGroup() {},
      dispatchWorkgroups: (x, y, z) => dispatched.push([x, y, z]),
      end() {},
    }),
  };

  const tilePass = createAdaptiveTilePass(mockDevice);
  const initOk = await tilePass.init(async () => ({ ok: true }));
  tilePass.resize(130, 65, { mockView: true });
  const encodedOk = tilePass.encodeClassify(mockEncoder);
  const metrics = tilePass.getMetrics();

  const argsBuf = createdBuffers.find((b) => b.label === 'adaptive-tile-dispatch-args');
  const argsUsageOk =
    Boolean(argsBuf) &&
    (argsBuf.usage & globalThis.GPUBufferUsage.INDIRECT) !== 0 &&
    (argsBuf.usage & globalThis.GPUBufferUsage.STORAGE) !== 0 &&
    (argsBuf.usage & globalThis.GPUBufferUsage.COPY_DST) !== 0;

  const postWithStorage = new postPipeMod.SharedPostPipeline({
    device: mockDevice,
    context: {},
    canvasFormat: 'bgra8unorm',
    hdrFormat: 'rg11b10ufloat',
    sceneStorage: true,
    sLinearClamp: {},
  });
  const createdTextures = [];
  mockDevice.createTexture = (desc) => {
    const tex = { desc, createView: () => ({ viewOf: desc.label }), destroy() {} };
    createdTextures.push(tex);
    return tex;
  };
  mockDevice.createCommandEncoder = () => ({
    beginRenderPass: () => ({ end() {} }),
    finish: () => ({}),
  });
  mockDevice.queue.submit = () => {};
  postWithStorage.resize(128, 64);
  const sceneTex = createdTextures.find((t) => t.desc.label === 'scene-rt');

  assert(
    AdaptiveTilePass &&
      ADAPTIVE_TILE_SIZE === 8 &&
      initOk &&
      encodedOk &&
      argsUsageOk &&
      metrics.tilesX === 17 &&
      metrics.tilesY === 9 &&
      metrics.totalTiles === 153 &&
      copied.some((c) => c.dst === 'adaptive-tile-dispatch-args' && c.size === 16) &&
      dispatched.some(([x, y, z]) => x === 17 && y === 9 && z === 1) &&
      postWithStorage.sceneFormat === 'rgba16float' &&
      sceneTex?.desc?.format === 'rgba16float' &&
      (sceneTex?.desc?.usage & globalThis.GPUTextureUsage.STORAGE_BINDING) !== 0,
    'AdaptiveTilePass (dispatchWorkgroupsIndirect worklist) & SharedPostPipeline sceneStorage contracts valid'
  );
}

console.log('\n=== 8. Fleet-Wide WebGPU f16, Cursor Probe, Bloom Parity & Warp HUD Contracts ===');
{
  const baseHasF16Req = baseRendererSrc.includes('requestDeviceWithOptionalFeatures(adapter)');
  const baseHasValidProbe =
    baseRendererSrc.includes('cursorProbe?.setCursorNormalized(') &&
    !baseRendererSrc.includes('cursorProbe?.setTarget(');
  const nonExtending = [];
  const brokenProbeTarget = [];
  for (const sim of SIMULATORS) {
    const rendererPath = path.join(REPO_ROOT, `sims/${sim.id}/src/engine/Renderer.js`);
    const rendererSrc = fs.readFileSync(rendererPath, 'utf8');
    if (!rendererSrc.includes('extends BaseWebGPURenderer')) {
      nonExtending.push(sim.id);
    }
    if (rendererSrc.includes('cursorProbe?.setTarget(')) {
      brokenProbeTarget.push(sim.id);
    }
  }
  assert(
    baseHasF16Req && nonExtending.length === 0,
    'BaseWebGPURenderer requests optional features (including shader-f16) for all 9 WebGPU Renderer.js subclasses',
    nonExtending.length ? `nonExtending=[${nonExtending.join(',')}]` : '9/9 OK'
  );
  assert(
    baseHasValidProbe && brokenProbeTarget.length === 0,
    'BaseWebGPURenderer & all 9 WebGPU Renderer.js subclasses wire setCursorProbeTarget cleanly (zero setTarget typos)',
    brokenProbeTarget.length ? `broken=[${brokenProbeTarget.join(',')}]` : '9/9 OK'
  );

  const postRs = fs.readFileSync(path.join(REPO_ROOT, 'desktop/src/renderer/post/mod.rs'), 'utf8');
  const postRsUpsampleOk =
    postRs.includes('pub upsample_radius: f32') &&
    postRs.includes('pub upsample_weight: f32') &&
    postRs.includes('upsample_radius: 0.88') &&
    postRs.includes('upsample_weight: 0.52') &&
    postRs.includes('upsample_radius: 1.00') &&
    postRs.includes('upsample_weight: 0.62') &&
    postRs.includes('upsample_radius: 1.02') &&
    postRs.includes('upsample_weight: 0.64') &&
    postRs.includes('tuning.upsample_radius') &&
    postRs.includes('tuning.upsample_weight');
  assert(
    postRsUpsampleOk,
    'Desktop PostTuning bloom upsample_radius/upsample_weight profiles match shared/shaders/postConfig.js'
  );

  const warpHudSrc = fs.readFileSync(path.join(REPO_ROOT, 'sims/warp/src/ui/ControlsHUD.js'), 'utf8');
  const warpRsSrc = fs.readFileSync(path.join(REPO_ROOT, 'desktop/src/sims/warp/mod.rs'), 'utf8');
  const sliceCount = (warpHudSrc.match(/key:\s*'energySliceOverlay'/g) || []).length;
  assert(
    sliceCount === 1 &&
      warpHudSrc.includes('energyIntegral?.peakHazard') &&
      warpRsSrc.includes('self.last_integral[3]'),
    'Warp HUD declares energySliceOverlay once and displays live horizon blueshift hazard on Web & Desktop',
    `sliceCount=${sliceCount}`
  );
}

console.log(`\nSUMMARY: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
