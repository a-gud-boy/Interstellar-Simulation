#!/usr/bin/env node
/**
 * Binary BH (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Capture Suite
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchSimBrowserQA } from '../../../shared/testing/browserQaRunner.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

launchSimBrowserQA({
  shotDir: SHOT_DIR,
  simId: 'binary',
  debugHandle: '__BINARY_BH__',
  preferredPort: 8783,
  profilePrefix: 'binary-bh-webgpu-qa-',
  banner: '=== AUTOMATED BINARY BH WEBGPU CHROME QA ASSERTIONS ===',
  gpuPattern: /nvidia|blackwell/i,
  logErrorsOnThrow: true,
  async run(ctx) {
    const {
      cdp, baseUrl, evalJS, sleep, waitFrames, waitForReady,
      captureShot, analyzePng, capturePngSize, checkDrawerClosedInitially,
      measureLiveFps, testHotkeyH, capturePreset, getSkyRequestCount, getErrors,
      check, runCommonAssertions, writeReport, finishReport,
    } = ctx;

    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const initRes = await waitForReady('__BINARY_BH__', '/sims/binary/', { requireTidal: true, returnEnvelope: true });
    const diagWebGPU = initRes?.d;
    await waitFrames(30);
    const liveFpsWebGPU = await measureLiveFps({ mode: 'telemetry', enableAutoOrbit: true, sleepMs: 1200 });
    const skyRequestCountInit = getSkyRequestCount();
    const pngBytesWebGPU = await capturePngSize();
    const drawerClosedInitially = await checkDrawerClosedInitially(true);

    const s1 = await captureShot('01_webgpu_default_hud.png');
    const statsWebGPUInit = await analyzePng(s1.base64);
    console.log('Captured 01_webgpu_default_hud.png', { liveFpsWebGPU, ...statsWebGPUInit });

    console.log('2. Opening Controls drawer & verifying WebGPU-only UI, slider, camera & hotkey H...');
    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(350);
    const backendToggleAbsent = await evalJS(`document.getElementById('ctrl-backend') === null`);
    await captureShot('02_controls_drawer_webgpu.png');
    console.log('Captured 02_controls_drawer_webgpu.png');

    const sliderTest = await evalJS(`(() => {
      const target = document.getElementById('ctrl-massRatio');
      if (!target) return { ok: false };
      const before = JSON.parse(JSON.stringify(window.__BINARY_BH__.getState()));
      const origVal = target.value;
      target.value = '0.45';
      target.dispatchEvent(new Event('input', { bubbles: true }));
      const after = JSON.parse(JSON.stringify(window.__BINARY_BH__.getState()));
      target.value = origVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: Math.abs(before.massRatio - after.massRatio) > 0.1 };
    })()`);

    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(300);

    const targetCamera = { radius: 28.0, elevationDeg: 18.0, azimuthDeg: 28.0, rollDeg: -2.0 };
    await evalJS(`window.__BINARY_BH__.setState({ paused: true, autoOrbit: false, camera: ${JSON.stringify(targetCamera)} })`);
    await waitFrames(4);
    const camApplied = await evalJS(`window.__BINARY_BH__.getState().camera`);
    const { hidden: hudHiddenAfterH } = await testHotkeyH({ postFrames: 4 });

    console.log('3. Capturing all 6 presets on WebGPU...');
    const logPreset = ({ filename, d, stats }) =>
      console.log(`Captured ${filename} (samples=${d?.samples}, meanLuma=${stats.meanLuma}, darkCore=${stats.darkCorePixels}, diskBright=${stats.diskBrightPixels})`);
    const presetOpts = { targetSamples: 20, maxMs: 5000, logFn: logPreset };

    const shots = {
      equal_mass: await capturePreset('equal_mass', '03_equal_mass_webgpu.png', presetOpts),
      emri: await capturePreset('emri', '04_emri_webgpu.png', presetOpts),
      eyebrows: await capturePreset('eyebrows', '05_eyebrows_webgpu.png', presetOpts),
      tidal_bridges: await capturePreset('tidal_bridges', '06_tidal_bridges_webgpu.png', presetOpts),
      pre_merger: await capturePreset('pre_merger', '07_pre_merger_webgpu.png', presetOpts),
      vacuum: await capturePreset('vacuum', '08_vacuum_webgpu.png', presetOpts),
    };

    console.log('4. Testing 3-sim switcher E2E (clean URLs, WebGPU)...');
    const switcherCheck = await evalJS(`(() => {
      const nav = document.querySelector('nav[aria-label="Simulation switcher"]');
      const cur = nav?.querySelector('[aria-current="page"]');
      const bh = document.getElementById('sim-switch-blackhole');
      const wh = document.getElementById('sim-switch-wormhole');
      return {
        hasNav: Boolean(nav),
        noTabRole: nav?.getAttribute('role') !== 'tab' && bh?.getAttribute('role') !== 'tab',
        currentId: cur?.id,
        bhHref: bh?.getAttribute('href'),
        whHref: wh?.getAttribute('href'),
      };
    })()`);

    await evalJS(`document.getElementById('sim-switch-blackhole')?.click()`);
    const blackholeSwitchRes = await waitForReady('__GARGANTUA__', '/sims/blackhole/', { returnEnvelope: true });
    await waitFrames(12);
    await captureShot('09_e2e_blackhole_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-binary')?.click()`);
    const binaryBackRes = await waitForReady('__BINARY_BH__', '/sims/binary/', { requireTidal: true, returnEnvelope: true });
    await waitFrames(10);

    await evalJS(`document.getElementById('sim-switch-wormhole')?.click()`);
    const wormholeSwitchRes = await waitForReady('__WORMHOLE__', '/sims/wormhole/', { returnEnvelope: true });
    await waitFrames(12);
    await captureShot('10_e2e_wormhole_via_switcher.png');

    writeReport({
      diagWebGPU,
      liveFpsWebGPU,
      skyRequestCountInit,
      drawerClosedInitially,
      backendToggleAbsent,
      cameraCheck: { target: targetCamera, applied: camApplied },
      pngBytesWebGPU,
      statsWebGPUInit,
      shots,
      sliderTest,
      hudHiddenAfterH,
      switcherCheck,
      e2eSwitcher: {
        blackholeSwitchHref: blackholeSwitchRes?.href,
        diagBlackholeSwitch: blackholeSwitchRes?.d,
        binaryBackHref: binaryBackRes?.href,
        diagBinaryBack: binaryBackRes?.d,
        wormholeSwitchHref: wormholeSwitchRes?.href,
        diagWormholeSwitch: wormholeSwitchRes?.d,
      },
      errors: getErrors(),
    });

    runCommonAssertions({
      diagWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      requireTidal: true,
      checkDiagErrors: true,
      gpuLabel: 'WebGPU running on hardware NVIDIA Blackwell (not SwiftShader)',
      liveFps: liveFpsWebGPU,
      pngBytes: pngBytesWebGPU,
    });

    const camAppliedOk =
      Math.abs((camApplied?.radius ?? 999) - targetCamera.radius) < 0.1 &&
      Math.abs((camApplied?.elevationDeg ?? 999) - targetCamera.elevationDeg) < 0.5 &&
      Math.abs((camApplied?.azimuthDeg ?? 999) - targetCamera.azimuthDeg) < 0.5 &&
      Math.abs((camApplied?.rollDeg ?? 999) - targetCamera.rollDeg) < 0.5;
    check(camAppliedOk, 'Camera pose updates cleanly via setState()');
    check(
      statsWebGPUInit.meanLuma > 5 && statsWebGPUInit.darkCorePixels > 100,
      'Default WebGPU frame renders non-blank binary black hole image',
      `meanLuma=${statsWebGPUInit.meanLuma}, darkCore=${statsWebGPUInit.darkCorePixels}`
    );
    check(
      shots.equal_mass.stats.darkCorePixels > 200 && shots.equal_mass.stats.leftDark > 40 && shots.equal_mass.stats.rightDark > 40,
      'Equal-Mass preset renders twin dark BH horizon shadows',
      `leftDark=${shots.equal_mass.stats.leftDark}, rightDark=${shots.equal_mass.stats.rightDark}`
    );
    check(
      shots.tidal_bridges.stats.diskBrightPixels > 8000 && shots.tidal_bridges.stats.meanLuma > shots.vacuum.stats.meanLuma,
      'Tidal Gas Bridges preset renders luminous circumbinary disk, bridges & mini-disks',
      `diskBright=${shots.tidal_bridges.stats.diskBrightPixels}, tidalMean=${shots.tidal_bridges.stats.meanLuma} vs vacMean=${shots.vacuum.stats.meanLuma}`
    );
    check(
      shots.vacuum.stats.darkCorePixels > 250 && shots.vacuum.stats.meanLuma > 4.0,
      'Pure Vacuum Binary preset renders twin vacuum horizon shadows against Milky Way',
      `darkCore=${shots.vacuum.stats.darkCorePixels}, meanLuma=${shots.vacuum.stats.meanLuma}`
    );
    check(sliderTest?.ok === true, 'Live slider input updates simulator state cleanly');
    check(hudHiddenAfterH === true, 'Hotkey H cleanly toggles HUD visibility');
    check(
      switcherCheck?.hasNav && switcherCheck?.noTabRole && switcherCheck?.currentId === 'sim-switch-binary' &&
        switcherCheck?.bhHref === '../../sims/blackhole/' && switcherCheck?.whHref === '../../sims/wormhole/' &&
        !switcherCheck?.bhHref?.includes('?backend=') && !switcherCheck?.whHref?.includes('?backend='),
      '3-simulator navbar switcher uses aria-current="page" and clean relative hrefs (no ?backend=)',
      `bhHref=${switcherCheck?.bhHref}, whHref=${switcherCheck?.whHref}`
    );
    check(
      blackholeSwitchRes?.href?.includes('/sims/blackhole/') && !blackholeSwitchRes?.href?.includes('?backend=') &&
        blackholeSwitchRes?.d?.allShadersCompiled === true && blackholeSwitchRes?.d?.volumeBaked === true &&
        blackholeSwitchRes?.d?.skyMapLoaded === true && (blackholeSwitchRes?.d?.errors || []).length === 0 &&
        binaryBackRes?.href?.includes('/sims/binary/') && !binaryBackRes?.href?.includes('?backend=') &&
        binaryBackRes?.d?.allShadersCompiled === true && binaryBackRes?.d?.tidalComputed === true &&
        binaryBackRes?.d?.skyMapLoaded === true && (binaryBackRes?.d?.errors || []).length === 0 &&
        wormholeSwitchRes?.href?.includes('/sims/wormhole/') && !wormholeSwitchRes?.href?.includes('?backend=') &&
        wormholeSwitchRes?.d?.allShadersCompiled === true && wormholeSwitchRes?.d?.volumeBaked === true &&
        wormholeSwitchRes?.d?.skyMapLoaded === true && (wormholeSwitchRes?.d?.errors || []).length === 0,
      'E2E 3-simulator switcher boots cleanly on WebGPU across Binary BH <-> Black Hole <-> Wormhole'
    );

    finishReport();
  },
});
