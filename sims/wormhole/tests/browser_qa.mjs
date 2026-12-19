#!/usr/bin/env node
/**
 * Wormhole Simulator (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Switcher Suite
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchSimBrowserQA } from '../../../shared/testing/browserQaRunner.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

launchSimBrowserQA({
  shotDir: SHOT_DIR,
  simId: 'wormhole',
  debugHandle: '__WORMHOLE__',
  preferredPort: 8789,
  profilePrefix: 'wormhole-webgpu-qa-',
  banner: '=== AUTOMATED WORMHOLE WEBGPU CHROME QA ASSERTIONS ===',
  gpuPattern: /nvidia|blackwell/i,
  async run(ctx) {
    const {
      cdp, port, baseUrl, evalJS, sleep, waitFrames, waitForReady, waitForSamples,
      captureShot, analyzePng, capturePngSize, pressKey, checkDrawerClosedInitially,
      testHotkeyH, capturePreset, getSkyRequestCount, getErrors, check,
      runCommonAssertions, writeReport, finishReport,
    } = ctx;

    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const initRes = await waitForReady('__WORMHOLE__', '/sims/wormhole/', { maxMs: 30000, pollMs: 140, returnEnvelope: true });
    const diagWebGPU = initRes?.diag;
    await waitForSamples(16, 4500);
    await waitFrames(15);
    const skyRequestCountInit = getSkyRequestCount();
    const adaptiveStatsWebGPU = await evalJS(`window.__WORMHOLE__.readAdaptiveTileStats()`, true);
    const pngBytesWebGPU = await capturePngSize();
    const drawerClosedInitially = await checkDrawerClosedInitially(true);

    const s1 = await captureShot('01_webgpu_default_hud.png');
    const statsWebGPUInit = await analyzePng(s1.base64);
    console.log('Captured 01_webgpu_default_hud.png');

    console.log('2. Opening Controls drawer & verifying WebGPU-only UI, slider, camera & hotkey H...');
    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(350);
    const backendToggleAbsent = await evalJS(`document.getElementById('ctrl-backend') === null`);
    await captureShot('02_controls_drawer_webgpu.png');

    const sliderTest = await evalJS(`(() => {
      const inputs = Array.from(document.querySelectorAll('input[type="range"]'));
      const target = document.getElementById('ctrl-throatGlow') || inputs[0];
      if (!target) return { ok: false, count: inputs.length };
      const key = target.id.replace(/^ctrl-/, '');
      const before = JSON.parse(JSON.stringify(window.__WORMHOLE__.getState()));
      const origVal = target.value;
      const nextVal = String(Math.min(Number(target.max || 1), Math.max(Number(target.min || 0), Number(origVal) + 0.15)));
      target.value = nextVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      const after = JSON.parse(JSON.stringify(window.__WORMHOLE__.getState()));
      target.value = origVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: before[key] !== after[key], key, sliderCount: inputs.length };
    })()`);

    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(300);

    const targetCamera = {
      l: 11.5, elevationDeg: 11.0, azimuthDeg: 28.0, lookYawDeg: 2.0, lookPitchDeg: -1.5, rollDeg: -3.5,
    };
    await evalJS(`window.__WORMHOLE__.setState({ paused: true, autoOrbit: false, camera: ${JSON.stringify(targetCamera)} })`);
    await waitFrames(4);
    const camApplied = await evalJS(`window.__WORMHOLE__.getState().camera`);
    const { hidden: hudHiddenAfterH } = await testHotkeyH({ postFrames: 4 });

    console.log('3. Capturing all 6 presets + zoomed-out 30M frame on WebGPU...');
    const logPreset = ({ filename, d, stats }) =>
      console.log(`Captured ${filename} (samples=${d?.samples}, centerRGB=[${stats.portalCenter.rgb}], outerRGB=[${stats.outerField.rgb}], rgbDist=${stats.rgbDistanceCenterVsOuter})`);
    const presetOpts = { targetSamples: 20, maxMs: 4500, logFn: logPreset };

    const shots = {
      interstellar: await capturePreset('interstellar', '03_interstellar_webgpu.png', presetOpts),
      ellis: await capturePreset('ellis', '04_ellis_webgpu.png', presetOpts),
      tunnel: await capturePreset('tunnel', '05_tunnel_webgpu.png', presetOpts),
      crossing: await capturePreset('crossing', '06_crossing_webgpu.png', presetOpts),
      universe_b: await capturePreset('universe_b', '07_universe_b_webgpu.png', presetOpts),
      einstein: await capturePreset('einstein', '08_einstein_webgpu.png', presetOpts),
    };

    await evalJS(`
      window.__WORMHOLE__.selectPreset('interstellar', true);
      window.__WORMHOLE__.setState({
        paused: true, autoOrbit: false,
        camera: { l: 30.04, elevationDeg: 6.0, azimuthDeg: 0.0, lookYawDeg: 0.0, lookPitchDeg: 0.0, rollDeg: -4.0, fovDeg: 48.0 }
      });
    `);
    await waitFrames(6);
    await waitForSamples(20, 4500);
    await waitFrames(4);
    await captureShot('09_zoomed_out_30M_webgpu.png');
    console.log('Captured 09_zoomed_out_30M_webgpu.png');

    console.log('4. Testing Traverse (T) flight across throat l=0...');
    await evalJS(`window.__WORMHOLE__.selectPreset('interstellar', true); window.__WORMHOLE__.setState({ paused: false, autoOrbit: false });`);
    await waitFrames(4);
    const traverseStart = await evalJS(`({ cam: window.__WORMHOLE__.getState().camera, tel: window.__WORMHOLE__.getTelemetry() })`);

    await pressKey('t', 'KeyT', 84);
    const lTrace = [];
    for (let i = 0; i < 60; i++) {
      await sleep(160);
      const cur = await evalJS(`window.__WORMHOLE__.getState().camera.l`);
      lTrace.push(+cur.toFixed(3));
      if (i > 12 && cur < -8.0 && Math.abs(cur - lTrace[lTrace.length - 2]) < 0.02) break;
    }
    const traverseEnd = await evalJS(`({ cam: window.__WORMHOLE__.getState().camera, tel: window.__WORMHOLE__.getTelemetry() })`);
    await waitFrames(6);
    await captureShot('10_after_traverse_univB.png');
    console.log(`Traverse (T): l ${traverseStart.cam.l.toFixed(2)} -> ${traverseEnd.cam.l.toFixed(2)} (${traverseEnd.tel.region})`);

    console.log('5. Running E2E Cross-Sim Switcher test (clean URLs, WebGPU)...');
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/sims/blackhole/` });
    const bhInitRes = await waitForReady('__GARGANTUA__', '/sims/blackhole/', { maxMs: 30000, pollMs: 140, returnEnvelope: true });
    await waitFrames(12);

    const bhSwitcherCheck = await evalJS(`(() => {
      const link = document.getElementById('sim-switch-wormhole');
      const nav = link?.closest('nav');
      return {
        exists: Boolean(link),
        inNav: Boolean(nav && nav.getAttribute('aria-label') === 'Simulation switcher'),
        noTabRole: link?.getAttribute('role') !== 'tab' && nav?.getAttribute('role') !== 'tab',
        hrefAttr: link?.getAttribute('href') || '',
      };
    })()`);

    await evalJS(`document.getElementById('sim-switch-wormhole')?.click()`);
    const whFromSwitchRes = await waitForReady('__WORMHOLE__', '/sims/wormhole/', { maxMs: 30000, pollMs: 140, returnEnvelope: true });
    await waitFrames(15);
    const whSwitcherCheck = await evalJS(`(() => {
      const link = document.getElementById('sim-switch-blackhole');
      const nav = link?.closest('nav');
      return {
        exists: Boolean(link),
        inNav: Boolean(nav && nav.getAttribute('aria-label') === 'Simulation switcher'),
        noTabRole: link?.getAttribute('role') !== 'tab' && nav?.getAttribute('role') !== 'tab',
        hrefAttr: link?.getAttribute('href') || '',
        search: window.location.search,
      };
    })()`);
    await captureShot('11_e2e_wormhole_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-blackhole')?.click()`);
    const bhBackRes = await waitForReady('__GARGANTUA__', '/sims/blackhole/', { maxMs: 30000, pollMs: 140, returnEnvelope: true });
    await waitFrames(15);
    await captureShot('12_e2e_blackhole_back_via_switcher.png');

    writeReport({
      diagWebGPU,
      adaptiveStatsWebGPU,
      skyRequestCountInit,
      drawerClosedInitially,
      backendToggleAbsent,
      cameraCheck: { target: targetCamera, applied: camApplied },
      pngBytesWebGPU,
      statsWebGPUInit,
      shots,
      traverse: { traverseStart, traverseEnd, lTrace },
      sliderTest,
      hudHiddenAfterH,
      e2eSwitcher: {
        bhInitDiag: bhInitRes?.diag,
        bhSwitcherCheck,
        whFromSwitchHref: whFromSwitchRes?.href,
        whFromSwitchDiag: whFromSwitchRes?.diag,
        whSwitcherCheck,
        bhBackHref: bhBackRes?.href,
        bhBackDiag: bhBackRes?.diag,
      },
      errors: getErrors(),
    });

    runCommonAssertions({
      diagWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      checkDiagErrors: true,
      gpuLabel: 'WebGPU running on hardware NVIDIA Blackwell (not SwiftShader)',
      pngBytes: pngBytesWebGPU,
    });

    check(
      diagWebGPU?.rendererDiag?.computeRaymarch === true &&
        diagWebGPU?.rendererDiag?.sceneFormat === 'rgba16float' &&
        (adaptiveStatsWebGPU?.flaggedTiles ?? 0) > 0 &&
        (adaptiveStatsWebGPU?.flaggedTiles ?? 0) < (adaptiveStatsWebGPU?.totalTiles ?? 0),
      'Adaptive compute ray-march + dispatchWorkgroupsIndirect flagged selective tiles on rgba16float sceneRt',
      adaptiveStatsWebGPU
        ? `flagged=${adaptiveStatsWebGPU.flaggedTiles}/${adaptiveStatsWebGPU.totalTiles} (${(adaptiveStatsWebGPU.ratio * 100).toFixed(1)}%)`
        : 'no stats'
    );

    const camAppliedOk =
      Math.abs((camApplied?.l ?? 999) - targetCamera.l) < 0.15 &&
      Math.abs((camApplied?.elevationDeg ?? 999) - targetCamera.elevationDeg) < 0.5 &&
      Math.abs((camApplied?.azimuthDeg ?? 999) - targetCamera.azimuthDeg) < 0.5 &&
      Math.abs((camApplied?.rollDeg ?? 999) - targetCamera.rollDeg) < 0.5;
    check(camAppliedOk, 'Camera pose updates cleanly via setState()');
    check(statsWebGPUInit.meanLuma > 5 && statsWebGPUInit.maxLuma > 60, 'Default WebGPU frame renders non-blank wormhole image', `meanLuma=${statsWebGPUInit.meanLuma}, maxLuma=${statsWebGPUInit.maxLuma}`);

    const interStats = shots.interstellar.stats;
    const ellisStats = shots.ellis.stats;
    const univBStats = shots.universe_b.stats;
    check(
      interStats.portalCenter.meanLuma > 6 && interStats.outerField.meanLuma > 2 &&
        interStats.rgbDistanceCenterVsOuter > 15 && interStats.portalCenter.goldTealRatio > 0.2,
      'Bi-universal portal (Interstellar): portal center shows golden-teal Universe B vs outer Universe A Milky Way',
      `centerRGB=[${interStats.portalCenter.rgb}], outerRGB=[${interStats.outerField.rgb}], dist=${interStats.rgbDistanceCenterVsOuter}, goldTeal=${interStats.portalCenter.goldTealRatio}`
    );
    check(
      ellisStats.portalCenter.meanLuma > 6 && ellisStats.rgbDistanceCenterVsOuter > 15 &&
        univBStats.outerField.meanLuma > 5 &&
        Math.hypot(
          interStats.outerField.rgb[0] - univBStats.outerField.rgb[0],
          interStats.outerField.rgb[1] - univBStats.outerField.rgb[1],
          interStats.outerField.rgb[2] - univBStats.outerField.rgb[2]
        ) > 15,
      'Universe B preset swaps outer/portal hemispheres cleanly (Ellis & Universe B verified)',
      `ellisDist=${ellisStats.rgbDistanceCenterVsOuter}, univBOuterRGB=[${univBStats.outerField.rgb}]`
    );
    check(Object.entries(shots).every(([, s]) => s.stats.meanLuma > 4 && s.stats.maxLuma > 60), 'All 6 wormhole presets render crisp non-blank WebGPU frames');

    const crossedZero =
      traverseStart.cam.l > 5.0 && traverseEnd.cam.l < -5.0 &&
      traverseEnd.tel?.region === 'Universe B' &&
      lTrace.some((v) => v > 0) && lTrace.some((v) => v < 0) && lTrace.every((v) => Number.isFinite(v));
    check(crossedZero, 'Traverse (T) smoothly flies across l=0 from Universe A (l>0) into Universe B (l<0)', `l: ${traverseStart.cam.l.toFixed(2)} -> ${traverseEnd.cam.l.toFixed(2)} (${traverseEnd.tel?.region})`);
    check(sliderTest?.ok === true, 'Live slider input updates wormhole simulator state cleanly');
    check(hudHiddenAfterH === true, 'Hotkey H cleanly toggles HUD visibility');

    check(
      bhSwitcherCheck?.exists && bhSwitcherCheck?.inNav && bhSwitcherCheck?.noTabRole &&
        bhSwitcherCheck?.hrefAttr === '../../sims/wormhole/' && !bhSwitcherCheck?.hrefAttr.includes('?backend='),
      'blackhole-sim #sim-switch-wormhole points cleanly to ../../sims/wormhole/ (no ?backend=)',
      bhSwitcherCheck?.hrefAttr
    );
    check(
      whFromSwitchRes?.href?.includes('/sims/wormhole/') && !whFromSwitchRes?.href?.includes('?backend=') &&
        whFromSwitchRes?.diag?.allShadersCompiled === true && whFromSwitchRes?.diag?.volumeBaked === true &&
        whFromSwitchRes?.diag?.skyMapLoaded === true && (whFromSwitchRes?.diag?.errors || []).length === 0,
      'Clicking switcher from blackhole-sim navigates cleanly to /sims/wormhole/ running WebGPU',
      whFromSwitchRes?.href
    );
    check(
      whSwitcherCheck?.exists && whSwitcherCheck?.inNav && whSwitcherCheck?.noTabRole &&
        whSwitcherCheck?.hrefAttr === '../../sims/blackhole/' && !whSwitcherCheck?.hrefAttr.includes('?backend=') &&
        whSwitcherCheck?.search === '',
      'wormhole-sim #sim-switch-blackhole points cleanly to ../../sims/blackhole/ (no ?backend=)',
      whSwitcherCheck?.hrefAttr
    );
    check(
      bhBackRes?.href?.includes('/sims/blackhole/') && !bhBackRes?.href?.includes('?backend=') &&
        bhBackRes?.diag?.allShadersCompiled === true && bhBackRes?.diag?.volumeBaked === true &&
        bhBackRes?.diag?.skyMapLoaded === true && (bhBackRes?.diag?.errors || []).length === 0,
      'Clicking switcher back from wormhole-sim returns cleanly to /sims/blackhole/ running WebGPU',
      bhBackRes?.href
    );

    finishReport();
  },
});
