#!/usr/bin/env node
/**
 * Gargantua (WebGPU) — Automated Hardware NVIDIA Chrome QA & Visual Capture Suite
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchSimBrowserQA } from '../../../shared/testing/browserQaRunner.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

launchSimBrowserQA({
  shotDir: SHOT_DIR,
  simId: 'blackhole',
  debugHandle: '__GARGANTUA__',
  preferredPort: 8779,
  profilePrefix: 'gargantua-webgpu-qa-',
  banner: '=== AUTOMATED WEBGPU CHROME QA ASSERTIONS ===',
  gpuPattern: /nvidia|blackwell/i,
  async run(ctx) {
    const {
      cdp, baseUrl, evalJS, waitFrames, waitForReady, waitForSamples,
      captureShot, analyzePng, capturePngSize, checkDrawerClosedInitially,
      checkBackendToggleAbsent, testHotkeyH, capturePreset,
      getSkyRequestCount, getErrors, check, runCommonAssertions, writeReport, finishReport,
    } = ctx;

    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const diagWebGPU = await waitForReady('__GARGANTUA__', '/sims/blackhole/', { maxMs: 30000 });
    await waitForSamples(16, 4500);
    await waitFrames(15);
    const skyRequestCount = getSkyRequestCount();
    const pngBytesWebGPU = await capturePngSize();
    const drawerClosedInitially = await checkDrawerClosedInitially(true);

    const s1 = await captureShot('01_webgpu_default_hud.png');
    const statsWebGPUInit = await analyzePng(s1.base64);
    console.log('Captured 01_webgpu_default_hud.png');

    console.log('2. Opening Controls drawer & verifying WebGPU-only UI, slider, camera & hotkey H...');
    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await ctx.sleep(350);
    const backendToggleAbsent = await evalJS(`document.getElementById('ctrl-backend') === null`);
    await captureShot('02_controls_drawer_webgpu.png');
    console.log('Captured 02_controls_drawer_webgpu.png');

    const sliderTest = await evalJS(`(() => {
      const inputs = Array.from(document.querySelectorAll('input[type="range"]'));
      const tempInput = inputs.find(i => i.id?.toLowerCase().includes('temp')) || inputs[0];
      if (!tempInput) return { ok: false, count: inputs.length };
      const before = JSON.parse(JSON.stringify(window.__GARGANTUA__.getState()));
      const origVal = tempInput.value;
      tempInput.value = '9500';
      tempInput.dispatchEvent(new Event('input', { bubbles: true }));
      const after = JSON.parse(JSON.stringify(window.__GARGANTUA__.getState()));
      tempInput.value = origVal;
      tempInput.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: before.diskTemp !== after.diskTemp, sliderCount: inputs.length };
    })()`);

    await evalJS(`document.getElementById('controls-close')?.click()`);
    await ctx.sleep(300);

    const targetCamera = { radius: 22.0, elevationDeg: 14.5, azimuthDeg: 35.0, rollDeg: -3.0 };
    await evalJS(`window.__GARGANTUA__.setState({
      paused: true,
      autoOrbit: false,
      camera: ${JSON.stringify(targetCamera)}
    })`);
    await waitFrames(4);
    const camApplied = await evalJS(`window.__GARGANTUA__.getState().camera`);

    const { hidden: hudHiddenAfterH } = await testHotkeyH({ postFrames: 4 });

    console.log('3. Capturing all 6 presets on WebGPU...');
    const presetLog = ({ filename, d, stats }) =>
      console.log(`Captured ${filename} (samples=${d?.samples}, leftLuma=${stats.leftBand.luma}, rightLuma=${stats.rightBand.luma}, shadowX=${stats.shadowCore.centroidOffsetXNorm})`);
    const presetOpts = { targetSamples: 20, maxMs: 4500, logFn: presetLog };

    const shots = {
      gargantua_webgpu: await capturePreset('gargantua', '03_gargantua_webgpu.png', presetOpts),
      relativistic_webgpu: await capturePreset('relativistic', '04_relativistic_webgpu.png', presetOpts),
      schwarzschild_webgpu: await capturePreset('schwarzschild', '05_schwarzschild_webgpu.png', presetOpts),
      millers_webgpu: await capturePreset('millers', '06_millers_webgpu.png', presetOpts),
      m87_webgpu: await capturePreset('m87', '07_m87_webgpu.png', presetOpts),
      quasar_webgpu: await capturePreset('quasar', '08_quasar_webgpu.png', presetOpts),
    };

    writeReport({
      diagWebGPU,
      skyRequestCount,
      drawerClosedInitially,
      backendToggleAbsent,
      cameraCheck: { target: targetCamera, applied: camApplied },
      pngBytesWebGPU,
      statsWebGPUInit,
      shots,
      sliderTest,
      hudHiddenAfterH,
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

    const camAppliedOk =
      Math.abs((camApplied?.radius ?? 999) - targetCamera.radius) < 0.1 &&
      Math.abs((camApplied?.elevationDeg ?? 999) - targetCamera.elevationDeg) < 0.5 &&
      Math.abs((camApplied?.azimuthDeg ?? 999) - targetCamera.azimuthDeg) < 0.5 &&
      Math.abs((camApplied?.rollDeg ?? 999) - targetCamera.rollDeg) < 0.5;
    check(camAppliedOk, 'Camera pose updates cleanly via setState()');

    check(
      statsWebGPUInit.meanLuma > 5 && statsWebGPUInit.pureBlackCenter > 0,
      'Default WebGPU frame renders non-blank black hole image with dark shadow core',
      `meanLuma=${statsWebGPUInit.meanLuma}, blackCenter=${statsWebGPUInit.pureBlackCenter}`
    );

    const rel = shots.relativistic_webgpu.stats;
    check(
      rel.leftBand.luma > rel.rightBand.luma * 1.4,
      'WebGPU Relativistic preset: approaching (-X) brighter than receding (+X)',
      `leftLuma=${rel.leftBand.luma}, rightLuma=${rel.rightBand.luma}`
    );
    check(
      rel.leftBand.blueOverRed > rel.rightBand.blueOverRed,
      'WebGPU Relativistic preset: approaching (-X) bluer than receding (+X)',
      `left B/R=${rel.leftBand.blueOverRed}, right B/R=${rel.rightBand.blueOverRed}`
    );
    check(
      rel.shadowCore.centroidOffsetXNorm !== null && rel.shadowCore.centroidOffsetXNorm > 0.01,
      'WebGPU Relativistic (a=0.998): Kerr shadow shifted RIGHT (+X)',
      `centroidOffsetX=${rel.shadowCore.centroidOffsetXNorm}`
    );

    const schw = shots.schwarzschild_webgpu.stats;
    check(
      schw.shadowCore.centroidOffsetXNorm !== null && Math.abs(schw.shadowCore.centroidOffsetXNorm) < 0.03,
      'WebGPU Schwarzschild (a=0): shadow symmetric near X=0',
      `centroidOffsetX=${schw.shadowCore.centroidOffsetXNorm}`
    );

    check(sliderTest?.ok === true, 'Live slider input updates simulator state cleanly');
    check(hudHiddenAfterH === true, 'Hotkey H cleanly toggles HUD visibility');

    // Keep unused helper reference out of lint noise
    void checkBackendToggleAbsent;
    finishReport();
  },
});
