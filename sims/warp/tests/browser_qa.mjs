#!/usr/bin/env node
/**
 * Alcubierre Warp Drive (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Capture Suite
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchSimBrowserQA } from '../../../shared/testing/browserQaRunner.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

launchSimBrowserQA({
  shotDir: SHOT_DIR,
  simId: 'warp',
  debugHandle: '__WARP_DRIVE__',
  preferredPort: 8784,
  profilePrefix: 'warp-drive-qa-',
  banner: '=== AUTOMATED WARP DRIVE CHROME QA ASSERTIONS ===',
  ignoreCanceledRequests: false,
  logErrorsOnThrow: true,
  async run(ctx) {
    const {
      cdp, baseUrl, evalJS, sleep, waitFrames, waitForReady, waitForSamples,
      captureShot, analyzePng, capturePngSize, pressKey, imageMeanAbsDiff,
      checkDrawerClosedInitially, checkBackendToggleAbsent, measureLiveFps,
      testHotkeyH, capturePreset, getErrors, check, runCommonAssertions,
      writeReport, finishReport,
    } = ctx;

    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const diagWebGPU = await waitForReady('__WARP_DRIVE__', '/sims/warp/', { maxMs: 15000 });
    await waitFrames(30);
    const drawerClosedInitially = await checkDrawerClosedInitially(true);

    const s1 = await captureShot('01_default_hud_webgpu.png');
    const statsInit = await analyzePng(s1.base64);
    console.log('Captured 01_default_hud_webgpu.png', { meanLuma: statsInit.meanLuma, cyanPixels: statsInit.cyanPixels });

    const backendToggleAbsent = await checkBackendToggleAbsent({ drawerShotName: '02_controls_drawer_webgpu.png' });
    const liveFpsWebGPU = await measureLiveFps({ mode: 'telemetry', enableAutoOrbit: true, sleepMs: 1200 });
    const pngBytesWebGPU = await capturePngSize();

    const logPreset = ({ filename, d, tel, stats }) =>
      console.log(`Captured ${filename} (samples=${d?.samples}, meanLuma=${stats.meanLuma}, centerLuma=${stats.centerMeanLuma}, darkCore=${stats.darkCorePixels}, cyan=${stats.cyanPixels}, horizon=${tel?.horizonAngleDeg?.toFixed?.(1) ?? tel?.horizonAngleDeg})`);
    const presetOpts = { targetSamples: 20, maxMs: 6000, includeTelemetry: true, logFn: logPreset };

    const shots = {
      subluminal: await capturePreset('subluminal', '03_subluminal_webgpu.png', presetOpts),
      light_barrier: await capturePreset('light_barrier', '04_light_barrier_webgpu.png', presetOpts),
      superluminal: await capturePreset('superluminal', '05_superluminal_webgpu.png', presetOpts),
      bridge: await capturePreset('bridge', '06_bridge_webgpu.png', presetOpts),
      thin_wall: await capturePreset('thin_wall', '07_thin_wall_webgpu.png', presetOpts),
      natario: await capturePreset('natario', '08_natario_webgpu.png', presetOpts),
    };

    console.log('2. Selecting Lentz Soliton metric (#ctrl-metricType-2) on WebGPU...');
    await evalJS(`
      window.__WARP_DRIVE__.selectPreset('superluminal', true);
      window.__WARP_DRIVE__.setState({ paused: true, autoOrbit: false });
      document.getElementById('controls-toggle')?.click();
    `);
    await sleep(300);
    await evalJS(`document.getElementById('ctrl-metricType-2')?.click()`);
    await waitFrames(4);
    const lentzUiCheck = await evalJS(`({
      metricType: window.__WARP_DRIVE__.getState().metricType,
      checked: document.getElementById('ctrl-metricType-2')?.getAttribute('aria-checked'),
      drawerMeta: document.getElementById('drawer-metric-meta')?.textContent?.trim(),
    })`);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(250);
    const lentzDiag = await waitForSamples(20, 6000);
    await waitFrames(4);
    const statsLentz = await analyzePng((await captureShot('09_lentz_webgpu.png')).base64);

    console.log('3. Testing Bridge View aft causal horizon (lookYawDeg=180, lookPitchDeg=0)...');
    await evalJS(`
      window.__WARP_DRIVE__.selectPreset('bridge', true);
      window.__WARP_DRIVE__.setState({ paused: true, autoOrbit: false, camera: { lookYawDeg: 180, lookPitchDeg: 0 } });
    `);
    await waitFrames(6);
    await waitForSamples(20, 6000);
    await waitFrames(4);
    const statsBridgeAft = await analyzePng((await captureShot('10_bridge_aft_horizon_webgpu.png')).base64);

    console.log('4. Testing T hotkey (KeyT) cameraMode toggle...');
    await evalJS(`document.activeElement?.blur?.(); window.__WARP_DRIVE__.selectPreset('superluminal', true); window.__WARP_DRIVE__.setState({ paused: true, autoOrbit: false });`);
    await waitFrames(6);
    const beforeT = await evalJS(`({ cameraMode: window.__WARP_DRIVE__.getState().cameraMode, telText: document.getElementById('tel-cam-mode')?.textContent?.trim() })`);
    const statsBeforeT = await analyzePng((await cdp.send('Page.captureScreenshot', { format: 'png' })).data);

    const waitBlendTarget = async (targetBlend, timeoutMs = 2500) => {
      const t0 = Date.now();
      while (Date.now() - t0 < timeoutMs) {
        const b = await evalJS(`window.__WARP_DRIVE__.getState().camera?.frameBlend`);
        if (typeof b === 'number' && Math.abs(b - targetBlend) < 0.02) break;
        await sleep(80);
      }
      await waitFrames(8);
    };

    await pressKey('t', 'KeyT', 84);
    await waitBlendTarget(1.0);
    const afterT1 = await evalJS(`({ cameraMode: window.__WARP_DRIVE__.getState().cameraMode, frameBlend: window.__WARP_DRIVE__.getState().camera?.frameBlend, telText: document.getElementById('tel-cam-mode')?.textContent?.trim() })`);
    const statsAfterT1 = await analyzePng((await cdp.send('Page.captureScreenshot', { format: 'png' })).data);
    const visualDiffChaseVsBridge = imageMeanAbsDiff(statsBeforeT, statsAfterT1);

    await pressKey('t', 'KeyT', 84);
    await waitBlendTarget(0.0);
    const afterT2 = await evalJS(`({ cameraMode: window.__WARP_DRIVE__.getState().cameraMode, frameBlend: window.__WARP_DRIVE__.getState().camera?.frameBlend, telText: document.getElementById('tel-cam-mode')?.textContent?.trim() })`);

    console.log('5. Testing live slider (#ctrl-warpVelocity) and H HUD toggle...');
    const sliderTest = await evalJS(`(() => {
      const target = document.getElementById('ctrl-warpVelocity');
      if (!target) return { ok: false };
      const before = window.__WARP_DRIVE__.getState().warpVelocity;
      const origVal = target.value;
      target.value = '4.25';
      target.dispatchEvent(new Event('input', { bubbles: true }));
      const after = window.__WARP_DRIVE__.getState().warpVelocity;
      target.value = origVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: Math.abs(after - 4.25) < 0.05 && Math.abs(before - after) > 0.5, before, after };
    })()`);

    const { hidden: hudHiddenAfterH, restored: hudRestoredAfterH } = await testHotkeyH({ blurFirst: true, postFrames: 4 });

    console.log('6. Testing 4-sim switcher E2E...');
    const switcherCheck = await evalJS(`(() => {
      const nav = document.querySelector('nav[aria-label="Simulation switcher"]');
      const cur = nav?.querySelector('[aria-current="page"]');
      const bh = document.getElementById('sim-switch-blackhole');
      const wh = document.getElementById('sim-switch-wormhole');
      const bin = document.getElementById('sim-switch-binary');
      return {
        hasNav: Boolean(nav),
        noTabRole: nav?.getAttribute('role') !== 'tab' && bh?.getAttribute('role') !== 'tab',
        currentId: cur?.id,
        bhHref: bh?.getAttribute('href'),
        whHref: wh?.getAttribute('href'),
        binHref: bin?.getAttribute('href'),
      };
    })()`);

    await evalJS(`document.getElementById('sim-switch-blackhole')?.click()`);
    const diagBlackholeSwitch = await waitForReady('__GARGANTUA__', '/sims/blackhole/', { maxMs: 15000 });
    await waitFrames(12);
    await captureShot('11_e2e_blackhole_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-warp')?.click()`);
    const diagWarpFromBH = await waitForReady('__WARP_DRIVE__', '/sims/warp/', { maxMs: 15000 });
    await waitFrames(10);

    await evalJS(`document.getElementById('sim-switch-wormhole')?.click()`);
    const diagWormholeSwitch = await waitForReady('__WORMHOLE__', '/sims/wormhole/', { maxMs: 15000 });
    await waitFrames(12);
    await captureShot('12_e2e_wormhole_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-binary')?.click()`);
    const diagBinarySwitch = await waitForReady('__BINARY_BH__', '/sims/binary/', { maxMs: 15000 });
    await waitFrames(12);
    await captureShot('13_e2e_binary_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-warp')?.click()`);
    const diagWarpFromBinary = await waitForReady('__WARP_DRIVE__', '/sims/warp/', { maxMs: 15000 });
    await waitFrames(10);

    const natarioVsAlcubierreDiff = imageMeanAbsDiff(shots.superluminal.stats, shots.natario.stats);
    const lentzVsAlcubierreDiff = imageMeanAbsDiff(shots.superluminal.stats, statsLentz);

    writeReport({
      diagWebGPU,
      liveFpsWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      pngBytesWebGPU,
      statsInit,
      shots,
      lentz: { ui: lentzUiCheck, samples: lentzDiag?.samples, stats: statsLentz },
      statsBridgeAft,
      natarioVsAlcubierreDiff,
      lentzVsAlcubierreDiff,
      hotkeyT: { beforeT, afterT1, afterT2, visualDiffChaseVsBridge },
      sliderTest,
      hudHiddenAfterH,
      hudRestoredAfterH,
      switcherCheck,
      e2eSwitchChain: { diagBlackholeSwitch, diagWarpFromBH, diagWormholeSwitch, diagBinarySwitch, diagWarpFromBinary },
      errors: getErrors(),
    });

    runCommonAssertions({
      diagWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      liveFps: liveFpsWebGPU,
      pngBytes: pngBytesWebGPU,
    });

    check(statsInit.meanLuma > 3.0 && statsInit.maxLuma > 80, 'Initial default HUD frame renders bright non-blank WebGPU image', `meanLuma=${statsInit.meanLuma}, maxLuma=${statsInit.maxLuma}`);
    for (const [key, shot] of Object.entries(shots)) {
      check(shot.stats.meanLuma > 3.0 && shot.stats.maxLuma > 80, `Preset '${key}' renders bright non-blank WebGPU image`, `meanLuma=${shot.stats.meanLuma}, maxLuma=${shot.stats.maxLuma}`);
    }
    check(natarioVsAlcubierreDiff > 2.5, 'Natario zero-expansion bubble renders distinctly from Alcubierre', `meanAbsDiff=${natarioVsAlcubierreDiff}`);
    check(
      lentzUiCheck?.metricType === 2 && lentzUiCheck?.checked === 'true' && /lentz/i.test(lentzUiCheck?.drawerMeta || '') &&
        statsLentz.meanLuma > 3.0 && statsLentz.maxLuma > 80 && lentzVsAlcubierreDiff > 1.5,
      'Lentz Soliton metric (#ctrl-metricType-2) renders cleanly & distinctly from Alcubierre',
      `meanLuma=${statsLentz.meanLuma}, diff=${lentzVsAlcubierreDiff}, meta='${lentzUiCheck?.drawerMeta}'`
    );

    const hSub = shots.subluminal.tel?.horizonAngleDeg ?? -1;
    const hBar = shots.light_barrier.tel?.horizonAngleDeg ?? -1;
    const hBri = shots.bridge.tel?.horizonAngleDeg ?? -1;
    const hSup = shots.superluminal.tel?.horizonAngleDeg ?? -1;
    const hThn = shots.thin_wall.tel?.horizonAngleDeg ?? -1;
    check(
      shots.subluminal.tel?.hasHorizon === false && hSub === 0 &&
        shots.light_barrier.tel?.hasHorizon === true && Math.abs(hBar) < 0.05 &&
        hBri > 120 && hSup > hBri && hThn > hSup,
      'Aft causal horizonAngleDeg is 0 deg at 1.0c and grows monotonically for v_s > 1',
      `[0.8c=${hSub}, 1.0c=${hBar.toFixed?.(1)}, 2.2c=${hBri.toFixed?.(1)}, 2.5c=${hSup.toFixed?.(1)}, 3.5c=${hThn.toFixed?.(1)}]`
    );
    check(
      statsBridgeAft.darkCorePixels > 5000 && statsBridgeAft.darkCorePixels > shots.bridge.stats.darkCorePixels * 2 &&
        shots.bridge.stats.centerMeanLuma > statsBridgeAft.centerMeanLuma,
      'Bridge aft look (180 deg) shows dark causal horizon while forward Bridge shows bright caustic/starfield',
      `aftDark=${statsBridgeAft.darkCorePixels}, fwdDark=${shots.bridge.stats.darkCorePixels}, fwdCenterLuma=${shots.bridge.stats.centerMeanLuma}, aftCenterLuma=${statsBridgeAft.centerMeanLuma}`
    );
    check(
      beforeT.cameraMode === 0 && afterT1.cameraMode === 1 && afterT2.cameraMode === 0 &&
        /bridge/i.test(afterT1.telText || '') && /chase/i.test(afterT2.telText || '') && visualDiffChaseVsBridge > 3.0,
      'Hotkey T toggles cameraMode External Chase <-> Inside Bridge with visual & telemetry update',
      `tel: '${beforeT.telText}' -> '${afterT1.telText}' -> '${afterT2.telText}', diff=${visualDiffChaseVsBridge}`
    );
    check(sliderTest?.ok === true, 'Live #ctrl-warpVelocity slider updates simulator state cleanly');
    check(hudHiddenAfterH === true && hudRestoredAfterH === true, 'Hotkey H cleanly toggles HUD visibility');
    check(
      switcherCheck?.hasNav && switcherCheck?.noTabRole && switcherCheck?.currentId === 'sim-switch-warp' &&
        switcherCheck?.bhHref?.includes('sims/blackhole') && switcherCheck?.whHref?.includes('sims/wormhole') &&
        switcherCheck?.binHref?.includes('sims/binary') && !switcherCheck?.bhHref?.includes('?backend=') &&
        !switcherCheck?.whHref?.includes('?backend=') && !switcherCheck?.binHref?.includes('?backend='),
      '4-simulator navbar switcher uses aria-current="page" and clean WebGPU-only hrefs'
    );
    const isOk = (d) => d?.allShadersCompiled === true && d?.skyMapLoaded === true;
    check(
      isOk(diagBlackholeSwitch) && isOk(diagWarpFromBH) && isOk(diagWormholeSwitch) && isOk(diagBinarySwitch) && isOk(diagWarpFromBinary),
      'E2E 4-simulator switcher boots WebGPU cleanly across Warp <-> Black Hole <-> Wormhole <-> Binary BH'
    );

    finishReport();
  },
});
