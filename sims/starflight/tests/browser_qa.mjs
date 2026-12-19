#!/usr/bin/env node
/**
 * Relativistic Starflight (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Capture Suite
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchSimBrowserQA } from '../../../shared/testing/browserQaRunner.mjs';
import { SIMULATORS } from '../../../shared/simRegistry.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

launchSimBrowserQA({
  shotDir: SHOT_DIR,
  simId: 'starflight',
  debugHandle: '__STARFLIGHT__',
  preferredPort: 8787,
  profilePrefix: 'starflight-qa-',
  banner: '=== AUTOMATED STARFLIGHT CHROME QA ASSERTIONS ===',
  ignoreCanceledRequests: false,
  logErrorsOnThrow: true,
  async run(ctx) {
    const {
      cdp, port, baseUrl, evalJS, sleep, angleDiffDeg, waitFrames, waitForReady,
      waitForSamples, captureShot, analyzePng, capturePngSize, pressKey,
      imageMeanAbsDiff, checkDrawerClosedInitially, checkBackendToggleAbsent,
      measureLiveFps, testHudLayout, testHotkeyH, testSpaceAccumulation,
      capturePreset, verifySwitcherLinks, clickSimLink, getSkyRequestCount,
      getErrors, check, runCommonAssertions, writeReport, finishReport,
    } = ctx;

    console.log(`1. Navigating to ${baseUrl} (WebGPU boot)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const diagWebGPU = await waitForReady('__STARFLIGHT__', '/sims/starflight/', { maxMs: 15000 });
    await waitFrames(30);
    const skyRequests = getSkyRequestCount();
    const liveFpsWebGPU = await measureLiveFps({ mode: 'telemetry' });
    const pngBytesWebGPU = await capturePngSize();
    const drawerClosedInitially = await checkDrawerClosedInitially(true);
    const hudLayoutCheck = await testHudLayout({ filterQuery: 'pulsar', useEscKey: true });

    const s1 = await captureShot('01_webgpu_default_hud.png');
    const statsWebGPUInit = await analyzePng(s1.base64);
    const backendControlRemoved = await checkBackendToggleAbsent({ drawerShotName: '02_controls_drawer_webgpu.png' });

    console.log('2. Capturing all 6 Starflight presets in WebGPU...');
    const presetIds = ['sub_rel', 'headlight_90', 'uv_milkyway', 'cmb_glow', 'aft_redshift', 'brachistochrone'];
    const logPreset = ({ filename, d, tel, stats }) =>
      console.log(`Captured ${filename} (samples=${d?.samples}, meanLuma=${stats.meanLuma}, std=${stats.stdLuma}, beta=${tel?.beta?.toFixed?.(5)}, gamma=${tel?.gamma?.toFixed?.(2)}, T_cmb=${tel?.cmbPeakTempK?.toFixed?.(1)}K)`);
    const webgpuShots = {};
    for (let i = 0; i < presetIds.length; i++) {
      const id = presetIds[i];
      webgpuShots[id] = await capturePreset(id, `gpu_${String(i + 1).padStart(2, '0')}_${id}.png`, {
        targetSamples: 20, maxMs: 7000, extraState: { flightPosZ: 0.0 }, includeTelemetry: true, logFn: logPreset,
      });
    }

    console.log('3. Testing Exact SR (#ctrl-aberrationMode-1) vs Rest Frame (#ctrl-aberrationMode-0)...');
    await evalJS(`
      (window.__STARFLIGHT__.selectPreset ? window.__STARFLIGHT__.selectPreset('headlight_90', true) : window.__STARFLIGHT__.applyPreset('headlight_90', true));
      window.__STARFLIGHT__.setState({ paused: true, autoOrbit: false, flightPosZ: 0.0 });
      document.getElementById('controls-toggle')?.click();
    `);
    await sleep(300);
    const exactSrCheck = await evalJS(`({
      aberrationMode: window.__STARFLIGHT__.getState().aberrationMode,
      effectiveRapidity: window.__STARFLIGHT__.getTelemetry().effectiveRapidity,
      srChecked: document.getElementById('ctrl-aberrationMode-1')?.getAttribute('aria-checked'),
    })`);

    await evalJS(`document.getElementById('ctrl-aberrationMode-0')?.click()`);
    await waitFrames(4);
    const restFrameCheck = await evalJS(`({
      aberrationMode: window.__STARFLIGHT__.getState().aberrationMode,
      effectiveRapidity: window.__STARFLIGHT__.getTelemetry().effectiveRapidity,
      restChecked: document.getElementById('ctrl-aberrationMode-0')?.getAttribute('aria-checked'),
      srChecked: document.getElementById('ctrl-aberrationMode-1')?.getAttribute('aria-checked'),
    })`);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(250);
    await waitForSamples(20, 6000);
    await waitFrames(4);
    const statsAberrationOff = await analyzePng((await captureShot('03_aberration_off_webgpu.png')).base64);
    const aberrationDiff = imageMeanAbsDiff(webgpuShots.headlight_90.stats, statsAberrationOff);

    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(200);
    await evalJS(`document.getElementById('ctrl-aberrationMode-1')?.click()`);
    await waitFrames(4);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(200);

    console.log('4. Testing T hotkey (KeyT) Forward <-> Aft flip...');
    await evalJS(`
      document.activeElement?.blur?.();
      (window.__STARFLIGHT__.selectPreset ? window.__STARFLIGHT__.selectPreset('uv_milkyway', true) : window.__STARFLIGHT__.applyPreset('uv_milkyway', true));
      window.__STARFLIGHT__.setState({ paused: true, autoOrbit: false, flightPosZ: 0.0 });
    `);
    await waitForSamples(16, 6000);
    await waitFrames(4);
    const beforeT = await evalJS(`({ lookYawDeg: window.__STARFLIGHT__.getState().camera?.lookYawDeg ?? 0, tel: window.__STARFLIGHT__.getTelemetry() })`);
    const statsBeforeT = await analyzePng((await cdp.send('Page.captureScreenshot', { format: 'png' })).data);

    const waitYawSettled = async (targetYaw, timeoutMs = 3000) => {
      const start = Date.now();
      while (Date.now() - start < timeoutMs) {
        const y = await evalJS(`window.__STARFLIGHT__.getState().camera?.lookYawDeg ?? 0`);
        if (angleDiffDeg(y, targetYaw) < 2.0) break;
        await sleep(80);
      }
      await waitFrames(6);
    };

    await pressKey('t', 'KeyT', 84);
    await waitYawSettled((beforeT.lookYawDeg + 180) % 360);
    await waitForSamples(16, 6000);
    await waitFrames(4);
    const afterT1 = await evalJS(`({ lookYawDeg: window.__STARFLIGHT__.getState().camera?.lookYawDeg ?? 0 })`);
    const statsAfterT1 = await analyzePng((await captureShot('04_aft_flip_webgpu.png')).base64);
    const visualDiffFwdVsAft = imageMeanAbsDiff(statsBeforeT, statsAfterT1);

    await pressKey('t', 'KeyT', 84);
    await waitYawSettled(beforeT.lookYawDeg);
    const afterT2 = await evalJS(`({ lookYawDeg: window.__STARFLIGHT__.getState().camera?.lookYawDeg ?? 0 })`);

    console.log('5. Testing Space 128-sample progressive accumulation...');
    const { pausedAfterSpace, samplesReached, resumedAfterSpace, stats: stats128 } = await testSpaceAccumulation({
      presetId: 'headlight_90', preState: { paused: false, autoOrbit: false }, targetSamples: 128, maxMs: 15000,
      shotName: '05_headlight_128x_webgpu.png', preFrames: 10, pollMs: 100,
    });

    console.log('6. Testing live slider (#ctrl-rapidity), camera pose state, and H HUD toggle...');
    const sliderTest = await evalJS(`(() => {
      const target = document.getElementById('ctrl-rapidity');
      if (!target) return { ok: false };
      const before = window.__STARFLIGHT__.getState().rapidity;
      const origVal = target.value;
      target.value = '3.20';
      target.dispatchEvent(new Event('input', { bubbles: true }));
      const after = window.__STARFLIGHT__.getState().rapidity;
      target.value = origVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: Math.abs(after - 3.20) < 0.02 && Math.abs(before - after) > 0.5, before, after };
    })()`);

    await evalJS(`window.__STARFLIGHT__.setState({ paused: true, autoOrbit: false, camera: { lookYawDeg: 42.0, lookPitchDeg: -14.0, rollDeg: 8.0, fovDeg: 44.0 } })`);
    await waitFrames(4);
    const cameraPoseCheck = await evalJS(`window.__STARFLIGHT__.getState().camera`);
    const { hidden: hudHiddenAfterH, restored: hudRestoredAfterH } = await testHotkeyH({ blurFirst: true, postFrames: 4 });

    console.log('6b. Verifying Real 3D Star Catalog diagnostics and mode toggle...');
    const rawCatalogDiag = await evalJS(`window.__STARFLIGHT__.getDiagnostics()`);
    const catalogDiag = rawCatalogDiag?.rendererDiag || rawCatalogDiag;
    await evalJS(`window.__STARFLIGHT__.setState({ paused: true, catalogMode: 0 })`);
    await waitFrames(6);
    const statsCatOff = await analyzePng((await captureShot('05b_procedural_stars_webgpu.png')).base64);
    await evalJS(`window.__STARFLIGHT__.setState({ paused: true, catalogMode: 1 })`);
    await waitFrames(6);
    const statsCatOn = await analyzePng((await captureShot('05c_real_catalog_webgpu.png')).base64);
    const catalogToggleDiff = imageMeanAbsDiff(statsCatOn, statsCatOff);

    console.log(`7. Testing ${SIMULATORS.length}-simulator switcher E2E loop & root redirect...`);
    const switcherCheck = await verifySwitcherLinks('sim-switch-starflight');
    const e2eSwitchChain = {};
    for (const [key, sub, handle, expectedPath] of [
      ['diagBlackholeSwitch', 'sims/blackhole', '__GARGANTUA__', '/sims/blackhole/'],
      ['diagWormholeSwitch', 'sims/wormhole', '__WORMHOLE__', '/sims/wormhole/'],
      ['diagBinarySwitch', 'sims/binary', '__BINARY_BH__', '/sims/binary/'],
      ['diagWarpSwitch', 'sims/warp', '__WARP_DRIVE__', '/sims/warp/'],
      ['diagSupernovaSwitch', 'sims/supernova', '__SUPERNOVA__', '/sims/supernova/'],
      ['diagPulsarSwitch', 'sims/pulsar', '__PULSAR__', '/sims/pulsar/'],
      ['diagLensClusterSwitch', 'sims/lens-cluster', '__LENS_CLUSTER__', '/sims/lens-cluster/'],
      ['diagTdeSwitch', 'sims/tde', '__TDE__', '/sims/tde/'],
      ['diagStarflightReturn', 'sims/starflight', '__STARFLIGHT__', '/sims/starflight/'],
    ]) {
      await clickSimLink(sub);
      e2eSwitchChain[key] = await waitForReady(handle, expectedPath, { maxMs: 15000 });
      await waitFrames(10);
    }
    await captureShot('06_e2e_starflight_after_sim_loop.png');

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/?sim=starflight` });
    const diagRootRedirect = await waitForReady('__STARFLIGHT__', '/sims/starflight/', { maxMs: 15000 });

    const { hrefBySim } = switcherCheck;
    writeReport({
      diagWebGPU,
      diagRootRedirect,
      liveFpsWebGPU,
      skyRequests,
      drawerClosedInitially,
      backendControlRemoved,
      hudLayoutCheck,
      cameraPoseCheck,
      pngBytesWebGPU,
      statsWebGPUInit,
      webgpuShots,
      aberrationToggle: { exactSrCheck, restFrameCheck, statsAberrationOff, aberrationDiff },
      hotkeyT: { beforeT: { lookYawDeg: beforeT.lookYawDeg }, afterT1, afterT2, statsBeforeT, statsAfterT1, visualDiffFwdVsAft },
      accumulation128: { pausedAfterSpace, samplesReached, resumedAfterSpace, stats128 },
      sliderTest,
      hudHiddenAfterH,
      hudRestoredAfterH,
      switcherCheck: {
        hasNav: switcherCheck.hasNav,
        count: switcherCheck.count,
        noTabRole: switcherCheck.noTabRole,
        currentId: switcherCheck.currentId,
        noBackendParams: switcherCheck.noBackendParams,
        bhHref: hrefBySim.blackhole,
        whHref: hrefBySim.wormhole,
        binHref: hrefBySim.binary,
        warpHref: hrefBySim.warp,
        snHref: hrefBySim.supernova,
        pulHref: hrefBySim.pulsar,
        lensHref: hrefBySim['lens-cluster'],
        tdeHref: hrefBySim.tde,
      },
      e2eSwitchChain,
      errors: getErrors(),
    });

    runCommonAssertions({
      diagWebGPU,
      drawerClosedInitially,
      backendToggleAbsent: backendControlRemoved,
      skyRequests,
      liveFps: liveFpsWebGPU,
      pngBytes: pngBytesWebGPU,
    });

    check(
      catalogDiag?.catalogLoaded === true && catalogDiag?.catalogStarCount === 65536 &&
        catalogToggleDiff > 0.2 && statsCatOn.meanLuma > 2.5 && statsCatOff.meanLuma > 2.5,
      'Real 3D Astronomical Star Catalog (65,536 Hipparcos/Gaia stars) loaded and toggles cleanly',
      `stars=${catalogDiag?.catalogStarCount}, diff=${catalogToggleDiff}`
    );
    check(
      hudLayoutCheck?.hasTrigger && hudLayoutCheck?.hasPopover && hudLayoutCheck?.initiallyClosed &&
        hudLayoutCheck?.navHeight <= 42 && hudLayoutCheck?.navWidth <= 260 &&
        !hudLayoutCheck?.hdrNavOverlap && !hudLayoutCheck?.ctrlOverlap &&
        hudLayoutCheck?.opened && hudLayoutCheck?.groupCount === 4 && hudLayoutCheck?.pillCount === SIMULATORS.length &&
        !hudLayoutCheck?.overlap && hudLayoutCheck?.filteredCount === 1 && hudLayoutCheck?.closedAfterEsc,
      'Compact switcher trigger + categorized dropdown popover fit cleanly, filter live, and close on Escape',
      JSON.stringify(hudLayoutCheck)
    );
    check(statsWebGPUInit.meanLuma > 2.5 && statsWebGPUInit.maxLuma > 75, 'Default WebGPU viewport renders bright non-blank starflight scene', `meanLuma=${statsWebGPUInit.meanLuma}, maxLuma=${statsWebGPUInit.maxLuma}`);
    for (const id of presetIds) {
      const gpuShot = webgpuShots[id];
      check(gpuShot.stats.meanLuma > 2.5 && gpuShot.stats.maxLuma > 75 && gpuShot.stats.stdLuma > 2.0, `WebGPU preset '${id}' renders bright non-blank image`, `meanLuma=${gpuShot.stats.meanLuma}, maxLuma=${gpuShot.stats.maxLuma}, std=${gpuShot.stats.stdLuma}`);
    }

    const gSub = webgpuShots.sub_rel.tel?.gamma ?? 0;
    const gHead = webgpuShots.headlight_90.tel?.gamma ?? 0;
    const gUv = webgpuShots.uv_milkyway.tel?.gamma ?? 0;
    const gCmb = webgpuShots.cmb_glow.tel?.gamma ?? 0;
    const tCmbGlow = webgpuShots.cmb_glow.tel?.cmbPeakTempK ?? 0;
    const dAft = webgpuShots.aft_redshift.tel?.dopplerAft ?? 1;
    check(
      gSub > 1.1 && gHead > gSub && gUv > gHead && gCmb > gUv && tCmbGlow > 350 && dAft < 0.25,
      'Relativistic gamma, CMB forward temperature, and aft Doppler redshift scale monotonically across presets',
      `gamma=[${gSub.toFixed(2)}, ${gHead.toFixed(2)}, ${gUv.toFixed(2)}, ${gCmb.toFixed(2)}], T_cmb=${tCmbGlow.toFixed(1)}K, D_aft=${dAft.toFixed(3)}`
    );
    check(
      exactSrCheck?.aberrationMode === 1 && exactSrCheck?.effectiveRapidity > 1.4 &&
        restFrameCheck?.aberrationMode === 0 && restFrameCheck?.effectiveRapidity === 0 &&
        statsAberrationOff.meanLuma > 2.5 && aberrationDiff > 4.0,
      'Aberration toggle (Exact SR <-> Rest Frame) updates effectiveRapidity to 0 and produces large visual diff',
      `effEta: ${exactSrCheck?.effectiveRapidity?.toFixed?.(3)} -> ${restFrameCheck?.effectiveRapidity}, diff=${aberrationDiff}`
    );

    const yawDelta1 = angleDiffDeg(afterT1.lookYawDeg, beforeT.lookYawDeg);
    const yawDelta2 = angleDiffDeg(afterT2.lookYawDeg, beforeT.lookYawDeg);
    const colorShiftedToWarm =
      statsAfterT1.sceneRedOverBlue > statsBeforeT.sceneRedOverBlue * 1.15 ||
      statsAfterT1.sceneWarmRedPixels > statsBeforeT.sceneWarmRedPixels;
    check(
      Math.abs(yawDelta1 - 180) < 3.0 && yawDelta2 < 3.0 && visualDiffFwdVsAft > 4.0 && colorShiftedToWarm,
      'Hotkey T flips Forward <-> Aft (~180 deg) with blue/cyan forward -> warm/red aft color shift',
      `delta1=${yawDelta1.toFixed(1)}deg, delta2=${yawDelta2.toFixed(1)}deg, diff=${visualDiffFwdVsAft}, sceneRed/Blue: ${statsBeforeT.sceneRedOverBlue}->${statsAfterT1.sceneRedOverBlue}`
    );
    check(pausedAfterSpace && samplesReached >= 128 && resumedAfterSpace && stats128.meanLuma > 2.5, 'Space pauses flight & accumulates 128 progressive samples cleanly, then resumes', `samples=${samplesReached}`);
    check(sliderTest?.ok === true, 'Live #ctrl-rapidity slider updates simulator state cleanly', JSON.stringify(sliderTest));
    check(
      cameraPoseCheck && angleDiffDeg(cameraPoseCheck.lookYawDeg, 42.0) < 0.5 &&
        Math.abs(cameraPoseCheck.lookPitchDeg - -14.0) < 0.5 && Math.abs(cameraPoseCheck.rollDeg - 8.0) < 0.5 &&
        Math.abs((cameraPoseCheck.fovDeg ?? 56) - 44.0) < 0.5,
      'Camera pose (lookYawDeg, lookPitchDeg, rollDeg, fovDeg) updates cleanly via setState()',
      JSON.stringify(cameraPoseCheck)
    );
    check(hudHiddenAfterH === true && hudRestoredAfterH === true, 'Hotkey H cleanly toggles HUD visibility');
    check(diagRootRedirect?.allShadersCompiled === true && diagRootRedirect?.skyMapLoaded === true, 'Root /?sim=starflight routes cleanly into WebGPU starflight simulator');
    check(
      switcherCheck?.hasNav && switcherCheck?.count === SIMULATORS.length && switcherCheck?.noTabRole &&
        switcherCheck?.currentId === 'sim-switch-starflight' && switcherCheck?.noBackendParams &&
        switcherCheck?.targetHrefsClean,
      `${SIMULATORS.length}-simulator navbar switcher uses aria-current="page" and clean hrefs (no ?backend=)`
    );
    check(
      Object.values(e2eSwitchChain).every((d) => d?.allShadersCompiled === true && d?.skyMapLoaded === true),
      `E2E ${SIMULATORS.length}-simulator switcher boots cleanly in WebGPU across Starflight -> Black Hole -> Wormhole -> Binary BH -> Warp Drive -> Supernova -> Pulsar -> Lens Cluster -> TDE -> Starflight`
    );

    finishReport();
  },
});
