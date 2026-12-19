#!/usr/bin/env node
/**
 * Supernova Remnant (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Capture Suite
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchSimBrowserQA } from '../../../shared/testing/browserQaRunner.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

launchSimBrowserQA({
  shotDir: SHOT_DIR,
  simId: 'supernova',
  debugHandle: '__SUPERNOVA__',
  preferredPort: 8785,
  profilePrefix: 'supernova-qa-',
  banner: '=== AUTOMATED SUPERNOVA CHROME QA ASSERTIONS ===',
  ignoreCanceledRequests: false,
  logErrorsOnThrow: true,
  async run(ctx) {
    const {
      cdp, baseUrl, evalJS, sleep, waitFrames, waitForReady, waitForSamples,
      captureShot, analyzePng, capturePngSize, holdKey, imageMeanAbsDiff,
      checkDrawerClosedInitially, checkBackendToggleAbsent, measureLiveFps,
      testHotkeyH, capturePreset, getErrors, check, runCommonAssertions,
      writeReport, finishReport,
    } = ctx;

    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const diagWebGPU = await waitForReady('__SUPERNOVA__', '/sims/supernova/', { maxMs: 15000 });
    await waitFrames(30);
    const drawerClosedInitially = await checkDrawerClosedInitially(true);

    const s1 = await captureShot('01_default_hud_webgpu.png');
    const statsInit = await analyzePng(s1.base64);
    console.log('Captured 01_default_hud_webgpu.png', {
      meanLuma: statsInit.meanLuma, tealPixels: statsInit.tealPixels, goldWarmPixels: statsInit.goldWarmPixels,
    });

    const backendToggleAbsent = await checkBackendToggleAbsent({ drawerShotName: '02_controls_drawer_webgpu.png' });
    const liveFpsWebGPU = await measureLiveFps({ mode: 'telemetry', enableAutoOrbit: true, sleepMs: 1200 });
    const pngBytesWebGPU = await capturePngSize();

    const logPreset = ({ filename, d, tel, stats }) =>
      console.log(`Captured ${filename} (samples=${d?.samples}, meanLuma=${stats.meanLuma}, std=${stats.stdLuma}, Rsh=${tel?.shockRadiusLy?.toFixed?.(2)}, tau=${tel?.opticalDepth?.toFixed?.(2)})`);
    const presetOpts = { targetSamples: 20, maxMs: 6000, includeTelemetry: true, logFn: logPreset };

    const shots = {
      breakout: await capturePreset('breakout', '03_breakout_webgpu.png', presetOpts),
      sn1987a: await capturePreset('sn1987a', '04_sn1987a_webgpu.png', presetOpts),
      crab: await capturePreset('crab', '05_crab_webgpu.png', presetOpts),
      veil: await capturePreset('veil', '06_veil_webgpu.png', presetOpts),
      hubble_sho: await capturePreset('hubble_sho', '07_hubble_sho_webgpu.png', presetOpts),
      pulsar_cathedral: await capturePreset('pulsar_cathedral', '08_pulsar_cathedral_webgpu.png', presetOpts),
    };

    console.log('3. Testing 3 emission palettes (SHO / True Color / Chandra-JWST) via Controls drawer...');
    await evalJS(`
      window.__SUPERNOVA__.selectPreset('crab', true);
      window.__SUPERNOVA__.setState({ paused: true, autoOrbit: false });
      document.getElementById('controls-toggle')?.click();
    `);
    await sleep(300);
    await evalJS(`document.getElementById('ctrl-paletteMode-0')?.click()`);
    await sleep(120);
    await waitFrames(4);
    const shoUiCheck = await evalJS(`({
      paletteMode: window.__SUPERNOVA__.getState().paletteMode,
      shoChecked: document.getElementById('ctrl-paletteMode-0')?.getAttribute('aria-checked'),
      trueChecked: document.getElementById('ctrl-paletteMode-1')?.getAttribute('aria-checked'),
      chandraChecked: document.getElementById('ctrl-paletteMode-2')?.getAttribute('aria-checked'),
      drawerMeta: document.getElementById('drawer-physics-meta')?.textContent?.trim(),
    })`);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(250);
    await waitForSamples(20, 6000);
    await waitFrames(4);
    const statsPaletteSHO = await analyzePng((await captureShot('09_palette_hubble_sho_webgpu.png')).base64);
    const paletteDiff = imageMeanAbsDiff(shots.crab.stats, statsPaletteSHO);

    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(250);
    await evalJS(`document.getElementById('ctrl-paletteMode-2')?.click()`);
    await sleep(120);
    await waitFrames(4);
    const chandraUiCheck = await evalJS(`({
      paletteMode: window.__SUPERNOVA__.getState().paletteMode,
      chandraChecked: document.getElementById('ctrl-paletteMode-2')?.getAttribute('aria-checked'),
      drawerMeta: document.getElementById('drawer-physics-meta')?.textContent?.trim(),
    })`);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(250);
    await waitForSamples(20, 6000);
    await waitFrames(4);
    const statsPaletteChandra = await analyzePng((await captureShot('09b_palette_chandra_jwst_webgpu.png')).base64);
    const chandraDiff = imageMeanAbsDiff(shots.crab.stats, statsPaletteChandra);

    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(250);
    await evalJS(`document.getElementById('ctrl-paletteMode-1')?.click()`);
    await sleep(120);
    await waitFrames(4);
    const trueColorUiCheck = await evalJS(`({
      paletteMode: window.__SUPERNOVA__.getState().paletteMode,
      shoChecked: document.getElementById('ctrl-paletteMode-0')?.getAttribute('aria-checked'),
      trueChecked: document.getElementById('ctrl-paletteMode-1')?.getAttribute('aria-checked'),
      drawerMeta: document.getElementById('drawer-physics-meta')?.textContent?.trim(),
    })`);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(250);

    console.log('4. Testing interior W/S fly-through through the remnant shell...');
    await evalJS(`
      document.activeElement?.blur?.();
      window.__SUPERNOVA__.selectPreset('pulsar_cathedral', true);
      window.__SUPERNOVA__.setState({
        paused: false, autoOrbit: false,
        camera: { distance: 3.0, pivot: [0, 0, 0], azimuthDeg: 0, elevationDeg: 0, rollDeg: 0, lookYawDeg: 0, lookPitchDeg: 0 }
      });
    `);
    await waitFrames(6);
    const camBeforeFly = await evalJS(`window.__SUPERNOVA__.getState().camera`);
    const statsFlyBefore = await analyzePng((await cdp.send('Page.captureScreenshot', { format: 'png' })).data);

    await holdKey('w', 'KeyW', 87, 1600);
    await waitFrames(8);
    const camAfterW = await evalJS(`window.__SUPERNOVA__.getState().camera`);
    const telAfterW = await evalJS(`window.__SUPERNOVA__.getTelemetry()`);
    await evalJS(`window.__SUPERNOVA__.setState({ paused: true, autoOrbit: false })`);
    await waitForSamples(12, 4000);
    await waitFrames(4);
    const statsFlyW = await analyzePng((await captureShot('10_interior_flythrough_w_webgpu.png')).base64);
    const flyDiffW = imageMeanAbsDiff(statsFlyBefore, statsFlyW);

    await evalJS(`window.__SUPERNOVA__.setState({ paused: false, autoOrbit: false })`);
    await waitFrames(4);
    await holdKey('s', 'KeyS', 83, 1000);
    await waitFrames(8);
    const camAfterS = await evalJS(`window.__SUPERNOVA__.getState().camera`);
    const telAfterS = await evalJS(`window.__SUPERNOVA__.getTelemetry()`);
    const statsFlyS = await analyzePng((await cdp.send('Page.captureScreenshot', { format: 'png' })).data);

    console.log('5. Testing live slider (#ctrl-shockAge), Detonate/Evolve, and H HUD toggle...');
    const sliderTest = await evalJS(`(() => {
      const target = document.getElementById('ctrl-shockAge');
      if (!target) return { ok: false };
      const before = window.__SUPERNOVA__.getState().shockAge;
      const origVal = target.value;
      target.value = '0.92';
      target.dispatchEvent(new Event('input', { bubbles: true }));
      const after = window.__SUPERNOVA__.getState().shockAge;
      target.value = origVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: after > 1000 && Math.abs(before - after) > 200, before, after };
    })()`);

    await evalJS(`window.__SUPERNOVA__.detonate()`);
    const ageAtDetonateStart = await evalJS(`window.__SUPERNOVA__.getState().shockAge`);
    await sleep(900);
    const evolveStateMid = await evalJS(`({ evolving: window.__SUPERNOVA__.getState().evolving, shockAge: window.__SUPERNOVA__.getState().shockAge })`);
    await evalJS(`window.__SUPERNOVA__.stopEvolution()`);
    const { hidden: hudHiddenAfterH, restored: hudRestoredAfterH } = await testHotkeyH({ blurFirst: true, postFrames: 4 });

    console.log('6. Testing 5-sim switcher E2E...');
    const switcherCheck = await evalJS(`(() => {
      const nav = document.querySelector('nav[aria-label="Simulation switcher"]');
      const cur = nav?.querySelector('[aria-current="page"]');
      const bh = document.getElementById('sim-switch-blackhole');
      const wh = document.getElementById('sim-switch-wormhole');
      const bin = document.getElementById('sim-switch-binary');
      const warp = document.getElementById('sim-switch-warp');
      return {
        hasNav: Boolean(nav),
        noTabRole: nav?.getAttribute('role') !== 'tab' && bh?.getAttribute('role') !== 'tab',
        currentId: cur?.id,
        bhHref: bh?.getAttribute('href'),
        whHref: wh?.getAttribute('href'),
        binHref: bin?.getAttribute('href'),
        warpHref: warp?.getAttribute('href'),
      };
    })()`);

    await evalJS(`document.getElementById('sim-switch-blackhole')?.click()`);
    const diagBlackholeSwitch = await waitForReady('__GARGANTUA__', '/sims/blackhole/', { maxMs: 15000 });
    await waitFrames(12);
    await captureShot('11_e2e_blackhole_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-supernova')?.click()`);
    const diagSupernovaFromBH = await waitForReady('__SUPERNOVA__', '/sims/supernova/', { maxMs: 15000 });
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
    const diagWarpSwitch = await waitForReady('__WARP_DRIVE__', '/sims/warp/', { maxMs: 15000 });
    await waitFrames(12);
    await captureShot('14_e2e_warp_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-supernova')?.click()`);
    const diagSupernovaFromWarp = await waitForReady('__SUPERNOVA__', '/sims/supernova/', { maxMs: 15000 });
    await waitFrames(10);

    writeReport({
      diagWebGPU,
      liveFpsWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      pngBytesWebGPU,
      statsInit,
      shots,
      paletteToggle: { shoUiCheck, chandraUiCheck, trueColorUiCheck, statsPaletteSHO, statsPaletteChandra, paletteDiff, chandraDiff },
      evolveTest: { ageAtDetonateStart, evolveStateMid },
      flythroughTest: { camBeforeFly, camAfterW, camAfterS, telAfterW, telAfterS, statsFlyBefore, statsFlyW, statsFlyS, flyDiffW },
      sliderTest,
      hudHiddenAfterH,
      hudRestoredAfterH,
      switcherCheck,
      e2eSwitchChain: { diagBlackholeSwitch, diagSupernovaFromBH, diagWormholeSwitch, diagBinarySwitch, diagWarpSwitch, diagSupernovaFromWarp },
      errors: getErrors(),
    });

    runCommonAssertions({
      diagWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      liveFps: liveFpsWebGPU,
      pngBytes: pngBytesWebGPU,
    });

    check(statsInit.meanLuma > 3.0 && statsInit.maxLuma > 80 && statsInit.stdLuma > 2.0, 'Initial default HUD frame renders bright non-blank WebGPU image', `meanLuma=${statsInit.meanLuma}, maxLuma=${statsInit.maxLuma}, std=${statsInit.stdLuma}`);
    for (const [key, shot] of Object.entries(shots)) {
      check(shot.stats.meanLuma > 3.0 && shot.stats.maxLuma > 80 && shot.stats.stdLuma > 2.0, `Preset '${key}' renders bright non-blank WebGPU image`, `meanLuma=${shot.stats.meanLuma}, maxLuma=${shot.stats.maxLuma}, std=${shot.stats.stdLuma}`);
    }

    const rBreakout = shots.breakout.tel?.shockRadiusLy ?? 0;
    const rSn87 = shots.sn1987a.tel?.shockRadiusLy ?? 0;
    const rPulsar = shots.pulsar_cathedral.tel?.shockRadiusLy ?? 0;
    const rCrab = shots.crab.tel?.shockRadiusLy ?? 0;
    const rVeil = shots.veil.tel?.shockRadiusLy ?? 0;
    const vBreakout = shots.breakout.tel?.expansionVelocityKms ?? 0;
    const vCrab = shots.crab.tel?.expansionVelocityKms ?? 0;
    const vVeil = shots.veil.tel?.expansionVelocityKms ?? 0;
    const tauSho = shots.hubble_sho.tel?.opticalDepth ?? 0;
    const tauVeil = shots.veil.tel?.opticalDepth ?? 0;
    check(
      rVeil > rCrab && rCrab > rPulsar && rPulsar > rSn87 && rSn87 > rBreakout &&
        vBreakout > vCrab && vCrab > vVeil && tauSho > tauVeil,
      'Sedov-Taylor shock radius, expansion velocity & optical depth ordering hold across lifecycle presets',
      `Rsh=[${rBreakout.toExponential(2)}, ${rSn87.toFixed(2)}, ${rPulsar.toFixed(2)}, ${rCrab.toFixed(2)}, ${rVeil.toFixed(2)}] ly, tau=[Veil=${tauVeil.toFixed(2)}, SHO=${tauSho.toFixed(2)}]`
    );
    check(
      shoUiCheck?.paletteMode === 0 && shoUiCheck?.shoChecked === 'true' && /hubble\s*sho/i.test(shoUiCheck?.drawerMeta || '') &&
        chandraUiCheck?.paletteMode === 2 && chandraUiCheck?.chandraChecked === 'true' && /chandra/i.test(chandraUiCheck?.drawerMeta || '') &&
        trueColorUiCheck?.paletteMode === 1 && trueColorUiCheck?.trueChecked === 'true' && /true\s*color/i.test(trueColorUiCheck?.drawerMeta || '') &&
        statsPaletteSHO.meanLuma > 3.0 && statsPaletteChandra.meanLuma > 3.0 && paletteDiff > 2.5 && chandraDiff > 2.5,
      'Palette toggle (Hubble SHO <-> True Color <-> Chandra/JWST) updates UI, state & rendered image distinctly',
      `shoDiff=${paletteDiff}, chandraDiff=${chandraDiff}, meta='${chandraUiCheck?.drawerMeta}'`
    );
    check(
      evolveStateMid?.evolving === true && evolveStateMid?.shockAge > ageAtDetonateStart * 2.0,
      'Detonate & Evolve advances shockAge smoothly across the logarithmic lifecycle',
      `age: ${ageAtDetonateStart} -> ${evolveStateMid?.shockAge}`
    );
    const flyFinite =
      camAfterW?.pos?.every(Number.isFinite) && camAfterS?.pos?.every(Number.isFinite) &&
      Number.isFinite(telAfterW?.shockRadiusLy) && Number.isFinite(telAfterS?.opticalDepth);
    check(
      flyFinite && camAfterW.pos[2] < camBeforeFly.pos[2] - 1.0 && camAfterS.pos[2] > camAfterW.pos[2] + 0.5 &&
        statsFlyW.meanLuma > 3.0 && statsFlyW.maxLuma > 60 && statsFlyW.stdLuma > 2.0 &&
        statsFlyS.meanLuma > 3.0 && statsFlyS.maxLuma > 60 && flyDiffW > 1.5,
      'Interior W/S fly-through moves smoothly along ray through remnant with non-black, NaN-free frames',
      `posZ=[${camBeforeFly?.pos?.[2]?.toFixed?.(2)} -> W:${camAfterW?.pos?.[2]?.toFixed?.(2)} -> S:${camAfterS?.pos?.[2]?.toFixed?.(2)}], lumaW=${statsFlyW.meanLuma}, diffW=${flyDiffW}`
    );
    check(sliderTest?.ok === true, 'Live #ctrl-shockAge slider updates simulator state cleanly');
    check(hudHiddenAfterH === true && hudRestoredAfterH === true, 'Hotkey H cleanly toggles HUD visibility');
    check(
      switcherCheck?.hasNav && switcherCheck?.noTabRole && switcherCheck?.currentId === 'sim-switch-supernova' &&
        switcherCheck?.bhHref?.includes('sims/blackhole') && switcherCheck?.whHref?.includes('sims/wormhole') &&
        switcherCheck?.binHref?.includes('sims/binary') && switcherCheck?.warpHref?.includes('sims/warp') &&
        !switcherCheck?.bhHref?.includes('?backend=') && !switcherCheck?.whHref?.includes('?backend=') &&
        !switcherCheck?.binHref?.includes('?backend=') && !switcherCheck?.warpHref?.includes('?backend='),
      '5-simulator navbar switcher uses aria-current="page" and clean WebGPU-only hrefs'
    );
    const isOk = (d) => d?.allShadersCompiled === true && d?.skyMapLoaded === true;
    check(
      isOk(diagBlackholeSwitch) && isOk(diagSupernovaFromBH) && isOk(diagWormholeSwitch) &&
        isOk(diagBinarySwitch) && isOk(diagWarpSwitch) && isOk(diagSupernovaFromWarp),
      'E2E 5-simulator switcher boots WebGPU cleanly across Supernova <-> Black Hole <-> Wormhole <-> Binary BH <-> Warp Drive'
    );

    finishReport();
  },
});
