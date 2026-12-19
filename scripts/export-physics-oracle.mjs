#!/usr/bin/env node
/**
 * export-physics-oracle.mjs — Cross-language JS->Rust physics & 54-preset oracle.
 *
 * Imports all 9 ES physics & preset modules directly, evaluates canonical test
 * inputs and all 54 presets (6 per simulator), and emits deterministic JSON
 * (default) or flat `key=value` lines (`--kv`) for `desktop/tests/physics_parity.rs`.
 */

import * as BhPhysics from '../sims/blackhole/src/engine/Physics.js';
import * as BhPresets from '../sims/blackhole/src/engine/Presets.js';
import * as WhPhysics from '../sims/wormhole/src/engine/Physics.js';
import * as WhPresets from '../sims/wormhole/src/engine/Presets.js';
import * as BinPhysics from '../sims/binary/src/engine/Physics.js';
import * as BinPresets from '../sims/binary/src/engine/Presets.js';
import * as WarpPhysics from '../sims/warp/src/engine/Physics.js';
import * as WarpPresets from '../sims/warp/src/engine/Presets.js';
import * as SnPhysics from '../sims/supernova/src/engine/Physics.js';
import * as SnPresets from '../sims/supernova/src/engine/Presets.js';
import * as PulPhysics from '../sims/pulsar/src/engine/Physics.js';
import * as PulPresets from '../sims/pulsar/src/engine/Presets.js';
import * as SfPhysics from '../sims/starflight/src/engine/Physics.js';
import * as SfPresets from '../sims/starflight/src/engine/Presets.js';
import * as LcPhysics from '../sims/lens-cluster/src/engine/Physics.js';
import * as LcPresets from '../sims/lens-cluster/src/engine/Presets.js';
import * as TdePhysics from '../sims/tde/src/engine/Physics.js';
import * as TdePresets from '../sims/tde/src/engine/Presets.js';

function evalOracle() {
  // 1. Black Hole (Kerr telemetry)
  const bhSchw = BhPhysics.computeKerrTelemetry(0.0, 20.0, 0.0);
  const bhExt = BhPhysics.computeKerrTelemetry(0.998, 20.0, 0.14);

  // 2. Wormhole (Ellis / Morris-Thorne)
  const whA = WhPhysics.computeWormholeTelemetry(
    { metricType: 0, throatRadius: 2.2, throatLength: 0.6, lensingWidth: 1.4 },
    15.0
  );
  const whB = WhPhysics.computeWormholeTelemetry(
    { metricType: 0, throatRadius: 2.2, throatLength: 0.6, lensingWidth: 1.4 },
    -15.0
  );

  // 3. Binary BH (Equal mass + EMRI + Peters-Mathews)
  const binState = BinPhysics.computeBinaryState({ massRatio: 1.0, separation: 12.0 }, 0.5);
  const binRoche = BinPhysics.eggletonRocheRadius(10.0, 0.5, 0.5);
  const binPmRate = BinPhysics.petersMathewsRate(10.0, 0.25);

  // 4. Warp Drive (Alcubierre, Natario, Lentz, Twin)
  const warpShape = WarpPhysics.evalShape(0.0, 2.0, 3.0);
  const warpAlc = WarpPhysics.evalMetric([2.0, 0.0, 0.8], { metricType: 0, bubbleRadius: 2.0, wallThickness: 3.0, warpVelocity: 2.5 }, 1.0);
  const warpNat = WarpPhysics.evalMetric([2.0, 0.0, 0.8], { metricType: 1, bubbleRadius: 2.0, wallThickness: 3.0, warpVelocity: 2.5 }, 1.0);
  const warpTwin = WarpPhysics.evalMetric([2.0, 0.0, 0.8], { metricType: 3, bubbleRadius: 2.0, wallThickness: 3.0, warpVelocity: 2.5 }, 1.0);
  const warpTel = WarpPhysics.computeWarpTelemetry({ metricType: 0, bubbleRadius: 2.0, wallThickness: 3.0, warpVelocity: 2.5 });

  // 5. Supernova (Sedov-Taylor & Dual-HG)
  const snBreak = SnPhysics.evalSedovTaylor(0.002);
  const snVeil = SnPhysics.evalSedovTaylor(11000.0);
  const snHg = SnPhysics.evalDualHG(0.5, 0.65);
  const snTel = SnPhysics.computeSupernovaTelemetry({
    shockAge: 972.0,
    dustOpacity: 1.0,
    bokDensity: 1.0,
    cavityGlow: 1.0,
    shellThickness: 1.0,
    emissionGain: 1.2,
    starLuminosity: 1.0,
    paletteMode: 2,
  });

  // 6. Pulsar (GR light-bending & telemetry)
  const pulZ = PulPhysics.computeSurfaceRedshift(0.21);
  const pulRApp = PulPhysics.computeApparentRadius(0.21, 1);
  const pulPsiMax = PulPhysics.computeMaxVisibleAngle(0.21, 1);
  const pulFrac = PulPhysics.computeVisibleSurfaceFraction(0.21, 1);
  const pulTel = PulPhysics.computePulsarTelemetry({
    compactness: 0.21,
    spinPeriodMs: 33.0,
    spinVisualSpeed: 1.0,
    lensingMode: 1,
    obliquityDeg: 45.0,
  });

  // 7. Starflight (Cancellation-free SR + Brachistochrone)
  const sfKin = SfPhysics.kinematicsFromRapidity(7.65);
  const sfBrach = SfPhysics.computeBrachistochroneState(1.35, 1.0);
  const sfTel = SfPhysics.computeStarflightTelemetry({
    flightMode: 0,
    rapidity: 1.472219,
    properAccelG: 1.0,
    properTimeYr: 0.0,
    aberrationMode: 1,
    cmbVisibility: 1.0,
  });

  // 8. Lens Cluster (NFW + SIE Quad + Point-Mass)
  const lcNfw = LcPhysics.evalNfwFunctions(1.0);
  const lcCross = LcPhysics.computeLensTelemetry({
    lensModel: 1,
    einsteinRadius: 1.85,
    ellipticity: 0.34,
    extShear: 0.08,
    lensAngleDeg: 18.0,
    shearAngleDeg: -28.0,
    subhaloStrength: 0.0,
    sourceX: 0.07,
    sourceY: 0.05,
  });

  // 9. TDE (IBCO Hills limit + Lense-Thirring precession + Eddington ratio)
  const tdeRadiiSchw = TdePhysics.computeKerrRadii(0.0);
  const tdeRadiiKerr = TdePhysics.computeKerrRadii(0.95);
  const tdePeak = TdePhysics.computeTdeTelemetry({
    bhMassM6: 2.0,
    starMassSolar: 1.0,
    beta: 1.8,
    tdePhase: 0.42,
    spin: 0.72,
  });
  const tdeHills = TdePhysics.computeTdeTelemetry({
    bhMassM6: 35.0,
    starMassSolar: 1.0,
    beta: 1.0,
    tdePhase: 0.50,
    spin: 0.0,
  });

  const metrics = {
    'blackhole.schw.horizonR': bhSchw.horizonR,
    'blackhole.schw.iscoR': bhSchw.iscoR,
    'blackhole.schw.photonProgradeR': bhSchw.photonProgradeR,
    'blackhole.ext.horizonR': bhExt.horizonR,
    'blackhole.ext.iscoR': bhExt.iscoR,
    'blackhole.ext.shadowAngularDeg': bhExt.shadowAngularDeg,

    'wormhole.a.rOfL': whA.rOfL,
    'wormhole.a.drdl': whA.drdl,
    'wormhole.b.rOfL': whB.rOfL,
    'wormhole.b.apparentThroatDeg': whB.apparentThroatDeg,

    'binary.state.eta': binState.eta,
    'binary.state.omega': binState.omega,
    'binary.state.vOrbitalC': binState.vOrbitalC,
    'binary.state.timeToMergerM': binState.timeToMergerM,
    'binary.roche': binRoche,
    'binary.pmRate': binPmRate,

    'warp.shape.f': warpShape.f,
    'warp.alc.theta': warpAlc.theta,
    'warp.alc.t00': warpAlc.t00,
    'warp.nat.theta': warpNat.theta,
    'warp.nat.t00': warpNat.t00,
    'warp.twin.theta': warpTwin.theta,
    'warp.twin.t00': warpTwin.t00,
    'warp.tel.peakYork': warpTel.peakYork,
    'warp.tel.peakEnergyDensity': warpTel.peakEnergyDensity,
    'warp.tel.gForward': warpTel.gForward,

    'supernova.breakout.rLy': snBreak.shockRadiusLy,
    'supernova.breakout.vKms': snBreak.expansionVelocityKms,
    'supernova.veil.rLy': snVeil.shockRadiusLy,
    'supernova.veil.vKms': snVeil.expansionVelocityKms,
    'supernova.dualHg': snHg,
    'supernova.tel.opticalDepth': snTel.opticalDepth,
    'supernova.tel.centralTempK': snTel.centralTempK,

    'pulsar.surfaceRedshift': pulZ,
    'pulsar.apparentRadius': pulRApp,
    'pulsar.maxVisibleAngle': pulPsiMax,
    'pulsar.visibleFraction': pulFrac,
    'pulsar.tel.spinFreqHz': pulTel.spinFreqHz,
    'pulsar.tel.omegaVis': pulTel.omegaVis,

    'starflight.kin.oneMinusBeta': sfKin.oneMinusBeta,
    'starflight.kin.gamma': sfKin.gamma,
    'starflight.kin.dopplerFwd': sfKin.dopplerFwd,
    'starflight.brach.eta': sfBrach.rapidity,
    'starflight.brach.coordTimeYr': sfBrach.coordTimeYr,
    'starflight.tel.trueBeta': sfTel.trueBeta,
    'starflight.tel.cmbPeakTempK': sfTel.cmbPeakTempK,

    'lens.nfw.F': lcNfw.F,
    'lens.nfw.g': lcNfw.g,
    'lens.cross.totalMag': lcCross.totalMagnification,
    'lens.cross.timeDelayDays': lcCross.timeDelayDays,

    'tde.schw.horizonR': tdeRadiiSchw.horizonR,
    'tde.schw.iscoR': tdeRadiiSchw.iscoR,
    'tde.schw.ibcoR': tdeRadiiSchw.ibcoR,
    'tde.kerr.ibcoR': tdeRadiiKerr.ibcoR,
    'tde.peak.rTidalRg': tdePeak.rTidalRg,
    'tde.peak.precessDeg': tdePeak.precessDeg,
    'tde.peak.eddingtonRatio': tdePeak.eddingtonRatio,
    'tde.hills.hillsMassM6': tdeHills.hillsMassM6,
    'tde.hills.swallowedDirect': tdeHills.swallowedDirect ? 1.0 : 0.0,
  };

  const presetSources = [
    { sim: 'blackhole', list: BhPresets.PRESETS, keyName: 'spin', extractKey: (p) => p.spin },
    { sim: 'wormhole', list: WhPresets.PRESETS, keyName: 'throatRadius', extractKey: (p) => p.throatRadius },
    { sim: 'binary', list: BinPresets.PRESETS, keyName: 'massRatio', extractKey: (p) => p.massRatio },
    { sim: 'warp', list: WarpPresets.PRESETS, keyName: 'warpVelocity', extractKey: (p) => p.warpVelocity },
    { sim: 'supernova', list: SnPresets.PRESETS, keyName: 'shockAge', extractKey: (p) => p.shockAge },
    { sim: 'pulsar', list: PulPresets.PRESETS, keyName: 'spinPeriodMs', extractKey: (p) => p.spinPeriodMs },
    { sim: 'starflight', list: SfPresets.PRESETS, keyName: 'rapidity', extractKey: (p) => p.rapidity },
    { sim: 'lens-cluster', list: LcPresets.PRESETS, keyName: 'einsteinRadius', extractKey: (p) => p.einsteinRadius },
    { sim: 'tde', list: TdePresets.PRESETS, keyName: 'bhMassM6', extractKey: (p) => p.bhMassM6 },
  ];

  const FIELD_ALIASES = {
    relativistic_mode: 'rel_mode',
    lensing_strength: 'lensing',
    bloom_intensity: 'bloom',
    anamorphic_intensity: 'anamorphic',
    sky_rotation: 'sky_rot',
    sky_rotation_a: 'sky_rot_a',
    sky_rotation_b: 'sky_rot_b',
  };

  const toRustKey = (jsKey) => {
    const snake = jsKey.replace(/([A-Z])/g, '_$1').toLowerCase();
    return FIELD_ALIASES[snake] || snake;
  };

  const flattenFields = (obj, out) => {
    if (!obj || typeof obj !== 'object') return;
    for (const [k, v] of Object.entries(obj)) {
      const rk = toRustKey(k);
      if (typeof v === 'number') {
        if (!Number.isFinite(v)) {
          throw new Error(`Non-finite numeric preset field ${k}=${v}`);
        }
        out[rk] = v;
      } else if (typeof v === 'boolean') {
        out[rk] = v ? 1 : 0;
      } else if (Array.isArray(v) && v.every((x) => typeof x === 'number')) {
        v.forEach((x, i) => {
          if (!Number.isFinite(x)) {
            throw new Error(`Non-finite array preset field ${k}[${i}]=${x}`);
          }
          out[`${rk}[${i}]`] = x;
        });
      }
    }
  };

  const presets = [];
  for (const src of presetSources) {
    src.list.forEach((p, idx) => {
      const params = p.params || {};
      const cam = p.camera || {};
      const exposure = Number(params.exposure);
      const fovDeg = Number(cam.fovDeg ?? params.fovDeg);
      const keyVal = Number(src.extractKey(params));
      const fields = {};
      flattenFields(params, fields);
      flattenFields(cam, fields);
      presets.push({
        sim: src.sim,
        index: idx,
        id: p.id,
        exposure,
        fovDeg,
        keyName: src.keyName,
        keyValue: keyVal,
        fields,
      });
    });
  }

  return { metrics, presets };
}

const oracle = evalOracle();
for (const [k, v] of Object.entries(oracle.metrics)) {
  if (!Number.isFinite(v)) {
    throw new Error(`Non-finite metric ${k}=${v} in export-physics-oracle.mjs`);
  }
}
for (const p of oracle.presets) {
  if (!Number.isFinite(p.exposure) || !Number.isFinite(p.fovDeg) || !Number.isFinite(p.keyValue)) {
    throw new Error(`Non-finite preset field in ${p.sim}[${p.index}] (${p.id}): ${JSON.stringify(p)}`);
  }
}

if (process.argv.includes('--kv')) {
  for (const [k, v] of Object.entries(oracle.metrics)) {
    console.log(`metric:${k}=${Number(v).toPrecision(15)}`);
  }
  for (const p of oracle.presets) {
    console.log(
      `preset:${p.sim}:${p.index}:${p.id}=${Number(p.exposure).toPrecision(12)},${Number(p.fovDeg).toPrecision(12)},${p.keyName},${Number(p.keyValue).toPrecision(12)}`
    );
    for (const [fk, fv] of Object.entries(p.fields)) {
      console.log(`preset_field:${p.sim}:${p.index}:${p.id}:${fk}=${Number(fv).toPrecision(12)}`);
    }
  }
} else {
  console.log(JSON.stringify(oracle, null, 2));
}
