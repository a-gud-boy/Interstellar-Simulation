struct SupernovaBakeUniforms {
  grid_shock_age_turb : vec4<f32>, // (lutSize, rShock, shockAgeNorm, rtTurbulence)
  dust_bok_thick_emit : vec4<f32>, // (dustOpacity, bokDensity, shellThickness, emissionGain)
  morph_adv           : vec4<f32>, // (bipolarPower, curtainWeight, filamentContrast, adv)
  bounds_pad          : vec4<f32>, // (lutHalfExtentNorm, 0.0, 0.0, 0.0)
};

@group(0) @binding(0) var<uniform> b: SupernovaBakeUniforms;
@group(0) @binding(1) var uVolumeNoise: texture_3d<f32>;
@group(0) @binding(2) var sVolume: sampler;
@group(0) @binding(3) var outRemnantLut: texture_storage_3d<rgba16float, write>;

const JET_AXIS : vec3f = vec3f(0.24495, 0.90837, -0.33875);

fn gaussianBandInv(x: f32, center: f32, invWidth: f32) -> f32 {
  let u = (x - center) * invWidth;
  return exp(-min(u * u, 40.0));
}

fn evalBakeExtinctionAndTemp(
  pTap: vec3f,
  rHat: vec3f,
  u: f32,
  invPolarStretch: f32,
  qBaseScale: f32,
  adv: f32,
  rtTurb: f32,
  wBreakout: f32,
  invShellThick: f32,
  gasExtScale: f32,
  dustAgeScale: f32,
  dustSurvive: f32,
  bokDensity: f32,
  dipoleAsym: f32,
  needTemp: bool
) -> vec2f {
  if (u > 1.46) {
    return vec2f(0.0, 0.35);
  }

  let uMorph = u * invPolarStretch;

  let qBaseTap = pTap * qBaseScale - rHat * (adv * 0.45);
  let n1 = textureSampleLevel(uVolumeNoise, sVolume, qBaseTap, 0.0);

  let asym = 1.0 + dipoleAsym + 0.14 * (n1.r - 0.5);
  let uWarp = (uMorph / max(asym, 0.55))
            + (n1.r - 0.5) * (0.24 * rtTurb)
            + (n1.g - 0.5) * (0.09 * rtTurb);

  let shellEnv = gaussianBandInv(uWarp, 0.94, 5.2 * invShellThick);
  var gasExt = gasExtScale * shellEnv * smoothstep(0.38, 0.88, n1.g);

  if (wBreakout > 0.01 && uWarp < 0.78) {
    let fbEnv = (1.0 - smoothstep(0.45, 0.78, uWarp)) * wBreakout;
    gasExt += fbEnv * (0.85 + 1.2 * (1.0 - n1.r));
  }

  var dustExt : f32 = 0.0;
  if (dustAgeScale > 1e-5 && dustSurvive > 1e-4) {
    let dustBand = smoothstep(0.74, 0.96, uWarp) * (1.0 - smoothstep(1.16, 1.38, uWarp));
    if (dustBand > 1e-4) {
      let qRadial = rHat * (1.75 + 0.90 * log(1.0 + 2.4 * u) - adv * 0.95)
                  + (n1.rgb - vec3f(0.5)) * (0.42 * rtTurb);
      let qWeb = pTap * 0.54 + (n1.rgb - vec3f(0.5)) * (0.32 * rtTurb) - rHat * (adv * 0.75);
      let qRT = mix(qWeb, qRadial * 0.58, 0.35 * smoothstep(0.08, 0.38, u));
      let n2 = textureSampleLevel(uVolumeNoise, sVolume, qRT, 0.0);
      let qMicro = pTap * 1.28 - rHat * (adv * 1.15) + (n2.rgb - vec3f(0.5)) * 0.28;
      let n3 = textureSampleLevel(uVolumeNoise, sVolume, qMicro, 0.0);

      let pillar = smoothstep(0.50, 0.82, (1.0 - n2.b) * 0.56 + n1.r * 0.44)
                 * smoothstep(0.32, 0.80, 1.0 - n3.b);
      let bokKnot = smoothstep(0.56, 0.87, (1.0 - n2.b) * 0.66 + (1.0 - n1.b) * 0.34) * bokDensity;
      dustExt = (1.02 * pillar + 3.25 * bokKnot) * dustBand * dustAgeScale * dustSurvive;
    }
  }

  var tempNorm : f32 = 0.35;
  if (needTemp) {
    let hotZone = clamp(1.0 - smoothstep(0.42, 1.05, uWarp), 0.0, 1.0);
    let dustCool = clamp(dustExt / max(dustExt + 0.35, 1e-4), 0.0, 1.0);
    tempNorm = clamp(mix(0.28 + 0.58 * hotZone, 0.95, wBreakout * 0.75) * (1.0 - 0.48 * dustCool), 0.05, 1.0);
  }

  return vec2f(gasExt + dustExt, tempNorm);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let lutSize = u32(round(b.grid_shock_age_turb.x));
  if (gid.x >= lutSize || gid.y >= lutSize || gid.z >= lutSize) {
    return;
  }

  let fSize = f32(lutSize);
  let halfExtNorm = max(b.bounds_pad.x, 1.0);
  let uvw = (vec3f(gid) + 0.5) / fSize;
  let pNorm = (uvw * 2.0 - 1.0) * halfExtNorm;
  let uVoxel = length(pNorm);

  // Immediate early-out outside the active remnant sphere (skips ~51.7% of cube voxels)
  if (uVoxel > 1.48) {
    textureStore(outRemnantLut, vec3i(gid), vec4f(0.0, 0.35, 0.0, 1.0));
    return;
  }

  let rShock = max(b.grid_shock_age_turb.y, 0.5);
  let invRShock = 1.0 / rShock;
  let shockAgeNorm = clamp(b.grid_shock_age_turb.z, 0.0, 1.0);
  let rtTurb = max(b.grid_shock_age_turb.w, 0.0);

  let dustOpacity = max(b.dust_bok_thick_emit.x, 0.0);
  let bokDensity = max(b.dust_bok_thick_emit.y, 0.0);
  let shellThickness = clamp(b.dust_bok_thick_emit.z, 0.3, 2.5);
  let emissionGain = max(b.dust_bok_thick_emit.w, 0.0);

  let bipolarPower = clamp(b.morph_adv.x, 0.0, 2.5);
  let adv = b.morph_adv.w;

  let qBaseScale = 0.24 / max(rShock / 3.0, 0.5);
  let dustAgeScale = dustOpacity * (0.70 + 0.45 * shockAgeNorm);
  let gasExtScale = 0.055 * emissionGain;
  let invShellThick = 1.0 / max(shellThickness, 0.3);
  let wBreakout = 1.0 - smoothstep(0.06, 0.32, shockAgeNorm);
  let wYoung = smoothstep(0.08, 0.34, shockAgeNorm) * (1.0 - smoothstep(0.62, 0.80, shockAgeNorm));
  let dustSurvive = 1.0 - 0.96 * wBreakout;

  let p = pNorm * rShock;
  let r = uVoxel * rShock;
  let rHat = select(vec3f(0.0, 1.0, 0.0), pNorm / max(uVoxel, 1e-5), uVoxel > 1e-5);
  let dipoleAsym = 0.08 * (rHat.x * rHat.y - 0.55 * rHat.z);

  // Direction-invariant polar stretch along the radial ray rHat
  let cosLat = abs(dot(rHat, JET_AXIS));
  let sinLat2 = max(1.0 - cosLat * cosLat, 0.0);
  let polarStretch = max(
    1.0 + bipolarPower * (0.32 * cosLat * cosLat - 0.16 * sinLat2 * (0.35 + 0.65 * wYoung)),
    0.55
  );
  let invPolarStretch = 1.0 / polarStretch;

  let localSample = evalBakeExtinctionAndTemp(
    p, rHat, uVoxel, invPolarStretch, qBaseScale, adv, rtTurb,
    wBreakout, invShellThick, gasExtScale, dustAgeScale, dustSurvive, bokDensity, dipoleAsym, true
  );

  // Skip hollow inner cavity when shock breakout fireball is absent; adapt step count to active radial span
  let uStart = select(0.0, min(uVoxel, max(0.0, (0.36 - 0.17 * rtTurb) * polarStretch)), wBreakout <= 0.01);
  let rStart = uStart * rShock;
  let shadowSpan = max(min(r, 1.48 * rShock) - rStart, 0.0);
  var tauAcc : f32 = 0.0;
  if (shadowSpan > 0.02) {
    let nSteps = clamp(i32(ceil(shadowSpan / (0.11 * rShock))), 2, 12);
    let ds = shadowSpan / f32(nSteps);
    for (var step: i32 = 0; step < 12; step++) {
      if (step >= nSteps) {
        break;
      }
      let rTap = rStart + (f32(step) + 0.5) * ds;
      let uTap = rTap * invRShock;
      let pTap = rHat * rTap;
      let tap = evalBakeExtinctionAndTemp(
        pTap, rHat, uTap, invPolarStretch, qBaseScale, adv, rtTurb,
        wBreakout, invShellThick, gasExtScale, dustAgeScale, dustSurvive, bokDensity, dipoleAsym, false
      );
      tauAcc += tap.x * ds;
      if (tauAcc > 40.0) {
        break;
      }
    }
  }

  let tauShadow = min(tauAcc, 40.0);
  let shadowTrans = exp(-min(tauShadow, 30.0));

  textureStore(outRemnantLut, vec3i(gid), vec4f(localSample.x, localSample.y, tauShadow, shadowTrans));
}
