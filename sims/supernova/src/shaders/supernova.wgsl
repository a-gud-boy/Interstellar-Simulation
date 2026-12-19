struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  // Single oversized triangle covering NDC [-1, 1]^2 with uv in [0, 1]^2 (top-left origin)
  let x = f32((vid & 1u) << 2u) - 1.0;
  let y = f32((vid & 2u) << 1u) - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

struct SupernovaUniforms {
  resolution_time_frame : vec4<f32>,  // (width, height, time, float(frameIndex))
  jitter_fov_palette    : vec4<f32>,  // (jitterX, jitterY, fovY, float(paletteMode))
  camPos_rShock         : vec4<f32>,  // (camX, camY, camZ, worldShockRadius)
  camRight_age          : vec4<f32>,  // (rightX, rightY, rightZ, shockAgeNorm)
  camUp_turb            : vec4<f32>,  // (upX, upY, upZ, rtTurbulence)
  camFwd_dust           : vec4<f32>,  // (fwdX, fwdY, fwdZ, dustOpacity)
  scatterParams         : vec4<f32>,  // (hgAnisotropy, starLuminosity, filamentContrast, cavityGlow)
  skyParams             : vec4<f32>,  // (skyIntensity, float(skyMode), skyRotX, skyRotY)
  qualityParams         : vec4<f32>,  // (float(quality), expansionSpeed, centralTempK, float(isProgressive))
  zoneParams            : vec4<f32>,  // (bokDensity, shellThickness, emissionGain, 0.0)
  morphParams           : vec4<f32>,  // (bipolarPower, jetPower, ringStrength, curtainWeight)
};

@group(0) @binding(0) var<uniform> u: SupernovaUniforms;
@group(0) @binding(1) var uVolumeNoise: texture_3d<f32>;
@group(0) @binding(2) var sVolume: sampler;
@group(0) @binding(3) var uSkyMap: texture_2d<f32>;
@group(0) @binding(4) var uProcSkyMap: texture_2d<f32>;
@group(0) @binding(5) var sSky: sampler;
@group(0) @binding(6) var uBlackbodyLut: texture_2d<f32>;
@group(0) @binding(7) var sLut: sampler;
@group(0) @binding(8) var uBlueNoise: texture_2d<f32>;

@group(1) @binding(0) var uRemnantLut: texture_3d<f32>;
@group(1) @binding(1) var sRemnantClamp: sampler;

struct CursorProbeData {
  metrics0   : vec4f, // (tau, tempK, shockVelKmS, density)
  metrics1   : vec4f, // (rMin, flux, ageYr, rShock)
  world_hit  : vec4f, // (pos.xyz, hitCode: 0=sky, 1=ejecta filaments, 2=pulsar core)
  probe_meta : vec4f, // (px, py, valid, frameIdx)
};

@group(2) @binding(0) var<uniform> uProbeReq             : vec4f;
@group(2) @binding(1) var<storage, read_write> uProbeOut : CursorProbeData;

const PI             : f32 = 3.14159265359;
const TAU            : f32 = 6.28318530718;
const INV_PI         : f32 = 0.31830988618;
const INV_TAU        : f32 = 0.15915494309;
const INV_4_PI       : f32 = 0.07957747155;
const T_MIN          : f32 = 800.0;
const T_MAX          : f32 = 40000.0;
const INV_LOG_T_SPAN : f32 = 1.0 / 3.91202300543;

// Tilted bipolar spin axis & orthonormal equatorial frame
const JET_AXIS : vec3f = vec3f(0.24495, 0.90837, -0.33875);
const EQ_U     : vec3f = vec3f(0.96954, -0.22949, 0.08558);
const EQ_V     : vec3f = vec3f(0.00000, -0.34946, -0.93695);

fn isBadFloat(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn sanitizeVec3Zero(v: vec3f) -> vec3f {
  return vec3f(
    select(v.x, 0.0, isBadFloat(v.x)),
    select(v.y, 0.0, isBadFloat(v.y)),
    select(v.z, 0.0, isBadFloat(v.z))
  );
}

// ============================================================================
// 1. CIE-1931 PLANCK BLACKBODY LUT & BACKGROUND SKY + MICRO-STARS
// ============================================================================

fn sampleBlackbody(tempK: f32) -> vec3f {
  let t = clamp(tempK, T_MIN, T_MAX);
  let uCoord = clamp(log(t / T_MIN) * INV_LOG_T_SPAN, 0.0, 1.0);
  return textureSampleLevel(uBlackbodyLut, sLut, vec2f(uCoord, 0.5), 0.0).rgb;
}

fn rotateSkyDir(d: vec3f, rot: vec2f) -> vec3f {
  let cy = cos(rot.x);
  let sy = sin(rot.x);
  let r1 = vec3f(cy * d.x + sy * d.z, d.y, -sy * d.x + cy * d.z);
  let cp = cos(rot.y);
  let sp = sin(rot.y);
  return vec3f(r1.x, cp * r1.y - sp * r1.z, sp * r1.y + cp * r1.z);
}

fn hash33f(pIn: vec3f) -> vec3f {
  var p = fract(pIn * vec3f(0.1031, 0.1030, 0.0973));
  p += vec3f(dot(p, p.yxz + vec3f(33.33)));
  return fract((p.xxy + p.yxx) * p.zyx);
}

fn evalMicroStarLayer(dir: vec3f, scale: f32, densityThresh: f32, boost: f32, pixelFw: f32) -> vec3f {
  let p = dir * scale;
  let cell = floor(p);
  let rnd = hash33f(cell);
  if (rnd.x < densityThresh) {
    return vec3f(0.0);
  }

  let starPos = cell + vec3f(0.22) + 0.56 * hash33f(cell + vec3f(19.17, 73.41, 41.83));
  let dist = length(p - starPos);

  let magU = clamp((rnd.x - densityThresh) / max(1.0 - densityThresh, 1e-4), 0.0, 1.0);
  let mag2 = magU * magU;
  let mag = mag2 * mag2 * sqrt(magU);

  let fw = clamp(pixelFw * scale, 0.018, 0.20);
  let starRad = mix(0.026, 0.082, mag) + fw * 0.40;
  let core = exp(-min((dist * dist) / max(starRad * starRad * 0.34, 1e-5), 40.0));
  if (core < 0.004) {
    return vec3f(0.0);
  }

  let ry = max(rnd.y, 0.0);
  let tEmit = mix(3200.0, 22000.0, ry * ry);
  let col = sampleBlackbody(tEmit);

  let energyComp = 1.0 / (1.0 + fw * 6.0);
  let lum = (0.10 + 3.2 * mag) * boost * energyComp;
  return col * (core * lum);
}

struct SkyGradData {
  dir   : vec3f,
  uv    : vec2f,
  dUVdx : vec2f,
  dUVdy : vec2f,
  dirFw : f32,
};

fn computeSkyGrad(rawDir: vec3f, skyRot: vec2f) -> SkyGradData {
  let dir = normalize(rotateSkyDir(rawDir, skyRot));

  let u1 = atan2(dir.z, dir.x) * INV_TAU + 0.5;
  let v = acos(clamp(dir.y, -1.0, 1.0)) * INV_PI;
  let uv1 = vec2f(u1, v);
  let uv2 = vec2f(fract(u1 + 0.5), v);

  let dx1 = dpdx(uv1);
  let dy1 = dpdy(uv1);
  let dx2 = dpdx(uv2);
  let dy2 = dpdy(uv2);

  var sg: SkyGradData;
  sg.dir = dir;
  sg.uv = vec2f(uv1.x, clamp(uv1.y, 0.005, 0.995));
  sg.dUVdx = clamp(vec2f(select(dx2.x, dx1.x, abs(dx1.x) < abs(dx2.x)), dx1.y), vec2f(-0.38), vec2f(0.38));
  sg.dUVdy = clamp(vec2f(select(dy2.x, dy1.x, abs(dy1.x) < abs(dy2.x)), dy1.y), vec2f(-0.38), vec2f(0.38));
  sg.dirFw = min(length(fwidth(dir)), 0.12);
  return sg;
}

fn sampleSkyBackground(sg: SkyGradData, skyIntensity: f32, skyMode: i32) -> vec3f {
  var mapSrgb : vec3f;
  if (skyMode == 2) {
    mapSrgb = textureSampleGrad(uProcSkyMap, sSky, sg.uv, sg.dUVdx, sg.dUVdy).rgb;
  } else {
    mapSrgb = textureSampleGrad(uSkyMap, sSky, sg.uv, sg.dUVdx, sg.dUVdy).rgb;
  }
  var skyLin = pow(max(mapSrgb, vec3f(0.0)), vec3f(2.2));

  let skyLuma = dot(skyLin, vec3f(0.2126, 0.7152, 0.0722));
  skyLin *= mix(0.32, 1.0, smoothstep(0.002, 0.042, skyLuma));

  let brightCores = max(skyLin - vec3f(0.28), vec3f(0.0));
  skyLin += brightCores * brightCores * 2.2;

  if (skyMode == 0 || skyMode == 2) {
    let starGain = select(1.05, 0.75, skyMode == 0);
    skyLin += evalMicroStarLayer(sg.dir, 95.0,  0.908, 0.95 * starGain, sg.dirFw)
            + evalMicroStarLayer(sg.dir, 195.0, 0.882, 0.42 * starGain, sg.dirFw);
  }

  return skyLin * max(skyIntensity, 0.0);
}

// ============================================================================
// 2. DUAL-LOBE HENYEY-GREENSTEIN & WRENNINGE MULTI-OCTAVE SCATTERING
// ============================================================================

struct WrenningeConsts {
  g1          : vec4f,
  g2          : vec4f,
  onePlusG1Sq : vec4f,
  onePlusG2Sq : vec4f,
  k1          : vec4f,
  k2          : vec4f,
};

fn makeWrenningeConsts(g: f32) -> WrenningeConsts {
  let gc = clamp(g, -0.95, 0.95);
  let aPow = vec4f(1.0, 0.55, 0.3025, 0.166375);
  let cPow = vec4f(1.0, 0.65, 0.4225, 0.274625);
  let g1 = clamp(gc * cPow, vec4f(-0.95), vec4f(0.95));
  let g2 = clamp(-0.35 * g1, vec4f(-0.55), vec4f(0.55));
  let g1Sq = g1 * g1;
  let g2Sq = g2 * g2;

  var wc: WrenningeConsts;
  wc.g1 = g1;
  wc.g2 = g2;
  wc.onePlusG1Sq = vec4f(1.0) + g1Sq;
  wc.onePlusG2Sq = vec4f(1.0) + g2Sq;
  wc.k1 = (vec4f(1.0) - g1Sq) * (INV_4_PI * 0.82) * aPow;
  wc.k2 = (vec4f(1.0) - g2Sq) * (INV_4_PI * 0.18) * aPow;
  return wc;
}

fn evalWrenningeMultiScatter(tauShadow: f32, cosTheta: f32, wc: WrenningeConsts) -> f32 {
  let tau = max(tauShadow, 0.0);
  let mu2 = 2.0 * clamp(cosTheta, -1.0, 1.0);
  let extAtten = exp(-min(vec4f(1.0, 0.48, 0.2304, 0.110592) * tau, vec4f(40.0)));
  let invS1 = inverseSqrt(max(wc.onePlusG1Sq - mu2 * wc.g1, vec4f(1e-4)));
  let invS2 = inverseSqrt(max(wc.onePlusG2Sq - mu2 * wc.g2, vec4f(1e-4)));
  let phase = wc.k1 * (invS1 * invS1 * invS1) + wc.k2 * (invS2 * invS2 * invS2);
  return dot(extAtten, phase);
}

// ============================================================================
// 3. 3-OCTAVE MULTI-SCALE SCULPTING, LIFECYCLE ZONES & SHADOW TAPS
// ============================================================================

struct SupernovaConsts {
  rShock         : f32,
  invRShock      : f32,
  qBaseScale     : f32,
  simTime        : f32,
  adv            : f32,
  rtTurb         : f32,
  dustAgeScale   : f32,
  pwnAgeScale    : f32,
  filPow         : f32,
  bokDensity     : f32,
  emissionGain   : f32,
  gasExtScale    : f32,
  invShellThick  : f32,
  bipolarPower   : f32,
  jetPower       : f32,
  ringStrength   : f32,
  curtainWeight  : f32,
  wBreakout      : f32,
  wYoung         : f32,
  wRemnant       : f32,
  wCurtain       : f32,
  expansionSpeed : f32,
  paletteMode    : i32,
  pwnColor       : vec3f,
  cOIII          : vec3f,
  cHa            : vec3f,
  cSII           : vec3f,
  cRim           : vec3f,
  cJet           : vec3f,
  cIrDust        : vec3f,
  ambientBounce  : vec3f,
};

fn gaussianBandInv(x: f32, center: f32, invWidth: f32) -> f32 {
  let u = (x - center) * invWidth;
  return exp(-min(u * u, 40.0));
}

struct VolSample {
  emission      : vec3f,
  scatterAlbedo : vec3f,
  sigmaScat     : f32,
  sigmaExt      : f32,
  sigmaDust     : f32,
};

fn evalVolumeSample(
  p: vec3f,
  u: f32,
  rHat: vec3f,
  pBase: vec3f,
  advShift: vec3f,
  dipoleAsym: f32,
  sc: SupernovaConsts
) -> VolSample {
  var vs: VolSample;
  vs.emission = vec3f(0.0);
  vs.scatterAlbedo = vec3f(0.0);
  vs.sigmaScat = 0.0;
  vs.sigmaExt = 0.0;
  vs.sigmaDust = 0.0;

  let zAx = dot(p, JET_AXIS);
  let pEq = p - JET_AXIS * zAx;
  let rhoEq = length(pEq);
  let zNorm = zAx * sc.invRShock;
  let absZNorm = abs(zNorm);
  let rhoNorm = rhoEq * sc.invRShock;
  let cosLat = clamp(absZNorm / max(u, 1e-5), 0.0, 1.0);
  let sinLat = sqrt(max(1.0 - cosLat * cosLat, 0.0));

  let polarStretch = 1.0 + sc.bipolarPower * (
    0.32 * cosLat * cosLat - 0.16 * sinLat * sinLat * (0.35 + 0.65 * sc.wYoung)
  );
  let uMorph = u / max(polarStretch, 0.55);

  let nearJet = (sc.jetPower > 0.02)
             && (absZNorm >= 0.08 && absZNorm <= 2.35)
             && (rhoNorm <= 0.36 + 0.14 * absZNorm);
  let nearRing = (sc.ringStrength > 0.02)
              && (absZNorm <= 1.15)
              && (rhoNorm >= 0.62 && rhoNorm <= 1.48);

  // Conservative pre-Tap-1 empty-space gate (skips Tap 1 fetch outside shell/jet/ring)
  let maxAsym = max(1.0 + dipoleAsym + 0.07, 0.55);
  let nearShellApprox = (uMorph <= (1.44 + 0.165 * sc.rtTurb) * maxAsym);
  if (!nearJet && !nearRing && !nearShellApprox) {
    return vs;
  }

  // Tap 1: Macro domain warp & large-scale dipole asymmetry
  let qBase = pBase - advShift * 0.45;
  let n1 = textureSampleLevel(uVolumeNoise, sVolume, qBase, 0.0);

  let asym = 1.0 + dipoleAsym + 0.14 * (n1.r - 0.5);
  let uWarp = (uMorph / max(asym, 0.55))
            + (n1.r - 0.5) * (0.24 * sc.rtTurb)
            + (n1.g - 0.5) * (0.09 * sc.rtTurb);

  let nearShell = (uWarp <= 1.44);

  if (!nearJet && !nearRing && !nearShell) {
    return vs;
  }

  // Gate Tap 2/3 & filament sculpting against hollow cavity and active zones
  let fireballPhase = clamp(sc.wBreakout + 0.16 * sc.wYoung, 0.0, 1.0);
  let inFireball = (fireballPhase > 1e-3 && uMorph < 1.05);
  let pwnActive = (sc.wRemnant > 1e-3 && sc.pwnAgeScale > 1e-3 && u < 0.68);
  let remPhase = clamp(sc.wRemnant + 0.42 * sc.wYoung, 0.0, 1.0);
  let uShellMin = 0.68 - 0.46 / sc.invShellThick;
  let inRemnantShell = nearShell && (remPhase > 1e-3) && (uWarp >= uShellMin || (sc.wCurtain > 1e-3 && uMorph >= 0.45));
  let dustSurvive = 1.0 - 0.96 * sc.wBreakout;
  let inDustBand = nearShell && (sc.dustAgeScale > 1e-5) && (dustSurvive > 1e-4) && (uWarp > 0.74 && uWarp < 1.38);

  if (!inFireball && !nearJet && !nearRing && !pwnActive && !inRemnantShell && !inDustBand) {
    return vs;
  }

  // Tap 2: Bold, sweeping 3D tangled tendrils (macro-to-meso coherent loops, not fine confetti!)
  let qRadial = rHat * (1.75 + 0.90 * log(1.0 + 2.4 * u) - sc.adv * 0.95)
              + (n1.rgb - vec3f(0.5)) * (0.42 * sc.rtTurb);
  let qWeb = p * 0.54 + (n1.rgb - vec3f(0.5)) * (0.32 * sc.rtTurb) - rHat * (sc.adv * 0.75);
  let qRT = mix(qWeb, qRadial * 0.58, 0.35 * smoothstep(0.08, 0.38, u));
  let n2 = textureSampleLevel(uVolumeNoise, sVolume, qRT, 0.0);

  // Tap 3: Fine secondary braided strands & cellular knots
  let qMicro = p * 1.28 - rHat * (sc.adv * 1.15) + (n2.rgb - vec3f(0.5)) * 0.28;
  let n3 = textureSampleLevel(uVolumeNoise, sVolume, qMicro, 0.0);

  // Coherent sweeping zero-isosurface ribbons + Musgrave ridges + Worley web seams + fine braids
  // Only evaluate full filament sculpting when breakout ejecta or remnant shell needs it
  var isoMicro : f32 = 0.0;
  var filSharp : f32 = 0.0;
  if ((inFireball && sc.wBreakout > 1e-3) || inRemnantShell) {
    let dIso = (n2.r - 0.50) * 16.5;
    let isoRibbon  = exp(-min(dIso * dIso, 25.0));
    let dMicro = (n3.r - 0.50) * 12.5;
    isoMicro       = exp(-min(dMicro * dMicro, 25.0));
    let ridgeTend  = pow(smoothstep(0.48, 0.90, n2.g), 2.5) * smoothstep(0.30, 0.90, n3.g);
    let cellSeam   = pow(smoothstep(0.54, 0.90, 1.0 - n2.b), 2.5) * (0.38 + 0.62 * n3.a);
    let dBraid = (n3.g - 0.52) * 14.0;
    let fineBraids = exp(-min(dBraid * dBraid, 25.0)) * smoothstep(0.35, 0.85, n2.r);

    let filRaw = clamp(
      0.78 * isoRibbon * (0.45 + 0.55 * n3.a)
      + 0.95 * ridgeTend
      + 0.65 * cellSeam
      + 0.24 * isoMicro * n2.g
      + 0.16 * fineBraids,
      0.0,
      1.30
    );
    filSharp = pow(smoothstep(0.44, 0.92, filRaw), sc.filPow) * (0.50 + 0.90 * n3.a);
  }

  var totalEmit = vec3f(0.0);
  var gasDensity : f32 = 0.0;
  var fireballAbs : f32 = 0.0;

  // (A) Core-Collapse Fireball & Boiling Photosphere (Breakout + Early Young)
  if (inFireball) {
    let coreR = mix(0.56, 0.30, sc.wYoung);
    let nBoil = textureSampleLevel(uVolumeNoise, sVolume, p * 0.92 - rHat * (sc.adv * 1.6) + (n1.rgb - vec3f(0.5)) * 0.42, 0.0);
    let boilEdge = coreR
                 + 0.38 * (n1.r - 0.5)
                 + 0.28 * (nBoil.g - 0.5)
                 + 0.14 * (n3.g - 0.5);
    var fbMask = 1.0 - smoothstep(boilEdge - 0.18, boilEdge + 0.04, uMorph);

    let clumpGate = mix(1.0, smoothstep(0.42, 0.88, nBoil.r * 0.55 + n3.g * 0.45), sc.wYoung * 0.95);
    fbMask *= clumpGate;

    if (fbMask > 1e-4) {
      let convect = clamp((1.0 - nBoil.b) * 0.52 + nBoil.g * 0.32 + n3.a * 0.16, 0.0, 1.0);
      let hotFissure = smoothstep(0.36, 0.90, convect);
      let tempK = mix(2600.0, 22000.0, pow(hotFissure, 1.85)) * (1.0 - 0.22 * uMorph);
      let bbCol = sampleBlackbody(max(tempK, 2200.0));

      let fbRad = (0.06 + 3.4 * pow(hotFissure, 1.65)) * fbMask * fireballPhase;
      totalEmit += bbCol * fbRad;

      let coolCrust = smoothstep(0.58, 0.90, 1.0 - convect) * fbMask * fireballPhase;
      fireballAbs += (0.14 * fbMask * sc.wBreakout + 1.65 * coolCrust);
      gasDensity += 0.06 * fbMask * fireballPhase;
    }

    if (sc.wBreakout > 1e-3) {
      let ejectaZone = gaussianBandInv(uWarp, 0.86, 3.0) * sc.wBreakout;
      let tongue = filSharp * smoothstep(0.22, 0.84, nBoil.g * 0.6 + n3.g * 0.4);
      let ejectaCol = mix(
        mix(vec3f(1.0, 0.28, 0.04), vec3f(1.0, 0.78, 0.24), smoothstep(0.30, 0.75, n3.a)),
        vec3f(0.42, 0.84, 1.0),
        smoothstep(0.76, 0.96, n3.a)
      );
      totalEmit += ejectaCol * (ejectaZone * tongue * 3.8);

      let uvShock = gaussianBandInv(uWarp, 1.06, 34.0) * smoothstep(0.30, 0.88, n2.g * 0.6 + n3.a * 0.4) * sc.wBreakout;
      totalEmit += vec3f(0.26, 0.72, 1.0) * (uvShock * 1.15);
      gasDensity += 0.14 * ejectaZone * tongue + 0.04 * uvShock;
    }
  }

  // (B) Twin Relativistic Helical Bipolar Jets & Unclipped Mach Bow-Shock Caps
  if (nearJet && absZNorm <= 2.30) {
    let helPhase = absZNorm * 5.4 - sc.simTime * 2.5 * sc.expansionSpeed + select(PI, 0.0, zNorm >= 0.0);
    let jetCenterEq = (EQ_U * cos(helPhase) + EQ_V * sin(helPhase)) * (0.032 * sc.rShock * absZNorm);
    let rFromJet = length(pEq - jetCenterEq) * sc.invRShock;

    let jetWidth = 0.024 + 0.048 * pow(max(absZNorm, 1e-5), 1.15);
    let jetCore = exp(-min((rFromJet * rFromJet) / max(jetWidth * jetWidth * 0.20, 1e-5), 32.0));
    let jetSheath = exp(-min((rFromJet * rFromJet) / max(jetWidth * jetWidth * 1.05, 1e-5), 32.0));

    let axialGate = smoothstep(0.08, 0.22, absZNorm) * (1.0 - smoothstep(1.30, 1.88, absZNorm));
    let mhdBase = max(0.5 + 0.5 * sin(absZNorm * 14.0 - sc.simTime * 4.2 * sc.expansionSpeed + n2.r * 2.8), 1e-5);
    let mhdPulse = 0.38 + 0.62 * pow(mhdBase, 2.2);
    let jetStruct = smoothstep(0.24, 0.88, n2.g * 0.55 + n3.a * 0.45);

    let jetFade = mix(1.0, 0.72, sc.wRemnant * (1.0 - 0.55 * clamp(sc.pwnAgeScale, 0.0, 1.0)));
    let jPow = sc.jetPower * axialGate * jetFade;

    let spineCol = mix(sc.cJet, vec3f(0.90, 0.96, 1.0), 0.55);
    totalEmit += spineCol * (jetCore * mhdPulse * jPow * 2.85)
               + sc.cJet  * (jetSheath * jetStruct * jPow * 0.72);
    gasDensity += (jetCore + 0.30 * jetSheath) * jPow * 0.25;

    let bowPhase = clamp(sc.wBreakout + 0.65 * sc.wYoung, 0.0, 1.0);
    if (bowPhase > 0.02 && absZNorm > 1.05 && absZNorm < 1.95) {
      let bowZ = absZNorm - (1.42 - 0.42 * rhoNorm * rhoNorm * 10.0);
      let bowFade = 1.0 - smoothstep(0.12, 0.40, rhoNorm);
      let bowArc = exp(-min((bowZ * bowZ) / 0.010, 30.0)) * bowFade;
      let bowCol = mix(sc.cJet, vec3f(1.0, 0.72, 0.34), 0.40 * sc.wBreakout);
      totalEmit += bowCol * (bowArc * bowPhase * sc.jetPower * (0.20 + 1.45 * n2.g * n3.a));
    }
  }

  // (C) SN 1987A Clumpy Beaded Equatorial Circumstellar Ring & Polar Arcs
  if (nearRing) {
    let az = atan2(dot(pEq, EQ_V), dot(pEq, EQ_U));
    let ringWarp = (n1.r - 0.5) * 0.07 + (n2.g - 0.5) * 0.04;
    let dRho = rhoNorm - (1.12 + ringWarp);
    let dZ = zNorm - 0.04 * (n1.g - 0.5);
    let ringTube2 = dRho * dRho + dZ * dZ * 1.8;
    let eqRing = exp(-min(ringTube2 / 0.00095, 32.0));

    if (eqRing > 1e-4) {
      let clump = 0.20 + 0.85 * smoothstep(0.28, 0.86, n2.g * 0.6 + n3.a * 0.4);
      let pearlWave = max(0.5 + 0.5 * sin(az * 21.0 + n1.r * 2.4 - sc.simTime * 0.35 * sc.expansionSpeed), 1e-5);
      let pearls = pow(pearlWave, 4.5);
      let hotPearl = exp(-min(ringTube2 / 0.00038, 32.0)) * pearls;

      let ringCol = mix(sc.cHa, sc.cOIII, 0.35 * n2.r);
      let pearlCol = mix(vec3f(1.0, 0.82, 0.48), vec3f(0.90, 0.96, 1.0), 0.38 * pearls);
      let ringGain = mix(0.58, 1.10, sc.wYoung);
      totalEmit += (ringCol * (eqRing * clump * 0.85) + pearlCol * (hotPearl * 3.3))
                 * sc.ringStrength * ringGain;
      gasDensity += eqRing * clump * sc.ringStrength * 0.25;
    }

    if (sc.bipolarPower > 1.05 && sc.wYoung > 0.15 && absZNorm > 0.60) {
      let dZPol = absZNorm - 0.86;
      let dRPol = rhoNorm - 0.94;
      let polRing = exp(-min((dZPol * dZPol * 2.0 + dRPol * dRPol) / 0.0014, 32.0));
      let polClump = smoothstep(0.32, 0.88, n2.g * 0.65 + n3.a * 0.35);
      totalEmit += sc.cOIII * (polRing * polClump * sc.ringStrength * sc.wYoung * 0.52);
    }
  }

  // (D) Hollow Pulsar Wind Nebula (PWN) — Synchrotron Torus & Delicate Wisps
  if (pwnActive) {
    let pwnScale = sc.wRemnant * sc.pwnAgeScale;

    let torusRad = smoothstep(0.11, 0.18, rhoNorm) * (1.0 - smoothstep(0.38, 0.54, rhoNorm));
    let torusThin = exp(-min((zNorm * zNorm) / 0.00045, 30.0));
    let ripplePhase = rhoNorm * 28.0 - sc.simTime * 2.4 * sc.expansionSpeed + n2.r * 1.8;
    let wispWave = max(0.5 + 0.5 * sin(ripplePhase), 0.0);
    let wisp2 = wispWave * wispWave;
    let torusWisp = (wisp2 * wisp2 * wispWave) * (0.20 + 0.80 * smoothstep(0.28, 0.86, n2.g * 0.55 + n3.g * 0.45));
    let torusVal = torusRad * torusThin * (1.25 * torusWisp) * pwnScale;

    let cavityShell = smoothstep(0.20, 0.30, u) * (1.0 - smoothstep(0.42, 0.58, u));
    let fineWisp = pow(smoothstep(0.58, 0.95, n2.g * 0.60 + n3.a * 0.40), 2.8);
    let arcVal = cavityShell * fineWisp * pwnScale * 0.16;

    totalEmit += sc.pwnColor * (torusVal * 0.62 + arcVal * 0.22);
    gasDensity += (torusVal * 0.025 + arcVal * 0.01);
  }

  // (E) Remnant Filament Cage, Veil Shock Curtains & Forward X-Ray/Balmer Rim
  if (inRemnantShell) {
    let cageWeight = 1.0 - sc.wCurtain;
    let speciesMix = smoothstep(0.38, 0.66, n2.r);

    if (cageWeight > 1e-3) {
      let oiiiBand = gaussianBandInv(uWarp, 0.68, 7.8 * sc.invShellThick);
      let oiiiVal = oiiiBand * filSharp * (0.22 + 0.78 * speciesMix);

      let haBand = gaussianBandInv(uWarp, 0.92, 8.8 * sc.invShellThick);
      let haVal = haBand * filSharp * (1.0 - 0.62 * speciesMix) * (0.50 + 0.55 * n1.g);

      let siiBand = gaussianBandInv(uWarp, 1.03, 12.2 * sc.invShellThick);
      let siiVal = siiBand * filSharp * smoothstep(0.48, 0.90, n3.g * 0.68 + n2.g * 0.32);

      let cageEmit = (
        sc.cOIII * (oiiiVal * 0.78)
        + sc.cHa * (haVal   * 1.08)
        + sc.cSII * (siiVal * 0.98)
      ) * (cageWeight * remPhase);

      totalEmit += cageEmit;
      gasDensity += (0.18 * oiiiVal + 0.42 * haVal + 0.32 * siiVal) * cageWeight * remPhase;
    }

    if (sc.wCurtain > 1e-3) {
      let fold = (n1.r - 0.5) * 0.26 + (n2.r - 0.5) * 0.12;
      let c1 = gaussianBandInv(uMorph, 0.93 + fold, 52.0 * sc.invShellThick);
      let c2 = gaussianBandInv(uMorph, 1.00 + fold * 1.12, 58.0 * sc.invShellThick);
      let ribbon = pow(smoothstep(0.34, 0.88, n2.g * 0.55 + n3.g * 0.45), 1.65)
                 * (0.30 + 0.90 * isoMicro);

      let curtEmit = (
        sc.cOIII * (c1 * 1.45)
        + sc.cHa * (c2 * 1.60)
      ) * (ribbon * sc.wCurtain * remPhase);

      totalEmit += curtEmit;
      gasDensity += (c1 + c2) * ribbon * sc.wCurtain * remPhase * 0.20;
    }

    let rimThin = gaussianBandInv(uWarp, 1.13, 48.0 * sc.invShellThick);
    let rimDetail = smoothstep(0.34, 0.88, n2.g * 0.58 + n3.a * 0.42);
    let rimVal = rimThin * rimDetail * (0.35 + 0.65 * sc.wRemnant);
    totalEmit += sc.cRim * (rimVal * 0.44);
    gasDensity += rimVal * 0.06;
  }

  // (F) Sculpted Dark Bok Pillars & Photo-Evaporative Dust Rims (Zero Halo!)
  // Dust sublimates cleanly during Shock Breakout (wBreakout ~ 1).
  var sigmaDust : f32 = 0.0;
  if (inDustBand) {
    let dustBand = smoothstep(0.74, 0.96, uWarp) * (1.0 - smoothstep(1.16, 1.38, uWarp));
    if (dustBand > 1e-4) {
      let pillarField = (1.0 - n2.b) * 0.56 + n1.r * 0.44;
      let pillarMask = smoothstep(0.50, 0.82, pillarField) * smoothstep(0.32, 0.80, 1.0 - n3.b);
      let bokCore = smoothstep(0.56, 0.87, (1.0 - n2.b) * 0.66 + (1.0 - n1.b) * 0.34) * sc.bokDensity;
      sigmaDust = (1.02 * pillarMask + 3.25 * bokCore) * dustBand * sc.dustAgeScale * dustSurvive;
    }
  }

  totalEmit *= sc.emissionGain;
  gasDensity *= sc.emissionGain;

  let sigmaGasExt = 0.045 * gasDensity + fireballAbs;
  vs.emission = totalEmit;
  vs.sigmaScat = 0.03 * gasDensity * (1.0 - 0.85 * sc.wBreakout) + 0.26 * sigmaDust;
  vs.sigmaExt = sigmaGasExt + sigmaDust;
  vs.sigmaDust = sigmaDust;
  vs.scatterAlbedo = mix(
    vec3f(0.72, 0.84, 0.98),
    vec3f(0.96, 0.74, 0.54),
    clamp(sigmaDust / max(vs.sigmaExt, 1e-4), 0.0, 1.0)
  );
  return vs;
}

// ============================================================================
// 4. CENTRAL WHITE DWARF / PULSAR / BREAKOUT ENGINE (ORIGIN-SAFE)
// ============================================================================

fn evalCentralCore(
  camPos: vec3f,
  tStar: f32,
  starLuminosity: f32,
  starCol: vec3f,
  wBreakout: f32,
  wRemnant: f32
) -> vec3f {
  if (starLuminosity <= 1e-4 || tStar <= -0.15) {
    return vec3f(0.0);
  }

  let tFwd = max(tStar, 0.0);
  let fwdFade = smoothstep(-0.14, 0.18, tStar);
  let d2 = max(dot(camPos, camPos) - tStar * tStar, 0.0);

  let coreScale = mix(0.0014, 0.00040, wRemnant) + mix(0.00032, 0.00009, wRemnant) * tFwd * tFwd;
  let haloScale = mix(0.045, 0.0085, wRemnant) + mix(0.0038, 0.0008, wRemnant) * tFwd * tFwd;
  let coreDisk = exp(-min(d2 / coreScale, 40.0));
  let corona = exp(-min(d2 / haloScale, 40.0));
  let distAtten = 1.0 / (1.0 + mix(0.035, 0.075, wRemnant) * tFwd * tFwd);

  let coronaCol = mix(starCol, vec3f(0.45, 0.80, 1.00), 0.45);
  let coreGain = mix(3.6, 5.2, wBreakout);
  let haloGain = mix(0.22, 0.65, wBreakout);
  return (starCol * (coreGain * coreDisk) + coronaCol * (haloGain * corona))
       * starLuminosity * fwdFade * distAtten;
}

// ============================================================================
// 5. MAIN ANALYTIC-SPHERE MULTI-SCATTERING VOLUMETRIC RAY-MARCHER
// ============================================================================

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let res = max(u.resolution_time_frame.xy, vec2f(1.0));
  let pixelCoord = in.pos.xy + vec2f(u.jitter_fov_palette.x, -u.jitter_fov_palette.y);
  let ndc = vec2f(
    (pixelCoord.x / res.x) * 2.0 - 1.0,
    1.0 - (pixelCoord.y / res.y) * 2.0
  );

  let aspect = res.x / res.y;
  let tanHalfFov = tan(clamp(u.jitter_fov_palette.z, 0.1, 2.8) * 0.5);
  let localRay = normalize(vec3f(ndc.x * aspect * tanHalfFov, ndc.y * tanHalfFov, 1.0));

  let camBasis = mat3x3f(
    u.camRight_age.xyz,
    u.camUp_turb.xyz,
    u.camFwd_dust.xyz
  );
  let rayDir = normalize(camBasis * localRay);

  let simTime = u.resolution_time_frame.z;
  let frameIndex = i32(round(u.resolution_time_frame.w));
  let paletteMode = clamp(i32(round(u.jitter_fov_palette.w)), 0, 2);

  let camPos = u.camPos_rShock.xyz;
  let rShock = max(u.camPos_rShock.w, 0.5);
  let shockAgeNorm = clamp(u.camRight_age.w, 0.0, 1.0);
  let rtTurbulence = max(u.camUp_turb.w, 0.0);
  let dustOpacity = max(u.camFwd_dust.w, 0.0);

  let hgAnisotropy = clamp(u.scatterParams.x, -0.95, 0.95);
  let starLuminosity = max(u.scatterParams.y, 0.0);
  let filamentContrast = max(u.scatterParams.z, 0.1);
  let cavityGlow = max(u.scatterParams.w, 0.0);

  let skyIntensity = max(u.skyParams.x, 0.0);
  let skyMode = i32(round(u.skyParams.y));
  let skyRot = u.skyParams.zw;

  let quality = i32(round(u.qualityParams.x));
  let expansionSpeed = max(u.qualityParams.y, 0.0);
  let centralTempK = clamp(u.qualityParams.z, T_MIN, 400000.0);
  let isProgressive = u.qualityParams.w > 0.5;

  let bokDensity = max(u.zoneParams.x, 0.0);
  let shellThickness = clamp(u.zoneParams.y, 0.3, 2.5);
  let emissionGain = max(u.zoneParams.z, 0.0);

  let bipolarPower = clamp(u.morphParams.x, 0.0, 2.5);
  let jetPower = clamp(u.morphParams.y, 0.0, 2.5);
  let ringStrength = clamp(u.morphParams.z, 0.0, 2.5);
  let curtainWeight = clamp(u.morphParams.w, 0.0, 1.0);

  // Compute sky UV gradients in uniform control flow; defer sampling & micro-stars until transmittance > 0.005
  let skyGrad = computeSkyGrad(rayDir, skyRot);
  let wrenConsts = makeWrenningeConsts(hgAnisotropy);

  let bnCoord = vec2i(in.pos.xy) & vec2i(127);
  let bnRaw = textureLoad(uBlueNoise, bnCoord, 0);
  let fIdx = f32(frameIndex & 1023);
  let bn = fract(bnRaw + fIdx * vec4f(0.75487766, 0.56984029, 0.43015971, 0.61803399));

  let centralStarCol = sampleBlackbody(centralTempK);
  let starLightTint = mix(centralStarCol, vec3f(0.68, 0.90, 1.00), 0.25);

  var sc: SupernovaConsts;
  sc.rShock = rShock;
  sc.invRShock = 1.0 / rShock;
  sc.qBaseScale = 0.24 / max(rShock / 3.0, 0.5);
  sc.simTime = simTime;
  sc.expansionSpeed = expansionSpeed;
  sc.adv = simTime * expansionSpeed * 0.028;
  sc.rtTurb = rtTurbulence;
  sc.dustAgeScale = dustOpacity * (0.70 + 0.45 * shockAgeNorm);
  sc.pwnAgeScale = cavityGlow * (1.15 - 0.30 * shockAgeNorm);
  sc.filPow = mix(1.55, 3.05, clamp((filamentContrast - 0.6) / 1.2, 0.0, 1.0));
  sc.bokDensity = bokDensity;
  sc.emissionGain = emissionGain;
  sc.gasExtScale = 0.055 * emissionGain;
  sc.invShellThick = 1.0 / max(shellThickness, 0.3);
  sc.bipolarPower = bipolarPower;
  sc.jetPower = jetPower;
  sc.ringStrength = ringStrength;
  sc.curtainWeight = curtainWeight;
  sc.paletteMode = paletteMode;

  sc.wBreakout = 1.0 - smoothstep(0.06, 0.32, shockAgeNorm);
  sc.wYoung    = smoothstep(0.08, 0.34, shockAgeNorm) * (1.0 - smoothstep(0.62, 0.80, shockAgeNorm));
  sc.wRemnant  = smoothstep(0.58, 0.78, shockAgeNorm);
  sc.wCurtain  = clamp(curtainWeight + 0.55 * smoothstep(0.91, 0.99, shockAgeNorm), 0.0, 1.0);

  if (paletteMode == 0) {
    sc.cSII     = vec3f(1.00, 0.54, 0.05);
    sc.cHa      = vec3f(0.14, 0.88, 0.36);
    sc.cOIII    = vec3f(0.04, 0.62, 1.00);
    sc.cRim     = vec3f(0.12, 0.48, 1.00);
    sc.pwnColor = vec3f(0.20, 0.70, 1.00);
    sc.cJet     = vec3f(0.30, 0.76, 1.00);
    sc.cIrDust  = vec3f(1.00, 0.50, 0.10);
    sc.ambientBounce = vec3f(0.012, 0.018, 0.024) * emissionGain;
  } else if (paletteMode == 2) {
    sc.cHa      = vec3f(1.00, 0.12, 0.38);
    sc.cOIII    = vec3f(0.05, 0.88, 0.96);
    sc.cSII     = vec3f(1.00, 0.48, 0.06);
    sc.cRim     = vec3f(0.42, 0.30, 1.00);
    sc.pwnColor = vec3f(0.24, 0.34, 1.00);
    sc.cJet     = vec3f(0.32, 0.46, 1.00);
    sc.cIrDust  = vec3f(1.00, 0.44, 0.08);
    sc.ambientBounce = vec3f(0.018, 0.010, 0.024) * emissionGain;
  } else {
    sc.cHa      = vec3f(1.00, 0.08, 0.16);
    sc.cOIII    = vec3f(0.03, 0.86, 0.82);
    sc.cSII     = vec3f(1.00, 0.42, 0.04);
    sc.cRim     = vec3f(0.22, 0.56, 1.00);
    sc.pwnColor = vec3f(0.22, 0.68, 1.00);
    sc.cJet     = vec3f(0.36, 0.72, 1.00);
    sc.cIrDust  = vec3f(1.00, 0.48, 0.14);
    sc.ambientBounce = vec3f(0.014, 0.012, 0.018) * emissionGain;
  }

  // Dual-primitive tight clipping: shell sphere + oriented jet cylinder (eliminates ~80% empty bounding space)
  let rShellBound = rShock * min(1.72, max(1.44, 1.28 * (1.0 + 0.28 * bipolarPower) + 0.10 * rtTurbulence));
  let bSphere = dot(camPos, rayDir);
  let tStar = -bSphere;
  let cSphere = dot(camPos, camPos) - rShellBound * rShellBound;
  let discSph = bSphere * bSphere - cSphere;

  var hitAny = false;
  var tNear : f32 = 1e9;
  var tFar : f32 = 0.0;
  if (discSph > 0.0) {
    let sqrtDisc = sqrt(discSph);
    let sn = max(0.0, tStar - sqrtDisc);
    let sf = tStar + sqrtDisc;
    if (sf > sn) {
      hitAny = true;
      tNear = sn;
      tFar = sf;
    }
  }

  if (jetPower > 0.02) {
    let rJetCyl = 0.60 * rShock;
    let jetHalfLen = 2.35 * rShock;
    let z0 = dot(camPos, JET_AXIS);
    let dz = dot(rayDir, JET_AXIS);
    let cPerp = camPos - JET_AXIS * z0;
    let dPerp = rayDir - JET_AXIS * dz;
    let aCyl = dot(dPerp, dPerp);
    let bCyl = dot(cPerp, dPerp);
    let cCyl = dot(cPerp, cPerp) - rJetCyl * rJetCyl;

    var jNear : f32 = 0.0;
    var jFar : f32 = 1e9;
    var cylValid = false;
    if (aCyl > 1e-6) {
      let discCyl = bCyl * bCyl - aCyl * cCyl;
      if (discCyl > 0.0) {
        let sCyl = sqrt(discCyl);
        jNear = max(0.0, (-bCyl - sCyl) / aCyl);
        jFar = (-bCyl + sCyl) / aCyl;
        cylValid = (jFar > jNear);
      }
    } else if (cCyl <= 0.0) {
      cylValid = true;
    }

    if (cylValid) {
      if (abs(dz) > 1e-6) {
        let tz1 = (-jetHalfLen - z0) / dz;
        let tz2 = (jetHalfLen - z0) / dz;
        jNear = max(jNear, min(tz1, tz2));
        jFar = min(jFar, max(tz1, tz2));
      } else if (abs(z0) > jetHalfLen) {
        cylValid = false;
      }
      if (cylValid && jFar > jNear) {
        if (hitAny) {
          tNear = min(tNear, jNear);
          tFar = max(tFar, jFar);
        } else {
          hitAny = true;
          tNear = jNear;
          tFar = jFar;
        }
      }
    }
  }

  var radiance = vec3f(0.0);
  var transmittance : f32 = 1.0;
  var probeWeight : f32 = 0.0;
  var probePosSum = vec3f(0.0);
  var probeTau : f32 = 0.0;
  var probePeakDens : f32 = 0.0;
  var probeTempSum : f32 = 0.0;
  var probeCoreTrans : f32 = 1.0;

  if (hitAny && tFar > tNear) {
    var nSteps : i32 = select(108, 140, isProgressive);
    if (quality <= 0) {
      nSteps = select(72, 96, isProgressive);
    } else if (quality >= 2) {
      nSteps = select(144, 176, isProgressive);
    }

    let marchSpan = tFar - tNear;
    let ds = marchSpan / f32(nSteps);
    var starTransmittance : f32 = 1.0;
    var tCur : f32 = tNear;

    for (var step: i32 = 0; step < 220; step++) {
      if (tCur >= tFar - 1e-5) { break; }

      let rCur = length(camPos + rayDir * tCur);
      let uCur = rCur * sc.invRShock;
      let inShellBand = (uCur >= 0.65 && uCur <= 1.38);
      let dsStep = min(ds * select(1.45, 0.52, inShellBand), tFar - tCur);

      let t = tCur + bn.x * dsStep;
      let p = camPos + rayDir * t;

      let r2 = dot(p, p);
      let r = sqrt(r2);
      let u = r * sc.invRShock;

      let prevTrans = transmittance;
      {
        let rHat = select(vec3f(0.0, 1.0, 0.0), p / max(r, 1e-5), r > 1e-5);
        let pBase = p * sc.qBaseScale;
        let advShift = rHat * sc.adv;
        let dipoleAsym = 0.08 * (rHat.x * rHat.y - 0.55 * rHat.z);

        let vs = evalVolumeSample(p, u, rHat, pBase, advShift, dipoleAsym, sc);
        var stepSource = vs.emission;

        if (vs.sigmaScat > 1e-4) {
          var directScatter = vec3f(0.0);
          var rimLight : f32 = 0.0;
          if (starLuminosity > 1e-3) {
            let pNorm = p * sc.invRShock;
            let pLut = select(pNorm, pNorm * (1.48 / max(u, 1e-5)), u > 1.48);
            let lutUvw = clamp(pLut * (0.5 / 1.50) + vec3f(0.5), vec3f(0.005), vec3f(0.995));
            let lutSample = textureSampleLevel(uRemnantLut, sRemnantClamp, lutUvw, 0.0);
            let shadowGate = smoothstep(0.08, 0.20, r) * smoothstep(0.24, 0.38, u);
            let tauShadow = max(lutSample.b, 0.0) * shadowGate;
            let shadowTrans = mix(1.0, clamp(lutSample.a, 0.0, 1.0), shadowGate);

            let cosTheta = dot(rHat, -rayDir);
            let wrenninge = evalWrenningeMultiScatter(tauShadow, cosTheta, wrenConsts);
            let invDist2 = 1.0 / (r2 + 0.25);
            directScatter = starLightTint * (starLuminosity * 6.5 * invDist2 * wrenninge);

            if (vs.sigmaDust > 0.05) {
              let thermalRim = mix(0.85, 1.25, clamp(lutSample.g, 0.0, 1.0));
              rimLight = pow(shadowTrans, 1.35)
                       * smoothstep(0.10, 0.88, vs.sigmaDust)
                       * starLuminosity * invDist2 * 3.8 * thermalRim;
            }
          }

          stepSource += vs.sigmaScat * vs.scatterAlbedo * (directScatter + sc.ambientBounce);
          if (rimLight > 1e-4) {
            let irBoost = select(0.72, 1.50, paletteMode == 2);
            stepSource += sc.cIrDust * (rimLight * irBoost);
          }
        }

        let sigmaT = max(vs.sigmaExt, 0.0);
        if (sigmaT > 1e-4 || dot(stepSource, stepSource) > 1e-10) {
          let tau = min(sigmaT * dsStep, 40.0);
          let stepT = exp(-tau);
          var stepRad : vec3f;
          if (sigmaT > 1e-4) {
            stepRad = stepSource * ((1.0 - stepT) / max(sigmaT, 1e-5));
          } else {
            stepRad = stepSource * dsStep;
          }
          radiance += transmittance * stepRad;
          transmittance *= stepT;
          probeTau += tau;
          probePeakDens = max(probePeakDens, sigmaT);
          let wP = transmittance * (1.0 - stepT + dot(stepRad, vec3f(0.1)));
          probeWeight += wP;
          probePosSum += p * wP;
          probeTempSum += centralTempK * clamp(1.0 - 0.6 * u, 0.08, 1.0) * wP;
        }
      }

      let tNext = tCur + dsStep;
      if (tStar > tNear) {
        if (tNext <= tStar) {
          starTransmittance = transmittance;
        } else if (tCur < tStar) {
          let frac = clamp((tStar - tCur) / max(dsStep, 1e-5), 0.0, 1.0);
          starTransmittance = mix(prevTrans, transmittance, frac);
        }
      }
      tCur = tNext;

      if (transmittance < 0.005) {
        break;
      }
    }

    probeCoreTrans = starTransmittance;
    radiance += starTransmittance * evalCentralCore(
      camPos, tStar, starLuminosity, centralStarCol, sc.wBreakout, sc.wRemnant
    );
  } else {
    radiance += evalCentralCore(
      camPos, tStar, starLuminosity, centralStarCol, sc.wBreakout, sc.wRemnant
    );
  }

  if (transmittance > 0.005) {
    radiance += transmittance * sampleSkyBackground(skyGrad, skyIntensity, skyMode);
  }

  if (uProbeReq.z > 0.5 &&
      abs(floor(in.pos.x) - uProbeReq.x) < 0.5 &&
      abs(floor(in.pos.y) - uProbeReq.y) < 0.5) {
    let coreHit = (tStar > 0.0) && (length(camPos + rayDir * tStar) < 0.25 * rShock) && (probeCoreTrans > 0.25);
    let hitCode = select(select(0.0, 1.0, probeTau > 0.012), 2.0, coreHit);
    let avgPos = select(camPos + rayDir * max(tStar, rShock), probePosSum / max(probeWeight, 1e-5), probeWeight > 1e-4);
    let rMin = select(length(cross(camPos, rayDir)), length(avgPos), probeWeight > 1e-4);
    let avgTemp = select(select(0.0, probeTempSum / max(probeWeight, 1e-5), probeWeight > 1e-4), centralTempK, coreHit);
    let flux = dot(radiance, vec3f(0.2126, 0.7152, 0.0722));
    let shockKmS = select(4200.0 * expansionSpeed / max(0.35 + shockAgeNorm, 0.35), u.zoneParams.w, u.zoneParams.w > 0.5);
    let ageYr = 0.0005 * exp(clamp(shockAgeNorm, 0.0, 1.0) * 17.399029);
    uProbeOut.metrics0 = vec4f(probeTau, avgTemp, shockKmS, probePeakDens);
    uProbeOut.metrics1 = vec4f(rMin, flux, ageYr, rShock);
    uProbeOut.world_hit = vec4f(avgPos, hitCode);
    uProbeOut.probe_meta = vec4f(floor(in.pos.x), floor(in.pos.y), 1.0, uProbeReq.w);
  }

  radiance = clamp(sanitizeVec3Zero(radiance), vec3f(0.0), vec3f(28.0));
  return vec4f(radiance, 1.0);
}
