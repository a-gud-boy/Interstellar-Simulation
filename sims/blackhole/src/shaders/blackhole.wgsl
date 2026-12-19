struct BlackholeUniforms {
  resolution_time_frame : vec4f, // x=res.x, y=res.y, z=time, w=f32(frameIndex)
  jitter_fov_spin       : vec4f, // x=jitterX, y=jitterY, z=fovY, w=spin
  camPos_relMode        : vec4f, // xyz=camPos, w=relativisticMode
  camRight_lensing      : vec4f, // xyz=camBasis[0], w=lensingStrength
  camUp_diskTemp        : vec4f, // xyz=camBasis[1], w=diskTemp
  camForward_diskDens   : vec4f, // xyz=camBasis[2], w=diskDensity
  diskParams            : vec4f, // x=diskThickness, y=diskOuterRadius, z=turbulence, w=orbitSpeed
  jet_skyParams         : vec4f, // x=jetIntensity, y=skyIntensity, z=skyRotation.x, w=skyRotation.y
  modes_pad             : vec4i, // x=frameIndex, y=skyMode, z=quality, w=polarizationMode (0=Off,1=Ticks,2=Stokes+Ticks)
  zamoE0                : vec4f, // CPU-precomputed ZAMO timelike basis vector e0
  zamoE1                : vec4f, // CPU-precomputed ZAMO right basis vector e1
  zamoE2                : vec4f, // CPU-precomputed ZAMO up basis vector e2
  zamoE3                : vec4f, // CPU-precomputed ZAMO forward basis vector e3
  camKS_l_2H            : vec4f, // xyz=fCam.l, w=2.0*fCam.H
  kerrConsts            : vec4f, // x=rPlus, y=rIsco, z=rOuter, w=tanHalfFov
  rayConsts             : vec4f, // x=escapeR, y=captureR, z=maxDiskSlabY, w=rPeak
  flowConsts            : vec4f, // x=flowBlend, y=dt0, z=dt1, w=globalRot
  optConsts             : vec4f, // x=rPeakComp, y=extPeakComp, z=cos(skyRot.x), w=sin(skyRot.x)
  skyTrig               : vec4f, // x=cos(skyRot.y), y=sin(skyRot.y), zw=0
};

@group(0) @binding(0) var<uniform> u: BlackholeUniforms;
@group(0) @binding(1) var uVolumeNoise: texture_3d<f32>;
@group(0) @binding(2) var sVolume: sampler;
@group(0) @binding(3) var uSkyMap: texture_2d<f32>;
@group(0) @binding(4) var uProcSkyMap: texture_2d<f32>;
@group(0) @binding(5) var sSky: sampler;
@group(0) @binding(6) var uBlackbodyLut: texture_2d<f32>;
@group(0) @binding(7) var sLut: sampler;
@group(0) @binding(8) var uBlueNoise: texture_2d<f32>;

struct CursorProbeData {
  metrics0  : vec4f, // x=redshift g, y=impact b (M), z=plasma T_local (K), w=optical depth tau
  metrics1  : vec4f, // x=r_min (M), y=deflection (deg), z=observed T_obs (K), w=r_hit (M)
  world_hit  : vec4f, // xyz=world hit pos, w=hitCode (0=sky, 1=disk, 2=horizon, 3=jet)
  probe_meta : vec4f, // x=pixelX, y=pixelY, z=valid, w=frameIndex
};

@group(1) @binding(0) var<uniform> uProbeReq: vec4f;
@group(1) @binding(1) var<storage, read_write> uProbeOut: CursorProbeData;

@group(2) @binding(0) var uSceneOut: texture_storage_2d<rgba16float, write>;
@group(2) @binding(1) var<storage, read> uTileWorklist: array<u32>;
@group(2) @binding(2) var uMriDiskVol: texture_3d<f32>;
@group(2) @binding(3) var sMriDisk: sampler;

var<workgroup> sQuadDir : array<vec4f, 64>; // xyz = rotSkyDir, w = escFlag
var<workgroup> sQuadUv  : array<vec2f, 64>; // xy = equirectUv(rotSkyDir)
var<workgroup> sQuadCap : array<f32, 64>;   // 1.0 if captured by event horizon, 0.0 otherwise
// Single-thread cursor probe accumulators in shared memory (frees 13 VGPRs across all 64 threads)
var<workgroup> sProbeAcc0    : vec4f; // x=tau, y=diskWeight, z=diskG, w=diskTLocal
var<workgroup> sProbeAcc1    : vec4f; // x=diskTObs, y=diskR, z=jetWeight, w=impactB
var<workgroup> sProbeDiskPos : vec3f;
var<workgroup> sProbeJetPos  : vec3f;

const PI       : f32 = 3.14159265359;
const TAU      : f32 = 6.28318530718;
const INV_PI   : f32 = 0.31830988618;
const INV_TAU  : f32 = 0.15915494309;
const T_MIN    : f32 = 800.0;
const T_MAX    : f32 = 40000.0;
const INV_LOG_T_SPAN : f32 = 1.0 / 3.91202300543; // 1 / ln(40000 / 800)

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
// 1. EXACT 3D CARTESIAN OUTGOING KERR-SCHILD METRIC & HAMILTONIAN
// ============================================================================

struct KSFields {
  r  : f32,
  r2 : f32,
  D  : f32,
  H  : f32,
  R2 : f32,
  l  : vec3f,
};

fn evalKerrR(pos: vec3f, a2: f32) -> f32 {
  if (a2 < 1e-8) {
    return sqrt(max(dot(pos, pos), 1e-8));
  }
  let uVal = dot(pos, pos) - a2;
  let ay = 2.0 * pos.y;
  let disc = sqrt(max(uVal * uVal + a2 * ay * ay, 1e-12));
  return sqrt(max(0.5 * (uVal + disc), 1e-8));
}

fn evalKSFields(pos: vec3f, a: f32, a2: f32, lensing: f32) -> KSFields {
  var f: KSFields;
  if (a2 < 1e-8) {
    f.r2 = max(dot(pos, pos), 1e-8);
    let invR = inverseSqrt(f.r2);
    f.r  = f.r2 * invR;
    f.D  = f.r2 * f.r2;
    f.H  = lensing * invR;
    f.R2 = f.r2;
    f.l  = pos * invR;
    return f;
  }
  let uVal = dot(pos, pos) - a2;
  let y2 = pos.y * pos.y;
  let disc = sqrt(max(uVal * uVal + 4.0 * a2 * y2, 1e-12));
  f.r2 = max(0.5 * (uVal + disc), 1e-8);
  let invR = inverseSqrt(f.r2);
  f.r  = f.r2 * invR;
  f.D  = f.r2 * f.r2 + a2 * y2;
  let invD = 1.0 / max(f.D, 1e-10);
  f.H  = lensing * (f.r * f.r2) * invD;
  f.R2 = f.r2 + a2;
  let invR2 = 1.0 / max(f.R2, 1e-8);
  f.l = vec3f(
    (f.r * pos.x + a * pos.z) * invR2,
    pos.y * invR,
    (f.r * pos.z - a * pos.x) * invR2
  );
  return f;
}

struct GeodesicDeriv {
  dpos : vec3f,
  dp   : vec3f,
  r    : f32,
  H    : f32,
};

fn evalGeodesicRHS(pos: vec3f, p: vec3f, pt: f32, a: f32, a2: f32, lensing: f32) -> GeodesicDeriv {
  var outD: GeodesicDeriv;
  if (a2 < 1e-8) {
    let r2 = max(dot(pos, pos), 1e-8);
    let invR = inverseSqrt(r2);
    let r = r2 * invR;
    let H = lensing * invR;
    let l = pos * invR;
    let L = pt + dot(l, p);
    let twoHL = 2.0 * H * L;
    outD.dpos = p - twoHL * l;
    outD.r = r;
    outD.H = H;
    if (lensing <= 1e-6) {
      outD.dp = vec3f(0.0);
      return outD;
    }
    outD.dp = -(L * L * H * invR) * l + (twoHL * invR) * (p - dot(p, l) * l);
    return outD;
  }

  let y2 = pos.y * pos.y;
  let uVal = dot(pos, pos) - a2;
  let disc = sqrt(max(uVal * uVal + 4.0 * a2 * y2, 1e-12));
  let r2 = max(0.5 * (uVal + disc), 1e-8);
  let invR  = inverseSqrt(r2);
  let r     = r2 * invR;
  let r3    = r * r2;
  let D     = r2 * r2 + a2 * y2;
  let invD  = 1.0 / max(D, 1e-10);
  let H     = lensing * r3 * invD;
  let R2    = r2 + a2;
  let invR2 = 1.0 / max(R2, 1e-8);
  let l     = vec3f(
    (r * pos.x + a * pos.z) * invR2,
    pos.y * invR,
    (r * pos.z - a * pos.x) * invR2
  );

  let L = pt + dot(l, p);
  let twoHL = 2.0 * H * L;

  outD.dpos = p - twoHL * l;
  outD.r = r;
  outD.H = H;

  if (lensing <= 1e-6) {
    outD.dp = vec3f(0.0);
    return outD;
  }

  let gradR = vec3f(
    r3 * pos.x,
    r * R2 * pos.y,
    r3 * pos.z
  ) * invD;

  let hFac = lensing * r2 * invD * invD;
  let cR = 3.0 * a2 * y2 - r2 * r2;
  var gradH = (hFac * cR) * gradR;
  gradH.y -= hFac * (2.0 * r * a2 * pos.y);

  let S = (p.x * (pos.x - 2.0 * r * l.x) + p.z * (pos.z - 2.0 * r * l.z)) * invR2
        - p.y * l.y * invR;

  let w = vec3f(
    (r * p.x - a * p.z) * invR2,
    p.y * invR,
    (a * p.x + r * p.z) * invR2
  ) + S * gradR;

  outD.dp = (L * L) * gradH + twoHL * w;
  return outD;
}

// ============================================================================
// 2. CIE-1931 PLANCK BLACKBODY & COLOR UTILITIES
// ============================================================================

fn sampleBlackbody(tempK: f32) -> vec3f {
  let t = clamp(tempK, T_MIN, T_MAX);
  let uCoord = clamp(log(t / T_MIN) * INV_LOG_T_SPAN, 0.0, 1.0);
  return textureSampleLevel(uBlackbodyLut, sLut, vec2f(uCoord, 0.5), 0.0).rgb;
}

// ============================================================================
// 3. VOLUMETRIC ACCRETION DISK & RELATIVISTIC DOPPLER TRANSFER
// ============================================================================

fn diskScaleHeight(r: f32, rIsco: f32, invDiskSpan: f32) -> f32 {
  let rNorm = clamp((r - rIsco) * invDiskSpan, 0.0, 1.0);
  let sr = sqrt(rNorm);
  let powApprox = mix(sr, sr * sqrt(sr), 0.88);
  let baseH = 0.048 + 0.036 * r * (0.42 + 0.88 * powApprox);
  return baseH * max(u.diskParams.x, 0.15);
}

fn evalJetRadius(absY: f32, rPlus: f32) -> f32 {
  return 0.14 * rPlus + 0.088 * exp2(0.72 * log2(max(absY, 0.1)));
}

struct DiskEmitKinematics {
  g     : f32,
  uEmit : vec4f,
};

fn computeDiskKinematicsFromFields(
  pos: vec3f,
  f: KSFields,
  p: vec3f,
  pt: f32,
  r: f32,
  rIsco: f32,
  rPlus: f32,
  a: f32,
  a2: f32,
  lensing: f32
) -> DiskEmitKinematics {
  let rho2 = pos.x * pos.x + pos.z * pos.z;
  let invRho = inverseSqrt(max(rho2, 1e-6));

  var omegaZ : f32 = 0.0;
  if (a2 >= 1e-8) {
    omegaZ = (2.0 * f.H * a * f.R2) / max(f.R2 * f.R2 + 2.0 * f.H * a2 * rho2, 1e-8);
  }
  let vZamo = vec3f(omegaZ * pos.z, 0.0, -omegaZ * pos.x);

  var vEmit: vec3f;
  if (r >= rIsco) {
    let rm = max(r, 1.0);
    let omega = 1.0 / (rm * sqrt(rm) + a);
    vEmit = vec3f(omega * pos.z, 0.0, -omega * pos.x);
  } else {
    let plunge = clamp((rIsco - r) / max(rIsco - rPlus, 0.08), 0.0, 1.0);
    let rmIsco = max(rIsco, 1.0);
    let omegaIsco = 1.0 / (rmIsco * sqrt(rmIsco) + a);
    let ratio = rIsco / max(r, rPlus);
    let ratioPow = pow(ratio, 0.85);
    let omegaEff = mix(omegaIsco * ratioPow, omegaZ, plunge * plunge);
    let vRot = vec3f(omegaEff * pos.z, 0.0, -omegaEff * pos.x);
    let vRadMag = 0.62 * (plunge * mix(1.0, sqrt(plunge), 0.5)) * sqrt(max(lensing, 0.1));
    let radDir = vec3f(pos.x, 0.0, pos.z) * invRho;
    vEmit = vRot - vRadMag * radDir;
  }

  var lv = -1.0 + dot(f.l, vEmit);
  var ds2 = -1.0 + dot(vEmit, vEmit) + 2.0 * f.H * lv * lv;
  if (ds2 > -0.05) {
    let dv = vEmit - vZamo;
    let lvZ = -1.0 + dot(f.l, vZamo);
    let ds2Z = min(-1.0 + dot(vZamo, vZamo) + 2.0 * f.H * lvZ * lvZ, -0.02);
    let shrink = sqrt(clamp((-0.05 - ds2Z) / max(ds2 - ds2Z, 1e-4), 0.0, 1.0)) * 0.92;
    vEmit = vZamo + dv * shrink;
    lv = -1.0 + dot(f.l, vEmit);
    ds2 = min(-1.0 + dot(vEmit, vEmit) + 2.0 * f.H * lv * lv, -0.02);
  }

  let ut = inverseSqrt(max(-ds2, 0.02));
  let emitEnergy = ut * (pt + dot(p, vEmit));
  var outK: DiskEmitKinematics;
  outK.g = clamp(1.0 / max(emitEnergy, 0.08), 0.06, 3.6);
  outK.uEmit = vec4f(ut, ut * vEmit);
  return outK;
}

// ============================================================================
// 3B. EXACT KERR WALKER-PENROSE PARALLEL TRANSPORT (HORIZON-REGULAR KS FORM)
// ============================================================================
// Because the Delta^-1 Boyer-Lindquist transformation terms cancel identically
// in the Penrose-Walker bivector (A, B), kappa = kappa_1 + i*kappa_2 evaluates
// directly from Kerr-Schild contravariant 4-vectors (k^mu, f^mu) with zero
// horizon singularity and exact conservation all the way to the ZAMO screen.

fn ksVecToSpherical(pos: vec3f, v: vec4f, r: f32, r2: f32, R2: f32, invD: f32, invSinT: f32, invRho2: f32) -> vec4f {
  let dr = (r * r2 * (pos.x * v.y + pos.z * v.w) + r * R2 * pos.y * v.z) * invD;
  let dtheta = (pos.y * dr - r * v.z) * invSinT / max(r2, 1e-8);
  let dphi = (pos.z * v.y - pos.x * v.w) * invRho2;
  return vec4f(v.x, dr, dtheta, dphi);
}

fn evalWalkerPenroseKS(pos: vec3f, k4: vec4f, f4: vec4f, a: f32, a2: f32) -> vec2f {
  let y2 = pos.y * pos.y;
  var r2: f32;
  if (a2 < 1e-8) {
    r2 = max(dot(pos, pos), 1e-8);
  } else {
    let uVal = dot(pos, pos) - a2;
    let disc = sqrt(max(uVal * uVal + 4.0 * a2 * y2, 1e-12));
    r2 = max(0.5 * (uVal + disc), 1e-8);
  }
  let r = sqrt(r2);
  let R2 = r2 + a2;
  let invD = 1.0 / max(r2 * r2 + a2 * y2, 1e-10);
  let cosT = clamp(pos.y / max(r, 1e-5), -1.0, 1.0);
  let sin2T = max(1.0 - cosT * cosT, 1e-8);
  let sinT = sqrt(sin2T);
  let invSinT = 1.0 / sinT;
  let invRho2 = 1.0 / max(pos.x * pos.x + pos.z * pos.z, 1e-8);

  let ks = ksVecToSpherical(pos, k4, r, r2, R2, invD, invSinT, invRho2);
  let fs = ksVecToSpherical(pos, f4, r, r2, R2, invD, invSinT, invRho2);

  let bigA = (ks.x * fs.y - ks.y * fs.x) + a * sin2T * (ks.y * fs.w - ks.w * fs.y);
  let bigB = (R2 * (ks.w * fs.z - ks.z * fs.w) - a * (ks.x * fs.z - ks.z * fs.x)) * sinT;

  return vec2f(
    r * bigA - a * cosT * bigB,
    -r * bigB - a * cosT * bigA
  );
}

fn sampleDiskPrimaryNoise(
  r: f32,
  logR: f32,
  phiU: f32,
  yNorm: f32,
  a: f32
) -> vec4f {
  let orbitSpeed = u.diskParams.w;
  let rm = max(r, 1.0);
  let rmPow = sqrt(sqrt(rm));
  let omegaVis = orbitSpeed * 1.65 / (rm * rmPow + 0.45 * a);

  let blend     = u.flowConsts.x;
  let dt0       = u.flowConsts.y;
  let dt1       = u.flowConsts.z;
  let globalRot = u.flowConsts.w;
  let staticFlow = (abs(orbitSpeed) <= 1e-4);

  let spiralU0 = phiU - 2.35 * logR + (omegaVis * dt0 + globalRot) * INV_TAU;
  let radV0    = logR * 1.15 + dt0 * 0.012 * orbitSpeed;
  let zCoord   = yNorm * 0.28 + 0.5;

  let n0 = textureSampleLevel(uVolumeNoise, sVolume, vec3f(spiralU0, radV0, zCoord), 0.0);
  if (staticFlow) {
    return n0;
  }
  let spiralU1 = phiU - 2.35 * logR + (omegaVis * dt1 + globalRot) * INV_TAU;
  let radV1    = logR * 1.15 + dt1 * 0.012 * orbitSpeed;
  let n1 = textureSampleLevel(uVolumeNoise, sVolume, vec3f(spiralU1, radV1, zCoord), 0.0);
  return mix(n1, n0, blend);
}

fn blendDiskDetailNoise(
  primary: vec4f,
  logR: f32,
  phiU: f32,
  yNorm: f32
) -> vec4f {
  let globalRot = u.flowConsts.w;
  let mhdWarpU = (primary.r - 0.5) * 0.095 + (primary.b - 0.5) * 0.055;
  let mhdWarpV = (primary.r - 0.5) * 0.36  + (primary.g - 0.5) * 0.18;
  // Single continuous 3D detail lookup advected by globalRot + dual-phase primary MHD warp (zero pop, 50% fewer detail fetches)
  let fineU = 2.0 * phiU - 4.85 * logR + (globalRot * 2.1) * INV_TAU + mhdWarpU;
  let fineV = logR * 3.15 + mhdWarpV;
  let fineZ = yNorm * 0.55 + 0.25;
  let detail = textureSampleLevel(uVolumeNoise, sVolume, vec3f(fineU, fineV, fineZ), 0.0);

  return vec4f(
    mix(primary.r, detail.r, 0.42),
    mix(primary.g, detail.g, 0.58),
    mix(primary.b, detail.b, 0.45),
    mix(primary.a, detail.a, 0.72)
  );
}

struct DiskSample {
  emission   : vec3f,
  extinction : f32,
  tempLocal  : f32,
  tempObs    : f32,
  magField   : vec2f, // x=B_phi, y=B_r from sheared 3D MRI disk volume
};

fn evalDiskVolume(
  pos: vec3f,
  r: f32,
  H: f32,
  gColor: f32,
  beaming: f32,
  rIsco: f32,
  rOuter: f32,
  rPlus: f32,
  a: f32,
  camDistFade: f32,
  lowDetail: bool,
  log2RPeak: f32
) -> DiskSample {
  var outDisk: DiskSample;
  outDisk.emission = vec3f(0.0);
  outDisk.extinction = 0.0;
  outDisk.tempLocal = 0.0;
  outDisk.tempObs = 0.0;
  outDisk.magField = vec2f(0.85, 0.20);

  if (r <= rPlus * 1.03 || r >= rOuter * 1.07) {
    return outDisk;
  }

  let absY = abs(pos.y);
  if (absY > H * 2.25) {
    return outDisk;
  }

  let yNorm = pos.y / max(H, 1e-4);
  let absYNorm = abs(yNorm);
  let phi = atan2(pos.z, pos.x);
  let phiU = phi * INV_TAU;
  let log2R = log2(max(r, 0.6));
  let logR = log2R * 0.69314718056;
  let turb = clamp(u.diskParams.z, 0.0, 2.2);

  // Primary 3D plasma turbulence fetch (used for radial envelope early-out before detail/MRI fetches)
  var n = sampleDiskPrimaryNoise(r, logR, phiU, yNorm, a);

  let mainInner = smoothstep(rIsco * 0.90, rIsco * 1.16, r);
  let tendrilWarp = (n.x * 0.55 + n.y * 0.45 - 0.5) * 0.28 * clamp(turb, 0.3, 1.8);
  let rOuterEff = rOuter * (1.0 + tendrilWarp);
  let ob = max(1.0 - smoothstep(rOuterEff * 0.28, rOuterEff * 1.02, r), 0.0);
  let outerFade = ob * ob;
  let outerWisps = smoothstep(0.32, 0.85, n.y * 0.65 + n.w * 0.35);
  let outerEdgeSoft = (1.0 - smoothstep(rOuter * 0.72, rOuter * 1.07, r))
                    * mix(1.0, 0.35 + 0.95 * outerWisps, smoothstep(rOuter * 0.52, rOuter * 0.92, r));

  var plungeEnv = 0.0;
  if (mainInner < 0.999) {
    let plungeMask = (1.0 - mainInner) * smoothstep(rPlus * 1.04, rPlus * 1.32, r);
    let pf = clamp(n.y * 0.75 + n.w * 0.45, 0.0, 1.0);
    let plungeFilaments = pf * pf;
    plungeEnv = plungeMask * (0.14 + 0.38 * plungeFilaments);
  }

  let radialEnv = (mainInner * outerFade + plungeEnv) * outerEdgeSoft;
  if (radialEnv < 1e-4) {
    return outDisk;
  }

  // Skip fine 3D detail lookup in optically-occluded, outer-edge, or corona-sheath samples
  let skipDetail = lowDetail || absYNorm > 1.00 || radialEnv < 0.065 || r > rOuter * 0.76 || camDistFade < 0.45;
  if (!skipDetail) {
    n = blendDiskDetailNoise(n, logR, phiU, yNorm);
  }

  // Persistent compute-evolved 3D sheared MRI volume lookup (deferred past radial envelope early-out)
  let rMinSim = rPlus * 1.04;
  let rFrac = clamp((r - rMinSim) / max(rOuter - rMinSim, 1.0), 0.0, 1.0);
  let mriUvw = vec3f(sqrt(rFrac), clamp(yNorm * 0.5 + 0.5, 0.01, 0.99), fract(phiU));
  let mri = textureSampleLevel(uMriDiskVol, sMriDisk, mriUvw, 0.0);
  outDisk.magField = mri.ba;

  let warpY = (n.x - 0.5) * 0.28 * turb;
  let yShifted = abs(yNorm + warpY);
  let yShiftedSq = yShifted * yShifted;
  let vertCore   = exp(-yShiftedSq * 2.75);
  let vertMid    = vertCore * vertCore;
  let slabWindow = smoothstep(2.25, 1.60, absYNorm);
  let vertSheath = 0.22 * exp(-absYNorm * 1.65) * slabWindow;

  // Filtered concentric ring harmonics (2-3 trig ops via double-angle identity)
  let rWarp = logR + (n.x - 0.5) * 0.24 * turb + (n.z - 0.5) * 0.12 * turb;
  let s1 = sin(phi + logR * 3.5 + n.x * 2.6);
  let laneBroad = 0.5 + 0.5 * sin(rWarp * 18.5 + 0.72 * s1);
  let lbPow = laneBroad * sqrt(laneBroad);
  var laneFine = 0.5;
  var concentricLanes = 0.56 + 0.44 * laneBroad;
  if (!skipDetail) {
    let c2 = 1.0 - 2.0 * s1 * s1;
    laneFine = 0.5 + 0.5 * sin(rWarp * 48.0 - 0.60 * c2 + (n.z - 0.5) * 1.4);
    let microMod = clamp(n.w, 0.0, 1.0);
    concentricLanes = mix(
      concentricLanes,
      0.28 + 0.36 * lbPow + 0.36 * (laneFine * laneFine) + 0.18 * (microMod * microMod),
      0.76
    );
  }

  let nyc = clamp(n.y, 0.0, 1.0);
  let ridgeSharp = nyc * sqrt(nyc);
  let nwc = clamp(n.w, 0.0, 1.0);
  let microSharp = nwc * mix(1.0, sqrt(nwc), 0.76);
  let ht = clamp(ridgeSharp * 0.62 + microSharp * 0.52, 0.0, 1.0);
  let hotThread = ht * ht * sqrt(ht);
  let mriFilaments = mix(0.68, 0.18 + 1.15 * ridgeSharp + 0.62 * microSharp + 0.85 * hotThread, clamp(turb, 0.0, 1.65));
  let eddyBoost = mix(1.0, 0.64 + 0.82 * n.z, clamp(turb * 0.80, 0.0, 1.2));
  let mriShearGain = mix(1.0, clamp(mri.r, 0.28, 2.15), 0.42);
  let plasmaStructure = concentricLanes * mriFilaments * eddyBoost * mriShearGain;

  let riftSignal = n.x * 0.50 + n.y * 0.35 + n.z * 0.15;
  let riftMask = smoothstep(0.24, 0.74, riftSignal);
  let structureContrast = mix(1.0, mix(0.20, 1.48, riftMask), clamp(turb * 0.85, 0.0, 1.0));

  let diskDensity = u.camForward_diskDens.w;
  let localDensity = radialEnv * (vertCore * plasmaStructure * structureContrast * slabWindow + vertSheath * (0.38 + 0.62 * ridgeSharp))
                   * diskDensity * camDistFade;
  if (localDensity < 1e-5) {
    return outDisk;
  }

  let rel = clamp(u.camPos_relMode.w, 0.0, 1.0);
  let tempExp = mix(0.42, 0.55, rel);
  let tempRadial = exp2(-tempExp * max(log2R - log2RPeak, -0.94341647));
  let plungeCool = mix(0.76, 1.0, mainInner);
  let filamentHeat = clamp(ridgeSharp * 0.46 + microSharp * 0.24 + laneFine * 0.22 + hotThread * 0.42, 0.0, 1.0);
  let mriHeatGain = mix(1.0, clamp(mri.g, 0.72, 1.65), 0.28);
  let T_local = u.camUp_diskTemp.w * tempRadial * plungeCool * mix(0.72, 1.34, filamentHeat) * mriHeatGain;

  let T_obs = clamp(T_local * gColor, T_MIN, T_MAX);
  let bbColor = sampleBlackbody(T_obs);

  let tr = clamp(T_local / 4750.0, 0.15, 3.8);
  let thermalPower = tr * tr;
  let heightComp = exp2(-0.40 * log2(max(H * 3.0, 0.38)));
  let rPeakComp  = u.optConsts.x;

  let rimDist = (r - rIsco * 1.18) / max(rIsco * 0.38, 0.42);
  let innerHotRim = 1.0 + 0.95 * exp(-rimDist * rimDist) * mainInner;

  let emitStrength = localDensity * thermalPower * beaming * heightComp * rPeakComp * innerHotRim * 1.38;
  outDisk.emission = bbColor * emitStrength;

  let dustZone = smoothstep(rIsco * 1.45 + 1.8, rIsco * 3.0 + 3.2, r);
  var coolDustExt : f32 = 0.0;
  if (dustZone > 1e-4 && vertMid > 1e-4) {
    let dvRaw = smoothstep(0.32, 0.88, 1.0 - ridgeSharp * 0.72 + (n.x - 0.5) * 0.75);
    let dustVeins = dvRaw * mix(1.0, sqrt(dvRaw), 0.70);
    let dustLane  = 0.30 + 0.70 * (1.0 - lbPow);
    coolDustExt = radialEnv * vertMid * dustZone * (0.42 + 1.85 * dustVeins * dustLane);
  }
  let plasmaSelfExt = radialEnv * vertCore * (0.15 + 0.22 * n.x);

  let extPeakComp = u.optConsts.y;
  outDisk.extinction = (coolDustExt * 1.45 + plasmaSelfExt * 0.40) * diskDensity * heightComp * extPeakComp * camDistFade * slabWindow;
  outDisk.tempLocal = T_local;
  outDisk.tempObs = T_obs;
  return outDisk;
}

// ============================================================================
// 4. RELATIVISTIC BLANDFORD-ZNAJEK POLAR JETS (3D CARTESIAN, ZERO POLE SEAM)
// ============================================================================

fn evalPolarJet(pos: vec3f, vel: vec3f, rPlus: f32, a: f32, camDistFade: f32, cachedJetRadius: f32) -> vec3f {
  let absY = abs(pos.y);
  if (absY < rPlus * 1.35 || absY > 44.0) {
    return vec3f(0.0);
  }

  let jetRadius = select(evalJetRadius(absY, rPlus), cachedJetRadius, cachedJetRadius > 0.0);
  let rho2 = dot(pos.xz, pos.xz);
  let maxJetR = jetRadius * 2.4;
  if (rho2 > maxJetR * maxJetR) {
    return vec3f(0.0);
  }
  let rho = sqrt(rho2);

  let uRad = rho / max(jetRadius, 1e-4);
  let spine     = exp(-uRad * uRad * 5.2);
  let sd        = uRad - 0.76;
  let sheath    = exp(-sd * sd * 10.5) * 0.88;
  let outerHalo = exp(-uRad * uRad * 1.4) * 0.16;
  let radialProfile = spine * 0.52 + sheath + outerHalo;

  let yEnv = smoothstep(rPlus * 1.35, rPlus * 3.9, absY)
           * (1.0 - smoothstep(16.0, 42.0, absY))
           / (1.0 + 0.11 * absY);

  let simTime = u.resolution_time_frame.z;
  let orbitSpeed = u.diskParams.w;
  let signY = select(-1.0, 1.0, pos.y >= 0.0);
  let helixAngle = signY * (absY * 0.72 - simTime * orbitSpeed * 1.85) * (0.55 + 0.45 * a);
  let ch = cos(helixAngle);
  let sh = sin(helixAngle);
  let rotXZ = vec2f(ch * pos.x - sh * pos.z, sh * pos.x + ch * pos.z);

  let flowY = absY * 0.17 - simTime * orbitSpeed * 0.48;
  let jetUvw = vec3f(rotXZ * 0.48, flowY);
  let jn     = textureSampleLevel(uVolumeNoise, sVolume, jetUvw, 0.0);
  let jnFine = textureSampleLevel(uVolumeNoise, sVolume, vec3f(rotXZ * 1.08, flowY * 2.15 + 0.37), 0.0);

  let rawFil = clamp(jn.y * 0.55 + jnFine.w * 0.60, 0.0, 1.0);
  let filaments = rawFil * rawFil * sqrt(rawFil);
  let knots = 0.40 + 0.90 * pow(max(jn.z, 0.0), 1.3);

  let jetDir = vec3f(0.0, signY, 0.0);
  let cosTheta = dot(jetDir, -normalize(vel));
  let betaJet = 0.48 + 0.20 * a;
  let dopplerJet = 1.0 / max(1.0 - betaJet * cosTheta, 0.30);
  let jetBeam = pow(clamp(dopplerJet, 0.40, 2.2), mix(0.85, 1.65, u.camPos_relMode.w));
  let viewColumnAtten = mix(1.0, 0.24, pow(max(abs(cosTheta), 0.0), 1.55));

  let coreCol   = vec3f(0.62, 0.86, 1.00);
  let sheathCol = vec3f(0.20, 0.46, 1.00);
  let outerCol  = vec3f(0.46, 0.22, 1.00);
  var jetCol = mix(sheathCol, coreCol, clamp(spine * 0.85 + filaments * 0.55, 0.0, 1.0));
  jetCol = mix(jetCol, outerCol, smoothstep(0.75, 1.85, uRad) * 0.68);

  let rawInt = u.jet_skyParams.x * radialProfile * yEnv * (0.18 + 1.55 * filaments) * knots * jetBeam * viewColumnAtten * camDistFade;
  let intensity = rawInt / (1.0 + rawInt * 0.45);
  return jetCol * (intensity * 0.165);
}

// ============================================================================
// 5. SEAMLESS 4K MILKY WAY LENSING + CRISP 3D MICRO-STARS
// ============================================================================

fn rotateSkyDir(d: vec3f) -> vec3f {
  let cy = u.optConsts.z;
  let sy = u.optConsts.w;
  let r1 = vec3f(cy * d.x + sy * d.z, d.y, -sy * d.x + cy * d.z);
  let cp = u.skyTrig.x;
  let sp = u.skyTrig.y;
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
  let mag  = mag2 * mag2 * sqrt(magU);

  let fw = clamp(pixelFw * scale, 0.018, 0.14);
  let starRad = mix(0.032, 0.095, mag) + fw * 0.42;
  let core = exp(-(dist * dist) / max(starRad * starRad * 0.34, 1e-5));
  if (core < 0.004) {
    return vec3f(0.0);
  }

  let energyComp = 1.0 / (1.0 + fw * 6.0);
  let ry = max(rnd.y, 0.0);
  let specT = mix(3000.0, 22000.0, ry * ry);
  let col = sampleBlackbody(specT);

  let lum = (0.08 + 3.2 * mag) * boost * energyComp;
  return col * (core * lum);
}

fn equirectUv(dir: vec3f) -> vec2f {
  return vec2f(
    atan2(dir.z, dir.x) * INV_TAU + 0.5,
    acos(clamp(dir.y, -1.0, 1.0)) * INV_PI
  );
}

fn uvDiffWrap(uv1: vec2f, uv0: vec2f) -> vec2f {
  var du = uv1.x - uv0.x;
  if (du > 0.5) {
    du -= 1.0;
  } else if (du < -0.5) {
    du += 1.0;
  }
  return vec2f(du, uv1.y - uv0.y);
}

struct BhTraceResult {
  radiance      : vec3f,
  transmittance : f32,
  rotSkyDir     : vec3f,
  escaped       : bool,
  captured      : bool,
  curvHint      : f32,
  stokesQ       : f32,
  stokesU       : f32,
  stokesI       : f32,
};

// ============================================================================
// 6. MAIN RELATIVISTIC GEODESIC RAY-MARCHER & RADIATIVE TRANSFER
// ============================================================================

fn rayClearOfJetCylinder(posV: vec3f, dDir: vec3f) -> bool {
  let dxz2 = dot(dDir.xz, dDir.xz);
  if (dxz2 < 1e-6) {
    return dot(posV.xz, posV.xz) > 36.0;
  }
  let tClose = max(-dot(posV.xz, dDir.xz) / dxz2, 0.0);
  let cXZ = posV.xz + tClose * dDir.xz;
  let cY  = posV.y  + tClose * dDir.y;
  return dot(cXZ, cXZ) > 36.0 || abs(cY) > 46.0;
}

// Exact outgoing Kerr-Schild 1PN analytical tail deflection from outbound (posV, velV) to infinity
fn applyKSOutboundTail(posV: vec3f, velV: vec3f, lensing: f32) -> vec3f {
  let d0 = normalize(velV);
  let r0 = max(length(posV), 1e-4);
  let s0 = dot(posV, d0);
  let bVec = posV - s0 * d0;
  let c = clamp(s0 / r0, -1.0, 1.0);
  let fac = (lensing * (1.0 - c) * (2.0 + c)) / max(r0 * (r0 + s0), 1e-4);
  return normalize(d0 - fac * bVec);
}

fn traceBlackholeGeodesic(
  pixelCoord: vec2f,
  probePx: vec2u,
  res: vec2f,
  bnCoord: vec2i,
  jitterShift: f32,
  writeProbe: bool,
  isRefine: bool
) -> BhTraceResult {
  let ndc = vec2f(
    (pixelCoord.x / res.x) * 2.0 - 1.0,
    1.0 - (pixelCoord.y / res.y) * 2.0
  );

  let aspect = res.x / res.y;
  let tanHalfFov = u.kerrConsts.w;
  let localRay = normalize(vec3f(ndc.x * aspect * tanHalfFov, ndc.y * tanHalfFov, 1.0));

  let a = clamp(u.jitter_fov_spin.w, 0.0, 0.998);
  let a2 = a * a;
  let lensing = clamp(u.camRight_lensing.w, 0.0, 1.0);
  let rPlus  = u.kerrConsts.x;
  let rIsco  = u.kerrConsts.y;
  let rOuter = u.kerrConsts.z;

  // Initialize exact ZAMO orthonormal null momentum using CPU-precomputed tetrad
  let pUp = -u.zamoE0 + localRay.x * u.zamoE1 + localRay.y * u.zamoE2 + localRay.z * u.zamoE3;
  let lp = -pUp.x + dot(u.camKS_l_2H.xyz, pUp.yzw);
  let twoHL = u.camKS_l_2H.w * lp;
  let pt = -pUp.x - twoHL;
  var p  = pUp.yzw + twoHL * u.camKS_l_2H.xyz;
  var pos = u.camPos_relMode.xyz;

  let bnRaw = textureLoad(uBlueNoise, bnCoord, 0);
  let fIdx = f32(u.modes_pad.x & 1023);
  let bn = fract(bnRaw + (fIdx + jitterShift * 17.0) * vec4f(0.75487766, 0.56984029, 0.43015971, 0.61803399));

  let quality = u.modes_pad.z;
  var maxSteps : i32 = 185;
  var qualScale : f32 = 1.00;
  if (quality <= 0) {
    maxSteps = 130;
    qualScale = 1.30;
  } else if (quality >= 2) {
    maxSteps = 290;
    qualScale = 0.70;
  }

  let escapeR      = u.rayConsts.x;
  let captureR     = u.rayConsts.y;
  let maxDiskSlabY = u.rayConsts.z;
  let hasDisk = (u.camForward_diskDens.w > 0.001);
  let hasJet  = (u.jet_skyParams.x > 0.001);
  let trackPol = (u.modes_pad.w > 0);
  let lowDetailBase = (quality <= 0) || isRefine;
  let rel = clamp(u.camPos_relMode.w, 0.0, 1.0);
  let log2RPeak = log2(max(u.rayConsts.w, 1e-4));
  let invDiskSpan = 1.0 / max(rOuter - rIsco, 1.0);
  let rActive = max(rOuter * 1.12, 6.5 * rPlus);
  // Maintain RK4 through photon sphere & strong field (conserves |H| < 5e-5 for all spins)
  let rk4Radius = max(5.2 * rPlus, 5.2);
  let flatSpace = (lensing <= 1e-6);

  // Precompute Walker-Penrose ZAMO observer screen basis (kappaX, kappaY) once per pixel when polarization is enabled
  var wpKappaX = vec2f(1.0, 0.0);
  var wpKappaY = vec2f(0.0, 1.0);
  var wpDet : f32 = 0.0;
  if (trackPol) {
    let xLoc = normalize(vec3f(1.0, 0.0, 0.0) - localRay.x * localRay);
    let yLoc = cross(localRay, xLoc);
    let screenX4 = xLoc.x * u.zamoE1 + xLoc.y * u.zamoE2 + xLoc.z * u.zamoE3;
    let screenY4 = yLoc.x * u.zamoE1 + yLoc.y * u.zamoE2 + yLoc.z * u.zamoE3;
    let kCamFuture = -pUp;
    wpKappaX = evalWalkerPenroseKS(pos, kCamFuture, screenX4, a, a2);
    wpKappaY = evalWalkerPenroseKS(pos, kCamFuture, screenY4, a, a2);
    wpDet = wpKappaX.x * wpKappaY.y - wpKappaX.y * wpKappaY.x;
  }

  var radiance = vec3f(0.0);
  var transmittance : f32 = 1.0;
  var rayDist : f32 = 0.0;
  var captured = false;
  var escaped  = false;
  var finalVel = select(pUp.yzw, p, flatSpace);
  var rayRMin  = evalKerrR(pos, a2);
  var accumTau : f32 = 0.0;
  var accumQ   : f32 = 0.0;
  var accumU   : f32 = 0.0;
  var accumI   : f32 = 0.0;

  let isProbePixel = writeProbe && (uProbeReq.z > 0.5)
    && (abs(f32(probePx.x) - floor(uProbeReq.x)) < 0.5)
    && (abs(f32(probePx.y) - floor(uProbeReq.y)) < 0.5);
  if (isProbePixel) {
    sProbeAcc0 = vec4f(0.0);
    sProbeAcc1 = vec4f(0.0, 0.0, 0.0, length(cross(pos, p)) / max(abs(pt), 1e-5));
    sProbeDiskPos = vec3f(0.0);
    sProbeJetPos = vec3f(0.0);
  }

  // Analytical straight-line shortcut when lensing == 0, or pure far-field outbound skip in curved space
  var skipLoop = false;
  var isPureSky = false;
  if (flatSpace) {
    let dDir = normalize(p);
    finalVel = dDir;
    let r2Cam = dot(pos, pos);
    let tClosest = -dot(pos, dDir);
    let b2 = max(r2Cam - max(tClosest, 0.0) * max(tClosest, 0.0), 0.0);
    let rFlatActive = select(captureR, max(rOuter * 1.10, select(rOuter * 1.10, 44.5, hasJet)), hasDisk || hasJet);
    if (b2 > rFlatActive * rFlatActive || (tClosest <= 0.0 && r2Cam > rFlatActive * rFlatActive)) {
      rayRMin = min(rayRMin, sqrt(b2));
      escaped = true;
      skipLoop = true;
    } else if (!hasDisk && !hasJet) {
      if (tClosest > 0.0 && b2 <= captureR * captureR) {
        let tHit = max(tClosest - sqrt(max(captureR * captureR - b2, 0.0)), 0.0);
        pos += tHit * dDir;
        rayRMin = min(rayRMin, captureR);
        captured = true;
      } else {
        rayRMin = min(rayRMin, sqrt(b2));
        escaped = true;
      }
      skipLoop = true;
    } else if (r2Cam > rFlatActive * rFlatActive && tClosest > 0.0) {
      let tEntry = max(tClosest - sqrt(max(rFlatActive * rFlatActive - b2, 0.0)), 0.0);
      pos += tEntry * dDir;
      rayDist += tEntry;
    }
  } else {
    let d0 = normalize(pUp.yzw);
    let s0Cam = dot(pos, d0);
    let b0 = length(pos - s0Cam * d0);
    let jetMiss0 = (!hasJet || rayClearOfJetCylinder(pos, d0));
    isPureSky = (b0 > rActive + 3.5 * lensing) && jetMiss0;
    let camH = 0.5 * u.camKS_l_2H.w;
    if (s0Cam > 0.35 * rayRMin && rayRMin > rActive && camH < 0.052 && jetMiss0) {
      finalVel = applyKSOutboundTail(pos, pUp.yzw, lensing);
      escaped = true;
      skipLoop = true;
    }
  }

  for (var step: i32 = 0; step < 290; step++) {
    if (skipLoop || step >= maxSteps) { break; }

    var k1: GeodesicDeriv;
    if (flatSpace) {
      k1.r = evalKerrR(pos, a2);
      k1.H = 0.0;
      k1.dpos = p;
      k1.dp = vec3f(0.0);
    } else {
      k1 = evalGeodesicRHS(pos, p, pt, a, a2, lensing);
    }
    let r = k1.r;
    finalVel = k1.dpos;
    rayRMin = min(rayRMin, r);

    if (r <= captureR) {
      captured = true;
      break;
    }

    let dotPosVel = dot(pos, k1.dpos);
    let outbound = dotPosVel > 0.0;
    if (r > escapeR && outbound) {
      escaped = true;
      break;
    }

    let absPosY = abs(pos.y);
    let rho2 = dot(pos.xz, pos.xz);
    let clearOfJet = (!hasJet || absPosY > 42.0 || rho2 > 25.0);

    // Exact outgoing Kerr-Schild 1PN early escape once outbound past active disk/jet/strong-field volume
    if (!flatSpace && outbound && k1.H < 0.068 && r > 14.5 && clearOfJet) {
      let clearOfDiskOut = (!hasDisk || r > rActive || (absPosY > maxDiskSlabY + 0.20 * r && pos.y * k1.dpos.y >= 0.0));
      if (clearOfDiskOut) {
        let vLen = length(k1.dpos);
        if (dotPosVel > 0.35 * r * vLen) {
          let dDir = k1.dpos / max(vLen, 1e-6);
          if (!hasJet || rayClearOfJetCylinder(pos, dDir)) {
            finalVel = applyKSOutboundTail(pos, k1.dpos, lensing);
            escaped = true;
            break;
          }
        }
      }
    }

    let rAboveHor = max(r - rPlus * 0.72, 0.06);
    let clearOfDiskSlab = (!hasDisk || r > rOuter * 1.12 || absPosY > maxDiskSlabY * 1.05);
    let vacClear = clearOfJet && clearOfDiskSlab;
    let farOut = outbound && r > rActive && clearOfJet;

    var stepMul : f32 = 0.125;
    var stepMax : f32 = 5.2;
    if (isPureSky) {
      stepMul = 0.44;
      stepMax = 18.0;
    } else if (farOut) {
      stepMul = 0.50;
      stepMax = 18.0;
    } else if (vacClear && r > 4.8 * rPlus) {
      if (outbound) {
        stepMul = 0.38;
        stepMax = 14.0;
      } else if (r > 22.0) {
        stepMul = 0.20;
        stepMax = 10.0;
      } else {
        stepMul = 0.125;
        stepMax = 5.2;
      }
    }
    var h = clamp(stepMul * rAboveHor * qualScale, 0.024 * qualScale, stepMax);

    // Clamp vacuum step before plunging into equatorial disk slab so entry is never overshot
    if (!isPureSky && hasDisk && clearOfDiskSlab && absPosY > maxDiskSlabY && pos.y * k1.dpos.y < 0.0 && r < rOuter * 1.35) {
      let distY = absPosY - maxDiskSlabY;
      let vy = abs(k1.dpos.y);
      if (vy > 1e-4) {
        h = min(h, max(distY / vy + maxDiskSlabY * 0.50, 0.13 * rAboveHor * qualScale));
      }
    }

    if (r < 4.8 * rPlus) {
      h = min(h, (0.028 + 0.035 * max(r - rPlus, 0.05)) * qualScale);
    }

    var cachedStepH : f32 = -1.0;
    if (!isPureSky && hasDisk && r < rOuter * 1.10) {
      let localH = diskScaleHeight(r, rIsco, invDiskSpan);
      cachedStepH = localH;
      if (absPosY < localH * 2.25) {
        let diskHStep = max(localH * 1.40, 0.115) * qualScale;
        let prox = smoothstep(localH * 2.25, localH * 0.85, absPosY);
        h = min(h, mix(h, diskHStep, prox));
      }
    }

    var cachedJetRad : f32 = -1.0;
    if (!isPureSky && hasJet && absPosY > rPlus * 1.1 && absPosY < 42.0) {
      let jRad = evalJetRadius(absPosY, rPlus);
      cachedJetRad = jRad;
      let maxJR = jRad * 2.6;
      if (rho2 < maxJR * maxJR) {
        h = min(h, max(jRad * 0.40, 0.085) * qualScale);
      }
    }

    if (step == 0) {
      h *= (0.25 + 0.75 * bn.x);
    }

    let useRk2 = (r >= rk4Radius);
    var posNext: vec3f;
    var pNext: vec3f;
    if (flatSpace) {
      posNext = pos + h * k1.dpos;
      pNext = p;
    } else if (!useRk2) {
      // Exact 4th-order Runge-Kutta in strong gravity & photon sphere (incremental accumulation for low VGPR pressure)
      var dposSum = k1.dpos;
      var dpSum   = k1.dp;

      var ks = evalGeodesicRHS(pos + (0.5 * h) * k1.dpos, p + (0.5 * h) * k1.dp, pt, a, a2, lensing);
      dposSum += 2.0 * ks.dpos;
      dpSum   += 2.0 * ks.dp;

      ks = evalGeodesicRHS(pos + (0.5 * h) * ks.dpos, p + (0.5 * h) * ks.dp, pt, a, a2, lensing);
      dposSum += 2.0 * ks.dpos;
      dpSum   += 2.0 * ks.dp;

      ks = evalGeodesicRHS(pos + h * ks.dpos, p + h * ks.dp, pt, a, a2, lensing);
      posNext = pos + (h / 6.0) * (dposSum + ks.dpos);
      pNext   = p   + (h / 6.0) * (dpSum   + ks.dp);
    } else {
      // Symplectic/Midpoint RK2 outside photon-sphere strong field
      let k2 = evalGeodesicRHS(pos + (0.5 * h) * k1.dpos, p + (0.5 * h) * k1.dp, pt, a, a2, lensing);
      posNext = pos + h * k2.dpos;
      pNext   = p   + h * k2.dp;
    }

    let segLen = length(posNext - pos);
    let midDist = rayDist + 0.5 * segLen;
    let camDistFade = smoothstep(0.0, 0.75, midDist);

    if (!isPureSky && hasDisk) {
      let yMin = min(pos.y, posNext.y);
      let yMax = max(pos.y, posNext.y);
      let crossesPlane = (yMin <= 0.0 && yMax >= 0.0);
      let inSlab = (yMin <= maxDiskSlabY && yMax >= -maxDiskSlabY);

      if (inSlab || crossesPlane) {
        let midPos = 0.5 * (pos + posNext);
        let fMid = evalKSFields(midPos, a, a2, lensing);
        let rMid = fMid.r;

        if (rMid > rPlus * 1.025 && rMid < rOuter * 1.07) {
          let hMid = select(diskScaleHeight(rMid, rIsco, invDiskSpan), cachedStepH, cachedStepH > 0.0 && abs(rMid - r) < 0.04 * r);
          if (crossesPlane || abs(midPos.y) < hMid * 2.25 || absPosY < hMid * 2.25 || abs(posNext.y) < hMid * 2.25) {
            let midP = 0.5 * (p + pNext);
            let kin = computeDiskKinematicsFromFields(midPos, fMid, midP, pt, rMid, rIsco, rPlus, a, a2, lensing);
            let gSeg = kin.g;
            let gColor = mix(mix(1.0, gSeg, 0.26), gSeg, rel);
            let gBeam  = mix(mix(1.0, gSeg, 0.34), gSeg, rel);
            let beamExp = mix(1.85, 3.35, rel);
            var beaming = pow(clamp(gBeam, 0.10, 2.75), beamExp);
            beaming = (beaming / (1.0 + beaming * mix(0.055, 0.165, rel))) * mix(1.0, 0.92, rel);

            var nSub : i32 = 1;
            let targetDs = max(hMid * 1.54, 0.130) * qualScale;
            let forceCross = crossesPlane && segLen > hMid * 0.95;
            if (forceCross || segLen > targetDs) {
              nSub = clamp(i32(ceil(segLen / targetDs)), select(1, 2, forceCross), select(2, 3, quality >= 2));
            }
            let dsSub = segLen / f32(nSub);
            let jitterBase = fract(bn.y + f32(step) * 0.61803399);

            for (var s: i32 = 0; s < 3; s++) {
              if (s >= nSub) { break; }
              let frac = (f32(s) + jitterBase) / f32(nSub);
              let sPos = mix(pos, posNext, frac);
              var sR = rMid;
              var sH = hMid;
              if (nSub != 1) {
                sR = evalKerrR(sPos, a2);
                sH = diskScaleHeight(sR, rIsco, invDiskSpan);
              }
              let lowDet = lowDetailBase || (transmittance < 0.32) || (s > 0 && quality < 2);

              let dsamp = evalDiskVolume(sPos, sR, sH, gColor, beaming, rIsco, rOuter, rPlus, a, camDistFade, lowDet, log2RPeak);
              let emit = dsamp.emission;
              let ext  = dsamp.extinction;

              if (ext > 1e-6 || dot(emit, emit) > 1e-10) {
                let tau = ext * dsSub;
                let stepT = exp(-tau);
                let stepRad = select(
                  emit * dsSub,
                  emit * ((1.0 - stepT) / max(ext, 1e-5)),
                  tau > 1e-4
                );
                let lumStep = transmittance * dot(stepRad, vec3f(0.2126, 0.7152, 0.0722));
                radiance += transmittance * stepRad;
                accumTau += tau;

                if (trackPol && lumStep > 1e-6) {
                  let rhoDisk = max(length(sPos.xz), 0.15);
                  let phiHat = vec3f(sPos.z / rhoDisk, 0.0, -sPos.x / rhoDisk);
                  let rHat = vec3f(sPos.x / rhoDisk, 0.0, sPos.z / rhoDisk);
                  let bWorld = phiHat * dsamp.magField.x + rHat * dsamp.magField.y;

                  var chi : f32 = 0.0;
                  if (!flatSpace && abs(wpDet) > 1e-8) {
                    // Exact covariant synchrotron polarization 4-vector f_mu = eps_{mu nu rho sigma} u^nu k^rho B^sigma
                    let u4 = kin.uEmit;
                    let lMid = fMid.l;
                    let twoHMid = 2.0 * fMid.H;
                    let lU = -u4.x + dot(lMid, u4.yzw);
                    let lB = dot(lMid, bWorld);
                    let bDotU = dot(bWorld, u4.yzw) + twoHMid * lB * lU;
                    let b4 = vec4f(0.0, bWorld) + bDotU * u4;

                    let lEmit = pt + dot(lMid, midP);
                    let twoHLEmit = twoHMid * lEmit;
                    let kEmit4 = vec4f(pt + twoHLEmit, twoHLEmit * lMid - midP);

                    let fCov0 = dot(u4.yzw, cross(kEmit4.yzw, b4.yzw));
                    let fCovSp = -u4.x * cross(kEmit4.yzw, b4.yzw)
                               + kEmit4.x * cross(u4.yzw, b4.yzw)
                               - b4.x * cross(u4.yzw, kEmit4.yzw);
                    let lfCov = fCov0 + dot(lMid, fCovSp);
                    let fUp4 = vec4f(-fCov0 - twoHMid * lfCov, fCovSp - twoHMid * lfCov * lMid);
                    let fNormSq = fCov0 * fUp4.x + dot(fCovSp, fUp4.yzw);

                    if (fNormSq > 1e-10) {
                      let fUnit4 = fUp4 * inverseSqrt(fNormSq);
                      let kappaEmit = evalWalkerPenroseKS(sPos, kEmit4, fUnit4, a, a2);
                      let invDet = 1.0 / wpDet;
                      let wpFx = (kappaEmit.x * wpKappaY.y - kappaEmit.y * wpKappaY.x) * invDet;
                      let wpFy = (wpKappaX.x * kappaEmit.y - wpKappaX.y * kappaEmit.x) * invDet;
                      chi = atan2(wpFy, wpFx);
                    } else {
                      let bx = dot(bWorld, u.camRight_lensing.xyz);
                      let by = dot(bWorld, u.camUp_diskTemp.xyz);
                      chi = atan2(bx, -by);
                    }
                  } else {
                    let bx = dot(bWorld, u.camRight_lensing.xyz);
                    let by = dot(bWorld, u.camUp_diskTemp.xyz);
                    chi = atan2(bx, -by);
                  }

                  let polFrac = clamp(length(dsamp.magField) * 0.55, 0.1, 0.72);
                  accumQ += lumStep * polFrac * cos(2.0 * chi);
                  accumU += lumStep * polFrac * sin(2.0 * chi);
                  accumI += lumStep;
                }

                if (isProbePixel) {
                  sProbeAcc0.x += tau;
                  if (lumStep > 1e-7) {
                    sProbeAcc0.y += lumStep;
                    sProbeAcc0.z += lumStep * gSeg;
                    sProbeAcc0.w += lumStep * dsamp.tempLocal;
                    sProbeAcc1.x += lumStep * dsamp.tempObs;
                    sProbeAcc1.y += lumStep * sR;
                    sProbeDiskPos += lumStep * sPos;
                  }
                }
                transmittance *= stepT;
                if (transmittance < 0.015) { break; }
              }
            }
          }
        }
      }
    }

    if (!isPureSky && hasJet && transmittance > 0.015) {
      let jFrac = fract(bn.z + f32(step) * 0.38196601);
      let jPos = mix(pos, posNext, jFrac);
      let jRadPass = select(-1.0, cachedJetRad, cachedJetRad > 0.0 && abs(abs(jPos.y) - absPosY) < 0.05 * max(absPosY, 1.0));
      let jetEmit = evalPolarJet(jPos, k1.dpos, rPlus, a, camDistFade, jRadPass);
      radiance += transmittance * jetEmit * segLen;
      if (isProbePixel) {
        let wJet = transmittance * dot(jetEmit * segLen, vec3f(0.2126, 0.7152, 0.0722));
        if (wJet > 1e-7) {
          sProbeAcc1.z += wJet;
          sProbeJetPos += wJet * jPos;
        }
      }
    }

    pos = posNext;
    p   = pNext;
    rayDist += segLen;

    if (transmittance < 0.015) {
      break;
    }
  }

  if (!captured && !escaped) {
    let rEnd = evalKerrR(pos, a2);
    if (rEnd < rPlus * 1.65 || (rEnd < 4.0 * rPlus && dot(pos, finalVel) < 0.0)) {
      captured = true;
    } else {
      escaped = true;
    }
  }

  let escBool = escaped && !captured && transmittance > 0.015;
  let safeSkyDir = select(localRay, normalize(finalVel), dot(finalVel, finalVel) > 1e-10);
  let rotSkyDir = normalize(rotateSkyDir(safeSkyDir));

  let initWorldDir = normalize(
    localRay.x * u.camRight_lensing.xyz +
    localRay.y * u.camUp_diskTemp.xyz +
    localRay.z * u.camForward_diskDens.xyz
  );
  let bendAngle = acos(clamp(dot(initWorldDir, safeSkyDir), -1.0, 1.0));
  // Captured rays never form escaping photon-ring sub-images; the shadow silhouette is handled by capEdge
  let photonProx = select(
    exp(-pow(max(rayRMin - rPlus * 1.03, 0.0) / max(0.32 * rPlus, 0.18), 2.0)),
    0.0,
    captured
  );
  let bendHint = smoothstep(2.15, 3.00, bendAngle);
  let curvHint = select(
    clamp(max(photonProx * 0.90, bendHint * (0.64 + 0.26 * clamp(accumTau, 0.0, 1.0))), 0.0, 0.90),
    0.0,
    captured
  );

  if (isProbePixel) {
    var hitCode : f32 = 0.0;
    var hitPos : vec3f = pos;
    var outG : f32 = 1.0;
    var outTLocal : f32 = 0.0;
    var outTObs : f32 = 0.0;
    var outRHit : f32 = length(pos);

    let pTau = sProbeAcc0.x;
    let pDiskW = sProbeAcc0.y;
    let pJetW = sProbeAcc1.z;
    if ((captured || !escBool) && pTau < 0.25) {
      hitCode = 2.0;
      outG = 0.0;
      outRHit = evalKerrR(pos, a2);
    } else if (pDiskW > 1e-4) {
      hitCode = 1.0;
      let invW = 1.0 / pDiskW;
      outG = sProbeAcc0.z * invW;
      outTLocal = sProbeAcc0.w * invW;
      outTObs = sProbeAcc1.x * invW;
      outRHit = sProbeAcc1.y * invW;
      hitPos = sProbeDiskPos * invW;
    } else if (pJetW > 1e-4) {
      hitCode = 3.0;
      hitPos = sProbeJetPos / pJetW;
      outRHit = length(hitPos);
    }

    let deflectionDeg = degrees(bendAngle);
    uProbeOut.metrics0 = vec4f(outG, sProbeAcc1.w, outTLocal, pTau);
    uProbeOut.metrics1 = vec4f(rayRMin, deflectionDeg, outTObs, outRHit);
    uProbeOut.world_hit = vec4f(hitPos, hitCode);
    uProbeOut.probe_meta = vec4f(f32(probePx.x), f32(probePx.y), 1.0, uProbeReq.w);
  }

  var tr: BhTraceResult;
  tr.radiance = radiance;
  tr.transmittance = transmittance;
  tr.rotSkyDir = rotSkyDir;
  tr.escaped = escBool;
  tr.captured = captured;
  tr.curvHint = curvHint;
  tr.stokesQ = accumQ;
  tr.stokesU = accumU;
  tr.stokesI = accumI;
  return tr;
}

fn shadeBlackholeSky(
  tr: BhTraceResult,
  px: vec2f,
  uvSelf: vec2f,
  uvX0: vec2f,
  uvX1: vec2f,
  uvY0: vec2f,
  uvY1: vec2f,
  dirX0: vec3f,
  dirX1: vec3f,
  dirY0: vec3f,
  dirY1: vec3f,
  edgeMask: f32,
  gradScale: f32
) -> vec3f {
  var dUVdx = uvDiffWrap(uvX1, uvX0) * gradScale;
  var dUVdy = uvDiffWrap(uvY1, uvY0) * gradScale;
  var dirFw = length(abs(dirX1 - dirX0) + abs(dirY1 - dirY0)) * gradScale;

  if (edgeMask > 0.01) {
    dUVdx = vec2f(1.0 / 4096.0, 0.0) * gradScale;
    dUVdy = vec2f(0.0, 1.0 / 2048.0) * gradScale;
    dirFw = 0.0012 * gradScale;
  } else {
    dUVdx = clamp(dUVdx, vec2f(-0.045), vec2f(0.045));
    dUVdy = clamp(dUVdy, vec2f(-0.045), vec2f(0.045));
  }

  let sampleUv = vec2f(uvSelf.x, clamp(uvSelf.y, 0.005, 0.995));
  let skyMode = u.modes_pad.y;

  var total = tr.radiance;
  if (tr.escaped) {
    var mapSrgb: vec3f;
    if (skyMode == 2) {
      mapSrgb = textureSampleGrad(uProcSkyMap, sSky, sampleUv, dUVdx, dUVdy).rgb;
    } else {
      mapSrgb = textureSampleGrad(uSkyMap, sSky, sampleUv, dUVdx, dUVdy).rgb;
    }
    var skyLin = pow(max(mapSrgb, vec3f(0.0)), vec3f(2.2));
    let brightCores = max(skyLin - vec3f(0.32), vec3f(0.0));
    skyLin += brightCores * brightCores * 2.4;

    if (skyMode == 0 || skyMode == 2) {
      let starGain = select(0.95, 0.55, skyMode == 0);
      let microStars = evalMicroStarLayer(tr.rotSkyDir, 105.0, 0.915, 0.95 * starGain, dirFw)
                     + evalMicroStarLayer(tr.rotSkyDir, 225.0, 0.885, 0.42 * starGain, dirFw);
      skyLin += microStars;
    }
    total += tr.transmittance * skyLin * max(u.jet_skyParams.y, 0.0);
  }

  let polMode = u.modes_pad.w;
  if (polMode > 0 && tr.stokesI > 0.035) {
    let chi = 0.5 * atan2(tr.stokesU, tr.stokesQ);
    let polDeg = clamp(sqrt(tr.stokesQ * tr.stokesQ + tr.stokesU * tr.stokesU) / tr.stokesI, 0.0, 1.0);
    if (polMode >= 2) {
      let evpaHue = 0.5 + 0.5 * vec3f(cos(2.0 * chi), cos(2.0 * chi - 2.094395), cos(2.0 * chi + 2.094395));
      total = mix(total, evpaHue * max(dot(total, vec3f(0.3333)), 0.35) * 1.45, 0.38 * smoothstep(0.04, 0.25, polDeg));
    }
    // EHT-style magnetic-field ticks (B_perp is orthogonal to synchrotron EVPA)
    let cellSz : f32 = 24.0;
    let localP = (px - floor(px / cellSz) * cellSz) - vec2f(0.5 * cellSz);
    let bDir = vec2f(-sin(chi), -cos(chi));
    let along = abs(dot(localP, bDir));
    let perp = abs(localP.x * bDir.y - localP.y * bDir.x);
    let tickMask = (1.0 - smoothstep(0.7, 1.5, perp)) * (1.0 - smoothstep(6.5, 8.5, along)) * smoothstep(0.03, 0.20, polDeg);
    let tickCol = mix(vec3f(0.25, 0.82, 1.0), vec3f(1.0, 0.72, 0.24), clamp(0.5 + 0.5 * cos(2.0 * chi), 0.0, 1.0));
    total += tickCol * (tickMask * 1.25);
  }

  return clamp(sanitizeVec3Zero(total), vec3f(0.0), vec3f(28.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_primary(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let w = max(u32(u.resolution_time_frame.x), 1u);
  let h = max(u32(u.resolution_time_frame.y), 1u);
  let res = vec2f(f32(w), f32(h));
  let inBounds = gid.x < w && gid.y < h;
  let inQuadBounds = ((gid.x & 0xFFFFFFFEu) < w) && ((gid.y & 0xFFFFFFFEu) < h);
  let clamped = min(gid.xy, vec2u(w - 1u, h - 1u));
  let lIdx = lid.y * 8u + lid.x;

  var tr: BhTraceResult;
  var uvSelf = vec2f(0.5);
  if (inQuadBounds) {
    let pixelCoord = vec2f(clamped) + vec2f(0.5) + vec2f(u.jitter_fov_spin.x, -u.jitter_fov_spin.y);
    let bnCoord = vec2i(clamped) & vec2i(127);
    tr = traceBlackholeGeodesic(pixelCoord, clamped, res, bnCoord, 0.0, inBounds, false);
    uvSelf = equirectUv(tr.rotSkyDir);
    sQuadDir[lIdx] = vec4f(tr.rotSkyDir, select(0.0, 1.0, tr.escaped));
    sQuadUv[lIdx] = uvSelf;
    sQuadCap[lIdx] = select(0.0, 1.0, tr.captured);
  } else {
    sQuadDir[lIdx] = vec4f(0.0, 0.0, 1.0, 0.0);
    sQuadUv[lIdx] = uvSelf;
    sQuadCap[lIdx] = 0.0;
  }
  workgroupBarrier();

  if (!inBounds) {
    return;
  }

  let qx0 = lid.x & 6u;
  let qy0 = lid.y & 6u;
  let iX0 = lid.y * 8u + qx0;
  let iX1 = iX0 + 1u;
  let iY0 = qy0 * 8u + lid.x;
  let iY1 = (qy0 + 1u) * 8u + lid.x;
  let qxA = sQuadDir[iX0];
  let qxB = sQuadDir[iX1];
  let qyA = sQuadDir[iY0];
  let qyB = sQuadDir[iY1];
  let silEdge = abs(qxB.w - qxA.w) + abs(qyB.w - qyA.w);
  let capEdge = abs(sQuadCap[iX1] - sQuadCap[iX0]) + abs(sQuadCap[iY1] - sQuadCap[iY0]);
  let sideEdge = silEdge + select(1.0, 0.0, tr.escaped);

  let finalRgb = shadeBlackholeSky(
    tr,
    vec2f(clamped) + vec2f(0.5),
    uvSelf,
    sQuadUv[iX0], sQuadUv[iX1], sQuadUv[iY0], sQuadUv[iY1],
    qxA.xyz, qxB.xyz, qyA.xyz, qyB.xyz,
    sideEdge,
    1.0
  );
  let curvOut = clamp(max(tr.curvHint, clamp(capEdge, 0.0, 1.0)), 0.0, 1.0);
  textureStore(uSceneOut, vec2i(gid.xy), vec4f(finalRgb, curvOut));
}

const RGSS_OFFSETS = array<vec2f, 4>(
  vec2f(-0.125, -0.375),
  vec2f( 0.375, -0.125),
  vec2f(-0.375,  0.125),
  vec2f( 0.125,  0.375)
);

const RGSS_OFFSETS_2X = array<vec2f, 2>(
  vec2f(-0.25, -0.25),
  vec2f( 0.25,  0.25)
);

@compute @workgroup_size(8, 8, 1)
fn cs_refine(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  if (wid.x >= arrayLength(&uTileWorklist)) {
    return;
  }

  let packed = uTileWorklist[wid.x];
  let tileXY = vec2u(packed & 0xFFFFu, packed >> 16u);
  let px = tileXY * 8u + lid.xy;

  let w = max(u32(u.resolution_time_frame.x), 1u);
  let h = max(u32(u.resolution_time_frame.y), 1u);
  let res = vec2f(f32(w), f32(h));
  let inBounds = px.x < w && px.y < h;
  let inQuadBounds = ((px.x & 0xFFFFFFFEu) < w) && ((px.y & 0xFFFFFFFEu) < h);
  let clamped = min(px, vec2u(w - 1u, h - 1u));
  let baseCoord = vec2f(clamped) + vec2f(0.5) + 0.5 * vec2f(u.jitter_fov_spin.x, -u.jitter_fov_spin.y);
  let bnCoord = vec2i(clamped) & vec2i(127);

  let lIdx = lid.y * 8u + lid.x;
  let qx0 = lid.x & 6u;
  let qy0 = lid.y & 6u;
  let iX0 = lid.y * 8u + qx0;
  let iX1 = iX0 + 1u;
  let iY0 = qy0 * 8u + lid.x;
  let iY1 = (qy0 + 1u) * 8u + lid.x;

  let ultraRgss = (u.modes_pad.z >= 2);
  let nSamples : u32 = select(2u, 4u, ultraRgss);
  let invSamples : f32 = select(0.5, 0.25, ultraRgss);
  let gradSc : f32 = select(0.70710678, 0.5, ultraRgss);

  var accumRgb = vec3f(0.0);
  var accumCurv : f32 = 0.0;

  for (var s: u32 = 0u; s < 4u; s++) {
    if (s >= nSamples) { break; }
    let subOff = select(RGSS_OFFSETS_2X[s & 1u], RGSS_OFFSETS[s], ultraRgss);
    var tr: BhTraceResult;
    var uvSelf = vec2f(0.5);
    if (inQuadBounds) {
      tr = traceBlackholeGeodesic(baseCoord + subOff, clamped, res, bnCoord, f32(s) * invSamples, false, true);
      uvSelf = equirectUv(tr.rotSkyDir);
      sQuadDir[lIdx] = vec4f(tr.rotSkyDir, select(0.0, 1.0, tr.escaped));
      sQuadUv[lIdx] = uvSelf;
    } else {
      sQuadDir[lIdx] = vec4f(0.0, 0.0, 1.0, 0.0);
      sQuadUv[lIdx] = uvSelf;
    }
    workgroupBarrier();

    if (inBounds) {
      let qxA = sQuadDir[iX0];
      let qxB = sQuadDir[iX1];
      let qyA = sQuadDir[iY0];
      let qyB = sQuadDir[iY1];
      let uvX0 = sQuadUv[iX0];
      let uvX1 = sQuadUv[iX1];
      let uvY0 = sQuadUv[iY0];
      let uvY1 = sQuadUv[iY1];
      let sideEdge = abs(qxB.w - qxA.w) + abs(qyB.w - qyA.w) + select(1.0, 0.0, tr.escaped);
      let sampleRgb = shadeBlackholeSky(
        tr,
        baseCoord + subOff,
        uvSelf,
        uvX0, uvX1, uvY0, uvY1,
        qxA.xyz, qxB.xyz, qyA.xyz, qyB.xyz,
        sideEdge,
        gradSc
      );
      accumRgb += sampleRgb;
      accumCurv = max(accumCurv, max(tr.curvHint, clamp(sideEdge, 0.0, 1.0)));
    }
    if (s + 1u < nSamples) {
      workgroupBarrier();
    }
  }

  if (inBounds) {
    textureStore(uSceneOut, vec2i(px), vec4f(accumRgb * invSamples, clamp(accumCurv, 0.0, 1.0)));
  }
}
