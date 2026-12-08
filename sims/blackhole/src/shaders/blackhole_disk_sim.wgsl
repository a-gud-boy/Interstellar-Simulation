struct DiskSimUniforms {
  spin_rPlus_rIsco_rOuter : vec4f, // x=spin a, y=rPlus, z=rIsco, w=rOuter
  turb_orbit_dt_time      : vec4f, // x=turbulence, y=orbitSpeed, z=dt, w=simTime
  dens_reset_pad          : vec4f, // x=diskDensity, y=resetFlag (>0.5 init), zw=0
};

@group(0) @binding(0) var<uniform> u: DiskSimUniforms;
@group(0) @binding(1) var uPrevDisk: texture_3d<f32>;
@group(0) @binding(2) var sDiskWrap: sampler;
@group(0) @binding(3) var uVolumeNoise: texture_3d<f32>;
@group(0) @binding(4) var sNoiseRepeat: sampler;
@group(0) @binding(5) var uOutDisk: texture_storage_3d<rgba16float, write>;

const TAU     : f32 = 6.28318530718;
const INV_TAU : f32 = 0.15915494309;

fn isBadFloat(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn sanitizeDiskState(v: vec4f, fallback: vec4f) -> vec4f {
  let clean = vec4f(
    select(v.x, fallback.x, isBadFloat(v.x)),
    select(v.y, fallback.y, isBadFloat(v.y)),
    select(v.z, fallback.z, isBadFloat(v.z)),
    select(v.w, fallback.w, isBadFloat(v.w))
  );
  var bVec = clean.zw;
  let bLen = length(bVec);
  if (bLen > 1.25) {
    bVec *= (1.25 / bLen);
  }
  return vec4f(clamp(clean.x, 0.20, 2.35), clamp(clean.y, 0.65, 1.85), bVec.x, bVec.y);
}

fn mapCoordToDisk(uvw: vec3f) -> vec4f {
  let rPlus = max(u.spin_rPlus_rIsco_rOuter.y, 1.0);
  let rOuter = max(u.spin_rPlus_rIsco_rOuter.w, rPlus + 4.0);
  let rMin = rPlus * 1.04;
  // Square-root radial stretch concentrates resolution near ISCO and plunging region
  let r = mix(rMin, rOuter, uvw.x * uvw.x);
  let yNorm = uvw.y * 2.0 - 1.0;
  let phi = uvw.z * TAU;
  return vec4f(r, yNorm, phi, max(rOuter - rMin, 1.0));
}

fn initMriVoxel(uvw: vec3f) -> vec4f {
  let mapped = mapCoordToDisk(uvw);
  let r = mapped.x;
  let yNorm = mapped.y;
  let phi = mapped.z;
  let turb = clamp(u.turb_orbit_dt_time.x, 0.0, 2.2);

  let logR = log(max(r, 0.8));
  let phiU = phi * INV_TAU;
  let spiral = phiU + 1.85 * logR * INV_TAU * 2.0;

  let nA = textureSampleLevel(uVolumeNoise, sNoiseRepeat, vec3f(spiral, logR * 0.85, yNorm * 0.35 + 0.5), 0.0);
  let nB = textureSampleLevel(uVolumeNoise, sNoiseRepeat, vec3f(spiral * 2.0, logR * 2.1, yNorm * 0.6 + 0.25), 0.0);

  let clumpBase = clamp(nA.g * 0.56 + nB.a * 0.48, 0.0, 1.0);
  let spiralArm = 0.5 + 0.5 * sin(2.0 * (phi + 2.25 * logR) + (nA.r - 0.5) * 2.4);
  let mriDens = clamp(mix(1.0, 0.45 + 0.85 * clumpBase + 0.42 * spiralArm * nB.b, clamp(turb * 0.72 + 0.25, 0.25, 1.25)), 0.25, 2.25);

  let shearHeat = clamp(0.86 + 0.52 * (clumpBase * spiralArm) + 0.14 * (nA.r - 0.5), 0.72, 1.80);

  // Coherent toroidal-dominated magnetorotational dynamo field (B_phi, B_r)
  let polAngle = 2.0 * phi + 3.2 * logR + (nA.r - 0.5) * 2.2;
  let bPhi = (0.78 + 0.22 * (nB.g - 0.5)) * cos(0.35 * sin(polAngle)) * select(-1.0, 1.0, yNorm >= -0.15 || abs(nA.b - 0.5) < 0.22);
  let bRad = 0.34 * sin(polAngle) + 0.24 * (nA.b - 0.5);

  return sanitizeDiskState(vec4f(mriDens, shearHeat, bPhi, bRad), vec4f(1.0, 1.0, 0.85, 0.2));
}

@compute @workgroup_size(4, 4, 4)
fn cs_init(@builtin(global_invocation_id) id: vec3u) {
  let dims = textureDimensions(uOutDisk);
  if (id.x >= dims.x || id.y >= dims.y || id.z >= dims.z) {
    return;
  }
  let uvw = (vec3f(id) + vec3f(0.5)) / vec3f(dims);
  textureStore(uOutDisk, vec3i(id), initMriVoxel(uvw));
}

@compute @workgroup_size(4, 4, 4)
fn cs_step(@builtin(global_invocation_id) id: vec3u) {
  let dims = textureDimensions(uOutDisk);
  if (id.x >= dims.x || id.y >= dims.y || id.z >= dims.z) {
    return;
  }

  let uvw = (vec3f(id) + vec3f(0.5)) / vec3f(dims);
  let fallback = initMriVoxel(uvw);
  let dtRaw = u.turb_orbit_dt_time.z;
  let doReset = u.dens_reset_pad.y > 0.5;
  if (doReset || dtRaw <= 1e-6) {
    textureStore(uOutDisk, vec3i(id), fallback);
    return;
  }

  let a = clamp(u.spin_rPlus_rIsco_rOuter.x, 0.0, 0.998);
  let rPlus = max(u.spin_rPlus_rIsco_rOuter.y, 1.0);
  let rIsco = max(u.spin_rPlus_rIsco_rOuter.z, rPlus * 1.05);
  let rOuter = max(u.spin_rPlus_rIsco_rOuter.w, rPlus + 4.0);
  let turb = clamp(u.turb_orbit_dt_time.x, 0.0, 2.2);
  let orbitSpeed = max(u.turb_orbit_dt_time.y, 0.0);
  let simTime = u.turb_orbit_dt_time.w;

  let mapped = mapCoordToDisk(uvw);
  let r = mapped.x;
  let yNorm = mapped.y;
  let phi = mapped.z;
  let radialSpan = mapped.w;

  // Keplerian Kerr differential rotation omega(r) = orbitSpeed * 1.45 / (r^(3/2) + a)
  let dtSim = clamp(dtRaw * 1.65, 0.002, 0.14);
  let rm = max(r, rIsco * 0.85);
  let omegaK = orbitSpeed * 1.45 / (rm * sqrt(rm) + 0.55 * a);

  // Midpoint RK2 semi-Lagrangian azimuthal advection + sub-Keplerian plunge accretion drift
  let plungeFac = smoothstep(rIsco * 2.2, rPlus * 1.08, r);
  let drDt = -orbitSpeed * (0.045 + 0.42 * plungeFac);
  let duRdR = 1.0 / max(2.0 * max(uvw.x, 0.04) * radialSpan, 0.25);

  let phiU0 = fract(uvw.z + 0.5 * omegaK * INV_TAU * dtSim);
  let uR0 = clamp(uvw.x - 0.5 * drDt * duRdR * dtSim, 0.005, 0.995);
  let uY0 = clamp(uvw.y, 0.01, 0.99);
  let rMid = mix(rPlus * 1.04, rOuter, uR0 * uR0);
  let rmMid = max(rMid, rIsco * 0.85);
  let omegaMid = orbitSpeed * 1.45 / (rmMid * sqrt(rmMid) + 0.55 * a);

  let phiPrev = fract(uvw.z + omegaMid * INV_TAU * dtSim);
  let uRPrev = clamp(uvw.x - drDt * duRdR * dtSim, 0.005, 0.995);
  let prev = textureSampleLevel(uPrevDisk, sDiskWrap, vec3f(uRPrev, uY0, phiPrev), 0.0);

  // Turbulent dynamo forcing in co-moving trailing spiral frame (prograde dphi/dt < 0)
  let logR = log(max(r, 0.8));
  let drivePhiU = phi * INV_TAU - 1.95 * logR * INV_TAU + omegaK * simTime * 0.18 * INV_TAU;
  let driveN = textureSampleLevel(
    uVolumeNoise,
    sNoiseRepeat,
    vec3f(drivePhiU, logR * 1.05 + simTime * 0.025, yNorm * 0.42 + 0.5),
    0.0
  );
  let fineN = textureSampleLevel(
    uVolumeNoise,
    sNoiseRepeat,
    vec3f(drivePhiU * 2.0 + (driveN.r - 0.5) * 0.22, logR * 2.45 - simTime * 0.04, yNorm * 0.65 + 0.25),
    0.0
  );

  let mriTarget = clamp(mix(1.0, 0.42 + 0.92 * driveN.g + 0.48 * fineN.a, clamp(turb * 0.72 + 0.25, 0.25, 1.25)), 0.25, 2.25);
  let forceRate = clamp(dtSim * (1.25 + 0.65 * orbitSpeed), 0.02, 0.45);
  let nextDens = mix(prev.r, mriTarget, forceRate);

  // Keplerian omega-effect magnetic shear winding + resistive relaxation
  var bPhi = prev.b;
  var bRad = prev.a;
  let shearStretch = clamp(-1.35 * omegaK * dtSim, -0.35, 0.35);
  bPhi += shearStretch * bRad;
  bRad += (driveN.b - 0.5) * 0.48 * clamp(turb, 0.2, 2.0) * dtSim;

  let bTargetPhi = 0.82 * cos(0.4 * sin(2.0 * phi + 3.0 * logR)) + 0.28 * (fineN.r - 0.5);
  let bTargetRad = 0.35 * sin(2.0 * phi + 3.0 * logR) + 0.25 * (driveN.b - 0.5);
  let magRelax = clamp(dtSim * 0.95, 0.015, 0.35);
  bPhi = mix(bPhi, bTargetPhi, magRelax);
  bRad = mix(bRad, bTargetRad, magRelax);

  // Magnetic reconnection & shear dissipation heating minus radiative cooling
  let stress = abs(bPhi * bRad) * (1.0 + 1.8 * plungeFac);
  let heatTarget = clamp(0.82 + 0.58 * stress + 0.28 * fineN.g, 0.72, 1.80);
  let nextHeat = mix(prev.g, heatTarget, clamp(dtSim * 1.4, 0.02, 0.42));

  let nextState = sanitizeDiskState(vec4f(nextDens, nextHeat, bPhi, bRad), fallback);
  textureStore(uOutDisk, vec3i(id), nextState);
}
