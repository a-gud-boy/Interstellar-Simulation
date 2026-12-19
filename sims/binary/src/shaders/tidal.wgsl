struct TidalUniforms {
  sep_q_omega_dens      : vec4f, // x=separation, y=massRatio, z=omega, w=diskDensity
  bridge_outer_half_t   : vec4f, // x=bridgeIntensity, y=diskOuterRadius, z=fieldHalfSize, w=time
  dt_reset_roche        : vec4f, // x=dt, y=resetFlag (0 or 1), z=rocheL1, w=rocheL2
  cav_ringdown_pad      : vec4f, // x=rCavity, y=ringdownFactor, zw=0
};

@group(0) @binding(0) var<uniform> u: TidalUniforms;
@group(0) @binding(1) var uPrevTidal: texture_2d<f32>;
@group(0) @binding(2) var sLinear: sampler;
@group(0) @binding(3) var uOutTidal: texture_storage_2d<rgba16float, write>;

const TWO_PI : f32 = 6.28318530718;

fn isBadFloat(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn sanitizeState(v: vec4f, fallback: vec4f) -> vec4f {
  let clean = vec4f(
    select(v.x, fallback.x, isBadFloat(v.x)),
    select(v.y, fallback.y, isBadFloat(v.y)),
    select(v.z, fallback.z, isBadFloat(v.z)),
    select(v.w, fallback.w, isBadFloat(v.w))
  );
  let vMag = length(clean.ba);
  var vel = clean.ba;
  if (vMag > 0.72) {
    vel *= (0.72 / vMag);
  }
  return vec4f(clamp(clean.r, 0.0, 4.0), clamp(clean.g, 0.8, 3.2), vel.x, vel.y);
}

fn evalBinaryGravityFromOffsets(dVec1: vec2f, dVec2: vec2f, r1: f32, r2: f32, m1: f32, m2: f32) -> vec2f {
  // Softened Paczynski-Wiita two-body gravitational acceleration (drives genuine apsidal
  // precession, tidal nozzle stripping at L1/L2/L3, and spiral shock wakes).
  let rSoft1 = 0.55 * m1;
  let eps1 = max(0.32 * m1, 0.08);
  let dr1 = max(r1 - rSoft1, 0.0);
  let denom1 = max((dr1 * dr1 + eps1 * eps1) * max(r1, 0.12), 1e-4);

  let rSoft2 = 0.55 * m2;
  let eps2 = max(0.32 * m2, 0.08);
  let dr2 = max(r2 - rSoft2, 0.0);
  let denom2 = max((dr2 * dr2 + eps2 * eps2) * max(r2, 0.12), 1e-4);

  return -(m1 / denom1) * dVec1 - (m2 / denom2) * dVec2;
}

fn initFluidState(posRot: vec2f) -> vec4f {
  let d = max(u.sep_q_omega_dens.x, 1.4);
  let q = clamp(u.sep_q_omega_dens.y, 0.05, 1.0);
  let omega = u.sep_q_omega_dens.z;
  let diskDensity = max(u.sep_q_omega_dens.w, 0.0);

  let bridgeIntensity = max(u.bridge_outer_half_t.x, 0.0);
  let diskOuterRadius = u.bridge_outer_half_t.y;
  let rocheL1 = u.dt_reset_roche.z;
  let rocheL2 = u.dt_reset_roche.w;
  let rCavity = u.cav_ringdown_pad.x;
  let ringdown = u.cav_ringdown_pad.y;

  let m1 = 1.0 / (1.0 + q);
  let m2 = q / (1.0 + q);
  let eta = m1 * m2;
  let c1 = vec2f(-m2 * d, 0.0);
  let c2 = vec2f(m1 * d, 0.0);

  let r = length(posRot);
  let phi = atan2(posRot.y, posRot.x);

  let rCav = max(rCavity, d * 1.5);
  let rOuter = max(diskOuterRadius, rCav + 4.0);

  // 1. Axisymmetric Keplerian circumbinary disk with subtle tidal rim seed modes
  var cbdSigma : f32 = 0.0;
  var cbdTemp : f32 = 1.0;
  var vCbd = vec2f(0.0);
  if (diskDensity > 0.001 && r < rOuter * 1.08) {
    let ecc = 0.10 * clamp(4.0 * eta, 0.25, 1.0);
    let rCavEff = rCav * (1.0 + ecc * cos(phi));
    let cavWall = smoothstep(rCavEff * 0.78, rCavEff * 1.15, r);
    let outerMask = 1.0 - smoothstep(rOuter * 0.72, rOuter * 1.05, r);
    let rPeak = max(rCav * 1.22, 2.5);
    let radProf = pow(clamp(rPeak / max(r, rPeak * 0.72), 0.10, 1.45), 0.68);
    // Gentle m=2 Jeans/tidal overdensity seed to nucleate trailing spiral arms quickly
    let m2Seed = 1.0 + 0.16 * cos(2.0 * (phi - 1.65 * log(max(r / max(rCav, 1.0), 0.55))));
    cbdSigma = diskDensity * cavWall * outerMask * radProf * m2Seed * 0.92;
    let rimDist = (r - rCavEff) / max(0.26 * rCav, 0.4);
    cbdTemp = 1.0 + 0.24 * exp(-rimDist * rimDist);

    let safeR = max(r, 1.2);
    let omegaK = 1.0 / (safeR * sqrt(safeR) + 0.5 * (3.0 - eta) * sqrt(safeR));
    // Sub-Keplerian inward drift near cavity rim seeds accretion streams through the binary potential
    let vRad = -0.055 * smoothstep(rCav * 1.85, rCav * 0.90, r) * omegaK * safeR;
    let uDir = posRot / safeR;
    vCbd = omegaK * vec2f(posRot.y, -posRot.x) + vRad * uDir;
  }

  // 2. Twin accretion mini-disks inside Eggleton Roche lobes
  var miniSigma1 : f32 = 0.0;
  var miniSigma2 : f32 = 0.0;
  var miniTemp1 : f32 = 1.0;
  var miniTemp2 : f32 = 1.0;
  var vMini1 = vec2f(0.0);
  var vMini2 = vec2f(0.0);

  if (bridgeIntensity > 0.001) {
    let dVec1 = posRot - c1;
    let d1 = length(dVec1);
    let rIn1 = 1.75 * m1;
    let rOut1 = max(rIn1 + 0.45, min(0.84 * max(rocheL1, 0.5), 0.45 * d));
    if (d1 < rOut1 * 1.12 && d1 > 0.48 * m1) {
      let mask1 = smoothstep(rIn1 * 0.70, rIn1 * 1.15, d1)
                * (1.0 - smoothstep(rOut1 * 0.66, rOut1 * 1.06, d1));
      miniSigma1 = bridgeIntensity * (0.64 + 0.50 * m1) * mask1;
      miniTemp1 = 1.72 + 0.55 * (1.0 - smoothstep(rIn1, rOut1, d1)) + 0.35 * ringdown;
      let safeD1 = max(d1, 1.35 * m1);
      let omega1 = sqrt(m1 / (safeD1 * safeD1 * safeD1));
      let vBH1 = vec2f(omega * c1.y, -omega * c1.x);
      vMini1 = vBH1 + omega1 * vec2f(dVec1.y, -dVec1.x) - 0.045 * omega1 * dVec1;
    }

    let dVec2 = posRot - c2;
    let d2 = length(dVec2);
    let rIn2 = 1.75 * m2;
    let rOut2 = max(rIn2 + 0.35, min(0.84 * max(rocheL2, 0.35), 0.44 * d));
    if (d2 < rOut2 * 1.12 && d2 > 0.48 * m2) {
      let mask2 = smoothstep(rIn2 * 0.70, rIn2 * 1.15, d2)
                * (1.0 - smoothstep(rOut2 * 0.66, rOut2 * 1.06, d2));
      miniSigma2 = bridgeIntensity * (0.60 + 0.54 * m2) * mask2;
      miniTemp2 = 1.80 + 0.60 * (1.0 - smoothstep(rIn2, rOut2, d2)) + 0.35 * ringdown;
      let safeD2 = max(d2, 1.35 * m2);
      let omega2 = sqrt(m2 / (safeD2 * safeD2 * safeD2));
      let vBH2 = vec2f(omega * c2.y, -omega * c2.x);
      vMini2 = vBH2 + omega2 * vec2f(dVec2.y, -dVec2.x) - 0.045 * omega2 * dVec2;
    }
  }

  let totalSigma = cbdSigma + miniSigma1 + miniSigma2;
  let wSum = totalSigma + 1e-5;
  var totalTemp = (cbdSigma * cbdTemp + miniSigma1 * miniTemp1 + miniSigma2 * miniTemp2) / wSum;
  if (totalSigma < 1e-5) {
    totalTemp = 1.0;
  }
  let totalVel = (cbdSigma * vCbd + miniSigma1 * vMini1 + miniSigma2 * vMini2) / wSum;
  return sanitizeState(vec4f(totalSigma, totalTemp, totalVel.x, totalVel.y), vec4f(0.0, 1.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_init(@builtin(global_invocation_id) id: vec3u) {
  let dims = textureDimensions(uOutTidal);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2f(id.xy) + vec2f(0.5)) / vec2f(dims);
  let fieldHalfSize = max(u.bridge_outer_half_t.z, 1.0);
  let posRot = (uv * 2.0 - 1.0) * fieldHalfSize;
  textureStore(uOutTidal, vec2i(id.xy), initFluidState(posRot));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let dims = textureDimensions(uOutTidal);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }

  let uv = (vec2f(id.xy) + vec2f(0.5)) / vec2f(dims);
  let fieldHalfSize = max(u.bridge_outer_half_t.z, 1.0);
  let invSpan = 1.0 / (2.0 * fieldHalfSize);
  let posRot = (uv * 2.0 - 1.0) * fieldHalfSize;

  let dtIn = u.dt_reset_roche.x;
  let doReset = u.dt_reset_roche.y > 0.5;
  if (doReset || dtIn <= 1e-6) {
    textureStore(uOutTidal, vec2i(id.xy), initFluidState(posRot));
    return;
  }

  let d = max(u.sep_q_omega_dens.x, 1.4);
  let q = clamp(u.sep_q_omega_dens.y, 0.05, 1.0);
  let omega = u.sep_q_omega_dens.z;
  let diskDensity = max(u.sep_q_omega_dens.w, 0.0);
  let bridgeIntensity = max(u.bridge_outer_half_t.x, 0.0);
  let diskOuterRadius = u.bridge_outer_half_t.y;
  let rocheL1 = u.dt_reset_roche.z;
  let rocheL2 = u.dt_reset_roche.w;
  let rCavity = u.cav_ringdown_pad.x;
  let ringdown = u.cav_ringdown_pad.y;

  let m1 = 1.0 / (1.0 + q);
  let m2 = q / (1.0 + q);
  let c1 = vec2f(-m2 * d, 0.0);
  let c2 = vec2f(m1 * d, 0.0);
  let rCav = max(rCavity, d * 1.5);
  let rOuter = max(diskOuterRadius, rCav + 4.0);

  // Convert frame dt (seconds) to geometric orbital time units (~15 M per sec, CFL-clamped)
  let dtFluid = clamp(dtIn * 14.0, 0.01, 0.42);
  let texelUv = vec2f(1.0) / vec2f(dims);
  let cellWorld = (2.0 * fieldHalfSize) * texelUv.x;

  // 1. RK2 Midpoint Semi-Lagrangian Advection in the co-rotating binary frame
  let curState = textureSampleLevel(uPrevTidal, sLinear, uv, 0.0);
  let uCorot0 = vec2f(curState.b - omega * posRot.y, curState.a + omega * posRot.x);
  let midPos = posRot - 0.5 * dtFluid * uCorot0;
  let midUv = clamp(midPos * invSpan + 0.5, vec2f(0.002), vec2f(0.998));
  let midSample = textureSampleLevel(uPrevTidal, sLinear, midUv, 0.0);
  let uCorotMid = vec2f(midSample.b - omega * midPos.y, midSample.a + omega * midPos.x);

  let prevPos = posRot - dtFluid * uCorotMid;
  let prevUv = clamp(prevPos * invSpan + 0.5, vec2f(0.002), vec2f(0.998));
  let adv = textureSampleLevel(uPrevTidal, sLinear, prevUv, 0.0);

  // 2. Eulerian 4-neighbor gradients at departure/current grid for pressure, viscosity & shocks
  let ppx = textureSampleLevel(uPrevTidal, sLinear, clamp(uv + vec2f(texelUv.x, 0.0), vec2f(0.002), vec2f(0.998)), 0.0);
  let pmx = textureSampleLevel(uPrevTidal, sLinear, clamp(uv - vec2f(texelUv.x, 0.0), vec2f(0.002), vec2f(0.998)), 0.0);
  let ppy = textureSampleLevel(uPrevTidal, sLinear, clamp(uv + vec2f(0.0, texelUv.y), vec2f(0.002), vec2f(0.998)), 0.0);
  let pmy = textureSampleLevel(uPrevTidal, sLinear, clamp(uv - vec2f(0.0, texelUv.y), vec2f(0.002), vec2f(0.998)), 0.0);

  let inv2Cell = 1.0 / max(2.0 * cellWorld, 1e-3);
  let sigma = adv.r;
  let temp = clamp(adv.g, 0.8, 3.2);

  // Barotropic ideal-gas pressure gradient -c_s0^2(r) * grad(Sigma * T) / Sigma (no double T^2)
  let rCom = length(posRot);
  let cs2Center = 0.018 / max(sqrt(max(rCom, 1.5)), 1.0);
  let pPx = ppx.r * clamp(ppx.g, 0.8, 3.2);
  let pMx = pmx.r * clamp(pmx.g, 0.8, 3.2);
  let pPy = ppy.r * clamp(ppy.g, 0.8, 3.2);
  let pMy = pmy.r * clamp(pmy.g, 0.8, 3.2);
  let gradP = vec2f(pPx - pMx, pPy - pMy) * inv2Cell;
  let pressGate = smoothstep(0.01, 0.12, sigma);
  let accPress = -cs2Center * pressGate * gradP / max(sigma, 0.14);

  // Resolution- and FPS-independent Shakura-Sunyaev alpha-viscosity (2D CFL clamp <= 0.20)
  let lapVel = (ppx.ba + pmx.ba + ppy.ba + pmy.ba - 4.0 * curState.ba);
  let invCell2 = 1.0 / max(cellWorld * cellWorld, 1e-4);
  let nuPhys = 0.0050 + 0.0033 * clamp(bridgeIntensity, 0.0, 2.0);
  let alphaVisc = min(nuPhys * dtFluid * invCell2, 0.20);

  // Live two-body Paczynski-Wiita binary gravitational acceleration (reuse dVec1/dVec2/r1/r2)
  let dVec1 = posRot - c1;
  let dVec2 = posRot - c2;
  let r1 = length(dVec1);
  let r2 = length(dVec2);
  let accGrav = evalBinaryGravityFromOffsets(dVec1, dVec2, r1, r2, m1, m2);

  // Exact basis rotation of inertial-velocity components into the next rotating frame:
  // A_rot(t + dt) = R(+omega * dt) A_rot(t)
  let dTheta = omega * dtFluid;
  let cTh = cos(dTheta);
  let sTh = sin(dTheta);
  var vNext = vec2f(
    adv.b * cTh - adv.a * sTh,
    adv.b * sTh + adv.a * cTh
  );

  // Post-merger ringdown outward shock impulse
  if (ringdown > 0.01 && rCom < d * 2.2) {
    let wave = ringdown * exp(-rCom / max(d * 1.4, 1.5));
    let radOut = posRot / max(rCom, 0.25);
    vNext += radOut * (0.28 * wave * dtFluid);
  }

  vNext += (accGrav + accPress) * dtFluid + alphaVisc * lapVel;

  // Compressible velocity divergence div(u_corot) = dv_lab/dx + dv_lab/dy
  let divU = ((ppx.b - pmx.b) + (ppy.a - pmy.a)) * inv2Cell;
  let lapSigma = (ppx.r + pmx.r + ppy.r + pmy.r - 4.0 * curState.r);
  let alphaDiff = min(0.0039 * dtFluid * invCell2, 0.20);

  // Compressible continuity update + CFL-bounded resolution-independent shock-capturing diffusion
  var sigmaNext = sigma * exp(clamp(-divU * dtFluid, -0.32, 0.32)) + alphaDiff * lapSigma;

  // Inner black hole horizon absorption sinks + mini-disk angular momentum replenishment
  let sink1 = smoothstep(0.58 * m1, 1.48 * m1, r1);
  let sink2 = smoothstep(0.58 * m2, 1.48 * m2, r2);
  sigmaNext *= sink1 * sink2;

  // Mild viscous-compression & shock heating + radiative cooling toward local equilibrium
  let compress = max(-divU, 0.0);
  let shearMag = length(ppx.ba - pmx.ba) + length(ppy.ba - pmy.ba);
  let shockHeat = clamp(0.65 * compress + 1.45 * compress * compress + 0.22 * shearMag, 0.0, 1.35);
  let ringdownHeat = ringdown * exp(-rCom / max(d * 1.8, 1.5)) * 0.95;

  let tEq = 1.0 + 0.28 * smoothstep(rCav * 1.2, rCav * 0.5, rCom);
  var tempNext = mix(temp, tEq, clamp(dtFluid * 0.45, 0.02, 0.28));
  tempNext += (shockHeat + ringdownHeat) * dtFluid * 1.35;

  // Lazily evaluate initFluidState(posRot) only in reservoir/rim/mini-disk feed zones
  var eqInit = vec4f(0.0, 1.0, 0.0, 0.0);
  var hasEqInit = false;

  // Outer CBD mass reservoir sponge (replenishes accreted mass cleanly at 0.78..1.05 * rOuter)
  if (diskDensity > 0.001) {
    let outerFeed = smoothstep(rOuter * 0.74, rOuter * 0.96, rCom)
                  * (1.0 - smoothstep(rOuter * 0.96, rOuter * 1.10, rCom));
    let rimSeedZone = smoothstep(rCav * 0.95, rCav * 1.15, rCom)
                    * (1.0 - smoothstep(rCav * 1.15, rCav * 1.55, rCom));
    let feedRate = clamp((outerFeed * 0.35 + rimSeedZone * 0.06) * dtFluid, 0.0, 0.45);
    if (feedRate > 1e-5 || outerFeed > 1e-5) {
      eqInit = initFluidState(posRot);
      hasEqInit = true;
      sigmaNext = mix(sigmaNext, eqInit.r, feedRate);
      let velBlend = clamp(outerFeed * 0.55 * dtFluid, 0.0, 0.55);
      vNext = mix(vNext, eqInit.ba, velBlend);
    }
  }

  // Cavity-interior control via bridgeIntensity (maintains vacuum / tunable tidal feeding)
  let inCavity = 1.0 - smoothstep(rCav * 0.78, rCav * 1.06, rCom);
  if (bridgeIntensity <= 0.001) {
    sigmaNext *= (1.0 - inCavity);
  } else {
    // Keep mini-disks inside Eggleton Roche lobes energized from tidal inflow shocks
    let rOut1 = max(1.75 * m1 + 0.45, min(0.84 * max(rocheL1, 0.5), 0.45 * d));
    let rOut2 = max(1.75 * m2 + 0.35, min(0.84 * max(rocheL2, 0.35), 0.44 * d));
    let miniZone1 = smoothstep(0.85 * m1, 1.55 * m1, r1) * (1.0 - smoothstep(rOut1 * 0.72, rOut1 * 1.05, r1));
    let miniZone2 = smoothstep(0.85 * m2, 1.55 * m2, r2) * (1.0 - smoothstep(rOut2 * 0.72, rOut2 * 1.05, r2));
    let miniZone = max(miniZone1, miniZone2);
    if (miniZone > 0.01) {
      if (!hasEqInit) {
        eqInit = initFluidState(posRot);
        hasEqInit = true;
      }
      let feedM = clamp(miniZone * 0.14 * dtFluid * clamp(bridgeIntensity, 0.2, 2.0), 0.0, 0.25);
      sigmaNext = mix(sigmaNext, eqInit.r, feedM);
      vNext = mix(vNext, eqInit.ba, feedM * 0.85);
    }
    let cavDrain = mix(0.42, 0.14, clamp(bridgeIntensity * 0.5, 0.0, 1.0));
    sigmaNext *= exp(-cavDrain * inCavity * (1.0 - miniZone) * dtFluid);
  }

  // Outer domain boundary sponge (zero outflow reflection)
  let edgeSponge = 1.0 - smoothstep(rOuter * 0.94, rOuter * 1.12, rCom);
  sigmaNext *= edgeSponge;
  if (diskDensity <= 0.001) {
    sigmaNext *= inCavity;
  }

  let outState = sanitizeState(vec4f(sigmaNext, tempNext, vNext.x, vNext.y), vec4f(0.0, 1.0, 0.0, 0.0));
  textureStore(uOutTidal, vec2i(id.xy), outState);
}
