struct TdeParticleUniforms {
  kerr_beta_phase : vec4f, // (spin, rPlus, rpVis, tdePhase)
  ecc_tilt_dt_spd : vec4f, // (ecc, streamTiltRad, dtSim, flowSpeed)
  core_pos_rad    : vec4f, // (coreWorldPos.xyz, coreRadiusVis)
  shock_pos_temp  : vec4f, // (shockWorldPos.xyz, diskTemp)
  vol_bounds_n    : vec4f, // (volHalfXZ, volHalfY, f32(particleCount), beta)
  flags_pad       : vec4f, // (precessRadVis, streamDensity, shockIntensity, simTime)
};

struct TdeParticle {
  pos_mass : vec4f, // xyz = world pos, w = parcel mass
  vel_temp : vec4f, // xyz = world velocity (units of c), w = temperature K
  aux      : vec4f, // x = streamFlavor (0=bound, 1=tail, 2=core), y = shockHeat, z = seedParam, w = age
};

@group(0) @binding(0) var<uniform> u: TdeParticleUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<TdeParticle>;
@group(0) @binding(2) var uPrevDebrisDT: texture_3d<f32>;
@group(0) @binding(3) var uPrevDebrisVel: texture_3d<f32>;
@group(0) @binding(4) var sClamp: sampler;

const PI  : f32 = 3.14159265359;
const TAU : f32 = 6.28318530718;

fn pcgHash(vIn: u32) -> u32 {
  var state = vIn * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand01(idx: u32, salt: u32) -> f32 {
  let h = pcgHash(idx ^ (salt * 0x9e3779b9u));
  return f32(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

fn rotateTiltX(v: vec3f, angleRad: f32) -> vec3f {
  let c = cos(angleRad);
  let s = sin(angleRad);
  return vec3f(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
}

fn isBadFloat(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn seedParticle(idx: u32, seedJitter: f32) -> TdeParticle {
  let spin = clamp(u.kerr_beta_phase.x, 0.0, 0.998);
  let rPlus = max(u.kerr_beta_phase.y, 1.0);
  let rpVis = max(u.kerr_beta_phase.z, rPlus * 1.5);
  let phase = clamp(u.kerr_beta_phase.w, 0.02, 1.0);
  let ecc = clamp(u.ecc_tilt_dt_spd.x, 0.42, 0.88);
  let tilt = u.ecc_tilt_dt_spd.y;
  let beta = max(u.vol_bounds_n.w, 0.4);
  let semiL = rpVis * (1.0 + ecc);

  let u0 = fract(rand01(idx, 11u) + seedJitter * 0.61803399);
  let u1 = rand01(idx, 23u);
  let u2 = rand01(idx, 37u);
  let u3 = rand01(idx, 53u);
  let u4 = rand01(idx, 71u);
  let u5 = rand01(idx, 89u);

  // Box-Muller transverse cross-section scatter in local orbital plane
  let gaussR = sqrt(-2.0 * log(max(u2, 1e-4)));
  let gaussA = u3 * TAU;
  let g1 = gaussR * cos(gaussA);
  let g2 = gaussR * sin(gaussA);

  var posLocal = vec3f(0.0);
  var velLocal = vec3f(0.0);
  var mass : f32 = 1.0;
  var tempK : f32 = 10000.0;
  var flavor : f32 = 0.0;
  var shockHeat : f32 = 0.0;

  let rPeriEff = max(rpVis, rPlus * 1.5);
  // Physical precession angle in radians passed from Physics.js/physics.rs (synchronized with u.shockPosConsts)
  let fallbackPrecess = clamp(0.32 + 0.0115 * clamp((180.0 / PI) * ((6.0 * PI) / rPeriEff) * (1.0 - (4.0 * spin) / (3.0 * sqrt(rPeriEff))), 8.0, 170.0), 0.35, 2.25);
  let precessRad = select(fallbackPrecess, clamp(u.flags_pad.x, 0.35, 2.25), u.flags_pad.x > 0.01);

  if (u0 < 0.62) {
    // 62% Bound returning elliptical debris stream wrapping past pericenter and self-intersecting (prograde around +Y)
    flavor = 0.0;
    let isSecondWrap = (u0 > 0.32) && (phase > 0.16);
    let phiOrb = mix(2.65, -2.85, u1);
    let phi = phiOrb - select(0.0, precessRad, isSecondWrap);
    let denom = max(1.0 + ecc * cos(phiOrb), 0.18);
    let rOrb = clamp(semiL / denom, rPlus * 1.18, 32.0);

    let wTrans = 0.34 + 0.044 * rOrb + 0.28 * phase;
    let hVert = 0.20 + 0.028 * rOrb + 0.20 * phase;
    let cPhi = cos(phi);
    let sPhi = sin(phi);
    let radialDir = vec3f(cPhi, 0.0, sPhi);
    let tangDir = vec3f(sPhi, 0.0, -cPhi);

    // Vis-viva Kerr orbital velocity along precessing prograde ellipse (decreasing phiOrb):
    // v_r = -v_phi * e sin(phiOrb) / (1 + e cos(phiOrb))
    let vUnit = sqrt(1.0 / max(semiL * 0.85, 0.6));
    let vOrbRaw = vUnit * (-ecc * sin(phiOrb) * radialDir + (1.0 + ecc * cos(phiOrb)) * tangDir);
    let speed = clamp(length(vOrbRaw), 0.04, 0.66);
    velLocal = (vOrbRaw / max(length(vOrbRaw), 1e-5)) * speed;

    posLocal = (rOrb + g1 * wTrans * 0.52) * radialDir + vec3f(0.0, g2 * hVert * 0.48, 0.0);

    // Phase growth mask so early TDE fills incoming core->pericenter first, later TDE completes loop
    let arcGrowth = select(
      smoothstep(-0.35, 0.45, 2.8 - phi),
      smoothstep(0.16, 0.42, phase),
      isSecondWrap
    );
    mass = mix(0.65, 1.35, u4) * arcGrowth;
    let prox = clamp(rpVis / max(rOrb, rpVis * 0.7), 0.25, 1.85);
    tempK = u.shock_pos_temp.w * (0.68 + 0.56 * prox);
    shockHeat = select(0.0, 0.22 * smoothstep(0.25, 0.70, phase), isSecondWrap && abs(phiOrb + 2.2) < 0.75);
  } else if (u0 < 0.88) {
    // 26% Unbound hyperbolic escaping tail ejected outward after pericenter passage (prograde)
    flavor = 1.0;
    let phiTail = mix(-0.18, 2.15, pow(u1, 0.82));
    let denomT = max(1.0 + 1.18 * ecc * cos(phiTail * 0.68), 0.14);
    let rOrb = clamp((rpVis * 1.12 * (1.0 + ecc)) / denomT, rpVis * 0.98, 33.0);
    let phiWorld = 1.92 - phiTail;
    let cPhi = cos(phiWorld);
    let sPhi = sin(phiWorld);
    let radialDir = vec3f(cPhi, 0.0, sPhi);
    let tangDir = vec3f(sPhi, 0.0, -cPhi);

    let vMag = clamp(sqrt(1.65 / max(rOrb, 1.5)), 0.05, 0.62);
    velLocal = normalize(tangDir * 0.78 + radialDir * 0.62) * vMag;

    let wTail = 0.36 + 0.050 * rOrb;
    let hTail = 0.22 + 0.025 * rOrb;
    posLocal = (rOrb + g1 * wTail * 0.50) * radialDir + vec3f(0.0, g2 * hTail * 0.45, 0.0);
    mass = mix(0.45, 0.95, u4) * smoothstep(0.10, 0.38, phase);
    tempK = mix(9200.0, 4800.0, smoothstep(rpVis, 28.0, rOrb));
    shockHeat = 0.0;
  } else {
    // 12% Roche-disrupted stellar core & tidal throat stream around corePos
    flavor = 2.0;
    let coreWorld = u.core_pos_rad.xyz;
    let coreLocal = rotateTiltX(coreWorld, -tilt);
    let coreRad = max(u.core_pos_rad.w, 0.25);
    let dirBh = normalize(-coreLocal + vec3f(1e-5, 0.0, 0.0));
    let stretch = 1.0 + 1.1 * min(beta, 3.0) * smoothstep(0.05, 0.45, phase);

    let th = u1 * TAU;
    let perpA = vec3f(-dirBh.z, 0.0, dirBh.x);
    let offset = dirBh * ((u5 - 0.5) * 2.2 * coreRad * stretch)
               + perpA * (cos(th) * abs(g1) * 0.42 * coreRad)
               + vec3f(0.0, sin(th) * abs(g2) * 0.42 * coreRad, 0.0);
    posLocal = coreLocal + offset;

    let rCore = max(length(coreLocal), rPlus * 1.4);
    let vCore = clamp(sqrt(1.0 / rCore), 0.05, 0.60);
    let tanCore = normalize(vec3f(coreLocal.z, 0.0, -coreLocal.x) + dirBh * 0.35);
    velLocal = tanCore * vCore;

    let coreFade = 1.0 - smoothstep(0.45, 0.92, phase);
    mass = mix(0.55, 1.15, u4) * max(coreFade, 0.20);
    tempK = mix(11500.0, 6800.0, clamp(abs(g1), 0.0, 1.0));
    shockHeat = 0.0;
  }

  var p: TdeParticle;
  p.pos_mass = vec4f(rotateTiltX(posLocal, tilt), max(mass, 0.0));
  p.vel_temp = vec4f(rotateTiltX(velLocal, tilt), clamp(tempK, 3500.0, 38000.0));
  p.aux = vec4f(flavor, shockHeat, u1, u4);
  return p;
}

// 3D Kerr-Paczynski-Wiita + Lense-Thirring frame-dragging geodesic/orbital acceleration
fn evalKerrParticleAccel(pos: vec3f, vel: vec3f, spin: f32, rPlus: f32) -> vec3f {
  let r2 = dot(pos, pos);
  let r = sqrt(max(r2, 1e-6));
  let rEff = max(r - 0.72 * rPlus, 0.45);
  let invR = 1.0 / r;
  let invR2 = 1.0 / max(rEff * rEff, 0.20);

  // Radial effective Kerr-PW attraction (drives strong relativistic apsidal precession!)
  var acc = -(pos * invR) * invR2;

  // Gravitomagnetic Lense-Thirring frame dragging around +Y spin axis:
  // a_LT = (2a / r^3) * (v x J_hat - 3*(y/r)*(v x r_hat))
  if (spin > 0.001) {
    let r3 = max(r2 * r, 1.5);
    let jHat = vec3f(0.0, 1.0, 0.0);
    let vCrossJ = cross(vel, jHat);
    let vCrossR = cross(vel, pos * invR);
    let yOverR = pos.y * invR;
    acc += (2.0 * spin / r3) * (vCrossJ - (2.5 * yOverR) * vCrossR);
  }
  return acc;
}

@compute @workgroup_size(128, 1, 1)
fn cs_init(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  let count = arrayLength(&particles);
  if (idx >= count) {
    return;
  }
  particles[idx] = seedParticle(idx, 0.0);
}

@compute @workgroup_size(128, 1, 1)
fn cs_step(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  let count = arrayLength(&particles);
  if (idx >= count) {
    return;
  }

  var p = particles[idx];
  let dtSim = clamp(u.ecc_tilt_dt_spd.z * max(u.ecc_tilt_dt_spd.w, 0.05), 0.0, 0.25);
  if (dtSim <= 1e-6) {
    return;
  }

  let spin = clamp(u.kerr_beta_phase.x, 0.0, 0.998);
  let rPlus = max(u.kerr_beta_phase.y, 1.0);
  let volHalfXZ = max(u.vol_bounds_n.x, 10.0);
  let volHalfY = max(u.vol_bounds_n.y, 4.0);
  let shockInt = max(u.flags_pad.z, 0.0);
  let simTime = u.flags_pad.w;

  var pos = p.pos_mass.xyz;
  var vel = p.vel_temp.xyz;
  var mass = p.pos_mass.w;
  var tempK = p.vel_temp.w;
  var shockHeat = p.aux.y;

  let badState = isBadFloat(pos.x) || isBadFloat(pos.y) || isBadFloat(pos.z) ||
                 isBadFloat(vel.x) || isBadFloat(vel.y) || isBadFloat(vel.z) ||
                 (mass < 0.002);
  let rNow = length(pos);
  let outOfBounds = (rNow < rPlus * 1.10) ||
                    (abs(pos.x) > volHalfXZ * 0.98) ||
                    (abs(pos.z) > volHalfXZ * 0.98) ||
                    (abs(pos.y) > volHalfY * 0.98);

  if (badState || outOfBounds) {
    particles[idx] = seedParticle(idx, fract(simTime * 0.37 + p.aux.w));
    return;
  }

  // Symplectic RK2 Kerr integration step
  let a1 = evalKerrParticleAccel(pos, vel, spin, rPlus);
  let posMid = pos + 0.5 * dtSim * vel;
  let velMid = vel + 0.5 * dtSim * a1;
  let a2 = evalKerrParticleAccel(posMid, velMid, spin, rPlus);

  pos += dtSim * velMid;
  vel += dtSim * a2;

  let vMag = length(vel);
  if (vMag > 0.72) {
    vel *= (0.72 / vMag);
  }

  // Emergent Self-Intersection Nozzle Shock via O(1) lookup against splatted voxel velocity field
  let uvw = vec3f(
    pos.x / (2.0 * volHalfXZ) + 0.5,
    pos.y / (2.0 * volHalfY) + 0.5,
    pos.z / (2.0 * volHalfXZ) + 0.5
  );
  if (all(uvw >= vec3f(0.01)) && all(uvw <= vec3f(0.99))) {
    let voxDT = textureSampleLevel(uPrevDebrisDT, sClamp, uvw, 0.0);
    let voxVel = textureSampleLevel(uPrevDebrisVel, sClamp, uvw, 0.0);
    let localDens = voxDT.r;
    if (localDens > 0.08 && length(pos) > rPlus * 1.45) {
      let dvRel = vel - voxVel.xyz;
      let vRel = length(dvRel);
      if (vRel > 0.12) {
        let colRate = smoothstep(0.12, 0.45, vRel) * smoothstep(0.08, 0.75, localDens);
        let shockBump = colRate * vRel * vRel * 4.5 * (0.4 + 0.6 * clamp(shockInt, 0.0, 2.0));
        shockHeat = clamp(shockHeat + shockBump * dtSim * 3.2, 0.0, 2.2);
        tempK = mix(tempK, u.shock_pos_temp.w * 2.1 + 12000.0, clamp(colRate * dtSim * 1.8, 0.0, 0.35));
        // Gentle inelastic circularization momentum exchange during crossing streams
        vel = mix(vel, voxVel.xyz, clamp(colRate * dtSim * 0.45, 0.0, 0.12));
      }
    }
  }

  // Radiative cooling toward baseline radial tidal heating
  shockHeat *= exp(-dtSim * 0.85);
  let rNext = max(length(pos), rPlus * 1.2);
  let eqTemp = clamp(u.shock_pos_temp.w * clamp(4.5 / rNext, 0.45, 1.65), 4200.0, 24000.0);
  tempK = mix(tempK, eqTemp, clamp(dtSim * 0.35, 0.0, 0.15));

  p.pos_mass = vec4f(pos, mass);
  p.vel_temp = vec4f(vel, clamp(tempK, 3500.0, 38000.0));
  p.aux = vec4f(p.aux.x, shockHeat, p.aux.z, fract(p.aux.w + dtSim * 0.15));
  particles[idx] = p;
}
