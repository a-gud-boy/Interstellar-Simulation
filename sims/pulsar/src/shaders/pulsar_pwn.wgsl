struct PwnSimUniforms {
  time_dt_spin_pwn : vec4f, // x=simTime, y=dt, z=spinVisualSpeed, w=pwnVisibility
  jet_lc_reset_pad : vec4f, // x=pwnJetPower, y=rLightCylVis, z=resetFlag, w=particleCount
};

struct PwnParticle {
  pos_age    : vec4f, // xyz=world pos, w=normalized age [0, 1)
  vel_energy : vec4f, // xyz=velocity, w=synchrotron energy
};

@group(0) @binding(0) var<uniform> u: PwnSimUniforms;
@group(0) @binding(1) var<storage, read_write> bParticles: array<PwnParticle>;
@group(0) @binding(2) var<storage, read_write> bSplat: array<atomic<u32>>;
@group(0) @binding(3) var uOutPwnVol: texture_storage_3d<rgba16float, write>;

const TAU    : f32 = 6.28318530718;
const GRID_X : u32 = 96u;
const GRID_Y : u32 = 32u;
const GRID_Z : u32 = 96u;
const HALF_Y : f32 = 2.4;

fn getPwnHalfXZ() -> f32 {
  let rLc = max(u.jet_lc_reset_pad.y, 3.0);
  return max(9.5, rLc * 2.45);
}

fn hash11(nIn: u32) -> f32 {
  var n = nIn * 747796405u + 2891336453u;
  n = ((n >> ((n >> 28u) + 4u)) ^ n) * 277803737u;
  n = (n >> 22u) ^ n;
  return f32(n) * (1.0 / 4294967296.0);
}

fn spawnParticle(idx: u32, phaseShift: f32) -> PwnParticle {
  let u1 = hash11(idx * 3u + 11u);
  let u2 = hash11(idx * 5u + 37u);
  let u3 = hash11(idx * 7u + 71u);

  let rLc = max(u.jet_lc_reset_pad.y, 3.0);
  let phi = (u1 + phaseShift) * TAU;
  let rStart = rLc * (0.92 + 0.22 * u2);
  let yOff = (u3 - 0.5) * 0.38;

  let cp = cos(phi);
  let sp = sin(phi);
  let pos = vec3f(rStart * cp, yOff, rStart * sp);

  let radialSpeed = 0.85 + 0.55 * u2;
  let tangSpeed = 0.55 / max(sqrt(rStart), 1.0);
  // Prograde around +Y matches Kerr ZAMO and crust spin: (+z, 0, -x) = (sp, 0, -cp)
  let vel = vec3f(cp * radialSpeed + sp * tangSpeed, (u3 - 0.5) * 0.14, sp * radialSpeed - cp * tangSpeed);

  var pt: PwnParticle;
  pt.pos_age = vec4f(pos, u2);
  pt.vel_energy = vec4f(vel, 0.75 + 0.65 * u1);
  return pt;
}

@compute @workgroup_size(128, 1, 1)
fn cs_init_pwn(@builtin(global_invocation_id) id: vec3u) {
  let count = u32(u.jet_lc_reset_pad.w);
  if (id.x >= count) {
    return;
  }
  let p = spawnParticle(id.x, 0.0);
  bParticles[id.x] = p;
}

@compute @workgroup_size(128, 1, 1)
fn cs_step_pwn(@builtin(global_invocation_id) id: vec3u) {
  let count = u32(u.jet_lc_reset_pad.w);
  if (id.x >= count) {
    return;
  }
  if (u.jet_lc_reset_pad.z > 0.5) {
    bParticles[id.x] = spawnParticle(id.x, u.time_dt_spin_pwn.x * 0.15);
    return;
  }

  var p = bParticles[id.x];
  let dt = clamp(u.time_dt_spin_pwn.y * (0.45 + 0.75 * u.time_dt_spin_pwn.z), 0.002, 0.06);
  var pos = p.pos_age.xyz;
  var age = p.pos_age.w + dt * 0.18;
  var vel = p.vel_energy.xyz;
  var eng = p.vel_energy.w;

  let rho2 = pos.x * pos.x + pos.z * pos.z;
  let rho = sqrt(max(rho2, 1e-6));
  let r = length(pos);
  let cAz = pos.x / rho;
  let sAz = pos.z / rho;

  // Relativistic striped wind termination shock outside light cylinder: r_ts = 1.18 * r_LC
  let rLc = max(u.jet_lc_reset_pad.y, 3.0);
  let rTs = rLc * 1.18;
  let pwnHalfXZ = getPwnHalfXZ();
  let dTs = (r - rTs) / max(0.11 * rTs, 0.35);
  let tsBand = exp(-min(dTs * dTs, 40.0));
  let accelOut = mix(0.65, -0.35, smoothstep(rTs * 0.89, rTs * 1.29, r));
  let rotForce = (0.55 + 0.25 * tsBand) / max(rho, 1.5);
  let vertRestore = -1.65 * pos.y;

  let radDir = vec3f(cAz, 0.0, sAz);
  let tanDir = vec3f(sAz, 0.0, -cAz);
  vel += (radDir * accelOut + tanDir * rotForce + vec3f(0.0, vertRestore, 0.0)) * dt;
  vel *= exp(-0.32 * dt);
  pos += vel * dt;

  // Compression amplification at termination shock + smooth outer fade
  eng = clamp(eng + tsBand * dt * 1.45 - 0.14 * dt, 0.1, 2.5);

  if (age >= 1.0 || r > pwnHalfXZ * 0.94 || abs(pos.y) > 2.3) {
    let nSeed = id.x + u32(u.time_dt_spin_pwn.x * 60.0);
    p = spawnParticle(nSeed, fract(u.time_dt_spin_pwn.x * 0.23));
    p.pos_age.w = 0.0;
    bParticles[id.x] = p;
    return;
  }

  p.pos_age = vec4f(pos, age);
  p.vel_energy = vec4f(vel, eng);
  bParticles[id.x] = p;
}

@compute @workgroup_size(128, 1, 1)
fn cs_clear_pwn(@builtin(global_invocation_id) id: vec3u) {
  let totalVox = GRID_X * GRID_Y * GRID_Z;
  if (id.x >= totalVox) {
    return;
  }
  let base = id.x * 2u;
  atomicStore(&bSplat[base], 0u);
  atomicStore(&bSplat[base + 1u], 0u);
}

@compute @workgroup_size(128, 1, 1)
fn cs_splat_pwn(@builtin(global_invocation_id) id: vec3u) {
  let count = u32(u.jet_lc_reset_pad.w);
  if (id.x >= count) {
    return;
  }
  let p = bParticles[id.x];
  let pos = p.pos_age.xyz;
  let pwnHalfXZ = getPwnHalfXZ();
  let normX = (pos.x / pwnHalfXZ) * 0.5 + 0.5;
  let normY = (pos.y / HALF_Y) * 0.5 + 0.5;
  let normZ = (pos.z / pwnHalfXZ) * 0.5 + 0.5;
  if (normX <= 0.01 || normX >= 0.99 || normY <= 0.02 || normY >= 0.98 || normZ <= 0.01 || normZ >= 0.99) {
    return;
  }

  let fx = normX * f32(GRID_X) - 0.5;
  let fy = normY * f32(GRID_Y) - 0.5;
  let fz = normZ * f32(GRID_Z) - 0.5;
  let ix = i32(floor(fx));
  let iy = i32(floor(fy));
  let iz = i32(floor(fz));
  let tx = fx - f32(ix);
  let ty = fy - f32(iy);
  let tz = fz - f32(iz);

  let pwnVisScale = clamp(u.time_dt_spin_pwn.w / 1.1, 0.15, 2.2);
  let jetEngScale = 0.72 + 0.28 * clamp(u.jet_lc_reset_pad.x, 0.0, 2.5);
  let ageFade = smoothstep(0.0, 0.12, p.pos_age.w) * (1.0 - smoothstep(0.65, 1.0, p.pos_age.w));
  let densW = 1024.0 * ageFade * pwnVisScale;
  let engW = 1024.0 * ageFade * pwnVisScale * jetEngScale * max(p.vel_energy.w, 0.0);

  for (var dz: i32 = 0; dz < 2; dz++) {
    let vz = iz + dz;
    if (vz < 0 || vz >= i32(GRID_Z)) { continue; }
    let wz = select(1.0 - tz, tz, dz == 1);
    for (var dy: i32 = 0; dy < 2; dy++) {
      let vy = iy + dy;
      if (vy < 0 || vy >= i32(GRID_Y)) { continue; }
      let wy = select(1.0 - ty, ty, dy == 1);
      for (var dx: i32 = 0; dx < 2; dx++) {
        let vx = ix + dx;
        if (vx < 0 || vx >= i32(GRID_X)) { continue; }
        let wx = select(1.0 - tx, tx, dx == 1);
        let w = wx * wy * wz;
        let qD = u32(max(w * densW, 0.0));
        let qE = u32(max(w * engW, 0.0));
        if (qD > 0u) {
          let vIdx = ((u32(vz) * GRID_Y + u32(vy)) * GRID_X + u32(vx)) * 2u;
          atomicAdd(&bSplat[vIdx], qD);
          atomicAdd(&bSplat[vIdx + 1u], qE);
        }
      }
    }
  }
}

@compute @workgroup_size(4, 4, 4)
fn cs_resolve_pwn(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= GRID_X || id.y >= GRID_Y || id.z >= GRID_Z) {
    return;
  }
  let vIdx = ((id.z * GRID_Y + id.y) * GRID_X + id.x) * 2u;
  let dSum = f32(atomicLoad(&bSplat[vIdx])) / 1024.0;
  let eSum = f32(atomicLoad(&bSplat[vIdx + 1u])) / 1024.0;

  let dens = clamp(dSum * 0.42, 0.0, 6.0);
  let energyAvg = select(0.0, clamp(eSum / max(dSum, 1e-4), 0.0, 3.0), dSum > 1e-4);
  textureStore(uOutPwnVol, vec3i(id), vec4f(dens, energyAvg, 0.0, 1.0));
}
