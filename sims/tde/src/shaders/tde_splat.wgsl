struct TdeParticleUniforms {
  kerr_beta_phase : vec4f, // (spin, rPlus, rpVis, tdePhase)
  ecc_tilt_dt_spd : vec4f, // (ecc, streamTiltRad, dtSim, flowSpeed)
  core_pos_rad    : vec4f, // (coreWorldPos.xyz, coreRadiusVis)
  shock_pos_temp  : vec4f, // (shockWorldPos.xyz, diskTemp)
  vol_bounds_n    : vec4f, // (volHalfXZ, volHalfY, f32(particleCount), beta)
  flags_pad       : vec4f, // (swallowedDirect, streamDensity, shockIntensity, simTime)
};

struct TdeParticle {
  pos_mass : vec4f,
  vel_temp : vec4f,
  aux      : vec4f,
};

@group(0) @binding(0) var<uniform> u: TdeParticleUniforms;
@group(0) @binding(1) var<storage, read> particles: array<TdeParticle>;
@group(0) @binding(2) var<storage, read_write> splatAccum: array<atomic<u32>>;
@group(0) @binding(3) var uOutDebrisDT: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var uOutDebrisVel: texture_storage_3d<rgba16float, write>;

const GRID_X : u32 = 128u;
const GRID_Y : u32 = 48u;
const GRID_Z : u32 = 128u;
const TOTAL_VOXELS : u32 = 128u * 48u * 128u;
const FP_SCALE : f32 = 512.0;

@compute @workgroup_size(256, 1, 1)
fn cs_clear_splat(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= TOTAL_VOXELS) {
    return;
  }
  let base = v * 8u;
  for (var c: u32 = 0u; c < 8u; c++) {
    atomicStore(&splatAccum[base + c], 0u);
  }
}

@compute @workgroup_size(128, 1, 1)
fn cs_splat_particles(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  let count = arrayLength(&particles);
  if (idx >= count) {
    return;
  }

  let p = particles[idx];
  let mass = p.pos_mass.w;
  if (mass <= 0.001) {
    return;
  }

  let volHalfXZ = max(u.vol_bounds_n.x, 10.0);
  let volHalfY = max(u.vol_bounds_n.y, 4.0);
  let uvw = vec3f(
    p.pos_mass.x / (2.0 * volHalfXZ) + 0.5,
    p.pos_mass.y / (2.0 * volHalfY) + 0.5,
    p.pos_mass.z / (2.0 * volHalfXZ) + 0.5
  );
  if (any(uvw <= vec3f(0.01)) || any(uvw >= vec3f(0.99))) {
    return;
  }

  let gridCoord = uvw * vec3f(f32(GRID_X), f32(GRID_Y), f32(GRID_Z)) - vec3f(0.5);
  let i0 = clamp(vec3i(floor(gridCoord)), vec3i(0), vec3i(i32(GRID_X) - 2, i32(GRID_Y) - 2, i32(GRID_Z) - 2));
  let f = clamp(gridCoord - vec3f(i0), vec3f(0.0), vec3f(1.0));

  let tempNorm = clamp(p.vel_temp.w / 12000.0, 0.15, 4.0);
  let shock = clamp(p.aux.y, 0.0, 2.5);
  let velShift = clamp(p.vel_temp.xyz, vec3f(-0.75), vec3f(0.75)) + vec3f(1.0);
  let v2 = clamp(dot(p.vel_temp.xyz, p.vel_temp.xyz), 0.0, 0.60);
  let tailFlag = select(0.0, 1.0, abs(p.aux.x - 1.0) < 0.25);

  // 2x2x2 trilinear scatter across neighboring voxels
  for (var dz: i32 = 0; dz < 2; dz++) {
    let wz = select(1.0 - f.z, f.z, dz == 1);
    let vz = u32(i0.z + dz);
    for (var dy: i32 = 0; dy < 2; dy++) {
      let wy = select(1.0 - f.y, f.y, dy == 1);
      let vy = u32(i0.y + dy);
      for (var dx: i32 = 0; dx < 2; dx++) {
        let wx = select(1.0 - f.x, f.x, dx == 1);
        let vx = u32(i0.x + dx);
        let w = mass * wx * wy * wz;
        let wFp = w * FP_SCALE;
        let qMass = u32(clamp(round(wFp), 0.0, 65535.0));
        if (qMass > 0u) {
          let vox = (vz * GRID_Y + vy) * GRID_X + vx;
          let base = vox * 8u;
          atomicAdd(&splatAccum[base + 0u], qMass);
          atomicAdd(&splatAccum[base + 1u], u32(round(wFp * tempNorm)));
          atomicAdd(&splatAccum[base + 2u], u32(round(wFp * shock)));
          atomicAdd(&splatAccum[base + 3u], u32(round(wFp * velShift.x)));
          atomicAdd(&splatAccum[base + 4u], u32(round(wFp * velShift.y)));
          atomicAdd(&splatAccum[base + 5u], u32(round(wFp * velShift.z)));
          atomicAdd(&splatAccum[base + 6u], u32(round(wFp * v2)));
          atomicAdd(&splatAccum[base + 7u], u32(round(wFp * tailFlag)));
        }
      }
    }
  }
}

@compute @workgroup_size(4, 4, 4)
fn cs_resolve_voxels(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= GRID_X || id.y >= GRID_Y || id.z >= GRID_Z) {
    return;
  }

  let vox = (id.z * GRID_Y + id.y) * GRID_X + id.x;
  let base = vox * 8u;
  let massFp = atomicLoad(&splatAccum[base + 0u]);

  if (massFp == 0u) {
    textureStore(uOutDebrisDT, vec3i(id.xyz), vec4f(0.0, 0.0, 0.0, 0.0));
    textureStore(uOutDebrisVel, vec3i(id.xyz), vec4f(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let invMass = 1.0 / f32(massFp);
  let density = clamp((f32(massFp) / FP_SCALE) * 0.24, 0.0, 6.0);
  let tempNorm = clamp(f32(atomicLoad(&splatAccum[base + 1u])) * invMass, 0.2, 4.5);
  let shockHeat = clamp(f32(atomicLoad(&splatAccum[base + 2u])) * invMass, 0.0, 2.5);
  let vMean = clamp(
    vec3f(
      f32(atomicLoad(&splatAccum[base + 3u])) * invMass - 1.0,
      f32(atomicLoad(&splatAccum[base + 4u])) * invMass - 1.0,
      f32(atomicLoad(&splatAccum[base + 5u])) * invMass - 1.0
    ),
    vec3f(-0.75),
    vec3f(0.75)
  );
  let v2Mean = f32(atomicLoad(&splatAccum[base + 6u])) * invMass;
  let velDisp = clamp(max(v2Mean - dot(vMean, vMean), 0.0), 0.0, 0.65);
  let tailFrac = clamp(f32(atomicLoad(&splatAccum[base + 7u])) * invMass, 0.0, 1.0);
  let combinedShock = clamp(shockHeat + velDisp * 3.4 * smoothstep(0.04, 0.40, density), 0.0, 2.5);

  textureStore(uOutDebrisDT, vec3i(id.xyz), vec4f(density, tempNorm, combinedShock, tailFrac));
  textureStore(uOutDebrisVel, vec3i(id.xyz), vec4f(vMean, velDisp));
}
