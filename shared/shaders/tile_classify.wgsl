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

struct TileClassifyUniforms {
  dims_maxTiles : vec4u, // x=width, y=height, z=tilesX, w=maxTiles
  thresholds    : vec4f, // x=contrastThresh, y=curvatureThresh, z=gradThresh, w=pad
};

struct DispatchIndirectArgs {
  x : atomic<u32>,
  y : u32,
  z : u32,
};

@group(0) @binding(0) var<uniform> u: TileClassifyUniforms;
@group(0) @binding(1) var uSceneTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> dispatchArgs: DispatchIndirectArgs;
@group(0) @binding(3) var<storage, read_write> tileWorklist: array<u32>;

var<workgroup> sTmRgb      : array<vec3f, 64>;
var<workgroup> sReduceMin  : array<f32, 64>;
var<workgroup> sReduceMax  : array<f32, 64>;
var<workgroup> sReduceGrad : array<f32, 64>;
var<workgroup> sReduceCurv : array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let dims = max(u.dims_maxTiles.xy, vec2u(1u));
  let px = min(wid.xy * 8u + lid.xy, dims - vec2u(1u));
  let idx = lid.y * 8u + lid.x;

  let raw = textureLoad(uSceneTex, vec2i(px), 0);
  let rgb = clamp(sanitizeVec3Zero(raw.rgb), vec3f(0.0), vec3f(50000.0));
  let tmRgb = rgb / (vec3f(1.0) + rgb);
  let lum = dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
  let tmLum = lum / (1.0 + lum);
  let curv = select(clamp(raw.a, 0.0, 1.0), 0.0, isBadFloat(raw.a));

  sTmRgb[idx] = tmRgb;
  workgroupBarrier();

  let rightIdx = lid.y * 8u + min(lid.x + 1u, 7u);
  let downIdx = min(lid.y + 1u, 7u) * 8u + lid.x;
  let localGrad = max(
    length(sTmRgb[rightIdx] - tmRgb),
    length(sTmRgb[downIdx] - tmRgb)
  );

  sReduceMin[idx] = tmLum;
  sReduceMax[idx] = tmLum;
  sReduceGrad[idx] = localGrad;
  sReduceCurv[idx] = curv;
  workgroupBarrier();

  for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
    if (idx < stride) {
      let peer = idx + stride;
      sReduceMin[idx] = min(sReduceMin[idx], sReduceMin[peer]);
      sReduceMax[idx] = max(sReduceMax[idx], sReduceMax[peer]);
      sReduceGrad[idx] = max(sReduceGrad[idx], sReduceGrad[peer]);
      sReduceCurv[idx] = max(sReduceCurv[idx], sReduceCurv[peer]);
    }
    workgroupBarrier();
  }

  if (idx == 0u) {
    let contrast = sReduceMax[0] - sReduceMin[0];
    let maxGrad = sReduceGrad[0];
    let maxCurv = sReduceCurv[0];
    let flagged =
      (u.thresholds.x > 0.0 && contrast >= u.thresholds.x) ||
      (u.thresholds.y > 0.0 && maxCurv >= u.thresholds.y) ||
      (u.thresholds.z > 0.0 && maxGrad >= u.thresholds.z);
    if (flagged && wid.x < u.dims_maxTiles.z) {
      let slot = atomicAdd(&dispatchArgs.x, 1u);
      let cap = min(u.dims_maxTiles.w, arrayLength(&tileWorklist));
      if (slot < cap) {
        tileWorklist[slot] = (wid.x & 0xFFFFu) | ((wid.y & 0xFFFFu) << 16u);
      }
    }
  }
}
