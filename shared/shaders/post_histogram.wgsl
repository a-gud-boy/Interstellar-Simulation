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

struct HistogramUniforms {
  dims_logRange : vec4f, // x=width, y=height, z=minLogLum (-10.0), w=invLogLumRange (1.0/18.0)
};

@group(0) @binding(0) var<uniform> u: HistogramUniforms;
@group(0) @binding(1) var uSceneTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> histogram: array<atomic<u32>, 256>;

var<workgroup> localHist: array<atomic<u32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn cs_main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  atomicStore(&localHist[lidx], 0u);
  workgroupBarrier();

  let width = u32(max(u.dims_logRange.x, 1.0));
  let height = u32(max(u.dims_logRange.y, 1.0));

  // 2x2 strided luminance histogram: 4x fewer texture loads & shared atomics
  // while preserving representative full-frame CDF weighting (even at small sizes).
  if (((gid.x | gid.y) & 1u) == 0u && gid.x < width && gid.y < height) {
    let raw = textureLoad(uSceneTex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    let rgb = max(sanitizeVec3Zero(raw), vec3f(0.0));
    let luma = dot(rgb, vec3f(0.2126, 0.7152, 0.0722));

    let minLogLum = u.dims_logRange.z;
    let invRange = u.dims_logRange.w;

    var bin : u32 = 0u;
    if (luma >= exp2(minLogLum)) {
      let t = clamp((log2(luma) - minLogLum) * invRange, 0.0, 1.0);
      bin = 1u + min(u32(t * 255.0), 254u);
    }

    let uv = (vec2f(f32(gid.x), f32(gid.y)) + vec2f(0.5)) / vec2f(f32(width), f32(height));
    let d = length(uv - vec2f(0.5));
    let weight = 1u + u32(round(2.0 * (1.0 - smoothstep(0.15, 0.65, d))));

    atomicAdd(&localHist[bin], weight);
  }

  workgroupBarrier();

  let binCount = atomicLoad(&localHist[lidx]);
  if (binCount > 0u) {
    atomicAdd(&histogram[lidx], binCount);
  }
}
