const MAX_HDR_RADIANCE : f32 = 50000.0;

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

fn sanitizeHdr(c: vec3f) -> vec3f {
  return clamp(sanitizeVec3Zero(c), vec3f(0.0), vec3f(MAX_HDR_RADIANCE));
}

struct CinemaAccumUniforms {
  width: u32,
  height: u32,
  reset_flag: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> u: CinemaAccumUniforms;
@group(0) @binding(1) var uSceneTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> accumBuf: array<vec4f>;
@group(0) @binding(3) var uOutTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.width || gid.y >= u.height) {
    return;
  }

  let coord = vec2i(gid.xy);
  let sampleRgb = sanitizeHdr(textureLoad(uSceneTex, coord, 0).rgb);
  let idx = gid.y * u.width + gid.x;

  var acc: vec4f;
  if (u.reset_flag != 0u) {
    acc = vec4f(sampleRgb, 1.0);
  } else {
    let prev = accumBuf[idx];
    let prevRgb = max(sanitizeVec3Zero(prev.rgb), vec3f(0.0));
    let prevCount = select(prev.a, 0.0, isBadFloat(prev.a) || prev.a < 0.0);
    acc = vec4f(prevRgb + sampleRgb, prevCount + 1.0);
  }

  accumBuf[idx] = acc;

  let resolved = clamp(acc.rgb / max(acc.a, 1.0), vec3f(0.0), vec3f(MAX_HDR_RADIANCE));
  textureStore(uOutTex, coord, vec4f(resolved, 1.0));
}
