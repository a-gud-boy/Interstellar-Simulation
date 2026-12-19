// @shader-f16-aliases
alias Half = f32;
alias Half3 = vec3<f32>;
alias Half4 = vec4<f32>;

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

struct BloomPrefilterUniforms {
  texelSize_thresh_knee : vec4f, // xy=texelSize, z=threshold, w=knee
  clampMax_pad          : vec4f, // x=clampMax
};

@group(0) @binding(0) var<uniform> u: BloomPrefilterUniforms;
@group(0) @binding(1) var uSrcTex: texture_2d<f32>;
@group(0) @binding(2) var sLinear: sampler;
@group(0) @binding(3) var uDstTex: texture_storage_2d<rgba16float, write>;

fn sanitizeSample(c: vec3f) -> Half3 {
  return Half3(clamp(sanitizeVec3Zero(c), vec3f(0.0), vec3f(u.clampMax_pad.x)));
}

fn luminance(c: Half3) -> Half {
  return dot(c, Half3(0.2126, 0.7152, 0.0722));
}

fn softKneeThreshold(color: Half3) -> Half3 {
  let thresh = Half(u.texelSize_thresh_knee.z);
  let kneeFrac = Half(u.texelSize_thresh_knee.w);
  let br = max(color.r, max(color.g, color.b));
  let knee = max(thresh * kneeFrac, Half(1e-4));
  let soft = clamp(br - thresh + knee, Half(0.0), Half(2.0) * knee);
  let softTerm = (soft * soft) / (Half(4.0) * knee + Half(1e-4));
  let contrib = max(softTerm, br - thresh) / max(br, Half(1e-4));
  return color * max(contrib, Half(0.0));
}

fn evalKarisTap(uv: vec2f) -> Half4 {
  let c = softKneeThreshold(sanitizeSample(textureSampleLevel(uSrcTex, sLinear, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb));
  let w = Half(1.0) / (Half(1.0) + luminance(c));
  return Half4(c * w, w);
}

// 1 thread per output pixel (4x fewer threads, zero shared memory & zero barrier)
// while keeping the exact 8x8 output tile contract for dispatch (dstW/8, dstH/8, 1).
@compute @workgroup_size(8, 8, 1)
fn cs_main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let dstDims = textureDimensions(uDstTex);
  let outCoord = wid.xy * vec2u(8u) + lid.xy;
  if (outCoord.x >= dstDims.x || outCoord.y >= dstDims.y) {
    return;
  }

  let baseUv = (vec2f(outCoord) + vec2f(0.5)) / vec2f(dstDims);
  let halfTex = u.texelSize_thresh_knee.xy * 0.5;
  let sum =
    evalKarisTap(baseUv + vec2f(-halfTex.x, -halfTex.y)) +
    evalKarisTap(baseUv + vec2f( halfTex.x, -halfTex.y)) +
    evalKarisTap(baseUv + vec2f(-halfTex.x,  halfTex.y)) +
    evalKarisTap(baseUv + vec2f( halfTex.x,  halfTex.y));
  let result = sum.rgb / max(sum.a, Half(1e-4));
  textureStore(uDstTex, outCoord, vec4f(vec3f(max(result, Half3(0.0))), 1.0));
}
