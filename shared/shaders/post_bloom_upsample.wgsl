// @shader-f16-aliases
alias Half = f32;
alias Half3 = vec3<f32>;
alias Half4 = vec4<f32>;

// xy=texelSize, z=filterRadius, w=mipWeight
@group(0) @binding(0) var<uniform> u: vec4f;
@group(0) @binding(1) var uLowTex: texture_2d<f32>;
@group(0) @binding(2) var uHighTex: texture_2d<f32>;
@group(0) @binding(3) var sLinear: sampler;
@group(0) @binding(4) var uDstTex: texture_storage_2d<rgba16float, write>;

fn sampleLow(uv: vec2f) -> Half3 {
  return Half3(textureSampleLevel(uLowTex, sLinear, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
  let dstDims = textureDimensions(uDstTex);
  if (gid.x >= dstDims.x || gid.y >= dstDims.y) {
    return;
  }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(dstDims);
  let d = u.xy * u.z;

  let a  = sampleLow(uv + vec2f(-d.x,  d.y));
  let b  = sampleLow(uv + vec2f( 0.0,  d.y));
  let c  = sampleLow(uv + vec2f( d.x,  d.y));

  let d1 = sampleLow(uv + vec2f(-d.x,  0.0));
  let e  = sampleLow(uv);
  let f  = sampleLow(uv + vec2f( d.x,  0.0));

  let g  = sampleLow(uv + vec2f(-d.x, -d.y));
  let h  = sampleLow(uv + vec2f( 0.0, -d.y));
  let i  = sampleLow(uv + vec2f( d.x, -d.y));

  let upsampled = (
    (a + c + g + i) +
    (b + d1 + f + h) * Half(2.0) +
    e * Half(4.0)
  ) * Half(1.0 / 16.0);

  let higher = Half3(textureLoad(uHighTex, vec2i(gid.xy), 0).rgb);
  let combined = max(higher + upsampled * Half(u.w), Half3(0.0));
  textureStore(uDstTex, gid.xy, vec4f(vec3f(combined), 1.0));
}
