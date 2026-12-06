struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  // Single oversized triangle covering NDC [-1, 1]^2 with uv in [0, 1]^2 (top-left origin)
  let x = f32((vid & 1u) << 2u) - 1.0;
  let y = f32((vid & 2u) << 1u) - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSampler: sampler;

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let dims = max(vec2f(textureDimensions(srcTex, 0)), vec2f(1.0));
  let texel = 1.0 / dims;
  let u0 = fract(in.uv.x - 0.5 * texel.x);
  let u1 = fract(in.uv.x + 0.5 * texel.x);
  let v0 = clamp(in.uv.y - 0.5 * texel.y, 0.0005, 0.9995);
  let v1 = clamp(in.uv.y + 0.5 * texel.y, 0.0005, 0.9995);

  let s00 = pow(max(textureSampleLevel(srcTex, srcSampler, vec2f(u0, v0), 0.0).rgb, vec3f(0.0)), vec3f(2.2));
  let s10 = pow(max(textureSampleLevel(srcTex, srcSampler, vec2f(u1, v0), 0.0).rgb, vec3f(0.0)), vec3f(2.2));
  let s01 = pow(max(textureSampleLevel(srcTex, srcSampler, vec2f(u0, v1), 0.0).rgb, vec3f(0.0)), vec3f(2.2));
  let s11 = pow(max(textureSampleLevel(srcTex, srcSampler, vec2f(u1, v1), 0.0).rgb, vec3f(0.0)), vec3f(2.2));

  let avgLin = 0.25 * (s00 + s10 + s01 + s11);
  let maxLin = max(max(s00, s10), max(s01, s11));
  let prefiltered = mix(avgLin, maxLin, 0.12);
  let outSrgb = pow(max(prefiltered, vec3f(0.0)), vec3f(1.0 / 2.2));
  return vec4f(clamp(outSrgb, vec3f(0.0), vec3f(1.0)), 1.0);
}
