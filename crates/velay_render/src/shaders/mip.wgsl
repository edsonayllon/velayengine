// Halves a texture into its next mip level: one bilinear tap at each destination texel's
// centre averages the four source texels under it.

@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct Out {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Out {
    // One triangle that covers the target.
    let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    var o: Out;
    o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2f(p.x, 1.0 - p.y);
    return o;
}

@fragment
fn fs_main(i: Out) -> @location(0) vec4f {
    return textureSampleLevel(tex, samp, i.uv, 0.0);
}
