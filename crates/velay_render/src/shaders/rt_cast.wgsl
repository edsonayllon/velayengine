// Light gathered by rays (cast.rs), at the trace pass's size: what comes from all round with what the things about
// throw back in it, and how much of the lamps' light arrives.
@group(0) @binding(23) var cast_bounce: texture_2d<f32>;
@group(0) @binding(24) var cast_lamps: texture_2d<f32>;

struct CastHere {
    bounce: vec4f, // w 0 where nothing is known of this surface
    lamps: vec3f,
}

// What was gathered for this surface point: of the four texels about the pixel, those in its plane.
fn rt_cast(world_pos: vec3f, n: vec3f, pixel: vec2f) -> CastHere {
    var out = CastHere(vec4f(0.0), vec3f(1.0));
    if (frame.lens.z + frame.lens.w <= 0.0) {
        return out;
    }
    let size = vec2f(textureDimensions(cast_bounce));
    let st = pixel / frame.viewport.xy * size - 0.5;
    let base = floor(st);
    let f = st - base;
    let tolerance = 0.02 + 0.008 * length(frame.camera_pos.xyz - world_pos);
    var bounce = vec3f(0.0);
    var lamps = vec3f(0.0);
    var total = 0.0;
    for (var k = 0; k < 4; k++) {
        let d = vec2f(f32(k & 1), f32(k >> 1u));
        let c = vec2i(clamp(base + d, vec2f(0.0), size - 1.0));
        let z = textureLoad(traced_depth, c, 0);
        let h = frame.inv_view_proj * vec4f((vec2f(c) + 0.5) / size * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), z, 1.0);
        let off_plane = abs(dot(n, h.xyz / h.w - world_pos));
        // (None is ever quite without a say, or a sliver finer than the texels would have no light.)
        let near = max(1.0 - off_plane / tolerance, 0.0) + 1e-3 / (1.0 + off_plane * off_plane * 100.0);
        let w = (mix(1.0 - f.x, f.x, d.x) * mix(1.0 - f.y, f.y, d.y) + 1e-3) * near * f32(z < 1.0);
        bounce += textureLoad(cast_bounce, c, 0).rgb * w;
        lamps += textureLoad(cast_lamps, c, 0).rgb * w;
        total += w;
    }
    if (total > 0.0) {
        out = CastHere(vec4f(bounce / total, frame.lens.z), lamps / total);
    }
    return out;
}
