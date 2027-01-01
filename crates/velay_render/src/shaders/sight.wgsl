// Whether a box can be seen past the depths of what stands before it. Whoever includes this has `cull` (whose
// `view_proj` and `size` it reads) and `depths`, the farthest depth of each place at level after level.

// Whether any of the box `lo` to `hi`, placed by the rows `r`, can be seen past the depths.
fn in_sight(lo: vec3f, hi: vec3f, r: mat3x4f) -> bool {
    // How a point's depth and distance change with a step away from the eye.
    let vp = transpose(cull.view_proj);
    let step_z = length(vp[2].xyz);
    let step_w = length(vp[3].xyz);
    var a = vec2f(1e9);
    var b = vec2f(-1e9);
    var near = 1.0;
    for (var k = 0u; k < 8u; k++) {
        // (The way `model_point` goes, whose depths these are compared with.)
        let p = vec4f(select(lo, hi, vec3<bool>((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u)), 1.0);
        let at = vec3f(dot(r[0], p), dot(r[1], p), dot(r[2], p));
        var c = cull.view_proj * vec4f(at, 1.0);
        // Nearer by a few steps of what a number that large can tell apart: a box that lies in its own
        // surface isn't behind it.
        let slack = 1e-6 * max(max(abs(at.x), abs(at.y)), max(abs(at.z), 1.0));
        c.z -= step_z * slack;
        c.w -= step_w * slack;
        // Some of it is beside or behind the eye.
        if (c.w < 1e-4 || c.z < 0.0) {
            return true;
        }
        let q = c.xyz / c.w;
        a = min(a, q.xy);
        b = max(b, q.xy);
        near = min(near, q.z);
    }
    // On the picture, y down, and a pixel wider, for what rounding does to an edge.
    let least = vec2f(a.x, -b.y) * 0.5 + 0.5 - cull.size.zw;
    let most = vec2f(b.x, -a.y) * 0.5 + 0.5 + cull.size.zw;
    if (any(least >= vec2f(1.0)) || any(most <= vec2f(0.0))) {
        return false;
    }
    let u = clamp(least, vec2f(0.0), vec2f(1.0));
    let v = clamp(most, vec2f(0.0), vec2f(1.0));
    // The level at which it covers no more than five texels each way.
    let whole_size = vec2f(textureDimensions(depths, 0));
    let wide = max((v.x - u.x) * whole_size.x, (v.y - u.y) * whole_size.y);
    let level = clamp(i32(ceil(log2(max(wide, 1.0)))) - 2, 0, i32(textureNumLevels(depths)) - 1);
    // (Not asked of the texture, whose answer for a level is wrong on some drivers: Mesa's llvmpipe.)
    let size = max(vec2i(whole_size) >> vec2u(u32(level)), vec2i(1));
    let first = clamp(vec2i(floor(u * vec2f(size))), vec2i(0), size - 1);
    let last = clamp(vec2i(floor(v * vec2f(size))), vec2i(0), size - 1);
    // (And a few of the depth's own steps.)
    near -= 3e-7;
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            if (textureLoad(depths, vec2i(x, y), level).r >= near) {
                return true;
            }
        }
    }
    return false;
}
