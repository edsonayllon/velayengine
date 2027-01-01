// The trace pass (Environment::ray_tracing): the frame's traced light, once per texel of a
// screen-sized or smaller target, then smoothed. The scene shader reads the result
// (rt.wgsl). Input is a depth-only drawing of the camera's view at this size; positions and
// surface normals are rebuilt from it. (Follows rt_core.wgsl in the module.)

struct Trace {
    inv_view_proj: mat4x4f,
    camera_pos: vec4f,
    sun: vec4f,    // xyz toward the sun, w 1 if its shadow is traced
    params: vec4f, // x tangent of the sun's angular radius, y 1 if occlusion is traced, z its reach
    counts: vec4u, // x shadow rays, y occlusion rays
}

@group(0) @binding(0) var<uniform> u: Trace;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
// (Binding 2 is what is looked through: `scene_tlas` or `fields`.)
// The blur's input: the traced texels.
@group(0) @binding(3) var traced_in: texture_2d<f32>;

@vertex
fn vs_screen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

fn depth_at(c: vec2i) -> f32 {
    let last = vec2i(textureDimensions(depth_tex)) - 1;
    return textureLoad(depth_tex, clamp(c, vec2i(0), last), 0);
}

// The world position drawn at texel `c`.
fn world_at(c: vec2i, depth: f32) -> vec3f {
    let size = vec2f(textureDimensions(depth_tex));
    let ndc = (vec2f(c) + 0.5) / size * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    let h = u.inv_view_proj * vec4f(ndc, depth, 1.0);
    return h.xyz / h.w;
}

// The step along one screen axis that stays on this texel's surface: toward whichever
// neighbour is nearer in depth (the other may lie across an edge).
fn surface_step(c: vec2i, depth: f32, p: vec3f, axis: vec2i) -> vec3f {
    let da = depth_at(c + axis);
    let db = depth_at(c - axis);
    if (abs(da - depth) <= abs(db - depth)) {
        return world_at(c + axis, da) - p;
    }
    return p - world_at(c - axis, db);
}

@fragment
fn fs_trace(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let c = vec2i(pos.xy);
    let depth = depth_at(c);
    if (depth >= 1.0) {
        return vec4f(1.0, 1.0, 0.5, 0.5); // sky
    }
    let p = world_at(c, depth);
    let to_eye = u.camera_pos.xyz - p;
    var n = normalize(cross(surface_step(c, depth, p, vec2i(1, 0)), surface_step(c, depth, p, vec2i(0, 1))));
    if (dot(n, to_eye) < 0.0) {
        n = -n;
    }
    // Lifted further than a ray cast from the pixel itself: a rebuilt position is less exact.
    let origin = p + n * (0.004 + 0.0012 * length(to_eye));
    var light = vec2f(1.0);
    if (u.sun.w > 0.5) {
        let faces_sun = dot(n, u.sun.xyz) > 0.0;
        let lit = rt_trace_sun(origin, u.sun.xyz, u.params.x, select(0u, max(u.counts.x, 1u), faces_sun), pos.xy);
        light.x = select(0.0, lit, faces_sun);
    }
    if (u.params.y > 0.5) {
        light.y = rt_trace_ao(origin, n, u.params.z, max(u.counts.y, 1u), pos.xy);
    }
    return vec4f(light, rt_pack_normal(n));
}

// A 3x3 tent over the traced texels, which is the block the per-pixel sample turns even out
// over; texels of another surface (off this one's plane, or facing elsewhere) are left out.
@fragment
fn fs_blur(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let c = vec2i(pos.xy);
    let centre = textureLoad(traced_in, c, 0);
    let depth = depth_at(c);
    if (depth >= 1.0) {
        return centre;
    }
    let p = world_at(c, depth);
    let n = rt_unpack_normal(centre.zw);
    let tolerance = 0.01 + 0.004 * length(u.camera_pos.xyz - p);
    let last = vec2i(textureDimensions(traced_in)) - 1;
    var sum = vec2f(0.0);
    var total = 0.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let q = clamp(c + vec2i(i, j), vec2i(0), last);
            let t = textureLoad(traced_in, q, 0);
            let off_plane = abs(dot(n, world_at(q, depth_at(q)) - p));
            let facing = max(dot(n, rt_unpack_normal(t.zw)), 0.0);
            let tent = f32((2 - abs(i)) * (2 - abs(j)));
            let w = tent * max(1.0 - off_plane / tolerance, 0.0) * facing * facing;
            sum += t.xy * w;
            total += w;
        }
    }
    // The centre always counts (weight 4), so the total is never zero.
    return vec4f(sum / total, centre.zw);
}
