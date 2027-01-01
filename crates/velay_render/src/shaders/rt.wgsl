// Traced light in the scene shader (Environment::ray_tracing), on devices with ray queries;
// rt_off.wgsl stands in elsewhere. (Follows rt_core.wgsl in the module.)
//
// The frame traces its light once per screen texel in a pass of its own (trace.wgsl) and every
// surface looks it up here, shadow catchers included. Only the mirrored view, which that pass
// doesn't draw, casts rays from the pixel: rays cast from this multisampled pass cost far more.

@group(0) @binding(9) var scene_tlas: acceleration_structure;
// The trace pass's result: r the sun's visible share, g how open the surface is to ambient
// light, ba the surface normal it was traced for; and the depth it was traced at.
@group(0) @binding(10) var traced_tex: texture_2d<f32>;
@group(0) @binding(11) var traced_depth: texture_depth_2d;

// Where a ray leaves a surface: lifted off it by a little more with distance from the camera,
// where depth precision (and so the surface's own position) is coarser.
fn rt_origin(world_pos: vec3f, n: vec3f) -> vec3f {
    let dist = length(frame.camera_pos.xyz - world_pos);
    return world_pos + n * (0.002 + 0.0006 * dist);
}

// The sun's visible share at a point, traced from the pixel. `n` faces the viewer's side.
fn rt_sun_here(world_pos: vec3f, n: vec3f, pixel: vec2f) -> f32 {
    let l = -frame.sun_dir.xyz;
    if (dot(n, l) <= 0.0) {
        return 0.0;
    }
    return rt_trace_sun(rt_origin(world_pos, n), l, frame.rt.y, max(frame.counts.z, 1u), pixel);
}

// The trace pass's light for this surface point: the four texels around the pixel, each counted
// by how nearly it lies in this surface's plane and faces its way, so light traced for the face
// next door (or for whatever is behind an edge) doesn't bleed across.
//
// Where no texel is of this surface, it is finer than the trace's texels: the wall of a narrow
// gap, a sliver seen edge on. Such a pixel takes the darkest light around it, which is right for
// the gaps and creases these mostly are, and keeps a scored line between blocks unbroken.
fn rt_screen(world_pos: vec3f, n: vec3f, pixel: vec2f) -> vec2f {
    let size = vec2f(textureDimensions(traced_tex));
    let st = pixel / frame.viewport.xy * size - 0.5;
    let base = floor(st);
    let f = st - base;
    let tolerance = 0.01 + 0.004 * length(frame.camera_pos.xyz - world_pos);
    var sum = vec2f(0.0);
    var total = 0.0;
    var darkest = vec2f(1.0);
    for (var k = 0; k < 4; k++) {
        let d = vec2f(f32(k & 1), f32(k >> 1u));
        let c = vec2i(clamp(base + d, vec2f(0.0), size - 1.0));
        let t = textureLoad(traced_tex, c, 0);
        let ndc = (vec2f(c) + 0.5) / size * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
        let h = frame.inv_view_proj * vec4f(ndc, textureLoad(traced_depth, c, 0), 1.0);
        let off_plane = abs(dot(n, h.xyz / h.w - world_pos));
        let facing = max(dot(n, rt_unpack_normal(t.zw)), 0.0);
        let bilinear = mix(1.0 - f.x, f.x, d.x) * mix(1.0 - f.y, f.y, d.y);
        let w = bilinear * max(1.0 - off_plane / tolerance, 0.0) * facing * facing;
        sum += t.xy * w;
        total += w;
        darkest = min(darkest, t.xy);
    }
    return mix(darkest, sum / max(total, 1e-4), smoothstep(0.0, 0.2, total));
}

// Traced light at a surface point: x the sun's visible share, y the share of ambient light that
// reaches it. Both 1 where the frame doesn't trace that.
fn rt_light(world_pos: vec3f, n: vec3f, pixel: vec2f) -> vec2f {
    let shadows = frame.rt.x > 0.5;
    let strength = frame.rt.z;
    if (!shadows && strength <= 0.0) {
        return vec2f(1.0);
    }
    var open = vec2f(1.0);
    if (frame.viewport.z > 0.5) {
        open = rt_screen(world_pos, n, pixel);
    } else {
        // The mirrored view: rays from the pixel.
        if (shadows) {
            open.x = rt_sun_here(world_pos, n, pixel);
        }
        if (strength > 0.0) {
            open.y = rt_trace_ao(rt_origin(world_pos, n), n, frame.rt.w, max(frame.counts.w, 1u), pixel);
        }
    }
    return vec2f(select(1.0, open.x, shadows), 1.0 - strength * (1.0 - open.y));
}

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

// The sun's visible share at a place that isn't on a surface the trace pass saw: water, and what
// lies under it.
fn rt_sun_at(p: vec3f, pixel: vec2f) -> f32 {
    if (frame.rt.x < 0.5) {
        return 1.0;
    }
    return rt_sun_here(p, vec3f(0.0, 1.0, 0.0), pixel);
}

// Whether the sun's middle is seen from a point in the air.
fn rt_sun_in_air(p: vec3f) -> f32 {
    if (frame.rt.x < 0.5) {
        return 1.0;
    }
    return rt_trace_sun(p, -frame.sun_dir.xyz, 0.0, 1u, vec2f(0.0));
}

// The sun's visible share alone, for shadow catchers: they need no ambient light.
fn rt_sun_only(world_pos: vec3f, n: vec3f, pixel: vec2f) -> f32 {
    if (frame.rt.x < 0.5) {
        return 1.0;
    }
    if (frame.viewport.z > 0.5) {
        return rt_screen(world_pos, n, pixel).x;
    }
    return rt_sun_here(world_pos, n, pixel);
}
