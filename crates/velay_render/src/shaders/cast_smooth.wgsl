// What the rays of cast.wgsl gathered, made smooth: laid over what the frames before did, wherever that was of the
// same surface, then blurred over the neighbours on it, in wider and wider steps, the less the more frames there are
// (after Schied and others' SVGF, 2017, and NVIDIA's ReLAX).

struct Cast {
    inv_view_proj: mat4x4f,
    was_view_proj: mat4x4f,
    eye: vec4f,
    was_eye: vec4f,
    counts: vec4f,
    does: vec4f,
}

@group(0) @binding(0) var<uniform> rays_of: Cast;
@group(0) @binding(1) var cast_depth: texture_depth_2d;
@group(1) @binding(0) var bounce_in: texture_2d<f32>; // rgb; once kept, w how many frames it is the mean of
@group(1) @binding(1) var lamps_in: texture_2d<f32>;  // rgb; once kept, w how far from the camera it was
// How much they stray: once kept, x and y the means of the squares of how bright each was; z and w how far off each
// is likely to be, squared.
@group(1) @binding(2) var strays_in: texture_2d<f32>;
@group(1) @binding(3) var bounce_was: texture_2d<f32>; // the last frame's, kept
@group(1) @binding(4) var lamps_was: texture_2d<f32>;
@group(1) @binding(5) var strays_was: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

struct Both {
    @location(0) bounce: vec4f,
    @location(1) lamps: vec4f,
    @location(2) strays: vec4f,
}

fn size_of() -> vec2i {
    return vec2i(textureDimensions(cast_depth));
}

fn z_at(c: vec2i) -> f32 {
    return textureLoad(cast_depth, clamp(c, vec2i(0), size_of() - 1), 0);
}

fn place_at(c: vec2i, z: f32) -> vec3f {
    let h = rays_of.inv_view_proj * vec4f((vec2f(c) + 0.5) / vec2f(size_of()) * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), z, 1.0);
    return h.xyz / h.w;
}

fn step_of(c: vec2i, z: f32, p: vec3f, axis: vec2i) -> vec3f {
    let a = z_at(c + axis);
    let b = z_at(c - axis);
    if (abs(a - z) <= abs(b - z)) {
        return place_at(c + axis, a) - p;
    }
    return p - place_at(c - axis, b);
}

fn normal_at(c: vec2i, z: f32, p: vec3f) -> vec3f {
    return normalize(cross(step_of(c, z, p, vec2i(1, 0)), step_of(c, z, p, vec2i(0, 1))) + vec3f(0.0, 1e-20, 0.0));
}

fn bright(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// This frame's laid over the last one's.
@fragment
fn fs_keep(@builtin(position) at: vec4f) -> Both {
    let c = vec2i(at.xy);
    let z = z_at(c);
    if (z >= 1.0) {
        return Both(vec4f(0.0), vec4f(1.0, 1.0, 1.0, -1.0), vec4f(0.0));
    }
    let p = place_at(c, z);
    let off = distance(p, rays_of.eye.xyz);
    let now_b = textureLoad(bounce_in, c, 0).rgb;
    let now_l = textureLoad(lamps_in, c, 0).rgb;
    let now = vec2f(bright(now_b), bright(now_l));
    // What the few rays about here find in this one frame.
    var mean_b = vec3f(0.0);
    var mean_l = vec3f(0.0);
    var far_b = vec3f(0.0);
    var far_l = vec3f(0.0);
    for (var k = 0; k < 25; k++) {
        let q = clamp(c + (vec2i(k % 5, k / 5) - 2) * 2, vec2i(0), size_of() - 1);
        let b = textureLoad(bounce_in, q, 0).rgb;
        let l = textureLoad(lamps_in, q, 0).rgb;
        mean_b += b / 25.0;
        mean_l += l / 25.0;
        far_b += b * b / 25.0;
        far_l += l * l / 25.0;
    }
    let wide_b = sqrt(max(far_b - mean_b * mean_b, vec3f(0.0)));
    let wide_l = sqrt(max(far_l - mean_l * mean_l, vec3f(0.0)));
    let about = vec2f(bright(wide_b), bright(wide_l));
    let fresh = Both(vec4f(now_b, 1.0), vec4f(now_l, off), vec4f(now * now, about * about));
    if (rays_of.was_eye.w < 0.5) {
        return fresh;
    }
    let h = rays_of.was_view_proj * vec4f(p, 1.0);
    if (h.w <= 0.0) {
        return fresh;
    }
    let st = (h.xy / h.w * vec2f(0.5, -0.5) + 0.5) * vec2f(size_of()) - 0.5;
    let was_off = distance(p, rays_of.was_eye.xyz);
    // (Looked along, one texel goes a long way over a surface.)
    let n = normal_at(c, z, p);
    let flat_on = max(abs(dot(n, normalize(p - rays_of.was_eye.xyz))), 0.05);
    let near = was_off * (0.01 + 1.5 * rays_of.eye.w / flat_on);
    let base = floor(st);
    let f = st - base;
    var bounce = vec4f(0.0);
    var lamps = vec3f(0.0);
    var squares = vec2f(0.0);
    var all = 0.0;
    for (var k = 0; k < 4; k++) {
        let d = vec2f(f32(k & 1), f32(k >> 1u));
        let q = vec2i(base + d);
        if (any(q < vec2i(0)) || any(q >= size_of())) {
            continue;
        }
        let l = textureLoad(lamps_was, q, 0);
        let w = mix(1.0 - f.x, f.x, d.x) * mix(1.0 - f.y, f.y, d.y) * f32(l.w > 0.0 && abs(l.w - was_off) < near);
        bounce += textureLoad(bounce_was, q, 0) * w;
        lamps += l.rgb * w;
        squares += textureLoad(strays_was, q, 0).xy * w;
        all += w;
    }
    if (all < 0.05) {
        return fresh;
    }
    bounce /= all;
    lamps /= all;
    squares /= all;
    // Light that is long gone doesn't trail on: what was is brought to within what could be now.
    // (With some room, for what only a few rays in a hundred meet.)
    let room_b = wide_b * 3.0 + mean_b * 0.3;
    let room_l = wide_l * 3.0 + 0.1;
    let held_b = clamp(bounce.rgb, mean_b - room_b, mean_b + room_b);
    let held_l = clamp(lamps, mean_l - room_l, mean_l + room_l);
    let frames = min(bounce.w + 1.0, rays_of.counts.z);
    let out_b = mix(held_b, now_b, 1.0 / frames);
    let out_l = mix(held_l, now_l, 1.0 / frames);
    let squared = mix(squares, now * now, 1.0 / frames);
    let means = vec2f(bright(out_b), bright(out_l));
    // (A few frames don't yet tell how much one strays: then the neighbours do.)
    let strays = mix(about * about, max(squared - means * means, vec2f(0.0)), smoothstep(2.0, 6.0, frames));
    return Both(vec4f(out_b, frames), vec4f(out_l, off), vec4f(squared, strays / frames));
}

// How many texels lie between the blur's taps.
override APART: i32 = 1;

// One blur of nine taps. What differs by more than chance can have made it is left out.
@fragment
fn fs_smooth(@builtin(position) at: vec4f) -> Both {
    let c = vec2i(at.xy);
    let here = Both(textureLoad(bounce_in, c, 0), textureLoad(lamps_in, c, 0), textureLoad(strays_in, c, 0));
    let z = z_at(c);
    if (z >= 1.0) {
        return here;
    }
    let p = place_at(c, z);
    let n = normal_at(c, z, p);
    let near = 0.01 + 0.004 * distance(p, rays_of.eye.xyz);
    let means = vec2f(bright(here.bounce.rgb), bright(here.lamps.rgb));
    var bounce = here.bounce.rgb * 4.0;
    var lamps = here.lamps.rgb * 4.0;
    var strays = here.strays.zw * 16.0;
    var all = vec2f(4.0);
    for (var k = 0; k < 9; k++) {
        let d = vec2i(k % 3, k / 3) - 1;
        let q = c + d * APART;
        if (k == 4 || any(q < vec2i(0)) || any(q >= size_of())) {
            continue;
        }
        let qz = z_at(q);
        if (qz >= 1.0) {
            continue;
        }
        let plane = f32((2 - abs(d.x)) * (2 - abs(d.y))) * max(1.0 - abs(dot(n, place_at(q, qz) - p)) / near, 0.0);
        let b = textureLoad(bounce_in, q, 0).rgb;
        let l = textureLoad(lamps_in, q, 0).rgb;
        let s = textureLoad(strays_in, q, 0).zw;
        let apart = abs(vec2f(bright(b), bright(l)) - means);
        let chance = 3.0 * sqrt((here.strays.zw + s) * 0.5) + vec2f(0.01 * means.x, 0.01) + 1e-5;
        let w = plane * exp(-apart / chance);
        bounce += b * w.x;
        lamps += l * w.y;
        strays += s * w * w;
        all += w;
    }
    return Both(vec4f(bounce / all.x, here.bounce.w), vec4f(lamps / all.y, here.lamps.w),
        vec4f(here.strays.xy, strays / (all * all)));
}
