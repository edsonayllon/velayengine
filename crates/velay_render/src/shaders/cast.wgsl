// Light gathered by rays (cast.rs): what comes to each surface from all round, once thrown back by what is there
// (`RayTracing::bounce`), and which lamps it sees (`RayTracing::lamps`). It follows hits.wgsl.

struct Cast {
    inv_view_proj: mat4x4f,
    was_view_proj: mat4x4f, // the last frame's camera
    eye: vec4f,             // xyz the camera's place, w how wide a pixel is a metre off
    was_eye: vec4f,         // xyz the last one's, w 1 if what it gathered can be gone on with
    counts: vec4f,          // x this frame's number, y rays a texel, z the most frames laid over each other
    does: vec4f,            // x 1 to gather what is thrown back, y 1 for the lamps, z how many lamps the crowd has
}

@group(1) @binding(0) var<uniform> rays_of: Cast;
@group(1) @binding(1) var cast_depth: texture_depth_2d;
@group(1) @binding(2) var cast_noise: texture_2d<f32>; // blue (blue.rs)
@group(1) @binding(3) var cast_was: texture_2d<f32>;        // what the last frame gathered
@group(1) @binding(4) var cast_was_lamps: texture_2d<f32>;  // w how far from the camera that was (0: nothing)
@group(1) @binding(5) var cast_was_seen: texture_2d<u32>;   // the lamp that each texel last saw (`Drawn.which`)

@vertex
fn vs_cast(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

struct CastBoth {
    @location(0) bounce: vec4f, // rgb the light from all round
    @location(1) lamps: vec4f,  // rgb the share of the lamps' light that arrives
    @location(2) strays: vec4f, // (for the passes after: cast_smooth.wgsl)
    @location(3) seen: u32,     // a lamp that this place sees, as far as is known
}

fn cast_z(c: vec2i) -> f32 {
    return textureLoad(cast_depth, clamp(c, vec2i(0), vec2i(textureDimensions(cast_depth)) - 1), 0);
}

fn cast_place(c: vec2i, z: f32) -> vec3f {
    let size = vec2f(textureDimensions(cast_depth));
    let h = rays_of.inv_view_proj * vec4f((vec2f(c) + 0.5) / size * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), z, 1.0);
    return h.xyz / h.w;
}

// The step along one way of the picture that stays on this texel's surface (as in trace.wgsl).
fn cast_step(c: vec2i, z: f32, p: vec3f, axis: vec2i) -> vec3f {
    let a = cast_z(c + axis);
    let b = cast_z(c - axis);
    if (abs(a - z) <= abs(b - z)) {
        return cast_place(c + axis, a) - p;
    }
    return p - cast_place(c - axis, b);
}

fn cast_normal(c: vec2i, z: f32, p: vec3f) -> vec3f {
    let n = normalize(cross(cast_step(c, z, p, vec2i(1, 0)), cast_step(c, z, p, vec2i(0, 1))) + vec3f(0.0, 1e-20, 0.0));
    return select(n, -n, dot(n, rays_of.eye.xyz - p) < 0.0);
}

// The `k`th throw of two numbers at a texel, each use of them (`use_of`) with its own. (Steps that fill a square evenly, from
// where the blue noise has the texel begin; Roberts' R2.)
fn cast_dice(c: vec2i, use_of: i32, k: f32) -> vec2f {
    let a = textureLoad(cast_noise, (c + use_of * vec2i(19, 7)) & vec2i(63), 0).r;
    let b = textureLoad(cast_noise, (c.yx + vec2i(41, 11) + use_of * vec2i(5, 23)) & vec2i(63), 0).r;
    return fract(vec2f(a, b) + 0.5 / 256.0 + k * vec2f(0.7548776662, 0.5698402910));
}

// The light from all round where a ray met something. If the last frame saw the place it knows, and so the light goes
// on from there by as many bounces as there are frames; if not, one more ray asks whether the sky is seen.
fn met_around(p: vec3f, n: vec3f, pixel: vec2f) -> vec4f {
    if (rays_of.was_eye.w > 0.5) {
        let h = rays_of.was_view_proj * vec4f(p, 1.0);
        let st = h.xy / h.w * vec2f(0.5, -0.5) + 0.5;
        if (h.w > 0.0 && all(st > vec2f(0.0)) && all(st < vec2f(1.0))) {
            let c = vec2i(st * vec2f(textureDimensions(cast_was)));
            let off = distance(p, rays_of.was_eye.xyz);
            if (abs(textureLoad(cast_was_lamps, c, 0).w - off) < off * 0.01 + 0.01) {
                return vec4f(textureLoad(cast_was, c, 0).rgb, 1.0);
            }
        }
    }
    // <if probes>
    return vec4f(0.0);
    // </if probes>
    // <unless probes>
    let side = rt_basis(n);
    let a = rt_noise(pixel + 53.0);
    let turn = rt_noise(pixel.yx + 17.0) * 6.2831853;
    let way = normalize((side[0] * cos(turn) + side[1] * sin(turn)) * sqrt(a) + n * sqrt(1.0 - a));
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0x2u, 0.0, 1.0e4, rt_origin(p, n), way));
    while (rayQueryProceed(&rq)) {}
    return vec4f(0.0, 0.0, 0.0, f32(rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE));
    // </unless probes>
}

// <if lamp_rays>
// What the places about here saw in the last frame. Where most lamps are behind something, a lamp that was seen is likely
// seen again, and one drawn by its brightness alone likely isn't; so some of the draws are from these. (Reuse as in
// Bitterli and others' ReSTIR, 2020, but weighed by the exact chance that either way had of drawing the lamp, which
// makes no shadow lighter or darker than it is.)
const KNOWN: i32 = 4;

struct Known {
    share: f32, // of the draws that are from these
    bright: f32,
    which: array<u32, KNOWN>,
    weight: array<f32, KNOWN>,
}

fn lamp_of(which: u32) -> Light {
    // <if crowd>
    if (which > MAX_LIGHTS) {
        return crowd_lamps[which - MAX_LIGHTS - 1u];
    }
    // </if crowd>
    return frame.lights[which - 1u];
}

fn known_lamps(c: vec2i, p: vec3f, n: vec3f) -> Known {
    var known: Known;
    if (rays_of.was_eye.w < 0.5) {
        return known;
    }
    let h = rays_of.was_view_proj * vec4f(p, 1.0);
    let size = vec2f(textureDimensions(cast_was_seen));
    let st = h.xy / h.w * vec2f(0.5, -0.5) + 0.5;
    if (h.w <= 0.0 || any(st < vec2f(0.0)) || any(st >= vec2f(1.0))) {
        return known;
    }
    let was = vec2i(st * size);
    let off = distance(p, rays_of.was_eye.xyz);
    let there = textureLoad(cast_was_lamps, was, 0);
    if (abs(there.w - off) > off * 0.02 + 0.02) {
        return known;
    }
    let toss = cast_dice(c, 3, rays_of.counts.x);
    for (var k = 0; k < KNOWN; k++) {
        // (The place itself, then some a little way off, which may have found another.)
        let turn = (toss.x + f32(k) / f32(KNOWN - 1)) * 6.2831853;
        let q = was + select(vec2i(vec2f(cos(turn), sin(turn)) * (2.0 + 14.0 * toss.y)), vec2i(0), k == 0);
        if (any(q < vec2i(0)) || any(q >= vec2i(size))) {
            continue;
        }
        let which = textureLoad(cast_was_seen, q, 0).r;
        let there_is = which > 0u && (which <= min(frame.counts.x, MAX_LIGHTS)
            || (which > MAX_LIGHTS && which - MAX_LIGHTS <= u32(rays_of.does.z)));
        if (there_is) {
            known.which[k] = which;
            known.weight[k] = dot(lamp_gives(lamp_of(which), p, n), LAMP_BRIGHT);
            known.bright += known.weight[k];
        }
    }
    // The more of the lamps' light was missing here, the more.
    if (known.bright > 0.0) {
        known.share = clamp(1.0 - dot(there.rgb, LAMP_BRIGHT), 0.0, 0.8);
    }
    return known;
}
// </if lamp_rays>

@fragment
fn fs_cast(@builtin(position) at: vec4f) -> CastBoth {
    let c = vec2i(at.xy);
    let z = cast_z(c);
    if (z >= 1.0) {
        return CastBoth(vec4f(0.0), vec4f(1.0), vec4f(0.0), 0u);
    }
    let p = cast_place(c, z);
    let n = cast_normal(c, z, p);
    let away = distance(rays_of.eye.xyz, p);
    // (As far off as in trace.wgsl: a place read back from the depth is only so exact.)
    let origin = p + n * (0.004 + 0.0012 * away);
    let rays = i32(rays_of.counts.y);
    var out = CastBoth(vec4f(0.0), vec4f(1.0), vec4f(0.0), 0u);
    if (rays_of.does.x > 0.5) {
        let side = rt_basis(n);
        var sum = vec3f(0.0);
        for (var k = 0; k < rays; k++) {
            let d = cast_dice(c, 0, rays_of.counts.x * rays_of.counts.y + f32(k));
            let r = sqrt(d.x);
            let turn = d.y * 6.2831853;
            let way = normalize((side[0] * cos(turn) + side[1] * sin(turn)) * r + n * sqrt(1.0 - d.x));
            var light = met_light(origin, way, away * rays_of.eye.w, 0.3, at.xy + f32(k) * 5.3 + rays_of.counts.x % 64.0 * 9.7);
            if (light.w <= 0.0) {
                var open = ambient_light(way);
                // <if weather>
                open = clouded(open);
                // </if weather>
                light = vec4f(open * frame.sky_zenith.w, 1.0);
            }
            // (One ray that meets a small bright thing would be a spark over all its neighbours.)
            light = clamp(light, vec4f(0.0), vec4f(6e4));
            let bright = max(light.r, max(light.g, light.b));
            let most = 8.0 / max(frame.sky_horizon.w, 1e-3);
            sum += light.rgb * min(1.0, most / max(bright, 1e-6));
        }
        out.bounce = vec4f(sum / f32(rays), 1.0);
    }
    // <if lamp_rays>
    if (rays_of.does.y > 0.5) {
        var sum = vec3f(0.0);
        let known = known_lamps(c, p, n);
        out.seen = known.which[0];
        for (var k = 0; k < rays; k++) {
            let nth = rays_of.counts.x * rays_of.counts.y + f32(k);
            var d = draw_lamp(p, n, cast_dice(c, 1, nth).x);
            if (dot(d.gives, LAMP_BRIGHT) <= 0.0) {
                sum += 1.0;
                continue;
            }
            let toss = cast_dice(c, 4, nth);
            if (toss.x < known.share) {
                var at = toss.y * known.bright;
                for (var j = 0; j < KNOWN; j++) {
                    if (known.weight[j] > 0.0) {
                        d.which = known.which[j];
                        at -= known.weight[j];
                        if (at < 0.0) {
                            break;
                        }
                    }
                }
                d.lamp = lamp_of(d.which);
                d.gives = lamp_gives(d.lamp, p, n);
            }
            let w = dot(d.gives, LAMP_BRIGHT);
            var chance = (1.0 - known.share) * w / d.bright;
            for (var j = 0; j < KNOWN; j++) {
                if (known.share > 0.0 && known.which[j] == d.which) {
                    chance += known.share * known.weight[j] / known.bright;
                }
            }
            // What arrives over what would if nothing stood between: what the sum of all lamps is taken times.
            let seen = lamp_seen(d.lamp, origin, cast_dice(c, 2, nth));
            sum += seen * d.gives / (max(chance, 1e-9) * max(d.all, vec3f(1e-9)));
            if (seen > 0.0) {
                out.seen = d.which;
            } else if (out.seen == d.which) {
                out.seen = 0u;
            }
        }
        out.lamps = vec4f(sum / f32(rays), 1.0);
    }
    // </if lamp_rays>
    return out;
}
