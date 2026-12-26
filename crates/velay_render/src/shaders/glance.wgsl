// Reflections of what is on the screen (glance.rs): from each polished pixel a ray is followed
// across the picture's own depth until it goes behind something, and what is there takes the place
// of the room's or the sky's reflection.

struct Glance {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    // The camera's place, and for a view without perspective a 1 (then xyz is the way it looks)
    eye: vec4f,
    lens: vec4f, // x near, y far, z strength, w pixels a metre spans one metre away (or anywhere, without perspective)
}

@group(0) @binding(0) var<uniform> u: Glance;
@group(0) @binding(1) var picture: texture_2d<f32>; // the lit scene, its mips each half as fine
@group(0) @binding(2) var picture_sampler: sampler;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(4) var way_tex: texture_2d<f32>;    // xyz the way it mirrors, w roughness
@group(0) @binding(5) var weight_tex: texture_2d<f32>; // rgb how much of what is there it sends on
@group(0) @binding(6) var env_tex: texture_2d<f32>;    // rgb what it mirrors as it is

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

const BRIGHTEST = 6e4; // about what a half float holds

// One mip from the last (bound as `picture`), each texel the mean of the 16 around it, so that a
// small bright light doesn't flicker between the coarse ones.
@fragment
fn fs_half(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let texel = 1.0 / vec2f(textureDimensions(picture));
    let uv = at.xy * 2.0 * texel;
    var sum = vec4f(0.0);
    for (var k = 0u; k < 4u; k++) {
        let off = vec2f(f32(k & 1u), f32(k >> 1u)) * 2.0 - 1.0;
        // (Light too bright to store comes as infinity, and would spread over every coarser one.)
        sum += clamp(textureSampleLevel(picture, picture_sampler, uv + off * texel, 0.0), vec4f(0.0), vec4f(BRIGHTEST));
    }
    return sum * 0.25;
}

// Metres in front of the camera, from a depth (0 near .. 1 far).
fn ahead(z: f32) -> f32 {
    if (u.eye.w > 0.5) {
        return mix(u.lens.x, u.lens.y, z);
    }
    return u.lens.x * u.lens.y / (u.lens.y - z * (u.lens.y - u.lens.x));
}

fn at_ndc(p: vec3f) -> vec3f {
    let h = u.inv_view_proj * vec4f(p, 1.0);
    return h.xyz / h.w;
}

fn uv_of(p: vec2f) -> vec2f {
    return p * vec2f(0.5, -0.5) + 0.5;
}

// What stands at a place of the picture, in metres ahead.
fn stands(p: vec2f, size: vec2f) -> f32 {
    let px = clamp(vec2i(uv_of(p) * size), vec2i(0), vec2i(size) - 1);
    return ahead(textureLoad(depth_tex, px, 0));
}

const STEPS = 64.0;

@fragment
fn fs_glance(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let px = vec2i(at.xy);
    let weight = textureLoad(weight_tex, px, 0).rgb * u.lens.z;
    let way = textureLoad(way_tex, px, 0);
    // A rough surface gathers from all round, most of it off the picture.
    let smooth_enough = 1.0 - smoothstep(0.35, 0.6, way.w);
    if (smooth_enough <= 0.0 || max(weight.r, max(weight.g, weight.b)) < 0.002) {
        discard;
    }
    let size = vec2f(textureDimensions(depth_tex));
    let ndc = vec3f((at.xy / size * 2.0 - 1.0) * vec2f(1.0, -1.0), textureLoad(depth_tex, px, 0));
    let from_p = at_ndc(ndc);
    let looks = select(normalize(from_p - u.eye.xyz), u.eye.xyz, u.eye.w > 0.5);

    // The ray on the screen is a straight line, along which depth runs evenly: from the pixel to
    // where the ray leaves the picture or passes the camera.
    let c0 = u.view_proj * vec4f(from_p, 1.0);
    let step_c = u.view_proj * vec4f(way.xyz, 0.0);
    var far = 1000.0;
    if (step_c.w < 0.0) {
        far = min(far, (c0.w - u.lens.x * 1.01) / -step_c.w);
    }
    let c1 = c0 + step_c * far;
    let line = c1.xyz / c1.w - ndc;
    var end = 1.0;
    end = min(end, (select(-1.0, 1.0, line.x > 0.0) - ndc.x) / select(line.x, 1e-9, abs(line.x) < 1e-9));
    end = min(end, (select(-1.0, 1.0, line.y > 0.0) - ndc.y) / select(line.y, 1e-9, abs(line.y) < 1e-9));
    if (line.z > 0.0) {
        end = min(end, (1.0 - ndc.z) / line.z);
    }
    let long = length(line.xy * size * 0.5) * end; // in pixels
    if (far <= 0.0 || long < 2.0) {
        discard;
    }
    let steps = min(STEPS, long);
    var last = 1.5 / long * end;
    var was_behind = false;
    var hit = -1.0;
    var sure = 0.0;
    for (var i = 1.0; i <= steps; i += 1.0) {
        let t = max(i / steps * end, last);
        let p = ndc + line * t;
        let there = stands(p.xy, size);
        let behind = ahead(p.z) > there * 1.002;
        if (behind && !was_behind) {
            // Somewhere since the last step it went behind this: found by halves.
            var lo = last;
            var hi = t;
            for (var k = 0; k < 6; k++) {
                let mid = (lo + hi) * 0.5;
                let q = ndc + line * mid;
                if (ahead(q.z) > stands(q.xy, size) * 1.002) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let q = ndc + line * hi;
            let deep = ahead(q.z);
            let span = abs(deep - ahead(ndc.z + line.z * lo));
            // Just behind its face it has met it; far behind, it passes at the back of it. Between the
            // two it is doubted by degrees, or a round thing's underside would end in a comb.
            let gap = max(deep - stands(q.xy, size) - span, 0.0) / (0.1 + 0.03 * deep);
            if (gap < 1.0) {
                hit = hi;
                sure = 1.0 - smoothstep(0.3, 1.0, gap);
                break;
            }
        }
        was_behind = behind;
        last = t;
    }
    if (hit < 0.0) {
        discard;
    }
    let q = ndc + line * hit;
    let met = at_ndc(q);
    let uv = uv_of(q.xy);
    // The picture ends: the reflection gives way before it does, and where the ray comes back
    // toward the camera, which has only seen things from the front.
    let rim = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let trust = sure * smooth_enough * smoothstep(0.0, 0.08, rim) * (1.0 - smoothstep(0.2, 0.75, -dot(way.xyz, looks)));
    // The further it went, the wider a rough surface has spread it.
    let spread = distance(met, from_p) * way.w * way.w;
    let wide = spread * u.lens.w / select(ahead(q.z), 1.0, u.eye.w > 0.5);
    let seen = textureSampleLevel(picture, picture_sampler, uv, log2(max(wide, 1.0))).rgb;
    let had = textureLoad(env_tex, px, 0).rgb;
    // (Infinity from infinity would leave no number at all.)
    var change = (clamp(seen, vec3f(0.0), vec3f(BRIGHTEST)) - clamp(had, vec3f(0.0), vec3f(BRIGHTEST))) * weight * trust;
    // A pixel on an edge holds only part of this surface, and the picture's samples there may each
    // have mirrored something else: it is changed by less, and never far into the dark.
    var edge = false;
    let here = ahead(ndc.z);
    for (var k = 0u; k < 4u; k++) {
        let by = select(vec2i(0, i32(k & 1u) * 2 - 1), vec2i(i32(k & 1u) * 2 - 1, 0), k > 1u);
        let near = clamp(px + by, vec2i(0), vec2i(size) - 1);
        edge = edge || dot(textureLoad(way_tex, near, 0).xyz, way.xyz) < 0.9
            || abs(ahead(textureLoad(depth_tex, near, 0)) - here) > here * 0.1;
    }
    if (edge) {
        change = max(change * 0.5, textureLoad(picture, px, 0).rgb * -0.2);
    }
    return vec4f(change, 0.0);
}
