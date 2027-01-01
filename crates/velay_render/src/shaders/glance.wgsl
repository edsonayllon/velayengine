// Reflections of what is on the screen (glance.rs): from each polished pixel a ray is followed
// across the picture's own depth until it goes behind something, and what is there takes the place
// of the room's or the sky's reflection.

struct Glance {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    // The camera's place, and for a view without perspective a 1 (then xyz is the way it looks)
    eye: vec4f,
    lens: vec4f, // x near, y far, z strength, w pixels a metre spans one metre away (or anywhere, without perspective)
    // x the number of this frame, where frames are laid over each other; y 1 if the screen is looked over at all
    more: vec4f,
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
    let change = (clamp(seen, vec3f(0.0), vec3f(BRIGHTEST)) - clamp(had, vec3f(0.0), vec3f(BRIGHTEST))) * weight * trust;
    return vec4f(at_edges(px, change), 0.0);
}

// What of a change a pixel takes.
fn at_edges(px: vec2i, change: vec3f) -> vec3f {
    // A pixel on an edge holds only part of this surface, and the picture's samples there may each
    // have mirrored something else: it is changed by less, and never far into the dark.
    var edge = false;
    let size = vec2i(textureDimensions(depth_tex));
    let way = textureLoad(way_tex, px, 0);
    let here = ahead(textureLoad(depth_tex, px, 0));
    for (var k = 0u; k < 4u; k++) {
        let by = select(vec2i(0, i32(k & 1u) * 2 - 1), vec2i(i32(k & 1u) * 2 - 1, 0), k > 1u);
        let near = clamp(px + by, vec2i(0), size - 1);
        edge = edge || dot(textureLoad(way_tex, near, 0).xyz, way.xyz) < 0.9
            || abs(ahead(textureLoad(depth_tex, near, 0)) - here) > here * 0.1;
    }
    if (edge) {
        return max(change * 0.5, textureLoad(picture, px, 0).rgb * -0.2);
    }
    return change;
}

// ----- each pixel looks a way of its own (`Environment::scattered_reflections`) -----
//
// A surface that isn't a perfect mirror sends on light from a whole lobe of directions. Each pixel follows one of
// them, drawn at random as often as the lobe is strong there, and then takes its neighbours' finds as its own, each
// counted by how much its way matters here (after Stachowiak's stochastic reflections, 2015). The rays go over the
// picture by its nearest depths in ever larger squares, so an empty stretch is one step however long it is.

@group(1) @binding(0) var tex_a: texture_2d<f32>; // the nearest depths in squares of 1, 2, 4.. pixels; or what was found
@group(1) @binding(1) var tex_b: texture_2d<f32>; // the way each pixel looked

@fragment
fn fs_nearest_first(@builtin(position) at: vec4f) -> @location(0) f32 {
    return textureLoad(depth_tex, vec2i(at.xy), 0);
}

// The nearest in each square of 2 by 2 of the last level, and of what is left over at an odd end.
@fragment
fn fs_nearest(@builtin(position) at: vec4f) -> @location(0) f32 {
    let size = vec2i(textureDimensions(tex_a));
    let p = vec2i(at.xy) * 2;
    let span = 2 + vec2i(size - p == vec2i(3));
    var least = 1.0;
    for (var y = 0; y < span.y; y++) {
        for (var x = 0; x < span.x; x++) {
            least = min(least, textureLoad(tex_a, min(p + vec2i(x, y), size - 1), 0).r);
        }
    }
    return least;
}

// Two even numbers, 0 to 1, for a pixel: other ones each frame where frames are laid over each other.
fn chance(p: vec2f) -> vec2f {
    let q = p + 5.588238 * u.more.x;
    return fract(52.9829189 * fract(vec2f(dot(q, vec2f(0.06711056, 0.00583715)), dot(q.yx + 47.0, vec2f(0.06711056, 0.00583715)))));
}

// How strong a rough surface's lobe is about a half-way direction, `nh` from its normal (GGX).
fn lobe(nh: f32, rough: f32) -> f32 {
    let a2 = max(rough * rough * rough * rough, 1e-5);
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (d * d);
}

// The nearest depth in a square of a level. (Each level by its own number: some drivers take one level for all four
// pixels of a block where it is worked out, and those look at different ones.)
fn nearest_in(p: vec2i, level: i32) -> f32 {
    switch level {
        case 0: { return textureLoad(tex_a, min(p, vec2i(textureDimensions(tex_a, 0)) - 1), 0).r; }
        case 1: { return textureLoad(tex_a, min(p, vec2i(textureDimensions(tex_a, 1)) - 1), 1).r; }
        case 2: { return textureLoad(tex_a, min(p, vec2i(textureDimensions(tex_a, 2)) - 1), 2).r; }
        case 3: { return textureLoad(tex_a, min(p, vec2i(textureDimensions(tex_a, 3)) - 1), 3).r; }
        case 4: { return textureLoad(tex_a, min(p, vec2i(textureDimensions(tex_a, 4)) - 1), 4).r; }
        case 5: { return textureLoad(tex_a, min(p, vec2i(textureDimensions(tex_a, 5)) - 1), 5).r; }
        default: { return textureLoad(tex_a, min(p, vec2i(textureDimensions(tex_a, 6)) - 1), 6).r; }
    }
}

const ROUGHEST = 0.9;

struct Found {
    @location(0) light: vec4f, // rgb what the ray met, w how sure that is
    @location(1) way: vec4f,   // xyz the way it went, w 1 where there was one
}

@fragment
fn fs_scattered(@builtin(position) at: vec4f) -> Found {
    let none = Found(vec4f(0.0), vec4f(0.0));
    let px = vec2i(at.xy);
    let weight = textureLoad(weight_tex, px, 0).rgb;
    let mirrors = textureLoad(way_tex, px, 0);
    if (mirrors.w >= ROUGHEST || max(weight.r, max(weight.g, weight.b)) * u.lens.z < 0.002) {
        return none;
    }
    let size = vec2f(textureDimensions(depth_tex));
    let z0 = textureLoad(depth_tex, px, 0);
    let place = at_ndc(vec3f((at.xy / size * 2.0 - 1.0) * vec2f(1.0, -1.0), z0));
    let looks = select(normalize(place - u.eye.xyz), u.eye.xyz, u.eye.w > 0.5);
    let n = normalize(mirrors.xyz - looks + vec3f(1e-6));
    var way = mirrors.xyz;
    if (mirrors.w > 0.06) {
        // A half-way direction by the lobe's own odds. (Its last twentieth is left out: single far strays, that
        // would show as sparks.)
        let dice = chance(at.xy);
        let a = mirrors.w * mirrors.w;
        let e = dice.x * 0.95;
        let c = sqrt((1.0 - e) / (1.0 + (a * a - 1.0) * e));
        let s = sqrt(max(1.0 - c * c, 0.0));
        let turn = dice.y * 6.2831853;
        let side = normalize(cross(select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9), n));
        let half_way = side * (s * cos(turn)) + cross(n, side) * (s * sin(turn)) + n * c;
        way = reflect(looks, half_way);
        if (dot(way, n) <= 0.01) {
            return none;
        }
    }
    if (u.more.y < 0.5) {
        return Found(vec4f(0.0), vec4f(way, 1.0));
    }
    // From a little off the surface, or a floor looked along would meet itself.
    let from_p = place + n * (0.0015 * select(ahead(z0), 1.0, u.eye.w > 0.5));
    let c0 = u.view_proj * vec4f(from_p, 1.0);
    let step_c = u.view_proj * vec4f(way, 0.0);
    var far = 1000.0;
    if (step_c.w < 0.0) {
        far = min(far, (c0.w - u.lens.x * 1.01) / -step_c.w);
    }
    if (far <= 0.0) {
        return none;
    }
    let c1 = c0 + step_c * far;
    // In pixels, and depth.
    let flip = vec3f(0.5, -0.5, 1.0) * vec3f(size, 1.0);
    let begin = c0.xyz / c0.w * flip + vec3f(size * 0.5, 0.0);
    var line = c1.xyz / c1.w * flip + vec3f(size * 0.5, 0.0) - begin;
    line = select(line, vec3f(1e-5), abs(line) < vec3f(1e-5, 1e-5, 0.0));
    // To the picture's edge, or as deep as it goes.
    let out = (select(vec2f(0.0), size, line.xy > vec2f(0.0)) - begin.xy) / line.xy;
    var end = min(1.0, min(out.x, out.y));
    if (line.z > 0.0) {
        end = min(end, (1.0 - begin.z) / line.z);
    }
    let top = i32(textureNumLevels(tex_a)) - 1;
    let ahead_of_edge = select(vec2f(0.0), vec2f(1.0), line.xy > vec2f(0.0));
    // (A hair past each edge, so that the next square is the next one.)
    let hair = 0.002 / max(abs(line.x), abs(line.y));
    var level = 0;
    // Out of its own pixel first.
    let leave = (floor(begin.xy) + ahead_of_edge - begin.xy) / line.xy;
    var t = min(leave.x, leave.y) + hair;
    var hit = -1.0;
    var sure = 0.0;
    for (var k = 0; k < 128 && t < end; k++) {
        let p = begin + line * t;
        let cell = exp2(f32(level));
        let square = floor(p.xy / cell);
        let edges = ((square + ahead_of_edge) * cell - begin.xy) / line.xy;
        let t_out = min(edges.x, edges.y) + hair;
        let near = nearest_in(vec2i(square), level);
        let z_out = begin.z + line.z * min(t_out, end);
        if (max(p.z, z_out) < near) {
            // Nothing in the square is as near as the ray: over it in one step.
            t = t_out;
            level = min(level + 1, top);
            continue;
        }
        if (level > 0) {
            // (Up to where it is as deep as the nearest thing there.)
            if (p.z < near && line.z > 0.0) {
                t = max(t, (near - begin.z) / line.z);
            }
            level -= 1;
            continue;
        }
        // It goes behind this pixel's surface, or was behind it when it came: just behind its face it has met it,
        // far behind it passes at its back.
        let crosses = p.z <= near;
        let deep = ahead(p.z);
        let gap = select(max(deep - ahead(near), 0.0) / (0.1 + 0.03 * deep), 0.0, crosses);
        if (near < 1.0 && gap < 1.0) {
            hit = select(t, clamp((near - begin.z) / line.z, t, t_out), crosses && line.z > 0.0);
            sure = 1.0 - smoothstep(0.3, 1.0, gap);
            break;
        }
        t = t_out;
    }
    let went = vec4f(way, 1.0);
    if (hit < 0.0) {
        return Found(vec4f(0.0), went);
    }
    let q = begin + line * hit;
    let uv = q.xy / size;
    let met = at_ndc(vec3f((uv * 2.0 - 1.0) * vec2f(1.0, -1.0), q.z));
    let rim = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let trust = sure * smoothstep(0.0, 0.08, rim) * (1.0 - smoothstep(0.2, 0.75, -dot(way, looks)));
    // Each ray stands for its share of the lobe.
    let spread = distance(met, from_p) * mirrors.w * mirrors.w * 0.35;
    let wide = spread * u.lens.w / select(ahead(q.z), 1.0, u.eye.w > 0.5);
    let seen = textureSampleLevel(picture, picture_sampler, uv, log2(max(wide, 1.0))).rgb;
    return Found(vec4f(clamp(seen, vec3f(0.0), vec3f(BRIGHTEST)), trust), went);
}

@fragment
fn fs_gathered(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let px = vec2i(at.xy);
    let weight = textureLoad(weight_tex, px, 0).rgb * u.lens.z;
    let mirrors = textureLoad(way_tex, px, 0);
    let fades = 1.0 - smoothstep(ROUGHEST - 0.2, ROUGHEST, mirrors.w);
    if (fades <= 0.0 || max(weight.r, max(weight.g, weight.b)) < 0.002) {
        discard;
    }
    let size = vec2i(textureDimensions(depth_tex));
    let z0 = textureLoad(depth_tex, px, 0);
    let here = select(ahead(z0), 1.0, u.eye.w > 0.5);
    let place = at_ndc(vec3f((at.xy / vec2f(size) * 2.0 - 1.0) * vec2f(1.0, -1.0), z0));
    let looks = select(normalize(place - u.eye.xyz), u.eye.xyz, u.eye.w > 0.5);
    let n = normalize(mirrors.xyz - looks + vec3f(1e-6));
    // Further out the rougher it is: a mirror's pixels have each their own. 24 places on a spiral, turned by chance.
    let reach = 14.0 * smoothstep(0.03, 0.45, mirrors.w) * f32(size.y) / 1080.0 + 5.0 * smoothstep(0.03, 0.2, mirrors.w);
    let places = select(24, 1, reach < 0.5);
    let turned = chance(at.xy + 31.0).x * 6.2831853;
    var sum = vec4f(0.0);
    var all = 0.0;
    for (var k = 0; k < places; k++) {
        let out = sqrt(f32(k) / 24.0) * reach;
        let angle = turned + f32(k) * 2.3999632;
        let q = clamp(px + vec2i(round(vec2f(cos(angle), sin(angle)) * out)), vec2i(0), size - 1);
        let way = textureLoad(tex_b, q, 0);
        let theirs = textureLoad(way_tex, q, 0);
        // Only from the same surface, or one much like it.
        let their_place = at_ndc(vec3f(((vec2f(q) + 0.5) / vec2f(size) * 2.0 - 1.0) * vec2f(1.0, -1.0), textureLoad(depth_tex, q, 0)));
        let apart = abs(dot(their_place - place, n)) / (here * 0.01 + 0.01);
        let alike = way.w * smoothstep(0.9, 0.98, dot(theirs.xyz, mirrors.xyz)) * max(1.0 - apart, 0.0)
            * (1.0 - smoothstep(0.05, 0.15, abs(theirs.w - mirrors.w)));
        if (alike <= 0.0) {
            continue;
        }
        // How strong the lobe is that way from here, for how likely it was to be looked from there. (The
        // neighbour's own normal, from what it mirrors: the eye sees both from nearly the same side.)
        let half_way = normalize(way.xyz - looks);
        let ours = lobe(clamp(dot(half_way, n), 0.0, 1.0), max(mirrors.w, 0.06));
        let odds = lobe(clamp(dot(half_way, normalize(theirs.xyz - looks)), 0.0, 1.0), max(theirs.w, 0.06));
        let counts = alike * clamp(ours / max(odds, 1e-6), 0.0, 4.0);
        let found = textureLoad(tex_a, q, 0);
        // (A spark counts for less, or it would be seen all about it.)
        let calm = 1.0 / (1.0 + max(found.r, max(found.g, found.b)) * 0.25);
        sum += vec4f(found.rgb * found.w, found.w) * (counts * calm);
        all += counts * calm;
    }
    if (all <= 0.0 || sum.w <= 0.0) {
        discard;
    }
    sum /= all;
    let had = clamp(textureLoad(env_tex, px, 0).rgb, vec3f(0.0), vec3f(BRIGHTEST));
    return vec4f(at_edges(px, (sum.rgb - had * sum.w) * weight * fades), 0.0);
}
