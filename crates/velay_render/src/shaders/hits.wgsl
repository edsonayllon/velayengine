// What a ray meets, lit (hits.rs), for the passes that follow it in the module. It follows scene.wgsl, whose sun,
// lamps, sky and rooms light the thing that the ray found, and is followed by rt.wgsl. Whoever follows it says in
// `met_around` what light there is from all round where a ray met something (w 0: the sky's, as far as anyone knows).

// A part of a thing that rays meet (`HitPart` in hits.rs).
struct MetPart {
    inst: u32,
    vertices: u32,
    indices: u32,
    pictures: u32,
    tiles: f32,
    span: f32,
    tinted: u32,
    pad: u32,
}

@group(3) @binding(0) var<storage, read> met_book: array<u32>;
@group(3) @binding(1) var<storage, read> met_parts: array<MetPart>;
@group(3) @binding(2) var met_pictures: texture_2d_array<f32>;
@group(3) @binding(3) var met_sampler: sampler;

fn met_normal(word: u32) -> vec3f {
    let f = unpack2x16snorm(word);
    var n = vec3f(f, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return n;
}

// <if lamp_rays>
// How much a lamp gives a dull white surface at `p`, whatever stands between: what it is chosen by.
fn lamp_gives(lt: Light, p: vec3f, n: vec3f) -> vec3f {
    // <if area>
    if (lt.kind.x > 2.5) {
        return area_light(lt, p, n, n, vec3f(1.0), 0.0, 1.0);
    }
    // </if area>
    let to_l = lt.pos_range.xyz - p;
    let d2 = dot(to_l, to_l);
    let q = d2 / (lt.pos_range.w * lt.pos_range.w);
    let l = to_l * inverseSqrt(max(d2, 1e-8));
    let nl = dot(n, l);
    if (q >= 1.0 || nl <= 0.0) {
        return vec3f(0.0);
    }
    var atten = (1.0 - q * q) * (1.0 - q * q) / (d2 + lt.shape.y);
    if (lt.kind.x > 1.5) {
        atten *= smoothstep(lt.dir_cos.w, mix(lt.dir_cos.w, 1.0, 0.2), dot(-l, normalize(lt.dir_cos.xyz)));
    }
    var light = lt.color_intensity.rgb * (lt.color_intensity.w * atten * nl / PI);
    // <if masks>
    light *= light_mask(lt, -l);
    // </if masks>
    return light;
}

// One lamp out of all that reach a place, each as likely as what it gives there is bright.
struct Drawn {
    lamp: Light,
    gives: vec3f, // what the one drawn gives
    all: vec3f,   // what all of them do
    bright: f32,  // how bright that is, one by one
    which: u32,   // its number: 1 and up, those of the crowd after the others; 0 none
}

const LAMP_BRIGHT = vec3f(0.2126, 0.7152, 0.0722);

// (Walks through them once, taking each in place of the last by its share so far; `dice` serves for all of them, as
// what is left of a throw is as even as the throw was.)
fn draw_lamp(p: vec3f, n: vec3f, dice_in: f32) -> Drawn {
    var d: Drawn;
    d.gives = vec3f(0.0);
    d.all = vec3f(0.0);
    d.bright = 0.0;
    d.which = 0u;
    var dice = dice_in;
    // <if lights>
    for (var k = 0u; k < min(frame.counts.x, MAX_LIGHTS); k++) {
        let gives = lamp_gives(frame.lights[k], p, n);
        let w = dot(gives, LAMP_BRIGHT);
        if (w > 0.0) {
            d.all += gives;
            d.bright += w;
            let share = w / d.bright;
            if (dice < share) {
                dice = dice / share;
                d.lamp = frame.lights[k];
                d.which = k + 1u;
                d.gives = gives;
            } else {
                dice = (dice - share) / max(1.0 - share, 1e-6);
            }
        }
    }
    // </if lights>
    // <if crowd>
    let cell = crowd_bucket(p);
    let cell_end = crowd_cells[cell + 1u];
    for (var at = crowd_cells[cell]; at < cell_end; at++) {
        let k = crowd_cells[at];
        let gives = lamp_gives(crowd_lamps[k], p, n);
        let w = dot(gives, LAMP_BRIGHT);
        if (w > 0.0) {
            d.all += gives;
            d.bright += w;
            let share = w / d.bright;
            if (dice < share) {
                dice = dice / share;
                d.lamp = crowd_lamps[k];
                d.which = MAX_LIGHTS + k + 1u;
                d.gives = gives;
            } else {
                dice = (dice - share) / max(1.0 - share, 1e-6);
            }
        }
    }
    // </if crowd>
    return d;
}

// Whether a lamp is seen from a place; of a glowing rectangle, a spot on it that `at` (0 to 1 each way) tells.
fn lamp_seen(lt: Light, origin: vec3f, at: vec2f) -> f32 {
    if (lt.kind.w < 0.5) {
        return 1.0;
    }
    var to = lt.pos_range.xyz - origin;
    // <if area>
    if (lt.kind.x > 2.5) {
        to += lt.right.xyz * (lt.right.w * (at.x * 2.0 - 1.0))
            + cross(lt.right.xyz, lt.dir_cos.xyz) * (lt.shape.x * (at.y * 2.0 - 1.0));
    }
    // </if area>
    let far = length(to);
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_tlas,
        RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0x4u, 0.0, max(far * 0.999 - 0.01, 0.0), origin, to / max(far, 1e-6)));
    while (rayQueryProceed(&rq)) {}
    return f32(rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE);
}

// What the lamps add to what a ray met: one of them is asked for its shadow, and stands for all.
fn met_lamps(p: vec3f, origin: vec3f, n: vec3f, v: vec3f, base: vec3f, metallic: f32, rough: f32, pixel: vec2f) -> vec3f {
    let d = draw_lamp(p, n, rt_noise(pixel + 71.0));
    let w = dot(d.gives, LAMP_BRIGHT);
    if (w <= 0.0) {
        return vec3f(0.0);
    }
    let seen = lamp_seen(d.lamp, origin, vec2f(rt_noise(pixel + 13.0), rt_noise(pixel.yx + 29.0)));
    if (seen <= 0.0) {
        return vec3f(0.0);
    }
    let many = d.bright / w;
    // <if area>
    if (d.lamp.kind.x > 2.5) {
        return area_light(d.lamp, p, n, v, base, metallic, rough) * many;
    }
    // </if area>
    return point_light(d.lamp, p, n, v, base, metallic, rough) * many;
}
// </if lamp_rays>

// The light that comes back along a ray, and 1; or nothing and 0 where it meets nothing. `wide` is how many metres
// the ray stands for where it starts, and `widens` how many more for each metre it goes.
fn met_light(origin: vec3f, dir: vec3f, wide: f32, widens: f32, pixel: vec2f) -> vec4f {
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_tlas, RayDesc(RAY_FLAG_NONE, 0x2u, 0.0, 1.0e4, origin, dir));
    while (rayQueryProceed(&rq)) {}
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == RAY_QUERY_INTERSECTION_NONE) {
        return vec4f(0.0);
    }
    let part = met_parts[hit.instance_custom_data + hit.geometry_index];
    let inst = instances[part.inst];
    let p = origin + dir * hit.t;
    let share = vec3f(1.0 - hit.barycentrics.x - hit.barycentrics.y, hit.barycentrics);
    var n = vec3f(0.0);
    var uv = vec2f(0.0);
    var tint = vec3f(0.0);
    for (var k = 0u; k < 3u; k++) {
        let v = part.vertices + met_book[part.indices + hit.primitive_index * 3u + k] * 4u;
        n += met_normal(met_book[v]) * share[k];
        uv += bitcast<vec2f>(vec2u(met_book[v + 1u], met_book[v + 2u])) * share[k];
        tint += unpack4x8unorm(met_book[v + 3u]).rgb * share[k];
    }
    n = normalize(model_normal(inst, n) + vec3f(0.0, 1e-9, 0.0));
    n = select(n, -n, dot(n, dir) > 0.0);

    var base = inst.base_color.rgb;
    var glow = inst.emissive_metallic.rgb;
    if (part.tinted > 0u) {
        base *= tint * tint;
    }
    // As coarse as what the ray stands for. (The coarsest where the coordinates say nothing: its mean colour.)
    let scale = length(vec3f(inst.row0.x, inst.row1.x, inst.row2.x));
    let texels = (wide + widens * hit.t) * part.tiles / max(part.span * scale, 1e-6) * 64.0;
    let level = select(clamp(log2(max(texels, 1.0)), 0.0, 6.0), 6.0, part.span * scale > 1e6);
    let colour = part.pictures & 0xffffu;
    if (colour > 0u) {
        base *= textureSampleLevel(met_pictures, met_sampler, uv * part.tiles, colour - 1u, level).rgb;
    }
    let glows = part.pictures >> 16u;
    if (glows > 0u) {
        glow *= textureSampleLevel(met_pictures, met_sampler, uv * part.tiles, glows - 1u, level).rgb;
    }
    let mode = inst.params.y % 4.0;
    if (mode > 0.5 && mode < 1.5) {
        return vec4f(base + glow, 1.0);
    }

    // The same light as the scene's own surfaces have (`fs_main` in scene.wgsl).
    let v = -dir;
    let rough = max(inst.params.x, 0.05);
    let metallic = inst.emissive_metallic.w;
    var color = glow;
    let off = rt_origin(p, n);
    if (frame.sun_dir.w > 0.5) {
        let l = -frame.sun_dir.xyz;
        let ndl = dot(n, l);
        if (ndl > 0.0) {
            var sun = frame.sun_color.rgb;
            // <if masks>
            sun *= sun_mask(p);
            // </if masks>
            // <if weather>
            sun *= cloud_sun(p);
            // </if weather>
            if (frame.sun_color.w > 0.5) {
                // (Figures, which no ray meets, shade by the maps, where those reach.)
                sun *= far_shadow(p, n, ndl) * rt_trace_sun(off, l, 0.0, 1u, pixel);
            }
            color += brdf(n, v, l, base, metallic, rough) * sun;
        }
    }
    // <if lamp_rays>
    color += met_lamps(p, off, n, v, base, metallic, rough, pixel);
    // </if lamp_rays>
    // <unless lamp_rays>
    // <if lights>
    for (var k = 0u; k < min(frame.counts.x, MAX_LIGHTS); k++) {
        // <if area>
        if (frame.lights[k].kind.x > 2.5) {
            color += area_light(frame.lights[k], p, n, v, base, metallic, rough);
            continue;
        }
        // </if area>
        color += point_light(frame.lights[k], p, n, v, base, metallic, rough);
    }
    // </if lights>
    // <if crowd>
    let cell = crowd_bucket(p);
    let cell_end = crowd_cells[cell + 1u];
    for (var at = crowd_cells[cell]; at < cell_end; at++) {
        let k = crowd_cells[at];
        // <if area>
        if (crowd_lamps[k].kind.x > 2.5) {
            color += area_light(crowd_lamps[k], p, n, v, base, metallic, rough);
            continue;
        }
        // </if area>
        color += point_light(crowd_lamps[k], p, n, v, base, metallic, rough);
    }
    // </if crowd>
    // </unless lamp_rays>
    let f0 = mix(vec3f(0.04), base, metallic);
    let gz = 1.0 - max(dot(n, v), 1e-4);
    let fr = f0 + (max(vec3f(1.0 - rough), f0) - f0) * (gz * gz * gz * gz * gz);
    var hemi = ambient_light(n);
    // <if probes>
    let clear = hemi;
    // </if probes>
    // <if weather>
    hemi = clouded(hemi);
    // </if weather>
    let r = reflect(dir, n);
    var mirrored = textureSampleLevel(env_cube, env_sampler, r, rough * (ENV_LEVELS - 1.0)).rgb;
    // <if weather>
    mirrored = clouded(mirrored);
    // </if weather>
    mirrored = mix(mirrored, hemi, rough * rough * (1.0 - frame.ambient.w)) * frame.sky_zenith.w;
    var around = hemi * frame.sky_zenith.w;
    // <if probes>
    let luma = vec3f(0.2126, 0.7152, 0.0722);
    // (Live light is read a little toward the eye, which for this surface is where the ray came from.)
    let gap = abs(frame.probe_size.w);
    let baked = probes_read(p, p + n * gap * 0.35 - dir * min(gap * 0.35, hit.t * 0.7), n);
    let less = select(dot(hemi, luma) / max(dot(clear, luma), 1e-4), 1.0, frame.probe_size.w < 0.0);
    let was = max(dot(around, luma), 1e-4);
    around = mix(around, baked.rgb * less, baked.w);
    mirrored *= mix(1.0, clamp(dot(baked.rgb * less, luma) / was, 0.0, 1.0), baked.w);
    // </if probes>
    // <if bounce>
    let known = met_around(p, n, pixel);
    if (known.w > 0.0) {
        let bright = dot(known.rgb, vec3f(0.2126, 0.7152, 0.0722));
        mirrored *= clamp(bright / max(dot(around, vec3f(0.2126, 0.7152, 0.0722)), 1e-4), 0.0, 1.0);
        around = known.rgb;
    }
    // </if bounce>
    // <if mirrors>
    let room = room_light(p, r, rough);
    mirrored = room.rgb + mirrored * room.w;
    // </if mirrors>
    color += base * (1.0 - metallic) * around * (1.0 - fr) + mirrored * fr;
    return vec4f(hazed(color, p), 1.0);
}
