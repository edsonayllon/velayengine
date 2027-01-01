// Smoke and fire (`Smoke`; gas.rs): the box each is in, walked through from the eye to what is behind it.

struct Gas {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    out: mat4x4f,          // from the box, whose sides are at 0 and 1, to the world
    into: mat4x4f,
    cascade_vp: array<mat4x4f, 4>,
    cascade_splits: vec4f, // view depth where each cascade ends
    eye: vec4f,            // w cascade count
    forward: vec4f,        // w below 0 where the box is mirrored, which turns its sides over
    sun_dir: vec4f,        // the way its light goes
    sun_color: vec4f,      // times the smoke's colour
    ambient: vec4f,        // the sky's light on it, times its colour
    fire: vec4f,           // the colour of the flames, w how brightly they burn
    cells: vec4f,          // how many each way, w how much a metre of the thickest hides
    fog: vec4f,            // rgb, w density
    fog_shape: vec4f,      // x the height the fog lies up to, y the metres it thins over
}

@group(0) @binding(0) var<uniform> u: Gas;
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;
@group(0) @binding(2) var shadow_map: texture_depth_2d_array;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
// r how much smoke (its root), g heat, b how much sunlight gets there through the rest, a of the sky's
@group(1) @binding(0) var air_tex: texture_3d<f32>;
@group(1) @binding(1) var air_sampler: sampler;

struct Out {
    @builtin(position) clip: vec4f,
}

// The far sides of the box, so that it is drawn from within too.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Out {
    // Three sides that meet in a corner and the three across from them, two triangles each.
    let side = vi / 6u;
    let axis = side % 3u;
    var quad = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0))[vi % 6u];
    if (u.forward.w < 0.0) {
        quad = quad.yx;
    }
    var p = vec3f(quad, 0.0);
    if (side >= 3u) {
        p = vec3f(quad.yx, 1.0);
    }
    if (axis == 1u) {
        p = p.zxy;
    } else if (axis == 2u) {
        p = p.yzx;
    }
    return Out(u.view_proj * u.out * vec4f(p, 1.0));
}

fn unproject(uv: vec2f, z: f32) -> vec3f {
    let p = u.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    return p.xyz / p.w;
}

fn sunlit(p: vec3f) -> f32 {
    let away = dot(p - u.eye.xyz, u.forward.xyz);
    let count = u32(u.eye.w);
    for (var c = 0u; c < count; c++) {
        if (away > u.cascade_splits[c]) {
            continue;
        }
        let q = u.cascade_vp[c] * vec4f(p, 1.0);
        let uv = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
        if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || q.z > 1.0) {
            continue;
        }
        return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, c, q.z);
    }
    return 1.0;
}

// As in particles.wgsl.
fn fog_rise(y: f32, base: f32, falloff: f32) -> f32 {
    let up = max(y - base, 0.0);
    return min(y - base, 0.0) + falloff * (1.0 - exp(-up / falloff));
}

fn fog_between(a: f32, b: f32, len: f32, base: f32, falloff: f32) -> f32 {
    if (falloff <= 0.0) {
        return len;
    }
    if (abs(b - a) < 1e-3) {
        return len * exp(-max(a - base, 0.0) / falloff);
    }
    return len * (fog_rise(b, base, falloff) - fog_rise(a, base, falloff)) / (b - a);
}

@fragment
fn fs_main(i: Out) -> @location(0) vec4f {
    let size = vec2f(textureDimensions(depth_tex));
    let uv = i.clip.xy / size;
    let scene = textureLoad(depth_tex, vec2i(i.clip.xy), 0);
    let begin = unproject(uv, 0.0);
    let to = unproject(uv, min(scene, 0.999999));
    let way = to - begin;
    let far = length(way);
    let dir = way / max(far, 1e-5);
    // Where that goes through the box.
    let a = (u.into * vec4f(begin, 1.0)).xyz;
    let d = (u.into * vec4f(dir, 0.0)).xyz;
    let flat = select(d, vec3f(1e-7), abs(d) < vec3f(1e-7));
    let t0 = -a / flat;
    let t1 = (vec3f(1.0) - a) / flat;
    let lo = min(t0, t1);
    let hi = max(t0, t1);
    let near = max(max(lo.x, max(lo.y, lo.z)), 0.0);
    let end = min(min(hi.x, min(hi.y, hi.z)), far);
    if (near >= end) {
        discard;
    }
    // A step is less than half a cell, and each pixel begins at its own place along the first.
    let across = length(d * u.cells.xyz) * (end - near);
    let steps = u32(clamp(ceil(across * 2.5), 4.0, 200.0));
    let step = (end - near) / f32(steps);
    let start = fract(52.9829189 * fract(dot(floor(i.clip.xy), vec2f(0.06711056, 0.00583715))));
    // Smoke throws sunlight mostly onward, a little back (two lobes of Henyey-Greenstein).
    let c = dot(dir, -u.sun_dir.xyz);
    let onward = 0.75 / pow(1.25 - 1.0 * c, 1.5);
    let phase = 0.45 + 0.35 * onward;
    var through = 1.0;
    var light = vec3f(0.0);
    var seen = 0.0;
    var where_seen = 0.0;
    var sun = 1.0;
    for (var k = 0u; k < steps; k++) {
        let t = near + step * (f32(k) + start);
        let p = a + d * t;
        let v = textureSampleLevel(air_tex, air_sampler, p, 0.0);
        // Thinning out before the sides, so that they don't show.
        let side = min(p, vec3f(1.0) - p) * u.cells.xyz;
        let edge = smoothstep(0.5, 2.5, min(min(side.x, side.z), (1.0 - p.y) * u.cells.y));
        let smoke = v.r * v.r * edge;
        let hot = v.g * edge;
        if (smoke < 1e-3 && hot < 0.05) {
            continue;
        }
        // Flames hide a little themselves.
        let burns = smoothstep(0.12, 0.75, hot) * min(u.fire.w, 1.0);
        let thick = smoke * u.cells.w + burns * 1.5;
        let past = through * exp(-thick * step);
        // The world's shadows change slowly along the way.
        if (k % 3u == 0u || through == 1.0) {
            sun = sunlit(begin + dir * t);
        }
        if (thick > 1e-5) {
            let lit = u.sun_color.rgb * (v.b * sun * phase) + u.ambient.rgb * (0.25 + 0.75 * v.a);
            light += lit * (through - past) * (smoke * u.cells.w / thick);
            seen += through - past;
            where_seen += (through - past) * t;
        }
        // Hotter is paler: red at the tips, yellow within.
        let pale = mix(u.fire.rgb, vec3f(1.0, 0.5, 0.12), smoothstep(0.4, 1.0, hot));
        light += pale * (u.fire.w * hot * hot * hot * 22.0 * smoothstep(0.1, 0.3, hot) * (through + past) * 0.5 * step);
        through = past;
        if (through < 0.01) {
            break;
        }
    }
    let alpha = 1.0 - through;
    if (alpha < 0.001 && max(light.r, max(light.g, light.b)) < 0.0005) {
        discard;
    }
    if (u.fog.w > 0.0) {
        let at = begin + dir * select(near, where_seen / max(seen, 1e-5), seen > 1e-5);
        let clear = exp(-u.fog.w * fog_between(u.eye.y, at.y, distance(u.eye.xyz, at), u.fog_shape.x, u.fog_shape.y));
        light = mix(u.fog.rgb * alpha, light, clear);
    }
    // (No more than half a float holds: what is over that would spread as black squares.)
    return vec4f(min(light, vec3f(6e4)), alpha);
}
