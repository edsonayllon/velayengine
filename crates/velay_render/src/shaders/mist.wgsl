// Ground mist (`Environment::mist`; mist.rs): a shallow layer of droplets lying in the low
// ground, in drifting banks. Walked at a quarter of the frame's size, smoothed there, then laid
// over the frame.

struct Mist {
    inv_view_proj: mat4x4f,
    cascade_vp: array<mat4x4f, 4>,
    cascade_splits: vec4f, // view depth where each cascade ends
    eye: vec4f,            // w cascade count
    forward: vec4f,        // w how far to walk, metres
    sun_dir: vec4f,        // the way its light goes
    sun_color: vec4f,      // times the mist's tint
    ambient: vec4f,        // the sky's light on it, times the tint
    layer: vec4f,          // x base, y depth, z droplets a metre, w how broken into banks
    field: vec4f,          // xy how far it has drifted, z a bank's breadth, w its slow change
    clear: vec4f,          // xy the middle of the clear round, z where mist begins, w where it is full
    lens: vec4f,           // x how far off the lens's blur begins (far past everything: no lens), y its
                           // widest disc, in pixels of the walk
    planes: vec4f,         // xy the camera's near and far planes
}

@group(0) @binding(0) var depth_tex: texture_depth_multisampled_2d;
@group(0) @binding(1) var<uniform> u: Mist;
@group(0) @binding(2) var shadow_map: texture_depth_2d_array;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var noise_tex: texture_3d<f32>;
@group(0) @binding(5) var noise_sampler: sampler; // (in fs_apply, one that holds at the edge)
@group(0) @binding(6) var air_tex: texture_2d<f32>;

const STEPS: u32 = 10u;

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Out {
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return Out(vec4f(xy * 2.0 - 1.0, 0.0, 1.0), vec2f(xy.x, 1.0 - xy.y));
}

// From the eye to what the pixel at `uv` shows.
fn reach(uv: vec2f) -> vec3f {
    let size = vec2i(textureDimensions(depth_tex));
    let d = textureLoad(depth_tex, clamp(vec2i(uv * vec2f(size)), vec2i(0), size - vec2i(1)), 0);
    let p = u.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, min(d, 0.99999), 1.0);
    return p.xyz / p.w - u.eye.xyz;
}

fn lit(p: vec3f) -> f32 {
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

// Droplets at `p`. Mist forms where the ground has cooled and lies there in banks: each is
// thickest at the ground, with a top that swells and sinks along it, and clear air between.
fn droplets(p: vec3f) -> f32 {
    let s = u.field.z;
    let q = p.xz - u.field.xy;
    // Two fields turned from each other, of breadths that don't divide, so no repeat shows.
    let turned = vec2f(q.x * 0.8 - q.y * 0.6, q.x * 0.6 + q.y * 0.8);
    let broad = textureSampleLevel(noise_tex, noise_sampler, vec3f(q / (3.0 * s), u.field.w), 0.0).x;
    let fine = textureSampleLevel(noise_tex, noise_sampler, vec3f(turned / (1.3 * s), p.y / s - 1.7 * u.field.w), 0.0).w;
    let n = broad * 0.6 + fine * 0.4;
    let bank = mix(1.0, smoothstep(0.42, 0.62, n), u.layer.w);
    let depth = u.layer.y * mix(1.0, 0.3 + 1.2 * smoothstep(0.4, 0.75, n), u.layer.w);
    let up = max(p.y - u.layer.x, 0.0) / depth;
    let round = smoothstep(u.clear.z, u.clear.w, distance(p.xz, u.clear.xy));
    return u.layer.z * bank * exp(-up * up) * round;
}

// x how much of what is behind the mist hides, y how much sunlight it sends to the eye, z how far
// in front of the camera what the pixel shows is.
@fragment
fn fs_march(i: Out) -> @location(0) vec4f {
    let to = reach(i.uv);
    let far = length(to);
    let dir = to / max(far, 1e-4);
    let ahead = dot(to, u.forward.xyz);
    // Only the part of the way under the layer's top.
    let top = u.layer.x + 2.6 * u.layer.y - u.eye.y;
    var near = 0.0;
    var end = min(far, u.forward.w);
    if (top < 0.0) {
        if (dir.y >= -1e-4) {
            return vec4f(0.0, 0.0, ahead, 1.0);
        }
        near = top / dir.y;
    } else if (dir.y > 1e-4) {
        end = min(end, top / dir.y);
    }
    if (near >= end) {
        return vec4f(0.0, 0.0, ahead, 1.0);
    }
    // Each pixel starts at its own place along the first step (as in shafts.wgsl).
    let px = vec2u(i.clip.xy) & vec2u(3u);
    let b = px.x ^ px.y;
    let order = ((b & 1u) << 3u) | ((px.y & 1u) << 2u) | (b & 2u) | ((px.y & 2u) >> 1u);
    let start = (f32(order) + 0.5) / 16.0;
    let step = (end - near) / f32(STEPS);
    var through = 1.0;
    var sunlit = 0.0;
    for (var k = 0u; k < STEPS; k++) {
        let p = u.eye.xyz + dir * (near + step * (f32(k) + start));
        let d = droplets(p);
        if (d > 1e-5) {
            let past = through * exp(-d * step);
            sunlit += (through - past) * lit(p);
            through = past;
        }
    }
    // Droplets throw sunlight mostly onward: mist glows looking toward a low sun and is plain
    // looking away from it (Henyey-Greenstein, g 0.6, over a little that goes every way).
    let c = dot(dir, -u.sun_dir.xyz);
    let onward = 0.64 / pow(1.36 - 1.2 * c, 1.5);
    return vec4f(1.0 - through, sunlit * (0.20 + 0.07 * onward), ahead, 1.0);
}

// How alike two distances are: mist behind a trunk stays off the trunk.
// (Well behind a lens's subject everything is soft, and one distance is as good as another.)
fn alike(a: f32, b: f32) -> f32 {
    let far = min(u.forward.w, u.lens.x * 1.5);
    let near = max(min(min(a, b), far), 0.1);
    return 1.0 / (0.03 + abs(min(a, far) - min(b, far)) / near);
}

// The mean of the 4x4 block about each pixel, over which the walk's starts are spread evenly.
@fragment
fn fs_smooth(i: Out) -> @location(0) vec4f {
    let size = vec2i(textureDimensions(air_tex));
    let at = vec2i(i.clip.xy);
    let far = textureLoad(air_tex, at, 0).z;
    var sum = vec2f(0.0);
    var weight = 0.0;
    for (var y = -1; y < 3; y++) {
        for (var x = -1; x < 3; x++) {
            let a = textureLoad(air_tex, clamp(at + vec2i(x, y), vec2i(0), size - vec2i(1)), 0).xyz;
            let w = alike(a.z, far);
            sum += a.xy * w;
            weight += w;
        }
    }
    return vec4f(sum / weight, far, 1.0);
}

// Mist lies over a frame the lens has already softened, so it is softened as much: spread over
// the disc the lens spreads what the pixel shows, taking nothing from the sharp subject.
@fragment
fn fs_lens(i: Out) -> @location(0) vec4f {
    let size = vec2i(textureDimensions(air_tex));
    let at = vec2i(i.clip.xy);
    let here = textureLoad(air_tex, at, 0).xyz;
    let disc = 0.5 * u.lens.y * max(1.0 - u.lens.x / max(here.z, 1e-3), 0.0);
    if (disc < 0.5) {
        return vec4f(here, 1.0);
    }
    var sum = here.xy;
    var weight = 1.0;
    for (var k = 0; k < 20; k++) {
        // Even over the disc (a sunflower's seeds).
        let away = sqrt((f32(k) + 0.5) / 20.0) * disc;
        let turn = f32(k) * 2.39996;
        let q = clamp(at + vec2i(round(vec2f(cos(turn), sin(turn)) * away)), vec2i(0), size - vec2i(1));
        let a = textureLoad(air_tex, q, 0).xyz;
        let w = smoothstep(u.lens.x, u.lens.x * 1.2, a.z);
        sum += a.xy * w;
        weight += w;
    }
    return vec4f(sum / weight, here.z, 1.0);
}

@fragment
fn fs_apply(i: Out) -> @location(0) vec4f {
    let frame_size = vec2i(textureDimensions(depth_tex));
    let d = textureLoad(depth_tex, clamp(vec2i(i.clip.xy), vec2i(0), frame_size - vec2i(1)), 0);
    let far = u.planes.x * u.planes.y / max(u.planes.y - d * (u.planes.y - u.planes.x), 1e-6);
    // Most of a frame is one surface under each four of the walk's pixels: their blend will do.
    let blend = textureSampleLevel(air_tex, noise_sampler, i.uv, 0.0).xyz;
    var air = blend.xy;
    if (alike(blend.z, far) < 20.0) {
        let size = vec2i(textureDimensions(air_tex));
        let q = i.uv * vec2f(size) - 0.5;
        let at = vec2i(floor(q));
        let f = q - floor(q);
        var sum = vec2f(0.0);
        var weight = 0.0;
        for (var y = 0; y < 2; y++) {
            for (var x = 0; x < 2; x++) {
                let a = textureLoad(air_tex, clamp(at + vec2i(x, y), vec2i(0), size - vec2i(1)), 0).xyz;
                let share = mix(1.0 - f, f, vec2f(f32(x), f32(y)));
                let w = share.x * share.y * alike(a.z, far) + 1e-5;
                sum += a.xy * w;
                weight += w;
            }
        }
        air = sum / weight;
    }
    return vec4f(u.ambient.rgb * air.x + u.sun_color.rgb * air.y, air.x);
}
