// Light shafts: how much sunlit air lies between the eye and what each pixel shows (shafts.rs).

struct Shafts {
    inv_view_proj: mat4x4f,
    cascade_vp: array<mat4x4f, 4>,
    cascade_splits: vec4f, // view depth where each cascade ends
    eye: vec4f,            // w cascade count
    forward: vec4f,        // w how far to walk, metres
    sun_dir: vec4f,        // the way its light goes; w strength
    sun_color: vec4f,
    mist: vec4f,           // x the height ground fog lies up to, y the metres it thins over (0: none)
}

@group(0) @binding(0) var depth_tex: texture_depth_multisampled_2d;
@group(0) @binding(1) var<uniform> u: Shafts;
@group(0) @binding(2) var shadow_map: texture_depth_2d_array;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var air_tex: texture_2d<f32>;

const STEPS: u32 = 24u;
// Light scattered a metre of air at a strength of 1.
const HAZE: f32 = 0.02;

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Out {
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return Out(vec4f(xy * 2.0 - 1.0, 0.0, 1.0), vec2f(xy.x, 1.0 - xy.y));
}

fn depth_at(uv: vec2f) -> f32 {
    let size = vec2i(textureDimensions(depth_tex));
    return textureLoad(depth_tex, clamp(vec2i(uv * vec2f(size)), vec2i(0), size - vec2i(1)), 0);
}

// From the eye to what the pixel at `uv` shows.
fn reach(uv: vec2f) -> vec3f {
    // (Just short of the far plane, where the unprojection is still well behaved.)
    let p = u.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, min(depth_at(uv), 0.99999), 1.0);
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

@fragment
fn fs_march(i: Out) -> @location(0) vec4f {
    let to = reach(i.uv);
    let far = length(to);
    let dir = to / max(far, 1e-4);
    let walk = min(far, u.forward.w);
    // Each pixel starts at its own place along the first step; the smoothing pass takes the mean
    // over a 4x4 block, in which this pattern takes 16 even values once each.
    let px = vec2u(i.clip.xy) & vec2u(3u);
    let b = px.x ^ px.y;
    let order = ((b & 1u) << 3u) | ((px.y & 1u) << 2u) | (b & 2u) | ((px.y & 2u) >> 1u);
    let start = (f32(order) + 0.5) / 16.0;
    let step = walk / f32(STEPS);
    var sum = 0.0;
    for (var k = 0u; k < STEPS; k++) {
        let p = u.eye.xyz + dir * (step * (f32(k) + start));
        var thick = 1.0;
        if (u.mist.y > 0.0) {
            thick = exp(-max(p.y - u.mist.x, 0.0) / u.mist.y);
        }
        sum += lit(p) * thick;
    }
    // Droplets throw light mostly onward, so shafts show best looking toward the sun
    // (Henyey-Greenstein, g 0.7, over a little that goes every way).
    let c = dot(dir, -u.sun_dir.xyz);
    let onward = 0.51 / pow(1.49 - 1.4 * c, 1.5) / 12.566;
    let amount = sum * step * HAZE * u.sun_dir.w * (onward * 0.8 + 0.2 * 0.0796);
    return vec4f(amount, far, 0.0, 1.0);
}

// The mean of the 4x4 block about each pixel, of those as far off as it is: a shaft behind a tree
// doesn't run over the trunk's edge.
@fragment
fn fs_apply(i: Out) -> @location(0) vec4f {
    let far = length(reach(i.uv));
    let size = vec2i(textureDimensions(air_tex));
    let at = vec2i(floor(i.uv * vec2f(size) - 1.5));
    var sum = 0.0;
    var weight = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let a = textureLoad(air_tex, clamp(at + vec2i(x, y), vec2i(0), size - vec2i(1)), 0).xy;
            // Past the walk's end distance no longer matters.
            let apart = abs(min(a.y, u.forward.w) - min(far, u.forward.w));
            let w = 1.0 / (0.02 + apart / max(min(far, u.forward.w), 0.1));
            sum += a.x * w;
            weight += w;
        }
    }
    return vec4f(u.sun_color.rgb * (sum / weight), 0.0);
}
