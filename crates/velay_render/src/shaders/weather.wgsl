// The weather (`Weather`; weather.rs): clouds with a depth, lightning, falling rain and snow, and
// the shimmer of hot ground. Drawn over the lit scene, reading its depth.

struct Sky {
    inv_view_proj: mat4x4f,
    view_proj: mat4x4f,
    shelter: mat4x4f,   // the view straight down that says what stands under a roof
    eye: vec4f,         // w that map's layer + 1 (0 = none)
    sun_dir: vec4f,     // the way its light goes; w 1 if there is one
    sun_color: vec4f,
    skylight: vec4f,    // the sky's own light, as it is drawn; w how closed the sky is
    haze: vec4f,        // the colour of a closed sky; w lightning, 0 to 1
    fog: vec4f,         // its colour, w how much of it the weather adds, a metre
    fog_layer: vec4f,   // x how many metres of it lie over the eye, y 1 if the sky has it already, z how far
                        // the clouds have boiled up
    layer: vec4f,       // x where clouds begin, y how tall they grow, z how thick to light, w rain
    clouds: vec4f,      // (these two as in cloud_map.wgsl)
    drift: vec4f,
    strike: vec4f,      // xy where lightning struck, z a number of its own, w how far a step may go
    // What falls: where its box is and how far through it all has come.
    middle: vec4f,      // w the clock
    rain: vec4f,        // xyz how far, w how many
    rain_way: vec4f,    // xyz the streak of one, w how plainly it shows
    snow: vec4f,
    falls_lit: vec4f,   // the light on what falls
    size: vec4f,        // xy the picture's, z the angle of a pixel, w the heat's shimmer
}

@group(0) @binding(0) var<uniform> u: Sky;
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;
@group(0) @binding(2) var vein_noise: texture_3d<f32>;
@group(0) @binding(3) var vein_sampler: sampler;
@group(0) @binding(4) var puffs: texture_3d<f32>;
@group(0) @binding(5) var roofs: texture_depth_2d_array;
@group(0) @binding(6) var picture: texture_2d<f32>; // the walked clouds, or the lit scene

const STEPS: u32 = 44u;
const PI: f32 = 3.14159265;
// Half the reciprocal of the earth's radius: how fast ground falls away with distance squared.
const FALL_AWAY: f32 = 7.86e-8;
const FALL_BOX = vec3f(18.0, 14.0, 18.0);

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Out {
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return Out(vec4f(xy * 2.0 - 1.0, 0.0, 1.0), vec2f(xy.x, 1.0 - xy.y));
}

fn depth_at(px: vec2f) -> f32 {
    let size = vec2i(textureDimensions(depth_tex));
    return textureLoad(depth_tex, clamp(vec2i(px), vec2i(0), size - vec2i(1)), 0);
}

// From the eye to what stands at a pixel; where nothing does, w is 0 and it is a way to look.
fn reach(uv: vec2f) -> vec4f {
    let z = depth_at(uv * u.size.xy);
    let p = u.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, select(0.99999, z, z < 1.0), 1.0);
    return vec4f(p.xyz / p.w - u.eye.xyz, select(0.0, 1.0, z < 1.0));
}

fn hash1(n: f32) -> f32 {
    return fract(sin(n * 12.9898) * 43758.547);
}

// ----- clouds -----

// Where along `d` a point is `up` metres over the eye, over ground that curves away: the first time
// and the last, or none at all (x > y).
fn at_height(d: vec3f, up: f32) -> vec2f {
    let a = max(dot(d.xz, d.xz) * FALL_AWAY, 1e-12);
    let under = d.y * d.y + 4.0 * a * up;
    if (under < 0.0) {
        return vec2f(1.0, 0.0);
    }
    let s = sqrt(under);
    if (d.y >= 0.0) {
        return vec2f(-(d.y + s) / (2.0 * a), 2.0 * up / max(d.y + s, 1e-9));
    }
    return vec2f(-2.0 * up / (s - d.y), (s - d.y) / (2.0 * a));
}

fn puff(p: vec3f) -> f32 {
    return textureSampleLevel(puffs, vein_sampler, p, 0.0).r;
}

// How thick the cloud is at `p`, whose height in the layer is `h`.
fn cloud(p: vec3f, h: f32, fine: bool) -> f32 {
    if (h <= 0.0 || h >= 1.0) {
        return 0.0;
    }
    let cover = cloud_over(p.xz, u.clouds, u.drift);
    // Flat below, heaped above: only the middle of a cloud reaches the top.
    let shape = (cover - h * h * 0.95) * smoothstep(0.0, 0.1, h);
    if (shape <= 0.0) {
        return 0.0;
    }
    // Billows, that boil slowly upward. (Whole numbers of them in what `drift.xy` repeats over.)
    let q = vec3f(p.xz - u.drift.xy, p.y * 1.3).xzy / u.clouds.y - vec3f(0.0, u.fog_layer.z, 0.0);
    var hollow = 1.0 - puff(q * 3.0);
    if (fine) {
        hollow = hollow * 0.62 + (1.0 - puff(q * 8.0)) * 0.26 + (1.0 - puff(q * 21.0)) * 0.12;
    }
    return clamp((shape - hollow * 0.42) * 2.2, 0.0, 1.0);
}

fn onward(c: f32, g: f32) -> f32 {
    return (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5));
}

@fragment
fn fs_march(i: Out) -> @location(0) vec4f {
    let to = reach(i.uv);
    let far = length(to.xyz);
    let d = to.xyz / max(far, 1e-4);
    let floor_up = u.layer.x - u.eye.y;
    let roof_up = floor_up + u.layer.y;
    let roof = at_height(d, roof_up);
    let base = at_height(d, floor_up);
    // Into the layer and out of it again.
    var enter = max(roof.x, 0.0);
    var leave = roof.y;
    if (base.y >= base.x) {
        if (base.x > enter) {
            leave = min(leave, base.x);
        } else if (base.y > enter) {
            enter = base.y;
        }
    }
    if (to.w > 0.5) {
        leave = min(leave, far);
    }
    // (2 says that this pixel shows something nearer, and nothing of the sky.)
    if (roof.x > roof.y || leave <= enter) {
        return vec4f(0.0, 0.0, 0.0, select(1.0, 2.0, to.w > 0.5));
    }
    if (enter > 120000.0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    leave = min(leave, enter + u.layer.y * 9.0);
    // Each pixel of a 4x4 block starts at its own place in the first step (as in shafts.wgsl).
    let px = vec2u(i.clip.xy) & vec2u(3u);
    let b = px.x ^ px.y;
    let order = ((b & 1u) << 3u) | ((px.y & 1u) << 2u) | (b & 2u) | ((px.y & 2u) >> 1u);
    let step = (leave - enter) / f32(STEPS);
    let c = dot(d, -u.sun_dir.xyz);
    // Light scattered once, twice and again: each time dimmer, wider and less shaded (Wrenninge).
    let once = mix(onward(c, 0.75), onward(c, -0.2), 0.4) * 3.2;
    let twice = mix(onward(c, 0.4), onward(c, -0.1), 0.4) * 2.0;
    let more = onward(c, 0.15) * 1.3;
    let thick = 0.022 * u.layer.z;
    var light = vec3f(0.0);
    var left = 1.0;
    for (var k = 0u; k < STEPS; k++) {
        let t = enter + step * (f32(k) + (f32(order) + 0.5) / 16.0);
        let p = u.eye.xyz + d * t;
        let h = (p.y + dot(d.xz, d.xz) * t * t * FALL_AWAY - u.layer.x) / u.layer.y;
        let here = cloud(p, h, t < 40000.0);
        if (here <= 0.0) {
            continue;
        }
        var glow = mix(u.skylight.rgb * (1.0 - 0.5 * u.layer.w), u.haze.rgb, u.skylight.w) * (0.4 + 0.5 * h + 0.3 * u.skylight.w);
        if (u.sun_dir.w > 0.5) {
            var over = 0.0;
            var before = 0.0;
            for (var j = 1; j <= 4; j++) {
                let along = u.layer.y * 0.05 * f32(j * j);
                let q = p - u.sun_dir.xyz * (along + before) * 0.5;
                over += cloud(q, h - u.sun_dir.y * (along + before) * 0.5 / u.layer.y, false) * (along - before);
                before = along;
            }
            over *= thick;
            glow += u.sun_color.rgb * (1.0 - 0.45 * u.layer.w)
                * (once * exp(-over) + twice * exp(-over * 0.35) + more * exp(-over * 0.1));
        }
        if (u.haze.w > 0.0) {
            let off = distance(p.xz, u.strike.xy) / 1500.0;
            glow += vec3f(1.6, 1.8, 2.4) * (u.haze.w * exp(-off * off));
        }
        let passed = exp(-here * thick * step);
        light += glow * (left * (1.0 - passed));
        left *= passed;
        if (left < 0.01) {
            left = 0.0;
            break;
        }
    }
    // Lost in the air a long way off.
    let seen = exp(-max(enter - 9000.0, 0.0) / 12000.0);
    return vec4f(min(light * seen, vec3f(6e4)), mix(1.0, left, seen));
}

// The bolt itself: a jagged line from the clouds to the ground.
fn bolt(d: vec3f, far: f32) -> f32 {
    let to = u.strike.xy - u.eye.xz;
    let off = length(to);
    let way = to / max(off, 1.0);
    let ahead = dot(d.xz, way);
    if (ahead < 0.05 || off / ahead > far) {
        return 0.0;
    }
    let y = u.eye.y + d.y * off / ahead;
    if (y > u.layer.x + 60.0) {
        return 0.0;
    }
    let side = dot(d.xz, vec2f(-way.y, way.x)) * off / ahead;
    var line = 0.0;
    var wide = 90.0;
    var tall = 260.0;
    for (var k = 0; k < 4; k++) {
        let at = y / tall + u.strike.z * 97.0 + f32(k) * 13.7;
        line += (mix(hash1(floor(at)), hash1(floor(at) + 1.0), fract(at)) - 0.5) * wide;
        wide *= 0.42;
        tall *= 0.37;
    }
    let away = abs(side - line);
    let core = max(1.5, off * u.size.z * 0.9);
    return (exp(-away * away / (core * core)) * 14.0 + 0.5 / (1.0 + away * away / 1600.0)) * smoothstep(u.layer.x + 60.0, u.layer.x - 200.0, y);
}

@fragment
fn fs_clouds(i: Out) -> @location(0) vec4f {
    let to = reach(i.uv);
    let far = select(1e9, length(to.xyz), to.w > 0.5);
    let d = normalize(to.xyz);
    // The mean of the 4x4 block about this pixel, of those that show the sky as it does, or something as
    // far off: clouds don't run over the edge of what stands before them.
    let size = vec2i(textureDimensions(picture));
    let at = vec2i(floor(i.uv * vec2f(size) - 1.5));
    var sum = vec4f(0.0);
    var count = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let from_px = clamp(at + vec2i(x, y), vec2i(0), size - vec2i(1));
            let a = textureLoad(picture, from_px, 0);
            var alike = a.w < 1.5;
            if (alike) {
                let there = reach((vec2f(from_px) + 0.5) / vec2f(size));
                alike = there.w == to.w && (to.w < 0.5 || abs(length(there.xyz) - far) < far * 0.1);
            }
            if (alike) {
                sum += a;
                count += 1.0;
            }
        }
    }
    var c = vec4f(0.0, 0.0, 0.0, 1.0);
    if (count > 0.0 && far > u.strike.w) {
        c = sum / count;
    }
    var light = c.rgb;
    var left = c.w;
    if (to.w < 0.5) {
        // Behind the clouds a closed sky is one grey, down to the horizon.
        light += u.haze.rgb * (u.skylight.w * left);
        left *= 1.0 - u.skylight.w;
        if (u.fog.w > 0.0) {
            let clear = exp(-u.fog.w * u.fog_layer.x / max(d.y, 0.02));
            let veiled = select(1.0, 1.0 - left, u.fog_layer.y > 0.5);
            light = light * clear + u.fog.rgb * ((1.0 - clear) * veiled);
            left *= select(clear, 1.0, u.fog_layer.y > 0.5);
        }
    }
    if (u.haze.w > 0.0) {
        light += vec3f(0.75, 0.85, 1.2) * (bolt(d, far) * smoothstep(0.25, 0.7, u.haze.w));
    }
    return vec4f(light, left);
}

// ----- rain and snow -----

struct Drop {
    @builtin(position) clip: vec4f,
    @location(0) at: vec2f,
    @location(1) @interpolate(flat) shows: f32,
    @location(2) @interpolate(flat) flake: f32,
}

fn sheltered(p: vec3f) -> bool {
    if (u.eye.w < 0.5) {
        return false;
    }
    let q = u.shelter * vec4f(p, 1.0);
    let uv = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
    if (any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0))) {
        return false;
    }
    return q.z > textureLoad(roofs, vec2i(uv * vec2f(textureDimensions(roofs))), i32(u.eye.w) - 1, 0);
}

@vertex
fn vs_drop(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Drop {
    let corner = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
    let n = f32(ii);
    let flake = n >= u.rain.w;
    let h = fract(vec3f(n * 0.8191725 + 0.137, n * 0.6710436 + 0.419, n * 0.5497005 + 0.733));
    let fallen = select(u.rain.xyz, u.snow.xyz, flake);
    var p = u.middle.xyz + (fract(h + fallen) - 0.5) * FALL_BOX;
    if (flake) {
        // Each its own way down.
        let t = u.middle.w * (0.7 + h.x) + h.y * 40.0;
        p += vec3f(sin(t), 0.3 * sin(t * 1.7), cos(t * 1.3)) * 0.18;
    }
    let to = p - u.eye.xyz;
    let far = length(to);
    // They come and go at the box's sides, and none hits the eye.
    let side = max(abs(p.x - u.middle.x) / FALL_BOX.x, abs(p.z - u.middle.z) / FALL_BOX.z) * 2.0;
    var shows = smoothstep(1.0, 0.75, side) * smoothstep(0.3, 1.0, far);
    if (sheltered(p)) {
        shows = 0.0;
    }
    let along = normalize(u.rain_way.xyz);
    let across = normalize(cross(along, to) + vec3f(1e-5, 0.0, 0.0));
    // Never finer than a pixel, and the fainter for being drawn wider than they are.
    let own = select(0.0014, 0.007 + 0.006 * h.z, flake);
    let wide = max(own, far * u.size.z * select(0.55, 1.3, flake));
    var o: Drop;
    if (flake) {
        let up = normalize(cross(to, across));
        p += (across * corner.x + up * corner.y) * wide;
        shows *= 0.95 * own / wide;
    } else {
        p += across * (corner.x * wide) + u.rain_way.xyz * (corner.y * 0.5 * (0.6 + 0.8 * h.x));
        shows *= u.rain_way.w * sqrt(own / wide);
    }
    o.clip = u.view_proj * vec4f(p, 1.0);
    if (shows <= 0.0) {
        o.clip = vec4f(2.0, 2.0, 2.0, 1.0);
    }
    o.at = corner;
    o.shows = shows;
    o.flake = select(0.0, 1.0, flake);
    return o;
}

@fragment
fn fs_drop(i: Drop) -> @location(0) vec4f {
    if (i.clip.z >= depth_at(i.clip.xy)) {
        discard;
    }
    let streak = (1.0 - abs(i.at.x)) * (1.0 - i.at.y * i.at.y);
    let dot_ = smoothstep(1.0, 0.35, length(i.at));
    let a = i.shows * select(streak, dot_, i.flake > 0.5);
    // (Snow is white, rain shows what is behind it.)
    return vec4f(u.falls_lit.rgb * (a * (1.0 + 0.6 * i.flake)), a);
}

// ----- hot air -----

// The picture at `uv`, smoothed by hand: the brightest lights are past what a half float holds, and
// infinity times a sampler's share of nothing is no number.
fn smooth_picture(uv: vec2f) -> vec3f {
    let size = vec2i(textureDimensions(picture));
    let p = uv * vec2f(size) - 0.5;
    let f = fract(p);
    var sum = vec3f(0.0);
    for (var k = 0; k < 4; k++) {
        let o = vec2i(k & 1, k >> 1u);
        let share = select(1.0 - f, f, o == vec2i(1));
        let c = textureLoad(picture, clamp(vec2i(floor(p)) + o, vec2i(0), size - vec2i(1)), 0).rgb;
        sum += clamp(c, vec3f(0.0), vec3f(6e4)) * (share.x * share.y);
    }
    return sum;
}

@fragment
fn fs_shimmer(i: Out) -> @location(0) vec4f {
    let to = reach(i.uv);
    let far = select(1e4, length(to.xyz), to.w > 0.5);
    let d = to.xyz / max(length(to.xyz), 1e-4);
    // Through the hot air by the ground: the farther the more, and little looking up or down.
    let much = u.size.w * smoothstep(8.0, 90.0, far) * exp(-abs(d.y) * 9.0);
    let aspect = u.size.x / u.size.y;
    let p = vec3f(i.uv.x * aspect * 3.0, i.uv.y * 6.0 + u.middle.w * 0.35, u.middle.w * 0.12);
    let n = textureSampleLevel(vein_noise, vein_sampler, p, 0.0).rg
        + 0.5 * textureSampleLevel(vein_noise, vein_sampler, p * 2.3, 0.0).gr - vec2f(0.75);
    let uv = clamp(i.uv + n * vec2f(0.005 / aspect, 0.016) * much, vec2f(0.0), vec2f(1.0));
    // Nothing nearer is pulled into it.
    let there = reach(uv);
    let from_uv = select(uv, i.uv, there.w > 0.5 && length(there.xyz) < far * 0.6);
    return vec4f(smooth_picture(from_uv), 1.0);
}
