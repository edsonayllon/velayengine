// Water with a depth (water.rs), drawn over the lit scene from the scene's own picture and depth.
// It follows scene.wgsl, whose sky, shadows and air it uses.

struct Body {
    at: vec4f,    // xyz the middle of its level surface, w seconds, starting again every 1024
    turn: vec4f,  // xy its x axis on the ground, zw half its size along its own x and z
    color: vec4f, // rgb of deep water, w metres seen through it
    look: vec4f,  // x refraction, y foam, z shoreline waves, w caustics
    flow: vec4f,  // xy the current, z its picture's layer of `light_masks` + 1, w that one's strongest
    grid: vec4f,  // xy what the mesh is finest round, z metres to its edge, w its finest cell
    sea: vec4f,   // x metres along the square of a sea (0 = the eight waves), y its first layer, z ripples,
                  // w how far the crests are drawn together
    lens: vec4f,  // x near, y far, z the highest the waves go, w the longest one's length
    under: vec4f, // x metres of water under the surface (0 = no end)
    waves: array<vec4f, 8>, // xy the way each runs, z 2 pi over its length, w how high
    phases: array<vec4f, 2>,
}
struct Bodies {
    list: array<Body, 4>,
}

@group(1) @binding(0) var<uniform> bodies: Bodies;
@group(1) @binding(1) var scene_tex: texture_2d<f32>; // the picture without the water
@group(1) @binding(2) var edge_sampler: sampler;
@group(1) @binding(3) var scene_depth: texture_depth_multisampled_2d;
@group(1) @binding(4) var sea_tex: texture_2d_array<f32>;
@group(1) @binding(5) var round_sampler: sampler;
@group(1) @binding(6) var water_depth: texture_depth_2d; // of the surface, for the view from under it

const CELLS = 192u;
const SEA_CELLS = 128.0;
const WATER_TO_AIR = 1.333;

struct WaterOut {
    @builtin(position) clip: vec4f,
    @location(0) world_pos: vec3f,
    // Where this bit of water is when the surface is level
    @location(1) rest: vec2f,
    @location(2) @interpolate(flat) which: u32,
}

struct Swell {
    by: vec3f,     // how far the water has moved from its place at rest
    slope: vec2f,  // of the surface, along x and z
    fold: f32,     // 1 level, toward 0 where a crest breaks
}

// The waves at a place, those too short for points `cell` metres apart left out.
fn swell(b: Body, rest: vec2f, cell: f32) -> Swell {
    var o = Swell(vec3f(0.0), vec2f(0.0), 1.0);
    if (b.sea.x > 0.0) {
        // The square twice, the second turned and smaller, so its repeating doesn't show.
        let turned = vec2f(rest.x * 0.8 - rest.y * 0.6, rest.x * 0.6 + rest.y * 0.8) * 2.3;
        let layer = i32(b.sea.y);
        let level = max(log2(max(cell, 1e-4) * SEA_CELLS / b.sea.x), 0.0);
        let level2 = max(log2(max(cell, 1e-4) * 2.3 * SEA_CELLS / b.sea.x), 0.0);
        let a = textureSampleLevel(sea_tex, round_sampler, rest / b.sea.x, layer, level);
        let c = textureSampleLevel(sea_tex, round_sampler, turned / b.sea.x, layer, level2);
        let s = textureSampleLevel(sea_tex, round_sampler, rest / b.sea.x, layer + 1, level).xy;
        let t = textureSampleLevel(sea_tex, round_sampler, turned / b.sea.x, layer + 1, level2).xy;
        let back = vec2f(c.x * 0.8 + c.z * 0.6, c.z * 0.8 - c.x * 0.6);
        o.by = a.xyz * 0.9 + vec3f(back.x, c.y, back.y) * 0.19;
        o.slope = s * 0.9 + vec2f(t.x * 0.8 + t.y * 0.6, t.y * 0.8 - t.x * 0.6) * 0.19 * 2.3;
        o.fold = 1.0 - (1.0 - a.w) * 0.9 - (1.0 - c.w) * 0.19 * 2.3;
    } else {
        for (var i = 0u; i < 8u; i++) {
            let w = b.waves[i];
            let high = w.w * clamp(2.0 * PI / (w.z * max(cell, 1e-4)) * 0.5 - 1.0, 0.0, 1.0);
            let turn = w.z * dot(w.xy, rest) - b.phases[i / 4u][i % 4u];
            let s = sin(turn);
            let c = cos(turn);
            o.by += vec3f(-w.x * s * b.sea.w, c, -w.y * s * b.sea.w) * high;
            o.slope -= w.xy * w.z * high * s;
            o.fold -= b.sea.w * w.z * high * c;
        }
    }
    return o;
}

// From the world into the body's own x and z, and back.
fn into_body(b: Body, p: vec2f) -> vec2f {
    let q = p - b.at.xz;
    return vec2f(dot(q, b.turn.xy), dot(q, vec2f(-b.turn.y, b.turn.x)));
}
fn out_of_body(b: Body, q: vec2f) -> vec2f {
    return b.at.xz + b.turn.xy * q.x + vec2f(-b.turn.y, b.turn.x) * q.y;
}

// Waves pull the water aside: none of that at its sides, or it would leave them.
fn held(b: Body, q: vec2f) -> f32 {
    let from_side = b.turn.zw - abs(q);
    return smoothstep(0.0, b.lens.z * 2.0 + 0.01, min(from_side.x, from_side.y));
}

@vertex
fn vs_body(@builtin(vertex_index) vi: u32, @builtin(instance_index) which: u32) -> WaterOut {
    let b = bodies.list[which];
    // Even cells round the eye, and wider and wider ones out to the edge.
    let s = vec2f(f32(vi % (CELLS + 1u)), f32(vi / (CELLS + 1u))) / f32(CELLS) * 2.0 - 1.0;
    let half = f32(CELLS) * 0.5;
    let even = b.grid.w * half;
    let more = max(b.grid.z - even, 0.0);
    let a = abs(s);
    let q = clamp(b.grid.xy + s * (even + more * a * a * a), -b.turn.zw, b.turn.zw);
    let cell = b.grid.w + more * 4.0 * max(a.x * a.x * a.x, a.y * a.y * a.y) / half;
    var o: WaterOut;
    o.rest = out_of_body(b, q);
    let w = swell(b, o.rest, cell);
    let hold = held(b, q);
    o.world_pos = vec3f(o.rest.x + w.by.x * hold, b.at.y + w.by.y, o.rest.y + w.by.z * hold);
    o.clip = frame.view_proj * vec4f(o.world_pos, 1.0);
    // The sea goes on to the horizon, whatever the camera's far plane.
    o.clip.z = min(o.clip.z, o.clip.w * 0.999999);
    o.which = which;
    return o;
}

fn scene_z(px: vec2f) -> f32 {
    let size = vec2i(textureDimensions(scene_depth));
    return textureLoad(scene_depth, clamp(vec2i(px), vec2i(0), size - 1), 0);
}

// The picture without the water. (Light too bright to store comes as infinity, of which deep water
// lets through a share of nothing: no number at all.)
fn picture_at(uv: vec2f) -> vec3f {
    return clamp(textureSampleLevel(scene_tex, edge_sampler, uv, 0.0).rgb, vec3f(0.0), vec3f(6e4));
}

// What stands behind a pixel (w 0 where nothing does, and then far off).
fn scene_at(px: vec2f, z: f32) -> vec4f {
    let ndc = vec2f(px.x / frame.viewport.x * 2.0 - 1.0, 1.0 - px.y / frame.viewport.y * 2.0);
    let h = frame.inv_view_proj * vec4f(ndc, select(0.99999, z, z < 1.0), 1.0);
    let p = h.xyz / h.w;
    if (z < 1.0) {
        return vec4f(p, 1.0);
    }
    return vec4f(frame.camera_pos.xyz + normalize(p - frame.camera_pos.xyz) * 1e5, 0.0);
}

fn ahead_of_eye(z: f32, b: Body) -> f32 {
    return b.lens.x * b.lens.y / (b.lens.y - z * (b.lens.y - b.lens.x));
}

// How much of each colour a metre of the water takes out.
fn takes(b: Body) -> vec3f {
    let c = max(b.color.rgb, vec3f(0.0));
    let most = max(max(c.r, max(c.g, c.b)), 1e-4);
    return mix(vec3f(3.2), vec3f(0.7), sqrt(c / most)) / b.color.w;
}

// The sky's light `c` through the weather.
fn under_weather(c: vec3f) -> vec3f {
    // <if weather>
    return clouded(c);
    // </if weather>
    // <unless weather>
    return c;
    // </unless weather>
}

// What is lit all round by the sun and sky, of colour 1.
fn daylight(p: vec3f, sunny: f32) -> vec3f {
    return under_weather(ambient_light(vec3f(0.0, 1.0, 0.0))) * frame.sky_zenith.w
        + frame.sun_color.rgb * (max(-frame.sun_dir.y, 0.0) * frame.sun_dir.w * sunny / PI);
}

fn sunny_at(p: vec3f, px: vec2f) -> f32 {
    if (frame.sun_dir.w < 0.5 || frame.sun_dir.y >= 0.0) {
        return 0.0;
    }
    let shade = sun_shadow(p, vec3f(0.0, 1.0, 0.0), -frame.sun_dir.y, rt_sun_at(p, px));
    // <if weather>
    return shade * cloud_sun(p);
    // </if weather>
    // <unless weather>
    return shade;
    // </unless weather>
}

// The net sunlight makes through ripples: 1 on average, bright along its lines.
fn net(p: vec2f, seconds: f32) -> f32 {
    let t = seconds * 0.9571651; // 13 turns of 24 pi every 1024 seconds
    let q = fract(p) * 2.0 * PI - 250.0;
    var i = q;
    var c = 1.0;
    for (var n = 0; n < 4; n++) {
        let s = t * (1.0 - 3.5 / f32(n + 1));
        i = q + vec2f(cos(s - i.x) + sin(s + i.y), sin(s - i.y) + cos(s + i.x));
        c += 1.0 / length(vec2f(q.x / (sin(i.x + s) * 200.0), q.y / (cos(i.y + s) * 200.0)));
    }
    c = 1.17 - pow(c / 4.0, 1.4);
    return pow(abs(c), 8.0);
}

// How much more or less sun falls on `p`, under the water.
fn caustics(b: Body, p: vec3f, px: vec2f) -> vec3f {
    let deep = b.at.y - p.y;
    if (b.look.w <= 0.0 || deep <= 0.0 || frame.sun_dir.w < 0.5 || frame.sun_dir.y > -0.05) {
        return vec3f(1.0);
    }
    // Along the bent sunlight up to the surface.
    let way = refract(frame.sun_dir.xyz, vec3f(0.0, 1.0, 0.0), 1.0 / WATER_TO_AIR);
    let from_p = p.xz - way.xz / way.y * -deep;
    let lines = net(from_p / 2.6, b.at.w);
    // Out of focus right under the surface and far down.
    let sharp = smoothstep(0.0, 0.5, deep) * exp(-deep / b.color.w) * b.look.w;
    let sun = frame.sun_color.rgb * -frame.sun_dir.y / PI;
    let share = sun / max(sun + ambient_light(vec3f(0.0, 1.0, 0.0)) * frame.sky_zenith.w, vec3f(1e-4));
    return 1.0 + (lines * 2.6 - 0.45) * sharp * share * sunny_at(p, px);
}

// The current at a place, metres a second.
fn current(b: Body, rest: vec2f) -> vec2f {
    var v = b.flow.xy;
    if (b.flow.z > 0.5) {
        let uv = into_body(b, rest) / (2.0 * b.turn.zw) + 0.5;
        let c = textureSampleLevel(light_masks, edge_sampler, clamp(uv, vec2f(0.002), vec2f(0.998)), i32(b.flow.z) - 1, 0.0).rg;
        // The picture is kept as sRGB; its numbers are wanted as they were written.
        let as_is = select(1.055 * pow(max(c, vec2f(1e-5)), vec2f(1.0 / 2.4)) - 0.055, c * 12.92, c < vec2f(0.0031308));
        var own = (as_is - 128.0 / 255.0) * (255.0 / 127.0);
        own = select(own, vec2f(0.0), abs(own) < vec2f(0.012)) * b.flow.w;
        v += b.turn.xy * own.x + vec2f(-b.turn.y, b.turn.x) * own.y;
    }
    return v;
}

// The slope of the ripples (xy) and the pattern foam lies in (z), at a place carried by nothing.
fn ripple_field(at: vec2f, seconds: f32) -> vec3f {
    // The noise repeats every 1; the seconds run in whole numbers of repeats every 1024.
    let e = 1.0 / 64.0;
    let p = vec3f(at * 0.21 + vec2f(0.03125, 0.0117188) * seconds, seconds * 0.0390625);
    let q = vec3f(vec2f(at.x * 0.8 - at.y * 0.6, at.x * 0.6 + at.y * 0.8) * 0.53 - vec2f(0.046875, 0.0) * seconds, seconds * 0.0585938 + 0.4);
    let a = textureSampleLevel(vein_noise, vein_sampler, p, 0.0);
    let ax = textureSampleLevel(vein_noise, vein_sampler, p + vec3f(e, 0.0, 0.0), 0.0).x;
    let ay = textureSampleLevel(vein_noise, vein_sampler, p + vec3f(0.0, e, 0.0), 0.0).x;
    let c = textureSampleLevel(vein_noise, vein_sampler, q, 0.0);
    let cx = textureSampleLevel(vein_noise, vein_sampler, q + vec3f(e, 0.0, 0.0), 0.0).x;
    let cy = textureSampleLevel(vein_noise, vein_sampler, q + vec3f(0.0, e, 0.0), 0.0).x;
    let d = vec2f(cx, cy) - c.x;
    let slope = (vec2f(ax, ay) - a.x) + vec2f(d.x * 0.8 + d.y * 0.6, d.y * 0.8 - d.x * 0.6);
    return vec3f(slope * 2.2, a.y * 0.5 + c.y * 0.5);
}

// The same, carried along by the current: two copies, each let go for four seconds and faded in
// and out so that neither is seen to start again.
fn carried(b: Body, rest: vec2f) -> vec3f {
    let v = current(b, rest);
    if (dot(v, v) < 1e-6) {
        return ripple_field(rest, b.at.w);
    }
    let a = fract(b.at.w * 0.25);
    let c = fract(b.at.w * 0.25 + 0.5);
    let one = ripple_field(rest - v * 4.0 * (a - 0.5), b.at.w);
    let two = ripple_field(rest - v * 4.0 * (c - 0.5) + 7.3, b.at.w);
    return mix(one, two, abs(2.0 * a - 1.0));
}

// What the picture shows along a ray from the water, in w how surely. `side` is 1 for what stands
// over it, -1 for what lies under.
fn seen_along(b: Body, from_p: vec3f, way: vec3f, side: f32) -> vec4f {
    var before = 0.0;
    for (var i = 1; i <= 24; i++) {
        let far = 0.15 * pow(1.32, f32(i));
        let h = frame.view_proj * vec4f(from_p + way * far, 1.0);
        let ndc = h.xy / h.w;
        if (h.w <= b.lens.x || any(abs(ndc) > vec2f(1.0))) {
            break;
        }
        let uv = ndc * vec2f(0.5, -0.5) + 0.5;
        let past = h.w - ahead_of_eye(scene_z(uv * frame.viewport.xy), b);
        if (past > 0.0 && past < (far - before) * 1.2 + 0.1) {
            var lo = before;
            var hi = far;
            for (var j = 0; j < 5; j++) {
                let mid = (lo + hi) * 0.5;
                let m = frame.view_proj * vec4f(from_p + way * mid, 1.0);
                let at = (m.xy / m.w * vec2f(0.5, -0.5) + 0.5) * frame.viewport.xy;
                if (m.w > ahead_of_eye(scene_z(at), b)) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let m = frame.view_proj * vec4f(from_p + way * hi, 1.0);
            let at = m.xy / m.w;
            let uv2 = at * vec2f(0.5, -0.5) + 0.5;
            // (The picture has both sides of the water in it.)
            let met = scene_at(uv2 * frame.viewport.xy, scene_z(uv2 * frame.viewport.xy));
            let sure = smoothstep(1.0, 0.85, max(abs(at.x), abs(at.y))) * smoothstep(-0.05, 0.05, (met.y - b.at.y) * side);
            return vec4f(picture_at(uv2), sure);
        }
        before = far;
    }
    return vec4f(0.0);
}

fn screen_of(p: vec3f) -> vec2f {
    let h = frame.view_proj * vec4f(p, 1.0);
    return h.xy / max(h.w, 1e-4) * vec2f(0.5, -0.5) + 0.5;
}

fn through_the_air(c: vec3f, p: vec3f) -> vec3f {
    var color = c;
    // <if sky>
    if (frame.sky_image.w > 0.0) {
        color = through_air(color, p);
    }
    // </if sky>
    if (frame.ground.w > 0.0) {
        color = mix(frame.fog_color.rgb, color, exp(-frame.ground.w * fog_to(p)));
    }
    return color;
}

@fragment
fn fs_body(i: WaterOut) -> @location(0) vec4f {
    let b = bodies.list[i.which];
    let px = i.clip.xy;
    let cell = max(length(dpdx(i.rest)), length(dpdy(i.rest)));
    let behind = scene_z(px);
    // (Past the far plane all of it has one depth, nearer than the last of what is drawn there.)
    if (i.clip.z > behind || (behind < 1.0 && i.clip.w >= b.lens.y)) {
        discard;
    }
    let p = i.world_pos;
    let v = view_dir(p);
    let w = swell(b, i.rest, cell);
    var small = carried(b, i.rest);
    if (b.sea.x > 0.0) {
        // The waves between the shortest of the square's and the ripples.
        small += vec3f(ripple_field(i.rest * 0.19 + 3.1, b.at.w).xy * 2.0 * clamp(1.5 - cell * 0.75, 0.0, 1.0), 0.0);
    }
    var rings = vec2f(0.0);
    // <if weather>
    if (frame.weather.z > 0.0) {
        let near = 1.0 - smoothstep(10.0, 30.0, distance(i.world_pos, frame.camera_pos.xyz));
        rings = rain_rings(i.world_pos.xz, frame.weather.z) * near * open_to_sky(i.world_pos) * 0.4;
    }
    // </if weather>
    // Ripples finer than a pixel are felt as roughness.
    let fine = clamp(1.0 - cell * 4.0, 0.0, 1.0);
    let slope = w.slope / max(w.fold, 0.35) + small.xy * b.sea.z * fine + rings;
    var n = normalize(vec3f(-slope.x, 1.0, -slope.y));
    let rough = 0.05 + (0.06 + 0.1 * b.sea.z) * (1.0 - fine);
    let sunny = sunny_at(p + vec3f(0.0, 0.02, 0.0), px);
    let day = daylight(p, sunny);
    let take = takes(b);
    let deep_color = b.color.rgb * day * PI * 0.5;

    let level = dot(v, normalize(vec3f(-w.slope.x, 1.0, -w.slope.y)));
    if (frame.camera_pos.y < p.y && level < 0.0) {
        // From under it: the world above through a round window, and past its edge the deep
        // mirrored.
        n = -n;
        let below = seen_along(b, p, reflect(-v, n), -1.0);
        let inner = mix(deep_color, below.rgb, below.w);
        let out = refract(-v, n, WATER_TO_AIR);
        var c = inner;
        if (dot(out, out) > 0.0) {
            let nv = clamp(dot(-out, n), 0.0, 1.0); // (past 1 by a hair, `pow` has no answer)
            let share = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
            // (Not where that is off the picture: then the sky there.)
            let uv = screen_of(p + out * 6.0);
            let inside = smoothstep(0.0, 0.08, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
            let sky_there = under_weather(textureSampleLevel(env_cube, env_sampler, out, 0.0).rgb) * frame.sky_zenith.w;
            let nearer = ahead_of_eye(scene_z(uv * frame.viewport.xy), b) < i.clip.w;
            let there = picture_at(uv);
            c = mix(mix(there, sky_there, select(1.0 - inside, 1.0, nearer)), inner, share);
        }
        return vec4f(c, 1.0);
    }

    // ----- what is under it -----
    let straight = scene_at(px, behind);
    // (What stands higher than this, past a crest, is as far under it as it is off.)
    let thick = select(p.y - straight.y, distance(straight.xyz, p), straight.y > p.y);
    var under_px = px;
    if (b.look.x > 0.0) {
        // Where the bent ray meets a bottom as deep as the one straight on.
        let bent = refract(-v, n, 1.0 / WATER_TO_AIR);
        let down = min(thick, b.color.w * 2.0);
        let met = p + bent * (down / max(-bent.y, 0.2));
        let plain = p - v * (down / max(v.y, 0.05));
        let off = clamp((screen_of(met) - screen_of(plain)) * b.look.x, vec2f(-0.12), vec2f(0.12));
        // Less and less toward the picture's sides, past which there is nothing to see.
        let uv = px / frame.viewport.xy;
        let to = (uv + off * min(select(uv, 1.0 - uv, off > vec2f(0.0)) / 0.3, vec2f(1.0))) * frame.viewport.xy;
        // What stands before the water isn't seen through it.
        if (scene_z(to) > i.clip.z) {
            under_px = to;
        }
    }
    let bottom = scene_at(under_px, scene_z(under_px));
    let far = distance(bottom.xyz, p);
    let deep = max(p.y - bottom.y, 0.0);
    // The light goes down to the bottom and then to the eye.
    let comes = exp(-take * (far + deep * 0.5));
    let floor_color = picture_at(under_px / frame.viewport.xy);
    var under = floor_color * comes;
    if (bottom.w > 0.5) {
        under *= caustics(b, bottom.xyz, px);
    }
    under += deep_color * (1.0 - comes);

    // ----- what it mirrors -----
    let nv = clamp(dot(n, v), 0.02, 1.0);
    let share = 0.02 + 0.98 * pow(1.0 - nv, 5.0) * (1.0 - rough);
    var r = reflect(-v, n);
    r = normalize(vec3f(r.x, max(abs(r.y), 0.01), r.z));
    var mirrored = under_weather(textureSampleLevel(env_cube, env_sampler, r, rough * (ENV_LEVELS - 1.0)).rgb) * frame.sky_zenith.w;
    // <if mirrors>
    let room = room_light(p, r, rough);
    mirrored = room.rgb + mirrored * room.w;
    // </if mirrors>
    if (frame.camera_pos.w > 0.5) {
        let met = seen_along(b, p, r, 1.0);
        mirrored = mix(mirrored, met.rgb, met.w);
    }
    var color = mix(under, mirrored, share);
    if (frame.sun_dir.w > 0.5 && sunny > 0.0) {
        let l = -frame.sun_dir.xyz;
        let half_way = normalize(l + v);
        let nl = max(dot(n, l), 0.0);
        let vh = clamp(dot(v, half_way), 0.0, 1.0);
        let shine = d_ggx(max(dot(n, half_way), 0.0), rough) * v_smith(nv, nl, rough) * (0.02 + 0.98 * pow(1.0 - vh, 5.0));
        color += frame.sun_color.rgb * min(shine * nl, 40.0) * sunny;
        // The sun through the thin top of a wave.
        let lit_through = pow(max(dot(v, frame.sun_dir.xyz), 0.0), 3.0) * clamp(w.by.y / max(b.lens.z, 0.05), 0.0, 1.0);
        color += b.color.rgb * frame.sun_color.rgb * lit_through * min(b.lens.z, 1.0) * sunny;
    }

    // ----- foam -----
    var white = b.look.y * smoothstep(0.6, 0.15, w.fold);
    if (straight.w > 0.5) {
        let edge = 0.06 + b.lens.z * 0.35;
        white = max(white, b.look.y * (1.0 - smoothstep(0.0, edge, thick)));
        if (b.look.z > 0.0) {
            // Lines that keep to one depth, and to less and less of it: they roll in.
            let reach = 0.5 + b.lens.z * 1.5;
            let roll = thick / reach * 14.0 + b.at.w * 0.7976 + (small.z - 0.5) * 7.0; // (130 turns in 1024 s)
            let line = pow(0.5 + 0.5 * sin(roll), 5.0);
            white = max(white, b.look.z * line * smoothstep(1.0, 0.25, thick / reach) * smoothstep(0.0, 0.03, thick));
        }
    }
    // In flecks, thickest where there is most of it.
    let flecks = smoothstep(1.0 - white, 1.3 - white, small.z * 1.5 - 0.1) * min(white * 1.5, 1.0);
    let foam = clamp(mix(white * 0.6, flecks, max(fine, 0.3)), 0.0, 1.0);
    color = mix(color, vec3f(0.85) * day, foam);

    color = through_the_air(color, p);
    // No hard line where it runs out over the ground.
    let wet = smoothstep(0.0, 0.015 + cell, distance(straight.xyz, p));
    let dry = picture_at(px / frame.viewport.xy);
    return vec4f(mix(dry, color, wet), 1.0);
}

struct UnderOut {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) which: u32,
}

@vertex
fn vs_under(@builtin(vertex_index) vi: u32, @builtin(instance_index) which: u32) -> UnderOut {
    var o: UnderOut;
    o.clip = vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
    o.which = which;
    return o;
}

// The view from in the water, over everything seen through it (`scene_tex` has the surface now).
@fragment
fn fs_under(i: UnderOut) -> @location(0) vec4f {
    let b = bodies.list[i.which];
    let px = i.clip.xy;
    // The glass of the lens at this pixel: in the water or out of it, so a camera half under
    // shows both.
    let ndc = vec2f(px.x / frame.viewport.x * 2.0 - 1.0, 1.0 - px.y / frame.viewport.y * 2.0);
    let h = frame.inv_view_proj * vec4f(ndc, 0.0, 1.0);
    let glass = h.xyz / h.w;
    if (any(abs(into_body(b, glass.xz)) > b.turn.zw)) {
        discard;
    }
    var rest = glass.xz;
    for (var k = 0; k < 3; k++) {
        rest = glass.xz - swell(b, rest, 0.0).by.xz * held(b, into_body(b, rest));
    }
    let top = b.at.y + swell(b, rest, 0.0).by.y;
    if (glass.y >= top || (b.under.x > 0.0 && glass.y < b.at.y - b.under.x)) {
        discard;
    }
    let z = scene_z(px);
    let surface = textureLoad(water_depth, vec2i(px), 0);
    let met = scene_at(px, min(z, surface));
    var c = picture_at(px / frame.viewport.xy);
    if (z < surface && met.w > 0.5) {
        c *= caustics(b, met.xyz, px);
    }
    let take = takes(b);
    let comes = exp(-take * distance(met.xyz, glass));
    // Darker the farther down, and brighter toward the light.
    let way = normalize(met.xyz - glass);
    // The sun on the water round about, so a pole's shadow doesn't darken it all.
    let up = vec3f(glass.x, top + 0.02, glass.z);
    let sunny = (sunny_at(up, px) + sunny_at(up + vec3f(3.0, 0.0, 1.5), px) + sunny_at(up + vec3f(-2.8, 0.0, 2.0), px)
        + sunny_at(up + vec3f(-0.5, 0.0, -3.2), px)) * 0.25;
    let day = daylight(glass, sunny) * exp(-take * 0.35 * (top - glass.y));
    let deep = b.color.rgb * day * PI * 0.5 * (1.0 + 0.6 * way.y);
    return vec4f(c * comes + deep * (1.0 - comes), 1.0);
}
