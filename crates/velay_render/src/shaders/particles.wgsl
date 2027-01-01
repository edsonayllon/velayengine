// Soft particles (`ParticleEmitter`): camera-facing cards drawn over the lit, resolved frame.
// Nothing is stored per particle: each one's place, size and opacity is worked out here from
// its slot number and the emitter (whose age is the clock), so the same tick always draws the
// same cloud. (A trail's ribbon is laid through the same light and depth, from points worked out before.)

struct Emitter {
    model: mat4x4f,
    view_proj: mat4x4f,
    cam_right: vec4f,  // w: the emitter's age in seconds
    cam_up: vec4f,     // w: lifetime
    cam_pos: vec4f,    // w: lifetime jitter
    proj: vec4f,       // near, far, soft distance, intensity
    shape: vec4f,      // kind (0 point, 1 disc, 2 ring), inner radius, radius, burst
    velocity: vec4f,   // kind (0 cone, 1 radial), speed min, speed max, cone half angle (radians)
    direction: vec4f,  // cone axis xyz (emitter space); radial: lift min, lift max; w stretch (s)
    gravity: vec4f,    // xyz, w drag
    wind: vec4f,       // xyz, w seed
    size: vec4f,       // start, end, slot count, lit
    color: vec4f,
    color_end: vec4f,
    sun_dir: vec4f,    // the way the sun's light travels; w 1 if additive
    sun_color: vec4f,  // rgb * intensity; w: how far in front of the camera a lens's blur begins (m)
    ambient: vec4f,    // rgb sky light; w: the width of a point's blur for each metre beyond that (m)
    fog: vec4f,        // rgb, w density
    extra: vec4f,      // jets, fade in, fade out (shares of life), -
    water: vec4f,      // nozzle bore (world units; 0: not water), surface height (world), splash share, world units per metre
    water2: vec4f,     // laminar (1) or turbulent (0), has a surface (1), the height the fog lies
                       // up to, the metres it thins over (0 = even fog)
    // What follows is worked out twice, here and in flight.rs, for particles that are solid things.
    sheet: vec4f,      // frames across and down, frames a second (0: once a life), starts at any frame
    turns: vec4f,      // radians a second at most (below 0: as ever), has a picture, places to be born at, the first
    swirl: vec4f,      // speed, 1 / size, change, how many pulls
    landing: vec4f,    // the floor's height, bounce, grip, there is one
    split: vec4f,      // the step it is at, into how many (1: no split), keep, size
    split2: vec4f,     // slowest, fastest; flown in steps (1); how many keys
    up: vec4f,         // the axis pulls whirl about
    pulls: array<vec4f, 8>,  // place, strength; whirl, -, -, reach
    keys: array<vec4f, 16>,  // when, size; colour
}

// ----- water (`ParticleEmitter::water`) -----
// One drop's whole life in closed form, from its slot and its age, like everything else here.
//  1. It leaves the nozzle with the jet: no drag, no wind, every drop of a nozzle on one path.
//  2. The jet stays one glassy column for its breakup length, then breaks into drops. For a
//     turbulent jet (a fountain's) L/D = 8.51 We^0.32 (Grant & Middleman); for a laminar one,
//     the Rayleigh regime, L/D = 13 sqrt(We). We = rho v^2 D / sigma.
//  3. Each drop is its own size (about the bore, some much smaller) and the air slows it to its
//     own falling speed (Atlas: vt = 9.65 - 10.3 exp(-0.6 D[mm]) m/s), toward the wind: small
//     drops hang and drift as mist, big ones fall through. At the breakup each gets a little
//     sideways speed, the jet's turbulence, so the column opens into a spray.
//  4. Where it reaches the pool's surface it is gone, or (a share of them) throws up a splash
//     droplet, a fraction of its speed, that falls back in.
struct Flight {
    p: vec3f,
    v: vec3f,
    size: f32,   // drawn width, a share of the emitter's
    trail: f32,  // seconds of motion its streak covers
    alive: f32,
}

// Falling speed through still air of a drop `mm` across, in metres a second.
fn terminal_speed(mm: f32) -> f32 {
    return max(9.65 - 10.3 * exp(-0.6 * mm), 0.2);
}

// Where a body thrown from `p` at `v` is after `t`, with gravity `g`, drag `k` toward `wind`.
fn drift(p: vec3f, v: vec3f, g: vec3f, k: f32, wind: vec3f, t: f32) -> array<vec3f, 2> {
    if (k < 1e-4) {
        return array<vec3f, 2>(p + v * t + 0.5 * g * t * t, v + g * t);
    }
    let vt = wind + g / k;
    let ek = exp(-k * t);
    return array<vec3f, 2>(p + (v - vt) * (1.0 - ek) / k + vt * t, (v - vt) * ek + vt);
}

fn water_flight(slot: u32, life_no: u32, age: f32, w0: vec3f, wv: vec3f) -> Flight {
    var f: Flight;
    f.alive = 1.0;
    let scale = max(e.water.w, 1e-4);           // world units per metre
    let bore = e.water.x / scale;               // metres
    let g = e.gravity.xyz;
    let s0 = max(length(wv), 1e-4);
    let s0_m = s0 / scale;
    let we = 1000.0 * s0_m * s0_m * bore / 0.072;
    var breakup = 8.51 * bore * pow(we, 0.32);
    if (e.water2.x > 0.5) {
        breakup = 13.0 * bore * sqrt(we);
    }
    // Drops along a jet are at most a few per breakup length apart; it breaks where it breaks,
    // a little sooner or later for each drop.
    let tb = breakup * scale / s0 * (0.75 + 0.5 * rnd(slot, life_no, 14u));
    let r = rnd(slot, life_no, 13u);
    let mm = bore * 1000.0 * (0.25 + 1.5 * r * r);
    let gl = max(length(g), 1e-4);
    let kd = gl / (terminal_speed(mm) * scale);
    // The jet's own emission spacing: a column drawn over a little more than it is continuous.
    let per_nozzle = max(e.size.z / max(e.extra.x, 1.0), 1.0);
    let spacing = max(e.cam_up.w, 1e-3) / per_nozzle;

    // At the breakup: where, how fast, and the sideways kick.
    let at_b = drift(w0, wv, g, 0.0, vec3f(0.0), tb);
    let th = rnd(slot, life_no, 15u) * 6.2831853;
    let ph = acos(rnd(slot, life_no, 16u) * 2.0 - 1.0);
    let kick = vec3f(sin(ph) * cos(th), cos(ph), sin(ph) * sin(th)) * s0 * (0.008 + 0.03 * rnd(slot, life_no, 17u));
    let vb = at_b[1] + kick;
    let wind = e.wind.xyz;

    var now: array<vec3f, 2>;
    var phase = 0;
    if (age < tb) {
        now = drift(w0, wv, g, 0.0, vec3f(0.0), age);
    } else {
        now = drift(at_b[0], vb, g, kd, wind, age - tb);
        phase = 1;
    }

    // Into the pool: find when it met the surface (it left from above it), by halving.
    let surface = e.water.y;
    if (e.water2.y > 0.5 && now[0].y < surface) {
        var lo = 0.0;
        var hi = age;
        for (var i = 0; i < 12; i++) {
            let mid = 0.5 * (lo + hi);
            var y: f32;
            if (mid < tb) {
                y = drift(w0, wv, g, 0.0, vec3f(0.0), mid)[0].y;
            } else {
                y = drift(at_b[0], vb, g, kd, wind, mid - tb)[0].y;
            }
            if (y < surface) { hi = mid; } else { lo = mid; }
        }
        let t_hit = hi;
        var hit: array<vec3f, 2>;
        if (t_hit < tb) {
            hit = drift(w0, wv, g, 0.0, vec3f(0.0), t_hit);
        } else {
            hit = drift(at_b[0], vb, g, kd, wind, t_hit - tb);
        }
        // Most drops are simply gone into the water; a share throw up a splash droplet.
        if (rnd(slot, life_no, 18u) > e.water.z) {
            f.alive = 0.0;
            return f;
        }
        let si = length(hit[1]);
        let ts = rnd(slot, life_no, 19u) * 6.2831853;
        let up = si * (0.12 + 0.22 * rnd(slot, life_no, 20u));
        let out = si * 0.12 * rnd(slot, life_no, 21u);
        let vs = vec3f(cos(ts) * out + hit[1].x * 0.2, up, sin(ts) * out + hit[1].z * 0.2);
        let ks = gl / (terminal_speed(mm * 0.35) * scale);
        let sp = drift(vec3f(hit[0].x, surface, hit[0].z), vs, g, ks, wind, age - t_hit);
        if (sp[0].y < surface - 0.001) {
            f.alive = 0.0;
            return f;
        }
        f.p = sp[0];
        f.v = sp[1];
        f.size = 0.4;
        f.trail = max(e.direction.w, 0.0);
        return f;
    }
    f.p = now[0];
    f.v = now[1];
    if (phase == 0) {
        // The column: each drop drawn back over the gap to the one behind it, and a little
        // more, so the jet reads as one unbroken rope of water.
        f.size = 1.0;
        f.trail = max(spacing * 1.7, e.direction.w);
    } else {
        // Broken into drops a few centimetres apart: at a distance still a thread, though a
        // beaded one, fraying as they spread. Each is drawn back over most of the gap, less as
        // it goes, so the thread comes apart gradually rather than all at once.
        let since = clamp((age - tb) / max(spacing * 12.0, 1e-3), 0.0, 1.0);
        f.size = clamp(sqrt(mm / max(bore * 1000.0, 1e-3)), 0.45, 1.3) * (0.85 - 0.25 * since);
        f.trail = max(spacing * mix(1.3, 0.5, since), e.direction.w);
    }
    return f;
}

@group(0) @binding(0) var<uniform> e: Emitter;
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;
// Places particles are born at, on some thing's surface, each followed by its normal.
@group(0) @binding(2) var<storage, read> births: array<vec4f>;
@group(1) @binding(0) var picture: texture_2d<f32>;
@group(1) @binding(1) var picture_sampler: sampler;

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    // x distance in front of the camera, y per-particle random, z size in metres
    @location(2) info: vec3f,
    @location(3) world: vec3f,
    // x: how much of the card's width is a lens's blur, 0 (in focus) towards 1. y: how much of
    // a blurred particle shows past the blurred things in front of it, 0..1.
    @location(4) blur: vec2f,
    // 1 for a streak (drawn along its motion), 0 for a round card, 2 for a trail's ribbon.
    @location(5) streak: f32,
    // Which frame of the sheet it shows, the next, and how far it is on to that.
    @location(6) @interpolate(flat) frame: vec3f,
}

// How far in front of the camera the scene is at a pixel.
fn scene_depth(at: vec2i) -> f32 {
    let size = vec2i(textureDimensions(depth_tex));
    let d = textureLoad(depth_tex, clamp(at, vec2i(0), size - vec2i(1)), 0);
    // A negative near marks an orthographic view: its depth is linear from near to far.
    let near = abs(e.proj.x);
    if (e.proj.x < 0.0) {
        return near + d * (e.proj.y - near);
    }
    return near * e.proj.y / (e.proj.y - d * (e.proj.y - near));
}

// How far in front of the camera a place is, from its clip position.
fn ahead(clip: vec4f) -> f32 {
    let near = abs(e.proj.x);
    return select(clip.w, near + clip.z * (e.proj.y - near), e.proj.x < 0.0);
}

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// A number in 0..1 for this particle, this life and this purpose.
fn rnd(slot: u32, life: u32, k: u32) -> f32 {
    let seed = u32(e.wind.w);
    return f32(pcg(pcg(pcg(slot + seed * 7919u) + life) + k)) / 4294967295.0;
}

// Fog that thins with height, as in scene.wgsl.
fn fog_rise(y: f32, base: f32, falloff: f32) -> f32 {
    let up = y - base;
    return select(falloff * (1.0 - exp(-max(up, 0.0) / falloff)), up, up <= 0.0);
}

// How much fog (metres of it at full density) lies on the straight way from height `a` to `b`,
// `len` metres long.
fn fog_between(a: f32, b: f32, len: f32, base: f32, falloff: f32) -> f32 {
    if (falloff <= 0.0) {
        return len;
    }
    if (abs(b - a) < 0.01) {
        return len * exp(-max((a + b) * 0.5 - base, 0.0) / falloff);
    }
    return len * (fog_rise(b, base, falloff) - fog_rise(a, base, falloff)) / (b - a);
}

// The air's speed in eddies about a metre wide, at `p` in them.
fn eddy(q: vec3f) -> vec3f {
    return vec3f(sin(q.y) + cos(q.z + 1.3), sin(q.z) + cos(q.x + 2.1), sin(q.x) + cos(q.y + 0.7));
}
fn eddies(p: vec3f, t: f32) -> vec3f {
    let v = eddy(p.yzx * (3.14159265 * 1.83) - 1.3 * t);
    // (The second is the first with its axes changed about, and back, so that air still nowhere piles up.)
    return eddy(p * 3.14159265 + vec3f(t, 1.7 * t, 0.6 * t)) * 0.45 + v.zxy * 0.25;
}

struct Flown {
    p: vec3f,
    v: vec3f,   // with the air that carries it
    parted: bool,
}

// Flies a particle from its birth to `age` in even steps of its life, so that every frame finds it on the same path
// (`Flight::fly` in flight.rs).
fn fly(slot: u32, life_no: u32, p0: vec3f, v0: vec3f, age: f32, whole: f32) -> Flown {
    var o = Flown(p0, v0, false);
    let h0 = whole / 32.0;
    let k = e.gravity.w;
    let born = e.cam_right.w - age;
    var carried = vec3f(0.0);
    for (var i = 0; i < 32; i++) {
        let t = f32(i) * h0;
        if (t >= age) {
            break;
        }
        if (e.split.y > 1.0 && f32(i) == e.split.x) {
            o.parted = true;
            let y = rnd(slot, life_no, 26u) * 2.0 - 1.0;
            let a = rnd(slot, life_no, 27u) * 6.2831853;
            let r = sqrt(max(1.0 - y * y, 0.0));
            let fast = mix(e.split2.x, e.split2.y, rnd(slot, life_no, 28u));
            o.v = o.v * e.split.z + vec3f(cos(a) * r, y, sin(a) * r) * fast;
        }
        let h = min(age - t, h0);
        var acc = e.gravity.xyz;
        var air = e.wind.xyz;
        if (e.swirl.x != 0.0) {
            air += eddies(o.p * e.swirl.y, (born + t) * e.swirl.z) * e.swirl.x;
        }
        for (var j = 0; j < i32(e.swirl.w); j++) {
            let place = e.pulls[j * 2];
            let round = e.pulls[j * 2 + 1];
            let to = place.xyz - o.p;
            let far = length(to);
            let left = select(1.0, max(1.0 - far / max(round.w, 1e-6), 0.0), round.w > 0.0);
            acc += to / (far + 0.1) * place.w * left;
            let side = cross(to, e.up.xyz);
            air += side / (length(side) + 0.1) * round.x * left;
        }
        let was_p = o.p;
        let was_v = o.v;
        if (k > 1e-3) {
            let vt = air + acc / k;
            let ek = exp(-k * h);
            o.p += (o.v - vt) * (1.0 - ek) / k + vt * h;
            o.v = (o.v - vt) * ek + vt;
        } else {
            o.p += (o.v + air) * h + acc * (0.5 * h * h);
            o.v += acc * h;
            carried = air;
        }
        if (e.landing.w > 0.5 && o.p.y < e.landing.x) {
            let part = clamp((was_p.y - e.landing.x) / max(was_p.y - o.p.y, 1e-6), 0.0, 1.0);
            var hit = mix(was_v, o.v, part);
            let up = -min(hit.y, 0.0) * e.landing.y;
            hit *= 1.0 - e.landing.z;
            hit.y = select(0.0, up, up > 0.25);
            o.p = mix(was_p, o.p, part) + hit * h * (1.0 - part);
            o.p.y = max(o.p.y, e.landing.x);
            o.v = hit;
        }
    }
    o.v += carried;
    return o;
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> Out {
    var o: Out;
    o.clip = vec4f(0.0, 0.0, 2.0, 1.0); // off screen unless the particle is alive
    let t = e.cam_right.w;
    let count = max(e.size.z, 1.0);
    // Which slots are in use is fixed per slot, so turning intensity up or down adds and removes
    // whole particles and never moves the others. What splits together is one until then, and goes by the first of them.
    let into = max(u32(e.split.y), 1u);
    let lead = slot / into;
    if (f32(pcg(lead * 2654435761u + 17u)) / 4294967295.0 > e.proj.w) {
        return o;
    }
    let life_len = max(e.cam_up.w, 1e-3) * (1.0 - clamp(e.cam_pos.w, 0.0, 0.95) * rnd(lead, 0u, 9u));
    var age = t;
    var life_no = 0u;
    if (e.shape.w < 0.5) {
        // Slots are born one after another across a lifetime, then again every lifetime.
        let phase = (f32(lead) + rnd(lead, 0u, 8u)) / max(floor(count / f32(into)), 1.0);
        let cycles = t / life_len + phase;
        life_no = u32(floor(cycles));
        age = fract(cycles) * life_len;
        if (age > t) {
            return o; // its first life hasn't begun yet
        }
    } else if (t < 0.0 || t > life_len) {
        return o;
    }
    let u = clamp(age / life_len, 0.0, 1.0);

    // ----- where it was born, and which way it set off (emitter space) -----
    // With `jets`, particles leave from that many nozzles evenly spaced round the ring or
    // along the line, each slot always from the same one, so each nozzle's drops follow one
    // another along one path: a jet. Without, anywhere on the shape.
    let jets = e.extra.x;
    var nozzle = rnd(lead, life_no, 1u);
    if (jets >= 1.0) {
        nozzle = (f32(lead % u32(jets)) + 0.5) / jets;
    }
    let a = nozzle * 6.2831853;
    var p0 = vec3f(0.0);
    if (e.shape.x > 2.5) {
        // A line along x, `radius` either side of the middle.
        p0 = vec3f(mix(-e.shape.z, e.shape.z, nozzle), 0.0, 0.0);
    } else if (e.shape.x > 0.5) {
        let inner = select(0.0, e.shape.y, e.shape.x > 1.5);
        var r = sqrt(mix(inner * inner, e.shape.z * e.shape.z, rnd(lead, life_no, 2u)));
        if (jets >= 1.0) {
            r = e.shape.z;
        }
        p0 = vec3f(cos(a) * r, 0.0, sin(a) * r);
    }
    var way = e.direction.xyz;
    if (e.turns.z > 0.0) {
        let at = u32(e.turns.w) + 2u * min(u32(rnd(lead, life_no, 22u) * e.turns.z), u32(e.turns.z) - 1u);
        p0 = births[at].xyz;
        way = births[at + 1u].xyz;
    }
    let speed = mix(e.velocity.y, e.velocity.z, rnd(lead, life_no, 3u));
    var v0: vec3f;
    if (e.velocity.x > 0.5) {
        // Outward from the axis: from where it stands on a disc or ring, or any way from a point.
        // From nozzles, straight out, give or take `spread`.
        var jitter = (rnd(lead, life_no, 4u) - 0.5) * 0.6;
        if (jets >= 1.0) {
            jitter = (rnd(lead, life_no, 4u) * 2.0 - 1.0) * e.velocity.w;
        }
        let out_dir = vec3f(cos(a + jitter), 0.0, sin(a + jitter));
        v0 = out_dir * speed + vec3f(0.0, mix(e.direction.x, e.direction.y, rnd(lead, life_no, 5u)), 0.0);
    } else {
        let axis = normalize(way + vec3f(0.0, 1e-6, 0.0));
        let cos_t = mix(1.0, cos(e.velocity.w), rnd(lead, life_no, 4u));
        let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
        let b = rnd(lead, life_no, 5u) * 6.2831853;
        let side = normalize(cross(axis, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(axis.x) > 0.9)));
        let side2 = cross(axis, side);
        v0 = (axis * cos_t + (side * cos(b) + side2 * sin(b)) * sin_t) * speed;
    }
    let w0 = (e.model * vec4f(p0, 1.0)).xyz;
    let wv = (e.model * vec4f(v0, 0.0)).xyz;

    // ----- where it is now, and how it is moving -----
    let k = e.gravity.w;
    var pos: vec3f;
    var vel: vec3f;
    var wide = mix(e.size.x, e.size.y, u);
    var col = mix(e.color, e.color_end, u);
    let keys = i32(e.split2.w);
    if (keys > 0) {
        var i = 0;
        while (i < keys && u >= e.keys[i * 2].x) {
            i++;
        }
        let a = max(i - 1, 0) * 2;
        let b = min(i, keys - 1) * 2;
        let f = clamp((u - e.keys[a].x) / max(e.keys[b].x - e.keys[a].x, 1e-5), 0.0, 1.0);
        wide = mix(e.keys[a].y, e.keys[b].y, f);
        col = mix(e.keys[a + 1], e.keys[b + 1], f);
    }
    var own = wide * (0.7 + 0.6 * rnd(slot, life_no, 6u));
    var trail_s = e.direction.w;
    if (e.water.x > 0.0) {
        // Water from a nozzle (see `water_flight`): a glassy column, then drops, then a splash.
        let f = water_flight(slot, life_no, age, w0, wv);
        if (f.alive < 0.5) {
            return o;
        }
        pos = f.p;
        vel = f.v;
        own = e.size.x * f.size;
        trail_s = f.trail;
    } else if (e.split2.z > 0.5) {
        let f = fly(slot, life_no, w0, wv, age, life_len);
        if (!f.parted && slot % into != 0u) {
            return o;
        }
        pos = f.p;
        vel = f.v;
        own *= select(1.0, e.split.w, f.parted);
    } else if (k > 1e-3) {
        // Drag slows it toward the wind, gravity pulls throughout.
        let vt = e.wind.xyz + e.gravity.xyz / k;
        pos = w0 + (wv - vt) * (1.0 - exp(-k * age)) / k + vt * age;
        vel = (wv - vt) * exp(-k * age) + vt;
    } else {
        pos = w0 + (wv + e.wind.xyz) * age + 0.5 * e.gravity.xyz * age * age;
        vel = wv + e.wind.xyz + e.gravity.xyz * age;
    }

    // Behind a lens's subject, the particle is spread over a disc as wide as the blur there.
    let centre = e.view_proj * vec4f(pos, 1.0);
    let disc = e.ambient.w * max(centre.w - e.sun_color.w, 0.0);
    let size = own + disc;
    let corner = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 2.0 - 1.0;
    var world: vec3f;
    if (trail_s > 0.0) {
        // A streak: the card runs back along the way the particle is going, over `trail_s`
        // seconds of its motion, as wide as the particle, its round end at the particle.
        var trail = vel * trail_s;
        if (e.split2.z > 0.5 && length(trail) < size) {
            // One that has come to rest is still as long as it is wide.
            trail = select(e.cam_up.xyz, normalize(trail), length(trail) > 1e-5) * size;
        }
        let to_eye = normalize(e.cam_pos.xyz - pos);
        var side = cross(trail, to_eye);
        side = select(e.cam_right.xyz, normalize(side), length(side) > 1e-6) * size * 0.5;
        world = pos - trail * (0.5 - 0.5 * corner.y) + side * corner.x;
    } else {
        // Each card is turned its own way and keeps turning slowly, so the cloud never shows a grid.
        // (Or as fast as `spin_deg` says, and upright if that is 0.)
        let each = rnd(slot, 0u, 10u) - 0.5;
        let first = rnd(slot, life_no, 7u) * 6.2831853;
        var turn = first + each * age * 0.8;
        if (e.turns.x >= 0.0) {
            turn = select(first, 0.0, e.turns.x == 0.0) + each * 2.0 * age * e.turns.x;
        }
        let rc = vec2f(corner.x * cos(turn) - corner.y * sin(turn), corner.x * sin(turn) + corner.y * cos(turn));
        world = pos + (e.cam_right.xyz * rc.x + e.cam_up.xyz * rc.y) * size * 0.5;
    }
    // In over the first part of its life and out over the last (`fade`), whatever the colours say.
    let fade_in = select(1.0, smoothstep(0.0, e.extra.y, u), e.extra.y > 0.0);
    let fade_out = select(1.0, 1.0 - smoothstep(1.0 - e.extra.z, 1.0, u), e.extra.z > 0.0);
    col.a *= fade_in * fade_out;
    if (e.water.x > 0.0) {
        // Water catches the light unevenly, drop by drop: the glints run along a jet with it.
        let glint = rnd(slot, life_no, 12u);
        col = vec4f(col.rgb * (0.55 + 0.9 * glint * glint), col.a * (0.6 + 0.4 * glint));
    }
    // Spread wider, it is as much fainter: the same light over the larger card.
    col.a *= (own * own) / max(size * size, 1e-8);
    o.clip = e.view_proj * vec4f(world, 1.0);
    o.uv = corner;
    o.color = col;
    o.streak = select(0.0, 1.0, trail_s > 0.0);
    // Something out of focus in front of a blurred particle doesn't cut its disc along an edge
    // (the edge isn't sharp either): it dims the whole disc, by how much of it is covered. Five
    // points across the disc say how much. What is in focus still cuts it cleanly, in `fs_main`.
    var shows = 1.0;
    if (disc > 0.0) {
        shows = 0.0;
        let screen = vec2f(textureDimensions(depth_tex));
        for (var k = 0; k < 5; k++) {
            let at = vec2f(f32(k & 1) * 2.0 - 1.0, f32((k >> 1) & 1) * 2.0 - 1.0) * select(0.3, 0.0, k == 4);
            let c = e.view_proj * vec4f(pos + (e.cam_right.xyz * at.x + e.cam_up.xyz * at.y) * size, 1.0);
            let px = vec2i((c.xy / c.w * vec2f(0.5, -0.5) + 0.5) * screen);
            let z = scene_depth(px);
            shows += select(0.0, 0.2, z >= centre.w || z <= e.sun_color.w);
        }
    }
    o.blur = vec2f(disc / max(size, 1e-6), shows);
    o.info = vec3f(ahead(o.clip), rnd(slot, life_no, 11u), size);
    o.world = pos;
    let frames = max(e.sheet.x * e.sheet.y, 1.0);
    let first = select(0.0, floor(rnd(slot, life_no, 29u) * frames), e.sheet.w > 0.5);
    if (e.sheet.z > 0.0) {
        let at = first + age * e.sheet.z;
        o.frame = vec3f(floor(at) % frames, (floor(at) + 1.0) % frames, fract(at));
    } else if (e.sheet.w > 0.5) {
        o.frame = vec3f(first, first, 0.0);
    } else {
        let at = u * (frames - 1.0);
        o.frame = vec3f(floor(at), min(floor(at) + 1.0, frames - 1.0), fract(at));
    }
    return o;
}

// A trail's ribbon, laid out before (`ribbon` in particles.rs).
@vertex
fn vs_ribbon(@location(0) place: vec4f, @location(1) color: vec4f) -> Out {
    var o: Out;
    o.clip = e.view_proj * vec4f(place.xyz, 1.0);
    o.uv = vec2f(place.w, 0.0);
    o.color = color;
    o.info = vec3f(ahead(o.clip), 0.0, 0.0);
    o.world = place.xyz;
    o.blur = vec2f(0.0, 1.0);
    o.streak = 2.0;
    return o;
}

// One frame of the sheet at `at`, 0 to 1 across it from its top left, never reaching into the ones beside it.
fn frame_of(n: f32, at: vec2f, lod: f32) -> vec4f {
    let cells = max(e.sheet.xy, vec2f(1.0));
    let inset = min(0.5 * exp2(lod) * cells / vec2f(textureDimensions(picture)), vec2f(0.5));
    let cell = vec2f(n % cells.x, floor(n / cells.x));
    return textureSampleLevel(picture, picture_sampler, (cell + clamp(at, inset, 1.0 - inset)) / cells, lod);
}

// The mean opacity of a puff over its card's disc, as a share of an even disc's.
const PUFF_FILL: f32 = 0.45;

fn hash2(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}

fn noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2f(1.0, 0.0)), s.x), mix(hash2(i + vec2f(0.0, 1.0)), hash2(i + vec2f(1.0, 1.0)), s.x), s.y);
}

@fragment
fn fs_main(i: Out) -> @location(0) vec4f {
    var r2 = dot(i.uv, i.uv);
    var alpha: f32;
    var rgb = i.color.rgb;
    // (Asked for here, ahead of anything that might leave a pixel out.)
    let cell = vec2f(textureDimensions(picture)) / max(e.sheet.xy, vec2f(1.0)) * 0.5;
    let texels = max(length(dpdx(i.uv) * cell), length(dpdy(i.uv) * cell));
    if (i.streak > 1.5) {
        // A ribbon: its edges a little soft.
        alpha = i.color.a * (1.0 - smoothstep(0.7, 1.0, abs(i.uv.x)));
        r2 = i.uv.x * i.uv.x;
    } else if (e.turns.y > 0.5) {
        let lod = clamp(log2(max(texels, 1e-6)), 0.0, max(log2(max(min(cell.x, cell.y), 1.0)) - 1.0, 0.0));
        let at = vec2f(0.5 + 0.5 * i.uv.x, 0.5 - 0.5 * i.uv.y);
        let shown = mix(frame_of(i.frame.x, at, lod), frame_of(i.frame.y, at, lod), i.frame.z);
        rgb *= shown.rgb;
        let even = smoothstep(0.0, 0.08, 1.0 - sqrt(r2)) * PUFF_FILL;
        alpha = i.color.a * mix(shown.a, even, i.blur.x);
    } else if (i.streak > 0.5) {
        // A streak of water: round across, its head full and its tail running out, smooth (no
        // puff's broken edge), so streaks laid end to end make one clean line.
        let across = 1.0 - i.uv.x * i.uv.x;
        let along = smoothstep(-1.0, -0.2, i.uv.y) * (1.0 - smoothstep(0.8, 1.0, i.uv.y));
        alpha = i.color.a * across * along;
        r2 = i.uv.x * i.uv.x;
    } else {
        if (r2 >= 1.0) {
            discard;
        }
        // A soft puff with a broken edge, different for every particle.
        let n = noise(i.uv * 2.3 + i.info.y * 37.0) * 0.6 + noise(i.uv * 5.1 - i.info.y * 91.0) * 0.4;
        let fall = 1.0 - sqrt(r2);
        // Out of focus it is the lens's own shape: an even disc with a clean rim. A puff's mean
        // opacity over its card is a little under half an even disc's, so the disc is laid on that
        // much fainter and the particle gives the same light at any blur.
        let puff = smoothstep(0.0, 0.75, fall * (0.55 + 0.9 * n));
        let even = smoothstep(0.0, 0.08, fall) * PUFF_FILL;
        alpha = i.color.a * mix(puff, even, i.blur.x);
    }

    // Hidden behind nearer surfaces, and fading where the card meets one.
    let near = abs(e.proj.x);
    let scene_z = scene_depth(vec2i(i.clip.xy));
    let gap = scene_z - i.info.x;
    // A blurred particle against a part of the scene that is blurred too shows by how much of
    // its whole disc is clear (`vs_main`), with no edge cut into it.
    let soft_cut = i.blur.x > 0.0 && scene_z > e.sun_color.w;
    if (gap <= 0.0 && !soft_cut) {
        discard;
    }
    let cut = select(0.0, clamp(gap / max(e.proj.z, 1e-3), 0.0, 1.0), gap > 0.0);
    // (Once the blur is half the card's width, nothing of the edge is left.)
    alpha *= select(cut, mix(cut, i.blur.y, smoothstep(0.0, 0.5, i.blur.x)), soft_cut);
    // And fading as the camera passes through it, instead of a card filling the screen.
    alpha *= smoothstep(near * 2.0, near * 2.0 + max(i.info.z * 0.5, 0.2), i.info.x);
    if (alpha <= 0.002) {
        discard;
    }

    if (e.size.w > 0.5) {
        // Lit as a little ball of dust: its card's bulge takes the sun on one side.
        let toward = normalize(e.cam_pos.xyz - i.world);
        let bulge = normalize(e.cam_right.xyz * i.uv.x + e.cam_up.xyz * i.uv.y + toward * sqrt(max(1.0 - r2, 0.0)) * 1.2);
        let wrap = dot(bulge, -e.sun_dir.xyz) * 0.5 + 0.5;
        rgb *= e.sun_color.rgb * (0.25 + 0.75 * wrap * wrap) * 0.32 + e.ambient.rgb;
    }
    if (e.fog.w > 0.0) {
        rgb = mix(e.fog.rgb, rgb, exp(-e.fog.w * fog_between(e.cam_pos.y, i.world.y, distance(e.cam_pos.xyz, i.world), e.water2.z, e.water2.w)));
    }
    // Premultiplied: additive particles add their light and cover nothing.
    // (No brighter than half a float holds, or the lens would spread it as black squares.)
    return vec4f(min(rgb * alpha, vec3f(6e4)), select(alpha, 0.0, e.sun_dir.w > 0.5));
}
