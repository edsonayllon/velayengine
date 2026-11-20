// Soft particles (`ParticleEmitter`): camera-facing cards drawn over the lit, resolved frame.
// Nothing is stored per particle: each one's place, size and opacity is worked out here from
// its slot number and the emitter (whose age is the clock), so the same tick always draws the
// same cloud.

struct Emitter {
    model: mat4x4f,
    view_proj: mat4x4f,
    cam_right: vec4f,  // w: the emitter's age in seconds
    cam_up: vec4f,     // w: lifetime
    cam_pos: vec4f,    // w: lifetime jitter
    proj: vec4f,       // near, far, soft distance, intensity
    shape: vec4f,      // kind (0 point, 1 disc, 2 ring), inner radius, radius, burst
    velocity: vec4f,   // kind (0 cone, 1 radial), speed min, speed max, cone half angle (radians)
    direction: vec4f,  // cone axis xyz (emitter space); radial: lift min, lift max
    gravity: vec4f,    // xyz, w drag
    wind: vec4f,       // xyz, w seed
    size: vec4f,       // start, end, slot count, lit
    color: vec4f,
    color_end: vec4f,
    sun_dir: vec4f,    // the way the sun's light travels; w 1 if additive
    sun_color: vec4f,  // rgb * intensity
    ambient: vec4f,    // rgb sky light
    fog: vec4f,        // rgb, w density
}

@group(0) @binding(0) var<uniform> e: Emitter;
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    // x distance in front of the camera, y per-particle random, z size in metres
    @location(2) info: vec3f,
    @location(3) world: vec3f,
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

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> Out {
    var o: Out;
    o.clip = vec4f(0.0, 0.0, 2.0, 1.0); // off screen unless the particle is alive
    let t = e.cam_right.w;
    let count = max(e.size.z, 1.0);
    // Which slots are in use is fixed per slot, so turning intensity up or down adds and removes
    // whole particles and never moves the others.
    if (f32(pcg(slot * 2654435761u + 17u)) / 4294967295.0 > e.proj.w) {
        return o;
    }
    let life_len = max(e.cam_up.w, 1e-3) * (1.0 - clamp(e.cam_pos.w, 0.0, 0.95) * rnd(slot, 0u, 9u));
    var age = t;
    var life_no = 0u;
    if (e.shape.w < 0.5) {
        // Slots are born one after another across a lifetime, then again every lifetime.
        let phase = (f32(slot) + rnd(slot, 0u, 8u)) / count;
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
    let a = rnd(slot, life_no, 1u) * 6.2831853;
    var p0 = vec3f(0.0);
    if (e.shape.x > 0.5) {
        let inner = select(0.0, e.shape.y, e.shape.x > 1.5);
        let r = sqrt(mix(inner * inner, e.shape.z * e.shape.z, rnd(slot, life_no, 2u)));
        p0 = vec3f(cos(a) * r, 0.0, sin(a) * r);
    }
    let speed = mix(e.velocity.y, e.velocity.z, rnd(slot, life_no, 3u));
    var v0: vec3f;
    if (e.velocity.x > 0.5) {
        // Outward from the axis: from where it stands on a disc or ring, or any way from a point.
        var out_dir = vec3f(cos(a), 0.0, sin(a));
        let jitter = (rnd(slot, life_no, 4u) - 0.5) * 0.6;
        out_dir = vec3f(cos(a + jitter), 0.0, sin(a + jitter));
        v0 = out_dir * speed + vec3f(0.0, mix(e.direction.x, e.direction.y, rnd(slot, life_no, 5u)), 0.0);
    } else {
        let axis = normalize(e.direction.xyz + vec3f(0.0, 1e-6, 0.0));
        let cos_t = mix(1.0, cos(e.velocity.w), rnd(slot, life_no, 4u));
        let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
        let b = rnd(slot, life_no, 5u) * 6.2831853;
        let side = normalize(cross(axis, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(axis.x) > 0.9)));
        let side2 = cross(axis, side);
        v0 = (axis * cos_t + (side * cos(b) + side2 * sin(b)) * sin_t) * speed;
    }
    let w0 = (e.model * vec4f(p0, 1.0)).xyz;
    let wv = (e.model * vec4f(v0, 0.0)).xyz;

    // ----- where it is now: drag slows it toward the wind, gravity pulls throughout -----
    let k = e.gravity.w;
    var pos: vec3f;
    if (k > 1e-3) {
        let vt = e.wind.xyz + e.gravity.xyz / k;
        pos = w0 + (wv - vt) * (1.0 - exp(-k * age)) / k + vt * age;
    } else {
        pos = w0 + (wv + e.wind.xyz) * age + 0.5 * e.gravity.xyz * age * age;
    }

    let size = mix(e.size.x, e.size.y, u) * (0.7 + 0.6 * rnd(slot, life_no, 6u));
    let corner = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 2.0 - 1.0;
    // Each card is turned its own way and keeps turning slowly, so the cloud never shows a grid.
    let turn = rnd(slot, life_no, 7u) * 6.2831853 + (rnd(slot, 0u, 10u) - 0.5) * age * 0.8;
    let rc = vec2f(corner.x * cos(turn) - corner.y * sin(turn), corner.x * sin(turn) + corner.y * cos(turn));
    let world = pos + (e.cam_right.xyz * rc.x + e.cam_up.xyz * rc.y) * size * 0.5;

    var col = mix(e.color, e.color_end, u);
    // In over the first tenth of its life and out over the last third, whatever the colours say.
    col.a *= smoothstep(0.0, 0.1, u) * (1.0 - smoothstep(0.66, 1.0, u));
    o.clip = e.view_proj * vec4f(world, 1.0);
    o.uv = corner;
    o.color = col;
    o.info = vec3f(o.clip.w, rnd(slot, life_no, 11u), size);
    o.world = pos;
    return o;
}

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
    let r2 = dot(i.uv, i.uv);
    if (r2 >= 1.0) {
        discard;
    }
    // A soft puff with a broken edge, different for every particle.
    let n = noise(i.uv * 2.3 + i.info.y * 37.0) * 0.6 + noise(i.uv * 5.1 - i.info.y * 91.0) * 0.4;
    let fall = 1.0 - sqrt(r2);
    var alpha = i.color.a * smoothstep(0.0, 0.75, fall * (0.55 + 0.9 * n));

    // Hidden behind nearer surfaces, and fading where the card meets one.
    let size = vec2i(textureDimensions(depth_tex));
    let px = clamp(vec2i(i.clip.xy), vec2i(0), size - vec2i(1));
    let d = textureLoad(depth_tex, px, 0);
    // A negative near marks an orthographic view: its depth is linear from near to far.
    let near = abs(e.proj.x);
    var scene_z = near * e.proj.y / (e.proj.y - d * (e.proj.y - near));
    if (e.proj.x < 0.0) {
        scene_z = near + d * (e.proj.y - near);
    }
    let gap = scene_z - i.info.x;
    if (gap <= 0.0) {
        discard;
    }
    alpha *= clamp(gap / max(e.proj.z, 1e-3), 0.0, 1.0);
    // And fading as the camera passes through it, instead of a card filling the screen.
    alpha *= smoothstep(near * 2.0, near * 2.0 + max(i.info.z * 0.5, 0.2), i.info.x);
    if (alpha <= 0.002) {
        discard;
    }

    var rgb = i.color.rgb;
    if (e.size.w > 0.5) {
        // Lit as a little ball of dust: its card's bulge takes the sun on one side.
        let toward = normalize(e.cam_pos.xyz - i.world);
        let bulge = normalize(e.cam_right.xyz * i.uv.x + e.cam_up.xyz * i.uv.y + toward * sqrt(max(1.0 - r2, 0.0)) * 1.2);
        let wrap = dot(bulge, -e.sun_dir.xyz) * 0.5 + 0.5;
        rgb *= e.sun_color.rgb * (0.25 + 0.75 * wrap * wrap) * 0.32 + e.ambient.rgb;
    }
    if (e.fog.w > 0.0) {
        rgb = mix(e.fog.rgb, rgb, exp(-e.fog.w * distance(e.cam_pos.xyz, i.world)));
    }
    // Premultiplied: additive particles add their light and cover nothing.
    return vec4f(rgb * alpha, select(alpha, 0.0, e.sun_dir.w > 0.5));
}
