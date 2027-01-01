// Light that is worked out while the game runs (`Environment::live_light`; live.rs): what its passes share.
//
// The scene about the camera is held as small blocks, in units of which everything here is measured. Each
// block keeps two surfaces, one for each way it may face along the axis it faces most, so that the two
// sides of a thin wall don't mix.

struct Live {
    origin: vec4f,      // the grid's lowest corner in the world, w a block's side
    blocks: vec4u,      // how many there are each way, w which quarter of the work this frame does
    probes: vec4u,      // the probes, 8 blocks apart, w 1 to do all four quarters
    cells: vec4u,       // the cells light is read from, 2 blocks apart, w 1 if there is none from before
    probes_from: vec4i, // where this frame's probe 0 stood among the last one's
    cells_from: vec4i,  // w 1 if the box has moved, so that every block is lit anew
    how: vec4f,         // x how much of a cell's new light is taken, y what scales it back when it is read
}

// A colour of any brightness in 32 bits, of which the larger is the brighter.
fn glow_pack(c: vec3f) -> u32 {
    let top = max(c.r, max(c.g, c.b));
    if (!(top > 1e-6)) {
        return 0u;
    }
    let e = clamp(i32(ceil(log2(top))), -30, 30);
    let part = vec3u(clamp(c * exp2(f32(-e)), vec3f(0.0), vec3f(1.0)) * 255.0 + 0.5);
    return (u32(e + 31) << 24u) | (part.r << 16u) | (part.g << 8u) | part.b;
}

fn glow_unpack(v: u32) -> vec3f {
    if (v == 0u) {
        return vec3f(0.0);
    }
    return vec3f(vec3u(v >> 16u, v >> 8u, v) & vec3u(255u)) / 255.0 * exp2(f32(i32(v >> 24u) - 31));
}

// A surface: how bright it is (so that the brightest there wins, whichever is drawn first), its colour and
// the way it faces. Never 0.
fn face_pack(color: vec3f, n: vec3f) -> u32 {
    let c = sqrt(clamp(color, vec3f(0.0), vec3f(1.0)));
    let luma = u32(clamp(dot(c, vec3f(0.3, 0.6, 0.1)), 0.0, 1.0) * 254.0) + 1u;
    let rgb = vec3u(c * vec3f(31.0, 63.0, 31.0) + 0.5);
    var o = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0) {
        o = (1.0 - abs(o.yx)) * select(vec2f(-1.0), vec2f(1.0), o >= vec2f(0.0));
    }
    let q = vec2u(round((o * 0.5 + 0.5) * 14.0));
    return (luma << 24u) | (rgb.r << 19u) | (rgb.g << 13u) | (rgb.b << 8u) | (q.x << 4u) | q.y;
}

fn face_color(v: u32) -> vec3f {
    let c = vec3f(f32((v >> 19u) & 31u), f32((v >> 13u) & 63u), f32((v >> 8u) & 31u)) / vec3f(31.0, 63.0, 31.0);
    return c * c;
}

fn face_normal(v: u32) -> vec3f {
    let o = vec2f(f32((v >> 4u) & 15u), f32(v & 15u)) / 14.0 * 2.0 - 1.0;
    var n = vec3f(o, 1.0 - abs(o.x) - abs(o.y));
    if (n.z < 0.0) {
        n = vec3f((1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)), n.z);
    }
    return normalize(n);
}
