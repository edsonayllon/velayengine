// What blocks the light, found by distance fields (fields.rs; see rt_core.wgsl): for every place near a thing, how far
// its surface is. A ray steps by that from place to place, and how near it came to each thing on its way says how much
// of the sun's disc is covered, so one ray does for a soft edge.
//
// `fields` holds, 16 bytes each: eight rows of what the frame is like (`Fields::lay`), the things, the squares they are
// looked up by, and the grids of distances.

// A thing: what takes a place in the world into its own space, and its shape there.
struct Shape {
    rows: array<vec4f, 3>,
    sphere: vec4f, // about it, in the world
    half: vec4f,   // half its box (a ball: its radius), w how long its unit is in the world at the least
    middle: vec4f, // the box's, w the side of a cell of its grid, 0 for a box and -1 for a ball
    grid: vec4u,   // cells each way, and where the grid begins
}

fn shape_of(k: u32) -> Shape {
    let i = fields[0].x + k * 7u;
    return Shape(
        array(bitcast<vec4f>(fields[i]), bitcast<vec4f>(fields[i + 1u]), bitcast<vec4f>(fields[i + 2u])),
        bitcast<vec4f>(fields[i + 3u]), bitcast<vec4f>(fields[i + 4u]), bitcast<vec4f>(fields[i + 5u]), fields[i + 6u]);
}

fn shape_sphere(k: u32) -> vec4f {
    return bitcast<vec4f>(fields[fields[0].x + k * 7u + 3u]);
}

fn into_shape(s: Shape, p: vec3f) -> vec3f {
    let h = vec4f(p, 1.0);
    return vec3f(dot(s.rows[0], h), dot(s.rows[1], h), dot(s.rows[2], h));
}

// The distance from `p` (in its own space) to the thing's surface, in metres in the world: less than none inside it,
// and never more than it is.
fn shape_distance(s: Shape, p: vec3f) -> f32 {
    let q = p - s.middle.xyz;
    let off = abs(q) - s.half.xyz;
    if (s.middle.w == 0.0) {
        return (length(max(off, vec3f(0.0))) + min(max(off.x, max(off.y, off.z)), 0.0)) * s.half.w;
    }
    if (s.middle.w < 0.0) {
        return (length(q) - s.half.x) * s.half.w;
    }
    // Past the grid: there is no more to it than what its edge says, squared and added, since the surface is inside.
    let past = length(max(off, vec3f(0.0)));
    let cells = vec3f(s.grid.xyz);
    let at = clamp((q + s.half.xyz) / s.middle.w, vec3f(0.0), cells - 1e-3);
    let c = vec3u(at);
    let f = at - vec3f(c);
    let v = fields[s.grid.w + c.x + s.grid.x * (c.y + s.grid.y * c.z)];
    let a = mix(vec4f(unpack2x16snorm(v.x), unpack2x16snorm(v.y)), vec4f(unpack2x16snorm(v.z), unpack2x16snorm(v.w)), f.z);
    let b = mix(a.xy, a.zw, f.y);
    let d = mix(b.x, b.y, f.x) * 2.0 * length(s.half.xyz);
    return select(d, sqrt(past * past + max(d, 0.0) * max(d, 0.0)), past > 0.0) * s.half.w;
}

// How far a ray that leaves `s`'s own surface is taken to be lifted off it: a grid knows a surface to a tenth of a cell,
// and what is thinner than one it holds thicker than it is. Gone three cells on.
fn shape_lift(s: Shape, here: f32, t: f32) -> f32 {
    let cell = s.middle.w * s.half.w;
    if (cell <= 0.0) {
        return 0.0;
    }
    return max(0.25 * cell - here, 0.0) * max(1.0 - t / (3.0 * cell), 0.0);
}

// Which things stand about the place `at` of a square grid (row `g` of the head): where their list begins, and how
// many there are.
fn shapes_about(g: u32, at: vec2f) -> vec2u {
    let head = bitcast<vec4f>(fields[g]);
    let c = (at - head.xy) * head.z;
    if (any(c < vec2f(0.0)) || any(c >= vec2f(head.w))) {
        return vec2u(0u);
    }
    let i = u32(c.x) + u32(c.y) * u32(head.w);
    let heads = fields[g + 1u].x;
    let v = fields[heads + i / 4u][i % 4u];
    return vec2u(v >> 8u, v & 255u);
}

fn listed(i: u32) -> u32 {
    return fields[i / 4u][i % 4u];
}

// The share of the sun's disc seen from `origin`, 0 (in shadow) to 1. `l` points at the sun and `tan_radius` is the
// tangent of its angular radius. Each of the `count` looks goes to a place of the disc and sees about it as far as the
// next: a few tell a soft edge without a grain.
fn rt_trace_sun(origin: vec3f, l: vec3f, tan_radius: f32, count: u32, pixel: vec2f) -> f32 {
    if (count == 0u) {
        return 1.0;
    }
    let about = shapes_about(2u, vec2f(dot(origin, bitcast<vec3f>(fields[4].xyz)), dot(origin, bitcast<vec3f>(fields[5].xyz))));
    let wide = max(tan_radius, 1e-3);
    let looks = min(count, 16u);
    let each = max(wide * select(0.75 / sqrt(f32(looks)), 1.0, looks == 1u), 1e-3);
    let basis = rt_basis(l);
    let turn = rt_noise(pixel) * 6.2831853;
    var ways: array<vec3f, 16>;
    var opens: array<f32, 16>;
    for (var j = 0u; j < looks; j++) {
        let r = select(sqrt((f32(j) + 0.5) / f32(looks)) * tan_radius, 0.0, looks == 1u);
        let a = f32(j) * GOLDEN_ANGLE + turn;
        ways[j] = normalize(l + (basis[0] * cos(a) + basis[1] * sin(a)) * r);
        opens[j] = 1.0;
    }
    for (var k = 0u; k < about.y; k++) {
        let id = listed(about.x + k);
        let ball = shape_sphere(id);
        let to = ball.xyz - origin;
        let along = dot(to, l);
        if (along + ball.w <= 0.0) {
            continue;
        }
        let aside = dot(to, to) - along * along;
        let reach = ball.w + wide * (along + ball.w);
        if (aside >= reach * reach) {
            continue;
        }
        let s = shape_of(id);
        let p = into_shape(s, origin);
        let here = shape_distance(s, p);
        let end = along + ball.w;
        let least = max(s.middle.w * s.half.w * 0.5, ball.w * 0.004);
        for (var j = 0u; j < looks; j++) {
            let way = into_shape(s, origin + ways[j]) - p;
            var t = max(along - reach, 0.0);
            if (t == 0.0) {
                t = max(here, 0.0) * 0.9 + 1e-3;
            }
            for (var i = 0; i < 64 && t < end && opens[j] > 0.0; i++) {
                let h = shape_distance(s, p + way * t) + shape_lift(s, here, t);
                opens[j] = min(opens[j], h / (t * each));
                t += max(h * 0.9, max(least, t * each * 0.25));
            }
        }
    }
    var sum = 0.0;
    for (var j = 0u; j < looks; j++) {
        let open = max(opens[j], 0.0);
        sum += open * open * (3.0 - 2.0 * open);
    }
    return sum / f32(looks);
}

// How open the hemisphere over a surface facing `n` is, 1 (nothing near) to 0: cones out to `radius`, each as wide as
// its share of the hemisphere, what stands in one counting for more the nearer it is.
fn rt_trace_ao(origin: vec3f, n: vec3f, radius: f32, count: u32, pixel: vec2f) -> f32 {
    let cones = clamp(count, 1u, 16u);
    let about = shapes_about(6u, origin.xz);
    let basis = rt_basis(n);
    let turn = rt_noise(pixel + vec2f(37.0, 17.0)) * 6.2831853;
    var ways: array<vec4f, 16>;
    var blocked: array<f32, 16>;
    for (var k = 0u; k < cones; k++) {
        let u = (f32(k) + 0.5) / f32(cones);
        let a = f32(k) * GOLDEN_ANGLE + turn;
        // (No wider than leaves the surface itself out of it.)
        let wide = min(1.0 / sqrt(f32(cones)), sqrt(1.0 - u));
        ways[k] = vec4f(normalize((basis[0] * cos(a) + basis[1] * sin(a)) * sqrt(u) + n * sqrt(1.0 - u)), wide);
    }
    for (var j = 0u; j < about.y; j++) {
        let id = listed(about.x + j);
        let ball = shape_sphere(id);
        let to = origin - ball.xyz;
        if (dot(to, to) >= (ball.w + radius) * (ball.w + radius)) {
            continue;
        }
        let s = shape_of(id);
        let p = into_shape(s, origin);
        let here = shape_distance(s, p);
        if (here >= radius) {
            continue;
        }
        for (var k = 0u; k < cones; k++) {
            let way = into_shape(s, origin + ways[k].xyz) - p;
            var t = radius * 0.06;
            for (var i = 0; i < 6 && t < radius; i++) {
                let h = shape_distance(s, p + way * t) + shape_lift(s, here, t);
                let near = 1.0 - t / radius;
                blocked[k] = max(blocked[k], clamp(1.0 - h / (t * ways[k].w), 0.0, 1.0) * near * (2.0 - near));
                t += max(h * 0.9, t * 0.5);
            }
        }
    }
    var sum = 0.0;
    for (var k = 0u; k < cones; k++) {
        sum += blocked[k];
    }
    return 1.0 - sum / f32(cones);
}
