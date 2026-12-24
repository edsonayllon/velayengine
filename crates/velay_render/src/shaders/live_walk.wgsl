// Walking through the blocks (after live_common.wgsl). A word tells which of 4 x 4 x 2 blocks are solid.

@group(1) @binding(0) var<uniform> live: Live;
@group(1) @binding(2) var<storage, read> solid: array<u32>;

fn solid_word(at: vec3i) -> u32 {
    let w = vec3u(at) / vec3u(4u, 4u, 2u);
    let n = live.blocks.xyz / vec3u(4u, 4u, 2u);
    return solid[w.x + n.x * (w.y + n.y * w.z)];
}

fn in_grid(at: vec3i) -> bool {
    return all(at >= vec3i(0)) && all(at < vec3i(live.blocks.xyz));
}

fn is_solid(at: vec3i) -> bool {
    if (!in_grid(at)) {
        return false;
    }
    return ((solid_word(at) >> u32((at.x & 3) + 4 * (at.y & 3) + 16 * (at.z & 1))) & 1u) != 0u;
}

// The first solid block that a ray from `o` along `d` meets past `from` and before `to`, or x < 0. All in
// blocks.
fn walk(o: vec3f, d: vec3f, from_t: f32, to: f32) -> vec3i {
    let dir = select(d, vec3f(1e-6), abs(d) < vec3f(1e-6));
    let inv = 1.0 / dir;
    let up = dir > vec3f(0.0);
    let ahead = select(vec3f(0.0), vec3f(1.0), up);
    let step = select(vec3i(-1), vec3i(1), up);
    var at = vec3i(floor(o));
    var next = (vec3f(at) + ahead - o) * inv;
    var t = 0.0;
    for (var k = 0; k < 512; k++) {
        if (t >= to || !in_grid(at)) {
            return vec3i(-1);
        }
        let word = solid_word(at);
        if (word == 0u) {
            // All of these are empty: on to where the ray leaves them.
            let lo = at & vec3i(~3, ~3, ~1);
            let hi = lo + vec3i(3, 3, 1);
            let ends = (vec3f(select(lo, hi, up)) + ahead - o) * inv;
            t = min(ends.x, min(ends.y, ends.z));
            at = clamp(vec3i(floor(o + dir * t)), lo, hi);
            if (ends.x <= t) {
                at.x = select(lo.x - 1, hi.x + 1, up.x);
            } else if (ends.y <= t) {
                at.y = select(lo.y - 1, hi.y + 1, up.y);
            } else {
                at.z = select(lo.z - 1, hi.z + 1, up.z);
            }
            next = (vec3f(at) + ahead - o) * inv;
            continue;
        }
        if (t >= from_t && ((word >> u32((at.x & 3) + 4 * (at.y & 3) + 16 * (at.z & 1))) & 1u) != 0u) {
            return at;
        }
        t = min(next.x, min(next.y, next.z));
        if (next.x <= t) {
            at.x += step.x;
            next.x += abs(inv.x);
        } else if (next.y <= t) {
            at.y += step.y;
            next.y += abs(inv.y);
        } else {
            at.z += step.z;
            next.z += abs(inv.z);
        }
    }
    return vec3i(-1);
}

fn open_between(a: vec3f, b: vec3f, from_t: f32, short: f32) -> bool {
    let way = b - a;
    let far = length(way);
    return far <= from_t + short || walk(a, way / far, from_t, far - short).x < 0;
}
