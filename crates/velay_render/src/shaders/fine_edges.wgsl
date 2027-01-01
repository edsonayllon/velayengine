// Edges smoothed by their shape (fine_edges.rs).

@group(0) @binding(0) var<uniform> exposure: vec4f; // x
@group(0) @binding(1) var tex_a: texture_2d<f32>;
@group(0) @binding(2) var tex_b: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

const BRIGHTEST = 6e4; // about what a half float holds

fn load_a(p: vec2i) -> vec4f {
    return textureLoad(tex_a, clamp(p, vec2i(0), vec2i(textureDimensions(tex_a)) - 1), 0);
}

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// How light a pixel will look, about: 0 to 1, so that an edge counts the same in the dark as in the sun.
fn light(p: vec2i) -> f32 {
    let l = luma(clamp(load_a(p).rgb, vec3f(0.0), vec3f(BRIGHTEST))) * exposure.x;
    return sqrt(l / (1.0 + l));
}

const PLAIN = 0.05; // the least step worth smoothing

// Whether there is an edge on the pixel's left side (r) and on its upper one (g).
@fragment
fn fs_edges(@builtin(position) at: vec4f) -> @location(0) vec2f {
    let p = vec2i(at.xy);
    let here = light(p);
    let left = light(p + vec2i(-1, 0));
    let up = light(p + vec2i(0, -1));
    let step = abs(here - vec2f(left, up));
    var edge = vec2f(step >= vec2f(PLAIN));
    if (edge.x + edge.y == 0.0) {
        discard;
    }
    // Beside a much plainer edge a faint one is not seen, and would only lead the search astray.
    let others = max(
        max(abs(here - light(p + vec2i(1, 0))), abs(here - light(p + vec2i(0, 1)))),
        max(abs(left - light(p + vec2i(-2, 0))), abs(up - light(p + vec2i(0, -2)))),
    );
    edge *= vec2f(step * 2.0 >= vec2f(max(others, max(step.x, step.y))));
    return edge;
}

const FAR = 24; // pixels an edge is followed each way

fn edges(p: vec2i) -> vec2f {
    // (Past the picture there are none.)
    return textureLoad(tex_a, p, 0).rg * f32(all(p >= vec2i(0)) && all(p < vec2i(textureDimensions(tex_a))));
}

// Which way an edge turns where it ends, and how far its line is from it there: half a pixel over (+) or under
// (-) it, or 0 where it just stops or goes both ways. `q` is the pixel under the edge whose first side is that end.
// An edge that goes on past the next pixel is a real corner, which is left as it is.
fn turn(q: vec2i, across: vec2i, side: vec2f) -> f32 {
    let over = dot(edges(q - across), side);
    let under = dot(edges(q), side);
    if (over == under) {
        return 0.0;
    }
    let on = select(dot(edges(q + across), side), dot(edges(q - across * 2), side), over > under);
    return select(-0.5, 0.5, over > under) * (1.0 - on);
}

// The shares along one edge, the one on the pixel's upper side if `along` is to the right: how much the pixel takes
// from the one over it (x), and that one from it (y).
fn shares(p: vec2i, along: vec2i) -> vec2f {
    let across = vec2i(1) - along;
    let own = vec2f(across); // picks the edges that run this way,
    let side = vec2f(along); // and those that cross it
    var back = 0;
    var ends = vec2f(0.0);
    for (; back < FAR; back++) {
        let q = p - along * back;
        if (dot(edges(q) + edges(q - across), side) > 0.0) {
            ends.x = turn(q, across, side);
            break;
        }
        if (dot(edges(q - along), own) == 0.0) {
            break;
        }
    }
    var on = 0;
    for (; on < FAR; on++) {
        let q = p + along * (on + 1);
        if (dot(edges(q) + edges(q - across), side) > 0.0) {
            ends.y = turn(q, across, side);
            break;
        }
        if (dot(edges(q), own) == 0.0) {
            break;
        }
    }
    // The line goes from where the edge turns to its middle, and on to where it turns next: the shares are what
    // lies between line and edge inside this pixel, over the edge and under it.
    let long = f32(back + on + 1);
    let a = f32(back);
    let b = a + 1.0;
    let mid = long * 0.5;
    let first = vec2f(min(a, mid), min(b, mid));
    let second = vec2f(max(a, mid), max(b, mid));
    let areas = vec2f(
        ends.x * (first.y - first.x) * (1.0 - (first.x + first.y) / long),
        ends.y * (second.y - second.x) * ((second.x + second.y) / long - 1.0),
    );
    let over = max(areas, vec2f(0.0));
    let under = max(-areas, vec2f(0.0));
    return vec2f(under.x + under.y, over.x + over.y);
}

@fragment
fn fs_shares(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let p = vec2i(at.xy);
    let e = edges(p);
    if (e.x + e.y == 0.0) {
        discard;
    }
    var out = vec4f(0.0);
    if (e.y > 0.0) {
        out = vec4f(shares(p, vec2i(1, 0)), 0.0, 0.0);
    }
    if (e.x > 0.0) {
        out = vec4f(out.xy, shares(p, vec2i(0, 1)));
    }
    // (A share is at most a half: twice as fine in the 8 bits it is kept in.)
    return out * 2.0;
}

fn share(p: vec2i) -> vec4f {
    return textureLoad(tex_b, min(p, vec2i(textureDimensions(tex_b)) - 1), 0) * 0.5
        * f32(all(p < vec2i(textureDimensions(tex_b))));
}

// A colour as it is mixed: squeezed the way it will be shown, so that a lamp's edge is smoothed too where the plain
// mean of light and dark is still blinding.
fn squeezed(p: vec2i) -> vec3f {
    let c = clamp(load_a(p).rgb, vec3f(0.0), vec3f(BRIGHTEST));
    return c / (1.0 + luma(c) * exposure.x);
}

@fragment
fn fs_blend(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let p = vec2i(at.xy);
    let here = share(p);
    // From over, under, left and right.
    var from_all = vec4f(here.x, share(p + vec2i(0, 1)).y, here.z, share(p + vec2i(1, 0)).w);
    if (max(max(from_all.x, from_all.y), max(from_all.z, from_all.w)) < 0.004) {
        discard;
    }
    // One way only, the one that matters more: both together would blur a corner.
    var along = vec2i(0, 1);
    var two = from_all.xy;
    if (max(from_all.z, from_all.w) > max(two.x, two.y)) {
        along = vec2i(1, 0);
        two = from_all.zw;
    }
    let c = squeezed(p) * (1.0 - two.x - two.y) + squeezed(p - along) * two.x + squeezed(p + along) * two.y;
    return vec4f(c / max(1.0 - luma(c) * exposure.x, 1e-5), 1.0);
}
