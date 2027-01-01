// Which squares of the sun's shadow a picture shows something in (pages.rs): a bit for each place in the book.

struct Mark {
    inv_view_proj: mat4x4f,
    from_world: mat4x4f, // to metres on the light's plane, and depth in the maps
    eye: vec4f,          // w metres a pixel covers a metre off
    forward: vec4f,      // w metres a pixel covers in a view without perspective
    steps: vec4i,        // x pixels between those looked at, yz the first
    more: vec4f,         // x levels coarser than asked, y the tangent of half the sun's width, z how far shadows go
}

// (As in scene.wgsl.)
const LEVELS: i32 = 12;
const SIDE: i32 = 64;
const INNER: f32 = 120.0;
const FINEST: f32 = 0.0025;

@group(0) @binding(0) var<uniform> mark: Mark;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> bits: array<atomic<u32>>;

@compute @workgroup_size(8, 8)
fn cs_mark(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2i(textureDimensions(depth));
    let c = vec2i(id.xy) * mark.steps.x + mark.steps.yz;
    if (any(c >= size)) {
        return;
    }
    let z = textureLoad(depth, c, 0);
    if (z >= 1.0) {
        return;
    }
    let h = mark.inv_view_proj * vec4f((vec2f(c) + 0.5) / vec2f(size) * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), z, 1.0);
    let p = h.xyz / h.w;
    let off = dot(p - mark.eye.xyz, mark.forward.xyz);
    if (off > mark.more.z) {
        return;
    }
    let at = (mark.from_world * vec4f(p, 1.0)).xy;
    let eye = (mark.from_world * vec4f(mark.eye.xyz, 1.0)).xy;
    var level = log2(max(off * mark.eye.w + mark.forward.w, 1e-6) / FINEST) + 0.5 + mark.more.x;
    // How far about the place its shadow is looked for, in texels.
    var about = 4.5;
    if (mark.more.y > 0.0) {
        level = max(level, ceil(log2(mark.more.y * 25.0 / (60.0 * FINEST))));
        about = 64.0;
    }
    for (var l = clamp(i32(floor(level)), 0, LEVELS - 1); l < LEVELS; l++) {
        let wide = FINEST * exp2(f32(l));
        let middle = vec2i(floor(eye / (wide * INNER)));
        if (any(abs(vec2i(floor(at / (wide * INNER))) - middle) > vec2i(SIDE / 2 - 2))) {
            continue; // (Too far off for the book.)
        }
        for (var k = 0; k < 4; k++) {
            let to = vec2f(f32(k & 1), f32(k >> 1u)) * 2.0 - 1.0;
            let place = vec2i(floor((at / wide + to * about) / INNER)) & vec2i(SIDE - 1);
            let bit = u32((l * SIDE + place.y) * SIDE + place.x);
            atomicOr(&bits[bit / 32u], 1u << (bit % 32u));
        }
        return;
    }
}
