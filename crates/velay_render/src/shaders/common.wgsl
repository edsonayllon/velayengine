// Shared by the scene and shadow shaders: per-instance data, the per-pass draw list and skinning.
//
// Each pass draws `draw_indices[instance_index]`, so one instance buffer serves the camera and
// every shadow cascade, each with its own culled list.

// Whether a surface that leaves some of its pixels out (`Instance::veins_shape.y`) leaves out the one at
// `at`: an even stipple, fixed on the screen. Up to 1 it is the share left out by a surface's opacity;
// from 2, two more than the share by a mesh that goes with distance; from 4, four more than that by one
// that comes, which has just the pixels that one going leaves free. From 8 it does both: eights count
// 1024ths left out by the opacity. (`leaves_out` in renderer.rs.)
fn left_out(how: f32, at: vec2f) -> bool {
    if (how <= 0.0) {
        return false;
    }
    let dither = fract(52.9829189 * fract(dot(floor(at), vec2f(0.06711056, 0.00583715))));
    if (how < 2.0) {
        return dither < how;
    }
    let eights = floor(how * 0.125);
    let far = how - eights * 8.0;
    // (Distance shares out the pixels that the opacity leaves.)
    let kept = (dither - eights / 1024.0) / max(1.0 - eights / 1024.0, 1e-4);
    return kept < 0.0 || select((kept < far - 2.0), (kept >= 5.0 - far), (far >= 4.0));
}

// Whether distance has left no more than half of it.
fn half_gone(how: f32) -> bool {
    let far = how - floor(how * 0.125) * 8.0;
    return (far > 2.5 && far < 4.0) || far > 4.5;
}

// Whether it has no one depth to give a shadow map or the trace pass, and nothing to be clicked on. A mesh
// that comes or goes with distance is there while more than half of it is.
fn hardly_there(how: f32) -> bool {
    return (how > 0.0 && how < 2.0) || how >= 8.0 || half_gone(how);
}

struct Instance {
    // Rows of the 3x4 affine model matrix.
    row0: vec4f,
    row1: vec4f,
    row2: vec4f,
    base_color: vec4f,
    emissive_metallic: vec4f,
    // x roughness, y unlit, z first joint matrix, w alpha cutoff. A negative z is a morphed
    // instance: -z indexes its morph header in `joints` (see `apply_morphs`).
    params: vec4f,
    // x subsurface (0..1, skin), y figure-light slot + 1 (0 = none), z normal-map strength
    // (0 = no normal map: the tangent is not read)
    figure: vec4f,
    // Veins through the material (Material::veins): rgb their colour, a their strength (0 = none)
    veins: vec4f,
    // x the veins' spacing in metres, y how much of the surface is left out (1 - Material::opacity), z the
    // lights that reach it, w 1 for patches plus twice the pattern space's matrix in `joints`
    veins_shape: vec4f,
    // The wind on it (`Sway`): xy the furthest lean along x and z in metres (0 = none), z the
    // wind's clock in seconds, w two half floats: 1 / the height the lean builds over, and how
    // much leaves tremble (below 0: something treads on it, and x and y are each two half floats, the lean
    // and how far it is pushed)
    wind: vec4f,
}

@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read> draw_indices: array<u32>;
@group(0) @binding(3) var<storage, read> joints: array<mat4x4f>;
// Morph target deltas of every model with blend shapes (layout: `MorphInfo` in resources.rs).
@group(0) @binding(6) var<storage, read> morph_deltas: array<vec4f>;

struct VsIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    // xyz along +U, w handedness: bitangent = cross(normal, tangent.xyz) * w
    @location(5) tangent: vec4f,
    // The root of its colour, linear RGB
    @location(6) color: vec4f,
}

struct SkinIn {
    @location(3) joints: vec4u,
    @location(4) weights: vec4f,
}

fn model_point(inst: Instance, p: vec3f) -> vec3f {
    let h = vec4f(p, 1.0);
    let at = vec3f(dot(inst.row0, h), dot(inst.row1, h), dot(inst.row2, h));
    if (inst.wind.x == 0.0 && inst.wind.y == 0.0) {
        return at;
    }
    return blown(inst, at);
}

// Where the wind has moved a point that stands at `at`. Every pass comes through here, so a
// plant, its shadow and what a tap on it finds agree.
fn blown(inst: Instance, at: vec3f) -> vec3f {
    var lean = inst.wind.xy;
    var push = vec2f(0.0);
    let t = inst.wind.z;
    let shape = abs(unpack2x16float(bitcast<u32>(inst.wind.w)));
    if (inst.wind.w < 0.0) {
        // Something treads on it: each of the two is a pair of half floats, the lean and how far it is pushed.
        let x = unpack2x16float(bitcast<u32>(inst.wind.x));
        let y = unpack2x16float(bitcast<u32>(inst.wind.y));
        lean = vec2f(x.x, y.x);
        push = vec2f(x.y, y.y);
    }
    let up = at.y - inst.row1.w;
    // Bending like a rod held at one end: hardly at all near it, most at the tip.
    let k = min(abs(up) * shape.x, 1.5);
    let bend = k * k;
    let far = length(lean);
    let dir = select(vec2f(1.0, 0.0), lean / max(far, 1e-9), far > 0.0);
    let along = dot(at.xz, dir);
    let side = dot(at.xz, vec2f(-dir.y, dir.x));
    let gust = gust_at(along, side, t);
    let across = 0.25 * sin(side * 0.7 + along * 0.2 - t * 1.7);
    var move_by = (dir * gust + vec2f(-dir.y, dir.x) * across) * far * bend;
    let leaf = vec3f(
        sin(dot(at, vec3f(9.1, 5.3, 7.7)) - t * 7.3),
        sin(dot(at, vec3f(6.7, 8.9, 4.1)) - t * 8.9),
        sin(dot(at, vec3f(4.9, 7.1, 9.7)) - t * 6.1),
    ) * shape.y * far * 0.25 * min(k, 1.0);
    move_by += leaf.xz;
    // (Trodden on it gives sooner, from low down.)
    move_by += push * min(k, 1.0) * (2.0 - min(k, 1.0));
    // The tip comes down as it goes over, so nothing grows longer.
    let drop = dot(move_by, move_by) / max(2.0 * abs(up), 1e-3);
    return at + vec3f(move_by.x, leaf.y - sign(up) * min(drop, abs(up) * 0.5), move_by.y);
}

// The cofactor matrix is the inverse transpose scaled by the determinant: correct normals under
// non-uniform scale without shipping a normal matrix per instance.
fn model_normal(inst: Instance, n: vec3f) -> vec3f {
    let a = vec3f(inst.row0.x, inst.row1.x, inst.row2.x);
    let b = vec3f(inst.row0.y, inst.row1.y, inst.row2.y);
    let c = vec3f(inst.row0.z, inst.row1.z, inst.row2.z);
    let bc = cross(b, c);
    let cof = mat3x3f(bc, cross(c, a), cross(a, b));
    return cof * n * sign(dot(a, bc));
}

// A direction that lies in the surface (a tangent): it moves with the model matrix itself, and
// its handedness flips when the matrix mirrors.
fn model_tangent(inst: Instance, t: vec4f) -> vec4f {
    let a = vec3f(inst.row0.x, inst.row1.x, inst.row2.x);
    let b = vec3f(inst.row0.y, inst.row1.y, inst.row2.y);
    let c = vec3f(inst.row0.z, inst.row1.z, inst.row2.z);
    return vec4f(mat3x3f(a, b, c) * t.xyz, t.w * sign(dot(a, cross(b, c))));
}

fn skin_matrix(s: SkinIn, base: u32) -> mat4x4f {
    let w = s.weights;
    return joints[base + s.joints.x] * w.x + joints[base + s.joints.y] * w.y + joints[base + s.joints.z] * w.z
        + joints[base + s.joints.w] * w.w;
}

struct Morphed {
    pos: vec3f,
    normal: vec3f,
}

// How hard it blows at a place, 0.45 on the whole: waves that travel with the wind, three of them that never line up,
// so that it doesn't repeat.
fn gust_at(along: f32, side: f32, t: f32) -> f32 {
    return 0.45 + 0.3 * sin(along * 0.35 + side * 0.11 - t * 1.1)
        + 0.17 * sin(along * 0.9 - side * 0.4 - t * 2.3 + 1.7) + 0.08 * sin(along * 2.1 + side * 1.3 - t * 4.1);
}

// A branch or a leaf turned by the wind about where it hangs (swing.rs): `own` that place and its length, `on` the
// same of the branch that carries it, which it goes along with.
fn swung(inst: Instance, flex: f32, own: vec4f, on: vec4f, o: Morphed) -> Morphed {
    return swung_by(inst, flex, on, swung_by(inst, flex, own, o));
}

fn swung_by(inst: Instance, flex: f32, piece: vec4f, o: Morphed) -> Morphed {
    if (piece.w <= 0.0 || (inst.wind.x == 0.0 && inst.wind.y == 0.0)) {
        return o;
    }
    var lean = inst.wind.xy;
    if (inst.wind.w < 0.0) {
        lean = vec2f(unpack2x16float(bitcast<u32>(inst.wind.x)).x, unpack2x16float(bitcast<u32>(inst.wind.y)).x);
    }
    let far = length(lean);
    if (far <= 0.0) {
        return o;
    }
    let dir = lean / far;
    let low = abs(unpack2x16float(bitcast<u32>(inst.wind.w)).x); // 1 / the plant's height
    let a = vec3f(inst.row0.x, inst.row1.x, inst.row2.x);
    let long = max(piece.w * length(a), 1e-3);
    let h = vec4f(piece.xyz, 1.0);
    let at = vec3f(dot(inst.row0, h), dot(inst.row1, h), dot(inst.row2, h));
    let t = inst.wind.z;
    // Each at a moment of its own, and the shorter the quicker, as a pendulum is.
    let own = fract(sin(dot(at, vec3f(12.99, 78.23, 37.72))) * 4375.5);
    let rate = 5.0 / sqrt(max(long, 0.06));
    let gust = gust_at(dot(at.xz, dir), dot(at.xz, vec2f(-dir.y, dir.x)), t);
    let beat = sin(t * rate + own * 6.2832) + 0.5 * sin(t * rate * 1.73 + own * 23.0);
    let turn = min(far * low * min(1.0 + 0.5 / max(long * low, 1e-3), 6.0) * flex, 0.7) * gust * (0.5 + 0.7 * beat);
    // Over with the wind, and a little to the side.
    let about = vec3f(dir.y, (own - 0.5) * 1.4, -dir.x);
    let axis = normalize(vec3f(dot(a, about), dot(vec3f(inst.row0.y, inst.row1.y, inst.row2.y), about),
        dot(vec3f(inst.row0.z, inst.row1.z, inst.row2.z), about)));
    let c = cos(turn);
    let s = sin(turn);
    let p = o.pos - piece.xyz;
    let n = o.normal;
    return Morphed(piece.xyz + p * c + cross(axis, p) * s + axis * dot(axis, p) * (1.0 - c),
        n * c + cross(axis, n) * s + axis * dot(axis, n) * (1.0 - c));
}

// Blend shapes, in bind space before skinning: pos += Σ wᵢ·ΔPOSITIONᵢ (and the same for normals
// when the model has normal deltas). `h` indexes the header in `joints`:
//   [0] = (first joint, delta base, first vertex, vertex count), [1].xy = (targets, stride),
// followed by the weights, 16 per matrix. With [1].z above 0 it is a plant whose branches swing that much, and the
// deltas are what each vertex turns about (`swung`). `vid` is the model-wide vertex index.
fn apply_morphs(inst: Instance, h: u32, vid: u32, pos: vec3f, normal: vec3f) -> Morphed {
    var o = Morphed(pos, normal);
    let base = u32(joints[h][0].y);
    let first = u32(joints[h][0].z);
    let count = u32(joints[h][0].w);
    let targets = u32(joints[h][1].x);
    let stride = u32(joints[h][1].y);
    if (vid < first || vid >= first + count) {
        return o;
    }
    let v = vid - first;
    if (joints[h][1].z > 0.0) {
        return swung(inst, joints[h][1].z, morph_deltas[base + v * 2u], morph_deltas[base + v * 2u + 1u], o);
    }
    for (var t = 0u; t < targets; t++) {
        let w = joints[h + 1u + t / 16u][(t / 4u) % 4u][t % 4u];
        if (w != 0.0) {
            let i = base + (t * count + v) * stride;
            o.pos += morph_deltas[i].xyz * w;
            if (stride > 1u) {
                o.normal += morph_deltas[i + 1u].xyz * w;
            }
        }
    }
    return o;
}
