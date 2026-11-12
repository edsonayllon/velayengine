// Shared by the scene and shadow shaders: per-instance data, the per-pass draw list and skinning.
//
// Each pass draws `draw_indices[instance_index]`, so one instance buffer serves the camera and
// every shadow cascade, each with its own culled list.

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
    // x the veins' spacing in metres, y how much of the surface is left out (1 - Material::opacity)
    veins_shape: vec4f,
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
}

struct SkinIn {
    @location(3) joints: vec4u,
    @location(4) weights: vec4f,
}

fn model_point(inst: Instance, p: vec3f) -> vec3f {
    let h = vec4f(p, 1.0);
    return vec3f(dot(inst.row0, h), dot(inst.row1, h), dot(inst.row2, h));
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

// Blend shapes, in bind space before skinning: pos += Σ wᵢ·ΔPOSITIONᵢ (and the same for normals
// when the model has normal deltas). `h` indexes the header in `joints`:
//   [0] = (first joint, delta base, first vertex, vertex count), [1].xy = (targets, stride),
// followed by the weights, 16 per matrix. `vid` is the model-wide vertex index.
fn apply_morphs(h: u32, vid: u32, pos: vec3f, normal: vec3f) -> Morphed {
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
