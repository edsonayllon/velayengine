// Depth-only shadow casters, one cascade per pass (the cascade matrix comes in at a dynamic offset).

struct Cascade {
    view_proj: mat4x4f,
}

@group(0) @binding(0) var<uniform> cascade: Cascade;

// Where a surface below full opacity (Material::opacity) is sent: it is stippled where it is
// drawn, so it has no one depth to give a shadow map or the trace pass, and is left out of both. So is
// a mesh that is more than half gone with distance (`hardly_there`).
const OUT_OF_VIEW: vec4f = vec4f(2.0, 2.0, 2.0, 1.0);

@vertex
fn vs_shadow(v: VsIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
    let inst = instances[draw_indices[ii]];
    if (hardly_there(inst.veins_shape.y)) {
        return OUT_OF_VIEW;
    }
    var pos = v.pos;
    if (inst.params.z < 0.0) {
        pos = apply_morphs(inst, u32(-inst.params.z), vid, pos, v.normal).pos;
    }
    return cascade.view_proj * vec4f(model_point(inst, pos), 1.0);
}

@vertex
fn vs_shadow_skinned(v: VsIn, s: SkinIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32)
    -> @builtin(position) vec4f {
    let inst = instances[draw_indices[ii]];
    if (hardly_there(inst.veins_shape.y)) {
        return OUT_OF_VIEW;
    }
    var pos = v.pos;
    var base = u32(inst.params.z);
    if (inst.params.z < 0.0) {
        let h = u32(-inst.params.z);
        base = u32(joints[h][0].x);
        pos = apply_morphs(inst, h, vid, pos, v.normal).pos;
    }
    let p = (skin_matrix(s, base) * vec4f(pos, 1.0)).xyz;
    return cascade.view_proj * vec4f(model_point(inst, p), 1.0);
}
