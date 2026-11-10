// Depth-only shadow casters, one cascade per pass (the cascade matrix comes in at a dynamic offset).

struct Cascade {
    view_proj: mat4x4f,
}

@group(0) @binding(0) var<uniform> cascade: Cascade;

@vertex
fn vs_shadow(v: VsIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
    let inst = instances[draw_indices[ii]];
    var pos = v.pos;
    if (inst.params.z < 0.0) {
        pos = apply_morphs(u32(-inst.params.z), vid, pos, v.normal).pos;
    }
    return cascade.view_proj * vec4f(model_point(inst, pos), 1.0);
}

@vertex
fn vs_shadow_skinned(v: VsIn, s: SkinIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32)
    -> @builtin(position) vec4f {
    let inst = instances[draw_indices[ii]];
    var pos = v.pos;
    var base = u32(inst.params.z);
    if (inst.params.z < 0.0) {
        let h = u32(-inst.params.z);
        base = u32(joints[h][0].x);
        pos = apply_morphs(h, vid, pos, v.normal).pos;
    }
    let p = (skin_matrix(s, base) * vec4f(pos, 1.0)).xyz;
    return cascade.view_proj * vec4f(model_point(inst, p), 1.0);
}
