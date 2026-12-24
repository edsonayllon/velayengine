// The ID pass: which entity covers each pixel, and where (Renderer::capture_ids). It draws the
// camera pass's own draw list with the same vertex paths (morphs, skinning) and the same alpha
// cutoff as the lit pass, so a pixel picks what the lit image shows there.
// (Prefixed with common.wgsl at build time, and with `enable primitive_index;` when the device
// supports it: then `/*PRIM_ARG*/` and `/*PRIM*/` below are filled in.)

struct IdFrame {
    view_proj: mat4x4f,
    camera_pos: vec4f,
    // xyz camera forward: w of the position target is the view depth along it.
    camera_fwd: vec4f,
}

@group(0) @binding(0) var<uniform> id_frame: IdFrame;
// The instance buffer again, as words. The entity id sits in `figure.w` as raw bits; reading it
// as a u32 keeps every bit (a small id is a subnormal float, which a float path may flush).
@group(0) @binding(9) var<storage, read> instance_words: array<u32>;
// Words per instance and the word holding the entity id (`InstanceData` in renderer.rs).
const INSTANCE_WORDS: u32 = 40u;
const ID_WORD: u32 = 27u;
@group(1) @binding(0) var base_tex: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;

struct IdVsOut {
    @builtin(position) clip: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) uv: vec2f,
    @location(2) @interpolate(flat) inst: u32,
}

fn id_out(idx: u32, wp: vec3f, uv: vec2f) -> IdVsOut {
    var o: IdVsOut;
    o.clip = id_frame.view_proj * vec4f(wp, 1.0);
    o.world_pos = wp;
    o.uv = uv;
    o.inst = idx;
    return o;
}

@vertex
fn vs_id(v: VsIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> IdVsOut {
    let idx = draw_indices[ii];
    let inst = instances[idx];
    var pos = v.pos;
    if (inst.params.z < 0.0) {
        pos = apply_morphs(u32(-inst.params.z), vid, v.pos, v.normal).pos;
    }
    return id_out(idx, model_point(inst, pos), v.uv);
}

@vertex
fn vs_id_skinned(v: VsIn, s: SkinIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> IdVsOut {
    let idx = draw_indices[ii];
    let inst = instances[idx];
    var pos = v.pos;
    var base = u32(inst.params.z);
    if (inst.params.z < 0.0) {
        let h = u32(-inst.params.z);
        base = u32(joints[h][0].x);
        pos = apply_morphs(h, vid, pos, v.normal).pos;
    }
    let p = (skin_matrix(s, base) * vec4f(pos, 1.0)).xyz;
    return id_out(idx, model_point(inst, p), v.uv);
}

struct IdOut {
    // x entity id (low 32 bits), y triangle index within the part (0 without primitive_index)
    @location(0) id: vec2u,
    // xyz world position of the hit, w view depth
    @location(1) pos: vec4f,
}

@fragment
fn fs_id(i: IdVsOut /*PRIM_ARG*/) -> IdOut {
    // Same test as fs_main: a cut-out texel (a leaf card's empty corner) picks what is behind it.
    let tex = textureSample(base_tex, base_sampler, i.uv);
    let inst = instances[i.inst];
    // (And of two meshes that melt into each other with distance, the one there is more of.)
    if (inst.base_color.a * tex.a < inst.params.w || (inst.veins_shape.y >= 2.0 && hardly_there(inst.veins_shape.y))) {
        discard;
    }
    var o: IdOut;
    o.id = vec2u(instance_words[i.inst * INSTANCE_WORDS + ID_WORD], /*PRIM*/0u);
    o.pos = vec4f(i.world_pos, dot(i.world_pos - id_frame.camera_pos.xyz, id_frame.camera_fwd.xyz));
    return o;
}
