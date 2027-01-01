// The scene drawn into its blocks, once along each axis: every surface is written in the pass that sees it
// most squarely. (After common.wgsl and live_common.wgsl.)

// Whether the vertices' colours count.
override tinted: bool = false;

struct Fill {
    live: Live,
    axis: vec4u,
}

@group(0) @binding(0) var<uniform> fill: Fill;
@group(0) @binding(9) var<storage, read_write> faces: array<atomic<u32>>;
@group(1) @binding(0) var base_tex: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;

struct FillOut {
    @builtin(position) clip: vec4f,
    @location(0) at: vec3f, // in blocks
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) inst: u32,
    @location(4) color: vec3f,
}

fn filled(idx: u32, wp: vec3f, n: vec3f, v: VsIn) -> FillOut {
    var o: FillOut;
    o.at = (wp - fill.live.origin.xyz) / fill.live.origin.w;
    let q = o.at / vec3f(fill.live.blocks.xyz);
    let turned = select(select(q.xyz, q.zxy, fill.axis.x == 1u), q.yzx, fill.axis.x == 0u);
    o.clip = vec4f(turned.xy * 2.0 - 1.0, turned.z, 1.0);
    o.normal = n;
    o.uv = v.uv;
    o.color = v.color.rgb * v.color.rgb;
    o.inst = idx;
    return o;
}

@vertex
fn vs_fill(v: VsIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> FillOut {
    let idx = draw_indices[ii];
    let inst = instances[idx];
    if (inst.params.z < 0.0) {
        let m = apply_morphs(inst, u32(-inst.params.z), vid, v.pos, v.normal);
        return filled(idx, model_point(inst, m.pos), model_normal(inst, m.normal), v);
    }
    return filled(idx, model_point(inst, v.pos), model_normal(inst, v.normal), v);
}

@vertex
fn vs_fill_skinned(v: VsIn, s: SkinIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> FillOut {
    let idx = draw_indices[ii];
    let inst = instances[idx];
    var pos = v.pos;
    var normal = v.normal;
    var base = u32(inst.params.z);
    if (inst.params.z < 0.0) {
        let h = u32(-inst.params.z);
        base = u32(joints[h][0].x);
        let m = apply_morphs(inst, h, vid, pos, normal);
        pos = m.pos;
        normal = m.normal;
    }
    let sm = skin_matrix(s, base);
    return filled(idx, model_point(inst, (sm * vec4f(pos, 1.0)).xyz), model_normal(inst, (sm * vec4f(normal, 0.0)).xyz), v);
}

@fragment
fn fs_fill(i: FillOut) {
    let across = cross(dpdx(i.at), dpdy(i.at));
    let tex = textureSample(base_tex, base_sampler, i.uv);
    let glow_tex = textureSample(emissive_tex, base_sampler, i.uv).rgb;
    let inst = instances[i.inst];
    let square = abs(across);
    let axis = fill.axis.x;
    // Along the axis it faces most; or either, where that is a close thing, for each would leave it to the other.
    let aside = square[axis] < max(square.x, max(square.y, square.z)) * 0.97;
    if (aside || inst.base_color.a * tex.a < inst.params.w || hardly_there(inst.veins_shape.y)) {
        discard;
    }
    // The triangle's own plane says where the solid is, its vertices which side is the outside.
    var flat_n = across / max(length(across), 1e-12);
    if (dot(flat_n, i.normal) < 0.0) {
        flat_n = -flat_n;
    }
    // (A surface that lies between two blocks fills the one behind it.)
    let b = vec3i(floor(i.at - flat_n * 0.02));
    if (any(b < vec3i(0)) || any(b >= vec3i(fill.live.blocks.xyz))) {
        discard;
    }
    let n = vec3u(b);
    var at = n.x + fill.live.blocks.x * (n.y + fill.live.blocks.y * n.z);
    if (flat_n[axis] < 0.0) {
        at += fill.live.blocks.x * fill.live.blocks.y * fill.live.blocks.z;
    }
    let color = inst.base_color.rgb * tex.rgb * select(vec3f(1.0), i.color, tinted);
    var glow = inst.emissive_metallic.rgb * glow_tex;
    if (u32(inst.params.y) % 4u == 1u) {
        glow += color;
        atomicMax(&faces[at * 2u], face_pack(vec3f(0.0), flat_n));
    } else {
        atomicMax(&faces[at * 2u], face_pack(color, flat_n));
    }
    atomicMax(&faces[at * 2u + 1u], glow_pack(glow));
}
