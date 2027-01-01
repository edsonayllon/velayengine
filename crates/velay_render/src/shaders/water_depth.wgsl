// The water's surface laid into another depth image (water.rs).

@group(0) @binding(0) var water_depth: texture_depth_2d; // 1 where there is none

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

// As it is: over the scene's depth, for all that is drawn after.
@fragment
fn fs_level(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 {
    return textureLoad(water_depth, vec2i(at.xy), 0);
}

// With everything else as near as can be, so that only what stands before water passes.
@fragment
fn fs_only(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 {
    let z = textureLoad(water_depth, vec2i(at.xy), 0);
    return select(0.0, z, z < 1.0);
}
