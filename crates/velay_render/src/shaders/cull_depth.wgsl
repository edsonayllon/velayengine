// The nearest things' depth, halved again and again, each texel keeping the farthest of its four: what
// cull.wgsl asks whether something can be seen past.

@group(0) @binding(0) var whole: texture_depth_multisampled_2d;
@group(0) @binding(1) var finer: texture_2d<f32>;
@group(0) @binding(2) var coarser: texture_storage_2d<r32float, write>;

// The first level is the greatest power of two each way that fits, so that each later texel covers four
// whole ones: here one covers two or three pixels each way.
@compute @workgroup_size(8, 8)
fn cs_first(@builtin(global_invocation_id) id: vec3u) {
    let to = textureDimensions(coarser);
    if (any(id.xy >= to)) {
        return;
    }
    let pixels = textureDimensions(whole);
    let a = id.xy * pixels / to;
    let b = min(((id.xy + 1u) * pixels + to - 1u) / to, pixels);
    var far = 0.0;
    for (var y = a.y; y < b.y; y++) {
        for (var x = a.x; x < b.x; x++) {
            // (Every sample: something may show through a crack that misses the pixel's middle.)
            for (var s = 0; s < SAMPLES; s++) {
                far = max(far, textureLoad(whole, vec2u(x, y), s));
            }
        }
    }
    textureStore(coarser, id.xy, vec4f(far));
}

@compute @workgroup_size(8, 8)
fn cs_halve(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= textureDimensions(coarser))) {
        return;
    }
    let most = textureDimensions(finer) - 1u;
    let a = id.xy * 2u;
    let far = max(
        max(textureLoad(finer, min(a, most), 0).r, textureLoad(finer, min(a + vec2u(1u, 0u), most), 0).r),
        max(textureLoad(finer, min(a + vec2u(0u, 1u), most), 0).r, textureLoad(finer, min(a + 1u, most), 0).r),
    );
    textureStore(coarser, id.xy, vec4f(far));
}
