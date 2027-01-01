// Which blocks are solid, from their surfaces (after live_common.wgsl).

@group(1) @binding(0) var<uniform> live: Live;
@group(1) @binding(1) var<storage, read> faces: array<u32>;
@group(1) @binding(2) var<storage, read_write> solid: array<u32>;

@compute @workgroup_size(4, 4, 4)
fn cs_solid(@builtin(global_invocation_id) id: vec3u) {
    let n = live.blocks.xyz / vec3u(4u, 4u, 2u);
    if (any(id >= n)) {
        return;
    }
    let all = live.blocks.x * live.blocks.y * live.blocks.z;
    var word = 0u;
    for (var k = 0u; k < 32u; k++) {
        let b = id * vec3u(4u, 4u, 2u) + vec3u(k & 3u, (k >> 2u) & 3u, k >> 4u);
        let at = b.x + live.blocks.x * (b.y + live.blocks.y * b.z);
        if ((faces[at * 2u] | faces[(at + all) * 2u]) != 0u) {
            word |= 1u << k;
        }
    }
    solid[id.x + n.x * (id.y + n.y * id.z)] = word;
}
