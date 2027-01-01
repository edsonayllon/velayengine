// Writes the book of what rays meet (hits.rs): a model's vertices, four words each, and its indices; and small
// copies of its pictures.

struct Job {
    count: u32,
    to: u32,
}

@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<storage, read_write> book: array<u32>;
@group(0) @binding(2) var<uniform> job: Job;

// A device takes only so many groups one way: the rest are in further rows.
fn id_of(at: vec3u) -> u32 {
    return at.x + at.y * 65535u * 64u;
}

// A direction in two numbers from -1 to 1, by an octahedron laid flat.
fn flat_way(n: vec3f) -> vec2f {
    let p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-9);
    return select(p, (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0)), n.z < 0.0);
}

// (`Vertex` in resources.rs: its place, 3 words; its normal, 3; texture coordinates, 2; tangent, 4; colour, 1.)
@compute @workgroup_size(64)
fn cs_vertices(@builtin(global_invocation_id) at: vec3u) {
    let i = id_of(at);
    if (i >= job.count) {
        return;
    }
    let v = i * 13u;
    let to = job.to + i * 4u;
    book[to] = pack2x16snorm(flat_way(bitcast<vec3f>(vec3u(words[v + 3u], words[v + 4u], words[v + 5u]))));
    book[to + 1u] = words[v + 6u];
    book[to + 2u] = words[v + 7u];
    book[to + 3u] = words[v + 12u];
}

@compute @workgroup_size(64)
fn cs_indices(@builtin(global_invocation_id) at: vec3u) {
    let i = id_of(at);
    if (i < job.count) {
        book[job.to + i] = words[i];
    }
}

@group(0) @binding(3) var whole: texture_2d<f32>;
@group(0) @binding(4) var whole_sampler: sampler;

struct Shrink {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_shrink(@builtin(vertex_index) i: u32) -> Shrink {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return Shrink(vec4f(p * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), p);
}

// (A pixel of the copy takes the picture's own level that is about as fine.)
@fragment
fn fs_shrink(i: Shrink) -> @location(0) vec4f {
    return vec4f(textureSample(whole, whole_sampler, i.uv).rgb, 1.0);
}
