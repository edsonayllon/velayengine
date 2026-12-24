// What the passes of fog.rs share: the grid of cells the air before the camera is divided into. It is
// evenly spaced over the picture and, away from the eye, finer near it.

const FOG_DEEP = 64u;
// How much finer: the first cell is about a twentieth as deep as the last. (`fog_before` in scene.wgsl
// counts on it.)
const FOG_BEND = 3.0;
const FOG_VOLUMES = 16u;

struct FogVolume {
    // Rows of the matrix from the world into its box, whose sides are then at -1 and 1.
    into: array<vec4f, 3>,
    color: vec4f, // w its density
    glow: vec4f,  // w how much of it is edge, below 0 for a round one
}

struct Fog {
    inv: mat4x4f, // from the picture back to the world
    eye: vec4f,   // w how many volumes there are
    fwd: vec4f,   // w how far it reaches
    color: vec4f, // w the density
    shape: vec4f, // x base, y falloff, z onward, w ambient
    light: vec4f, // x sun, y lamps, z patches, w breadth
    drift: vec4f, // xy how far the patches have drifted, z how far they have changed
    volumes: array<FogVolume, FOG_VOLUMES>,
}

@group(1) @binding(0) var<uniform> fog: Fog;

// From the eye through a point of the picture, as long as it is to go one metre ahead.
fn fog_ray(uv: vec2f) -> vec3f {
    let p = fog.inv * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
    let way = p.xyz / p.w - fog.eye.xyz;
    return way / max(dot(way, fog.fwd.xyz), 1e-6);
}

// How far ahead a share of the grid's depth is, and back.
fn fog_ahead(share: f32) -> f32 {
    return fog.fwd.w * (exp(FOG_BEND * share) - 1.0) / (exp(FOG_BEND) - 1.0);
}
fn fog_share(ahead: f32) -> f32 {
    return log(1.0 + max(ahead, 0.0) / fog.fwd.w * (exp(FOG_BEND) - 1.0)) / FOG_BEND;
}
