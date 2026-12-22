//! How long a first picture waits for its shaders, on a device that has never compiled them (a
//! game's first launch) and on one that has (every launch after).
//!
//! `cargo run -p velay_render --release --example cold_start [runs]`
//!
//! Reported per run: `new`, the renderer itself; `mesh`, the scene shader's variants, inside the
//! first frame; `first`, that frame whole. Only the scene shader is made new for a cold run: the
//! small ones (UI, shadows, post) are as the system has them, so a real first launch takes longer.

use glam::Vec3;
use std::time::Instant;
use velay_core::{Light, Material, MeshRenderer, Primitive, Transform, World};
use velay_render::{Gpu, Renderer, View};

fn main() {
    let runs: u32 = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(5);
    let gpu = Gpu::headless().expect("a GPU");
    let mut w = World::new();
    let sun = w.spawn();
    w.insert(sun, Light::default());
    w.insert(sun, Transform::default().with_rotation(glam::Quat::from_rotation_x(-0.8)));
    let cube = w.spawn();
    w.insert(cube, Transform::default());
    w.insert(cube, MeshRenderer::new(Primitive::Cube { size: [1.0; 3] }, Material::color(0.8, 0.8, 0.8)));
    let view = View::look_at(Vec3::new(1.0, 2.0, 4.0), Vec3::ZERO, 50.0);
    let ms = |t: Instant| t.elapsed().as_secs_f32() * 1000.0;
    // A salt this machine is unlikely to have compiled: the last runs' are in its cache.
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as u32;
    println!("{}", gpu.adapter.get_info().name);
    for (name, cold) in [("cold", true), ("warm", false)] {
        let mut mesh = Vec::new();
        for i in 0..runs {
            let t = Instant::now();
            let mut r =
                if cold { Renderer::new_uncompiled(&gpu, seed.wrapping_mul(31) + i) } else { Renderer::new(&gpu) };
            let new = ms(t);
            let t = Instant::now();
            r.capture(&gpu, &w, &view, 1206, 2622).expect("a picture");
            println!(
                "{name}: new {new:.0} ms, first {:.0} ms, of it mesh {:.0} ms ({} made)",
                ms(t),
                r.stats.pipelines_ms,
                r.stats.pipelines_built
            );
            mesh.push(r.stats.pipelines_ms);
        }
        mesh.sort_by(f32::total_cmp);
        println!("{name}: mesh median {:.0} ms", mesh[mesh.len() / 2]);
    }
}
