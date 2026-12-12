//! Renderer scale benchmark: N lit, shadowed cubes rendered offscreen at 1920x1080.
//!
//! `cargo run -p velay_render --release --example render_bench [counts...]`
//!
//! Every cube is inside the camera's view (worst case for culling). Reported per count:
//! - `cpu`: time inside `Renderer::render` (gather, cull, upload, encode, submit);
//! - `frame`: throughput with the CPU and GPU overlapped (frames submitted back to back);
//! - `latency`: one frame start to GPU finish, with nothing overlapped.
//!
//! Then a 1M-splat cloud with the camera orbiting, so every frame re-sorts.

use glam::{Quat, Vec3};
use std::time::Instant;
use velay_core::{Camera, Environment, Light, Material, MeshRenderer, Primitive, Splat, Transform, World};
use velay_render::{Gpu, Renderer, View, wgpu};

fn world(n: usize) -> (World, View) {
    let mut w = World::new();
    let side = (n as f32).sqrt().ceil() as usize;
    let spacing = 1.6;
    let half = side as f32 * spacing * 0.5;
    for i in 0..n {
        let (x, z) = ((i % side) as f32 * spacing - half, (i / side) as f32 * spacing - half);
        let e = w.spawn();
        let h = 0.5 + ((i * 7919) % 13) as f32 * 0.1;
        w.insert(
            e,
            Transform::from_xyz(x, h * 0.5, z)
                .with_scale(Vec3::new(1.0, h, 1.0))
                .with_rotation(Quat::from_rotation_y(i as f32 * 0.37)),
        );
        let t = (i % 17) as f32 / 17.0;
        w.insert(
            e,
            MeshRenderer::new(
                Primitive::Cube { size: [1.0; 3] },
                Material::color(0.4 + 0.5 * t, 0.35, 0.25 + 0.4 * (1.0 - t)),
            ),
        );
    }
    let ground = w.spawn();
    w.insert(
        ground,
        MeshRenderer::new(Primitive::Plane { size: [half * 2.5, half * 2.5] }, Material::color(0.2, 0.18, 0.15)),
    );
    let sun = w.spawn();
    w.insert(sun, Light::default());
    w.insert(sun, Transform::default().with_rotation(Quat::from_euler(glam::EulerRot::YXZ, 0.6, -0.8, 0.0)));
    let env = w.spawn();
    w.insert(env, Environment::default());
    // High three-quarter view that keeps the whole field in frame.
    let eye = Vec3::new(half * 0.9, half * 1.1, half * 1.4);
    let mut view = View::look_at(eye, Vec3::ZERO, 50.0);
    view.far = half * 6.0;
    view.near = 0.5;
    let cam = w.spawn();
    w.insert(cam, Transform { translation: eye, rotation: view.rotation, ..Default::default() });
    w.insert(cam, Camera { far: view.far, near: view.near, ..Default::default() });
    (w, view)
}

fn main() {
    let counts: Vec<usize> = {
        let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
        if args.is_empty() { vec![1_000, 10_000, 100_000] } else { args }
    };
    let gpu = match Gpu::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("no GPU: {e}");
            return;
        }
    };
    let (w, h) = (1920u32, 1080u32);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench target"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = target.create_view(&Default::default());
    let wait = |gpu: &Gpu| {
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
    };
    println!("adapter: {}  ({w}x{h}, MSAA 4x, 4 shadow cascades)", gpu.adapter_name());
    println!(
        "{:>9} {:>9} {:>9} {:>11} {:>7} {:>8}",
        "instances", "cpu ms", "frame ms", "latency ms", "draws", "culled"
    );
    for &n in &counts {
        let (world, view) = world(n);
        let mut r = Renderer::new(&gpu);
        for _ in 0..10 {
            r.render(&gpu, &world, &view, &target, format, w, h);
            wait(&gpu);
        }
        let frames = 60;
        // Latency: each frame waited on.
        let mut cpu = 0.0;
        let t0 = Instant::now();
        for _ in 0..frames {
            let t = Instant::now();
            r.render(&gpu, &world, &view, &target, format, w, h);
            cpu += t.elapsed().as_secs_f64();
            wait(&gpu);
        }
        let latency = t0.elapsed().as_secs_f64() / frames as f64;
        // Throughput: back to back, as a windowed app with a frame in flight runs.
        let t0 = Instant::now();
        for _ in 0..frames {
            r.render(&gpu, &world, &view, &target, format, w, h);
        }
        wait(&gpu);
        let frame = t0.elapsed().as_secs_f64() / frames as f64;
        println!(
            "{:>9} {:>9.2} {:>9.2} {:>11.2} {:>7} {:>8}",
            n,
            cpu / frames as f64 * 1e3,
            frame * 1e3,
            latency * 1e3,
            r.stats.draw_calls,
            r.stats.culled
        );
    }

    // ----- splats -----
    let n = 1_000_000usize;
    let dir = std::env::temp_dir().join("velay_bench");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cloud.ply");
    write_cloud(&path, n);
    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, Splat { asset: path.to_string_lossy().into_owned(), ..Default::default() });
    world.insert(e, Transform::default());
    let env = world.spawn();
    world.insert(env, Environment::default());
    let mut r = Renderer::new(&gpu);
    let orbit = |i: usize| {
        let a = i as f32 * 0.02;
        View::look_at(Vec3::new(a.sin() * 9.0, 2.0, a.cos() * 9.0), Vec3::ZERO, 50.0)
    };
    for i in 0..5 {
        r.render(&gpu, &world, &orbit(i), &target, format, w, h);
        wait(&gpu);
    }
    let frames = 30;
    let mut cpu = 0.0;
    let t0 = Instant::now();
    for i in 0..frames {
        let t = Instant::now();
        r.render(&gpu, &world, &orbit(i + 5), &target, format, w, h);
        cpu += t.elapsed().as_secs_f64();
    }
    wait(&gpu);
    let frame = t0.elapsed().as_secs_f64() / frames as f64;
    println!();
    println!("{:>9} {:>9} {:>9}   (orbiting camera: every frame re-sorts)", "splats", "cpu ms", "frame ms");
    println!("{:>9} {:>9.2} {:>9.2}", r.stats.splats, cpu / frames as f64 * 1e3, frame * 1e3);
}

/// A random 1M-splat ball as a 3DGS `.ply`.
fn write_cloud(path: &std::path::Path, n: usize) {
    let mut bytes = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {n}\n{}end_header\n",
        [
            "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1",
            "rot_2", "rot_3"
        ]
        .iter()
        .map(|p| format!("property float {p}\n"))
        .collect::<String>()
    )
    .into_bytes();
    let mut seed = 7u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32
    };
    for _ in 0..n {
        let p = Vec3::new(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5) * 8.0;
        let v = [p.x, p.y, p.z, rnd() - 0.5, rnd() - 0.5, rnd() - 0.5, 1.0, -4.0, -4.0, -4.5, 1.0, 0.0, 0.0, 0.0];
        bytes.extend_from_slice(bytemuck::cast_slice(&v));
    }
    std::fs::write(path, bytes).unwrap();
}
