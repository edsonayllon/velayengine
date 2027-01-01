//! Finely made models drawn by clusters (`Environment::fine_models`): the same picture from a part of the triangles,
//! and the same again when what is hidden is left out.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A strip of rough ground 4 m wide that goes 60 m away from the eye, with a ridge across it, of `2 * 120 * 900`
/// triangles.
fn ground_glb() -> Vec<u8> {
    let (nx, nz) = (120u32, 900u32);
    let height = |x: f32, z: f32| {
        let ridge = 1.6 * (-(z + 9.0) * (z + 9.0) * 0.5).exp();
        ridge + 0.05 * (x * 5.0).sin() * (z * 4.0).cos() + 0.012 * (x * 31.0 + z * 7.0).sin() * (z * 27.0).sin()
    };
    let (mut pos, mut nor, mut idx) = (vec![], vec![], vec![]);
    for k in 0..=nz {
        for i in 0..=nx {
            let (x, z) = (i as f32 / nx as f32 * 4.0 - 2.0, -(k as f32) / nz as f32 * 60.0);
            let e = 1e-2;
            let slope = Vec3::new(height(x - e, z) - height(x + e, z), 2.0 * e, height(x, z - e) - height(x, z + e));
            pos.extend([x, height(x, z), z]);
            nor.extend(slope.normalize().to_array());
        }
    }
    let w = nx + 1;
    for k in 0..nz {
        for i in 0..nx {
            let a = k * w + i;
            idx.extend([a, a + 1, a + w, a + 1, a + w + 1, a + w]);
        }
    }
    let mut g = Glb::default();
    let (p, nr, ix) = (g.f32s(&pos, "VEC3", 3, true), g.f32s(&nor, "VEC3", 3, false), g.u32s(&idx));
    g.finish(json!({
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.6, 0.5, 0.4, 1.0], "metallicFactor": 0.0}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": p, "NORMAL": nr}, "indices": ix, "material": 0}]}]
    }))
}

fn world(env: Value) -> World {
    let mut w = World::new();
    let ops = json!([
        {"op": "spawn", "name": "env", "components": {"Environment": env}},
        {"op": "spawn", "name": "sun", "components": {
            "Light": {"intensity": 3.0}, "Transform": {"rotation": [-25, 60, 0]}}},
        {"op": "spawn", "name": "cliff", "components": {"MeshRenderer": {"mesh": {"asset": "ground.glb"}}}},
        {"op": "spawn", "name": "beside", "components": {
            "Transform": {"translation": [4.2, 0.1, 0], "rotation": [0, 0, 4]},
            "MeshRenderer": {"mesh": {"asset": "ground.glb"}}}},
    ]);
    apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(ops).unwrap()).unwrap();
    w
}

fn renderer(gpu: &velay_render::Gpu) -> Renderer {
    let dir = out_dir().join("fine_project");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ground.glb"), ground_glb()).unwrap();
    let mut r = Renderer::new(gpu);
    r.set_asset_root(dir);
    r
}

/// The mean difference, and the share of pixels that are more than 24 apart.
fn apart(a: &image::RgbaImage, b: &image::RgbaImage) -> (f32, f32) {
    let of =
        |(a, b): (&image::Rgba<u8>, &image::Rgba<u8>)| (0..3).map(|c| a.0[c].abs_diff(b.0[c]) as u32).max().unwrap();
    let all: Vec<u32> = a.pixels().zip(b.pixels()).map(of).collect();
    let n = all.len() as f32;
    (all.iter().sum::<u32>() as f32 / n, all.iter().filter(|d| **d > 24).count() as f32 / n)
}

#[test]
fn a_fine_model_looks_the_same_from_a_part_of_its_triangles() {
    let Some(gpu) = gpu() else { return };
    let mut r = renderer(&gpu);
    let view = View::look_at(Vec3::new(0.6, 1.9, 0.5), Vec3::new(1.2, 0.0, -6.0), 55.0);
    let mut shot = |env: Value, name: &str| {
        let img = r.capture(&gpu, &world(env), &view, 800, 450).unwrap();
        img.save(out_dir().join(format!("fine_{name}.png"))).unwrap();
        (img, r.stats)
    };
    let (full, all) = shot(json!({"lod_pixels": 0}), "full");
    let (plain, levels) = shot(json!({}), "levels");
    let (fine, few) = shot(json!({"fine_models": true}), "clusters");
    let (hid, _) = shot(json!({"fine_models": true, "hide_covered": true}), "hidden");
    let (d, off) = (apart(&full, &fine), apart(&full, &plain));
    eprintln!(
        "{} triangles, {} by levels, {} by clusters; {d:?} apart ({off:?})",
        all.triangles, levels.triangles, few.triangles
    );
    assert_eq!((levels.fine_instances, few.fine_instances), (0, 2));
    assert!(few.triangles * 3 < levels.triangles, "{} of {}", few.triangles, levels.triangles);
    assert!(d.0 < 0.5 && d.1 < 0.004, "{d:?}");
    assert!(fine == hid, "what is hidden has no pixel: {:?}", apart(&fine, &hid));
}

#[test]
fn a_model_is_cut_while_the_frames_go_on() {
    let Some(gpu) = gpu() else { return };
    let mut r = renderer(&gpu);
    let view = View::look_at(Vec3::new(0.0, 1.9, 0.5), Vec3::new(0.0, 0.0, -6.0), 55.0);
    let w = world(json!({"fine_models": true}));
    let size = wgpu::Extent3d { width: 320, height: 180, depth_or_array_layers: 1 };
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let to = target.create_view(&Default::default());
    let mut frame = || {
        r.render(&gpu, &w, &view, &to, target.format(), size.width, size.height);
        r.stats.fine_instances
    };
    assert_eq!(frame(), 0, "the first frame doesn't wait for it");
    let begun = std::time::Instant::now();
    while frame() < 2 {
        assert!(begun.elapsed().as_secs() < 60, "it never came");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

#[test]
fn a_model_that_the_world_shapes_is_drawn_as_it_is_shaped() {
    let Some(gpu) = gpu() else { return };
    let mut r = renderer(&gpu);
    image::RgbaImage::from_pixel(4, 4, image::Rgba([255; 4])).save(out_dir().join("fine_project/white.png")).unwrap();
    let mut w = world(json!({"fine_models": true}));
    let raised = json!([{"op": "set", "entity": "cliff", "component": "Displace",
        "value": {"map": "white.png", "height": 0.6, "level": 0.0, "detail": 100}}]);
    apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(raised).unwrap()).unwrap();
    let view = View::look_at(Vec3::new(0.6, 1.9, 0.5), Vec3::new(1.2, 0.0, -6.0), 55.0);
    r.capture(&gpu, &w, &view, 320, 180).unwrap();
    assert_eq!(r.stats.fine_instances, 1, "only the one beside it is as its file has it");
}
