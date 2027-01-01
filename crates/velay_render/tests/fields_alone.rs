//! Distance fields on a card that traces no rays (`FieldUse::WithoutRays`), frame after frame. Alone in its file, since
//! it takes the rays away from every device this process asks for.

mod common;

use common::*;
use serde_json::json;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

#[test]
fn a_card_without_rays_finds_soft_shadows_as_the_game_runs() {
    // SAFETY: the only test of its process, and nothing else runs yet.
    unsafe { std::env::set_var("VELAY_RAY_TRACING", "0") };
    let Some(g) = gpu() else { return };
    assert!(!g.ray_tracing());
    let mut r = Renderer::new(&g);
    let world = |fields: &str| {
        let ops: Vec<Op> = serde_json::from_value(json!([
            {"op": "spawn", "components": {"Environment": {"ray_tracing": {"shadows": true, "ao": 0.7, "sun_size_deg": 4, "fields": fields}}}},
            {"op": "spawn", "components": {"Transform": {"rotation": [-50, 60, 0]}, "Light": {"intensity": 3}}},
            {"op": "spawn", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}}}},
            {"op": "spawn", "components": {"Transform": {"translation": [0, 1, 0]}, "MeshRenderer": {"mesh": {"shape": "torus"}}}},
            {"op": "spawn", "components": {"Transform": {"translation": [2, 0.5, 0]}, "MeshRenderer": {}}}
        ]))
        .unwrap();
        let mut w = World::new();
        apply_batch(&mut w, &ops).unwrap();
        w
    };
    let view = View::look_at(glam::Vec3::new(0.0, 4.0, 7.0), glam::Vec3::ZERO, 40.0);
    let (w, plain) = (world("without_rays"), world("never"));
    // In a window the ring's distances come when they are ready, and the shadow maps serve until then.
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = g
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 320, height: 200, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    r.render(&g, &w, &view, &target, format, 320, 200);
    let first = r.stats.field_instances;
    assert!((2..=3).contains(&first), "a plane and a cube need no working out: {first}");
    for _ in 0..500 {
        if r.stats.field_instances == 3 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        r.render(&g, &w, &view, &target, format, 320, 200);
    }
    assert_eq!(r.stats.field_instances, 3);
    let soft = r.capture(&g, &w, &view, 320, 200).unwrap();
    let hard = r.capture(&g, &plain, &view, 320, 200).unwrap();
    assert_eq!(r.stats.field_instances, 0);
    for (name, img) in [("fields_alone", &soft), ("fields_alone_maps", &hard)] {
        img.save(out_dir().join(format!("{name}.png"))).unwrap();
    }
    // The shadow is there, in the same place and softer.
    let mean = |i: &image::RgbaImage| i.pixels().map(|p| p.0[1] as f64).sum::<f64>() / 64000.0;
    assert!((mean(&soft) - mean(&hard)).abs() < 6.0, "{} {}", mean(&soft), mean(&hard));
    let darkest = |i: &image::RgbaImage| i.pixels().map(|p| p.0[1]).min().unwrap();
    assert!(darkest(&soft) < 130, "{}", darkest(&soft));
    assert_ne!(soft, hard);
}
