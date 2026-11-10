//! Planar reflection: a `Reflection` plane mirrors what stands above it.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A dark pool with a red pillar and a gold ball standing behind it, under a warm sky.
fn pool(reflection: Option<Value>) -> World {
    let mut water = json!({"Transform": {"translation": [0, 0.02, 0]}, "MeshRenderer": {
        "mesh": {"shape": "plane", "size": [6, 6]}, "material": {"base_color": [0.03, 0.04, 0.05, 1], "roughness": 0.2}}});
    if let Some(r) = reflection {
        water["Reflection"] = r;
    }
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {
            "sky_zenith": [0.2, 0.3, 0.45], "sky_horizon": [0.8, 0.6, 0.35], "ground": [0.1, 0.08, 0.06], "ambient_intensity": 0.6}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0, "color": [1.0, 0.9, 0.75]}, "Transform": {"rotation": [-40, 150, 0]}}},
        {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}, "material": {"base_color": [0.25, 0.2, 0.12, 1]}}}},
        {"op": "spawn", "name": "water", "components": water},
        {"op": "spawn", "name": "pillar", "components": {"Transform": {"translation": [-0.8, 1.2, -3.6]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.6, 2.4, 0.6]}, "material": {"base_color": [0.8, 0.1, 0.08, 1]}}}},
        {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [1.0, 0.9, -3.4]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}, "material": {"base_color": [0.9, 0.7, 0.2, 1], "metallic": 1, "roughness": 0.3}}}},
    ]))
    .unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn mean(img: &image::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let mut acc = [0.0f32; 3];
    let mut n = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y).0;
            for c in 0..3 {
                acc[c] += p[c] as f32;
            }
            n += 1.0;
        }
    }
    acc.map(|v| v / n)
}

#[test]
fn reflection_mirrors_the_scene_above_the_plane() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let view = View::look_at(Vec3::new(0.0, 1.6, 4.5), Vec3::new(0.0, 0.3, -1.5), 50.0);
    let dark = r.capture(&gpu, &pool(None), &view, 640, 400).unwrap();
    let mirror = r.capture(&gpu, &pool(Some(json!({"ripple": 0.2}))), &view, 640, 400).unwrap();
    assert!(r.stats.mirror_draw_calls > 0, "{:?}", r.stats);
    let still = r.capture(&gpu, &pool(Some(json!({"ripple": 0.0, "strength": 1.0}))), &view, 640, 400).unwrap();
    dark.save(out_dir().join("reflection_off.png")).unwrap();
    mirror.save(out_dir().join("reflection_on.png")).unwrap();
    still.save(out_dir().join("reflection_still.png")).unwrap();
    eprintln!("wrote {}", out_dir().join("reflection_on.png").display());

    // The pillar's reflection: red under the pillar, on the water near the far edge.
    let find_red = |img: &image::RgbaImage| {
        img.enumerate_pixels()
            .filter(|(_, y, p)| *y > 230 && p.0[0] as f32 > p.0[2] as f32 * 2.0 && p.0[0] > 70)
            .count()
    };
    let (off, on) = (find_red(&dark), find_red(&mirror));
    assert!(on > off + 200, "red reflection pixels: {off} without, {on} with");
    // The water is brighter where it mirrors the sky than the bare dark surface.
    let (a, b) = (mean(&dark, 280, 330, 360, 380), mean(&mirror, 280, 330, 360, 380));
    assert!(b.iter().sum::<f32>() > a.iter().sum::<f32>() + 30.0, "water {a:?} -> {b:?}");
    // Looking up from under the surface: no reflection pass.
    let below = View::look_at(Vec3::new(0.0, -1.0, 4.5), Vec3::new(0.0, 0.5, -1.5), 50.0);
    r.capture(&gpu, &pool(Some(json!({}))), &below, 320, 200).unwrap();
    assert_eq!(r.stats.mirror_draw_calls, 0);
}
