mod common;

use common::*;
use serde_json::json;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A small "Antediluvian Baroque" still life: one warm key light, dark ground, a glowing ember.
fn still_life(painterly: f32, bloom: f32, vignette: f32) -> World {
    let ops = json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {
            "sky_zenith": [0.05, 0.06, 0.09], "sky_horizon": [0.22, 0.17, 0.13], "ground": [0.04, 0.03, 0.025],
            "ambient_intensity": 0.55, "painterly": painterly, "bloom": bloom, "vignette": vignette, "exposure": 1.1}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 5.0, "color": [1.0, 0.78, 0.52]}, "Transform": {"rotation": [-32, -50, 0]}}},
        {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [30, 30]}, "material": {"base_color": [0.16, 0.12, 0.09, 1], "roughness": 0.9, "texture": "textures/cloth.png"}}}},
        {"op": "spawn", "name": "drape", "components": {"Transform": {"translation": [0, 2, -2.5]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [8, 4, 0.2]}, "material": {"base_color": [0.35, 0.06, 0.05, 1], "roughness": 0.8}}}},
        {"op": "spawn", "name": "urn", "components": {"Transform": {"translation": [-0.9, 0.7, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.7}, "material": {"base_color": [0.85, 0.62, 0.25, 1], "metallic": 1.0, "roughness": 0.3}}}},
        {"op": "spawn", "name": "column", "components": {"Transform": {"translation": [1.4, 1.2, -0.8]}, "MeshRenderer": {"mesh": {"shape": "cylinder", "radius": 0.35, "height": 2.4}, "material": {"base_color": [0.82, 0.78, 0.7, 1], "roughness": 0.7}}}},
        {"op": "spawn", "name": "book", "components": {"Transform": {"translation": [0.5, 0.15, 0.8], "rotation": [0, 25, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.9, 0.3, 0.6]}, "material": {"base_color": [0.12, 0.2, 0.35, 1], "roughness": 0.6}}}},
        {"op": "spawn", "name": "fruit", "components": {"Transform": {"translation": [-0.1, 0.22, 1.1]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.22}, "material": {"base_color": [0.6, 0.12, 0.08, 1], "roughness": 0.35}}}},
        {"op": "spawn", "name": "ring", "components": {"Transform": {"translation": [1.4, 2.6, -0.8], "rotation": [90, 0, 0]}, "MeshRenderer": {"mesh": {"shape": "torus", "radius": 0.45, "tube": 0.08}, "material": {"base_color": [0.9, 0.7, 0.3, 1], "metallic": 1, "roughness": 0.25}}}},
        {"op": "spawn", "name": "ember", "components": {"Transform": {"translation": [-0.75, 0.12, 1.5]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.1}, "material": {"base_color": [1, 0.5, 0.2, 1], "emissive": [12, 4, 1], "unlit": true}}}},
        {"op": "spawn", "name": "glow", "components": {"Transform": {"translation": [-0.75, 0.3, 1.5]}, "Light": {"kind": "point", "color": [1, 0.55, 0.25], "intensity": 3, "range": 3}}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0.3, 1.5, 4.2], "rotation": [-14, 0, 0]}, "Camera": {"fov_y_deg": 45}}},
    ]);
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn noise_texture(dir: &std::path::Path) {
    std::fs::create_dir_all(dir.join("textures")).unwrap();
    // A coarse woven pattern with value noise: something for the filter to paint over.
    let img = image::RgbaImage::from_fn(256, 256, |x, y| {
        let h = |a: u32, b: u32| {
            ((a.wrapping_mul(374761393) ^ b.wrapping_mul(668265263)).wrapping_mul(2246822519) >> 24) as f32 / 255.0
        };
        let n = h(x / 4, y / 4) * 0.5 + h(x / 16, y / 16) * 0.5;
        let weave = if (x / 2 + y / 2) % 2 == 0 { 1.0 } else { 0.85 };
        let v = (150.0 + 105.0 * n) * weave;
        image::Rgba([v as u8, (v * 0.9) as u8, (v * 0.75) as u8, 255])
    });
    img.save(dir.join("textures/cloth.png")).unwrap();
}

#[test]
fn painterly_bloom_and_vignette() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("look_project");
    noise_texture(&dir);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let mut images = Vec::new();
    for (name, p, b, v) in [
        ("photo", 0.0, 0.0, 0.0),
        ("bloom", 0.0, 0.08, 0.5),
        ("painterly", 1.0, 0.08, 0.5),
        ("painterly_half", 0.5, 0.08, 0.5),
    ] {
        let w = still_life(p, b, v);
        let view = View::for_world(&w);
        let img = r.capture(&gpu, &w, &view, 960, 600).unwrap();
        let out = out_dir().join(format!("look_{name}.png"));
        img.save(&out).unwrap();
        eprintln!("wrote {}", out.display());
        images.push(img);
    }
    let diff = |a: &image::RgbaImage, b: &image::RgbaImage| -> f64 {
        a.pixels()
            .zip(b.pixels())
            .map(|(x, y)| (0..3).map(|c| (x.0[c] as f64 - y.0[c] as f64).abs()).sum::<f64>())
            .sum::<f64>()
            / (a.width() * a.height()) as f64
    };
    assert!(diff(&images[0], &images[1]) > 0.5, "bloom/vignette changed nothing");
    assert!(diff(&images[1], &images[2]) > 1.0, "painterly changed nothing");
}

#[test]
fn photographic_default_has_no_painterly_cost() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = still_life(0.0, 0.04, 0.0);
    let img = r.capture(&gpu, &w, &View::for_world(&w), 320, 200).unwrap();
    // Missing ground texture is reported, not fatal.
    assert!(r.asset_errors().iter().any(|e| e.contains("textures/cloth.png")));
    let px: Vec<_> = img.pixels().step_by(31).map(|p| p.0).collect();
    let distinct: std::collections::HashSet<_> = px.iter().collect();
    assert!(distinct.len() > 50);
}
