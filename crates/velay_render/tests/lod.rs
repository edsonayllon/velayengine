//! Levels of detail and the choice of lights: a distant model draws fewer triangles and looks the
//! same, and a world with more lights than fit keeps the ones in view.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

fn world(ops: Value) -> World {
    let mut w = World::new();
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    apply_batch(&mut w, &ops).unwrap();
    w
}

/// A lumpy ball of about 9,000 triangles, half a metre across.
fn ball_glb() -> Vec<u8> {
    let (n, w) = (48u32, 97u32);
    let (mut pos, mut nor, mut idx) = (vec![], vec![], vec![]);
    for i in 0..=n {
        for j in 0..w {
            let (a, b) = (i as f32 / n as f32 * std::f32::consts::PI, j as f32 / n as f32 * std::f32::consts::PI);
            let p = Vec3::new(a.sin() * b.cos(), a.cos(), a.sin() * b.sin());
            pos.extend((p * 0.25 * (1.0 + 0.06 * (a * 6.0).sin() * (b * 5.0).sin())).to_array());
            nor.extend(p.to_array());
        }
    }
    for i in 0..n {
        for j in 0..w - 1 {
            let k = i * w + j;
            idx.extend([k, k + 1, k + w, k + 1, k + w + 1, k + w]);
        }
    }
    let mut g = Glb::default();
    let (p, nr, ix) = (g.f32s(&pos, "VEC3", 3, true), g.f32s(&nor, "VEC3", 3, false), g.u32s(&idx));
    g.finish(json!({
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.7, 0.35, 0.2, 1.0], "metallicFactor": 0.0}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": p, "NORMAL": nr}, "indices": ix, "material": 0}]}]
    }))
}

/// Where ball `i` stands: further away and higher each time, so none hides another.
fn place(i: i32) -> Vec3 {
    let i = i as f32;
    Vec3::new(i * 0.55 - 0.6, 0.3 + 0.03 * i * i, -i * 2.2)
}

/// A row of balls going away from the camera, with `lod_pixels` as given.
fn row(lod_pixels: f32) -> World {
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"lod_pixels": lod_pixels}}}),
        json!({"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-45, 30, 0]}}}),
        json!({"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [80, 80]}}}}),
    ];
    for i in 0..14 {
        ops.push(json!({"op": "spawn", "name": format!("ball{i}"), "components": {
            "Transform": {"translation": place(i).to_array()},
            "MeshRenderer": {"mesh": {"asset": "ball.glb"}}}}));
    }
    world(json!(ops))
}

fn renderer(gpu: &velay_render::Gpu) -> Renderer {
    let dir = out_dir().join("lod_project");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ball.glb"), ball_glb()).unwrap();
    let mut r = Renderer::new(gpu);
    r.set_asset_root(dir);
    r
}

#[test]
fn distant_models_draw_fewer_triangles_and_look_the_same() {
    let Some(gpu) = gpu() else { return };
    let mut r = renderer(&gpu);
    let view = View::look_at(Vec3::new(-0.6, 0.6, 1.0), Vec3::new(1.0, 0.3, -6.0), 50.0);
    let (w, h) = (960, 540);
    let shot = |r: &mut Renderer, lod: f32| {
        let img = r.capture(&gpu, &row(lod), &view, w, h).unwrap();
        (img, r.stats.triangles)
    };
    let (full, all) = shot(&mut r, 0.0);
    let (lean, few) = shot(&mut r, 0.6);
    full.save(out_dir().join("lod_full.png")).unwrap();
    lean.save(out_dir().join("lod_lean.png")).unwrap();
    eprintln!("{all} triangles, {few} with levels");
    assert!(few * 2 < all, "{few} of {all} triangles");
    // Under a pixel of difference moves edges a little and nothing else.
    let diff: Vec<u32> = full
        .pixels()
        .zip(lean.pixels())
        .map(|(a, b)| (0..3).map(|c| a.0[c].abs_diff(b.0[c]) as u32).max().unwrap())
        .collect();
    let mean = diff.iter().sum::<u32>() as f32 / diff.len() as f32;
    let seen = diff.iter().filter(|d| **d > 24).count() as f32 / diff.len() as f32;
    eprintln!("mean difference {mean}, {:.3}% of pixels by more than 24", seen * 100.0);
    assert!(mean < 0.25 && seen < 0.002, "mean {mean}, seen {seen}");
    // The same view draws the same picture whatever came before it.
    let again = shot(&mut r, 0.6);
    assert!(again.0 == lean && again.1 == few);
}

#[test]
fn ids_line_up_with_the_levels_drawn() {
    let Some(gpu) = gpu() else { return };
    let mut r = renderer(&gpu);
    let view = View::look_at(Vec3::new(-0.6, 0.6, 1.0), Vec3::new(1.0, 0.3, -6.0), 50.0);
    let w = row(0.6);
    let alone = r.capture_ids(&gpu, &w, &view, 640, 360, None).unwrap();
    let (_, with) = r.capture_with_ids(&gpu, &w, &view, 640, 360, None).unwrap();
    assert!(alone.ids == with.ids, "the ID pass picks the levels the lit pass drew");
    let far = w.find("ball13").unwrap();
    let p = view.project(640, 360, place(13)).unwrap();
    assert_eq!(alone.id_at(p.x as u32, p.y as u32), Some(far));
}

#[test]
fn lights_in_view_win_over_lights_that_came_first() {
    let Some(gpu) = gpu() else { return };
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"ambient_intensity": 0.0}}}),
        json!({"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [0, 0, -5]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [6, 6, 1]}}}}),
    ];
    // Forty bright lamps behind the camera, then the one that lights the wall.
    for i in 0..40 {
        ops.push(json!({"op": "spawn", "name": format!("behind{i}"), "components": {
            "Light": {"kind": "point", "intensity": 50.0, "range": 4.0}, "Transform": {"translation": [i as f32 - 20.0, 0, 30]}}}));
    }
    ops.push(json!({"op": "spawn", "name": "lamp", "components": {
        "Light": {"kind": "point", "intensity": 8.0, "range": 6.0}, "Transform": {"translation": [0, 0, -3]}}}));
    let mut r = Renderer::new(&gpu);
    let view = View::look_at(Vec3::ZERO, Vec3::NEG_Z, 60.0);
    let img = r.capture(&gpu, &world(json!(ops)), &view, 160, 120).unwrap();
    let mid = img.get_pixel(80, 60).0;
    assert!(mid[0] > 80, "the wall's lamp is lit: {mid:?}");
    assert_eq!(r.stats.lights_skipped, 0, "there is room for them all");
}
