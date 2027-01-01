//! A large planting drawn only so far: the same things are drawn as if each were looked at by itself, sooner.

use glam::Vec3;
use serde_json::json;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Gpu, Renderer, View};

fn meadow(count: u32, more: serde_json::Value) -> World {
    let mut w = World::new();
    let mut tuft = json!({"Transform": {"translation": [3, 0, -2], "rotation": [0, 30, 0]},
        "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.3, 0.6, 0.3]}, "material": {"base_color": [0.3, 0.6, 0.2, 1]}}});
    tuft.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    tuft["Scatter"]["count"] = count.into();
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {}, "Transform": {"rotation": [-40, 50, 0]}}},
        {"op": "spawn", "name": "tufts", "components": tuft},
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    w
}

#[test]
fn what_is_near_enough_is_drawn_and_nothing_else() {
    let Ok(gpu) = Gpu::headless() else { return };
    let mut r = Renderer::new(&gpu);
    let eye = Vec3::new(10.0, 300.0, 0.0);
    // (Straight down on all of it from far off, so that what is drawn is what is in range.)
    let view = View { far: 2000.0, ..View::look_at(eye, Vec3::new(10.0, 0.0, 0.1), 100.0) };
    for (more, from, to) in [
        (json!({"Scatter": {"area": [500, 400]}, "DrawDistance": {"to": 330, "fade": 0}}), 0.0, 330.0),
        (json!({"Scatter": {"area": [500, 400]}, "DrawDistance": {"from": 330, "to": 360, "fade": 0}}), 330.0, 360.0),
    ] {
        let w = meadow(3000, more);
        let e = w.find("tufts").unwrap();
        let whole = velay_core::place_of(&w, e);
        let places = velay_core::scattered(&w, e).unwrap();
        let off = |m: &glam::Mat4| (whole * *m).w_axis.truncate().distance(eye);
        let wanted = places.iter().filter(|m| (from..to).contains(&off(m))).count() as u32;
        r.capture(&gpu, &w, &view, 200, 160).unwrap();
        assert!(wanted > 200 && r.stats.instances + r.stats.culled == wanted, "{:?}, not {wanted}", r.stats);
    }
}

/// `cargo test -p velay_render --test plots -- --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn how_long_a_large_meadow_takes() {
    let Ok(gpu) = Gpu::headless() else { return };
    let mut r = Renderer::new(&gpu);
    let w = meadow(100_000, json!({"Scatter": {"area": [1000, 1000], "reach": 60}}));
    let view = View::look_at(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 1.0, -20.0), 60.0);
    let mut took: Vec<f32> = (0..12)
        .map(|k| {
            let v = View { eye: view.eye + Vec3::X * k as f32 * 0.01, ..view };
            r.capture(&gpu, &w, &v, 64, 48).unwrap();
            r.stats.cpu_ms
        })
        .collect();
    took.sort_by(f32::total_cmp);
    println!("gathering 100 000 tufts seen 60 m far: {:.2} ms", took[took.len() / 2]);
}
