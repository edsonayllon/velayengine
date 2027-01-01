//! A scene drawn smaller and scaled up along its edges is nearer to the full-size one than one scaled up plainly.

use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Gpu, Renderer, View};

fn world(env: Value) -> World {
    let mut w = World::new();
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": env}}),
        json!({"op": "spawn", "name": "sun", "components": {"Light": {}, "Transform": {"rotation": [-0.4, 0.3, 0.1, 0.85]}}}),
        json!({"op": "spawn", "name": "floor", "components": {"Transform": {},
            "MeshRenderer": {"mesh": {"type": "primitive", "shape": "plane", "size": [20, 20]}, "material": {"base_color": [0.5, 0.6, 0.4, 1.0]}}}}),
    ];
    for k in 0..14 {
        let (x, turn) = ((k as f32 - 6.5) * 0.5, k as f32 * 0.13);
        ops.push(json!({"op": "spawn", "name": format!("post{k}"), "components": {
            "Transform": {"position": [x, 0.9, (k % 3) as f32 * 0.6], "rotation": [0.0, 0.0, turn.sin(), turn.cos()]},
            "MeshRenderer": {"mesh": {"type": "primitive", "shape": "cube", "size": [0.08, 2.4, 0.08]},
                "material": {"base_color": [0.9, 0.3 + 0.04 * k as f32, 0.15, 1.0]}}}}));
    }
    let ops: Vec<Op> = serde_json::from_value(Value::Array(ops)).unwrap();
    apply_batch(&mut w, &ops).unwrap();
    w
}

/// How far two pictures are apart: the root of the mean square over every channel.
fn apart(a: &image::RgbaImage, b: &image::RgbaImage) -> f64 {
    let sum: f64 = a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
    (sum / a.as_raw().len() as f64).sqrt()
}

#[test]
fn edges_stay_nearer_to_the_full_picture() {
    let Ok(gpu) = Gpu::headless() else { return };
    let mut r = Renderer::new(&gpu);
    let view = View::look_at(Vec3::new(0.6, 1.8, 6.0), Vec3::new(0.0, 0.9, 0.0), 45.0);
    let mut take = |name: &str, env: Value| {
        let i = r.capture(&gpu, &world(env), &view, 480, 320).unwrap();
        if let Ok(dir) = std::env::var("LOOK") {
            i.save(format!("{dir}/{name}.png")).unwrap();
        }
        i
    };
    let full = take("full", json!({}));
    for scale in [0.5, 0.67, 0.8] {
        let plain = apart(&full, &take(&format!("plain{scale}"), json!({"render_scale": scale})));
        let soft = apart(&full, &take(&format!("soft{scale}"), json!({"render_scale": scale, "sharp_scale": 0.0})));
        let sharp = apart(&full, &take(&format!("sharp{scale}"), json!({"render_scale": scale, "sharp_scale": 0.5})));
        println!("{scale}: plain {plain:.2}, along edges {soft:.2}, and sharpened {sharp:.2}");
        assert!(soft < plain * 0.95, "{scale}: {soft} against {plain}");
        assert!(sharp < plain * 0.95, "{scale}: {sharp} against {plain}");
    }
    // At full size there is nothing to scale up; with a film the same is done.
    assert_eq!(full.as_raw(), take("whole", json!({"sharp_scale": 1.0})).as_raw());
    let film = json!({"tone": "filmic"});
    let whole = take("film", json!({"film": film}));
    let plain = apart(&whole, &take("film_plain", json!({"film": film, "render_scale": 0.6})));
    let sharp = apart(&whole, &take("film_sharp", json!({"film": film, "render_scale": 0.6, "sharp_scale": 0.5})));
    assert!(sharp < plain * 0.95, "with a film: {sharp} against {plain}");
}
