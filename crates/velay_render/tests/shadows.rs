mod common;

use common::*;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A long colonnade under a low warm sun: near shadows must be crisp, far ones still present.
fn colonnade() -> World {
    let mut ops: Vec<Value> = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.10, 0.12, 0.18], "sky_horizon": [0.35, 0.30, 0.26], "ground": [0.06, 0.05, 0.04], "ambient_intensity": 0.45}}}),
        json!({"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 4.5, "color": [1.0, 0.82, 0.6]}, "Transform": {"rotation": [-28, 60, 0]}}}),
        json!({"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [200, 200]}, "material": {"base_color": [0.30, 0.26, 0.20, 1]}}}}),
        json!({"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [3.0, 1.7, 6.0], "rotation": [-6, 8, 0]}, "Camera": {"far": 300}}}),
    ];
    for i in 0..20 {
        for side in [-1.0f32, 1.0] {
            ops.push(json!({"op": "spawn", "components": {
                "Transform": {"translation": [side * 3.0, 2.0, -(i as f32) * 4.0]},
                "MeshRenderer": {"mesh": {"shape": "cylinder", "radius": 0.35, "height": 4.0}, "material": {"base_color": [0.75, 0.70, 0.62, 1]}}
            }}));
        }
        ops.push(json!({"op": "spawn", "components": {
            "Transform": {"translation": [0.0, 4.15, -(i as f32) * 4.0]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [7.0, 0.3, 0.6]}, "material": {"base_color": [0.6, 0.55, 0.5, 1]}}
        }}));
    }
    // Behind the camera: culled from the camera pass.
    for i in 0..10 {
        ops.push(json!({"op": "spawn", "components": {"Transform": {"translation": [i as f32 - 5.0, 0.5, 30.0]}, "MeshRenderer": {}}}));
    }
    // A small object right by the camera: its contact shadow shows the near cascade's resolution.
    ops.push(json!({"op": "spawn", "components": {"Transform": {"translation": [2.2, 0.25, 3.2], "rotation": [0, 30, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.5, 0.5, 0.5]}, "material": {"base_color": [0.7, 0.2, 0.15, 1]}}}}));
    let ops: Vec<Op> = serde_json::from_value(Value::Array(ops)).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

#[test]
fn cascaded_shadows_cover_near_and_far() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = colonnade();
    let view = View::for_world(&w);
    let img = r.capture(&gpu, &w, &view, 960, 540).unwrap();
    let out = out_dir().join("colonnade.png");
    img.save(&out).unwrap();
    eprintln!("wrote {} {:?}", out.display(), r.stats);
    assert!(r.stats.shadow_draw_calls >= 4);
    assert_eq!(r.stats.culled, 10, "{:?}", r.stats);
}

fn eyes(w: &World) -> [View; 2] {
    let base = View::for_world(w);
    let eye = |x: f32, t: [f32; 4]| {
        View::from_tangents(base.eye + base.rotation * glam::Vec3::X * x, base.rotation, t, 0.05, 200.0)
    };
    // Mirror-image asymmetric frusta, as on a headset.
    [eye(-0.032, [-1.2, 0.9, 1.05, -1.05]), eye(0.032, [-0.9, 1.2, 1.05, -1.05])]
}

/// Mean absolute difference per channel, 0..255.
fn difference(a: &image::RgbaImage, b: &image::RgbaImage) -> f32 {
    let total: u64 = a.as_raw().iter().zip(b.as_raw()).map(|(x, y)| x.abs_diff(*y) as u64).sum();
    total as f32 / a.as_raw().len() as f32
}

#[test]
fn stereo_draws_the_shadow_maps_once_and_both_eyes_keep_their_shadows() {
    let Some(gpu) = gpu() else { return };
    let mut w = colonnade();
    let mut r = Renderer::new(&gpu);
    let [left, right] = eyes(&w);
    const S: u32 = 480;

    let mono_right = r.capture(&gpu, &w, &right, S, S).unwrap();
    let mono_stats = r.stats;
    assert_eq!(mono_stats.shadow_passes, 4);

    let [l, stereo_right] = r.capture_stereo(&gpu, &w, [&left, &right], S, S).unwrap();
    let stats = r.stats;
    // Once for both eyes, not 8; a far map the right eye's own frame already drew in the same
    // place is kept (the far cascades stand on a coarse grid).
    assert!((1..=4).contains(&stats.shadow_passes), "once for both eyes, not 8: {}", stats.shadow_passes);
    assert!(stats.draw_calls > mono_stats.draw_calls, "both eyes were drawn: {stats:?}");
    assert!(difference(&l, &stereo_right) > 0.5, "the eyes see different images");

    // The second eye, which drew no shadow pass, matches its own full render...
    let close = difference(&stereo_right, &mono_right);
    assert!(close < 0.25, "the shared shadows look different: {close}");

    // ...and really has shadows: the same eye with the sun's shadows off is far from it.
    let sun = w.find("sun").unwrap();
    let mut light = w.get::<velay_core::Light>(sun).unwrap();
    light.cast_shadows = false;
    w.insert(sun, light.clone());
    let unshadowed = r.capture(&gpu, &w, &right, S, S).unwrap();
    let gap = difference(&stereo_right, &unshadowed);
    assert!(gap > close * 10.0 && gap > 0.5, "shadows barely show: {gap} vs {close}");
    light.cast_shadows = true;
    w.insert(sun, light);

    // A plain render afterwards isn't left in stereo mode.
    r.capture(&gpu, &w, &right, S, S).unwrap();
    assert_eq!(r.stats.shadow_passes, 4);

    // The next stereo frame redraws them: a sun that moved isn't drawn from last frame's maps.
    let mut t = w.get::<velay_core::Transform>(sun).unwrap();
    t.rotation = glam::Quat::from_rotation_x(-70f32.to_radians()) * glam::Quat::from_rotation_y(2.0);
    w.insert(sun, t);
    let [_, moved] = r.capture_stereo(&gpu, &w, [&left, &right], S, S).unwrap();
    assert_eq!(r.stats.shadow_passes, 4);
    let mono_moved = r.capture(&gpu, &w, &right, S, S).unwrap();
    assert!(difference(&moved, &mono_moved) < 0.25, "stale shadows: {}", difference(&moved, &mono_moved));
    assert!(difference(&moved, &stereo_right) > 0.5, "the sun should have changed the picture");
}
