//! What stands behind something else is left out of the draws (`Environment::hide_covered`), and nobody
//! can tell from the picture.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

fn world(env: Value, things: &[Value]) -> World {
    let mut all = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": env}}),
        json!({"op": "spawn", "name": "sun", "components": {
            "Transform": {"rotation": [-50, 30, 0]}, "Light": {"kind": "directional", "intensity": 3}}}),
    ];
    all.extend_from_slice(things);
    let ops: Vec<Op> = serde_json::from_value(Value::Array(all)).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn thing(at: [f32; 3], mesh: Value, color: [f32; 3]) -> Value {
    json!({"op": "spawn", "components": {"Transform": {"translation": at}, "MeshRenderer": {"mesh": mesh,
        "material": {"base_color": [color[0], color[1], color[2], 1.0]}}}})
}

/// Streets of houses with things standing about in them, some in the wind, some clear, some cut out.
fn town() -> Vec<Value> {
    let mut all = vec![thing([0.0, -0.5, -60.0], json!({"shape": "cube", "size": [200, 1, 200]}), [0.4, 0.45, 0.35])];
    for x in -6..=6 {
        for z in 0..14 {
            let (x, z) = (x as f32 * 9.0, -8.0 - z as f32 * 9.0);
            let c = (x * 0.3 + z * 0.7).sin() * 0.3 + 0.5;
            all.push(thing([x, 3.0, z], json!({"shape": "cube", "size": [6, 6.0 + c * 4.0, 6]}), [c, 0.5, 0.8 - c]));
            for k in 0..4 {
                let at = [x + 3.6 + (k % 2) as f32 * 1.2, 0.4, z + (k / 2) as f32 * 2.0];
                let mut t = thing(at, json!({"shape": "sphere", "radius": 0.4}), [0.8, c, 0.2]);
                match k {
                    0 => t["components"]["Sway"] = json!({"amount": 0.3}),
                    1 => t["components"]["MeshRenderer"]["material"]["surface"] = json!({"glass": {}}),
                    2 => t["components"]["MeshRenderer"]["material"]["opacity"] = json!(0.6),
                    _ => {}
                }
                all.push(t);
            }
        }
    }
    all
}

fn with(env: Value, hide: bool) -> Value {
    let mut env = env;
    env["hide_covered"] = json!(hide);
    env
}

#[test]
fn the_picture_is_the_same_and_most_of_a_town_is_not_drawn() {
    let Some(gpu) = gpu() else { return };
    let town = town();
    let low = View::look_at(Vec3::new(1.0, 1.7, 0.0), Vec3::new(-2.0, 1.5, -30.0), 60.0);
    let high = View::look_at(Vec3::new(0.0, 40.0, 20.0), Vec3::new(0.0, 0.0, -50.0), 50.0);
    let inside = View::look_at(Vec3::new(0.2, 3.0, -7.0), Vec3::new(0.0, 3.0, -40.0), 70.0);
    let flat = View { ortho_height: 12.0, ..low };
    let wind = json!({"strength": 1.0});
    let envs = [
        json!({"wind": wind}),
        // One sample a pixel, contact shadows, mirrors on the screen and frames laid over each other all draw
        // the camera's list once more.
        json!({"wind": wind, "edge_samples": 1, "ssao": 0.6, "screen_reflections": 1.0, "temporal": {}, "motion_blur": 0.5}),
    ];
    for (e, env) in envs.into_iter().enumerate() {
        let worlds = [false, true].map(|hide| world(with(env.clone(), hide), &town));
        let views = [("low", &low), ("high", &high), ("inside", &inside), ("flat", &flat)];
        for (name, view) in views.into_iter().take(if e == 0 { 4 } else { 1 }) {
            let mut r = Renderer::new(&gpu);
            let [all, some] = worlds.each_ref().map(|w| (r.capture(&gpu, w, view, W, H).unwrap(), r.stats));
            assert_eq!(all.1.hidden, 0);
            assert_eq!(all.1.instances, some.1.instances);
            let apart = |(a, b): (&image::Rgba<u8>, &image::Rgba<u8>)| (0..4).map(|k| a[k].abs_diff(b[k])).max();
            let apart: Vec<u8> = all.0.pixels().zip(some.0.pixels()).filter_map(apart).filter(|d| *d > 0).collect();
            // Frames laid over each other and blurred are sums, which a GPU may round another way when what it
            // draws comes in another order: one step in 255, in a handful of pixels (an M1 does, in seven).
            let may = if e == 1 { 20 } else { 0 };
            assert!(apart.len() <= may && apart.iter().all(|d| *d == 1), "{name} in {e}: {apart:?}");
            let share = some.1.hidden as f32 / some.1.instances as f32;
            if name == "low" {
                assert!(share > 0.6, "{} of {} hidden", some.1.hidden, some.1.instances);
            }
        }
    }
}

/// A thing just showing past an edge, over a wall or through a gap stays; and it doesn't matter what was drawn
/// the frame before.
#[test]
fn what_shows_at_all_is_drawn() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let view = View::look_at(Vec3::ZERO, Vec3::NEG_Z, 50.0);
    let mut hidden = |x: f32| {
        let scene = [
            thing([0.0, 0.0, -5.0], json!({"shape": "cube", "size": [2, 6, 0.2]}), [0.5; 3]),
            thing([x, 0.0, -10.0], json!({"shape": "cube", "size": [1, 1, 1]}), [0.9, 0.2, 0.2]),
        ];
        let w = world(json!({"hide_covered": true, "bloom": 0}), &scene);
        let img = r.capture(&gpu, &w, &view, W, H).unwrap();
        let bare = r.capture(&gpu, &world(json!({"bloom": 0}), &scene), &view, W, H).unwrap();
        assert_eq!(img, bare, "at {x}");
        r.capture(&gpu, &w, &view, W, H).unwrap();
        r.stats.hidden
    };
    // The wall hides 2.04 m to each side at the front of the cube, 9.5 m off.
    assert_eq!([0.0, 1.0, 1.65, 2.4, 3.5].map(&mut hidden), [1, 1, 0, 0, 0]);
}

/// Every one of the many of a draw that can be seen is drawn, in their order: past the first 64, where one
/// group of the GPU's work ends, and past 4096, where a group of groups does.
#[test]
fn long_lists_are_packed_whole() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut scene = vec![thing([0.0, 0.0, -14.0], json!({"shape": "cube", "size": [9, 9, 0.2]}), [0.5; 3])];
    for i in 0..5000 {
        let (x, y) = ((i % 100) as f32 * 0.35 - 17.3, (i / 100) as f32 * 0.35 - 8.6);
        scene.push(thing(
            [x, y, -20.0 - (i % 7) as f32],
            json!({"shape": "cube", "size": [0.25, 0.25, 0.25]}),
            [0.9, 0.6, 0.2],
        ));
    }
    let view = View::look_at(Vec3::ZERO, Vec3::NEG_Z, 50.0);
    let [all, some] =
        [false, true].map(|hide| r.capture(&gpu, &world(json!({"hide_covered": hide}), &scene), &view, W, H).unwrap());
    assert!(all == some);
    assert!((700..2600).contains(&r.stats.hidden), "{}", r.stats.hidden);
}

/// Numbers that large hold a wall's corners only roughly, and nothing is further off than its own surface.
#[test]
fn a_wall_far_from_the_origin_doesnt_hide_itself() {
    let Some(gpu) = gpu() else { return };
    for k in 0..12 {
        let x = 300.0 + k as f32 * 137.31;
        let size = json!({"shape": "cube", "size": [0.3, 5.0, 30.0]});
        let mut wall = thing([x, 1.0, 20.0 + k as f32 * 0.7], size, [0.9, 0.2, 0.1]);
        wall["components"]["Transform"]["rotation"] = json!([0, 1e-3 * k as f32, 0]);
        let all = [wall];
        let eye = Vec3::new(x + 1.0 + 0.013 * k as f32, 1.5, 20.0);
        let view = View::look_at(eye, eye - Vec3::X, 70.0);
        let shoot = |hide| {
            let w = world(with(json!({}), hide), &all);
            Renderer::new(&gpu).capture(&gpu, &w, &view, W, H).unwrap()
        };
        assert!(shoot(true) == shoot(false), "gone at {x}");
    }
}

/// A crack that misses the middle of its pixels still lets some of each through.
#[test]
fn what_shows_through_a_hairline_crack_is_drawn() {
    let Some(gpu) = gpu() else { return };
    let mut shown = 0;
    for k in 0..8 {
        // A third of a pixel wide, at eight places across one.
        let pixel = 2.0 * 30f32.to_radians().tan() * 5.0 / H as f32;
        let (at, gap) = ((k as f32 / 8.0) * pixel, pixel * 0.33);
        let slab = json!({"shape": "cube", "size": [10, 10, 0.01]});
        let dark = [0.02, 0.02, 0.02];
        let mut lamp = thing([0.0, 0.0, -9.0], json!({"shape": "sphere", "radius": 0.8}), [1.0; 3]);
        lamp["components"]["MeshRenderer"]["material"]["emissive"] = json!([30, 30, 30]);
        let all =
            [thing([at - 5.0, 0.0, -5.0], slab.clone(), dark), thing([at + 5.0 + gap, 0.0, -5.0], slab, dark), lamp];
        let view = View::look_at(Vec3::ZERO, Vec3::NEG_Z, 60.0);
        let shoot = |hide| {
            let w = world(with(json!({}), hide), &all);
            Renderer::new(&gpu).capture(&gpu, &w, &view, W, H).unwrap()
        };
        let (hid, all) = (shoot(true), shoot(false));
        shown += all.pixels().any(|p| p[0] > 100) as u32;
        assert!(hid == all, "the crack {k} eighths of a pixel over");
    }
    assert!(shown >= 4, "it showed {shown} times");
}
