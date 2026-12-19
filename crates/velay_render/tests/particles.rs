mod common;

use common::*;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A sunlit floor with an emitter on it that has run for `seconds`. `extra` is merged into
/// the emitter; `blocker` stands a wall between the camera and the cloud.
fn scene(extra: Value, seconds: f64, blocker: bool) -> World {
    let mut emitter = json!({
        "max": 600, "lifetime": 2.5, "shape": "ring", "inner_radius": 0.5, "radius": 2.0,
        "velocity": "radial", "speed": [1.5, 3.0], "lift": [0.3, 1.5], "drag": 1.2,
        "gravity": [0, -0.3, 0], "size": [0.5, 1.6], "color": [0.7, 0.6, 0.45, 0.6],
        "color_end": [0.75, 0.68, 0.55, 0.0], "age": seconds,
    });
    for (k, v) in extra.as_object().unwrap() {
        emitter[k] = v.clone();
    }
    let mut ops = json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.1, 0.16, 0.3], "sky_horizon": [0.3, 0.3, 0.32], "ground": [0.05, 0.04, 0.03]}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 4.0}, "Transform": {"rotation": [-40, 30, 0]}}},
        {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}, "material": {"base_color": [0.08, 0.12, 0.2, 1]}}}},
        {"op": "spawn", "name": "dust", "components": {"Transform": {"translation": [0, 0.05, 0]}, "ParticleEmitter": emitter}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0.0, 2.2, 9.0], "rotation": [-10, 0, 0]}, "Camera": {"fov_y_deg": 50}}},
    ]);
    if blocker {
        ops.as_array_mut().unwrap().push(json!(
            {"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [0, 2, 5]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [30, 4, 0.2]}, "material": {"base_color": [0.08, 0.12, 0.2, 1]}}}}
        ));
    }
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn shot(r: &mut Renderer, gpu: &velay_render::Gpu, w: &World, name: &str) -> RgbaImage {
    let img = r.capture(gpu, w, &View::for_world(w), 640, 400).unwrap();
    img.save(out_dir().join(format!("particles_{name}.png"))).unwrap();
    img
}

/// Mean absolute difference per pixel over the three colour channels.
fn diff(a: &RgbaImage, b: &RgbaImage) -> f64 {
    a.pixels()
        .zip(b.pixels())
        .map(|(x, y)| (0..3).map(|k| (x.0[k] as f64 - y.0[k] as f64).abs()).sum::<f64>())
        .sum::<f64>()
        / (a.width() * a.height()) as f64
}

fn brightness(a: &RgbaImage) -> f64 {
    a.pixels().map(|p| p.0[0] as f64 + p.0[1] as f64 + p.0[2] as f64).sum::<f64>() / (a.width() * a.height()) as f64
}

#[test]
fn particles_draw_and_repeat_exactly() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let none = shot(&mut r, &gpu, &scene(json!({"visible": false}), 4.0, false), "none");
    assert_eq!(r.stats.particles, 0);
    let dust = shot(&mut r, &gpu, &scene(json!({}), 4.0, false), "dust");
    assert_eq!(r.stats.particles, 600, "{:?}", r.stats);
    assert!(diff(&none, &dust) > 2.0, "the cloud changed the picture by only {:.2}", diff(&none, &dust));

    // Nothing is kept between frames: the same tick is the same picture, from this renderer or
    // a new one, whatever was drawn in between.
    shot(&mut r, &gpu, &scene(json!({}), 1.0, false), "earlier");
    let again = shot(&mut r, &gpu, &scene(json!({}), 4.0, false), "again");
    assert!(dust == again, "the same tick drew a different picture");
    let fresh = shot(&mut Renderer::new(&gpu), &gpu, &scene(json!({}), 4.0, false), "fresh");
    assert!(dust == fresh, "a new renderer drew a different picture");

    // Time moves the cloud; the seed rearranges it.
    assert!(diff(&dust, &shot(&mut r, &gpu, &scene(json!({}), 4.5, false), "later")) > 0.3);
    assert!(diff(&dust, &shot(&mut r, &gpu, &scene(json!({"seed": 9}), 4.0, false), "seed")) > 0.3);
}

#[test]
fn particles_start_empty_thin_with_intensity_and_bursts_end() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let none = shot(&mut r, &gpu, &scene(json!({"visible": false}), 4.0, false), "t_none");
    let full = diff(&none, &shot(&mut r, &gpu, &scene(json!({}), 4.0, false), "t_full"));
    // An emitter that has only just begun has put almost nothing in the air.
    let born = diff(&none, &shot(&mut r, &gpu, &scene(json!({}), 0.05, false), "t_born"));
    assert!(born < full * 0.2, "just born {born:.2} vs full {full:.2}");
    let thin = diff(&none, &shot(&mut r, &gpu, &scene(json!({"intensity": 0.25}), 4.0, false), "t_thin"));
    assert!(thin > 0.2 && thin < full * 0.7, "a quarter intensity {thin:.2} vs full {full:.2}");
    // A burst is all there at once, and gone when its lifetime is over.
    let burst = diff(&none, &shot(&mut r, &gpu, &scene(json!({"burst": true}), 1.0, false), "t_burst"));
    assert!(burst > full * 0.5, "burst {burst:.2} vs full {full:.2}");
    let over = shot(&mut r, &gpu, &scene(json!({"burst": true}), 4.0, false), "t_over");
    assert!(diff(&none, &over) < 0.01, "a finished burst still shows");
}

#[test]
fn particles_hide_behind_meshes_and_additive_ones_brighten() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // A wall in front of the cloud hides all of it.
    let wall = shot(&mut r, &gpu, &scene(json!({"visible": false}), 4.0, true), "wall");
    let behind = shot(&mut r, &gpu, &scene(json!({}), 4.0, true), "behind_wall");
    assert!(diff(&wall, &behind) < 0.05, "dust shows through the wall: {:.3}", diff(&wall, &behind));

    // Additive sparks only ever add light.
    let none = shot(&mut r, &gpu, &scene(json!({"visible": false}), 4.0, false), "a_none");
    let sparks = json!({"blend": "additive", "lit": false, "color": [3.0, 1.6, 0.4, 1.0], "color_end": [2.0, 0.4, 0.1, 0.0], "size": [0.2, 0.3]});
    let lit = shot(&mut r, &gpu, &scene(sparks, 4.0, false), "sparks");
    assert!(brightness(&lit) > brightness(&none) + 1.0);
    assert!(
        lit.pixels().zip(none.pixels()).all(|(a, b)| (0..3).all(|k| a.0[k] as i32 >= b.0[k] as i32 - 2)),
        "additive particles darkened a pixel"
    );
}

/// How much `a` differs from `b` in rows `rows` only.
fn diff_rows(a: &RgbaImage, b: &RgbaImage, rows: std::ops::Range<u32>) -> f64 {
    let mut sum = 0.0;
    for y in rows.clone() {
        for x in 0..a.width() {
            let (p, q) = (a.get_pixel(x, y).0, b.get_pixel(x, y).0);
            sum += (0..3).map(|k| (p[k] as f64 - q[k] as f64).abs()).sum::<f64>();
        }
    }
    sum / (a.width() * rows.len() as u32) as f64
}

#[test]
fn water_falls_into_its_pool_and_no_further() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // Jets from eight nozzles 1 m up, thrown up and out to fall a metre or two away.
    let jet = |water: Value| {
        json!({"max": 800, "jets": 8, "lifetime": 2.0, "lifetime_jitter": 0.0, "fade": [0.0, 0.03],
               "shape": "ring", "inner_radius": 0.3, "radius": 0.3, "velocity": "radial", "spread_deg": 0.5,
               "speed": [1.5, 1.5], "lift": [3.0, 3.0], "drag": 0.0, "gravity": [0, -9.8, 0],
               "size": [0.05, 0.05], "stretch": 0.016, "color": [0.9, 0.95, 1.0, 0.9], "color_end": [0.9, 0.95, 1.0, 0.9],
               "water": water})
    };
    let at = |w: Value| {
        let mut world = scene(jet(w), 6.0, false);
        let id = world.find("dust").unwrap();
        world.set_json(id, "Transform", json!({"translation": [0, 1.0, 0]})).unwrap();
        world
    };
    let empty = shot(&mut r, &gpu, &scene(json!({"intensity": 0.0}), 6.0, false), "water_empty");
    let free = shot(&mut r, &gpu, &at(json!({"nozzle": 0.01})), "water_free");
    let pool = shot(&mut r, &gpu, &at(json!({"nozzle": 0.01, "surface": 0.95, "splash": 0.0})), "water_pool");
    // Above the surface both throw the same jets.
    let above = 60..170;
    assert!(diff_rows(&free, &empty, above.clone()) > 0.5, "the jets should show: {}", diff_rows(&free, &empty, above));
    // Below it, the free water falls on to the floor; the pool's is gone into the pool.
    let below = 195..260;
    let (f, p) = (diff_rows(&free, &empty, below.clone()), diff_rows(&pool, &empty, below));
    assert!(f > 0.3 && p < f * 0.15, "below the surface: free {f}, into the pool {p}");
    // And the same tick draws the same water.
    let again = shot(&mut r, &gpu, &at(json!({"nozzle": 0.01, "surface": 0.95, "splash": 0.0})), "water_pool_again");
    assert_eq!(diff(&pool, &again), 0.0);
}
