//! What only some worlds use is made when a world first uses it: an effect turned on later
//! draws as one there from the start, and a picture nothing shows any more is let go.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use std::time::Duration;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

fn apply(w: &mut World, ops: Value) {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    apply_batch(w, &ops).unwrap();
}

/// A floor and a ball under a sun that casts nothing, with every effect off.
fn plain() -> World {
    let mut w = World::new();
    apply(
        &mut w,
        json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {
                "bloom": 0.0, "ssao": 0.0, "painterly": 0.0, "light_shafts": 0.0, "edge_samples": 2}}},
            {"op": "spawn", "name": "sun", "components": {
                "Light": {"intensity": 3.0, "cast_shadows": false}, "Transform": {"rotation": [-40, 30, 0]}}},
            {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {
                "mesh": {"shape": "plane", "size": [40, 40]}, "material": {"base_color": [0.5, 0.45, 0.4, 1]}}}},
            {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [0, 1, 0]}, "MeshRenderer": {
                "mesh": {"shape": "sphere", "radius": 1.0}, "material": {"base_color": [0.9, 0.9, 0.9, 1]}}}},
        ]),
    );
    w
}

#[test]
fn an_effect_turned_on_later_draws_as_one_there_from_the_start() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(Vec3::new(0.0, 2.0, 5.0), Vec3::new(0.0, 1.0, 0.0), 50.0);
    let env = |fields: Value| json!([{"op": "patch", "entity": "env", "component": "Environment", "value": fields}]);
    let effects = [
        ("bloom", env(json!({"bloom": 0.6}))),
        ("contact shadows", env(json!({"ssao": 1.0}))),
        ("painterly", env(json!({"painterly": 1.0}))),
        (
            "sun shadows",
            json!([{"op": "patch", "entity": "sun", "component": "Light", "value": {"cast_shadows": true}}]),
        ),
        (
            "particles",
            json!([{"op": "spawn", "name": "motes", "components": {"Transform": {"translation": [0, 2, 0]},
                "ParticleEmitter": {"max": 40, "lifetime": 6.0, "radius": 2.0, "size": [0.3, 0.6], "age": 3.0}}}]),
        ),
        ("one sample a pixel", env(json!({"edge_samples": 1}))),
    ];
    // One renderer that has drawn the plain world meets them one after another.
    let mut later = Renderer::new(&gpu);
    let mut w = plain();
    let mut before = later.capture(&gpu, &w, &view, W, H).unwrap();
    for (name, ops) in effects {
        apply(&mut w, ops);
        let drawn = later.capture(&gpu, &w, &view, W, H).unwrap();
        let fresh = Renderer::new(&gpu).capture(&gpu, &w, &view, W, H).unwrap();
        assert!(drawn == fresh, "{name}: turned on later it draws otherwise than from the start");
        assert!(drawn != before, "{name} shows");
        before = drawn;
    }
}

#[test]
fn a_picture_nothing_shows_is_let_go_and_read_again_when_wanted() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("on_demand");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, color) in [("red.png", [200, 40, 30, 255]), ("blue.png", [30, 60, 200, 255])] {
        image::RgbaImage::from_pixel(16, 16, image::Rgba(color)).save(dir.join(name)).unwrap();
    }
    let show = |texture: &str| json!([{"op": "patch", "entity": "page", "component": "UiImage", "value": {"texture": texture}}]);
    let mut w = plain();
    apply(
        &mut w,
        json!([{"op": "spawn", "name": "page", "components": {"UiImage": {"texture": "red.png", "size": [80, 80]}}}]),
    );
    let view = View::look_at(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, 50.0);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let red = r.capture(&gpu, &w, &view, W, H).unwrap();

    let keep = Duration::from_millis(80);
    let wait = Duration::from_millis(100);
    apply(&mut w, show("blue.png"));
    let blue = r.capture(&gpu, &w, &view, W, H).unwrap();
    std::thread::sleep(wait);
    r.capture(&gpu, &w, &view, W, H).unwrap();
    assert_eq!(r.file_textures(), 2, "nothing is let go unless asked for");

    r.set_texture_keep(Some(keep));
    r.capture(&gpu, &w, &view, W, H).unwrap();
    assert_eq!(r.file_textures(), 2, "the red one is only now found unused");
    std::thread::sleep(wait);
    assert!(r.capture(&gpu, &w, &view, W, H).unwrap() == blue, "the one on show stays");
    assert_eq!(r.file_textures(), 1);

    apply(&mut w, show("red.png"));
    assert!(r.capture(&gpu, &w, &view, W, H).unwrap() == red, "read again");
}
