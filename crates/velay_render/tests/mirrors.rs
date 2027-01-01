//! Baked reflections (`ReflectionProbe`): what a room's polished surfaces mirror.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Op, ReflectionProbe, World, ops::apply_batch};
use velay_render::{Gpu, MirrorCube, Renderer, View};

fn world(ops: Value) -> World {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn cube(at: [f32; 3], size: [f32; 3], material: Value) -> Value {
    json!({"op": "spawn", "components": {"Transform": {"translation": at},
        "MeshRenderer": {"mesh": {"shape": "cube", "size": size}, "material": material}}})
}

/// The mean colour of a `w` by `h` part of a picture.
fn patch(img: &image::RgbaImage, x: u32, y: u32, w: u32, h: u32) -> [f32; 3] {
    let mut sum = [0.0; 3];
    for (px, py) in (y..y + h).flat_map(|py| (x..x + w).map(move |px| (px, py))) {
        (0..3).for_each(|c| sum[c] += img.get_pixel(px, py)[c] as f32 / (w * h) as f32);
    }
    sum
}

/// A closed room 6 m wide, 4 deep and 3 high under a blue sky, its left wall red and its right
/// green, both glowing, with a polished black floor.
fn room() -> World {
    let glow = |r: f32, g: f32, b: f32| json!({"base_color": [0, 0, 0, 1], "emissive": [r, g, b], "roughness": 0.9});
    let floor = json!({"base_color": [0.9, 0.9, 0.9, 1], "metallic": 1.0, "roughness": 0.05});
    world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.1, 0.2, 0.9], "sky_horizon": [0.1, 0.3, 0.9], "bloom": 0}}},
        {"op": "spawn", "name": "mirror", "components": {"Transform": {"translation": [0, 1.5, 0]}, "ReflectionProbe": {"size": [6, 3, 4]}}},
        cube([0.0, -0.05, 0.0], [6.0, 0.1, 4.0], floor),
        cube([-3.05, 1.5, 0.0], [0.1, 3.0, 4.0], glow(0.8, 0.0, 0.0)),
        cube([3.05, 1.5, 0.0], [0.1, 3.0, 4.0], glow(0.0, 0.8, 0.0)),
        cube([0.0, 1.5, -2.05], [6.0, 3.0, 0.1], glow(0.05, 0.05, 0.05)),
        cube([0.0, 1.5, 2.05], [6.0, 3.0, 0.1], glow(0.05, 0.05, 0.05)),
        cube([0.0, 3.05, 0.0], [6.0, 0.1, 4.0], glow(0.05, 0.05, 0.05)),
    ]))
}

fn baked(gpu: &Gpu, r: &mut Renderer, w: &World) -> MirrorCube {
    let e = w.find("mirror").unwrap();
    let at = w.get::<velay_core::Transform>(e).unwrap().translation;
    r.bake_reflection(gpu, w, &w.get::<ReflectionProbe>(e).unwrap(), at).unwrap().0
}

/// Bakes the room's reflections into a file of its own and points the probe at it.
fn bake_into(gpu: &Gpu, r: &mut Renderer, w: &mut World, name: &str) {
    let file = out_dir().join(format!("{name}.mirror"));
    std::fs::write(&file, baked(gpu, r, w).to_bytes()).unwrap();
    let e = w.find("mirror").unwrap();
    let mut p = w.get::<ReflectionProbe>(e).unwrap();
    p.asset = file.to_string_lossy().into();
    w.insert(e, p);
}

#[test]
fn a_probe_sees_each_side_where_it_is() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = room();
    let c = baked(&gpu, &mut r, &w);
    let (left, right) = (c.sharp(Vec3::NEG_X), c.sharp(Vec3::X));
    assert!(left.x > 0.6 && left.y < 0.1, "left {left}");
    assert!(right.y > 0.6 && right.x < 0.1, "right {right}");
    // Off to one side of straight ahead, on the faces between: still the walls they are nearest.
    assert!(c.sharp(Vec3::new(-0.9, 0.1, 0.5)).x > 0.5 && c.sharp(Vec3::new(0.9, -0.1, -0.5)).y > 0.5);
    assert!(c.sharp(Vec3::Y).max_element() < 0.2, "the ceiling, not the sky: {}", c.sharp(Vec3::Y));
    let down = c.sharp(Vec3::new(0.05, -1.0, 0.0));
    assert!(down.max_element() < 0.2, "the metal floor mirrors the ceiling, not the sky: {down}");
    assert_eq!(baked(&gpu, &mut r, &w), c, "baked again it is the same");
}

#[test]
fn a_polished_floor_mirrors_the_room_and_not_the_sky() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = room();
    let v = View::look_at(Vec3::new(0.0, 1.6, 1.8), Vec3::new(0.0, 0.0, -0.6), 80.0);
    let sky = r.capture(&gpu, &w, &v, 320, 200).unwrap();
    bake_into(&gpu, &mut r, &mut w, "room");
    let own = r.capture(&gpu, &w, &v, 320, 200).unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    sky.save(out_dir().join("mirror_sky.png")).unwrap();
    own.save(out_dir().join("mirror_room.png")).unwrap();
    let (before, after) = (patch(&sky, 140, 120, 40, 40), patch(&own, 140, 120, 40, 40));
    assert!(before[2] > before[0] + 60.0, "the sky's blue without it: {before:?}");
    assert!(after[2] < before[2] * 0.6, "none with it: {after:?}");
    // The walls' colours, each on its own side.
    let (l, d) = (patch(&own, 30, 120, 30, 40), patch(&own, 260, 120, 30, 40));
    assert!(l[0] > l[1] + 40.0 && d[1] > d[0] + 40.0, "left {l:?}, right {d:?}");
}

/// The mirrored wall meets the wall itself at the floor's edge, from wherever it is looked at: the
/// box puts it there. (Read by direction alone, the seam would come out elsewhere.)
#[test]
fn what_is_mirrored_stands_where_the_room_has_it() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = room();
    bake_into(&gpu, &mut r, &mut w, "placed");
    let floor = Vec3::new(1.8, 0.0, 0.4);
    // Eyes from which that spot of the floor mirrors a known spot: the red wall, or the dark back.
    for (seen, red) in [(Vec3::new(-3.0, 1.0, 0.2), true), (Vec3::new(-2.0, 1.0, -2.0), false)] {
        let to = (seen - floor).normalize();
        let eye = floor + Vec3::new(-to.x, to.y, -to.z) * 1.1;
        let img = r.capture(&gpu, &w, &View::look_at(eye, floor, 20.0), 64, 64).unwrap();
        let c = patch(&img, 28, 28, 8, 8);
        assert_eq!(c[0] > c[2] + 60.0, red, "mirrors {seen}: {c:?}");
    }
}

#[test]
fn rough_surfaces_blur_the_room_and_past_the_box_the_sky_returns() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = room();
    bake_into(&gpu, &mut r, &mut w, "ball");
    let ball = |x: f32, rough: f32| {
        json!({"op": "spawn", "components": {"Transform": {"translation": [x, 1.5, 0]},
            "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}, "material": {"base_color": [0.9, 0.9, 0.9, 1], "metallic": 1.0, "roughness": rough}}}})
    };
    let ops: Vec<Op> = serde_json::from_value(json!([ball(-1.0, 0.05), ball(1.0, 0.7), ball(20.0, 0.05)])).unwrap();
    apply_batch(&mut w, &ops).unwrap();
    let look = |r: &mut Renderer, x: f32| {
        let v = View::look_at(Vec3::new(x, 1.5, 1.9), Vec3::new(x, 1.5, 0.0), 32.0);
        r.capture(&gpu, &w, &v, 200, 200).unwrap()
    };
    let (sharp, soft, out) = (look(&mut r, -1.0), look(&mut r, 1.0), look(&mut r, 20.0));
    for (n, i) in [("sharp", &sharp), ("soft", &soft), ("out", &out)] {
        i.save(out_dir().join(format!("mirror_ball_{n}.png"))).unwrap();
    }
    // The steepest step between neighbours along the ball's middle.
    let steepest = |i: &image::RgbaImage| {
        (45..155).map(|x| (i.get_pixel(x, 100)[0] as i32 - i.get_pixel(x + 1, 100)[0] as i32).abs()).max().unwrap()
    };
    assert!(steepest(&sharp) > steepest(&soft) * 3, "{} {}", steepest(&sharp), steepest(&soft));
    let c = patch(&out, 90, 60, 20, 20);
    assert!(c[2] > c[0] + 60.0 && c[2] > c[1] + 30.0, "blue: {c:?}");
}

#[test]
fn a_missing_or_broken_file_is_reported_and_the_sky_is_mirrored() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = room();
    let v = View::look_at(Vec3::new(0.0, 1.6, 1.8), Vec3::new(0.0, 0.0, -0.6), 80.0);
    let plain = r.capture(&gpu, &w, &v, 160, 100).unwrap();
    let e = w.find("mirror").unwrap();
    let mut p = w.get::<ReflectionProbe>(e).unwrap();
    p.asset = "assets/reflections/none.mirror".into();
    w.insert(e, p);
    let missing = r.capture(&gpu, &w, &v, 160, 100).unwrap();
    assert!(r.asset_errors().iter().any(|e| e.contains("none.mirror")), "{:?}", r.asset_errors());
    assert_eq!(plain, missing);
}

/// Of more rooms than a frame can use, the ones about the camera are used, wherever their probes'
/// parents have put them.
#[test]
fn the_nearest_rooms_are_found_through_their_parents() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = room();
    let probe = |r: &mut Renderer, at: Vec3, name: &str| {
        let file = out_dir().join(format!("{name}.mirror"));
        let size = ReflectionProbe { size: [6.0, 3.0, 4.0], ..Default::default() };
        std::fs::write(&file, r.bake_reflection(&gpu, &room(), &size, at).unwrap().0.to_bytes()).unwrap();
        json!({"size": [6, 3, 4], "asset": file.to_string_lossy()})
    };
    let mut ops = Vec::new();
    for i in 1..=5 {
        // The last is the room's own.
        let x = if i == 5 { 0.0 } else { 40.0 * i as f32 };
        let parent = format!("house {i}");
        ops.push(json!({"op": "spawn", "name": parent, "components": {"Transform": {"translation": [x, 0, 0]}}}));
        ops.push(json!({"op": "spawn", "components": {"Transform": {"translation": [0, 1.5, 0]}, "Parent": {"entity": parent},
            "ReflectionProbe": probe(&mut r, Vec3::new(x, 1.5, 0.0), &format!("house{i}"))}}));
    }
    apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(Value::Array(ops)).unwrap()).unwrap();
    let v = View::look_at(Vec3::new(0.0, 1.6, 1.8), Vec3::new(0.0, 0.0, -0.6), 80.0);
    let c = patch(&r.capture(&gpu, &w, &v, 160, 100).unwrap(), 70, 60, 20, 20);
    assert!(c[2] < 80.0, "the room's floor, not the sky's blue: {c:?}");
}
