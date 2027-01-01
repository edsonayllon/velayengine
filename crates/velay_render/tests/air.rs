//! What is in the air: wind on plants (`Sway`), fog that thins with height, shafts of sunlight.

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Environment, Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 640;
const H: u32 = 400;

fn world(ops: Value) -> World {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn thing(name: &str, at: [f32; 3], mesh: Value, color: [f32; 3], extra: Value) -> Value {
    let mut c = json!({"Transform": {"translation": at},
        "MeshRenderer": {"mesh": mesh, "material": {"base_color": [color[0], color[1], color[2], 1], "roughness": 0.9}}});
    c.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    json!({"op": "spawn", "name": name, "components": c})
}

fn change(w: &mut World, f: impl FnOnce(&mut Environment)) {
    let e = w.find("env").unwrap();
    let mut env = w.get::<Environment>(e).unwrap();
    f(&mut env);
    w.insert(e, env);
}

fn luma(p: &[u8; 4]) -> f32 {
    0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32
}

fn mean(img: &RgbaImage, x: std::ops::Range<u32>, y: std::ops::Range<u32>) -> f32 {
    let n = (x.len() * y.len()) as f32;
    y.flat_map(|y| x.clone().map(move |x| (x, y))).map(|(x, y)| luma(&img.get_pixel(x, y).0)).sum::<f32>() / n
}

/// Wind bends a tall blade from its foot, takes its shadow along, and leaves alone what has no
/// `Sway`. (That still air leaves a view still is in `still_frames.rs`.)
#[test]
fn wind_bends_what_sways_and_its_shadow() {
    let Some(gpu) = gpu() else { return };
    // A ribbon 3 m tall in 16 lengths, standing on its foot.
    let blade = |extra: Value, x: f32| {
        let (mut positions, mut indices) = (Vec::new(), Vec::new());
        for k in 0..=16u32 {
            let y = k as f32 * 3.0 / 16.0;
            positions.extend([[-0.07, y, 0.0], [0.07, y, 0.0]]);
            if k > 0 {
                let a = k * 2 - 2;
                indices.extend([a, a + 1, a + 3, a, a + 3, a + 2]);
            }
        }
        let normals = vec![[0.0, 0.0, 1.0]; positions.len()];
        let mut own =
            json!({"MeshGeometry": {"positions": positions, "normals": normals, "indices": indices, "version": 1}});
        own.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        thing(&format!("blade {x}"), [x, 0.0, 0.0], json!({"shape": "cube"}), [0.9, 0.2, 0.1], own)
    };
    let mut w = world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0}}},
        {"op": "spawn", "components": {"Transform": {"rotation": [-60, 30, 0]}, "Light": {"intensity": 4}}},
        thing("ground", [0.0, 0.0, 0.0], json!({"shape": "plane", "size": [20, 20]}), [0.7, 0.7, 0.7], json!({})),
        blade(json!({"Sway": {"amount": 0.25, "flutter": 0}}), -1.0),
        blade(json!({}), 1.0),
    ]));
    let v = View::look_at(Vec3::new(0.0, 1.6, 7.0), Vec3::new(0.0, 0.9, 0.0), 40.0);
    let mut r = Renderer::new(&gpu);
    change(&mut w, |e| e.wind.strength = 0.0);
    let calm = r.capture(&gpu, &w, &v, W, H).unwrap();
    change(&mut w, |e| (e.wind.strength, e.wind.clock) = (1.0, 0.0));
    let blown = r.capture(&gpu, &w, &v, W, H).unwrap();
    blown.save(out_dir().join("wind.png")).unwrap();
    // Where the red blade is on a row, on the left or right half.
    let red = |img: &RgbaImage, y: u32, half: std::ops::Range<u32>| {
        let xs: Vec<u32> = half
            .filter(|&x| {
                let p = img.get_pixel(x, y).0;
                p[0] as f32 > p[1] as f32 * 1.6
            })
            .collect();
        assert!(!xs.is_empty(), "no blade on row {y}");
        xs.iter().sum::<u32>() as f32 / xs.len() as f32
    };
    let row = |y: f32| {
        let c = v.proj_matrix(W as f32 / H as f32) * v.view_matrix() * Vec3::new(-1.0, y, 0.0).extend(1.0);
        ((0.5 - c.y / c.w * 0.5) * H as f32) as u32
    };
    let (top, foot) = (row(1.7), row(0.1));
    assert!(red(&blown, top, 0..W / 2) > red(&calm, top, 0..W / 2) + 6.0, "the tip leans with the wind (+x)");
    assert!((red(&blown, foot, 0..W / 2) - red(&calm, foot, 0..W / 2)).abs() < 1.5, "its foot stays");
    assert_eq!(red(&blown, top, W / 2..W), red(&calm, top, W / 2..W), "what has no Sway stands");
    // Its shadow falls back and to the left, clear of the blade itself.
    let beside = red(&calm, foot, 0..W / 2) as u32 - 8;
    let moved = (row(0.0) - 30..row(0.0))
        .flat_map(|y| (0..beside).map(move |x| (x, y)))
        .filter(|&(x, y)| (luma(&calm.get_pixel(x, y).0) - luma(&blown.get_pixel(x, y).0)).abs() > 25.0)
        .count();
    assert!(moved > 10, "the shadow stood still: {moved} pixels");
    change(&mut w, |e| e.wind.clock = 1.5);
    let later = r.capture(&gpu, &w, &v, W, H).unwrap();
    assert!((red(&later, top, 0..W / 2) - red(&blown, top, 0..W / 2)).abs() > 1.0, "gusts come and go");
}

/// Ground fog hides a post's foot and leaves its head clear, fogs the sky at the horizon and not
/// overhead, and even fog is what it always was.
#[test]
fn fog_can_lie_along_the_ground() {
    let Some(gpu) = gpu() else { return };
    let mut w = world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0, "sky_zenith": [0.02, 0.05, 0.2], "sky_horizon": [0.05, 0.1, 0.3], "fog_color": [0.8, 0.8, 0.8]}}},
        {"op": "spawn", "components": {"Transform": {"rotation": [-50, 30, 0]}, "Light": {"intensity": 3}}},
        thing("ground", [0.0, 0.0, 0.0], json!({"shape": "plane", "size": [200, 200]}), [0.1, 0.2, 0.05], json!({})),
        thing("post", [0.0, 3.0, -8.0], json!({"shape": "cube", "size": [1, 6, 1]}), [0.02, 0.02, 0.02], json!({})),
    ]));
    let v = View::look_at(Vec3::new(0.0, 3.0, 6.0), Vec3::new(0.0, 3.0, 0.0), 45.0);
    let mut r = Renderer::new(&gpu);
    let clear = r.capture(&gpu, &w, &v, W, H).unwrap();
    change(&mut w, |e| (e.fog_density, e.fog_falloff) = (0.25, 0.7));
    let mist = r.capture(&gpu, &w, &v, W, H).unwrap();
    mist.save(out_dir().join("mist.png")).unwrap();
    let row = |y: f32| {
        let c = v.proj_matrix(W as f32 / H as f32) * v.view_matrix() * Vec3::new(0.0, y, -7.5).extend(1.0);
        ((0.5 - c.y / c.w * 0.5) * H as f32) as u32
    };
    let post = |img: &RgbaImage, y: f32| mean(img, W / 2 - 3..W / 2 + 3, row(y) - 2..row(y) + 2);
    assert!(post(&mist, 0.3) > post(&clear, 0.3) + 60.0, "{} {}", post(&mist, 0.3), post(&clear, 0.3));
    assert!(post(&mist, 5.5) < post(&clear, 5.5) + 25.0, "{} {}", post(&mist, 5.5), post(&clear, 5.5));
    assert!((mean(&mist, 0..60, 0..10) - mean(&clear, 0..60, 0..10)).abs() < 25.0, "overhead stays clear");
    // From down in it, the horizon goes and the sky above doesn't.
    let low = View::look_at(Vec3::new(5.0, 0.8, 6.0), Vec3::new(5.0, 3.0, 0.0), 60.0);
    let img = r.capture(&gpu, &w, &low, W, H).unwrap();
    img.save(out_dir().join("mist_low.png")).unwrap();
    assert!(mean(&img, 560..620, 300..310) > mean(&img, 560..620, 0..10) + 60.0);
}

/// Sun through the slats of a wall streaks the air behind it: bright and dark in turn where
/// without shafts all is alike, and a frame that asks for none runs no pass for them.
#[test]
fn sun_through_slats_streaks_the_air() {
    let Some(gpu) = gpu() else { return };
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0, "ambient_intensity": 0.15, "sky_zenith": [0.02, 0.03, 0.06], "sky_horizon": [0.03, 0.04, 0.07]}}}),
        json!({"op": "spawn", "components": {"Transform": {"rotation": [-35, 180, 0]}, "Light": {"intensity": 6, "color": [1.0, 0.9, 0.7]}}}),
        thing("ground", [0.0, 0.0, 0.0], json!({"shape": "plane", "size": [60, 60]}), [0.2, 0.2, 0.2], json!({})),
    ];
    for i in -6..=6 {
        ops.push(thing(
            &format!("slat {i}"),
            [i as f32 * 1.6, 3.0, -6.0],
            json!({"shape": "cube", "size": [0.8, 6, 0.2]}),
            [0.1, 0.1, 0.1],
            json!({}),
        ));
    }
    ops.push(thing(
        "roof",
        [0.0, 7.0, -6.0],
        json!({"shape": "cube", "size": [30, 2, 0.2]}),
        [0.1, 0.1, 0.1],
        json!({}),
    ));
    let mut w = world(Value::Array(ops));
    let v = View::look_at(Vec3::new(0.0, 1.6, 8.0), Vec3::new(0.0, 2.6, -6.0), 50.0);
    let mut r = Renderer::new(&gpu);
    let without = r.capture(&gpu, &w, &v, W, H).unwrap();
    change(&mut w, |e| e.light_shafts = 0.6);
    let with = r.capture(&gpu, &w, &v, W, H).unwrap();
    with.save(out_dir().join("shafts.png")).unwrap();
    // Along the plain dark roof beam: how far neighbouring stretches differ.
    let c = v.proj_matrix(W as f32 / H as f32) * v.view_matrix() * Vec3::new(0.0, 6.5, -5.9).extend(1.0);
    let y = ((0.5 - c.y / c.w * 0.5) * H as f32) as u32;
    let run = |img: &RgbaImage| (100..W - 100).map(|x| mean(img, x..x + 2, y..y + 4)).collect::<Vec<_>>();
    let span = |r: &[f32]| r.iter().fold(0.0f32, |m, v| m.max(*v)) - r.iter().fold(255.0f32, |m, v| m.min(*v));
    assert!(span(&run(&without)) < 6.0, "{}", span(&run(&without)));
    assert!(span(&run(&with)) > 12.0, "{}", span(&run(&with)));
    // One sample a pixel reads its depth another way.
    change(&mut w, |e| (e.edge_samples, e.edge_filter) = (1, false));
    let one = r.capture(&gpu, &w, &v, W, H).unwrap();
    assert!((mean(&one, 0..W, 0..H) - mean(&with, 0..W, 0..H)).abs() < 2.0);
}

/// A shaken camera's picture moves, and the camera doesn't.
#[test]
fn a_shake_turns_the_view_it_is_on() {
    let mut w = world(json!([
        {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 1, 5]}, "Camera": {}}}
    ]));
    let calm = View::from_world(&w).unwrap();
    let e = w.find("cam").unwrap();
    w.set_json(e, "CameraShake", json!({"turn_deg": [0, 0, 5], "offset": [0.1, 0, 0]})).unwrap();
    let shaken = View::from_world(&w).unwrap();
    assert!((shaken.eye - calm.eye - Vec3::X * 0.1).length() < 1e-5);
    assert!((shaken.rotation.angle_between(calm.rotation).to_degrees() - 5.0).abs() < 1e-2);
}

/// Ground mist hides the foot of what stands in it and leaves its top, keeps out of its clear
/// round, moves with its drift, and takes the sky's light.
#[test]
fn mist_lies_low_and_drifts() {
    let Some(gpu) = gpu() else { return };
    let mut w = world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {
            "sky_zenith": [0.5, 0.5, 0.5], "sky_horizon": [0.5, 0.5, 0.5], "ambient_intensity": 1.0}}},
    ]));
    let ops: Vec<Op> = serde_json::from_value(json!([
        thing("floor", [0.0, 0.0, 0.0], json!({"shape": "plane", "size": [200, 200]}), [0.02, 0.02, 0.02], json!({})),
        thing("wall", [0.0, 5.0, -30.0], json!({"shape": "cube", "size": [80, 10, 1]}), [0.02, 0.02, 0.02], json!({})),
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    let mut r = Renderer::new(&gpu);
    let view = View::look_at(Vec3::new(0.0, 3.0, 12.0), Vec3::new(0.0, 3.0, -30.0), 40.0);
    let bare = r.capture(&gpu, &w, &view, W, H).unwrap();
    let mist = velay_core::Mist { density: 0.2, depth: 1.0, patches: 0.0, ..Default::default() };
    change(&mut w, |e| e.mist = Some(mist.clone()));
    let even = r.capture(&gpu, &w, &view, W, H).unwrap();
    let (foot, top) = (218..228, 60..100);
    assert!(
        mean(&even, 0..W, foot.clone()) > mean(&bare, 0..W, foot.clone()) + 40.0,
        "the wall's foot stands in mist: {} over {}",
        mean(&even, 0..W, foot.clone()),
        mean(&bare, 0..W, foot.clone())
    );
    assert!((mean(&even, 0..W, top.clone()) - mean(&bare, 0..W, top)).abs() < 1.5, "its top doesn't");

    // Clear all the way to the wall and past it: as if there were none.
    change(&mut w, |e| e.mist = Some(velay_core::Mist { clear: [0.0, 0.0, 180.0, 190.0], ..mist.clone() }));
    let clear = r.capture(&gpu, &w, &view, W, H).unwrap();
    assert!((mean(&clear, 0..W, foot.clone()) - mean(&bare, 0..W, foot)).abs() < 1.5, "the round is clear");

    // In banks, it is another picture some seconds on; with no drift, the same one.
    let mut later = |drift: [f32; 2]| {
        change(&mut w, |e| e.mist = Some(velay_core::Mist { patches: 1.0, drift, ..mist.clone() }));
        let mut at = |t: f64| {
            w.insert_resource(velay_core::Time { tick: (t * 60.0) as u64, dt: 1.0 / 60.0, elapsed: t });
            r.capture(&gpu, &w, &view, W, H).unwrap()
        };
        let (a, b) = (at(1.0), at(9.0));
        a.pixels().zip(b.pixels()).map(|(a, b)| (luma(&a.0) - luma(&b.0)).abs()).fold(0.0, f32::max)
    };
    assert!(later([1.0, 0.0]) > 10.0, "banks drift");
    assert_eq!(later([0.0, 0.0]), 0.0, "still air holds them");
}

/// Mist laid in the space of an entity goes where that goes: a whole scene turned and moved, with
/// the camera turned and moved as much, is the same picture.
#[test]
fn mist_lies_level_in_the_space_it_is_given() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut shot = |turn: glam::Quat, at: Vec3| {
        let mut w = world(json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.5, 0.5, 0.5], "sky_horizon": [0.5, 0.5, 0.5],
                "ground": [0.5, 0.5, 0.5], "ambient_intensity": 1.0}}},
        ]));
        let ops: Vec<Op> = serde_json::from_value(json!([
            {"op": "spawn", "name": "all", "components": {"Transform": {}}},
            thing("floor", [0.0, 0.0, 0.0], json!({"shape": "plane", "size": [200, 200]}), [0.02, 0.02, 0.02], json!({})),
            thing("wall", [0.0, 5.0, -30.0], json!({"shape": "cube", "size": [80, 10, 1]}), [0.02, 0.02, 0.02], json!({})),
        ]))
        .unwrap();
        apply_batch(&mut w, &ops).unwrap();
        let all = w.find("all").unwrap();
        w.insert(all, velay_core::Transform { translation: at, rotation: turn, ..Default::default() });
        for n in ["floor", "wall"] {
            let e = w.find(n).unwrap();
            w.insert(e, velay_core::Parent { entity: all });
        }
        change(&mut w, |e| {
            e.mist = Some(velay_core::Mist { density: 0.2, patches: 1.0, space: Some(all), ..Default::default() })
        });
        let mut v = View::look_at(Vec3::new(0.0, 3.0, 12.0), Vec3::new(0.0, 3.0, -30.0), 40.0);
        (v.eye, v.rotation) = (at + turn * v.eye, turn * v.rotation);
        r.capture(&gpu, &w, &v, W, H).unwrap()
    };
    let plain = shot(glam::Quat::IDENTITY, Vec3::ZERO);
    let swung = shot(glam::Quat::from_rotation_x(0.7) * glam::Quat::from_rotation_y(1.1), Vec3::new(4.0, -2.0, 7.0));
    let off =
        plain.pixels().zip(swung.pixels()).map(|(a, b)| (luma(&a.0) - luma(&b.0)).abs()).sum::<f32>() / (W * H) as f32;
    assert!(off < 1.0, "{off}");
}

/// Tufts bend away from whoever stands among them, wind or none, and those further off don't.
#[test]
fn grass_gives_where_someone_treads() {
    let Some(gpu) = gpu() else { return };
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0, "wind": {"strength": 0}}}}),
        json!({"op": "spawn", "components": {"Transform": {"rotation": [-60, 30, 0]}, "Light": {"intensity": 4}}}),
        thing("ground", [0.0, 0.0, 0.0], json!({"shape": "plane", "size": [20, 20]}), [0.3, 0.25, 0.2], json!({})),
        json!({"op": "spawn", "name": "hero", "components": {"Transform": {}}}),
    ];
    let (mut positions, mut indices) = (Vec::new(), Vec::new());
    for b in 0..7u32 {
        let (x, z) = ((b as f32 * 2.4).cos() * 0.07, (b as f32 * 2.4).sin() * 0.07);
        for k in 0..=8u32 {
            let y = k as f32 * 0.6 / 8.0;
            let w = 0.012 * (1.0 - k as f32 / 9.0);
            positions.extend([[x * (1.0 + y) - w, y, z * (1.0 + y)], [x * (1.0 + y) + w, y, z * (1.0 + y)]]);
            if k > 0 {
                let a = b * 18 + k * 2 - 2;
                indices.extend([a, a + 1, a + 3, a, a + 3, a + 2]);
            }
        }
    }
    let normals = vec![[0.0, 0.3, 1.0]; positions.len()];
    for i in 0..19 {
        for j in 0..9 {
            let at = [(i as f32 - 9.0) * 0.2, 0.0, (j as f32 - 4.0) * 0.2];
            let own = json!({"Sway": {"amount": 0.2, "flutter": 0},
                "MeshGeometry": {"positions": positions, "normals": normals, "indices": indices, "version": 1}});
            ops.push(thing(&format!("tuft {i} {j}"), at, json!({"shape": "cube"}), [0.15, 0.45, 0.08], own));
        }
    }
    let mut w = world(Value::Array(ops));
    let v = View::look_at(Vec3::new(0.0, 2.2, 3.4), Vec3::new(0.0, 0.2, 0.0), 45.0);
    let mut r = Renderer::new(&gpu);
    let stands = r.capture(&gpu, &w, &v, W, H).unwrap();
    let hero = w.find("hero").unwrap();
    w.insert(hero, velay_core::Treads { radius: 0.5, ..Default::default() });
    let trodden = r.capture(&gpu, &w, &v, W, H).unwrap();
    trodden.save(out_dir().join("treads.png")).unwrap();
    let moved = |a: &RgbaImage, b: &RgbaImage, x: std::ops::Range<u32>| {
        let n = x.len() as f32 * H as f32;
        x.flat_map(|x| (0..H).map(move |y| (x, y)))
            .map(|(x, y)| (luma(&a.get_pixel(x, y).0) - luma(&b.get_pixel(x, y).0)).abs())
            .sum::<f32>()
            / n
    };
    assert!(moved(&stands, &trodden, W * 2 / 5..W * 3 / 5) > 4.0);
    assert_eq!(moved(&stands, &trodden, 0..W / 6), 0.0, "far from it all stands as it did");
    // Gone on, it has left a track, which rises again.
    w.insert(hero, velay_core::Transform::from_xyz(0.0, 0.0, 30.0));
    let mut left = |ago: f32| {
        w.insert(hero, velay_core::Treads { radius: 0.5, recover: 2.0, trail: vec![[0.0, 0.0, 0.0, ago]] });
        moved(&stands, &r.capture(&gpu, &w, &v, W, H).unwrap(), W * 2 / 5..W * 3 / 5)
    };
    let (soon, later, last) = (left(0.2), left(1.5), left(2.0));
    assert!(soon > later && later > 0.0 && last == 0.0, "{soon} {later} {last}");
    // In a wind both at once, and nothing breaks.
    change(&mut w, |e| (e.wind.strength, e.wind.clock) = (1.0, 2.0));
    w.insert(hero, velay_core::Transform::default());
    let both = r.capture(&gpu, &w, &v, W, H).unwrap();
    both.save(out_dir().join("treads_wind.png")).unwrap();
    assert!(moved(&both, &trodden, 0..W / 6) > 1.0);
}

/// A tree doesn't lie down for someone who walks by, nor a sash for the one who wears it.
#[test]
fn trees_and_ones_own_clothes_are_not_trodden() {
    let Some(gpu) = gpu() else { return };
    let (tall, belt) =
        (json!({"shape": "cylinder", "radius": 0.1, "height": 4}), json!({"shape": "cube", "size": [0.1, 0.8, 0.1]}));
    let mut own =
        thing("sash", [0.1, 0.5, 0.0], belt, [0.8, 0.1, 0.1], json!({"Sway": {"amount": 0.1, "height": 0.4}}));
    own["components"]["Parent"] = json!({"entity": "hero"});
    let mut w = world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0, "wind": {"strength": 0}}}},
        {"op": "spawn", "components": {"Transform": {"rotation": [-60, 30, 0]}, "Light": {"intensity": 4}}},
        {"op": "spawn", "name": "hero", "components": {"Transform": {}}},
        thing("tree", [0.4, 0.0, 0.0], tall, [0.3, 0.2, 0.1], json!({"Sway": {"amount": 0.03}})),
        own,
    ]));
    let v = View::look_at(Vec3::new(0.0, 1.5, 7.0), Vec3::new(0.0, 1.2, 0.0), 45.0);
    let mut r = Renderer::new(&gpu);
    let before = r.capture(&gpu, &w, &v, W, H).unwrap();
    let hero = w.find("hero").unwrap();
    w.insert(hero, velay_core::Treads { radius: 0.3, ..Default::default() });
    assert_eq!(before.as_raw(), r.capture(&gpu, &w, &v, W, H).unwrap().as_raw());
}
