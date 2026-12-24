//! Lights given as a lamp maker or a photographer would: real units, colour temperatures, glowing
//! rectangles, measured profiles and cookies.

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::World;
use velay_render::{Renderer, View};

const SIZE: (u32, u32) = (360, 240);

/// A dark room: a pale floor and back wall, with a ball, a box and a glossy ball on the floor.
fn room(lights: &[Value], env: Value) -> World {
    let mut e = json!({"sky_zenith": [0, 0, 0], "sky_horizon": [0, 0, 0], "ground": [0, 0, 0], "ambient_intensity": 0.0, "bloom": 0.0, "fog_density": 0.0});
    e.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
    let mesh = |shape: Value, material: Value| json!({"mesh": shape, "material": material});
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": e}}),
        json!({"op": "spawn", "name": "floor", "components": {"MeshRenderer": mesh(json!({"shape": "plane", "size": [20, 20]}), json!({"base_color": [0.6, 0.6, 0.6, 1], "roughness": 0.35}))}}),
        json!({"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [0, 2, -3]}, "MeshRenderer": mesh(json!({"shape": "cube", "size": [20, 8, 0.2]}), json!({"base_color": [0.6, 0.6, 0.6, 1], "roughness": 0.9}))}}),
        json!({"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [-0.9, 0.4, 0]}, "MeshRenderer": mesh(json!({"shape": "sphere", "radius": 0.4}), json!({"base_color": [0.8, 0.8, 0.8, 1], "roughness": 0.8}))}}),
        json!({"op": "spawn", "name": "chrome", "components": {"Transform": {"translation": [0.9, 0.4, 0]}, "MeshRenderer": mesh(json!({"shape": "sphere", "radius": 0.4}), json!({"base_color": [0.9, 0.9, 0.9, 1], "metallic": 1, "roughness": 0.15}))}}),
        json!({"op": "spawn", "name": "post", "components": {"Transform": {"translation": [0, 0.5, -0.4]}, "MeshRenderer": mesh(json!({"shape": "cube", "size": [0.2, 1.0, 0.2]}), json!({"base_color": [0.7, 0.4, 0.2, 1]}))}}),
    ];
    for (i, l) in lights.iter().enumerate() {
        ops.push(json!({"op": "spawn", "name": format!("light{i}"), "components": l}));
    }
    world_of(Value::Array(ops))
}

fn shot(r: &mut Renderer, gpu: &velay_render::Gpu, w: &World) -> RgbaImage {
    let v = View::look_at(Vec3::new(0.0, 1.7, 4.2), Vec3::new(0.0, 0.7, 0.0), 50.0);
    r.capture(gpu, w, &v, SIZE.0, SIZE.1).unwrap()
}

fn bright(img: &RgbaImage, area: [u32; 4]) -> f32 {
    mean(img, area).iter().sum::<f32>() / 3.0
}

#[test]
fn a_glowing_rectangle_lights_softly_and_is_seen_in_what_shines() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let rect = |size: [f32; 2], intensity: f32, turn: [f32; 3], shadows: bool| {
        room(
            &[
                json!({"Transform": {"translation": [0, 2.6, 1.0], "rotation": turn}, "Light": {"kind": "rect", "size": size, "intensity": intensity, "range": 12, "cast_shadows": shadows}}),
            ],
            json!({}),
        )
    };
    let down = [-80.0, 0.0, 0.0];
    let square = shot(&mut r, &gpu, &rect([1.0, 1.0], 8.0, down, true));
    let strip = shot(&mut r, &gpu, &rect([4.0, 0.25], 8.0, down, true));
    let bare = shot(&mut r, &gpu, &rect([1.0, 1.0], 8.0, down, false));
    let away = shot(&mut r, &gpu, &rect([1.0, 1.0], 8.0, [90.0, 0.0, 0.0], true));
    let tiny = shot(&mut r, &gpu, &rect([0.05, 0.05], 8.0 * 400.0, down, true));
    // A small rectangle far off is a point light of the same candela on its axis.
    let point = shot(
        &mut r,
        &gpu,
        &room(
            &[
                json!({"Transform": {"translation": [0, 2.6, 1.0], "rotation": down}, "Light": {"kind": "spot", "spot_angle_deg": 85, "unit": "candela", "intensity": 8000, "range": 12}}),
            ],
            json!({}),
        ),
    );
    sheet(&[square.clone(), strip, bare.clone(), away.clone(), tiny.clone(), point.clone()], 3)
        .save(out_dir().join("lights_rect.png"))
        .unwrap();
    let floor = [165, 190, 195, 215];
    assert!(bright(&square, floor) > 60.0, "{}", bright(&square, floor));
    assert!(bright(&away, floor) < 3.0, "its back gives no light: {}", bright(&away, floor));
    let (a, b) = (bright(&tiny, floor), bright(&point, floor));
    assert!((a - b).abs() < 14.0, "{a} {b}");
    // Shadows only ever take light away.
    let gone = square.as_raw().iter().zip(bare.as_raw()).filter(|(s, b)| **s > b.saturating_add(3)).count();
    assert!(gone < 200, "{gone} channels brighter with shadows");
    assert!(bright(&bare, [0, 100, 360, 240]) > bright(&square, [0, 100, 360, 240]) + 1.0);
}

#[test]
fn real_units_and_colour_temperatures_agree_with_each_other() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut lamp = |light: Value| {
        let mut l = json!({"kind": "point", "range": 30});
        l.as_object_mut().unwrap().extend(light.as_object().unwrap().clone());
        shot(&mut r, &gpu, &room(&[json!({"Transform": {"translation": [0, 2.5, 1.5]}, "Light": l})], json!({})))
    };
    let candela = lamp(json!({"unit": "candela", "intensity": 3000}));
    let lumen = lamp(json!({"unit": "lumen", "intensity": 3000.0 * 4.0 * std::f32::consts::PI}));
    let floor = [100, 190, 260, 230];
    assert!((bright(&candela, floor) - bright(&lumen, floor)).abs() < 1.0);
    let warm = lamp(json!({"unit": "candela", "intensity": 3000, "kelvin": 2700}));
    let cool = lamp(json!({"unit": "candela", "intensity": 3000, "kelvin": 10000}));
    let (w, c) = (mean(&warm, floor), mean(&cool, floor));
    assert!(w[0] > w[2] * 1.3 && c[2] > c[0] * 1.05, "{w:?} {c:?}");
}

#[test]
fn profiles_and_cookies_shape_the_light() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("lights_project");
    std::fs::create_dir_all(&dir).unwrap();
    // A lamp with a narrow beam and a ring of spill.
    let mut ies = String::from("IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 19 1 1 2 0 0 0\n1 1 60\n");
    (0..19).for_each(|i| ies += &format!("{} ", i * 5));
    ies += "\n0\n";
    for i in 0..19 {
        let a = i as f32 * 5.0;
        ies += &format!(
            "{} ",
            if a < 15.0 {
                1000.0
            } else if (35.0..45.0).contains(&a) {
                500.0
            } else {
                20.0
            }
        );
    }
    std::fs::write(dir.join("ring.ies"), ies).unwrap();
    // A window: four panes, one of them red.
    let window = RgbaImage::from_fn(128, 128, |x, y| {
        let bar = |v: u32| !(8..120).contains(&v) || (60..68).contains(&v);
        match (bar(x) || bar(y), x < 64 && y < 64) {
            (true, _) => image::Rgba([0, 0, 0, 255]),
            (_, true) => image::Rgba([255, 60, 40, 255]),
            _ => image::Rgba([255; 4]),
        }
    });
    window.save(dir.join("window.png")).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let at_wall = json!({"translation": [0, 2.0, 1.5], "rotation": [0, 0, 0]});
    let mut take =
        |light: Value, at: Value| shot(&mut r, &gpu, &room(&[json!({"Transform": at, "Light": light})], json!({})));
    let plain = take(json!({"kind": "spot", "intensity": 60, "spot_angle_deg": 50, "range": 20}), at_wall.clone());
    let ring = take(
        json!({"kind": "spot", "intensity": 60, "spot_angle_deg": 50, "range": 20, "profile": "ring.ies"}),
        at_wall.clone(),
    );
    let slide = take(
        json!({"kind": "spot", "intensity": 60, "spot_angle_deg": 25, "range": 20, "cookie": "window.png"}),
        at_wall.clone(),
    );
    let round = take(json!({"kind": "point", "intensity": 40, "range": 20, "cookie": "window.png"}), at_wall);
    let sun =
        take(json!({"intensity": 3, "cookie": "window.png", "cookie_size": 1.5}), json!({"rotation": [-60, 20, 0]}));
    let none = take(json!({"intensity": 3}), json!({"rotation": [-60, 20, 0]}));
    sheet(&[plain, ring, slide.clone(), round, sun.clone(), none.clone()], 3)
        .save(out_dir().join("lights_masks.png"))
        .unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    // The red pane is the picture's upper left, and lands there on the wall.
    let reddest = (0..SIZE.0 * 120)
        .map(|i| (i % SIZE.0, i / SIZE.0))
        .max_by_key(|&(x, y)| slide.get_pixel(x, y)[0] as i32 - slide.get_pixel(x, y)[2] as i32)
        .unwrap();
    assert!(reddest.0 < SIZE.0 / 2, "{reddest:?}");
    assert!(bright(&sun, [0, 180, 360, 240]) < bright(&none, [0, 180, 360, 240]) - 5.0);
    let mut lost = |light: Value| {
        shot(&mut r, &gpu, &room(&[json!({"Light": light})], json!({})));
        r.asset_errors().join("\n")
    };
    assert!(lost(json!({"kind": "point", "profile": "gone.ies"})).contains("gone.ies"));
    assert!(lost(json!({"cookie": "gone.png"})).contains("gone.png"));
}

#[test]
fn a_broken_mask_stays_named_and_a_changed_one_is_read_again() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("masks_project");
    std::fs::create_dir_all(&dir).unwrap();
    let paint = |c: [u8; 3]| {
        RgbaImage::from_pixel(8, 8, image::Rgba([c[0], c[1], c[2], 255])).save(dir.join("pane.png")).unwrap()
    };
    paint([255, 255, 255]);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let lamp = |x: f32, cookie: &str| json!({"Transform": {"translation": [x, 2, 2]}, "Light": {"kind": "point", "intensity": 20, "range": 20, "cookie": cookie}});
    let env = || json!({});
    shot(&mut r, &gpu, &room(&[lamp(-1.0, "typo.png")], env()));
    assert!(r.asset_errors().join("\n").contains("typo.png"));
    // Another light's mask comes, and goes: the broken one is still broken.
    let both = room(&[lamp(-1.0, "typo.png"), lamp(1.0, "pane.png")], env());
    let white = shot(&mut r, &gpu, &both);
    assert!(r.asset_errors().join("\n").contains("typo.png"), "{:?}", r.asset_errors());
    assert_eq!(shot(&mut r, &gpu, &both), white);
    // The file is saved again.
    std::thread::sleep(std::time::Duration::from_millis(20));
    paint([255, 0, 0]);
    let red = shot(&mut r, &gpu, &both);
    let floor = [0, 180, 360, 240];
    assert!(mean(&red, floor)[2] < mean(&white, floor)[2] - 5.0);
    // No light names the broken one any more.
    shot(&mut r, &gpu, &room(&[lamp(1.0, "pane.png")], env()));
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
}
