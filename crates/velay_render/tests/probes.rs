//! Baked bounce light (`LightProbes`): what the bake works out, and what it does to a picture.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{LightProbes, Op, World, ops::apply_batch};
use velay_render::{BakeSettings, ProbeGrid, Renderer, View, bake_probes};

fn world(ops: Value) -> World {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn cube(at: [f32; 3], size: [f32; 3], color: [f32; 3]) -> Value {
    json!({"op": "spawn", "components": {"Transform": {"translation": at},
        "MeshRenderer": {"mesh": {"shape": "cube", "size": size}, "material": {"base_color": [color[0], color[1], color[2], 1], "roughness": 0.9}}}})
}

/// A room 6 m wide, 4 deep and 3 high, open to the camera (+z), its left wall red, its right
/// green, lit by the sun through a hole in the roof.
fn room() -> World {
    let white = [0.8, 0.8, 0.8];
    world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.3, 0.45, 0.8], "sky_horizon": [0.6, 0.7, 0.9], "ambient_intensity": 0.6, "bloom": 0}}},
        {"op": "spawn", "name": "sun", "components": {"Transform": {"rotation": [-75, 0, 0]}, "Light": {"intensity": 6}}},
        {"op": "spawn", "name": "light", "components": {"Transform": {"translation": [0, 1.5, 0]}, "LightProbes": {"size": [5.6, 2.8, 3.8], "spacing": 0.7}}},
        cube([0.0, -0.1, 0.0], [6.4, 0.2, 4.4], white),
        cube([0.0, 1.5, -2.1], [6.4, 3.0, 0.2], white),
        cube([-3.1, 1.5, 0.0], [0.2, 3.0, 4.4], [0.8, 0.08, 0.06]),
        cube([3.1, 1.5, 0.0], [0.2, 3.0, 4.4], [0.08, 0.6, 0.1]),
        cube([-2.0, 3.1, 0.0], [2.4, 0.2, 4.4], white),
        cube([2.0, 3.1, 0.0], [2.4, 0.2, 4.4], white),
        cube([1.2, 0.5, 0.2], [0.8, 1.0, 0.8], white),
        cube([-1.4, 0.75, -0.6], [0.7, 1.5, 0.7], white),
    ]))
}

fn bake(w: &World, settings: BakeSettings) -> ProbeGrid {
    let (e, p) = w.view::<LightProbes>().iter().next().map(|(e, p)| (e, p.clone())).unwrap();
    let c = w.get::<velay_core::Transform>(e).map_or(Vec3::ZERO, |t| t.translation);
    bake_probes(w, None, &p, c, settings, &|_| false).unwrap()
}

/// Under a sky of one even colour with nothing much in the way, every direction receives that
/// colour: the sums that turn rays into light add up.
#[test]
fn an_even_sky_lights_every_side_alike() {
    let w = world(json!([
        {"op": "spawn", "components": {"Environment": {"sky_zenith": [0.5, 0.6, 0.7], "sky_horizon": [0.5, 0.6, 0.7], "ground": [0.5, 0.6, 0.7], "ambient_intensity": 1.0}}},
        {"op": "spawn", "components": {"LightProbes": {"size": [4, 4, 4], "spacing": 2}}},
        cube([0.0, -60.0, 0.0], [0.1, 0.1, 0.1], [1.0, 1.0, 1.0]),
    ]));
    let g = bake(&w, BakeSettings::default());
    for n in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z] {
        let l = g.at(Vec3::new(0.3, 0.2, -0.4), n);
        assert!((l - Vec3::new(0.5, 0.6, 0.7)).abs().max_element() < 0.01, "{n}: {l}");
    }
    assert_eq!(g.buried, 0);
}

#[test]
fn walls_lend_their_colour_and_shut_places_are_dark() {
    let w = room();
    let g = bake(&w, BakeSettings::default());
    // By the red wall, light coming from it is red; by the green one, green.
    let (red, green) = (g.at(Vec3::new(-2.4, 1.0, 0.0), Vec3::NEG_X), g.at(Vec3::new(2.4, 1.0, 0.0), Vec3::X));
    assert!(red.x > red.y * 2.0, "{red}");
    assert!(green.y > green.x * 1.5, "{green}");
    // The same every time, whatever the threads did, and through the file.
    assert_eq!(g, bake(&w, BakeSettings::default()));
    let back = ProbeGrid::from_bytes(&g.to_bytes()).unwrap();
    assert_eq!((back.counts, &back.light), (g.counts, &g.light));
    assert!(ProbeGrid::from_bytes(&g.to_bytes()[..100]).is_err());

    // A closed box: no light gets in.
    let mut ops = vec![
        json!({"op": "spawn", "components": {"Environment": {"ambient_intensity": 1.0}}}),
        json!({"op": "spawn", "components": {"Light": {"intensity": 5}, "Transform": {"rotation": [-60, 20, 0]}}}),
        json!({"op": "spawn", "components": {"LightProbes": {"size": [2, 2, 2], "spacing": 1}}}),
    ];
    for a in 0..3 {
        for s in [-1.0f32, 1.0] {
            let (mut at, mut size) = ([0.0; 3], [4.4f32; 3]);
            at[a] = s * 2.0;
            size[a] = 0.2;
            ops.push(cube(at, size, [0.9; 3]));
        }
    }
    let dark = bake(&world(Value::Array(ops)), BakeSettings::default());
    let l = dark.at(Vec3::ZERO, Vec3::Y);
    assert!(l.max_element() < 1e-3, "light inside a sealed box: {l}");
}

#[test]
fn a_picture_shows_the_bounce() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_probes_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut w = room();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let v = View::look_at(Vec3::new(0.0, 1.5, 7.2), Vec3::new(0.0, 1.4, 0.0), 40.0);
    let flat = r.capture(&gpu, &w, &v, 960, 600).unwrap();
    flat.save(out_dir().join("room_flat.png")).unwrap();
    let t = std::time::Instant::now();
    let g = bake(&w, BakeSettings::default());
    eprintln!("{} probes in {:?}, {} buried", g.light.len(), t.elapsed(), g.buried);
    std::fs::write(dir.join("room.probes"), g.to_bytes()).unwrap();
    let e = w.find("light").unwrap();
    let mut p = w.get::<LightProbes>(e).unwrap();
    p.asset = "room.probes".into();
    w.insert(e, p.clone());
    let lit = r.capture(&gpu, &w, &v, 960, 600).unwrap();
    lit.save(out_dir().join("room_baked.png")).unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    // The white back wall, near each side wall.
    let near = |img: &image::RgbaImage, x: f32| {
        let c = v.proj_matrix(1.6) * v.view_matrix() * Vec3::new(x, 1.6, -2.0).extend(1.0);
        let q = img.get_pixel(((c.x / c.w * 0.5 + 0.5) * 960.0) as u32, ((0.5 - c.y / c.w * 0.5) * 600.0) as u32).0;
        q.map(|v| v as f32)
    };
    let (l, r2) = (near(&lit, -2.7), near(&lit, 2.7));
    assert!(l[0] / l[1] > r2[0] / r2[1] * 1.15, "red side {l:?}, green side {r2:?}");
    let (fl, fr) = (near(&flat, -2.7), near(&flat, 2.7));
    assert!((fl[0] / fl[1] - fr[0] / fr[1]).abs() < 0.02, "without probes both ends are lit alike");

    // A missing file is reported, and the world draws as it does without.
    p.asset = "gone.probes".into();
    w.insert(e, p);
    let gone = r.capture(&gpu, &w, &v, 960, 600).unwrap();
    assert!(r.asset_errors().iter().any(|e| e.contains("gone.probes")));
    assert_eq!(gone.as_raw(), flat.as_raw());
    std::fs::remove_dir_all(&dir).ok();
}

/// A lamp over a floor in a closed box, as its probes have it at the box's middle, from below.
fn boxed(light: Value) -> Vec3 {
    let grey = [0.7, 0.7, 0.7];
    let mut lamp = json!({"range": 12, "intensity": 20});
    lamp.as_object_mut().unwrap().extend(light.as_object().unwrap().clone());
    let w = world(json!([
        {"op": "spawn", "components": {"Environment": {"ambient_intensity": 0.0}}},
        {"op": "spawn", "components": {"Transform": {"translation": [0, 3.5, 0], "rotation": [-90, 0, 0]}, "Light": lamp}},
        {"op": "spawn", "components": {"Transform": {"translation": [0, 2, 0]}, "LightProbes": {"size": [2, 2, 2], "spacing": 1}}},
        cube([0.0, -0.1, 0.0], [6.0, 0.2, 6.0], grey),
        cube([0.0, 4.1, 0.0], [6.0, 0.2, 6.0], grey),
        cube([-3.0, 2.0, 0.0], [0.2, 4.0, 6.0], grey),
        cube([3.0, 2.0, 0.0], [0.2, 4.0, 6.0], grey),
        cube([0.0, 2.0, -3.0], [6.0, 4.0, 0.2], grey),
        cube([0.0, 2.0, 3.0], [6.0, 4.0, 0.2], grey),
    ]));
    let (e, p) = w.view::<LightProbes>().iter().next().map(|(e, p)| (e, p.clone())).unwrap();
    let at = w.get::<velay_core::Transform>(e).unwrap().translation;
    let settings = BakeSettings { rays: 256, ..Default::default() };
    let dir = out_dir().join("bake_masks");
    bake_probes(&w, Some(&dir), &p, at, settings, &|_| false).unwrap().at(at, Vec3::NEG_Y)
}

#[test]
fn a_lamps_mask_shapes_its_bounce_light_and_one_below_nothing_is_off() {
    let dir = out_dir().join("bake_masks");
    std::fs::create_dir_all(&dir).unwrap();
    // Red on the left half, black on the right.
    image::RgbaImage::from_fn(64, 64, |x, _| image::Rgba([if x < 32 { 255 } else { 0 }, 0, 0, 255]))
        .save(dir.join("half.png"))
        .unwrap();
    for kind in ["spot", "point"] {
        let open = boxed(json!({"kind": kind}));
        let half = boxed(json!({"kind": kind, "cookie": "half.png"}));
        assert!(open.min_element() > 0.05, "{open}");
        assert!(half.y < open.y * 0.01 && half.x > open.x * 0.2 && half.x < open.x * 0.8, "{kind}: {half} of {open}");
    }
    let sun = boxed(json!({"kind": "point", "intensity": -5}));
    assert_eq!(sun, Vec3::ZERO);
}

/// Glass in the roof, a stand-in for the whole room seen from afar and a card that turns to the camera are
/// nothing to the light inside.
#[test]
fn what_light_passes_and_what_is_not_there_from_near_by_is_left_out() {
    let w = room();
    let mut more = room();
    let ops = json!([
        {"op": "spawn", "name": "pane", "components": {"Transform": {"translation": [0, 3.1, 0]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [1.6, 0.02, 4.4]}, "material": {"surface": {"glass": {}}}}}},
        {"op": "spawn", "name": "afar", "components": {"Transform": {}, "DrawDistance": {"from": 40}}},
        {"op": "spawn", "name": "block", "components": {"Parent": {"entity": "afar"}, "Transform": {"translation": [0, 1.5, 0]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [6, 2.9, 4]}}}},
        {"op": "spawn", "name": "card", "components": {"Transform": {"translation": [0, 1, 0]}, "Billboard": {},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [2, 2, 0.1]}}}},
    ]);
    apply_batch(&mut more, &serde_json::from_value::<Vec<Op>>(ops).unwrap()).unwrap();
    assert_eq!(bake(&w, BakeSettings::default()), bake(&more, BakeSettings::default()));
}
