//! `impostor.bake`: a thing's stand-in from far off looks as the thing does there, for a card.

use base64::Engine as _;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_server::{Engine, Project};

fn engine(name: &str) -> (Engine, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("velay_impostor_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let p = Project::create(&dir, "t").unwrap();
    let game = velay_core::Game { name: "t", setup: |w| velay_sim::setup(w), schedule: velay_sim::schedule };
    (Engine::new(game, Some(p)).unwrap(), dir)
}

fn apply(e: &Engine, ops: Value) {
    e.call("world.apply_ops", json!({"ops": ops})).unwrap();
}

fn picture(e: &Engine, eye: [f32; 3], at: [f32; 3], fov: f32) -> RgbaImage {
    let cameras = json!([{"eye": eye, "target": at, "fov": fov}]);
    let r = e.call("view.capture", json!({"cameras": cameras, "width": 192, "height": 144})).unwrap();
    let png = base64::engine::general_purpose::STANDARD.decode(r["images"][0]["png_base64"].as_str().unwrap()).unwrap();
    image::load_from_memory(&png).unwrap().to_rgba8()
}

/// How far apart two pictures are, a channel of a pixel on average, once each is looked at from as far as
/// makes a block of four by four one spot.
fn apart(a: &RgbaImage, b: &RgbaImage) -> f32 {
    let small = |i: &RgbaImage| {
        image::imageops::resize(i, i.width() / 4, i.height() / 4, image::imageops::FilterType::Triangle)
    };
    let (a, b) = (small(a), small(b));
    let sum: f32 = a.pixels().zip(b.pixels()).flat_map(|(p, q)| (0..3).map(|c| p[c].abs_diff(q[c]) as f32)).sum();
    sum / (a.width() * a.height() * 3) as f32
}

fn beside(name: &str, pictures: &[&RgbaImage]) {
    let dir = std::env::temp_dir().join("velay_render_tests");
    std::fs::create_dir_all(&dir).unwrap();
    let w = pictures[0].width();
    let mut out = RgbaImage::new(w * pictures.len() as u32, pictures[0].height());
    for (i, p) in pictures.iter().enumerate() {
        image::imageops::replace(&mut out, *p, (i as u32 * w) as i64, 0);
    }
    out.save(dir.join(format!("{name}.png"))).unwrap();
}

/// A house of several parts, turned and to one side, on open ground under a sun.
fn village(e: &Engine) {
    let part = |name: &str, at: [f32; 3], mesh: Value, material: Value| {
        json!({"op": "spawn", "name": name, "components": {"Transform": {"translation": at}, "Parent": {"entity": "house"},
            "MeshRenderer": {"mesh": mesh, "material": material}}})
    };
    apply(
        e,
        json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {}}},
            {"op": "spawn", "name": "sun", "components": {"Transform": {"rotation": [-40, 50, 0]}, "Light": {"intensity": 3}}},
            {"op": "spawn", "name": "ground", "components": {"Transform": {},
                "MeshRenderer": {"mesh": {"shape": "plane", "size": [600, 600]}, "material": {"base_color": [0.3, 0.4, 0.2, 1]}}}},
            {"op": "spawn", "name": "house", "components": {"Transform": {"translation": [6, 0, -4], "rotation": [0, 20, 0]}}},
            part("walls", [0.0, 1.5, 0.0], json!({"shape": "cube", "size": [5.4, 3, 4]}), json!({"base_color": [0.8, 0.7, 0.55, 1]})),
            part("roof", [0.0, 4.0, 0.0], json!({"shape": "cone", "radius": 2.8, "height": 2}), json!({"base_color": [0.6, 0.15, 0.1, 1]})),
            part("window", [1.5, 1.6, 2.02], json!({"shape": "cube", "size": [1, 1, 0.1]}), json!({"base_color": [0, 0, 0, 1], "emissive": [3, 2, 0.6]})),
            part("post", [-4.0, 1.5, 1.0], json!({"shape": "cylinder", "radius": 0.15, "height": 3}), json!({"base_color": [0.1, 0.1, 0.5, 1]})),
        ]),
    );
}

#[test]
fn a_house_far_off_is_a_card_that_looks_like_it() {
    let (e, dir) = engine("house");
    village(&e);
    let r = match e.call("impostor.bake", json!({"entity": "house"})) {
        Err(err) if format!("{err:#}").contains("no GPU") => return,
        r => r.unwrap(),
    };
    assert_eq!(
        (r["asset"].as_str(), r["stand_in"].as_str()),
        (Some("assets/impostors/house-12x4.glb"), Some("house_far"))
    );
    assert!(r["triangles"].as_u64().unwrap() <= 24, "{r}");
    let from = r["from"].as_f64().unwrap() as f32;
    assert!((40.0..150.0).contains(&from), "{r}");

    let only = |thing: f32, card: f32| {
        apply(
            &e,
            json!([
                {"op": "set", "entity": "house", "component": "DrawDistance", "value": {"to": thing, "fade": 0}},
                {"op": "set", "entity": "house_far", "component": "DrawDistance", "value": {"from": card, "fade": 0}},
            ]),
        );
    };
    let at = [6.0f32, 1.5, -4.0];
    let mut sum = 0.0;
    // From all round, level and from above, on the way between two pictures and right at one.
    for (k, (deg, up)) in
        [(20.0f32, 2.0f32), (65.0, 3.0), (140.0, 30.0), (215.0, 60.0), (307.0, 14.0)].iter().enumerate()
    {
        let (s, c) = deg.to_radians().sin_cos();
        let eye = [at[0] + s * from * 1.1, *up, at[2] + c * from * 1.1];
        let fov = 6.0;
        only(1e6, 1e6);
        let real = picture(&e, eye, at, fov);
        only(0.01, 1e6);
        let gone = picture(&e, eye, at, fov);
        only(0.01, 0.01);
        let card = picture(&e, eye, at, fov);
        beside(&format!("impostor_house_{k}"), &[&real, &card, &gone]);
        let (off, all) = (apart(&real, &card), apart(&real, &gone));
        println!("{deg}: {off} of {all}");
        assert!(all > 2.0, "the house is in the picture from {deg} degrees");
        sum += off / all / 5.0;
        // (About halfway between two pictures both are there.)
        assert!(off < all * 0.55, "from {deg} degrees the card is {off} off, and nothing at all {all}");
    }
    assert!(sum < 0.32, "the cards are {sum} of the way to nothing at all");
    // A ray meets the card that is seen from where it starts, and it counts as the whole house does.
    only(0.01, 0.01);
    let mut w = e.trunk().world.clone();
    w.insert_resource(velay_core::AssetRoot(dir.clone()));
    for deg in [10.0f32, 100.0, 200.0, 290.0] {
        let (s, c) = deg.to_radians().sin_cos();
        let middle = velay_core::glam::Vec3::from(at);
        let way = velay_core::glam::Vec3::new(s, 0.05, c).normalize();
        let hit = velay_sim::pick::raycast(&w, velay_sim::pick::Ray { origin: middle + way * 100.0, dir: -way }, 1e3);
        let hit = hit.expect("the ray hits something");
        assert_eq!(w.name(hit.entity), Some("house_far"), "from {deg}");
        assert!(
            (hit.distance - 100.0).abs() < 1.5 && velay_core::glam::Vec3::from(hit.normal).dot(way) > 0.9,
            "from {deg}: {hit:?}"
        );
    }
    // Its shadow is the thing's own, and falls neither on itself nor away from its foot.
    // Nor with the sun low and to one side; and snow lies on the roof and not on the walls.
    let low = json!({"op": "patch", "entity": "sun", "component": "Transform", "value": {"rotation": [-8, 80, 0]}});
    let snow = json!({"op": "spawn", "name": "winter", "components": {"Weather": {"lying": 1}}});
    let day = json!({"op": "patch", "entity": "sun", "component": "Transform", "value": {"rotation": [-40, 50, 0]}});
    let none = json!([]);
    let (low, snow) = (json!([low]), json!([day, snow]));
    let shots =
        [(50.0f32, 25.0f32, &none), (230.0, 25.0, &none), (140.0, 25.0, &none), (20.0, 6.0, &low), (20.0, 15.0, &snow)];
    for (k, (deg, up, first)) in shots.iter().enumerate() {
        apply(&e, (*first).clone());
        let (s, c) = deg.to_radians().sin_cos();
        let eye = [at[0] + s * 30.0, *up, at[2] + c * 30.0];
        only(1e6, 1e6);
        let real = picture(&e, eye, at, 28.0);
        only(0.01, 0.01);
        let card = picture(&e, eye, at, 28.0);
        only(0.01, 1e6);
        let gone = picture(&e, eye, at, 28.0);
        beside(&format!("impostor_shadow_{k}"), &[&real, &card, &gone]);
        let (off, all) = (apart(&real, &card), apart(&real, &gone));
        println!("shadow {deg}: {off} of {all}");
        // (White on white, the snowed-on house doesn't stand out much itself.)
        assert!(
            off < all * if k == 4 { 0.5 } else { 0.35 },
            "from {deg} degrees the card and its shadow are {off} off, and nothing at all {all}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A wood's trees each get theirs, and what is asked wrongly is told so.
#[test]
fn a_wood_is_baked_once_for_all_its_trees() {
    let (e, dir) = engine("wood");
    apply(
        &e,
        json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {}}},
            {"op": "spawn", "name": "sun", "components": {"Transform": {"rotation": [-40, 50, 0]}, "Light": {"intensity": 3}}},
            {"op": "spawn", "name": "hill", "components": {"Transform": {}, "Terrain": {"size": [400, 400]}}},
            {"op": "spawn", "name": "grove", "components": {"Transform": {"scale": [2, 2, 2]}}},
            {"op": "spawn", "name": "wood", "components": {"Transform": {"translation": [0, 0, -150]}, "Scatter": {"area": [60, 20], "count": 40, "seed": 3},
                "DrawDistance": {"to": 400, "fade": 5},
                "MeshRenderer": {"mesh": {"shape": "cone", "radius": 1, "height": 4}, "material": {"base_color": [0.1, 0.4, 0.1, 1]}}}},
        ]),
    );
    let fails = |p: Value, with: &str| {
        let err = format!("{:#}", e.call("impostor.bake", p.clone()).unwrap_err());
        assert!(err.contains(with), "{p}: {err}");
    };
    fails(json!({}), "entity");
    fails(json!({"entity": "nobody"}), "nobody");
    fails(json!({"entity": "wood", "around": 100}), "around is a whole number from 4 to 32");
    fails(json!({"entity": "wood", "around": 32, "size": 512}), "a texture holds 8192");
    fails(json!({"entity": "wood", "from": 0}), "above 0");
    fails(json!({"entity": "hill"}), "ground");
    fails(json!({"entity": "grove"}), "nothing to take a picture of");
    let bake = |p: Value| match e.call("impostor.bake", p) {
        Err(err) if format!("{err:#}").contains("no GPU") => None,
        r => Some(r.unwrap()),
    };
    let Some(r) = bake(json!({"entity": "wood"})) else { return };
    fails(json!({"entity": "wood", "from": 500}), "drawn only to 400 m");
    fails(json!({"entity": "wood_far"}), "stand-in of another");
    let from = r["from"].as_f64().unwrap();
    let get = |name: &str, c: &str| {
        let w = &e.trunk().world;
        w.get_json(w.find(name).unwrap(), c).unwrap()
    };
    let range = |name: &str| get(name, "DrawDistance");
    assert_eq!(range("wood")["to"].as_f64(), Some(from));
    assert_eq!((range("wood_far")["from"].as_f64(), range("wood_far")["to"].as_f64()), (Some(from), Some(400.0)));
    assert_eq!(
        (get("wood_far", "Scatter"), get("wood_far", "Transform")),
        (get("wood", "Scatter"), get("wood", "Transform"))
    );
    let (eye, at) = ([0.0, 12.0, 0.0], [0.0, 1.0, -150.0]);
    let cards = picture(&e, eye, at, 6.0);
    apply(
        &e,
        json!([
            {"op": "patch", "entity": "wood", "component": "DrawDistance", "value": {"to": 390}},
            {"op": "patch", "entity": "wood_far", "component": "DrawDistance", "value": {"from": 390}},
        ]),
    );
    let trees = picture(&e, eye, at, 6.0);
    apply(&e, json!([{"op": "patch", "entity": "wood", "component": "DrawDistance", "value": {"to": 1}}]));
    let none = picture(&e, eye, at, 6.0);
    beside("impostor_wood", &[&trees, &cards, &none]);
    let (off, all) = (apart(&trees, &cards), apart(&trees, &none));
    println!("wood: {off} of {all}");
    assert!(all > 1.0 && off < all * 0.35, "the wood of cards is {off} off, and none at all {all}");
    // Baked again it is the same stand-in, where it was.
    let again = bake(json!({"entity": "wood", "around": 8, "above": 1})).unwrap();
    assert_eq!((again["from"].as_f64(), again["views"].as_u64()), (Some(390.0), Some(8)));
    assert_eq!(get("wood_far", "Impostor"), json!({"around": 8, "above": 1}));
    std::fs::remove_dir_all(&dir).ok();
}

/// The stand-in follows the thing: where it is, what it is made of, what is drawn of it near by.
#[test]
fn a_stand_in_goes_by_the_thing_as_it_is() {
    let (e, dir) = engine("follow");
    let cube = |at: [f32; 3], under: &str, more: Value| {
        let mut c = json!({"Transform": {"translation": at}, "Parent": {"entity": under}, "MeshRenderer": {"mesh": {"shape": "cube"}}});
        c.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        c
    };
    let made = |material: Value, casts: bool| json!({"MeshRenderer": {"mesh": {"shape": "cube"}, "material": material, "cast_shadows": casts}});
    apply(
        &e,
        json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {}}},
            // Another's missing file is no reason to refuse.
            {"op": "spawn", "name": "lost", "components": {"Transform": {"translation": [0, 0, 50]}, "MeshRenderer": {"mesh": {"asset": "assets/lost.glb"}}}},
            {"op": "spawn", "name": "town", "components": {"Transform": {}, "DrawDistance": {"to": 300, "fade": 0}}},
            {"op": "spawn", "name": "stall", "components": {"Transform": {"translation": [0, 0, -5]}, "Parent": {"entity": "town"}}},
            {"op": "spawn", "name": "table", "components": cube([0.0, 0.5, 0.0], "stall", made(json!({"painted": true, "base_color": [0.9, 0.1, 0.1, 1]}), false))},
            {"op": "spawn", "name": "pane", "components": cube([0.0, 1.5, 0.0], "stall", made(json!({"painted": true, "opacity": 0.3}), false))},
            {"op": "spawn", "name": "fine", "components": cube([2.0, 0.5, 0.0], "stall", json!({"DrawDistance": {"to": 10}}))},
            {"op": "spawn", "name": "plain", "components": {"Transform": {}, "Parent": {"entity": "stall"}, "DrawDistance": {"from": 10}}},
            {"op": "spawn", "name": "huge", "components": cube([0.0, 9.0, 0.0], "plain", json!({}))},
        ]),
    );
    if let Err(err) = e.call("view.capture", json!({"width": 32, "height": 32})) {
        assert!(format!("{err:#}").contains("no GPU"), "{err:#}");
        return;
    }
    let r = e.call("impostor.bake", json!({"entity": "stall", "from": 40, "around": 4, "above": 1})).unwrap();
    assert_eq!(r["see_through"], json!(["pane"]));
    let get = |name: &str, c: &str| {
        let w = &e.trunk().world;
        w.get_json(w.find(name).unwrap(), c)
    };
    // As high as the table: the pane is too clear to be on a card, and the far version of a part is no part.
    let mesh = velay_assets::load_mesh(&dir.join(r["asset"].as_str().unwrap())).unwrap();
    let (lo, hi) = mesh.bounds();
    assert!(lo.y > -0.2 && (0.8..1.3).contains(&hi.y) && (2.3..2.9).contains(&hi.x), "{lo} to {hi}");
    let look = get("stall_far", "MeshRenderer").unwrap();
    assert_eq!((look["cast_shadows"].as_bool(), look["material"]["painted"].as_bool()), (Some(true), Some(true)));
    // What it is part of ends it, and it ends what is part of it.
    let shown = |name: &str, z: f32| {
        let eye = velay_core::glam::Vec3::new(0.0, 0.5, z);
        let w = &e.trunk().world;
        let (ranges, parents) = (w.view(), w.view());
        velay_core::draw_ranges(w.find(name).unwrap(), &ranges, &parents)
            .map(|(r, whose)| r.at(velay_core::place_of(w, whose).w_axis.truncate().distance(eye)))
            .fold(velay_core::Shown::Whole, velay_core::Shown::and)
    };
    use velay_core::Shown::{No, Whole};
    assert_eq!([-2.0, 20.0, 60.0, 400.0].map(|z| shown("huge", z)), [No, Whole, No, No]);
    assert_eq!([5.0, 20.0, 60.0, 400.0].map(|z| shown("stall_far", z)), [No, No, Whole, No]);

    // Moved and baked again, it stands where the thing does now.
    let place = json!({"translation": [7, 0, 0]});
    apply(
        &e,
        json!([{"op": "patch", "entity": "stall", "component": "Transform", "value": place}, {"op": "remove", "entity": "stall", "component": "Parent"}]),
    );
    e.call("impostor.bake", json!({"entity": "stall", "around": 4, "above": 1})).unwrap();
    assert_eq!(get("stall_far", "Transform"), get("stall", "Transform"));
    assert_eq!(get("stall_far", "Parent"), None);
    // Refused, it leaves the one there is alone.
    let file = dir.join(r["asset"].as_str().unwrap());
    let before = std::fs::read(&file).unwrap();
    apply(
        &e,
        json!([
            {"op": "patch", "entity": "stall_far", "component": "DrawDistance", "value": {"to": 100}},
            {"op": "patch", "entity": "table", "component": "Transform", "value": {"scale": [1, 2, 1]}},
        ]),
    );
    e.call("impostor.bake", json!({"entity": "stall", "from": 200, "around": 4, "above": 1})).unwrap_err();
    assert!(before == std::fs::read(&file).unwrap());
    // Without its stand-in the thing ends where it did before, and takes another.
    apply(&e, json!([{"op": "despawn", "entity": "stall_far"}, {"op": "rename", "entity": "stall", "name": "booth"}]));
    let r = e.call("impostor.bake", json!({"entity": "booth", "around": 4, "above": 1})).unwrap();
    let range = get("booth_far", "DrawDistance").unwrap();
    assert_eq!((range["to"].as_f64(), range["from"].as_f64()), (Some(0.0), r["from"].as_f64()));
    apply(&e, json!([{"op": "rename", "entity": "booth", "name": "kiosk"}]));
    let r = e.call("impostor.bake", json!({"entity": "kiosk", "around": 4, "above": 1})).unwrap();
    assert_eq!(r["stand_ins_for_nothing"], json!(["booth_far"]));
    std::fs::remove_dir_all(&dir).ok();
}

/// Pictures spread evenly show it from straight above as well, and with `below` from underneath.
#[test]
fn a_grid_of_pictures_shows_it_from_every_way() {
    let (e, dir) = engine("grid");
    village(&e);
    let err = e.call("impostor.bake", json!({"entity": "house", "below": true})).unwrap_err();
    assert!(format!("{err:#}").contains("give `grid` too"), "{err:#}");
    let r = match e.call("impostor.bake", json!({"entity": "house", "grid": 9, "below": true})) {
        Err(err) if format!("{err:#}").contains("no GPU") => return,
        r => r.unwrap(),
    };
    assert_eq!((r["asset"].as_str(), r["views"].as_u64()), (Some("assets/impostors/house-9x9-all.glb"), Some(81)));
    // (Nothing under it, to look up from there.)
    apply(&e, json!([{"op": "despawn", "entity": "ground"}]));
    let only = |thing: f32, card: f32| {
        let range = |from: f32, to: f32| json!({"from": from, "to": to, "fade": 0});
        apply(
            &e,
            json!([
                {"op": "set", "entity": "house", "component": "DrawDistance", "value": range(0.0, thing)},
                {"op": "set", "entity": "house_far", "component": "DrawDistance", "value": range(card, 0.0)},
            ]),
        );
    };
    let at = [6.0f32, 2.0, -4.0];
    for (k, way) in [[0.02f32, 1.0, 0.0], [0.5, 0.8, 0.3], [0.9, 0.1, -0.4], [0.5, -0.7, 0.5]].iter().enumerate() {
        let far = 60.0 / way.iter().map(|v| v * v).sum::<f32>().sqrt();
        let eye = [0, 1, 2].map(|c| at[c] + way[c] * far);
        only(1e6, 1e6);
        let real = picture(&e, eye, at, 10.0);
        only(0.01, 0.01);
        let card = picture(&e, eye, at, 10.0);
        only(0.01, 1e6);
        let gone = picture(&e, eye, at, 10.0);
        beside(&format!("impostor_grid_{k}"), &[&real, &card, &gone]);
        let (off, all) = (apart(&real, &card), apart(&real, &gone));
        println!("grid {way:?}: {off} of {all}");
        assert!(off < all * 0.35, "from {way:?} the card is {off} off, and nothing at all {all}");
    }
    std::fs::remove_dir_all(&dir).ok();
}
