//! Water with a depth (`WaterBody`).

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Op, WaterBody, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

/// A white floor two metres down that steps up to a quarter of a metre on the right, under a plain sky,
/// with `water` over it and `more` in it.
fn pool(water: Value, samples: u32, more: Value) -> World {
    let mut ops = json!([
        {"op": "spawn", "components": {"Environment": {"sky_zenith": [0.3, 0.3, 0.3], "sky_horizon": [0.3, 0.3, 0.3], "ground": [0.3, 0.3, 0.3], "bloom": 0, "edge_samples": samples}}},
        {"op": "spawn", "components": {"Transform": {"rotation": [-0.5, 0.0, 0.0, 0.866]}, "Light": {"kind": "directional", "intensity": 3}}},
        {"op": "spawn", "components": {"Transform": {"translation": [0, -2.1, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [20, 0.2, 20]}, "material": {"base_color": [0.8, 0.8, 0.8, 1]}}}},
        {"op": "spawn", "components": {"Transform": {"translation": [6, -1.25, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [8, 2, 20]}, "material": {"base_color": [0.8, 0.8, 0.8, 1]}}}},
        {"op": "spawn", "name": "water", "components": {"Transform": {}, "WaterBody": water}},
    ]);
    ops.as_array_mut().unwrap().extend(more.as_array().unwrap().iter().cloned());
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

/// Water with nothing on it but what `with` gives it.
fn flat(with: Value) -> Value {
    let mut w = json!({"waves": {"height": 0}, "ripples": 0, "foam": 0, "caustics": 0, "refraction": 0, "clarity": 3});
    w.as_object_mut().unwrap().extend(with.as_object().unwrap().clone());
    w
}

fn at_time(mut w: World, seconds: f64) -> World {
    let all: Vec<_> = w.view::<WaterBody>().iter().map(|(e, _)| e).collect();
    for e in all {
        w.insert(e, WaterBody { clock: seconds, ..w.get::<WaterBody>(e).unwrap() });
    }
    w
}

fn above() -> View {
    View::look_at(Vec3::new(0.0, 7.0, 6.0), Vec3::new(0.0, 0.0, 0.0), 50.0)
}

/// Where a point of the world is on the picture.
fn on_screen(v: &View, p: Vec3) -> (u32, u32) {
    let n = (v.proj_matrix(W as f32 / H as f32) * v.view_matrix()).project_point3(p);
    (((n.x * 0.5 + 0.5) * W as f32) as u32, ((0.5 - n.y * 0.5) * H as f32) as u32)
}

fn px(img: &RgbaImage, (x, y): (u32, u32)) -> [i32; 3] {
    let p = img.get_pixel(x, y);
    [p[0] as i32, p[1] as i32, p[2] as i32]
}

/// The mean difference of two pictures' channels.
fn apart(a: &RgbaImage, b: &RgbaImage) -> f32 {
    a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| a.abs_diff(*b) as f32).sum::<f32>() / a.as_raw().len() as f32
}

#[test]
fn deep_water_takes_the_light_and_its_red_first() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = above();
    let none = r.capture(&gpu, &pool(json!({"visible": false}), 4, json!([])), &v, W, H).unwrap();
    for samples in [1, 4] {
        let img = r.capture(&gpu, &pool(flat(json!({})), samples, json!([])), &v, W, H).unwrap();
        img.save(out_dir().join("water_depth.png")).unwrap();
        let (deep, shallow) = (on_screen(&v, Vec3::new(-3.0, 0.0, 0.0)), on_screen(&v, Vec3::new(3.5, 0.0, 0.0)));
        let (d, s, dry) = (px(&img, deep), px(&img, shallow), px(&none, deep));
        assert!(d[0] < s[0] - 20 && s[0] < dry[0], "red: {d:?} deep, {s:?} shallow, {dry:?} dry");
        assert!(d[2] - d[0] > s[2] - s[0] + 20, "blue over red: {d:?} deep, {s:?} shallow");
        let clear = r.capture(&gpu, &pool(flat(json!({"clarity": 30})), samples, json!([])), &v, W, H).unwrap();
        assert!(px(&clear, deep)[0] > d[0] + 20, "clearer water shows more of the floor");
    }
}

#[test]
fn what_stands_before_the_water_is_untouched_and_so_is_what_lies_past_its_sides() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = above();
    let post = json!([{"op": "spawn", "components": {"Transform": {"translation": [0, 1.5, 2]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 1]}, "material": {"base_color": [0.9, 0.1, 0.1, 1]}}}}]);
    let full = json!({"size": [6, 6], "waves": {"height": 0.2, "length": 2}});
    let with = r.capture(&gpu, &at_time(pool(full, 4, post.clone()), 3.0), &v, W, H).unwrap();
    let none = r.capture(&gpu, &at_time(pool(json!({"visible": false}), 4, post), 3.0), &v, W, H).unwrap();
    for (what, p) in [("the post", Vec3::new(0.0, 1.5, 2.5)), ("the floor past it", Vec3::new(-4.5, -2.0, 0.0))] {
        let p = on_screen(&v, p);
        assert_eq!(px(&with, p), px(&none, p), "{what}");
    }
    let wet = on_screen(&v, Vec3::new(-2.0, 0.0, -1.0));
    assert_ne!(px(&with, wet), px(&none, wet));
}

#[test]
fn the_view_through_it_is_bent() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = above();
    // A black bar on the deep floor: looking down at a slant, it stands nearer the surface than it is,
    // so farther up the picture.
    let bar = json!([{"op": "spawn", "components": {"Transform": {"translation": [-2, -1.95, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [2, 0.1, 0.5]}, "material": {"base_color": [0, 0, 0, 1]}}}}]);
    let mut row = |bend: f32| {
        let w = pool(flat(json!({"refraction": bend, "clarity": 40})), 4, bar.clone());
        let img = r.capture(&gpu, &w, &v, W, H).unwrap();
        let x = on_screen(&v, Vec3::new(-2.0, -1.9, 0.0)).0;
        (0..H).min_by_key(|&y| px(&img, (x, y)).iter().sum::<i32>()).unwrap()
    };
    let (straight, bent) = (row(0.0), row(1.0));
    assert!(straight.abs_diff(on_screen(&v, Vec3::new(-2.0, -1.9, 0.0)).1) <= 5, "at {straight}");
    assert!(bent + 5 < straight, "bent at {bent}, straight at {straight}");
}

#[test]
fn waves_run_with_the_clock_and_rest_with_it() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 3.0, 8.0), Vec3::ZERO, 50.0);
    for sea in [false, true] {
        let water = json!({"size": [0, 0], "waves": {"height": 0.5, "length": 6, "sea": sea}});
        let mut shot = |t: f64| r.capture(&gpu, &at_time(pool(water.clone(), 4, json!([])), t), &v, W, H).unwrap();
        let (a, b, again) = (shot(5.0), shot(5.6), shot(5.0));
        a.save(out_dir().join(format!("water_waves_{sea}.png"))).unwrap();
        assert!(apart(&a, &b) > 1.0, "sea {sea}: {} between two moments", apart(&a, &b));
        assert_eq!(a, again, "sea {sea}: the same moment twice");
        // No gap over the far edge: just under the horizon there is water, not the sky's ground.
        let far = on_screen(&v, Vec3::new(0.0, 0.0, -3000.0));
        assert!(px(&a, (W / 2, far.1 + 3))[2] > px(&a, (W / 2, far.1 + 3))[0], "sea {sea}");
    }
    // Held still, two frames in a row are one.
    let still = at_time(pool(json!({}), 4, json!([])), 2.0);
    let screen = Screen::new(&gpu, W, H);
    for _ in 0..3 {
        screen.draw(&mut r, &gpu, &still, &v);
    }
    assert!(r.stats.still);
    screen.draw(&mut r, &gpu, &at_time(still, 2.1), &v);
    assert!(!r.stats.still, "the clock moved");
}

#[test]
fn foam_lies_where_it_meets_something_and_caustics_on_the_bottom() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = above();
    let post = json!([{"op": "spawn", "components": {"Transform": {"translation": [-3, -0.5, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 1.0}, "material": {"base_color": [0.05, 0.05, 0.05, 1]}}}}]);
    let mut shot = |with: Value| r.capture(&gpu, &at_time(pool(flat(with), 4, post.clone()), 4.0), &v, W, H).unwrap();
    let plain = shot(json!({}));
    let foamy = shot(json!({"foam": 1}));
    // Round the ball's rim where it breaks the surface, and nowhere in the open.
    let brighter = |p: Vec3| px(&foamy, on_screen(&v, p))[0] - px(&plain, on_screen(&v, p))[0];
    let rim = (0..24).map(|i| Vec3::new((i as f32 * 0.2618).cos(), 0.0, (i as f32 * 0.2618).sin()) * 0.875);
    assert!(rim.map(|p| brighter(p + Vec3::X * -3.0)).max().unwrap() > 60);
    assert_eq!(brighter(Vec3::new(0.0, 0.0, 2.0)), 0);
    let rough = |img: &RgbaImage| {
        let at = |x: u32| px(img, (x, 60))[1];
        (60..150).map(|x| (at(x + 1) - at(x)).abs()).sum::<i32>()
    };
    let lit = shot(json!({"caustics": 1}));
    lit.save(out_dir().join("water_caustics.png")).unwrap();
    assert!(rough(&lit) > rough(&plain) + 100, "{} against {}", rough(&lit), rough(&plain));
}

#[test]
fn from_under_it_the_far_is_lost_in_its_colour() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(-3.0, -1.0, 8.0), Vec3::new(-3.0, -1.2, 0.0), 60.0);
    let mut shot = |with: Value| r.capture(&gpu, &pool(flat(with), 4, json!([])), &v, W, H).unwrap();
    let murky = shot(json!({}));
    let dry = shot(json!({"visible": false}));
    murky.save(out_dir().join("water_under.png")).unwrap();
    let (near, far) = (Vec3::new(-3.0, -2.0, 6.0), Vec3::new(-3.0, -2.0, -8.0));
    let lost = |p: Vec3| px(&dry, on_screen(&v, p))[0] - px(&murky, on_screen(&v, p))[0];
    assert!(lost(far) > lost(near) + 20, "{} far, {} near", lost(far), lost(near));
    // The camera a little out of the water sees none of that over the surface.
    let out = View::look_at(Vec3::new(-3.0, 1.0, 8.0), Vec3::new(-3.0, 1.4, 0.0), 60.0);
    let sky = |with: Value, r: &mut Renderer| r.capture(&gpu, &pool(flat(with), 4, json!([])), &out, W, H).unwrap();
    let (a, b) = (sky(json!({}), &mut r), sky(json!({"visible": false}), &mut r));
    assert_eq!(px(&a, (W / 2, 20)), px(&b, (W / 2, 20)));
}

#[test]
fn a_current_carries_the_ripples_and_a_missing_picture_of_one_is_named() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = above();
    let map = out_dir().join("flow_map.png");
    // Still on the left half, along +x on the right.
    RgbaImage::from_fn(64, 64, |x, _| image::Rgba([if x < 32 { 128 } else { 255 }, 128, 0, 255])).save(&map).unwrap();
    let mut shot = |with: Value| {
        let mut water = with;
        water["ripples"] = json!(1);
        r.capture(&gpu, &at_time(pool(flat(water), 4, json!([])), 9.0), &v, W, H).unwrap()
    };
    let still = shot(json!({}));
    assert!(apart(&still, &shot(json!({"flow": [1.0, 0.0]}))) > 0.1);
    let mapped = shot(json!({"flow_map": map.to_str().unwrap()}));
    let (left, right) = (on_screen(&v, Vec3::new(-2.5, 0.0, 0.0)), on_screen(&v, Vec3::new(2.5, 0.0, 0.0)));
    let near = |c: (u32, u32)| {
        let box_ = |img: &RgbaImage| image::imageops::crop_imm(img, c.0 - 15, c.1 - 15, 30, 30).to_image();
        apart(&box_(&still), &box_(&mapped))
    };
    assert!(near(left) == 0.0 && near(right) > 0.01, "{} left, {} right", near(left), near(right));
    let missing = shot(json!({"flow_map": "nowhere/flow.png"}));
    assert_eq!(apart(&still, &missing), 0.0, "no picture, no current");
    let errors = r.asset_errors();
    assert!(errors.iter().any(|e| e.contains("flow map") && e.contains("nowhere/flow.png")), "{errors:?}");
}

#[test]
fn it_is_drawn_among_the_other_effects() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 2.0, 8.0), Vec3::ZERO, 50.0);
    let effects = json!([
        {"op": "spawn", "components": {"ParticleEmitter": {"age": 1.0}, "Transform": {}}},
        {"op": "spawn", "name": "env2", "components": {"Transform": {}}},
    ]);
    for env in [
        json!({"ssao": 0.8, "light_shafts": 0.5, "screen_reflections": 1.0, "fog_density": 0.02}),
        json!({"atmosphere": {}, "temporal": {}, "motion_blur": 0.5, "mist": {}}),
    ] {
        // Two seas and a pond, then fewer: each frame's own.
        let sea = |x: f32| json!({"op": "spawn", "components": {"Transform": {"translation": [x, 0, -14]}, "WaterBody": {"size": [8, 8], "waves": {"sea": true, "height": 0.4}}}});
        let mut more = effects.clone();
        more.as_array_mut().unwrap().extend([sea(-5.0), sea(5.0)]);
        let mut w = pool(json!({}), 4, more);
        let e = w.view::<velay_core::Environment>().iter().next().unwrap().0;
        let mut all = serde_json::to_value(w.get::<velay_core::Environment>(e).unwrap()).unwrap();
        all.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
        w.insert(e, serde_json::from_value::<velay_core::Environment>(all).unwrap());
        r.capture(&gpu, &w, &v, W, H).unwrap().save(out_dir().join("water_effects.png")).unwrap();
        r.capture(&gpu, &pool(json!({}), 1, effects.clone()), &v, W, H).unwrap();
    }
}

#[test]
fn under_water_is_under_that_water_and_not_under_its_bottom() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // A sea with waves above the camera's height, had it been there, and a pool two metres over it.
    let v = View::look_at(Vec3::new(0.0, -1.0, 3.0), Vec3::new(0.0, -1.0, 0.0), 60.0);
    let sea = json!([{"op": "spawn", "components": {"Transform": {"translation": [0, -3, 0]}, "WaterBody": {"size": [0, 0], "waves": {"height": 2, "sea": true}}}}]);
    let mut shot = |with: Value, more: &Value| r.capture(&gpu, &pool(flat(with), 4, more.clone()), &v, W, H).unwrap();
    let far = on_screen(&v, Vec3::new(-3.0, -2.0, -8.0));
    let (dry, alone) = (shot(json!({"visible": false}), &json!([])), shot(json!({}), &json!([])));
    assert!(apart(&dry, &alone) > 5.0);
    let both = shot(json!({}), &sea);
    assert!((px(&both, far)[0] - px(&alone, far)[0]).abs() < 6, "{:?} {:?}", px(&both, far), px(&alone, far));
    // With an end to it above the camera, the camera is in a dry room.
    let room = shot(json!({"depth": 0.5}), &json!([]));
    assert!(px(&room, far)[0] > px(&alone, far)[0] + 20);
}

#[test]
fn a_patched_sea_shows_while_the_world_rests() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 3.0, 8.0), Vec3::ZERO, 50.0);
    let sea =
        |choppy: f32| pool(json!({"waves": {"height": 1, "length": 8, "sea": true, "choppy": choppy}}), 4, json!([]));
    let screen = Screen::new(&gpu, W, H);
    for _ in 0..3 {
        screen.draw(&mut r, &gpu, &sea(0.0), &v);
    }
    let round = screen.read(&gpu);
    screen.draw(&mut r, &gpu, &sea(1.0), &v);
    assert!(apart(&round, &screen.read(&gpu)) > 0.2);
}

#[test]
fn a_crest_before_a_cliff_is_not_a_shore() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 0.3, 8.0), Vec3::new(0.0, 0.3, 0.0), 50.0);
    let cliff = json!([{"op": "spawn", "components": {"Transform": {"translation": [0, 0, -60]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [300, 80, 4]}, "material": {"base_color": [0.02, 0.02, 0.02, 1]}}}}]);
    let mut shot = |foam: f32| {
        let water =
            json!({"size": [0, 0], "waves": {"height": 1.5, "length": 14, "choppy": 0}, "foam": foam, "ripples": 0});
        r.capture(&gpu, &at_time(pool(water, 4, cliff.clone()), 1.0), &v, W, H).unwrap()
    };
    let (none, all) = (shot(0.0), shot(1.0));
    let whiter = none.pixels().zip(all.pixels()).filter(|(a, b)| b[0] > a[0].saturating_add(40)).count();
    assert!(whiter < 200, "{whiter} pixels of foam on the open water");
}

#[test]
fn what_is_drawn_after_finds_the_water_and_not_the_bottom() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = above();
    // Bright dust under it doesn't show through it; over it, it does.
    let dust = |y: f32| json!([{"op": "spawn", "components": {"Transform": {"translation": [-2, y, 0]}, "ParticleEmitter": {"age": 2.0, "speed": [0, 0], "lift": [0, 0], "gravity": [0, 0, 0], "radius": 0.1, "color": [5, 5, 5, 1], "color_end": [5, 5, 5, 1], "lit": false, "size": [0.3, 0.3], "soft": 0}}}]);
    let at = on_screen(&v, Vec3::new(-2.0, 0.0, 0.0));
    for samples in [1, 4] {
        let none = r.capture(&gpu, &pool(flat(json!({})), samples, json!([])), &v, W, H).unwrap();
        let under = r.capture(&gpu, &pool(flat(json!({})), samples, dust(-1.5)), &v, W, H).unwrap();
        let over = r.capture(&gpu, &pool(flat(json!({})), samples, dust(0.3)), &v, W, H).unwrap();
        assert!(apart(&none, &under) < 0.05, "{}", apart(&none, &under));
        let near = (at.1 - 12..at.1 + 4).map(|y| px(&over, (at.0, y))[0] - px(&none, (at.0, y))[0]).max().unwrap();
        assert!(near > 40, "{near}");
    }
}

/// Light past what a half float holds is stored as infinity, and deep water lets through next to
/// nothing of it: that must come out as a colour, and stay in its place.
#[test]
fn a_blazing_light_in_the_deep_spoils_nothing() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let lamp = json!([{"op": "spawn", "components": {"Transform": {"translation": [-3, -1.5, 0]},
        "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 1]}, "material": {"base_color": [0, 0, 0, 1], "emissive": [1e6, 1e6, 1e6]}}}}]);
    // Straight down on level water too, where the eye's way and the surface's are the same.
    let down = View::look_at(Vec3::new(0.0, 9.0, 0.01), Vec3::ZERO, 50.0);
    for (k, clarity) in [0.05, 3.0].into_iter().enumerate() {
        for (n, v) in [above(), down].into_iter().enumerate() {
            let water = flat(json!({"clarity": clarity}));
            let lit = r.capture(&gpu, &pool(water.clone(), 4, lamp.clone()), &v, W, H).unwrap();
            let dark = r.capture(&gpu, &pool(water, 4, json!([])), &v, W, H).unwrap();
            lit.save(out_dir().join(format!("water_blazing_{k}{n}.png"))).unwrap();
            let away = on_screen(&v, Vec3::new(3.0, 0.0, 2.0));
            assert_eq!(px(&lit, away), px(&dark, away), "clarity {clarity}, view {n}");
            let over = px(&lit, on_screen(&v, Vec3::new(-3.0, -1.0, 0.0)));
            assert!(over[2] > 250 || clarity < 1.0, "it shines through: {over:?}");
            assert!(over.iter().sum::<i32>() > 0, "no hole in the water: {over:?}");
        }
    }
}
