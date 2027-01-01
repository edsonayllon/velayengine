//! Reflections of what is on the screen (`Environment::screen_reflections`).

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Environment, Op, Transform, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

/// A polished dark floor under a plain sky, with a glowing red block standing on it.
fn floor(strength: f32, floor: Value) -> World {
    world_of(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.2, 0.3, 0.5], "sky_horizon": [0.2, 0.3, 0.5], "ground": [0.2, 0.3, 0.5], "bloom": 0, "screen_reflections": strength}}},
        {"op": "spawn", "name": "floor", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": floor}}},
        {"op": "spawn", "name": "block", "components": {"Transform": {"translation": [0, 0.5, -1]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 1]}, "material": {"base_color": [0, 0, 0, 1], "emissive": [0.9, 0.0, 0.0]}}}},
    ]))
}

fn steel(rough: f32) -> Value {
    json!({"base_color": [0.9, 0.9, 0.9, 1], "metallic": 1.0, "roughness": rough})
}

fn view() -> View {
    View::look_at(Vec3::new(0.0, 1.0, 4.0), Vec3::new(0.0, 0.3, 0.0), 45.0)
}

/// How much redder than blue a pixel is.
fn red(img: &RgbaImage, x: u32, y: u32) -> i32 {
    img.get_pixel(x, y)[0] as i32 - img.get_pixel(x, y)[2] as i32
}

/// Where a point of the world is on the picture.
fn on_screen(v: &View, p: Vec3) -> (u32, u32) {
    let n = (v.proj_matrix(W as f32 / H as f32) * v.view_matrix()).project_point3(p);
    (((n.x * 0.5 + 0.5) * W as f32) as u32, ((0.5 - n.y * 0.5) * H as f32) as u32)
}

/// The floor's spot that shows `p` to the eye, on the picture.
fn mirrored(v: &View, p: Vec3) -> (u32, u32) {
    on_screen(v, Vec3::new(p.x, -p.y, p.z))
}

#[test]
fn a_polished_floor_mirrors_what_stands_on_it_where_a_mirror_would() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = view();
    let off = r.capture(&gpu, &floor(0.0, steel(0.03)), &v, W, H).unwrap();
    let on = r.capture(&gpu, &floor(1.0, steel(0.03)), &v, W, H).unwrap();
    off.save(out_dir().join("glance_off.png")).unwrap();
    on.save(out_dir().join("glance_on.png")).unwrap();
    // Points on the block's front face, and beside and above it.
    for (x, y, inside) in [
        (0.0, 0.2, true),
        (0.0, 0.8, true),
        (-0.4, 0.5, true),
        (0.4, 0.5, true),
        (0.6, 0.5, false),
        (-0.6, 0.5, false),
        (0.0, 1.12, false),
    ] {
        let (px, py) = mirrored(&v, Vec3::new(x, y, -0.5));
        assert!(red(&off, px, py) < 0, "only the sky without it");
        assert_eq!(red(&on, px, py) > 80, inside, "({x}, {y}) at {px}, {py}: {:?}", on.get_pixel(px, py));
    }
    // Everything but the floor is as it was, and so is the floor away from the block.
    for (x, y) in [(W / 2, 80), (20, 20), (W - 10, H - 10), (10, H - 30)] {
        assert_eq!(off.get_pixel(x, y), on.get_pixel(x, y), "{x}, {y}");
    }
    // Half as strong is half way.
    let half = r.capture(&gpu, &floor(0.5, steel(0.03)), &v, W, H).unwrap();
    let (px, py) = mirrored(&v, Vec3::new(0.0, 0.5, -0.5));
    assert!(red(&half, px, py) > red(&off, px, py) + 30 && red(&half, px, py) < red(&on, px, py) - 30);
}

#[test]
fn rough_floors_blur_it_the_further_the_more_and_dull_ones_take_none() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = view();
    let shot = |r: &mut Renderer, m: Value, on: f32| r.capture(&gpu, &floor(on, m), &v, W, H).unwrap();
    let (sharp, soft) = (shot(&mut r, steel(0.03), 1.0), shot(&mut r, steel(0.33), 1.0));
    soft.save(out_dir().join("glance_soft.png")).unwrap();
    // How many pixels the side of the block's reflection takes to go from red to none.
    let edge = |img: &RgbaImage, y: f32| {
        let row = mirrored(&v, Vec3::new(0.0, y, -0.5)).1;
        let most = red(img, W / 2, row);
        let least = red(img, W / 2 + 70, row);
        let share = |x: u32| (red(img, x, row) - least) as f32 / (most - least) as f32;
        (W / 2..W / 2 + 70).filter(|&x| share(x) > 0.15 && share(x) < 0.85).count()
    };
    assert!(edge(&soft, 0.8) >= edge(&sharp, 0.8) + 3, "{} {}", edge(&soft, 0.8), edge(&sharp, 0.8));
    assert!(edge(&soft, 0.8) > edge(&soft, 0.1), "{} {}", edge(&soft, 0.8), edge(&soft, 0.1));
    let dull = json!({"base_color": [0.5, 0.5, 0.5, 1], "roughness": 0.8});
    assert_eq!(shot(&mut r, dull.clone(), 1.0), shot(&mut r, dull, 0.0));
}

#[test]
fn it_follows_what_moves_and_a_still_view_is_kept() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = view();
    let mut w = floor(1.0, steel(0.03));
    let screen = Screen::new(&gpu, W, H);
    let mut draw = |w: &World| {
        screen.draw(&mut r, &gpu, w, &v);
        screen.read(&gpu)
    };
    let first = draw(&w);
    let (second, third) = (draw(&w), draw(&w));
    assert!(first == second && second == third, "a still view draws the same, kept or not");
    let e = w.find("block").unwrap();
    w.view_mut::<Transform>().get_mut(e).unwrap().translation.x = 1.2;
    let moved = draw(&w);
    let (px, py) = mirrored(&v, Vec3::new(1.2, 0.5, -0.5));
    assert!(red(&first, px, py) < 0 && red(&moved, px, py) > 80);
    let (px, py) = mirrored(&v, Vec3::new(0.0, 0.5, -0.5));
    assert!(red(&moved, px, py) < 0, "gone from where it was");
    // Turned off, the kept picture goes too.
    let env = w.find("env").unwrap();
    let mut plain = w.get::<Environment>(env).unwrap();
    plain.screen_reflections = 0.0;
    w.insert(env, plain);
    let (px, py) = mirrored(&v, Vec3::new(1.2, 0.5, -0.5));
    assert!(red(&draw(&w), px, py) < 0);
}

#[test]
fn nothing_is_made_up_behind_things_or_past_the_picture() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // A thin red post close by, well in front of a mirror wall that faces the camera: the wall
    // would show the post's back, which the picture doesn't have.
    let mut w = floor(1.0, json!({"base_color": [0.02, 0.02, 0.02, 1], "roughness": 0.9}));
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "components": {"Transform": {"translation": [0, 1, -3]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [8, 4, 0.1]}, "material": steel(0.03)}}}
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    let v = view();
    let on = r.capture(&gpu, &w, &v, W, H).unwrap();
    on.save(out_dir().join("glance_wall.png")).unwrap();
    let smears = |img: &RgbaImage| {
        let wall = on_screen(&v, Vec3::new(0.0, 1.9, -2.95));
        (0..W).filter(|&x| red(img, x, wall.1) > 20).count()
    };
    assert_eq!(smears(&on), 0, "nothing red over the block on the wall");
}

#[test]
fn every_other_way_of_drawing_still_works_with_it() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = view();
    let env = |w: &mut World, f: &dyn Fn(&mut Environment)| {
        let e = w.find("env").unwrap();
        let mut v = w.get::<Environment>(e).unwrap();
        f(&mut v);
        w.insert(e, v);
    };
    let shows = |img: &RgbaImage, what: &str| {
        let (px, py) = mirrored(&v, Vec3::new(0.0, 0.5, -0.5));
        img.save(out_dir().join(format!("glance_{what}.png"))).unwrap();
        assert!(red(img, px, py) > 60, "{what}: {:?}", img.get_pixel(px, py));
    };
    type Change = &'static dyn Fn(&mut Environment);
    let ways: [(&str, Change); 5] = [
        ("one_sample", &|e| e.edge_samples = 1),
        ("temporal", &|e| e.temporal = Some(Default::default())),
        ("passthrough", &|e| e.passthrough = true),
        ("smaller", &|e| e.render_scale = 0.5),
        ("contact", &|e| (e.ssao, e.light_shafts) = (0.6, 0.3)),
    ];
    for (what, change) in ways {
        let mut w = floor(1.0, steel(0.03));
        env(&mut w, change);
        shows(&r.capture(&gpu, &w, &v, W, H).unwrap(), what);
    }
    // Varnish over a dull floor mirrors as the varnish does.
    let varnish = json!({"base_color": [0.02, 0.02, 0.02, 1], "roughness": 0.9, "surface": {"coat": 1.0, "coat_roughness": 0.03}});
    let mut low = v;
    low.eye.y = 0.25;
    let (on, off) = (floor(1.0, varnish.clone()), floor(0.0, varnish));
    let (on, off) = (r.capture(&gpu, &on, &low, W, H).unwrap(), r.capture(&gpu, &off, &low, W, H).unwrap());
    let (px, py) = mirrored(&low, Vec3::new(0.0, 0.2, -0.5));
    assert!(red(&on, px, py) > red(&off, px, py) + 15, "{:?} {:?}", on.get_pixel(px, py), off.get_pixel(px, py));
    // Without perspective.
    let mut flat = View::look_at(Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO, 45.0);
    flat.ortho_height = 4.0;
    let img = r.capture(&gpu, &floor(1.0, steel(0.03)), &flat, W, H).unwrap();
    let (px, py) = mirrored(&flat, Vec3::new(0.0, 0.5, -0.5));
    assert!(red(&img, px, py) > 60, "{:?}", img.get_pixel(px, py));
    // A planar mirror keeps to its own reflection: the block isn't laid over it twice.
    let pool = |on: f32| {
        let mut w = floor(on, steel(0.03));
        let e = w.find("floor").unwrap();
        w.set_json(e, "Reflection", json!({"strength": 0.5, "ripple": 0.0})).unwrap();
        w
    };
    assert_eq!(r.capture(&gpu, &pool(1.0), &v, W, H).unwrap(), r.capture(&gpu, &pool(0.0), &v, W, H).unwrap());
}

/// Whatever darkens or covers a reflection does so to the one that takes its place as well.
#[test]
fn what_dims_or_covers_a_reflection_goes_for_the_screens_too() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = view();
    // A black block, whose reflection takes light away: none may go further than none left.
    let shot = |r: &mut Renderer, on: f32, extra: Value, change: &dyn Fn(&mut Environment)| {
        let mut w = floor(on, steel(0.03));
        let ops: Vec<Op> = serde_json::from_value(extra).unwrap();
        apply_batch(&mut w, &ops).unwrap();
        let e = w.find("env").unwrap();
        let mut n = w.get::<Environment>(e).unwrap();
        change(&mut n);
        w.insert(e, n);
        r.capture(&gpu, &w, &v, W, H).unwrap()
    };
    let light = |img: &RgbaImage, x: u32, y: u32| (img.get_pixel(x, y)[2] as f32 / 255.0).powf(2.2);
    let grey = json!([{"op": "patch", "entity": "block", "component": "MeshRenderer", "value": {"material": {"base_color": [0, 0, 0, 1], "emissive": [0.02, 0.02, 0.04]}}}]);
    // Contact shadows: as much of the light goes with it as without.
    let ao = |e: &mut Environment| (e.ssao, e.ssao_radius) = (1.0, 0.6);
    let (plain, dimmed) = (shot(&mut r, 1.0, grey.clone(), &|_| ()), shot(&mut r, 1.0, grey.clone(), &ao));
    let (bare, bare_dimmed) = (shot(&mut r, 0.0, grey.clone(), &|_| ()), shot(&mut r, 0.0, grey.clone(), &ao));
    let (px, _) = mirrored(&v, Vec3::new(0.0, 0.1, -0.5));
    let mut darkened = 0;
    for y in mirrored(&v, Vec3::new(0.0, 0.05, -0.5)).1..mirrored(&v, Vec3::new(0.0, 0.5, -0.5)).1 {
        let kept = light(&bare_dimmed, px, y) / light(&bare, px, y);
        darkened += (kept < 0.93) as u32;
        let want = light(&plain, px, y) * kept;
        assert!((light(&dimmed, px, y) - want).abs() < 0.004, "row {y}: {} for {want}", light(&dimmed, px, y));
    }
    assert!(darkened >= 2, "the block has a contact shadow");
    // An opaque hand held up in front of the reflection hides it.
    let hand = |on: &mut Renderer, k: f32| {
        shot(
            on,
            k,
            json!([{"op": "spawn", "components": {"Transform": {"translation": [0, 0.3, 1.5]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.6, 0.6, 0.1]}, "material": {"base_color": [0, 1, 0, 1], "silhouette": {"fill": [0, 0.5, 0, 1]}}}}}]),
            &|_| (),
        )
    };
    let (with, without) = (hand(&mut r, 1.0), hand(&mut r, 0.0));
    with.save(out_dir().join("glance_hand.png")).unwrap();
    let (hx, hy) = on_screen(&v, Vec3::new(0.0, 0.3, 1.55));
    assert_eq!(with.get_pixel(hx, hy), without.get_pixel(hx, hy));
    // So does the air, where there is enough of it.
    let thick = |e: &mut Environment| {
        e.atmosphere = Some(serde_json::from_value(json!({"aerial": 1000000.0})).unwrap());
    };
    let (with, without) = (shot(&mut r, 1.0, json!([]), &thick), shot(&mut r, 0.0, json!([]), &thick));
    let (px, py) = mirrored(&v, Vec3::new(0.0, 0.5, -0.5));
    assert!((red(&with, px, py) - red(&without, px, py)).abs() < 4);
    // A figure under its own lights mirrors less of the sky, and has less of it to give up.
    let figure = |r: &mut Renderer, k: f32| {
        shot(
            r,
            k,
            json!([{"op": "set", "entity": "floor", "component": "FigureLight", "value": {"key": 0, "rim": 0, "fill": 0.2}},
            {"op": "patch", "entity": "block", "component": "MeshRenderer", "value": {"material": {"base_color": [0, 0, 0, 1], "emissive": [0, 0, 0.1]}}}]),
            &|_| (),
        )
    };
    let (px, py) = mirrored(&v, Vec3::new(0.0, 0.5, -0.5));
    let c = *figure(&mut r, 1.0).get_pixel(px, py);
    assert!(c[2] > 40, "the block's dim blue, not black: {c:?}");
}

#[test]
fn light_too_bright_to_store_is_mirrored_as_bright_and_nothing_worse() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = view();
    for rough in [0.03, 0.4] {
        let w = floor(1.0, steel(rough));
        let block = w.find("block").unwrap();
        w.view_mut::<velay_core::MeshRenderer>().get_mut(block).unwrap().material.emissive = [1e6; 3];
        let img = r.capture(&gpu, &w, &v, W, H).unwrap();
        img.save(out_dir().join(format!("glance_blazing_{rough}.png"))).unwrap();
        let (x, y) = mirrored(&v, Vec3::new(0.0, 0.4, -0.5));
        assert!(img.get_pixel(x, y).0[..3].iter().all(|c| *c > 240), "{rough}: {:?}", img.get_pixel(x, y));
        // The floor to the side goes on showing the sky.
        let far = img.get_pixel(12, H - 12);
        assert!(far[2] > far[0] && far[2] < 240, "{rough}: {far:?}");
    }
}

/// Each pixel looks a way of its own: a mirror shows what it did, a rough floor shows it too, drawn out away from
/// where it touches and not there, and frames laid over each other leave no grain of it.
#[test]
fn scattered_rays_show_it_on_rough_floors_too() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = view();
    let shot = |r: &mut Renderer, rough: f32, on: f32, scattered: bool, temporal: bool| {
        let mut w = floor(on, steel(rough));
        let e = w.find("env").unwrap();
        let mut n = w.get::<Environment>(e).unwrap();
        n.scattered_reflections = scattered;
        if temporal {
            (n.temporal, n.edge_samples) = (Some(Default::default()), 1);
        }
        w.insert(e, n);
        let img = r.capture(&gpu, &w, &v, W, H).unwrap();
        img.save(out_dir().join(format!("scattered_{rough}_{scattered}_{temporal}.png"))).unwrap();
        img
    };
    let (plain, mirror) = (shot(&mut r, 0.03, 1.0, false, false), shot(&mut r, 0.03, 1.0, true, false));
    let off_by: u64 = plain.as_raw().iter().zip(mirror.as_raw()).map(|(a, b)| a.abs_diff(*b) as u64).sum();
    assert!((off_by as f64) / (plain.as_raw().len() as f64) < 0.6, "{off_by}");
    for temporal in [false, true] {
        let (off, rough) = (shot(&mut r, 0.7, 0.0, true, temporal), shot(&mut r, 0.7, 1.0, true, temporal));
        // The mean of a small patch, redder than without.
        let gained = |x: f32, y: f32| {
            let (px, py) = mirrored(&v, Vec3::new(x, y, -0.5));
            let of = |img: &RgbaImage| {
                let m = mean(img, [px - 3, py - 1, px + 4, py + 2]);
                m[0] - m[2]
            };
            of(&rough) - of(&off)
        };
        let (touching, high, aside) = (gained(0.0, 0.05), gained(0.0, 0.8), gained(1.4, 0.3));
        println!("{temporal}: {touching} {high} {aside}");
        assert!(touching > high && high > aside && touching > 10.0, "{temporal}: {touching} {high} {aside}");
    }
    // Smoother where frames are laid over each other.
    let grain = |img: &RgbaImage| -> f32 {
        let (px, py) = mirrored(&v, Vec3::new(0.0, 0.3, -0.5));
        (px - 20..px + 20).map(|x| (red(img, x, py) - red(img, x + 1, py)).abs() as f32).sum::<f32>() / 40.0
    };
    let (still, laid) = (shot(&mut r, 0.4, 1.0, true, false), shot(&mut r, 0.4, 1.0, true, true));
    assert!(
        grain(&laid) <= grain(&still) && grain(&still) < 30.0 && grain(&laid) < 8.0,
        "{} {}",
        grain(&laid),
        grain(&still)
    );
}
