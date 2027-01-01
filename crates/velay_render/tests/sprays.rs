//! What a `ParticleEmitter` can do beyond a puff of dust, and `Trail`.

mod common;

use common::*;
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Gpu, Renderer, View};

fn world(things: Value) -> World {
    let mut ops = json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.02, 0.03, 0.06], "sky_horizon": [0.05, 0.05, 0.06], "ground": [0.03, 0.03, 0.03]}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 4.0}, "Transform": {"rotation": [-60, 20, 0]}}},
        {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}, "material": {"base_color": [0.12, 0.12, 0.14, 1]}}}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0, 1.5, 6], "rotation": [-5, 0, 0]}, "Camera": {"fov_y_deg": 45}}},
    ]);
    ops.as_array_mut().unwrap().extend(things.as_array().unwrap().iter().cloned());
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn shot(gpu: &Gpu, r: &mut Renderer, w: &World, name: &str) -> RgbaImage {
    let img = r.capture(gpu, w, &View::for_world(w), 480, 320).unwrap();
    img.save(out_dir().join(format!("sprays_{name}.png"))).unwrap();
    img
}

/// How much light the picture `a` has over `b`, and where its middle is.
fn added(a: &RgbaImage, b: &RgbaImage) -> (f64, [f64; 2]) {
    let (mut sum, mut at) = (0.0, [0.0; 2]);
    for ((x, y, p), q) in a.enumerate_pixels().zip(b.pixels()) {
        let d = (0..3).map(|k| (p.0[k] as f64 - q.0[k] as f64).abs()).sum::<f64>();
        // (Not the last bits, which temporal dither may move.)
        if d > 6.0 {
            sum += d;
            at = [at[0] + d * x as f64, at[1] + d * y as f64];
        }
    }
    (sum, at.map(|v| v / sum.max(1.0)))
}

fn emitter(extra: Value) -> Value {
    let mut p = json!({"burst": true, "max": 300, "lifetime": 2, "lifetime_jitter": 0, "speed": [1, 2.5], "drag": 0,
        "gravity": [0, -9.8, 0], "size": [0.12, 0.12], "lit": false, "color": [4, 1.5, 0.4, 1], "color_end": [4, 1.5, 0.4, 1], "age": 1});
    p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    p
}

fn at(y: f32, p: Value) -> Value {
    json!([{"op": "spawn", "name": "spray", "components": {"Transform": {"translation": [0, y, 0]}, "ParticleEmitter": p}}])
}

/// Drawn as cards or as solid things, particles fly the same way.
#[test]
fn cards_and_solids_agree() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let none = shot(&gpu, &mut r, &world(json!([])), "none");
    let moves = [
        ("floor", json!({"floor": {"height": 0.06, "bounce": 0.6}, "age": 0.9, "spread_deg": 60})),
        ("swirl", json!({"gravity": [0, 0, 0], "drag": 1, "swirl": {"speed": 2, "size": 1.2}, "age": 1.6})),
        (
            "whirl",
            json!({"gravity": [0, 0, 0], "drag": 2, "pulls": [{"at": [0.6, 0.5, 0], "strength": 8, "whirl": 3, "reach": 4}]}),
        ),
        (
            "split",
            json!({"gravity": [0, -1, 0], "speed": [2, 2], "split": {"at": 0.25, "into": 60, "speed": [1, 1.4]}, "age": 0.9}),
        ),
    ];
    for (name, extra) in moves {
        let cards = shot(&gpu, &mut r, &world(at(1.0, emitter(extra.clone()))), &format!("{name}_cards"));
        let mut p = emitter(extra);
        p["solid"] = json!(true);
        p["size"] = json!([1, 1]);
        let mut w = at(1.0, p);
        w[0]["components"]["MeshRenderer"] = json!({"mesh": {"shape": "sphere", "radius": 0.045}, "cast_shadows": false,
            "material": {"base_color": [1, 0.5, 0.2, 1], "unlit": true}});
        let solid = shot(&gpu, &mut r, &world(w), &format!("{name}_solid"));
        let ((a, [ax, ay]), (b, [bx, by])) = (added(&cards, &none), added(&solid, &none));
        assert!(a > 20_000.0 && b > 20_000.0, "{name}: {a} {b}");
        assert!((ax - bx).abs() < 8.0 && (ay - by).abs() < 8.0, "{name}: {ax},{ay} {bx},{by}");
        // And in the same places: most of what is a solid's is a card's too.
        let (mut both, mut all) = (0, 0);
        for ((c, s), n) in cards.pixels().zip(solid.pixels()).zip(none.pixels()) {
            let off = |p: &Rgba<u8>, by: i32| (0..3).map(|k| (p.0[k] as i32 - n.0[k] as i32).abs()).sum::<i32>() > by;
            if off(s, 60) {
                all += 1;
                both += off(c, 12) as u32;
            }
        }
        assert!(both * 10 > all * 8, "{name}: {both} of {all}");
    }
}

#[test]
fn solids_are_things_in_the_scene() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let chip = |visible: bool| {
        json!([{"op": "spawn", "name": "chips", "components": {"Transform": {"translation": [0, 0.8, 0]},
            "MeshRenderer": {"visible": visible, "mesh": {"shape": "cube", "size": [0.12, 0.05, 0.08]}, "material": {"base_color": [0.6, 0.3, 0.1, 1]}},
            "ParticleEmitter": emitter(json!({"solid": true, "size": [1, 1], "max": 120, "spread_deg": 80, "floor": {"height": 0.05}, "age": 1.5}))}}])
    };
    let on = shot(&gpu, &mut r, &world(chip(true)), "chips");
    let off = shot(&gpu, &mut r, &world(chip(false)), "chips_hidden");
    assert_eq!(r.stats.particles, 0);
    assert!(added(&on, &off).0 > 20_000.0);
    // They throw shadows: some of the floor is darker for them.
    let darker =
        on.pixels().zip(off.pixels()).filter(|(a, b)| (0..3).all(|k| (a.0[k] as i32) < b.0[k] as i32 - 12)).count();
    assert!(darker > 60, "{darker}");
}

#[test]
fn pictures_play_and_colours_change() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_sprays_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Four frames: red, green, blue, and one that is clear.
    let sheet = RgbaImage::from_fn(64, 64, |x, y| match (x / 32, y / 32) {
        (0, 0) => Rgba([255, 0, 0, 255]),
        (1, 0) => Rgba([0, 255, 0, 255]),
        (0, 1) => Rgba([0, 0, 255, 255]),
        _ => Rgba([255, 255, 255, 0]),
    });
    sheet.save(dir.join("sheet.png")).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let none = shot(&gpu, &mut r, &world(json!([])), "none");
    let one = |age: f32, extra: Value| {
        let mut p = json!({"max": 1, "lifetime": 3, "speed": [0, 0], "gravity": [0, 0, 0], "size": [1.6, 1.6], "color": [1, 1, 1, 1],
            "color_end": [1, 1, 1, 1], "fade": [0, 0], "spin_deg": 0, "age": age, "soft": 0.01, "picture": {"texture": "sheet.png", "across": 2, "down": 2}});
        p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        world(at(1.4, emitter(p)))
    };
    let mut middle =
        |age: f32, extra: Value, name: &str| shot(&gpu, &mut r, &one(age, extra), name).get_pixel(240, 150).0;
    // Once over its life: a frame each at 0, a third, two thirds and the end.
    for (k, age) in [(0, 0.02), (1, 1.0), (2, 2.0)] {
        let p = middle(age, json!({}), &format!("frame_{k}"));
        let others = [p[(k + 1) % 3], p[(k + 2) % 3]];
        assert!(p[k] as i32 > others[0].max(others[1]) as i32 + 60, "{age}: {p:?}");
    }
    let back = none.get_pixel(240, 150).0;
    let gone = middle(2.99, json!({}), "frame_3");
    assert!((0..3).all(|k| gone[k].abs_diff(back[k]) < 12), "{gone:?} {back:?}");
    // At two frames a second it has gone round by then.
    let p = middle(
        2.0,
        json!({"picture": {"texture": "sheet.png", "across": 2, "down": 2, "frames_per_second": 2}}),
        "looped",
    );
    assert!(p[0] as i32 > p[2] as i32 + 60, "{p:?}");
    // Colours along a life, in order.
    let keys = json!({"picture": null, "size": [0.1, 0.1], "over_life": [
        {"at": 0, "size": 2, "color": [0, 0, 3, 1]}, {"at": 0.5, "size": 2, "color": [3, 0, 0, 1]}, {"at": 1, "size": 0.1, "color": [0, 3, 0, 1]}]});
    let (early, half) = (middle(0.1, keys.clone(), "key_0"), middle(1.5, keys, "key_1"));
    assert!(early[2] > early[0] && half[0] as i32 > half[2] as i32 + 60, "{early:?} {half:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_thing_sheds_particles_from_its_surface() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let ball = json!({"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [1.2, 1.4, 0]},
        "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.6}, "material": {"base_color": [0.02, 0.02, 0.02, 1]}}}});
    let none = shot(&gpu, &mut r, &world(json!([ball])), "ball");
    let shed = json!({"surface_of": "ball", "speed": [0.3, 0.4], "spread_deg": 0, "gravity": [0, 0, 0], "age": 0.6, "size": [0.05, 0.05]});
    let mut all = at(0.0, emitter(shed));
    all.as_array_mut().unwrap().push(ball);
    let on = shot(&gpu, &mut r, &world(all), "shed");
    let (much, [x, y]) = added(&on, &none);
    // Round the ball, though the emitter itself is elsewhere.
    assert!(much > 15_000.0 && (x - 317.0).abs() < 12.0 && (y - 130.0).abs() < 25.0, "{much} {x} {y}");
}

#[test]
fn trails_show_where_a_thing_has_been() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let none = shot(&gpu, &mut r, &world(json!([])), "none");
    let arc = |edge: f32| -> Vec<[f32; 7]> {
        (0..12)
            .map(|i| {
                let a = i as f32 / 11.0 * 2.4;
                let (x, y) = (-a.cos(), a.sin());
                [x, 1.0 + y, 0.0, x * (1.0 + edge), 1.0 + y * (1.0 + edge), 0.0, 0.4 * (1.0 - i as f32 / 11.0)]
            })
            .collect()
    };
    let trail = |t: Value| {
        world(
            json!([{"op": "spawn", "name": "tip", "components": {"Transform": {"translation": [0.7, 1.7, 0]}, "Trail": t}}]),
        )
    };
    let line = shot(&gpu, &mut r, &trail(json!({"width": [0.15, 0], "points": arc(0.0)})), "trail");
    let sheet = shot(
        &gpu,
        &mut r,
        &trail(json!({"edge": [0, 0.6, 0], "glows": true, "color": [0.6, 1.5, 4, 0.8], "points": arc(0.6)})),
        "swipe",
    );
    let (a, b) = (added(&line, &none), added(&sheet, &none));
    assert!(a.0 > 30_000.0 && b.0 > a.0 * 1.5, "{a:?} {b:?}");
    // Stronger where it was last, on the right.
    let blue = |x: u32| sheet.get_pixel(x, 100).0[2] as i32 - none.get_pixel(x, 100).0[2] as i32;
    let (left, right) = ((130..240).map(blue).max().unwrap(), (240..350).map(blue).max().unwrap());
    assert!(a.1[0] > 245.0 && right > left + 20, "{a:?} {left} {right}");
    assert_eq!(r.stats.particles, 1);
    assert!(
        added(&shot(&gpu, &mut r, &trail(json!({"visible": false, "points": arc(0.0)})), "trail_off"), &none).0 < 1.0
    );
}

/// How large the things about them are makes no difference to how particles leave them.
#[test]
fn scale_is_minded() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let none = shot(&gpu, &mut r, &world(json!([])), "none");
    let shed = |scale: f32, radius: f32| {
        let mut all =
            at(0.0, emitter(json!({"surface_of": "ball", "speed": [0.5, 0.5], "spread_deg": 0, "gravity": [0, 0, 0]})));
        all.as_array_mut().unwrap().push(json!({"op": "spawn", "name": "ball", "components": {
            "Transform": {"translation": [0, 1.4, 0], "scale": [scale, scale, scale]},
            "MeshRenderer": {"visible": false, "mesh": {"shape": "sphere", "radius": radius}}}}));
        world(all)
    };
    let (a, b) = (shot(&gpu, &mut r, &shed(1.0, 0.4), "shed_1"), shot(&gpu, &mut r, &shed(0.01, 40.0), "shed_100"));
    let off = added(&a, &b).0 / added(&a, &none).0;
    assert!(off < 0.02, "{off}");

    // A chip as its entity is sized.
    let chips = |scale: f32, side: f32| {
        world(json!([{"op": "spawn", "name": "chips", "components": {
            "Transform": {"translation": [0, 1, 0], "scale": [scale, scale, scale]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [side, side, side]}},
            "ParticleEmitter": emitter(json!({"solid": true, "size": [1, 1], "speed": [2.0 / scale, 2.0 / scale], "age": 0.4}))}}]))
    };
    let (a, b) = (shot(&gpu, &mut r, &chips(1.0, 0.1), "chips_1"), shot(&gpu, &mut r, &chips(0.05, 2.0), "chips_20"));
    let off = added(&a, &b).0 / added(&a, &none).0;
    assert!(added(&a, &none).0 > 10_000.0 && off < 0.02, "{off}");
}

#[test]
fn particles_come_off_ground_and_what_changes_shape() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let dust = |height: f32| {
        let mut all =
            at(0.0, emitter(json!({"surface_of": "land", "speed": [0, 0], "gravity": [0, 0, 0], "max": 800})));
        all.as_array_mut().unwrap().push(json!({"op": "spawn", "name": "land", "components": {
            "Transform": {"translation": [0, height, 0]}, "Terrain": {"size": [8, 8]}}}));
        world(all)
    };
    let mut bare = dust(0.4);
    let e = bare.find("spray").unwrap();
    bare.despawn(e);
    let (on, off) = (shot(&gpu, &mut r, &dust(0.4), "land"), shot(&gpu, &mut r, &bare, "land_bare"));
    // All over it, not from one point.
    let columns =
        |x: u32| (0..320).any(|y| (0..3).any(|k| on.get_pixel(x, y).0[k].abs_diff(off.get_pixel(x, y).0[k]) > 20));
    let wide = (0..480).filter(|x| columns(*x)).count();
    assert!(wide > 200, "{wide}");
}

#[test]
fn sparks_stay_seen() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let none = shot(&gpu, &mut r, &world(json!([])), "none");
    // Come to rest on the floor, streaks are dots.
    let rest =
        json!({"stretch": 0.03, "floor": {"height": 0.05, "bounce": 0, "grip": 0.9}, "age": 1.9, "fade": [0, 0]});
    let still = shot(&gpu, &mut r, &world(at(0.5, emitter(rest))), "rest");
    assert!(added(&still, &none).0 > 20_000.0, "{:?}", added(&still, &none));
    // Blown sideways without drag, a streak lies along the way it goes, floor or none.
    let rain = json!({"max": 1, "speed": [0, 0], "gravity": [0, 0, 0], "wind": [2, 0, 0], "stretch": 0.4, "age": 0.1, "fade": [0, 0]});
    let mut landing = rain.clone();
    landing["floor"] = json!({"height": -5});
    let (a, b) = (
        shot(&gpu, &mut r, &world(at(1.4, emitter(rain))), "rain"),
        shot(&gpu, &mut r, &world(at(1.4, emitter(landing))), "rain_floor"),
    );
    assert!(added(&a, &none).0 > 1_000.0 && added(&a, &b).0 < added(&a, &none).0 * 0.05);
    // Of shells half thinned out, each is seen before it bursts or not at all.
    let shells = |age: f32| {
        let p = json!({"max": 512, "intensity": 0.5, "speed": [2, 2], "spread_deg": 80, "gravity": [0, 0, 0], "fade": [0, 0], "age": age,
            "size": [0.1, 0.1], "split": {"at": 0.5, "into": 64, "speed": [0.2, 0.2], "keep": 0, "size": 1}});
        world(at(1.4, emitter(p)))
    };
    let (before, after) =
        (shot(&gpu, &mut r, &shells(0.98), "shells"), shot(&gpu, &mut r, &shells(1.03), "shells_burst"));
    let (mut lost, mut all) = (0, 0);
    for (x, y, p) in after.enumerate_pixels() {
        if (0..3).any(|k| p.0[k].abs_diff(none.get_pixel(x, y).0[k]) > 40) {
            all += 1;
            let near =
                (x.max(9) - 9..(x + 10).min(480)).flat_map(|x| (y.max(9) - 9..(y + 10).min(320)).map(move |y| (x, y)));
            lost += !near.into_iter().any(|(x, y)| before.get_pixel(x, y).0[0].abs_diff(none.get_pixel(x, y).0[0]) > 20)
                as u32;
        }
    }
    assert!(all > 40 && lost * 20 < all, "{lost} of {all}");
}

/// Seen without perspective, what is behind a wall is hidden like anything else.
#[test]
fn walls_hide_them_in_a_flat_view() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let scene = |p: Value, t: Value| {
        let mut w = world(json!([
            {"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [0, 1.5, 2]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [9, 6, 0.2]}}}},
            {"op": "spawn", "name": "spray", "components": {"Transform": {"translation": [0, 1, 0]}, "ParticleEmitter": p, "Trail": t}}]));
        let e = w.find("camera").unwrap();
        w.set_json(e, "Camera", json!({"ortho_height": 4})).unwrap();
        w
    };
    let trail = json!({"width": [0.3, 0.3], "points": [[-1, 1, 0, 0, 0, 0, 0.2], [0, 1.5, 0, 0, 0, 0, 0.1], [1, 1, 0, 0, 0, 0, 0]]});
    let on = shot(&gpu, &mut r, &scene(emitter(json!({"gravity": [0, 0, 0]})), trail), "flat");
    let off = shot(&gpu, &mut r, &scene(json!({"visible": false}), json!({"visible": false})), "flat_bare");
    assert!(added(&on, &off).0 < 1.0, "{:?}", added(&on, &off));
}

/// However bright a spark or a ribbon is asked to be, the picture has no black holes where it is.
#[test]
fn a_spark_past_all_brightness_is_white() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let hot = [1e30, 1e30, 1e30, 1.0];
    let points: Vec<[f32; 7]> = (0..9).map(|i| [i as f32 * 0.5 - 2.0, 2.4, 0.0, 0.0, 0.0, 0.0, 0.0]).collect();
    let w = world(json!([
        {"op": "spawn", "components": {"Transform": {"translation": [0, 1, 0]}, "ParticleEmitter": {"max": 40, "age": 1.0,
            "gravity": [0, 0, 0], "speed": [0.2, 0.5], "lit": false, "blend": "additive", "color": hot, "color_end": hot}}},
        {"op": "spawn", "components": {"Transform": {}, "Trail": {"width": [0.3, 0.3], "color": hot, "color_end": hot, "glows": true, "points": points}}}]));
    let view = View::look_at(glam::Vec3::new(0.0, 1.5, 6.0), glam::Vec3::new(0.0, 1.5, 0.0), 45.0);
    let img = r.capture(&gpu, &w, &view, 160, 120).unwrap();
    let px = img.get_pixel(80, 72);
    assert!(px[0] > 200 && px[1] > 200 && px[2] > 200, "{px:?}");
}
