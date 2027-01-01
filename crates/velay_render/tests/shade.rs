//! Finer shading: light between near surfaces (`Environment::near_light`), a sun with a width
//! (`Light::width_deg`) and `Decal`s.

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

fn world(env: Value, ops: Value) -> World {
    let mut e =
        json!({"sky_zenith": [0.5, 0.5, 0.5], "sky_horizon": [0.5, 0.5, 0.5], "ground": [0.5, 0.5, 0.5], "bloom": 0});
    e.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
    let mut all = json!([{"op": "spawn", "name": "env", "components": {"Environment": e}}]);
    all.as_array_mut().unwrap().extend(ops.as_array().unwrap().iter().cloned());
    let ops: Vec<Op> = serde_json::from_value(all).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn block(at: [f32; 3], size: [f32; 3], color: [f32; 3]) -> Value {
    json!({"op": "spawn", "components": {"Transform": {"translation": at}, "MeshRenderer": {
        "mesh": {"shape": "cube", "size": size}, "material": {"base_color": [color[0], color[1], color[2], 1], "roughness": 1}}}})
}

fn sun(rotation: [f32; 3], more: Value) -> Value {
    let mut l = json!({"kind": "directional", "intensity": 3});
    l.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    json!({"op": "spawn", "components": {"Transform": {"rotation": rotation}, "Light": l}})
}

/// Where a point of the world is on the picture.
fn on_screen(v: &View, p: [f32; 3]) -> (u32, u32) {
    let n = (v.proj_matrix(W as f32 / H as f32) * v.view_matrix()).project_point3(p.into());
    (((n.x * 0.5 + 0.5) * W as f32) as u32, ((0.5 - n.y * 0.5) * H as f32) as u32)
}

/// The mean of the 5 by 5 pixels round a point of the world.
fn at(img: &RgbaImage, v: &View, p: [f32; 3]) -> [f32; 3] {
    let (x, y) = on_screen(v, p);
    let mut sum = [0.0; 3];
    for k in 0..25 {
        let q = img.get_pixel((x + k % 5).saturating_sub(2), (y + k / 5).saturating_sub(2));
        (0..3).for_each(|c| sum[c] += q[c] as f32 / 25.0);
    }
    sum
}

const WHITE: [f32; 3] = [0.8, 0.8, 0.8];

#[test]
fn corners_darken_and_the_open_floor_does_not() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let ops =
        json!([block([0.0, -0.5, 0.0], [20.0, 1.0, 20.0], WHITE), block([0.0, 1.5, -2.0], [20.0, 3.0, 1.0], WHITE)]);
    for (samples, ortho) in [(1, false), (4, false), (4, true)] {
        let mut v = View::look_at(Vec3::new(0.0, 3.0, 5.0), Vec3::new(0.0, 0.0, 0.0), 50.0);
        if ortho {
            v.ortho_height = 6.0;
        }
        let env = |near: Value| json!({"edge_samples": samples, "near_light": near});
        let off = r.capture(&gpu, &world(env(Value::Null), ops.clone()), &v, W, H).unwrap();
        let on = r.capture(&gpu, &world(env(json!({"bounce": 0})), ops.clone()), &v, W, H).unwrap();
        on.save(out_dir().join(format!("near_corner_{samples}_{ortho}.png"))).unwrap();
        let (corner, open) = ([0.0, 0.0, -1.4], [0.0, 0.0, 1.5]);
        let (a, b) = (at(&off, &v, corner)[0], at(&on, &v, corner)[0]);
        assert!(b < a * 0.86, "{samples} {ortho}: the corner was {a}, is {b}");
        let (a, b) = (at(&off, &v, open)[0], at(&on, &v, open)[0]);
        assert!((a - b).abs() < 3.0, "{samples} {ortho}: the open floor was {a}, is {b}");
        // What the walls take from each other they give back, white as they are.
        let both = r.capture(&gpu, &world(env(json!({})), ops.clone()), &v, W, H).unwrap();
        let (dark, given) = (at(&on, &v, corner)[0], at(&both, &v, corner)[0]);
        assert!(given > dark + 5.0, "{samples} {ortho}: {dark} without what is thrown, {given} with");
    }
}

#[test]
fn a_red_wall_reddens_the_floor_beside_it() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 3.0, 5.0), Vec3::ZERO, 50.0);
    // The sun shines level on the wall, and hardly at all on the floor.
    let ops = json!([
        block([0.0, -0.5, 0.0], [20.0, 1.0, 20.0], WHITE),
        block([0.0, 1.5, -2.0], [20.0, 3.0, 1.0], [0.8, 0.05, 0.05]),
        sun([-3.0, 0.0, 0.0], json!({"cast_shadows": false})),
    ]);
    let img = r.capture(&gpu, &world(json!({"near_light": {}}), ops), &v, W, H).unwrap();
    img.save(out_dir().join("near_bounce.png")).unwrap();
    let (by, away) = (at(&img, &v, [0.0, 0.0, -1.2]), at(&img, &v, [0.0, 0.0, 1.5]));
    assert!(by[0] - by[1] > 20.0 && (away[0] - away[1]).abs() < 6.0, "{by:?} by it, {away:?} away");
}

#[test]
fn sunlight_is_not_greyed_as_the_light_all_round_is() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 3.0, 5.0), Vec3::ZERO, 50.0);
    // In a corner that faces the sun, nothing but the sun: no light all round to lose.
    let ops = json!([
        block([0.0, -0.5, 0.0], [20.0, 1.0, 20.0], WHITE),
        block([0.0, 1.5, -2.0], [20.0, 3.0, 1.0], WHITE),
        sun([-45.0, 0.0, 0.0], json!({})),
    ]);
    let shot = |r: &mut Renderer, near: Value| {
        r.capture(&gpu, &world(json!({"ambient_intensity": 0, "near_light": near}), ops.clone()), &v, W, H).unwrap()
    };
    let (off, on) = (shot(&mut r, Value::Null), shot(&mut r, json!({"bounce": 0})));
    let most = off.as_raw().iter().zip(on.as_raw()).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(most <= 6, "off by {most}");
}

#[test]
fn under_lamps_and_a_coloured_sky_the_open_floor_stays_as_it_was() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 6.0, 6.0), Vec3::ZERO, 50.0);
    let lamp = |at: [f32; 3], l: Value| json!({"op": "spawn", "components": {"Transform": {"translation": at, "rotation": [-90, 0, 0]}, "Light": l}});
    let ops = json!([
        block([0.0, -0.5, 0.0], [40.0, 1.0, 40.0], [0.7, 0.4, 0.2]),
        lamp([-2.0, 2.0, 0.0], json!({"kind": "point", "intensity": 8, "color": [1, 0.6, 0.3], "range": 12})),
        lamp([2.0, 3.0, 1.0], json!({"kind": "spot", "intensity": 20, "range": 12, "spot_angle_deg": 30})),
        lamp([0.0, 3.0, -2.0], json!({"kind": "rect", "intensity": 4, "size": [1, 1], "range": 12})),
        sun([-50.0, 30.0, 0.0], json!({"width_deg": 1})),
    ]);
    let env = |near: Value| json!({"atmosphere": {}, "fog_density": 0.02, "near_light": near});
    let off = r.capture(&gpu, &world(env(Value::Null), ops.clone()), &v, W, H).unwrap();
    let on = r.capture(&gpu, &world(env(json!({})), ops), &v, W, H).unwrap();
    on.save(out_dir().join("near_lamps.png")).unwrap();
    let most = off.as_raw().iter().zip(on.as_raw()).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(most <= 3, "off by {most}");
}

#[test]
fn a_small_thing_has_a_shadow_where_it_stands() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // Pegs too thin for the shadow maps of so wide a world, seen from near by.
    let mut ops = vec![block([0.0, -0.5, 0.0], [400.0, 1.0, 400.0], WHITE), sun([-35.0, 90.0, 0.0], json!({}))];
    ops.push(block([0.0, 0.03, 0.0], [0.012, 0.06, 0.3], WHITE));
    let v = View::look_at(Vec3::new(0.0, 0.5, 0.45), Vec3::ZERO, 50.0);
    let env = |c: f32| json!({"near_light": {"occlusion": 0, "bounce": 0, "contact": c}});
    let off = r.capture(&gpu, &world(env(0.0), json!(ops)), &v, W, H).unwrap();
    let on = r.capture(&gpu, &world(env(1.0), json!(ops)), &v, W, H).unwrap();
    on.save(out_dir().join("near_contact.png")).unwrap();
    // (It shines toward -x.)
    let (behind, before) = ([-0.03, 0.0, 0.0], [0.05, 0.0, 0.0]);
    assert!(at(&on, &v, behind)[0] < 0.8 * at(&on, &v, before)[0], "{:?}", at(&on, &v, behind));
    assert!((at(&on, &v, before)[0] - at(&off, &v, before)[0]).abs() < 3.0);
}

#[test]
fn a_wide_sun_softens_a_shadow_with_the_height_it_falls_from() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 7.0, 0.01), Vec3::ZERO, 50.0);
    // Two bars across, one near the floor and one well above it, the sun straight down.
    let ops = |width: f32| {
        json!([
            block([0.0, -0.5, 0.0], [30.0, 1.0, 30.0], WHITE),
            block([-2.0, 0.15, 0.0], [1.0, 0.1, 8.0], WHITE),
            block([1.5, 9.0, 0.0], [1.0, 0.1, 8.0], WHITE),
            sun([-90.0, 0.0, 0.0], json!({"width_deg": width})),
        ])
    };
    // How many pixels of a row the shadow's edge is between light and dark over.
    let edge = |img: &RgbaImage, from: f32, to: f32| {
        let ((a, y), (b, _)) = (on_screen(&v, [from, 0.0, 0.0]), on_screen(&v, [to, 0.0, 0.0]));
        let row: Vec<f32> = (a..=b).map(|x| img.get_pixel(x, y)[0] as f32).collect();
        let (lo, hi) = row.iter().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
        row.iter().filter(|v| **v > lo + 0.15 * (hi - lo) && **v < hi - 0.15 * (hi - lo)).count()
    };
    let small = r.capture(&gpu, &world(json!({}), ops(0.0)), &v, W, H).unwrap();
    let wide = r.capture(&gpu, &world(json!({}), ops(6.0)), &v, W, H).unwrap();
    wide.save(out_dir().join("wide_sun.png")).unwrap();
    // (The low bar hides its own shadow from above, but for its edge; the high one is out of view.)
    let (far0, far1) = (edge(&small, 1.6, 3.4), edge(&wide, 1.6, 3.4));
    assert!(far1 > far0 + 8, "{far0} pixels, then {far1}");
    // The open floor stays as bright: it doesn't shade itself.
    let (a, b) = (at(&small, &v, [-0.5, 0.0, 2.0])[0], at(&wide, &v, [-0.5, 0.0, 2.0])[0]);
    assert!((a - b).abs() < 2.0, "{a} {b}");
}

fn decal(place: Value, decal: Value) -> Value {
    json!({"op": "spawn", "name": "mark", "components": {"Transform": place, "Decal": decal}})
}

#[test]
fn a_decal_lies_on_what_it_touches_and_is_lit_with_it() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 4.0, 5.0), Vec3::ZERO, 50.0);
    // Across the edge of a step, on both of its levels.
    let ops = |mark: Value| {
        json!([
            block([0.0, -0.5, 0.0], [20.0, 1.0, 20.0], WHITE),
            block([-5.0, 0.1, 0.0], [10.0, 0.2, 20.0], WHITE),
            sun([-60.0, 20.0, 0.0], json!({})),
            mark,
        ])
    };
    let red = json!({"size": [2, 2], "depth": 1, "material": {"base_color": [0.8, 0.02, 0.02, 1], "roughness": 1}});
    let solid = block([0.0, -8.0, 0.0], [1.0, 1.0, 1.0], WHITE);
    for samples in [1, 4] {
        let env = json!({"edge_samples": samples});
        let bare = r.capture(&gpu, &world(env.clone(), ops(solid.clone())), &v, W, H).unwrap();
        let img = r.capture(&gpu, &world(env.clone(), ops(decal(json!({}), red.clone()))), &v, W, H).unwrap();
        img.save(out_dir().join("decal.png")).unwrap();
        for p in [[0.7, 0.0, 0.0], [-0.5, 0.2, 0.0]] {
            let c = at(&img, &v, p);
            assert!(c[0] > 150.0 && c[1] < 80.0, "{p:?}: {c:?}");
        }
        for p in [[1.4, 0.0, 0.0], [-1.5, 0.2, 0.0], [0.7, 0.0, 1.4]] {
            assert_eq!(at(&img, &v, p), at(&bare, &v, p), "outside it, at {p:?}");
        }
        // Half as much of it, half the way there.
        let mut half = red.clone();
        half["material"]["opacity"] = json!(0.5);
        let img = r.capture(&gpu, &world(env, ops(decal(json!({}), half))), &v, W, H).unwrap();
        let c = at(&img, &v, [0.7, 0.0, 0.0]);
        assert!(c[1] > 100.0 && c[1] < at(&bare, &v, [0.7, 0.0, 0.0])[1] - 20.0, "{c:?}");
    }
}

#[test]
fn a_decal_keeps_to_its_shape_its_surface_and_its_order() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 5.0, 0.01), Vec3::ZERO, 50.0);
    let floor = json!({"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": {"base_color": [0.8, 0.8, 0.8, 1]}}}});
    let dot = |more: Value| {
        let mut d = json!({"size": [2, 2], "material": {"base_color": [0, 0, 0, 1], "roughness": 1}});
        d.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        d
    };
    let shot = |r: &mut Renderer, marks: Vec<Value>| {
        let mut ops = vec![floor.clone()];
        ops.extend(marks);
        r.capture(&gpu, &world(json!({}), json!(ops)), &v, W, H).unwrap()
    };
    let (middle, corner, aside) = ([0.0, 0.0, 0.0], [0.85, 0.0, 0.85], [0.75, 0.0, 0.0]);
    let square = shot(&mut r, vec![decal(json!({}), dot(json!({})))]);
    let round = shot(&mut r, vec![decal(json!({}), dot(json!({"shape": "round"})))]);
    let soft = shot(&mut r, vec![decal(json!({}), dot(json!({"shape": "round", "soft": 1})))]);
    square.save(out_dir().join("decal_square.png")).unwrap();
    round.save(out_dir().join("decal_round.png")).unwrap();
    soft.save(out_dir().join("decal_soft.png")).unwrap();
    assert!(at(&square, &v, corner)[0] < 100.0 && at(&round, &v, corner)[0] > 110.0);
    assert!(at(&round, &v, middle)[0] < 100.0 && at(&round, &v, aside)[0] < 100.0);
    assert!(at(&soft, &v, aside)[0] > at(&round, &v, aside)[0] + 30.0);
    // Named for something else, it leaves the floor alone; named for the floor, it lies there.
    let other = shot(&mut r, vec![decal(json!({}), dot(json!({"on": "door"})))]);
    let on = shot(&mut r, vec![decal(json!({}), dot(json!({"on": "floor"})))]);
    assert!(at(&other, &v, middle)[0] > 110.0 && at(&on, &v, middle) == at(&square, &v, middle));
    // The higher order is on top, whichever came first.
    let green = json!({"base_color": [0, 0.8, 0, 1], "roughness": 1});
    let above = decal(json!({}), dot(json!({"order": 2, "material": green})));
    let mut below = decal(json!({}), dot(json!({"order": 1})));
    below["name"] = json!("below");
    for marks in [vec![above.clone(), below.clone()], vec![below, above]] {
        let c = at(&shot(&mut r, marks), &v, middle);
        assert!(c[1] > c[0] + 60.0, "{c:?}");
    }
    // Turned to a wall it finds no floor.
    let up = shot(&mut r, vec![decal(json!({"rotation": [90, 0, 0]}), dot(json!({})))]);
    assert!(at(&up, &v, middle)[0] > 110.0);
}

#[test]
fn a_decal_lies_on_ground_and_on_what_hangs_from_the_one_it_is_for() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 6.0, 0.01), Vec3::ZERO, 50.0);
    let blue = json!({"base_color": [0, 0.05, 0.9, 1], "roughness": 1});
    let blue_at = |img: &RgbaImage, p: [f32; 3]| {
        let c = at(img, &v, p);
        c[2] > c[0] + 60.0
    };
    // Over a road and the ground beside it.
    let land = json!([
        {"op": "spawn", "components": {"Terrain": {"size": [40, 40], "hills": [{"height": 0.5, "breadth": 8}]}}},
        {"op": "spawn", "components": {"Spline": {"points": [[-10, 0, 0], [10, 0, 0]]}, "Road": {"width": 1.5}}},
        decal(json!({}), json!({"size": [2, 3], "depth": 6, "material": blue})),
    ]);
    let img = r.capture(&gpu, &world(json!({}), land), &v, W, H).unwrap();
    img.save(out_dir().join("decal_land.png")).unwrap();
    assert!(blue_at(&img, [0.0, 0.0, 0.0]) && blue_at(&img, [0.5, 0.0, 1.2]) && !blue_at(&img, [2.0, 0.0, 0.0]));
    // For a cart: on it and its box, not on the floor beside.
    let mut lid = block([0.0, 0.3, 0.0], [0.4, 0.2, 0.4], WHITE);
    lid["components"]["Parent"] = json!({"entity": "cart"});
    let mut cart = block([0.0, 0.2, 0.0], [1.0, 0.4, 1.0], WHITE);
    cart["name"] = json!("cart");
    let on = json!([
        block([0.0, -0.5, 0.0], [20.0, 1.0, 20.0], WHITE),
        cart,
        lid,
        decal(json!({}), json!({"size": [3, 3], "depth": 2, "on": "cart", "material": blue})),
    ]);
    let img = r.capture(&gpu, &world(json!({}), on), &v, W, H).unwrap();
    assert!(blue_at(&img, [0.0, 0.6, 0.0]) && blue_at(&img, [0.4, 0.4, 0.4]) && !blue_at(&img, [1.0, 0.0, 0.0]));
}

#[test]
fn a_decal_follows_what_moves_under_it() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 5.0, 0.01), Vec3::ZERO, 50.0);
    let lift = |x: f32| {
        json!([
            {"op": "spawn", "name": "slab", "components": {"Transform": {"translation": [x, 0, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [2, 0.2, 2]}, "material": {"base_color": [0.8, 0.8, 0.8, 1]}}}},
            decal(json!({}), json!({"size": [1, 1], "material": {"base_color": [0.8, 0, 0, 1]}})),
        ])
    };
    let red = |img: &RgbaImage, p: [f32; 3]| {
        let c = at(img, &v, p);
        c[0] > c[1] + 60.0
    };
    // The one renderer: what it kept of the first must not be what it draws for the next.
    let a = r.capture(&gpu, &world(json!({}), lift(0.0)), &v, W, H).unwrap();
    assert!(red(&a, [-0.3, 0.1, 0.0]) && red(&a, [0.3, 0.1, 0.0]));
    let b = r.capture(&gpu, &world(json!({}), lift(1.0)), &v, W, H).unwrap();
    assert!(!red(&b, [-0.3, 0.1, 0.0]) && red(&b, [0.3, 0.1, 0.0]));
    let c = r.capture(&gpu, &world(json!({}), lift(9.0)), &v, W, H).unwrap();
    assert!(!red(&c, [0.3, 0.1, 0.0]));
}

#[test]
fn a_decal_stays_on_top_of_a_road_however_large_it_is() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    for height in [5.0, 60.0] {
        let v = View::look_at(Vec3::new(0.0, height, 0.01), Vec3::ZERO, 50.0);
        let ops = json!([
            {"op": "spawn", "components": {"Spline": {"points": [[-90, 0, 0], [90, 0, 0]]}, "Road": {"width": 30}}},
            decal(json!({}), json!({"size": [16, 16], "material": {"base_color": [0.9, 0, 0, 1], "roughness": 1}})),
        ]);
        let img = r.capture(&gpu, &world(json!({}), ops), &v, W, H).unwrap();
        for p in [[0.0, 0.0, 0.0], [2.0, 0.0, 1.5], [-3.0, 0.0, -1.0]] {
            let c = at(&img, &v, p);
            assert!(c[0] > c[1] + 60.0, "from {height} m, at {p:?}: {c:?}");
        }
    }
}

#[test]
fn a_decal_is_clean_to_its_ends_and_may_be_mirrored() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 14.0, 0.01), Vec3::ZERO, 50.0);
    let floor = block([0.0, -0.5, 0.0], [40.0, 1.0, 40.0], WHITE);
    let line = json!({"size": [8, 0.3], "material": {"base_color": [0, 0, 0, 1], "roughness": 1}});
    let shot = |r: &mut Renderer, place: Value| {
        let ops = json!([floor.clone(), decal(place, line.clone())]);
        r.capture(&gpu, &world(json!({}), ops), &v, W, H).unwrap()
    };
    let img = shot(&mut r, json!({}));
    let dark = |p: [f32; 3]| {
        let (x, y) = on_screen(&v, p);
        (y - 1..=y + 1).map(|y| img.get_pixel(x, y)[0]).min().unwrap()
    };
    // As dark near its end as in its middle.
    assert!(dark([3.7, 0.0, 0.0]) <= dark([0.0, 0.0, 0.0]) + 12, "{} {}", dark([3.7, 0.0, 0.0]), dark([0.0; 3]));
    let turned = shot(&mut r, json!({"scale": [-1, 1, 1]}));
    let most = img.as_raw().iter().zip(turned.as_raw()).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(most <= 4, "mirrored, it is off by {most}");
}

#[test]
fn a_decal_minds_names_holes_and_meshes_built_by_the_game() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 5.0, 0.01), Vec3::ZERO, 50.0);
    let red = json!({"base_color": [0.9, 0, 0, 1], "roughness": 1});
    let mark = decal(json!({}), json!({"size": [2, 2], "on": "floor", "material": red}));
    let mut w = world(json!({}), json!([block([0.0, -0.5, 0.0], [20.0, 1.0, 20.0], WHITE), mark]));
    let is_red = |img: &RgbaImage| {
        let c = at(img, &v, [0.0; 3]);
        c[0] > c[1] + 60.0
    };
    assert!(!is_red(&r.capture(&gpu, &w, &v, W, H).unwrap()));
    // Only its name changes.
    let floor = w.view::<velay_core::MeshRenderer>().iter().map(|(e, _)| e).next().unwrap();
    w.set_name(floor, Some("floor".into())).unwrap();
    assert!(is_red(&r.capture(&gpu, &w, &v, W, H).unwrap()));
    // What is asked of a pixel is asked of the floor under it.
    let ids = r.capture_ids(&gpu, &w, &v, W, H, None).unwrap();
    assert_eq!(ids.ids[(H / 2 * W + W / 2) as usize], floor.0 as u32);
    // As it fades, nothing is left hanging in the air.
    let mut shown = w.get::<velay_core::MeshRenderer>(floor).unwrap();
    shown.material.opacity = 0.0;
    w.insert(floor, shown.clone());
    assert!(!is_red(&r.capture(&gpu, &w, &v, W, H).unwrap()));
    shown.material.opacity = 1.0;
    shown.mesh = velay_core::MeshSource::Asset { asset: "built/floor".into() };
    r.register_mesh(&gpu, "built/floor", &velay_core::mesh::cube(Vec3::new(6.0, 1.0, 6.0)));
    w.insert(floor, shown);
    assert!(is_red(&r.capture(&gpu, &w, &v, W, H).unwrap()));
}

#[test]
fn a_rug_does_not_mirror_the_room_as_the_floor_under_it_does() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 1.2, 4.0), Vec3::new(0.0, 0.3, 0.0), 50.0);
    let mut floor = block([0.0, -0.5, 0.0], [20.0, 1.0, 20.0], [0.05, 0.05, 0.05]);
    floor["components"]["MeshRenderer"]["material"]["roughness"] = json!(0.05);
    let mut glow = block([0.0, 1.0, -2.0], [6.0, 2.0, 0.2], WHITE);
    glow["components"]["MeshRenderer"]["material"]["emissive"] = json!([4, 0, 0]);
    let shot = |r: &mut Renderer, reflect: f32, rug: f32| {
        let m = json!({"base_color": [0.1, 0.1, 0.1, 1], "roughness": rug});
        let ops = json!([floor.clone(), glow.clone(), decal(json!({}), json!({"size": [3, 2], "material": m}))]);
        r.capture(&gpu, &world(json!({"screen_reflections": reflect}), ops), &v, W, H).unwrap()
    };
    let on_it = [0.0, 0.0, 0.3];
    let (without, with) = (at(&shot(&mut r, 0.0, 1.0), &v, on_it), at(&shot(&mut r, 1.0, 1.0), &v, on_it));
    assert!((with[0] - without[0]).abs() < 4.0, "a matte rug: {without:?}, then {with:?}");
    let wet = at(&shot(&mut r, 1.0, 0.03), &v, on_it);
    assert!(wet[0] > with[0] + 20.0, "a wet one: {wet:?}");
}

#[test]
fn by_moonlight_an_open_floor_keeps_its_light() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(0.0, 3.0, 5.0), Vec3::ZERO, 50.0);
    let ops = json!([
        block([0.0, -0.5, 0.0], [20.0, 1.0, 20.0], WHITE),
        sun([-50.0, 0.0, 0.0], json!({"unit": "lux", "intensity": 0.5})),
    ]);
    let env = |near: Value| json!({"ambient_intensity": 0, "exposure": 3000, "near_light": near});
    let off = at(&r.capture(&gpu, &world(env(Value::Null), ops.clone()), &v, W, H).unwrap(), &v, [0.0; 3]);
    let on = at(&r.capture(&gpu, &world(env(json!({})), ops), &v, W, H).unwrap(), &v, [0.0; 3]);
    assert!(off[0] > 40.0 && (off[0] - on[0]).abs() < 6.0, "{off:?}, then {on:?}");
}

/// Brighter than the picture's numbers go, a lamp is white with a lit floor round it, not black squares.
#[test]
fn a_glare_past_all_numbers_leaves_no_holes() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut lamp = block([0.0, 0.5, 0.0], [1.0, 1.0, 1.0], WHITE);
    lamp["components"]["MeshRenderer"]["material"]["emissive"] = json!([1e6, 1e6, 1e6]);
    let ops = json!([block([0.0, -0.5, 0.0], [20.0, 1.0, 20.0], WHITE), lamp]);
    let v = View::look_at(Vec3::new(0.0, 3.0, 5.0), Vec3::ZERO, 50.0);
    let on = r.capture(&gpu, &world(json!({"near_light": {}}), ops), &v, W, H).unwrap();
    on.save(out_dir().join("near_glare.png")).unwrap();
    assert!(on.pixels().all(|p| p[0] > 60), "{:?}", on.pixels().map(|p| p[0]).min());
    assert!(at(&on, &v, [0.0, 0.5, 0.5])[0] > 250.0);
}

/// The ground under a figure is darker, whichever way the scene is drawn; far off it is as it was, and so is the
/// figure itself.
#[test]
fn a_figure_shades_the_ground_it_stands_on() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_limbs_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("assets/column.glb"), skinned_column_glb(0.0, [1.0, 1.0, 1.0, 1.0])).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let figure = json!({"op": "spawn", "components": {
        "Transform": {}, "MeshRenderer": {"mesh": {"asset": "assets/column.glb"}}}});
    let ground = block([0.0, -0.45, 0.0], [20.0, 1.0, 20.0], WHITE);
    let scene = |shade: Value, samples: u32| {
        world(json!({"edge_samples": samples, "figure_shade": shade}), json!([figure, ground]))
    };
    for (samples, ortho) in [(1, false), (4, true)] {
        let mut v = View::look_at(Vec3::new(0.0, 4.0, 5.0), Vec3::new(0.0, 0.0, 0.0), 50.0);
        if ortho {
            v.ortho_height = 6.0;
        }
        let off = r.capture(&gpu, &scene(Value::Null, samples), &v, W, H).unwrap();
        let on = r.capture(&gpu, &scene(json!({}), samples), &v, W, H).unwrap();
        on.save(out_dir().join(format!("limbs_{samples}.png"))).unwrap();
        let change = |p: [f32; 3]| at(&on, &v, p)[0] / at(&off, &v, p)[0];
        let (beside, away, itself) = (change([0.4, 0.05, 0.4]), change([3.0, 0.05, 0.0]), change([0.0, 1.0, 0.25]));
        assert!(beside < 0.93 && away > 0.995 && itself > 0.99, "{samples}: {beside} {away} {itself}");
        let none = r.capture(&gpu, &scene(json!({"strength": 0}), samples), &v, W, H).unwrap();
        assert!(none == off, "nothing asked for changes nothing");
    }
    std::fs::remove_dir_all(&dir).ok();
}
