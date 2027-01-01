//! Light gathered by rays as a game runs (`RayTracing::bounce` and `RayTracing::lamps`).

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::World;
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

fn cube(name: &str, at: [f32; 3], size: [f32; 3], color: [f32; 3]) -> Value {
    json!({"op": "spawn", "name": name, "components": {"Transform": {"translation": at}, "MeshRenderer": {
        "mesh": {"shape": "cube", "size": size}, "material": {"base_color": [color[0], color[1], color[2], 1]}}}})
}

fn world(rays: Value, things: Vec<Value>) -> World {
    let mut ops = vec![json!({"op": "spawn", "name": "env", "components": {"Environment": {
        "sky_zenith": [0.4, 0.4, 0.4], "sky_horizon": [0.4, 0.4, 0.4], "ground": [0.4, 0.4, 0.4], "bloom": 0, "ambient_intensity": if things.iter().any(|t| t["name"] == "lamp") { 0.2 } else { 1.0 }, "ray_tracing": rays}}})];
    ops.extend(things);
    world_of(json!(ops))
}

/// Where a place is on the picture, and the mean of the pixels about it.
fn at(img: &RgbaImage, v: &View, p: [f32; 3]) -> [f32; 3] {
    let n = (v.proj_matrix(W as f32 / H as f32) * v.view_matrix()).project_point3(p.into());
    let (x, y) = (((n.x * 0.5 + 0.5) * W as f32) as u32, ((0.5 - n.y * 0.5) * H as f32) as u32);
    mean(img, [x - 2, y - 2, x + 3, y + 3])
}

fn shoot(r: &mut Renderer, gpu: &velay_render::Gpu, w: &World, v: &View, name: &str) -> RgbaImage {
    let img = r.capture(gpu, w, v, W, H).unwrap();
    img.save(out_dir().join(format!("cast_{name}.png"))).unwrap();
    img
}

/// A white floor with a red wall in the sun along its left, and a white one behind.
fn corner() -> Vec<Value> {
    vec![
        json!({"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-35, -70, 0]}}}),
        cube("floor", [0.0, -0.1, 0.0], [12.0, 0.2, 12.0], [0.7, 0.7, 0.7]),
        cube("red", [-2.0, 1.0, 0.0], [0.2, 2.0, 4.0], [0.9, 0.05, 0.05]),
    ]
}

fn over() -> View {
    View::look_at(Vec3::new(3.0, 4.0, 5.0), Vec3::new(-0.5, 0.3, 0.0), 45.0)
}

#[test]
fn a_red_wall_reddens_the_floor_beside_it() {
    let Some(gpu) = gpu().filter(|g| g.ray_tracing()) else { return };
    let mut r = Renderer::new(&gpu);
    let v = over();
    let off = shoot(&mut r, &gpu, &world(json!({"bounce": 0.0}), corner()), &v, "bounce_off");
    let on = shoot(&mut r, &gpu, &world(json!({"bounce": 1.0}), corner()), &v, "bounce_on");
    let red = |img: &RgbaImage, p| {
        let c = at(img, &v, p);
        c[0] - c[2]
    };
    let (near, far) = ([-1.5, 0.0, 0.0], [3.0, 0.0, -2.0]);
    println!("{:?} {:?} {:?} {:?}", at(&off, &v, near), at(&on, &v, near), at(&off, &v, far), at(&on, &v, far));
    assert!(red(&off, near).abs() < 2.0);
    assert!(red(&on, near) > 12.0, "{}", red(&on, near));
    assert!(red(&on, far) - red(&off, far) < red(&on, near) / 4.0, "less of it further off: {}", red(&on, far));
    // Where the sky is open all round, its light is what it was.
    for c in 0..3 {
        assert!((at(&on, &v, far)[c] - at(&off, &v, far)[c]).abs() < 8.0);
    }
}

#[test]
fn a_closed_room_has_only_the_light_that_gets_in() {
    let Some(gpu) = gpu().filter(|g| g.ray_tracing()) else { return };
    let mut r = Renderer::new(&gpu);
    let grey = [0.7, 0.7, 0.7];
    let room = |lamp: bool| {
        let mut all = vec![
            cube("floor", [0.0, -0.1, 0.0], [4.0, 0.2, 4.0], grey),
            cube("roof", [0.0, 3.1, 0.0], [4.4, 0.2, 4.4], grey),
            cube("back", [0.0, 1.5, -2.1], [4.4, 3.2, 0.2], grey),
            cube("front", [0.0, 1.5, 2.1], [4.4, 3.2, 0.2], grey),
            cube("left", [-2.1, 1.5, 0.0], [0.2, 3.2, 4.4], grey),
            cube("right", [2.1, 1.5, 0.0], [0.2, 3.2, 4.4], grey),
        ];
        if lamp {
            // A block that glows, and no lamp: only rays know that it lights what is round it.
            all.push(json!({"op": "spawn", "name": "glow", "components": {"Transform": {"translation": [-1.2, 0.3, -1.2]}, "MeshRenderer": {
                "mesh": {"shape": "cube", "size": [0.6, 0.6, 0.6]}, "material": {"base_color": [0, 0, 0, 1], "emissive": [4.0, 3.0, 1.0]}}}}));
        }
        all
    };
    let v = View::look_at(Vec3::new(1.5, 1.8, 1.7), Vec3::new(-0.3, 0.6, -1.0), 70.0);
    let spot = [0.2, 0.0, -1.0];
    let bright = |img: &RgbaImage, p| at(img, &v, p).iter().sum::<f32>() / 3.0;
    let off = bright(&shoot(&mut r, &gpu, &world(json!({}), room(false)), &v, "room_off"), spot);
    let dark = bright(&shoot(&mut r, &gpu, &world(json!({"bounce": 1.0}), room(false)), &v, "room_dark"), spot);
    let lit = shoot(&mut r, &gpu, &world(json!({"bounce": 1.0}), room(true)), &v, "room_glow");
    println!("{off} {dark} {:?}", at(&lit, &v, spot));
    // (The sky is nowhere to be seen, so what light is thrown about comes from nothing.)
    assert!(off > 90.0 && dark < 25.0, "{off} {dark}");
    assert!(bright(&lit, spot) > dark + 15.0 && at(&lit, &v, spot)[0] > at(&lit, &v, spot)[2] + 10.0);
}

/// A post between a lamp and the floor behind it, and `more` other lamps too far off to matter much there.
fn posts(casts: bool, more: usize) -> Vec<Value> {
    let mut all = vec![
        cube("floor", [0.0, -0.1, 0.0], [30.0, 0.2, 30.0], [0.6, 0.6, 0.6]),
        cube("post", [0.0, 0.75, 0.0], [0.6, 1.5, 0.6], [0.6, 0.6, 0.6]),
        json!({"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [-2.0, 2.0, 0.0]},
            "Light": {"kind": "point", "intensity": 8.0, "range": 9.0, "cast_shadows": casts}}}),
    ];
    for k in 0..more {
        // (Nearer to the eye and stronger, so that they come before it in any choice of a few.)
        let (x, z) = ((k % 20) as f32 * 0.6 - 6.0, 7.0 + (k / 20) as f32 * 0.5);
        all.push(
            json!({"op": "spawn", "name": format!("l{k}"), "components": {"Transform": {"translation": [x, 0.6, z]},
            "Light": {"kind": "point", "intensity": 1.0, "range": 3.0}}}),
        );
    }
    all
}

/// A glowing rectangle's shadow grows softer with how far off the thing stands.
#[test]
fn a_wide_lamp_has_soft_shadows() {
    let Some(gpu) = gpu().filter(|g| g.ray_tracing()) else { return };
    let mut r = Renderer::new(&gpu);
    let things = |at: f32, casts: bool| {
        vec![
            cube("floor", [0.0, -0.1, 0.0], [30.0, 0.2, 30.0], [0.6, 0.6, 0.6]),
            cube("slab", [-2.0, at, 0.0], [4.0, 0.1, 8.0], [0.6, 0.6, 0.6]),
            json!({"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [0.0, 4.0, 0.0], "rotation": [-90, 0, 0]},
                "Light": {"kind": "rect", "size": [1.0, 1.0], "intensity": 20.0, "range": 12.0, "cast_shadows": casts}}}),
        ]
    };
    // How many metres of the floor beside the slab's edge are neither dark nor light. (Seen from the open side.)
    let v = View::look_at(Vec3::new(5.0, 2.0, 0.0), Vec3::new(0.0, 0.0, 0.0), 40.0);
    let mut wide = |at: f32, name: &str| {
        let rays = json!({"lamps": true, "resolution": 1.0});
        let img = shoot(&mut r, &gpu, &world(rays.clone(), things(at, true)), &v, name);
        let free = shoot(&mut r, &gpu, &world(rays, things(at, false)), &v, "soft_free");
        let places = (0..90).map(|k| [k as f32 * 0.02 - 0.6, 0.0, 0.0]);
        let share = |p| (self::at(&img, &v, p)[0] - 20.0) / (self::at(&free, &v, p)[0] - 20.0);
        places.map(share).filter(|s| (0.25..0.9).contains(s)).count() as f32 * 0.02
    };
    let (near, far) = (wide(0.3, "soft_near"), wide(1.5, "soft_far"));
    println!("soft: {near} {far}");
    assert!(far > near + 0.15, "{near} {far}");
}

#[test]
fn every_lamp_of_many_casts_its_shadow() {
    let Some(gpu) = gpu().filter(|g| g.ray_tracing()) else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(1.0, 5.0, 6.0), Vec3::new(0.5, 0.0, 0.5), 50.0);
    // The middle of the post's shadow, and as far from the lamp beside it.
    let (shade, open) = ([1.0, 0.0, 0.0], [-2.0, 0.0, 2.2]);
    let bright = |img: &RgbaImage, p| at(img, &v, p).iter().sum::<f32>() / 3.0;
    let rays = json!({"lamps": true});
    let maps = shoot(&mut r, &gpu, &world(json!({}), posts(true, 0)), &v, "lamp_maps");
    assert!(r.stats.lamp_shadow_passes > 0);
    let traced = shoot(&mut r, &gpu, &world(rays.clone(), posts(true, 0)), &v, "lamp_rays");
    println!("{} {} {} {}", bright(&maps, shade), bright(&traced, shade), bright(&maps, open), bright(&traced, open));
    assert!(bright(&maps, open) > bright(&maps, shade) + 40.0);
    for p in [shade, open] {
        assert!((bright(&maps, p) - bright(&traced, p)).abs() < 6.0, "as the shadow maps have it");
    }
    // Two hundred lamps more, of which shadow maps serve a few.
    let crowd = shoot(&mut r, &gpu, &world(rays.clone(), posts(true, 200)), &v, "lamp_crowd");
    assert!(bright(&crowd, open) > bright(&crowd, shade) + 40.0);
    let free = shoot(&mut r, &gpu, &world(rays, posts(false, 0)), &v, "lamp_free");
    assert!(bright(&free, shade) > bright(&traced, shade) + 25.0, "a lamp that casts none");
}

/// Frame after frame: the light settles to what a picture taken at once has, then the picture is kept.
#[test]
fn frames_gather_what_one_picture_takes_many_rays_for() {
    let Some(gpu) = gpu().filter(|g| g.ray_tracing()) else { return };
    let mut r = Renderer::new(&gpu);
    let v = over();
    let w = world(json!({"bounce": 1.0, "lamps": true}), corner());
    let taken = shoot(&mut r, &gpu, &w, &v, "taken");
    let screen = Screen::new(&gpu, W, H);
    let off_by = |a: &RgbaImage, b: &RgbaImage| {
        let sum: u64 = a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| a.abs_diff(*b) as u64).sum();
        sum as f64 / a.as_raw().len() as f64
    };
    screen.draw(&mut r, &gpu, &w, &v);
    let first = screen.read(&gpu);
    for _ in 0..60 {
        screen.draw(&mut r, &gpu, &w, &v);
    }
    let last = screen.read(&gpu);
    first.save(out_dir().join("cast_frame_1.png")).unwrap();
    last.save(out_dir().join("cast_frame_60.png")).unwrap();
    let all = |i: &RgbaImage| mean(i, [0, 0, W, H]);
    println!(
        "{} {} {:?} {:?} {:?}",
        off_by(&first, &taken),
        off_by(&last, &taken),
        all(&taken),
        all(&first),
        all(&last)
    );
    assert!(off_by(&last, &taken) < 0.4);
    assert!(r.stats.still, "nothing moves, so nothing is drawn again");
}

/// A room with one lamp in the middle of two hundred stronger ones that its walls keep out.
fn walled(lamps: usize) -> Vec<Value> {
    let mut all = vec![
        cube("floor", [0.0, -0.1, 0.0], [40.0, 0.2, 40.0], [0.6, 0.6, 0.6]),
        cube("left", [-2.0, 1.5, 0.0], [0.1, 3.0, 4.0], [0.6, 0.6, 0.6]),
        cube("right", [2.0, 1.5, 0.0], [0.1, 3.0, 4.0], [0.6, 0.6, 0.6]),
        cube("back", [0.0, 1.5, -2.0], [4.0, 3.0, 0.1], [0.6, 0.6, 0.6]),
        cube("front", [0.0, 1.5, 2.0], [4.0, 3.0, 0.1], [0.6, 0.6, 0.6]),
        cube("post", [0.5, 0.4, 0.3], [0.3, 0.8, 0.3], [0.6, 0.6, 0.6]),
        json!({"op": "spawn", "name": "own", "components": {"Transform": {"translation": [-0.6, 1.6, 0.0]},
            "Light": {"kind": "point", "intensity": 1.5, "range": 6.0}}}),
    ];
    for k in 0..lamps {
        let turn = k as f32 * 0.7;
        let (x, z) = ((3.4 + (k % 5) as f32 * 0.5) * turn.cos(), (3.4 + (k % 5) as f32 * 0.5) * turn.sin());
        all.push(
            json!({"op": "spawn", "name": format!("l{k}"), "components": {"Transform": {"translation": [x, 0.5, z]},
            "Light": {"kind": "point", "intensity": 3.0, "range": 8.0}}}),
        );
    }
    all
}

/// The one lamp that is seen is found again from frame to frame, though hundreds behind the walls would be brighter.
#[test]
fn a_lamp_among_many_hidden_ones_is_found() {
    let Some(gpu) = gpu().filter(|g| g.ray_tracing()) else { return };
    let v = View::look_at(Vec3::new(0.0, 2.9, 1.2), Vec3::new(0.0, 0.0, -0.3), 75.0);
    let rays = json!({"lamps": true});
    let alone = shoot(&mut Renderer::new(&gpu), &gpu, &world(rays.clone(), walled(0)), &v, "walled_alone");
    let w = world(rays, walled(200));
    let mut r = Renderer::new(&gpu);
    let screen = Screen::new(&gpu, W, H);
    let mut off = Vec::new();
    for k in 1..=24 {
        screen.draw(&mut r, &gpu, &w, &v);
        if [2, 8, 24].contains(&k) {
            let img = screen.read(&gpu);
            img.save(out_dir().join(format!("cast_walled_{k}.png"))).unwrap();
            let sum: u64 = img.as_raw().iter().zip(alone.as_raw()).map(|(a, b)| a.abs_diff(*b) as u64).sum();
            off.push(sum as f64 / img.as_raw().len() as f64);
        }
    }
    println!("{off:?} {:?} {:?}", mean(&alone, [0, 0, W, H]), mean(&screen.read(&gpu), [0, 0, W, H]));
    assert!(off[1] < 1.9 && off[2] < 1.1, "{off:?}");
}
