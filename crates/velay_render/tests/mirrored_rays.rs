//! Traced reflections in a running game (`RayTracing::reflections`).

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::World;
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

/// A mirror of a wall, lit by the sun from behind the camera, with a white floor; what the wall can show stands
/// behind the camera, off the picture.
fn world(env: Value, more: Value) -> World {
    let mut e =
        json!({"sky_zenith": [0.2, 0.3, 0.5], "sky_horizon": [0.2, 0.3, 0.5], "ground": [0.2, 0.3, 0.5], "bloom": 0});
    e.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
    let mut ops = json!([
        {"op": "spawn", "name": "env", "components": {"Environment": e}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-60, 0, 0]}}},
        {"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [0, 2, -4]}, "MeshRenderer": {
            "mesh": {"shape": "cube", "size": [12, 6, 0.2]}, "material": {"base_color": [0.95, 0.95, 0.95, 1], "metallic": 1.0, "roughness": 0.03}}}},
    ]);
    ops.as_array_mut().unwrap().extend(more.as_array().unwrap().clone());
    world_of(ops)
}

fn view() -> View {
    View::look_at(Vec3::new(0.0, 1.5, 2.0), Vec3::new(0.0, 1.5, -4.0), 50.0)
}

fn shoot(r: &mut Renderer, gpu: &velay_render::Gpu, w: &World, name: &str) -> RgbaImage {
    let img = r.capture(gpu, w, &view(), W, H).unwrap();
    img.save(out_dir().join(format!("mirrored_rays_{name}.png"))).unwrap();
    img
}

/// Where the wall shows a point that stands at `p`: the point as far behind its face (z = -3.9) as it is before it.
fn shown(p: Vec3) -> (u32, u32) {
    let v = view();
    let q = Vec3::new(p.x, p.y, -7.8 - p.z);
    let n = (v.proj_matrix(W as f32 / H as f32) * v.view_matrix()).project_point3(q);
    (((n.x * 0.5 + 0.5) * W as f32) as u32, ((0.5 - n.y * 0.5) * H as f32) as u32)
}

fn at(img: &RgbaImage, p: Vec3) -> [i32; 3] {
    let (x, y) = shown(p);
    let c = img.get_pixel(x, y);
    [c[0] as i32, c[1] as i32, c[2] as i32]
}

fn cube(name: &str, at: [f32; 3], material: Value) -> Value {
    json!({"op": "spawn", "name": name, "components": {"Transform": {"translation": at}, "MeshRenderer": {
        "mesh": {"shape": "cube", "size": [1.2, 1.2, 1.2]}, "material": material}}})
}

#[test]
fn a_mirror_shows_what_stands_behind_the_camera() {
    let Some(gpu) = gpu().filter(|g| g.ray_tracing()) else { return };
    let mut r = Renderer::new(&gpu);
    let things = json!([
        cube("red", [-2.0, 1.5, 5.0], json!({"base_color": [0.9, 0.05, 0.05, 1]})),
        cube("glowing", [2.0, 1.5, 5.0], json!({"base_color": [0, 0, 0, 1], "emissive": [0.0, 0.9, 0.0]})),
    ]);
    // (Their faces toward the wall, and the sky between them.)
    let (red, green, sky) = (Vec3::new(-2.0, 1.5, 4.4), Vec3::new(2.0, 1.5, 4.4), Vec3::new(0.0, 1.5, 4.4));
    let traced = json!({"ray_tracing": {"reflections": 1.0}});
    let both = json!({"ray_tracing": {"reflections": 1.0}, "screen_reflections": 1.0});
    let off = shoot(&mut r, &gpu, &world(json!({"screen_reflections": 1.0}), things.clone()), "screen");
    assert_eq!(r.stats.traced_instances, 0);
    for (env, name) in [(traced, "traced"), (both, "both")] {
        let on = shoot(&mut r, &gpu, &world(env, things.clone()), name);
        assert_eq!(r.stats.traced_instances, 3);
        let (a, b, c) = (at(&on, red), at(&on, green), at(&on, sky));
        assert!(a[0] > a[1] + 40 && a[0] > a[2] + 20, "{name}: {a:?}");
        assert!(b[1] > 150 && b[0] < 60, "{name}: {b:?}");
        assert_eq!(c, at(&off, sky), "{name}: the sky stays where a ray meets nothing");
        assert!(at(&off, red)[0] < at(&off, red)[2], "the screen has none of it: {:?}", at(&off, red));
    }
}

#[test]
fn what_it_shows_is_lit_shaded_and_pictured() {
    let Some(gpu) = gpu().filter(|g| g.ray_tracing()) else { return };
    let mut r = Renderer::new(&gpu);
    let env = json!({"ray_tracing": {"reflections": 1.0}, "ambient_intensity": 0.3});
    let board = |roof: bool, casts: bool| {
        let mut things = json!([
            // A board that faces the wall, in the sun from over the wall.
            {"op": "spawn", "name": "board", "components": {"Transform": {"translation": [0, 1.5, 5]}, "MeshRenderer": {
                "mesh": {"shape": "cube", "size": [4, 3, 0.1]}, "material": {"base_color": [0.6, 0.6, 0.6, 1]}}}},
            {"op": "set", "entity": "sun", "component": "Transform", "value": {"rotation": [-60, 180, 0]}},
        ]);
        if roof {
            things
                .as_array_mut()
                .unwrap()
                .push(json!({"op": "spawn", "name": "roof", "components": {"Transform": {"translation": [0, 5, 3]},
                "MeshRenderer": {"mesh": {"shape": "cube", "size": [8, 0.1, 6]}, "cast_shadows": casts}}}));
        }
        things
    };
    let face = Vec3::new(0.0, 1.5, 4.95);
    let sum = |c: [i32; 3]| c.iter().sum::<i32>();
    let open = sum(at(&shoot(&mut r, &gpu, &world(env.clone(), board(false, true)), "open"), face));
    let shaded = sum(at(&shoot(&mut r, &gpu, &world(env.clone(), board(true, true)), "shaded"), face));
    let unshaded = sum(at(&shoot(&mut r, &gpu, &world(env.clone(), board(true, false)), "unshaded"), face));
    assert!(open > shaded + 60, "{open} {shaded}");
    assert!((open - unshaded).abs() < 6, "a roof that casts no shadow: {open} {unshaded}");
}

#[test]
fn nothing_changes_where_nothing_is_traced() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let things = json!([cube("red", [-1.0, 1.0, -2.0], json!({"base_color": [0.9, 0.05, 0.05, 1]}))]);
    let plain = shoot(&mut r, &gpu, &world(json!({}), things.clone()), "plain");
    let none = shoot(&mut r, &gpu, &world(json!({"ray_tracing": {"reflections": 0.0}}), things), "none");
    assert!(plain == none);
}

/// A ray that the scene answers brings back what the picture would have shown there: the same lamp and sunlight, the
/// same colours, and a picture's parts where they are.
#[test]
fn rays_and_the_screen_agree_on_what_both_see() {
    let Some(gpu) = gpu().filter(|g| g.ray_tracing()) else { return };
    let dir = out_dir().join("mirrored_rays_assets");
    std::fs::create_dir_all(&dir).unwrap();
    RgbaImage::from_fn(128, 128, |x, y| {
        if y > 64 {
            image::Rgba([200, 200, 60, 255])
        } else if x < 64 {
            image::Rgba([220, 40, 40, 255])
        } else {
            image::Rgba([40, 60, 220, 255])
        }
    })
    .save(dir.join("parts.png"))
    .unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let scene = |env: Value| {
        let mut e = json!({"bloom": 0, "ambient_intensity": 0.7});
        e.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
        world_of(json!([
            {"op": "spawn", "name": "env", "components": {"Environment": e}},
            {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 1.5}, "Transform": {"rotation": [-40, 30, 0]}}},
            {"op": "spawn", "name": "lamp", "components": {"Light": {"kind": "point", "color": [1, 0.6, 0.3], "intensity": 6, "range": 8}, "Transform": {"translation": [1.5, 2, 1]}}},
            {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]},
                "material": {"base_color": [0.9, 0.9, 0.9, 1], "metallic": 1.0, "roughness": 0.03}}}},
            {"op": "spawn", "name": "box", "components": {"Transform": {"translation": [-0.8, 0.8, -1], "rotation": [0, 20, 0], "scale": [1, 1.2, 1]}, "MeshRenderer": {
                "mesh": {"shape": "cube", "size": [1.2, 1.2, 1.2]}, "material": {"base_color": [1, 1, 1, 1], "texture": "parts.png"}}}},
            {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [1, 0.7, -1]}, "MeshRenderer": {
                "mesh": {"shape": "sphere", "radius": 0.6}, "material": {"base_color": [0.3, 0.8, 0.4, 1], "roughness": 0.6}}}},
        ]))
    };
    let v = View::look_at(Vec3::new(0.0, 1.0, 4.0), Vec3::new(0.0, 0.3, 0.0), 45.0);
    let mut shot = |env: Value, name: &str| {
        let img = r.capture(&gpu, &scene(env), &v, W, H).unwrap();
        img.save(out_dir().join(format!("mirrored_rays_agree_{name}.png"))).unwrap();
        img
    };
    let screen = shot(json!({"screen_reflections": 1.0, "scattered_reflections": true}), "screen");
    let rays = shot(json!({"ray_tracing": {"reflections": 1.0}}), "rays");
    let none = shot(json!({}), "none");
    let off_by = |a: &RgbaImage, b: &RgbaImage, p: Vec3| {
        let n = (v.proj_matrix(W as f32 / H as f32) * v.view_matrix()).project_point3(Vec3::new(p.x, -p.y, p.z));
        let (x, y) = (((n.x * 0.5 + 0.5) * W as f32) as u32, ((0.5 - n.y * 0.5) * H as f32) as u32);
        let (a, b) = (mean(a, [x - 1, y - 1, x + 2, y + 2]), mean(b, [x - 1, y - 1, x + 2, y + 2]));
        (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max)
    };
    // On the box's upper left and right, lower down, and on the ball.
    for p in [[-1.1, 1.2, -0.3], [-0.6, 1.2, -0.45], [-0.8, 0.45, -0.4], [1.0, 0.7, -0.4], [0.8, 0.9, -0.5]] {
        let p = Vec3::from(p);
        let (apart, without) = (off_by(&screen, &rays, p), off_by(&none, &rays, p));
        println!("{p}: {apart} {without}");
        // (What shines on it does so from another side, seen from the floor.)
        assert!(apart < 18.0, "{p}: {apart}");
        assert!(without > 15.0, "{p}: {without}");
    }
}
