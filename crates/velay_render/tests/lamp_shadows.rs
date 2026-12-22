//! Shadows from point and spot lights (`Light::cast_shadows`, `Environment::lamp_shadows`).

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Environment, Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 480;
const H: u32 = 360;

/// A dark room's floor with a post on it, and `lamp` at (0, 2, 0) beside the post.
fn night(lamp: Value) -> World {
    let ops = json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"ambient_intensity": 0.02, "bloom": 0.0}}},
        {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": {"base_color": [0.7, 0.7, 0.7, 1], "roughness": 0.9}}}},
        {"op": "spawn", "name": "post", "components": {"Transform": {"translation": [1.5, 0.75, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.4, 1.5, 0.4]}}}},
        {"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [0, 2, 0], "rotation": [-90, 0, 0]}, "Light": lamp}},
    ]);
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn point() -> Value {
    json!({"kind": "point", "intensity": 20.0, "range": 12.0})
}

fn view() -> View {
    View::look_at(Vec3::new(0.5, 7.0, 6.0), Vec3::new(0.8, 0.0, 0.0), 50.0)
}

/// Brightness (0..255) of the floor or whatever shows at world point `p`.
fn at(img: &image::RgbaImage, v: &View, p: Vec3) -> f32 {
    let c = v.proj_matrix(W as f32 / H as f32) * v.view_matrix() * p.extend(1.0);
    let (x, y) = ((c.x / c.w * 0.5 + 0.5) * W as f32, (0.5 - c.y / c.w * 0.5) * H as f32);
    let mut sum = 0.0;
    for dy in 0..3 {
        for dx in 0..3 {
            let q = img.get_pixel(x as u32 + dx - 1, y as u32 + dy - 1);
            sum += (q[0] as f32 + q[1] as f32 + q[2] as f32) / 3.0;
        }
    }
    sum / 9.0
}

fn set_env(w: &mut World, f: impl Fn(&mut Environment)) {
    let e = w.find("env").unwrap();
    let mut env = w.get::<Environment>(e).unwrap();
    f(&mut env);
    w.insert(e, env);
}

/// Behind the post, 2.4 m from the lamp, and as far from the lamp the other way.
const BEHIND: Vec3 = Vec3::new(2.4, 0.0, 0.0);
const OPEN: Vec3 = Vec3::new(-2.4, 0.0, 0.0);

#[test]
fn a_post_blocks_a_point_light_all_round() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = night(point());
    let v = view();
    let img = r.capture(&gpu, &w, &v, W, H).unwrap();
    img.save(out_dir().join("lamp_point.png")).unwrap();
    assert_eq!(r.stats.lamp_shadow_passes, 6);
    let (dark, lit) = (at(&img, &v, BEHIND), at(&img, &v, OPEN));
    assert!(dark < lit * 0.35, "behind the post {dark}, in the open {lit}");

    // The floor right under the lamp, where every map meets at a slant, has no acne or seams.
    set_env(&mut w, |e| e.lamp_shadows = 0);
    let plain = r.capture(&gpu, &w, &v, W, H).unwrap();
    assert_eq!(r.stats.lamp_shadow_passes, 0);
    assert!(at(&plain, &v, BEHIND) > lit * 0.8, "turned off, it lights through");
    for i in 0..60 {
        let a = i as f32 / 60.0 * std::f32::consts::TAU;
        for d in [0.3, 1.0, 2.0, 3.0] {
            let p = Vec3::new(a.cos() * d, 0.0, a.sin() * d);
            if p.x > 0.9 && p.z.abs() < p.x * 0.5 || Vec3::new(p.x - 1.5, 0.0, p.z).length() < 0.9 {
                continue; // the post and its shadow
            }
            let (s, u) = (at(&img, &v, p), at(&plain, &v, p));
            assert!((s - u).abs() < 3.0, "open floor at {p}: {s} with shadows, {u} without");
        }
    }
}

#[test]
fn a_spot_casts_from_one_map() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = night(json!({"kind": "spot", "intensity": 20.0, "range": 12.0, "spot_angle_deg": 65.0}));
    let v = view();
    let img = r.capture(&gpu, &w, &v, W, H).unwrap();
    img.save(out_dir().join("lamp_spot.png")).unwrap();
    assert_eq!(r.stats.lamp_shadow_passes, 1);
    let (dark, lit) = (at(&img, &v, BEHIND), at(&img, &v, OPEN));
    assert!(dark < lit * 0.35, "behind the post {dark}, in the open {lit}");
}

#[test]
fn a_lamp_shines_out_of_its_own_globe() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = night(point());
    let v = view();
    let bare = r.capture(&gpu, &w, &v, W, H).unwrap();
    // A glowing globe around it, on another entity; then a dull one on the lamp's own.
    let globe = |emissive: f32| json!({"mesh": {"shape": "sphere", "radius": 0.15}, "material": {"emissive": [emissive, emissive, emissive]}});
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "globe", "components": {"Transform": {"translation": [0, 2, 0]}, "MeshRenderer": globe(1.0)}}
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    let glowing = r.capture(&gpu, &w, &v, W, H).unwrap();
    assert!((at(&glowing, &v, OPEN) - at(&bare, &v, OPEN)).abs() < 2.0);
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "despawn", "entity": "globe"},
        {"op": "set", "entity": "lamp", "component": "MeshRenderer", "value": globe(0.0)}
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    let own = r.capture(&gpu, &w, &v, W, H).unwrap();
    assert!((at(&own, &v, OPEN) - at(&bare, &v, OPEN)).abs() < 2.0);
}

/// Only what casts into a map draws it again, and only so many lamps get maps.
#[test]
fn lamp_maps_are_kept_and_counted() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = night(point());
    set_env(&mut w, |e| e.still_frames = false);
    let v = view();
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = target.create_view(&Default::default());
    let draw = |r: &mut Renderer, w: &World| {
        r.render(&gpu, w, &v, &target, wgpu::TextureFormat::Rgba8UnormSrgb, W, H);
        r.stats.lamp_shadow_passes
    };
    assert_eq!(draw(&mut r, &w), 6);
    assert_eq!(draw(&mut r, &w), 0, "nothing moved");
    let post = w.find("post").unwrap();
    let mut t = w.get::<velay_core::Transform>(post).unwrap();
    t.translation.x += 0.1;
    w.insert(post, t);
    let again = draw(&mut r, &w);
    assert!((1..6).contains(&again), "only the maps the post is in: {again}");

    // Six lamps, room for four, then for every map there is.
    for i in 0..5 {
        let ops: Vec<Op> = serde_json::from_value(json!([
            {"op": "spawn", "components": {"Transform": {"translation": [i as f32 - 2.0, 2, 2]}, "Light": point()}}
        ]))
        .unwrap();
        apply_batch(&mut w, &ops).unwrap();
    }
    r.capture(&gpu, &w, &v, W, H).unwrap();
    assert_eq!(r.stats.lamp_shadow_passes, 24);
    set_env(&mut w, |e| e.lamp_shadows = 2);
    r.capture(&gpu, &w, &v, W, H).unwrap();
    assert_eq!(r.stats.lamp_shadow_passes, 12);
}
