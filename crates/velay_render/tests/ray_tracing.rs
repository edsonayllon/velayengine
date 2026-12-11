mod common;

use common::*;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A cube floating over a floor under a sun from the side, seen from above: its shadow falls on
/// the floor beside it, and a second cube rests on the floor so its foot is a corner occlusion
/// can find. Nothing is bright enough to clip, so a change in light is a change in the pixels.
fn scene(ray_tracing: Value) -> World {
    let ops = json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"ambient_intensity": 0.6, "bloom": 0.0, "ray_tracing": ray_tracing}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 2.0}, "Transform": {"rotation": [-50, 60, 0]}}},
        {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": {"base_color": [0.4, 0.4, 0.4, 1]}}}},
        {"op": "spawn", "name": "floating", "components": {"Transform": {"translation": [0, 2, 0]}, "MeshRenderer": {"material": {"base_color": [0.4, 0.4, 0.4, 1]}}}},
        {"op": "spawn", "name": "resting", "components": {"Transform": {"translation": [0, 0.5, 4]}, "MeshRenderer": {"material": {"base_color": [0.4, 0.4, 0.4, 1]}}}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0, 9, 9], "rotation": [-45, 0, 0]}, "Camera": {"fov_y_deg": 50}}},
    ]);
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

/// Mean brightness (0..255) of the pixel where `point` lands and its neighbours.
fn brightness(img: &image::RgbaImage, view: &View, point: [f32; 3]) -> f32 {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let clip = view.proj_matrix(w / h) * view.view_matrix() * glam::Vec3::from_array(point).extend(1.0);
    let (x, y) = ((clip.x / clip.w * 0.5 + 0.5) * w, (0.5 - clip.y / clip.w * 0.5) * h);
    let mut sum = 0.0;
    for dy in -2..=2 {
        for dx in -2..=2 {
            let p = img.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32);
            sum += (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0;
        }
    }
    sum / 25.0
}

fn capture(r: &mut Renderer, gpu: &velay_render::Gpu, w: &World, name: &str) -> (image::RgbaImage, View) {
    let view = View::for_world(w);
    let img = r.capture(gpu, w, &view, 640, 480).unwrap();
    let out = out_dir().join(name);
    img.save(&out).unwrap();
    eprintln!("wrote {} {:?}", out.display(), r.stats);
    (img, view)
}

/// The direction the sun's light travels.
fn sun_dir(w: &World) -> glam::Vec3 {
    let t = w.get::<velay_core::Transform>(w.find("sun").unwrap()).unwrap();
    t.matrix().transform_vector3(glam::Vec3::NEG_Z).normalize()
}

/// The middle of the floating cube's shadow on the floor: its centre carried down the light.
fn in_shadow(w: &World) -> [f32; 3] {
    let d = sun_dir(w);
    (glam::Vec3::new(0.0, 2.0, 0.0) + d * (2.0 / -d.y)).to_array()
}

/// The floor at the foot of the resting cube, on the side the sun reaches.
fn foot(w: &World) -> [f32; 3] {
    let d = sun_dir(w);
    let toward_sun = glam::Vec3::new(-d.x, 0.0, -d.z).normalize();
    // Just outside whichever face that side meets first.
    let reach = 0.58 / toward_sun.x.abs().max(toward_sun.z.abs());
    (glam::Vec3::new(0.0, 0.0, 4.0) + toward_sun * reach).to_array()
}

const IN_SUN: [f32; 3] = [-3.0, 0.0, 2.0];

#[test]
fn traced_shadows_fall_where_the_shadow_maps_put_them() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = scene(json!({}));
    let (maps, view) = capture(&mut r, &gpu, &w, "rt_off.png");
    assert_eq!(r.stats.traced_instances, 0);
    assert!(r.stats.shadow_draw_calls > 0);
    let (lit, shade) = (brightness(&maps, &view, IN_SUN), brightness(&maps, &view, in_shadow(&w)));
    assert!(shade < lit * 0.7, "shadow maps: shade {shade} lit {lit}");

    // At full resolution every pixel casts its own rays.
    let (traced, view) = capture(&mut r, &gpu, &scene(json!({"shadows": true, "resolution": 1.0})), "rt_shadows.png");
    if !gpu.ray_tracing() {
        // No ray queries here: the setting changes nothing, and the shadow maps still draw.
        eprintln!("no ray queries on this GPU: checked the fallback only");
        assert_eq!(r.stats.traced_instances, 0);
        assert!(r.stats.shadow_draw_calls > 0);
        assert_eq!(maps, traced);
        return;
    }
    // The floor and both cubes are traced, and none of them is drawn into the shadow maps.
    assert_eq!(r.stats.traced_instances, 3, "{:?}", r.stats);
    assert_eq!(r.stats.shadow_draw_calls, 0, "{:?}", r.stats);
    let (lit, shade) = (brightness(&traced, &view, IN_SUN), brightness(&traced, &view, in_shadow(&w)));
    assert!(shade < lit * 0.7, "traced: shade {shade} lit {lit}");
    // Lit ground is untouched by tracing.
    assert!((lit - brightness(&maps, &view, IN_SUN)).abs() < 2.0);

    // The default traces at half resolution in its own pass, and lands in the same places.
    let (half, view) = capture(&mut r, &gpu, &scene(json!({"shadows": true})), "rt_shadows_half.png");
    assert_eq!(r.stats.traced_instances, 3, "{:?}", r.stats);
    assert_eq!(r.stats.shadow_draw_calls, 0, "{:?}", r.stats);
    let (lit, shade) = (brightness(&half, &view, IN_SUN), brightness(&half, &view, in_shadow(&w)));
    assert!(shade < lit * 0.7, "traced at half resolution: shade {shade} lit {lit}");
    assert!((lit - brightness(&maps, &view, IN_SUN)).abs() < 2.0);
    assert!((shade - brightness(&traced, &view, in_shadow(&w))).abs() < 2.0);

    // Turning it off again empties the traced scene and brings the shadow maps back.
    let (again, _) = capture(&mut r, &gpu, &scene(json!({})), "rt_off_again.png");
    assert_eq!(r.stats.traced_instances, 0);
    assert_eq!(maps, again);
}

#[test]
fn traced_occlusion_darkens_corners_only() {
    let Some(gpu) = gpu() else { return };
    if !gpu.ray_tracing() {
        eprintln!("skipping: no ray queries on this GPU");
        return;
    }
    let mut r = Renderer::new(&gpu);
    let (plain, view) = capture(&mut r, &gpu, &scene(json!({})), "rt_ao_off.png");
    for (resolution, name) in [(1.0, "rt_ao.png"), (0.5, "rt_ao_half.png")] {
        let settings = json!({"ao": 1.0, "ao_radius": 1.0, "ao_rays": 16, "resolution": resolution});
        let (ao, _) = capture(&mut r, &gpu, &scene(settings), name);
        // Occlusion alone leaves the sun's shadows to the shadow maps.
        assert!(r.stats.shadow_draw_calls > 0);
        assert_eq!(r.stats.traced_instances, 3);
        // The floor at the foot of the resting cube (its sunlit side) loses ambient light...
        let foot = foot(&scene(json!({})));
        let (a, b) = (brightness(&plain, &view, foot), brightness(&ao, &view, foot));
        assert!(b < a - 4.0, "foot of the cube: {a} -> {b}");
        // ...and open floor keeps it.
        let (a, b) = (brightness(&plain, &view, IN_SUN), brightness(&ao, &view, IN_SUN));
        assert!((a - b).abs() < 2.0, "open floor: {a} -> {b}");
    }
}

/// A shadow catcher reads the trace pass's light like any surface: with traced shadows, the
/// floating cube's shadow falls on a catcher where the shadow maps put it. (The catcher lies a
/// hair over an unlit floor, which shows the darkening and casts nothing of its own.)
#[test]
fn a_shadow_catcher_takes_the_traced_shadow() {
    let Some(gpu) = gpu() else { return };
    if !gpu.ray_tracing() {
        eprintln!("skipping: no ray queries on this GPU");
        return;
    }
    let catcher_scene = |ray_tracing: Value| {
        let ops = json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {"ambient_intensity": 0.6, "bloom": 0.0, "ray_tracing": ray_tracing}}},
            {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 2.0}, "Transform": {"rotation": [-50, 60, 0]}}},
            {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "cast_shadows": false, "material": {"base_color": [0.6, 0.6, 0.6, 1], "unlit": true}}}},
            {"op": "spawn", "name": "catcher", "components": {"Transform": {"translation": [0, 0.01, 0]}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": {"shadow_catcher": 0.5}}}},
            {"op": "spawn", "name": "floating", "components": {"Transform": {"translation": [0, 2, 0]}, "MeshRenderer": {"material": {"base_color": [0.4, 0.4, 0.4, 1]}}}},
            {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0, 9, 9], "rotation": [-45, 0, 0]}, "Camera": {"fov_y_deg": 50}}},
        ]);
        let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
        let mut w = World::new();
        apply_batch(&mut w, &ops).unwrap();
        w
    };
    let mut r = Renderer::new(&gpu);
    let w = catcher_scene(json!({}));
    let shadow = in_shadow(&w);
    let (maps, view) = capture(&mut r, &gpu, &w, "rt_catcher_off.png");
    let (lit, shade) = (brightness(&maps, &view, IN_SUN), brightness(&maps, &view, shadow));
    assert!(shade < lit * 0.8, "shadow maps: shade {shade} lit {lit}");
    for (resolution, name) in [(0.5, "rt_catcher_half.png"), (1.0, "rt_catcher.png")] {
        let (traced, _) =
            capture(&mut r, &gpu, &catcher_scene(json!({"shadows": true, "resolution": resolution})), name);
        assert!(r.stats.traced_instances > 0, "{:?}", r.stats);
        let (t_lit, t_shade) = (brightness(&traced, &view, IN_SUN), brightness(&traced, &view, shadow));
        assert!((t_lit - lit).abs() < 2.0, "resolution {resolution}: lit {lit} -> {t_lit}");
        assert!((t_shade - shade).abs() < 6.0, "resolution {resolution}: shade {shade} -> {t_shade}");
    }
}
