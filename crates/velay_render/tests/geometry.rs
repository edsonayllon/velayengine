mod common;

use common::*;
use serde_json::json;
use velay_core::{MeshGeometry, Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

fn world(extra: serde_json::Value) -> World {
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0.0}}}),
        json!({"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 2.0}, "Transform": {"rotation": [-50, 30, 0]}}}),
        json!({"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0, 0, 5]}, "Camera": {"fov_y_deg": 40}}}),
    ];
    ops.push(extra);
    let ops: Vec<Op> = serde_json::from_value(serde_json::Value::Array(ops)).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

/// A square facing the camera, `half` metres from centre to edge.
fn square(half: f32, version: u64) -> MeshGeometry {
    MeshGeometry {
        positions: vec![[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        uvs: vec![],
        indices: vec![0, 1, 2, 0, 2, 3],
        version,
    }
}

/// How many pixels the red shape covers.
fn red_pixels(img: &image::RgbaImage) -> usize {
    img.pixels().filter(|p| p[0] > 120 && p[1] < 60 && p[2] < 60).count()
}

#[test]
fn game_built_geometry_draws_and_follows_its_version() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = world(json!({"op": "spawn", "name": "shape", "components": {
        "Transform": {},
        "MeshRenderer": {"material": {"base_color": [1, 0, 0, 1], "unlit": true}},
    }}));
    let shape = w.find("shape").unwrap();
    let view = View::for_world(&w);

    // Without geometry of its own the renderer draws its mesh (the default cube).
    let cube = red_pixels(&r.capture(&gpu, &w, &view, 320, 320).unwrap());
    w.insert(shape, square(0.25, 1));
    let small = red_pixels(&r.capture(&gpu, &w, &view, 320, 320).unwrap());
    assert!(small > 100 && small < cube / 2, "a half-metre square, not the cube: {small} vs {cube}");

    // New arrays under the same version are not uploaded; a new version is.
    w.insert(shape, square(0.5, 1));
    assert_eq!(red_pixels(&r.capture(&gpu, &w, &view, 320, 320).unwrap()), small);
    w.insert(shape, square(0.5, 2));
    let large = red_pixels(&r.capture(&gpu, &w, &view, 320, 320).unwrap());
    assert!(large > small * 3, "{large} vs {small}");

    // Taking the geometry away brings the renderer's own mesh back.
    w.remove::<MeshGeometry>(shape);
    assert_eq!(red_pixels(&r.capture(&gpu, &w, &view, 320, 320).unwrap()), cube);
}

#[test]
fn veins_run_through_a_material() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let slab = |veins: serde_json::Value| {
        let mut material = json!({"base_color": [0.9, 0.9, 0.9, 1], "unlit": true});
        if !veins.is_null() {
            material["veins"] = veins;
        }
        world(json!({"op": "spawn", "name": "slab", "components": {
            "Transform": {}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [3, 3, 0.2]}, "material": material},
        }}))
    };
    let capture = |r: &mut Renderer, w: &World, name: &str| {
        let img = r.capture(&gpu, w, &View::for_world(w), 320, 320).unwrap();
        img.save(out_dir().join(name)).unwrap();
        img
    };
    // The middle of the picture is all slab. Plain, every pixel there is the same colour.
    let middle = |img: &image::RgbaImage| -> Vec<u8> {
        (100..220).flat_map(|y| (100..220).map(move |x| (x, y))).map(|(x, y)| img.get_pixel(x, y)[0]).collect()
    };
    let plain = middle(&capture(&mut r, &slab(json!(null)), "veins_off.png"));
    assert!(plain.iter().all(|v| *v == plain[0]));
    // Veined, most of it keeps close to the stone's colour and thin dark lines cross it.
    let veined =
        middle(&capture(&mut r, &slab(json!({"color": [0.1, 0.1, 0.1], "amount": 1.0, "scale": 1.0})), "veins_on.png"));
    let dark = veined.iter().filter(|v| (**v as i32) < plain[0] as i32 - 60).count();
    let share = dark as f32 / veined.len() as f32;
    assert!(share > 0.005 && share < 0.25, "veins cover {share} of the stone");
}

/// Entities whose geometry is the same share one model, so they are one draw; each keeps its
/// own place and colour, and the model stays while any of them uses it.
#[test]
fn like_geometry_is_shared_and_drawn_at_once() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let shape = |name: &str, x: f32| {
        json!({"op": "spawn", "name": name, "components": {
            "Transform": {"translation": [x, 0, 0]},
            "MeshRenderer": {"material": {"base_color": [1, 0, 0, 1], "unlit": true}},
        }})
    };
    let mut w = world(shape("a", -1.0));
    let ops: Vec<Op> = serde_json::from_value(json!([shape("b", 0.0), shape("c", 1.0)])).unwrap();
    apply_batch(&mut w, &ops).unwrap();
    let ids = ["a", "b", "c"].map(|n| w.find(n).unwrap());
    let view = View::for_world(&w);
    // Each entity has its own version number: sharing goes by what the arrays hold.
    for (i, e) in ids.iter().enumerate() {
        w.insert(*e, square(0.25, 10 + i as u64));
    }
    let three = red_pixels(&r.capture(&gpu, &w, &view, 320, 320).unwrap());
    assert_eq!(r.stats.draw_calls, 1, "three like shapes, one draw: {:?}", r.stats);
    assert_eq!(r.stats.instances, 3);

    // One of them changes shape: it leaves the others' model alone and gets its own.
    w.insert(ids[1], square(0.4, 20));
    let grown = red_pixels(&r.capture(&gpu, &w, &view, 320, 320).unwrap());
    assert_eq!(r.stats.draw_calls, 2, "{:?}", r.stats);
    assert!(grown > three, "{grown} vs {three}");

    // Two go away; the one left still draws from the model they shared.
    w.despawn(ids[0]);
    w.despawn(ids[1]);
    let one = red_pixels(&r.capture(&gpu, &w, &view, 320, 320).unwrap());
    assert_eq!(r.stats.draw_calls, 1);
    assert!(one > 100 && (one as f32 - three as f32 / 3.0).abs() < three as f32 * 0.05, "{one} vs a third of {three}");
}
