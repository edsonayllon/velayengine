//! Path-traced stills, laid under what the renderer draws itself.

mod common;

use common::*;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, TraceSettings, View, trace};

fn world(ops: Value) -> World {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn mean(img: &image::RgbaImage, [x0, y0, x1, y1]: [u32; 4]) -> [f32; 3] {
    let mut sum = [0.0; 3];
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y);
            (0..3).for_each(|c| sum[c] += p[c] as f32);
        }
    }
    sum.map(|s| s / ((x1 - x0) * (y1 - y0)) as f32)
}

#[test]
fn a_room_is_lit_by_what_its_walls_send_on() {
    let Some(gpu) = gpu() else { return };
    let wall = |at: [f32; 3], size: [f32; 3], color: [f32; 3]| {
        json!({"op": "spawn", "components": {"Transform": {"translation": at}, "MeshRenderer": {"mesh": {"shape": "cube", "size": size},
            "material": {"base_color": [color[0], color[1], color[2], 1], "roughness": 0.9}}}})
    };
    let thing = |at: [f32; 3], material: Value| json!({"op": "spawn", "components": {"Transform": {"translation": at}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}, "material": material}}});
    let w = world(json!([
        {"op": "spawn", "components": {"Environment": {"bloom": 0.0, "ssao": 0.0}}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0, 1.5, 7.2]}, "Camera": {"fov_y_deg": 34}}},
        wall([0.0, -0.1, 0.0], [4.0, 0.2, 4.0], [0.7, 0.7, 0.7]),
        wall([0.0, 3.1, 0.0], [4.0, 0.2, 4.0], [0.7, 0.7, 0.7]),
        wall([0.0, 1.5, -2.0], [4.0, 3.2, 0.2], [0.7, 0.7, 0.7]),
        wall([-2.0, 1.5, 0.0], [0.2, 3.2, 4.0], [0.7, 0.05, 0.04]),
        wall([2.0, 1.5, 0.0], [0.2, 3.2, 4.0], [0.05, 0.5, 0.06]),
        thing([-0.9, 0.5, -0.6], json!({"base_color": [0.95, 0.93, 0.9, 1], "metallic": 1, "roughness": 0.03})),
        thing([0.9, 0.5, 0.3], json!({"base_color": [1, 1, 1, 1], "surface": {"glass": {"thickness": 1}}})),
        {"op": "spawn", "components": {"Transform": {"translation": [0, 2.95, 0], "rotation": [-90, 0, 0]}, "Light": {"kind": "rect", "size": [1.2, 1.2], "intensity": 9, "range": 20}}},
        {"op": "spawn", "name": "sign", "components": {"Transform": {"translation": [0, 2.2, -1.5]}, "UiWorld": {"size": [1, 0.3], "pixels_per_metre": 200}}},
        {"op": "spawn", "components": {"Parent": {"entity": "sign"}, "UiPanel": {"size": [0, 0], "color": [1, 0.8, 0, 1]}}}
    ]));
    let mut r = Renderer::new(&gpu);
    let view = View::for_world(&w);
    let (width, height) = (240, 180);
    let quick = r.capture(&gpu, &w, &view, width, height).unwrap();
    let s = TraceSettings { samples: 48, bounces: 5, clean: true, seconds: 0.0 };
    let traced = trace(&w, None, &view, (width, height), s).unwrap();
    let still = r.capture_over(&gpu, &w, &view, width, height, &traced).unwrap();
    quick.save(out_dir().join("traced_quick.png")).unwrap();
    still.save(out_dir().join("traced_room.png")).unwrap();
    // The back wall takes on the walls beside it; the quick picture's has no colour of theirs.
    let (left, right) = (mean(&still, [62, 60, 72, 100]), mean(&still, [168, 60, 178, 100]));
    assert!(left[0] / left[1] > right[0] / right[1] * 1.1, "{left:?} {right:?}");
    // The panel, which no path meets, hangs in both as it is.
    let sign = |img: &image::RgbaImage| img.pixels().filter(|p| p[0] > 200 && p[1] > 150 && p[2] < 60).count();
    assert!(sign(&quick) > 200 && sign(&still).abs_diff(sign(&quick)) < 40, "{} {}", sign(&quick), sign(&still));
    // And the next picture is the quick one again.
    let after = r.capture(&gpu, &w, &view, width, height).unwrap();
    assert!(after == quick);
}
