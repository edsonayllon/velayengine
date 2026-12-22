//! A frame that needs one variant of the scene shader makes its whole family, so what comes into
//! view later never stops a frame to compile.

mod common;

use common::*;
use glam::Vec3;
use serde_json::json;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

fn apply(w: &mut World, ops: serde_json::Value) {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    apply_batch(w, &ops).unwrap();
}

#[test]
fn a_new_kind_of_surface_finds_its_pipeline_made() {
    let Some(gpu) = gpu() else { return };
    let mut w = World::new();
    apply(
        &mut w,
        json!([
            {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-40, 30, 0]}}},
            {"op": "spawn", "name": "ball", "components": {"MeshRenderer": {"mesh": {"shape": "sphere", "radius": 1.0}}}},
        ]),
    );
    let view = View::look_at(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, 50.0);
    let mut r = Renderer::new(&gpu);
    r.capture(&gpu, &w, &view, 160, 100).unwrap();
    assert_eq!(r.stats.pipelines_built, 4, "with and without cut-outs, with and without maps");
    assert!(r.stats.pipelines_ms > 0.0);

    // See-through by leaving pixels out: another variant.
    apply(
        &mut w,
        json!([{"op": "spawn", "name": "ghost", "components": {"Transform": {"translation": [2, 0, 0]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 1]}, "material": {"opacity": 0.5}}}}]),
    );
    r.capture(&gpu, &w, &view, 160, 100).unwrap();
    assert!(r.stats.cut_draw_calls > 0, "the ghost is drawn with the shader that leaves pixels out");
    assert_eq!((r.stats.pipelines_built, r.stats.pipelines_ms), (0, 0.0));
}
