use serde_json::json;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Gpu, Renderer, View};

fn demo_world() -> World {
    let mut w = World::new();
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"fog_density": 0.01}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.5}, "Transform": {"rotation": [-40, 35, 0]}}},
        {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": {"base_color": [0.35, 0.42, 0.25, 1]}}}},
        {"op": "spawn", "name": "box", "components": {"Transform": {"translation": [-1.2, 0.5, 0], "rotation": [0, 25, 0]}, "MeshRenderer": {"material": {"base_color": [0.8, 0.3, 0.2, 1]}}}},
        {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [0.4, 0.6, 0.4]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.6}, "material": {"base_color": [0.9, 0.9, 0.95, 1], "metallic": 1.0, "roughness": 0.25}}}},
        {"op": "spawn", "name": "pillar", "components": {"Transform": {"translation": [1.8, 1.0, -0.8]}, "MeshRenderer": {"mesh": {"shape": "cylinder", "radius": 0.3, "height": 2.0}, "material": {"base_color": [0.85, 0.8, 0.7, 1]}}}},
        {"op": "spawn", "name": "ring", "components": {"Transform": {"translation": [0.0, 1.8, -1.5], "rotation": [90, 0, 0]}, "MeshRenderer": {"mesh": {"shape": "torus"}, "material": {"base_color": [0.9, 0.7, 0.2, 1], "metallic": 1.0, "roughness": 0.35}}}},
        {"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [-0.5, 0.4, 1.5]}, "Light": {"kind": "point", "color": [1.0, 0.5, 0.2], "intensity": 6, "range": 4}}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [3.5, 2.6, 5.0], "rotation": [-20, 35, 0]}, "Camera": {}}},
    ])).unwrap();
    apply_batch(&mut w, &ops).unwrap();
    w
}

#[test]
fn renders_a_lit_scene_offscreen() {
    let gpu = match Gpu::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping: {e}");
            return;
        }
    };
    let mut r = Renderer::new(&gpu);
    let world = demo_world();
    let view = View::for_world(&world);
    let img = r.capture(&gpu, &world, &view, 640, 400).unwrap();
    let out = std::env::temp_dir().join("velay_capture_test.png");
    img.save(&out).unwrap();
    eprintln!("wrote {} on {}", out.display(), gpu.adapter_name());
    assert_eq!(r.stats.draw_calls, 5);
    // Not a blank frame: the image must have real variety in it.
    let px: Vec<_> = img.pixels().step_by(97).map(|p| p.0).collect();
    let distinct: std::collections::HashSet<_> = px.iter().collect();
    assert!(distinct.len() > 50, "only {} distinct colors", distinct.len());
}
