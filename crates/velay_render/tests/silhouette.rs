//! A see-through silhouette (`Material::silhouette`), as a headset draws a tracked hand: in
//! passthrough its middle leaves the room showing (a clear fill) or darkens it (a dark one), its
//! edge carries a light outline, and where something solid is nearer, that thing shows.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A silhouette ball at the origin, and a solid card in front of its right half, in passthrough.
fn room(fill: f32, samples: u32) -> World {
    let sil: Value = json!({"fill": [0.0, 0.0, 0.0, fill], "outline": [1.0, 1.0, 1.0, 1.0], "outline_width": 0.35});
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"passthrough": true, "bloom": 0.0, "edge_samples": samples}}},
        {"op": "spawn", "name": "ball", "components": {"MeshRenderer": {"mesh": {"shape": "sphere", "radius": 1.0}, "material": {"silhouette": sil}}}},
        {"op": "spawn", "name": "card", "components": {"Transform": {"translation": [0.9, 0.0, 1.5]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.6, 0.6, 0.05]}, "material": {"base_color": [0.9, 0.2, 0.2, 1], "unlit": true}}}},
    ]))
    .unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

#[test]
fn a_silhouette_is_a_fill_and_an_outline_behind_what_is_nearer() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, 40.0);
    for samples in [1, 2] {
        let mut r = Renderer::new(&gpu);
        for fill in [0.0, 0.7] {
            let img = r.capture(&gpu, &room(fill, samples), &view, 200, 200).unwrap();
            img.save(out_dir().join(format!("silhouette_{fill}_{samples}.png"))).unwrap();
            // The ball spans about 81 px across (radius 1 at 5 m, 40°): its middle, its left edge.
            let middle = img.get_pixel(100, 100).0;
            let alpha = middle[3] as f32 / 255.0;
            assert!((alpha - fill).abs() < 0.05, "fill {fill}, {samples} samples: the middle covers {alpha}");
            let edge = (40..100).map(|x| img.get_pixel(x, 100).0).max_by_key(|p| p[3] as u32 + p[0] as u32).unwrap();
            assert!(
                edge[3] > 200 && edge[0] > 180,
                "fill {fill}, {samples} samples: a light outline at the edge, got {edge:?}"
            );
            // The card in front shows its own red.
            let card = img.get_pixel(170, 100).0;
            assert!(card[0] > 180 && card[1] < 120 && card[3] == 255, "the nearer card shows, got {card:?}");
            // Outside the ball the room shows.
            assert_eq!(img.get_pixel(10, 10).0[3], 0);
        }
    }
}
