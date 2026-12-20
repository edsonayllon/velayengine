//! A frame with nothing to finish but the tone curve (a headset's room: passthrough, no bloom)
//! is drawn straight into its target, tone mapped as it is shaded. It must look as the same
//! frame drawn through the HDR image and the post pass does.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A lit ball and a bright unlit card (paper white, where the tone curve bends) over a shadow
/// catcher, in passthrough. `env` is merged into the environment.
fn room(env: Value) -> World {
    let mut e = json!({"passthrough": true, "bloom": 0.0, "exposure": 1.1});
    e.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": e}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0, "cast_shadows": true}, "Transform": {"rotation": [-50, 30, 0]}}},
        {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [6, 6]}, "material": {"shadow_catcher": 1.0}}}},
        {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [-0.7, 0.6, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.6}, "material": {"base_color": [0.8, 0.3, 0.2, 1]}}}},
        {"op": "spawn", "name": "card", "components": {"Transform": {"translation": [0.9, 0.6, 0.3]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.8, 1.0, 0.05]}, "material": {"base_color": [0.96, 0.94, 0.9, 1], "unlit": true}}}},
    ]))
    .unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn view() -> View {
    View::look_at(Vec3::new(0.0, 1.6, 3.6), Vec3::new(0.0, 0.5, 0.0), 45.0)
}

#[test]
fn a_direct_frame_looks_like_one_through_the_post_pass() {
    let Some(gpu) = gpu() else { return };
    for samples in [1, 2, 4] {
        let mut r = Renderer::new(&gpu);
        // A direct frame has no composite to smooth its edges in, so the filter is off for the
        // comparison (`edge_filter_smooths_a_one_sample_frame` covers it).
        let direct =
            r.capture(&gpu, &room(json!({"edge_samples": samples, "edge_filter": false})), &view(), 320, 240).unwrap();
        assert!(r.drew_direct(), "a passthrough frame with no bloom is drawn direct ({samples} samples)");
        // A warm-darks grade of 0 changes nothing, but it is a grade: the HDR path draws it.
        let graded = room(json!({"edge_samples": samples, "edge_filter": false, "grade": {"warm_darks": 0.0}}));
        let post = r.capture(&gpu, &graded, &view(), 320, 240).unwrap();
        assert!(!r.drew_direct(), "a grade keeps the post pass");
        direct.save(out_dir().join(format!("direct_{samples}.png"))).unwrap();
        post.save(out_dir().join(format!("direct_post_{samples}.png"))).unwrap();
        let (mut worst, mut total) = (0i32, 0i64);
        for (a, b) in direct.pixels().zip(post.pixels()) {
            for c in 0..4 {
                let d = (a.0[c] as i32 - b.0[c] as i32).abs();
                worst = worst.max(d);
                total += d as i64;
            }
        }
        let mean = total as f64 / (320.0 * 240.0 * 4.0);
        // Colour is 8 bits a channel either way; the HDR path rounds once more (its
        // half-float image), and a direct frame resolves its samples after the tone curve,
        // so edges differ by a little.
        assert!(mean < 0.5, "{samples} samples: the direct frame differs by {mean:.2} on average");
        assert!(worst <= 48, "{samples} samples: a pixel differs by {worst}");
    }
}

/// One sample a pixel with the edge filter comes out closer to four samples than without it:
/// the filter does the work the samples did, on the edges, and leaves the rest alone.
#[test]
fn edge_filter_smooths_a_one_sample_frame() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // Bloom keeps the post pass, where the filter runs.
    let shot = |r: &mut Renderer, env: serde_json::Value| r.capture(&gpu, &room(env), &view(), 320, 240).unwrap();
    // Opaque, against the sky: passthrough leaves the filter off.
    let sky = |v: Value| {
        let mut e =
            json!({"passthrough": false, "bloom": 0.04, "sky_zenith": [0.1, 0.2, 0.5], "sky_horizon": [0.5, 0.6, 0.8]});
        e.as_object_mut().unwrap().extend(v.as_object().unwrap().clone());
        e
    };
    let four = shot(&mut r, sky(json!({"edge_samples": 4})));
    let hard = shot(&mut r, sky(json!({"edge_samples": 1, "edge_filter": false})));
    let smooth = shot(&mut r, sky(json!({"edge_samples": 1})));
    smooth.save(out_dir().join("edge_filter_1.png")).unwrap();
    hard.save(out_dir().join("edge_filter_off_1.png")).unwrap();
    four.save(out_dir().join("edge_filter_ref_4.png")).unwrap();
    let off = |a: &image::RgbaImage, b: &image::RgbaImage| -> f64 {
        a.pixels()
            .zip(b.pixels())
            .map(|(x, y)| (0..3).map(|c| (x.0[c] as i32 - y.0[c] as i32).abs() as f64).sum::<f64>())
            .sum()
    };
    // Measured where the edges are: the pixels one sample gets visibly wrong.
    let edges: Vec<usize> = hard
        .pixels()
        .zip(four.pixels())
        .enumerate()
        .filter(|(_, (x, y))| (0..3).map(|c| (x.0[c] as i32 - y.0[c] as i32).abs()).sum::<i32>() > 30)
        .map(|(i, _)| i)
        .collect();
    let at = |img: &image::RgbaImage, i: usize| *img.get_pixel(i as u32 % 320, i as u32 / 320);
    let err = |img: &image::RgbaImage| -> f64 {
        edges
            .iter()
            .map(|&i| (0..3).map(|c| (at(img, i).0[c] as i32 - at(&four, i).0[c] as i32).abs() as f64).sum::<f64>())
            .sum()
    };
    let _ = off;
    let (hard_off, smooth_off) = (err(&hard), err(&smooth));
    assert!(edges.len() > 100, "the scene has edges to smooth ({})", edges.len());
    assert!(
        smooth_off < hard_off * 0.7,
        "on {} edge pixels: filtered {smooth_off:.0} against unfiltered {hard_off:.0} from four samples",
        edges.len()
    );
    // Flat areas are untouched: most pixels are the same as without the filter.
    let same = hard.pixels().zip(smooth.pixels()).filter(|(x, y)| x == y).count();
    assert!(same as f64 > 0.85 * (320.0 * 240.0), "only {same} pixels unchanged");
}

#[test]
fn bloom_keeps_the_post_pass() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    r.capture(&gpu, &room(json!({"bloom": 0.04})), &view(), 160, 120).unwrap();
    assert!(!r.drew_direct());
    r.capture(&gpu, &room(json!({"passthrough": false})), &view(), 160, 120).unwrap();
    assert!(!r.drew_direct(), "the sky has no direct variant yet");
}
