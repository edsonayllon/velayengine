//! Branches and leaves that swing by themselves (`Sway::branches`).

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Op, World, mesh::MeshData, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 320;

/// A trunk with four bare branches and a card at the end of each, every one a piece of its own.
fn tree() -> MeshData {
    let mut all = MeshData::default();
    let mut block = |a: Vec3, b: Vec3, wide: f32| {
        let way = (b - a).normalize();
        let (x, y) = way.any_orthonormal_pair();
        let first = all.positions.len() as u32;
        for end in [a, a.lerp(b, 0.25), a.lerp(b, 0.5), a.lerp(b, 0.75), b] {
            for out in [x + y, y - x, -x - y, x - y] {
                all.positions.push((end + out * wide).to_array());
                all.normals.push(out.normalize().to_array());
                all.uvs.push([0.0; 2]);
            }
        }
        for ring in 0..4 {
            for s in 0..4 {
                let (p, q) = (first + ring * 4 + s, first + ring * 4 + (s + 1) % 4);
                all.indices.extend([p, q, p + 4, q, q + 4, p + 4]);
            }
        }
    };
    block(Vec3::ZERO, Vec3::new(0.0, 4.0, 0.0), 0.08);
    for (k, side) in [Vec3::X, Vec3::NEG_X, Vec3::new(0.7, 0.0, 0.7), Vec3::new(-0.7, 0.0, 0.7)].into_iter().enumerate()
    {
        let from = Vec3::Y * (2.0 + 0.45 * k as f32);
        let to = from + side * 1.5 + Vec3::Y * 0.4;
        block(from + side * 0.05, to, 0.03);
        block(to - side * 0.1, to + Vec3::Y * 0.5 + side * 0.2, 0.1);
    }
    all
}

fn world(sway: Value) -> World {
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "air", "components": {"Environment": {"bloom": 0, "wind": {"heading_deg": 0}}}},
        {"op": "spawn", "name": "tree", "components": {"Transform": {}, "Sway": sway,
            "MeshRenderer": {"mesh": {"asset": "tree"}, "material": {"base_color": [0.1, 0.06, 0.03, 1]}}}},
    ]))
    .unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn at(r: &mut Renderer, gpu: &velay_render::Gpu, w: &mut World, seconds: f32) -> RgbaImage {
    let e = w.find("air").unwrap();
    let mut env = w.get::<velay_core::Environment>(e).unwrap();
    env.wind.clock = seconds;
    w.insert(e, env);
    r.capture(gpu, w, &View::look_at(Vec3::new(0.0, 2.3, 7.0), Vec3::new(0.0, 2.3, 0.0), 45.0), W, H).unwrap()
}

/// How many pixels are other ones.
fn moved(a: &RgbaImage, b: &RgbaImage) -> usize {
    a.pixels().zip(b.pixels()).filter(|(p, q)| (0..3).any(|c| p[c].abs_diff(q[c]) > 24)).count()
}

#[test]
fn branches_swing_by_themselves_and_the_trunk_does_not() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    r.register_mesh(&gpu, "tree", &tree());
    // (No lean to speak of, so that what moves is the branches: they go by its share of the height.)
    let mut still = world(json!({"amount": 0.05, "flutter": 0}));
    let mut alive = world(json!({"amount": 0.05, "flutter": 0, "branches": 1}));
    let mut shots = Vec::new();
    for t in [1.0, 1.4, 1.8] {
        let (a, b) = (at(&mut r, &gpu, &mut still, t), at(&mut r, &gpu, &mut alive, t));
        b.save(out_dir().join(format!("swing_{}.png", (t * 10.0) as u32))).unwrap();
        a.save(out_dir().join(format!("swing_{}_plain.png", (t * 10.0) as u32))).unwrap();
        shots.push((a, b));
    }
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    for (a, b) in &shots {
        assert!(moved(a, b) > 200, "the branches stand as the plain ones do: {}", moved(a, b));
        // The lower half of the trunk is where it was.
        let low = |i: &RgbaImage| image::imageops::crop_imm(i, 0, H * 3 / 5, W, H * 2 / 5).to_image();
        assert!(moved(&low(a), &low(b)) < 20, "{}", moved(&low(a), &low(b)));
    }
    assert!(moved(&shots[0].1, &shots[1].1) > moved(&shots[0].0, &shots[1].0), "they move on in time");
}
