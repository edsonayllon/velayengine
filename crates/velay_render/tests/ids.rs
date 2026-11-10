//! The ID buffer: picking, occlusion (solo), what doesn't pick, and that it leaves the lit
//! render alone.

mod common;

use common::*;
use glam::Vec3;
use serde_json::json;
use velay_core::{EntityId, Op, World, ops::apply_batch};
use velay_render::{IdBuffer, Renderer, View};

const W: u32 = 320;
const H: u32 = 240;

fn world(ops: serde_json::Value) -> World {
    let mut w = World::new();
    apply(&mut w, ops);
    w
}

fn apply(w: &mut World, ops: serde_json::Value) {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    apply_batch(w, &ops).unwrap();
}

fn id(w: &World, name: &str) -> EntityId {
    w.find(name).unwrap_or_else(|| panic!("no entity {name:?}"))
}

/// The entity at the pixel where `p` lands.
fn pick(ids: &IdBuffer, view: &View, p: Vec3) -> Option<EntityId> {
    let px = view.project(ids.width, ids.height, p).expect("in front of the camera");
    ids.id_at(px.x as u32, px.y as u32)
}

/// Two unit cubes on no ground: `front` hides the left part of `back`.
fn two_cubes() -> (World, View) {
    let w = world(json!([
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-45, 30, 0]}}},
        {"op": "spawn", "name": "front", "components": {"Transform": {"translation": [-0.4, 0.5, 1.5]}, "MeshRenderer": {"material": {"base_color": [0.8, 0.3, 0.2, 1]}}}},
        {"op": "spawn", "name": "back", "components": {"Transform": {"translation": [0.4, 0.5, -1.0]}, "MeshRenderer": {"material": {"base_color": [0.2, 0.4, 0.8, 1]}}}},
    ]));
    (w, View::look_at(Vec3::new(0.0, 1.0, 6.0), Vec3::new(0.0, 0.5, 0.0), 45.0))
}

#[test]
fn ids_pick_the_nearest_entity_and_sky_is_zero() {
    let Some(gpu) = gpu() else { return };
    let (w, view) = two_cubes();
    let (front, back) = (id(&w, "front"), id(&w, "back"));
    let mut r = Renderer::new(&gpu);
    let ids = r.capture_ids(&gpu, &w, &view, W, H, None).unwrap();
    assert_eq!((ids.width, ids.height, ids.ids.len(), ids.positions.len()), (W, H, (W * H) as usize, (W * H) as usize));
    eprintln!("primitive ids supported: {}", ids.primitives.is_some());

    // The front cube's near face, the back cube's uncovered right side, and the back cube's
    // left side, which the front cube hides.
    assert_eq!(pick(&ids, &view, Vec3::new(-0.4, 0.5, 2.0)), Some(front));
    assert_eq!(pick(&ids, &view, Vec3::new(0.8, 0.5, -0.5)), Some(back));
    assert_eq!(pick(&ids, &view, Vec3::new(0.0, 0.5, -0.5)), Some(front));
    // Sky: the top corners.
    for (x, y) in [(2, 2), (W - 3, 2)] {
        assert_eq!(ids.id_at(x, y), None);
        assert_eq!(ids.ids[(y * W + x) as usize], 0);
        assert_eq!(ids.position_at(x, y), None);
    }
    assert_eq!(ids.id_at(W, 0), None, "off-image reads as nothing");

    // The hit point is on the front cube's near face (z = 2), at the depth the camera sees it.
    let px = view.project(W, H, Vec3::new(-0.4, 0.5, 2.0)).unwrap();
    let hit = ids.position_at(px.x as u32, px.y as u32).unwrap();
    assert!((hit.z - 2.0).abs() < 0.01 && (hit.x + 0.4).abs() < 0.05 && (hit.y - 0.5).abs() < 0.05, "{hit:?}");
    let depth = ids.depth_at(px.x as u32, px.y as u32).unwrap();
    let fwd = view.rotation * Vec3::NEG_Z;
    assert!((depth - (hit - view.eye).dot(fwd)).abs() < 1e-3, "depth {depth}");
    if ids.primitives.is_some() {
        // A cube has 12 triangles.
        assert!(ids.primitive_at(px.x as u32, px.y as u32).unwrap() < 12);
    }

    // Coverage: both cubes, ordered by id, with boxes that contain the picked pixels.
    let cov = ids.coverage();
    assert_eq!(cov.keys().copied().collect::<Vec<_>>(), vec![front, back]);
    let f = cov[&front];
    assert!(f.pixels > 500, "{f:?}");
    assert!(
        f.bbox[0] <= px.x as u32 && px.x as u32 <= f.bbox[2] && f.bbox[1] <= px.y as u32 && px.y as u32 <= f.bbox[3]
    );
}

#[test]
fn solo_shows_what_occluders_hide() {
    let Some(gpu) = gpu() else { return };
    let (w, view) = two_cubes();
    let (front, back) = (id(&w, "front"), id(&w, "back"));
    let mut r = Renderer::new(&gpu);
    let full = r.capture_ids(&gpu, &w, &view, W, H, None).unwrap();
    let solo = r.capture_ids(&gpu, &w, &view, W, H, Some(&[back])).unwrap();

    assert_eq!(pick(&solo, &view, Vec3::new(0.0, 0.5, -0.5)), Some(back), "nothing hides a solo entity");
    assert_eq!(pick(&solo, &view, Vec3::new(-0.4, 0.5, 2.0)), None, "others aren't drawn");
    let solo_cov = solo.coverage();
    assert_eq!(solo_cov.keys().copied().collect::<Vec<_>>(), vec![back]);
    let (seen, all) = (full.coverage()[&back].pixels, solo_cov[&back].pixels);
    let occluded = 1.0 - seen as f32 / all as f32;
    eprintln!("back: {seen} of {all} pixels visible, {:.0}% occluded", occluded * 100.0);
    assert!(all > seen, "solo {all} should exceed full {seen}");
    assert!(occluded > 0.1 && occluded < 0.9, "occluded {occluded}");

    // A solo of an entity that isn't drawn is empty; the front cube alone matches its full view.
    let none = r.capture_ids(&gpu, &w, &view, W, H, Some(&[EntityId(9999)])).unwrap();
    assert!(none.ids.iter().all(|&i| i == 0));
    // An empty world is all sky.
    let empty = r.capture_ids(&gpu, &World::new(), &view, W, H, None).unwrap();
    assert!(empty.coverage().is_empty());
    let f = r.capture_ids(&gpu, &w, &view, W, H, Some(&[front])).unwrap();
    assert_eq!(f.coverage()[&front], full.coverage()[&front]);
}

#[test]
fn skinned_and_parented_entities_pick_where_drawn() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("ids_project");
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("assets/column.glb"), skinned_column_glb(0.0, [1.0, 1.0, 1.0, 1.0])).unwrap();
    let w = world(json!([
        {"op": "spawn", "name": "posed", "components": {"MeshRenderer": {"mesh": {"asset": "assets/column.glb"}}, "Pose": {"joints": bend_pose(-50.0)}}},
        {"op": "spawn", "name": "base", "components": {"Transform": {"translation": [-2.0, 0.0, 0.0]}}},
        {"op": "spawn", "name": "child", "components": {"Parent": {"entity": "base"}, "Transform": {"translation": [0.0, 1.0, 0.0], "scale": [0.5, 0.5, 0.5]}, "MeshRenderer": {}}},
    ]));
    let posed = id(&w, "posed");
    let view = View::look_at(Vec3::new(0.0, 1.2, 5.0), Vec3::new(-0.5, 1.0, 0.0), 50.0);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let ids = r.capture_ids(&gpu, &w, &view, W, H, None).unwrap();

    // The tip bends -50° about Z at y = 1: the top (0, 2, 0) lands at about (0.77, 1.64, 0).
    let tip = Vec3::new(0.77 * 0.85, 1.0 + 0.64 * 0.85, 0.0);
    assert_eq!(pick(&ids, &view, tip), Some(posed), "the posed tip");
    assert_eq!(pick(&ids, &view, Vec3::new(0.0, 1.95, 0.0)), None, "where the unposed top would be");
    // The skinned hit is on the bent tip, not the bind pose.
    let px = view.project(W, H, tip).unwrap();
    let hit = ids.position_at(px.x as u32, px.y as u32).unwrap();
    assert!(hit.x > 0.4 && hit.y > 1.3, "{hit:?}");

    // The child sits at its parent's offset: world (-2, 1, 0).
    assert_eq!(pick(&ids, &view, Vec3::new(-2.0, 1.0, 0.25)), Some(id(&w, "child")));
    assert_eq!(pick(&ids, &view, Vec3::new(0.0, 1.0, 0.25)), Some(posed), "the column body");
}

#[test]
fn shadow_catchers_do_not_pick() {
    let Some(gpu) = gpu() else { return };
    let w = world(json!([
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-60, 30, 0]}}},
        {"op": "spawn", "name": "catcher", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [10, 10]}, "material": {"shadow_catcher": 1.0}}}},
        {"op": "spawn", "name": "box", "components": {"Transform": {"translation": [0.0, 0.5, 0.0]}, "MeshRenderer": {}}},
    ]));
    let view = View::look_at(Vec3::new(0.0, 3.0, 5.0), Vec3::ZERO, 45.0);
    let mut r = Renderer::new(&gpu);
    let ids = r.capture_ids(&gpu, &w, &view, W, H, None).unwrap();
    assert_eq!(pick(&ids, &view, Vec3::new(0.0, 0.5, 0.5)), Some(id(&w, "box")));
    assert_eq!(pick(&ids, &view, Vec3::new(2.0, 0.0, 2.0)), None, "the catcher plane");
    assert_eq!(ids.coverage().keys().copied().collect::<Vec<_>>(), vec![id(&w, "box")]);
}

#[test]
fn a_second_capture_sees_the_move() {
    let Some(gpu) = gpu() else { return };
    let (mut w, view) = two_cubes();
    let front = id(&w, "front");
    let mut r = Renderer::new(&gpu);
    let before = r.capture_ids(&gpu, &w, &view, W, H, None).unwrap();
    assert_eq!(pick(&before, &view, Vec3::new(-0.4, 0.5, 2.0)), Some(front));
    apply(
        &mut w,
        json!([{"op": "set", "entity": "front", "component": "Transform", "value": {"translation": [-1.6, 1.8, 1.5]}}]),
    );
    let after = r.capture_ids(&gpu, &w, &view, W, H, None).unwrap();
    assert_eq!(pick(&after, &view, Vec3::new(-0.4, 0.5, 2.0)), None, "the old place is empty");
    assert_eq!(pick(&after, &view, Vec3::new(-1.6, 1.8, 2.0)), Some(front), "the new place picks");
    // The back cube is no longer hidden.
    assert_eq!(pick(&after, &view, Vec3::new(0.0, 0.5, -0.5)), Some(id(&w, "back")));
}

#[test]
fn the_lit_capture_is_untouched_by_the_id_pass() {
    let Some(gpu) = gpu() else { return };
    let w = world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"fog_density": 0.01, "ssao": 1.0}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.5}, "Transform": {"rotation": [-40, 35, 0]}}},
        {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": {"base_color": [0.35, 0.42, 0.25, 1]}}}},
        {"op": "spawn", "name": "box", "components": {"Transform": {"translation": [-1.2, 0.5, 0], "rotation": [0, 25, 0]}, "MeshRenderer": {"material": {"base_color": [0.8, 0.3, 0.2, 1]}}}},
        {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [0.4, 0.6, 0.4]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.6}, "material": {"metallic": 1.0, "roughness": 0.25}}}},
        {"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [-0.5, 0.4, 1.5]}, "Light": {"kind": "point", "color": [1.0, 0.5, 0.2], "intensity": 6, "range": 4}}},
    ]));
    let view = View::look_at(Vec3::new(3.5, 2.6, 5.0), Vec3::new(0.0, 0.5, 0.0), 45.0);
    let mut r = Renderer::new(&gpu);
    let a = r.capture(&gpu, &w, &view, W, H).unwrap();
    // Different sizes and a solo list, so nothing the ID pass leaves behind matches by luck.
    r.capture_ids(&gpu, &w, &view, 200, 150, Some(&[id(&w, "ball")])).unwrap();
    r.capture_ids(&gpu, &w, &view, W, H, None).unwrap();
    let b = r.capture(&gpu, &w, &view, W, H).unwrap();
    assert!(a.as_raw() == b.as_raw(), "the lit capture changed after capture_ids");

    // The combined call returns the same image, and ids that line up with a separate capture.
    let (c, ids) = r.capture_with_ids(&gpu, &w, &view, W, H, None).unwrap();
    assert!(a.as_raw() == c.as_raw(), "capture_with_ids changed the image");
    assert_eq!(ids, r.capture_ids(&gpu, &w, &view, W, H, None).unwrap());
    let (_, solo) = r.capture_with_ids(&gpu, &w, &view, W, H, Some(&[id(&w, "ball")])).unwrap();
    assert_eq!(solo.coverage().keys().copied().collect::<Vec<_>>(), vec![id(&w, "ball")]);
    let d = r.capture(&gpu, &w, &view, W, H).unwrap();
    assert!(a.as_raw() == d.as_raw(), "a solo capture_with_ids disturbed the next frame");
}

/// A 2 m square card facing +Z whose texture's left half is fully transparent (glTF `MASK`).
fn half_cut_card_glb() -> Vec<u8> {
    let mut g = Glb::default();
    let p = [-1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, -1.0, 2.0, 0.0];
    let n = [0.0f32, 0.0, 1.0].repeat(4);
    let uv = [0.0f32, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let pos = g.f32s(&p, "VEC3", 3, true);
    let nrm = g.f32s(&n, "VEC3", 3, false);
    let tex = g.f32s(&uv, "VEC2", 2, false);
    let ind = g.u32s(&[0, 1, 2, 0, 2, 3]);
    let img = image::RgbaImage::from_fn(64, 64, |x, _| image::Rgba([40, 160, 60, if x < 32 { 0 } else { 255 }]));
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let img_view = g.image_view(&png);
    g.finish(json!({
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "card", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": tex}, "indices": ind, "material": 0}]}],
        "materials": [{"alphaMode": "MASK", "alphaCutoff": 0.5, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"bufferView": img_view, "mimeType": "image/png"}]
    }))
}

#[test]
fn cut_out_texels_pick_what_is_behind() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("ids_cutout_project");
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("assets/card.glb"), half_cut_card_glb()).unwrap();
    let w = world(json!([
        {"op": "spawn", "name": "card", "components": {"MeshRenderer": {"mesh": {"asset": "assets/card.glb"}}}},
        {"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [0.0, 1.0, -2.0], "scale": [6.0, 4.0, 0.2]}, "MeshRenderer": {}}},
    ]));
    let view = View::look_at(Vec3::new(0.0, 1.0, 4.0), Vec3::new(0.0, 1.0, 0.0), 50.0);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let ids = r.capture_ids(&gpu, &w, &view, W, H, None).unwrap();
    assert_eq!(pick(&ids, &view, Vec3::new(0.5, 1.0, 0.0)), Some(id(&w, "card")), "the opaque half");
    assert_eq!(pick(&ids, &view, Vec3::new(-0.5, 1.0, 0.0)), Some(id(&w, "wall")), "through the cut-out half");
}
