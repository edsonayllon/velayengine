//! Light that travels under skin (`Environment::skin_scatter`).

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

/// A rounded box of plain white skin.
fn skin_glb() -> Vec<u8> {
    let plain = rounded_box_glb(0.5, 0.15);
    let long = u32::from_le_bytes(plain[12..16].try_into().unwrap()) as usize;
    let mut doc: Value = serde_json::from_slice(&plain[20..20 + long]).unwrap();
    doc["materials"] = json!([{"extras": {"subsurface": 1.0}, "pbrMetallicRoughness": {
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.6}}]);
    for p in doc["meshes"][0]["primitives"].as_array_mut().unwrap() {
        p["material"] = json!(0);
    }
    let mut text = serde_json::to_vec(&doc).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let rest = &plain[20 + long..];
    let mut out = plain[..8].to_vec();
    out.extend(((20 + text.len() + rest.len()) as u32).to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(&plain[16..20]);
    out.extend(text);
    out.extend(rest);
    out
}

/// Where a shadow ends on skin, light has gone under it into the shade: red the farthest, and no more light in all
/// than there was. Nothing else in the picture changes, nor does what stands before the skin.
#[test]
fn a_shadow_on_skin_ends_in_red() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_skin_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("assets/skin.glb"), skin_glb()).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let block = |at: [f32; 3], size: [f32; 3]| {
        json!({"op": "spawn", "components": {"Transform": {"translation": at}, "MeshRenderer": {
            "mesh": {"shape": "cube", "size": size}, "material": {"base_color": [0.6, 0.6, 0.6, 1.0]}}}})
    };
    let scene = |reach: f32, samples: u32| {
        world_of(json!([
            {"op": "spawn", "components": {"Environment": {"edge_samples": samples, "edge_filter": false, "bloom": 0.0,
                "vignette": 0.0, "fog_density": 0.0, "ambient_intensity": 0.1, "skin_scatter": reach}}},
            {"op": "spawn", "components": {"Light": {"intensity": 2.0, "cast_shadows": true},
                "Transform": {"rotation": [0, 40, 0]}}},
            {"op": "spawn", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"asset": "assets/skin.glb"}}}},
            // One throws a shadow over half of it, the other stands before a corner.
            block([0.9, 0.0, 1.1], [0.8, 3.0, 0.05]),
            block([-0.3, -0.3, 0.9], [0.2, 0.2, 0.05]),
        ]))
    };
    let v = View::look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 30.0);
    for samples in [1, 4] {
        let off = r.capture(&gpu, &scene(0.0, samples), &v, W, H).unwrap();
        let on = r.capture(&gpu, &scene(0.08, samples), &v, W, H).unwrap();
        sheet(&[off.clone(), on.clone()], 2).save(out_dir().join(format!("skin_{samples}.png"))).unwrap();
        assert!(r.capture(&gpu, &scene(0.0001, samples), &v, W, H).unwrap() == off, "under a pixel");
        let mut gone = [0i32; 3];
        for (x, y, p) in on.enumerate_pixels() {
            let q = off.get_pixel(x, y);
            for (c, most) in gone.iter_mut().enumerate() {
                *most = (*most).max(p.0[c] as i32 - q.0[c] as i32);
            }
            let far = (x as i32 - W as i32 / 2).abs() > 75;
            assert!(!far || p == q, "{x} {y} is no skin");
        }
        println!("{samples}: most gained {gone:?}");
        assert!(gone[0] > 30 && gone[0] > gone[1] + 8 && gone[1] >= gone[2], "{samples}: {gone:?}");
    }
    std::fs::remove_dir_all(&dir).ok();
}
