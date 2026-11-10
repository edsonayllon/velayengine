mod common;

use common::*;
use serde_json::json;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

fn world(ops: serde_json::Value) -> World {
    let mut w = World::new();
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn stage(extra: serde_json::Value) -> World {
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.12, 0.14, 0.2], "sky_horizon": [0.3, 0.28, 0.26], "ground": [0.08, 0.07, 0.06], "ambient_intensity": 0.5}}}),
        json!({"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 4.0, "color": [1.0, 0.85, 0.65]}, "Transform": {"rotation": [-45, 30, 0]}}}),
        json!({"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [12, 12]}, "material": {"base_color": [0.18, 0.15, 0.12, 1]}}}}),
        json!({"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0.0, 1.6, 4.5], "rotation": [-12, 0, 0]}, "Camera": {}}}),
    ];
    if let serde_json::Value::Array(a) = extra {
        ops.extend(a);
    }
    world(serde_json::Value::Array(ops))
}

/// Mean color of a rectangle of the image.
fn mean(img: &image::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let mut acc = [0.0f32; 3];
    let mut n = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y).0;
            for c in 0..3 {
                acc[c] += p[c] as f32;
            }
            n += 1.0;
        }
    }
    acc.map(|v| v / n)
}

#[test]
fn glb_loads_with_materials_textures_and_rest_pose() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("glb_project");
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("assets/column.glb"), skinned_column_glb(35.0, [1.0, 1.0, 1.0, 1.0])).unwrap();

    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let w = stage(json!([
        {"op": "spawn", "name": "column", "components": {"MeshRenderer": {"mesh": {"asset": "assets/column.glb"}}}},
        {"op": "spawn", "name": "posed", "components": {"Transform": {"translation": [2.6, 0, -1]}, "MeshRenderer": {"mesh": {"asset": "assets/column.glb"}}, "Pose": {"joints": bend_pose(-50.0)}}},
        {"op": "spawn", "name": "tinted", "components": {"Transform": {"translation": [-2.6, 0, -1]}, "MeshRenderer": {"mesh": {"asset": "assets/column.glb"}, "material": {"base_color": [0.2, 0.5, 0.9, 1]}}}},
        {"op": "spawn", "name": "missing", "components": {"MeshRenderer": {"mesh": {"asset": "assets/nope.glb"}}}},
    ]));
    let view = View::for_world(&w);
    let img = r.capture(&gpu, &w, &view, 800, 500).unwrap();
    let out = out_dir().join("glb_column.png");
    img.save(&out).unwrap();
    eprintln!("wrote {}", out.display());

    assert_eq!(r.stats.missing_meshes, 1);
    let errs = r.asset_errors();
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(errs[0].contains("assets/nope.glb"), "{errs:?}");
    // 3 columns x 2 parts batch into 2 draws (a tint is per instance, not per draw) + the ground.
    assert_eq!(r.stats.draw_calls, 3, "{:?}", r.stats);
    assert_eq!(r.stats.instances, 7, "{:?}", r.stats);
    let center = mean(&img, 380, 200, 420, 260);
    assert!(center[0] > center[2] * 1.5, "column body should be red, got {center:?}");
}

#[test]
fn hot_reload_picks_up_a_rewritten_file() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("reload_project");
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    let path = dir.join("assets/slab.glb");
    std::fs::write(&path, skinned_column_glb(0.0, [1.0, 1.0, 1.0, 1.0])).unwrap();

    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let w = stage(json!([
        {"op": "spawn", "name": "thing", "components": {"MeshRenderer": {"mesh": {"asset": "assets/slab.glb"}}}},
    ]));
    let view = View::for_world(&w);
    let before = r.capture(&gpu, &w, &view, 320, 200).unwrap();

    // Rewrite with a green-tinted slab; mtime granularity can be coarse, so nudge it forward.
    std::thread::sleep(std::time::Duration::from_millis(300));
    std::fs::write(&path, skinned_column_glb(0.0, [0.1, 1.0, 0.1, 1.0])).unwrap();
    let f = std::fs::File::options().write(true).open(&path).unwrap();
    f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(2)).unwrap();
    drop(f);
    let after = r.capture(&gpu, &w, &view, 320, 200).unwrap();
    after.save(out_dir().join("reload_after.png")).unwrap();

    let diff: u64 =
        before.pixels().zip(after.pixels()).map(|(a, b)| (a.0[1] as i64 - b.0[1] as i64).unsigned_abs()).sum();
    assert!(diff > 1000, "frame didn't change after the asset was rewritten (diff {diff})");

    // A broken rewrite keeps the last good mesh and reports the error.
    std::thread::sleep(std::time::Duration::from_millis(300));
    std::fs::write(&path, b"not a glb").unwrap();
    let f = std::fs::File::options().write(true).open(&path).unwrap();
    f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(4)).unwrap();
    drop(f);
    let broken = r.capture(&gpu, &w, &view, 320, 200).unwrap();
    assert_eq!(r.stats.missing_meshes, 0);
    assert!(r.asset_errors().iter().any(|e| e.contains("assets/slab.glb")), "{:?}", r.asset_errors());
    assert_eq!(broken.as_raw(), after.as_raw());
}

#[test]
fn material_texture_from_project_file() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("texture_project");
    std::fs::create_dir_all(dir.join("textures")).unwrap();
    std::fs::write(dir.join("textures/checker.png"), checker_png(256, 16, [240, 200, 120], [40, 30, 60])).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let w = stage(json!([
        {"op": "spawn", "name": "a", "components": {"Transform": {"translation": [-0.8, 0.6, 0]}, "MeshRenderer": {"material": {"base_color": [1, 1, 1, 1], "texture": "textures/checker.png"}}}},
        {"op": "spawn", "name": "b", "components": {"Transform": {"translation": [0.8, 0.6, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.6}, "material": {"texture": "textures/checker.png"}}}},
        {"op": "spawn", "name": "c", "components": {"Transform": {"translation": [0, 0.3, 1.2]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.5, 0.5, 0.5]}, "material": {"texture": "textures/missing.png"}}}},
    ]));
    let view = View::for_world(&w);
    let img = r.capture(&gpu, &w, &view, 640, 400).unwrap();
    let out = out_dir().join("textured.png");
    img.save(&out).unwrap();
    eprintln!("wrote {}", out.display());
    assert!(r.asset_errors().iter().any(|e| e.contains("textures/missing.png")));
    // Cube and sphere share a texture but not a mesh: two buckets; the missing-texture cube is a third.
    assert!(r.stats.draw_calls >= 4);
}

#[test]
fn tint_multiplies_asset_parts_instead_of_replacing_them() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("tint_project");
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("assets/column.glb"), skinned_column_glb(0.0, [1.0, 1.0, 1.0, 1.0])).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let shot = |r: &mut Renderer, material: serde_json::Value| {
        let w = stage(json!([
            {"op": "spawn", "name": "column", "components": {"MeshRenderer": {"mesh": {"asset": "assets/column.glb"}, "material": material}}},
        ]));
        r.capture(&gpu, &w, &View::for_world(&w), 400, 300).unwrap()
    };
    let own = shot(&mut r, json!({}));
    let tinted = shot(&mut r, json!({"tint": [0.5, 1.0, 1.0, 1.0]}));
    let replaced = shot(&mut r, json!({"base_color": [0.5, 0.8, 0.8, 1.0]}));
    tinted.save(out_dir().join("tint_column.png")).unwrap();
    // The red body keeps its hue, darker in red only; an override turns it the override colour.
    let (o, t, x) =
        (mean(&own, 190, 90, 210, 130), mean(&tinted, 190, 90, 210, 130), mean(&replaced, 190, 90, 210, 130));
    assert!(t[0] < o[0] * 0.9 && t[0] > t[2], "tinted body {t:?} vs own {o:?}");
    assert!(x[2] > x[0], "override should replace the red, got {x:?}");
}

/// Mean x of the red (column) pixels in rows `y0..y1` within columns `x0..x1`.
fn red_centroid(img: &image::RgbaImage, x0: u32, x1: u32, y0: u32, y1: u32) -> f32 {
    let (mut sx, mut n) = (0.0f32, 0.0f32);
    for y in y0..y1 {
        for x in x0..x1 {
            if is_red(img.get_pixel(x, y).0) {
                sx += x as f32;
                n += 1.0;
            }
        }
    }
    assert!(n > 20.0, "no column in x {x0}..{x1}, y {y0}..{y1}");
    sx / n
}

fn is_red(p: [u8; 4]) -> bool {
    let p = p.map(|c| c as f32);
    p[0] > 50.0 && p[0] > p[1] * 1.8 && p[0] > p[2] * 1.8
}

/// Blend shapes follow the `MorphWeights` contract on both the static and the skinned path:
/// a weight of 1 adds the full delta, and entities without weights (or with zeros) that share
/// the mesh and the draw call keep their rest shape.
#[test]
fn morph_targets_follow_morph_weights() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("morph_project");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("static.glb"), morph_column_glb(false)).unwrap();
    std::fs::write(dir.join("skinned.glb"), morph_column_glb(true)).unwrap();
    let scene = |w: f32| {
        let col = |name: &str, x: f32, asset: &str, weight: Option<f32>| {
            let mut c = json!({"Transform": {"translation": [x, 0, 0]}, "MeshRenderer": {"mesh": {"asset": asset}}});
            if let Some(wt) = weight {
                c["MorphWeights"] = json!({"weights": [wt], "names": ["lean"]});
            }
            json!({"op": "spawn", "name": name, "components": c})
        };
        stage(json!([
            col("static_morphed", -2.4, "static.glb", Some(w)),
            col("static_plain", -0.8, "static.glb", None),
            col("skinned_morphed", 0.8, "skinned.glb", Some(w)),
            col("skinned_plain", 2.4, "skinned.glb", Some(0.0)),
        ]))
    };
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let (sw, sh) = (800u32, 500u32);
    let w0 = scene(0.0);
    let view = View::for_world(&w0);
    let rest = r.capture(&gpu, &w0, &view, sw, sh).unwrap();
    let leaned = r.capture(&gpu, &scene(1.0), &view, sw, sh).unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    rest.save(out_dir().join("morph_rest.png")).unwrap();
    leaned.save(out_dir().join("morph_leaned.png")).unwrap();
    eprintln!("wrote {}", out_dir().join("morph_leaned.png").display());

    let differing = rest.pixels().zip(leaned.pixels()).filter(|(a, b)| a.0 != b.0).count();
    assert!(differing > 500, "weights 0 and 1 render the same ({differing} pixels differ)");
    // Each column's top: morphed ones lean right, plain ones don't. The window around a column
    // starts just left of its rest position, clear of the leaning neighbour on its left.
    let top = |img: &image::RgbaImage, x0: u32, x1: u32| {
        let y = (0..sh).find(|&y| (x0..x1).any(|x| is_red(img.get_pixel(x, y).0))).expect("column visible");
        red_centroid(img, x0, x1, y, y + 40)
    };
    for (q, morphed) in [(0u32, true), (1, false), (2, true), (3, false)] {
        let c = top(&rest, q * sw / 4, (q + 1) * sw / 4) as u32;
        let (x0, x1) = (c - 40, (c + 110).min(sw));
        let shift = top(&leaned, x0, x1) - top(&rest, x0, x1);
        if morphed {
            assert!(shift > 15.0, "column {q} should lean right, moved {shift:.1} px");
        } else {
            assert!(shift.abs() < 1.0, "column {q} has no weights and should not move, moved {shift:.1} px");
        }
    }
}

/// A PNG from a per-pixel function.
fn png(size: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let img = image::RgbaImage::from_fn(size, size, |x, y| image::Rgba(f(x, y)));
    let mut bytes = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png).unwrap();
    bytes
}

/// Three 1 m wall quads facing +Z at x = -1.2, 0, 1.2 (y 0.5..1.5), no tangents in the file:
/// 0 has a normal map of vertical ridges, 1 an occlusion map dark on its left half, 2 an
/// emissive map lit on its right half.
fn mapped_walls_glb() -> Vec<u8> {
    let mut g = Glb::default();
    let mut doc_meshes = Vec::new();
    let mut nodes = Vec::new();
    for k in 0..3 {
        let x = -1.2 + 1.2 * k as f32;
        let pos = [x - 0.5, 0.5, 0.0, x + 0.5, 0.5, 0.0, x + 0.5, 1.5, 0.0, x - 0.5, 1.5, 0.0];
        let nrm = [0.0, 0.0, 1.0].repeat(4);
        let uv = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let p = g.f32s(&pos, "VEC3", 3, true);
        let n = g.f32s(&nrm, "VEC3", 3, false);
        let t = g.f32s(&uv, "VEC2", 2, false);
        let i = g.u32s(&[0, 1, 2, 0, 2, 3]);
        doc_meshes.push(json!({"primitives": [{"attributes": {"POSITION": p, "NORMAL": n, "TEXCOORD_0": t}, "indices": i, "material": k}]}));
        nodes.push(k);
    }
    // Ridges along U: the surface leans toward +U, then -U, eight times across.
    let ridges = png(128, |x, _| {
        let s = (x as f32 / 128.0 * 8.0 * std::f32::consts::TAU).cos() * 0.8;
        let n = Vec3Like::norm([s, 0.0, 1.0]);
        [
            ((n[0] * 0.5 + 0.5) * 255.0) as u8,
            ((n[1] * 0.5 + 0.5) * 255.0) as u8,
            ((n[2] * 0.5 + 0.5) * 255.0) as u8,
            255,
        ]
    });
    let occlusion = png(64, |x, _| if x < 32 { [0, 255, 255, 255] } else { [255; 4] });
    let glow = png(64, |x, _| if x < 32 { [0, 0, 0, 255] } else { [255; 4] });
    let views: Vec<usize> = [ridges, occlusion, glow].iter().map(|b| g.image_view(b)).collect();
    let white = [0.7, 0.7, 0.7, 1.0];
    let doc = json!({
        "scene": 0,
        "scenes": [{"nodes": nodes}],
        "nodes": [{"mesh": 0}, {"mesh": 1}, {"mesh": 2}],
        "meshes": doc_meshes,
        "materials": [
            {"pbrMetallicRoughness": {"baseColorFactor": white, "metallicFactor": 0.0, "roughnessFactor": 0.8}, "normalTexture": {"index": 0}},
            {"pbrMetallicRoughness": {"baseColorFactor": white, "metallicFactor": 0.0, "roughnessFactor": 0.8}, "occlusionTexture": {"index": 1}},
            {"pbrMetallicRoughness": {"baseColorFactor": white, "metallicFactor": 0.0, "roughnessFactor": 0.8}, "emissiveFactor": [3.0, 0.0, 0.0], "emissiveTexture": {"index": 2}}
        ],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
        "images": views.iter().map(|v| json!({"bufferView": v, "mimeType": "image/png"})).collect::<Vec<_>>()
    });
    g.finish(doc)
}

struct Vec3Like;
impl Vec3Like {
    fn norm(v: [f32; 3]) -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|c| c / l)
    }
}

#[test]
fn normal_orm_and_emissive_maps_shade_per_pixel() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("maps_project");
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("assets/walls.glb"), mapped_walls_glb()).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    // A raking sun from +X, nearly along the walls, so the ridges catch it on one flank only.
    let w = world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.3, 0.3, 0.3], "sky_horizon": [0.3, 0.3, 0.3], "ground": [0.3, 0.3, 0.3], "ambient_intensity": 1.0, "painterly": 0.0, "bloom": 0.0, "vignette": 0.0}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0, "shadows": false}, "Transform": {"rotation": [0, 80, 0]}}},
        {"op": "spawn", "name": "walls", "components": {"MeshRenderer": {"mesh": {"asset": "assets/walls.glb"}}}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0.0, 1.0, 3.0]}, "Camera": {"fov_y_deg": 40.0}}},
    ]));
    let view = View::for_world(&w);
    let (iw, ih) = (900u32, 400u32);
    let img = r.capture(&gpu, &w, &view, iw, ih).unwrap();
    let out = out_dir().join("maps.png");
    img.save(&out).unwrap();
    eprintln!("wrote {}", out.display());
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());

    let vp = view.proj_matrix(iw as f32 / ih as f32) * view.view_matrix();
    let px = |x: f32, y: f32| {
        let c = vp.project_point3(glam::Vec3::new(x, y, 0.0));
        (((c.x * 0.5 + 0.5) * iw as f32) as u32, ((0.5 - c.y * 0.5) * ih as f32) as u32)
    };
    let lum = |p: [f32; 3]| 0.3 * p[0] + 0.59 * p[1] + 0.11 * p[2];

    // Wall 0: brightness swings column to column with the ridges.
    let (x0, y0) = px(-1.65, 1.3);
    let (x1, y1) = px(-0.75, 0.7);
    let cols: Vec<f32> = (x0..x1).map(|x| lum(mean(&img, x, y0, x + 1, y1))).collect();
    let (lo, hi) = cols.iter().fold((f32::MAX, f32::MIN), |(a, b), &c| (a.min(c), b.max(c)));
    assert!(hi - lo > 40.0, "ridged wall should stripe under a raking sun: {lo}..{hi}");

    // Wall 1: occlusion darkens the left half's ambient (the sun lights both halves alike).
    let (lx0, ly0) = px(-0.4, 1.3);
    let (lx1, ly1) = px(-0.1, 0.7);
    let (rx0, _) = px(0.1, 1.3);
    let (rx1, _) = px(0.4, 0.7);
    let (left, right) = (lum(mean(&img, lx0, ly0, lx1, ly1)), lum(mean(&img, rx0, ly0, rx1, ly1)));
    assert!(left + 15.0 < right, "occluded half should be darker: {left} vs {right}");
    let flat: Vec<f32> = (rx0..rx1).map(|x| lum(mean(&img, x, ly0, x + 1, ly1))).collect();
    let (flo, fhi) = flat.iter().fold((f32::MAX, f32::MIN), |(a, b), &c| (a.min(c), b.max(c)));
    assert!(fhi - flo < 12.0, "a wall without a normal map stays even: {flo}..{fhi}");

    // Wall 2: only the right half glows red.
    let (gx0, _) = px(0.8, 1.3);
    let (gx1, _) = px(1.1, 0.7);
    let (hx0, _) = px(1.3, 1.3);
    let (hx1, _) = px(1.6, 0.7);
    let (dark, lit) = (mean(&img, gx0, ly0, gx1, ly1), mean(&img, hx0, ly0, hx1, ly1));
    assert!(lit[0] > dark[0] + 40.0 && lit[0] > lit[1] * 1.3, "emissive half should glow red: {dark:?} vs {lit:?}");
}
