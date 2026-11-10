//! Visual checks: forge assets rendered with velay_render under a warm key light. The PNGs land
//! in the temp dir (`velay_forge_*.png`) for a person or agent to look at. GPU tests skip
//! themselves when no adapter exists.

use glam::{Quat, Vec3};
use serde_json::json;
use velay_core::{
    EntityId, Environment, Light, LightKind, Material, MeshRenderer, MeshSource, Primitive, Transform, World,
};
use velay_forge::glb::Asset;
use velay_render::{Gpu, Renderer, View};

/// A warm, tenebrist-leaning stage: one warm key from the front-right, dim amber fill, umber ground.
fn stage(r: &mut Renderer, gpu: &Gpu, asset: &Asset, key: &str) -> World {
    let lift = -asset.merged_mesh().bounds().0.y;
    stage_with(r, gpu, asset, key, lift, false).0
}

/// [`stage`] with an explicit lift; `rigged` keeps the skeleton so the GPU skins the file (and
/// applies its blend shapes). Returns the world and the asset's entity.
fn stage_with(r: &mut Renderer, gpu: &Gpu, asset: &Asset, key: &str, lift: f32, rigged: bool) -> (World, EntityId) {
    let mut w = World::new();
    let env = w.spawn();
    w.insert(
        env,
        Environment {
            sky_zenith: [0.08, 0.06, 0.05],
            sky_horizon: [0.32, 0.22, 0.13],
            ground: [0.1, 0.07, 0.05],
            ambient_intensity: 0.45,
            fog_color: [0.2, 0.14, 0.09],
            fog_density: 0.0,
            exposure: 1.0,
            painterly: 0.0,
            ..Default::default()
        },
    );
    let sun = w.spawn();
    w.insert(
        sun,
        Light { kind: LightKind::Directional, color: [1.0, 0.82, 0.6], intensity: 3.6, ..Default::default() },
    );
    w.insert(
        sun,
        Transform::default().with_rotation(Quat::from_euler(
            glam::EulerRot::YXZ,
            145f32.to_radians(),
            -30f32.to_radians(),
            0.0,
        )),
    );
    let rim = w.spawn();
    w.insert(
        rim,
        Light {
            kind: LightKind::Directional,
            color: [0.9, 0.7, 0.45],
            intensity: 0.8,
            cast_shadows: false,
            ..Default::default()
        },
    );
    w.insert(
        rim,
        Transform::default().with_rotation(Quat::from_euler(
            glam::EulerRot::YXZ,
            -35f32.to_radians(),
            -15f32.to_radians(),
            0.0,
        )),
    );
    let ground = w.spawn();
    w.insert(ground, MeshRenderer::new(Primitive::Plane { size: [12.0, 12.0] }, Material::color(0.12, 0.08, 0.05)));
    // Stand the asset on the ground. It goes through a real .glb, the way games load it, so its
    // textures and UVs are what get drawn. A posed preview is already skinned on the CPU, so
    // its skeleton is dropped and the file draws as static geometry.
    let dir = std::env::temp_dir().join("velay_forge_visual_assets");
    std::fs::create_dir_all(&dir).unwrap();
    let mut a = asset.clone();
    if !rigged {
        a.skeleton = None;
        a.clips.clear();
    }
    let file = format!("{key}.glb");
    std::fs::write(dir.join(&file), velay_forge::glb::write_glb(&a).unwrap()).unwrap();
    r.set_asset_root(dir);
    let _ = gpu;
    let e = w.spawn();
    w.insert(e, Transform::from_xyz(0.0, lift, 0.0));
    w.insert(e, MeshRenderer { mesh: MeshSource::Asset { asset: file }, ..Default::default() });
    (w, e)
}

/// A suffix from the shot-tag env var, so successive looks get fresh file names.
fn tag() -> String {
    std::env::var("VELAY_SHOT_TAG").map(|t| format!("_{t}")).unwrap_or_default()
}

/// Renders an asset from several yaw angles around its bounds; returns the PNG paths.
fn shoot(
    asset: &Asset,
    key: &str,
    views: &[(&str, f32)],
    size: (u32, u32),
    focus: Option<(Vec3, f32)>,
) -> Vec<std::path::PathBuf> {
    let gpu = match Gpu::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping: {e}");
            return vec![];
        }
    };
    let mut r = Renderer::new(&gpu);
    let world = stage(&mut r, &gpu, asset, key);
    let (lo, hi) = asset.merged_mesh().bounds();
    let (lo, hi) = (lo - Vec3::Y * lo.y, hi - Vec3::Y * lo.y);
    let (center, radius) = focus.unwrap_or(((lo + hi) * 0.5, (hi - lo).length() * 0.5));
    let mut out = vec![];
    for (label, yaw) in views {
        let dir = Vec3::new(yaw.to_radians().sin(), 0.18, -yaw.to_radians().cos()).normalize();
        // Yaw 0 looks at the figure's face: the figure faces -Z, so the camera sits on -Z.
        let view = View::look_at(center + dir * radius * 2.6, center, 40.0);
        let img = r.capture(&gpu, &world, &view, size.0, size.1).unwrap();
        for e in r.asset_errors() {
            eprintln!("asset error: {e}");
        }
        let path = std::env::temp_dir().join(format!("velay_forge_{key}_{label}{}.png", tag()));
        img.save(&path).unwrap();
        eprintln!("wrote {}", path.display());
        out.push(path);
    }
    out
}

#[test]
fn model_urn_renders() {
    let p: velay_forge::model::ModelParams = serde_json::from_value(json!({
        "name": "urn",
        "resolution": 96,
        "triangle_budget": 12000,
        "parts": [
            {"sdf": {"type": "union", "k": 0.04, "children": [
                {"type": "noise", "amplitude": 0.004, "frequency": 18, "child": {"type": "ellipsoid", "radii": [0.3, 0.36, 0.3]}},
                {"type": "transform", "translate": [0, 0.38, 0], "child": {"type": "torus", "radius": 0.13, "tube": 0.035}},
                {"type": "mirror", "axis": "x", "child": {"type": "transform", "translate": [0.3, 0.12, 0], "rotate": [90, 0, 0],
                    "child": {"type": "torus", "radius": 0.08, "tube": 0.018}}}
            ]}, "material": {"color": [0.45, 0.2, 0.09], "roughness": 0.8}},
            {"lathe": {"profile": [[0, 0], [0.18, 0], [0.2, 0.06], [0.12, 0.08], [0, 0.08]]}, "transform": {"translate": [0, -0.42, 0]},
             "material": {"color": [0.25, 0.18, 0.12]}},
            {"sweep": {"path": [[-0.6, -0.42, 0.3], [-0.4, -0.3, 0.5], [0.0, -0.4, 0.6], [0.4, -0.35, 0.4]], "radius": 0.02, "radius_end": 0.01},
             "material": {"color": [0.6, 0.45, 0.2], "metallic": 1.0, "roughness": 0.35}}
        ]
    }))
    .unwrap();
    let asset = velay_forge::model::build(&p, None).unwrap();
    let shots = shoot(&asset, "urn", &[("front", 20.0)], (480, 360), None);
    let _ = shots;
}

#[test]
fn textured_generators_render() {
    // A bark-textured trunk (sweep), a turned pot (lathe), a flared loft and a wall (extrude):
    // every generator part must show its texture at a steady texel size.
    let p: velay_forge::model::ModelParams = serde_json::from_value(json!({
        "name": "generators",
        "uv_scale": 2.0,
        "parts": [
            {"sweep": {"path": [[0, 0, 0], [0.1, 0.8, 0.05], [-0.05, 1.6, 0.0], [0.2, 2.2, 0.1]], "radius": 0.22, "radius_end": 0.08},
             "material": {"texture": {"preset": "bark", "size": 256}}},
            {"lathe": {"profile": [[0, 0], [0.25, 0], [0.32, 0.25], [0.18, 0.55], [0.22, 0.65]]}, "transform": {"translate": [0.9, 0, 0]},
             "material": {"texture": {"preset": "red_earth", "size": 256}}},
            {"loft": {"sections": [{"center": [0, 0, 0], "radius": 0.3}, {"center": [0, 0.6, 0], "radii": [0.15, 0.1]}, {"center": [0, 1.0, 0], "radius": 0.25}]},
             "transform": {"translate": [-0.9, 0, 0]}, "material": {"texture": {"preset": "wool", "size": 256}}},
            {"extrude": {"polygon": [[-1.4, 0.6], [1.4, 0.6], [1.4, 0.8], [-1.4, 0.8]], "height": 0.5},
             "material": {"texture": {"preset": "umber_stone", "size": 256}}}
        ]
    }))
    .unwrap();
    let asset = velay_forge::model::build(&p, None).unwrap();
    assert!(velay_forge::model::uv_warnings(&asset).is_empty(), "{:?}", velay_forge::model::uv_warnings(&asset));
    shoot(&asset, "generators", &[("front", 15.0)], (560, 420), Some((Vec3::new(0.0, 0.8, 0.0), 1.4)));
}

/// The hero: a man of about thirty, red-earth skin, curly hair, short beard.
fn hero_figure() -> Asset {
    let p: velay_forge::humanoid::HumanoidParams = serde_json::from_value(json!({
        "name": "hero_figure", "height": 1.8, "sex": "male", "build": 0.55, "muscle": 0.65, "age": 30,
        "skin": "red_earth", "hair": {"style": "curly", "beard": "short"},
        "clothing": [{"kind": "loincloth", "color": [0.5, 0.38, 0.24], "texture": "linen"}],
        "detail": "high", "triangle_budget": 30000
    }))
    .unwrap();
    let t = std::time::Instant::now();
    let a = velay_forge::humanoid::build(&p, None).unwrap();
    eprintln!("hero_figure: {} triangles in {:?}", a.triangle_count(), t.elapsed());
    a
}

/// Mira: a young woman with long hair.
fn mira_figure() -> Asset {
    let p: velay_forge::humanoid::HumanoidParams = serde_json::from_value(json!({
        "name": "mira_figure", "height": 1.68, "sex": "female", "build": 0.45, "muscle": 0.4, "age": 24,
        "skin": [0.62, 0.36, 0.24], "hair": {"style": "long", "color": [0.16, 0.08, 0.04]},
        "clothing": [{"kind": "robe", "color": [0.78, 0.70, 0.56], "sleeves": 0.0, "hem": 0.22, "texture": "linen"}],
        "detail": "high", "triangle_budget": 30000
    }))
    .unwrap();
    velay_forge::humanoid::build(&p, None).unwrap()
}

/// Close-ups of the faces (front, three-quarter, profile) and full figures in their rest pose,
/// which is the idle stance the GLB's skeleton rests in.
#[test]
fn faces_render() {
    let only = std::env::var("VELAY_FACE").unwrap_or_default();
    for (name, a, h) in [("hero", hero_figure as fn() -> Asset, 1.8f32), ("mira", mira_figure, 1.68)] {
        if !only.is_empty() && only != name {
            continue;
        }
        let a = a();
        let s = h / 1.78;
        let rest = velay_forge::preview::rest(&a);
        for part in &a.parts {
            let (lo, hi) = part.mesh.bounds();
            eprintln!(
                "{name} part {} tris {} y {:.3}..{:.3} z {:.3}..{:.3}",
                part.name,
                part.mesh.triangle_count(),
                lo.y,
                hi.y,
                lo.z,
                hi.z
            );
        }
        let head = rest_head(&rest, s);
        shoot(
            &rest,
            &format!("{name}_face"),
            &[("front", 8.0), ("three_quarter", 38.0), ("side", 85.0)],
            (440, 440),
            Some((head, 0.13 * s)),
        );
        shoot(
            &rest,
            &format!("{name}_bust"),
            &[("three_quarter", 30.0)],
            (440, 560),
            Some((head - Vec3::Y * 0.16 * s, 0.32 * s)),
        );
        shoot(
            &rest,
            &format!("{name}_figure"),
            &[("front", 10.0), ("three_quarter", 40.0)],
            (420, 560),
            Some((Vec3::new(0.0, 0.9 * s, 0.0), 0.98 * s)),
        );
    }
}

/// The face's blend shapes side by side: neutral, blink, smile, wonder, sorrow, speak_a, speak_o.
#[test]
fn expressions_render() {
    let only = std::env::var("VELAY_FACE").unwrap_or_default();
    for (name, a, h) in [("hero", hero_figure as fn() -> Asset, 1.8f32), ("mira", mira_figure, 1.68)] {
        if !only.is_empty() && only != name {
            continue;
        }
        let a = a();
        let s = h / 1.78;
        let mut tiles = vec![];
        for shape in ["neutral", "blink", "smile", "wonder", "sorrow", "speak_a", "speak_o"] {
            let m = velay_forge::preview::with_morphs(&a, &[(shape, 1.0)]);
            let rest = velay_forge::preview::rest(&m);
            let head = rest_head(&rest, s);
            let shots = shoot(
                &rest,
                &format!("{name}_expr_{shape}"),
                &[("f", 12.0)],
                (260, 300),
                Some((head - Vec3::Y * 0.035 * s, 0.11 * s)),
            );
            match shots.first() {
                Some(p) => tiles.push(image::open(p).unwrap().to_rgba8()),
                None => return,
            }
        }
        let (w, hh) = (tiles[0].width(), tiles[0].height());
        let mut out = image::RgbaImage::new(w * tiles.len() as u32, hh);
        for (i, t) in tiles.iter().enumerate() {
            image::imageops::overlay(&mut out, t, (i as u32 * w) as i64, 0);
        }
        let path = std::env::temp_dir().join(format!("velay_forge_{name}_expressions{}.png", tag()));
        out.save(&path).unwrap();
        eprintln!("wrote {}", path.display());
    }
}

/// Blend shapes on the GPU: the hero's rigged GLB drawn with `MorphWeights` (smile, wonder) must
/// differ from the neutral face and match the CPU reference (`preview::with_morphs`, skinned to
/// the rest pose on the CPU and drawn as static geometry).
#[test]
fn gpu_expressions_match_cpu_reference() {
    let gpu = match Gpu::headless() {
        Ok(g) => g,
        Err(e) => return eprintln!("skipping: {e}"),
    };
    let a = hero_figure();
    let s = 1.8 / 1.78;
    let rest = velay_forge::preview::rest(&a);
    let lift = -rest.merged_mesh().bounds().0.y;
    let head = rest_head(&rest, s) + Vec3::Y * lift;
    let center = head - Vec3::Y * 0.035 * s;
    let dir = Vec3::new(12f32.to_radians().sin(), 0.18, -12f32.to_radians().cos()).normalize();
    let view = View::look_at(center + dir * 0.11 * s * 2.6, center, 40.0);
    let size = (320, 360);
    let mut r = Renderer::new(&gpu);
    let (mut world, e) = stage_with(&mut r, &gpu, &a, "hero_gpu_morph", lift, true);
    let diff = |x: &image::RgbaImage, y: &image::RgbaImage| {
        let total: u64 =
            x.as_raw().iter().zip(y.as_raw()).map(|(p, q)| (*p as i32 - *q as i32).unsigned_abs() as u64).sum();
        total as f64 / x.as_raw().len() as f64
    };
    let mut neutral = None;
    for shape in ["neutral", "smile", "wonder"] {
        let weights: Vec<f32> = a.morph_targets.iter().map(|n| if n == shape { 1.0 } else { 0.0 }).collect();
        world.insert(e, velay_core::MorphWeights { weights, names: a.morph_targets.clone(), base: vec![] });
        let gpu_img = r.capture(&gpu, &world, &view, size.0, size.1).unwrap();
        assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
        let path = std::env::temp_dir().join(format!("velay_forge_hero_gpu_{shape}{}.png", tag()));
        gpu_img.save(&path).unwrap();
        eprintln!("wrote {}", path.display());

        let reference = velay_forge::preview::rest(&velay_forge::preview::with_morphs(&a, &[(shape, 1.0)]));
        let mut rr = Renderer::new(&gpu);
        let (rw, _) = stage_with(&mut rr, &gpu, &reference, &format!("hero_cpu_morph_{shape}"), lift, false);
        let cpu_img = rr.capture(&gpu, &rw, &view, size.0, size.1).unwrap();
        let path = std::env::temp_dir().join(format!("velay_forge_hero_cpu_{shape}{}.png", tag()));
        cpu_img.save(&path).unwrap();

        let vs_cpu = diff(&gpu_img, &cpu_img);
        match &neutral {
            None => neutral = Some(gpu_img),
            Some(n) => {
                let vs_neutral = diff(&gpu_img, n);
                eprintln!("{shape}: mean |gpu - neutral| {vs_neutral:.2}, |gpu - cpu reference| {vs_cpu:.2}");
                assert!(vs_neutral > 1.0, "{shape} looks like the neutral face ({vs_neutral:.2})");
                assert!(vs_cpu < vs_neutral * 0.5, "{shape}: GPU morph strays from the CPU reference");
            }
        }
    }
}

/// Cross-sections of the sculpted head (no GPU needed): sagittal slices at several X (left)
/// and horizontal slices at the brow, eyes, cheeks and mouth (right), each a different shade,
/// on a 1 cm grid. The quickest way to judge a profile.
#[test]
fn head_sections() {
    for (name, sex) in [("male", 0.0f32), ("female", 1.0)] {
        let p: velay_forge::humanoid::HumanoidParams =
            serde_json::from_value(json!({"name": "s", "sex": sex})).unwrap();
        let r = velay_forge::humanoid::Rig::new(&p);
        let h = velay_forge::face::Head::new(&r);
        let c = velay_forge::sdf::Compiled::new(&velay_forge::face::head_node(&h), Default::default()).unwrap();
        let px = 2.5e-4; // meters per pixel
        let (w, hh) = (1000u32, 1000u32);
        let mut img = image::RgbImage::from_pixel(w * 2, hh, image::Rgb([235, 228, 215]));
        let colors = [[60u8, 40, 30], [150, 70, 40], [200, 130, 60], [90, 130, 160], [120, 160, 90]];
        for py in 0..hh {
            for pxl in 0..w {
                let a = (pxl as f32 - w as f32 * 0.5) * px;
                let b = (hh as f32 * 0.5 - py as f32) * px;
                // Left: profile (z across, y up) at x = 0, 1.5, 3, 4.5, 6 cm; the figure faces left.
                for (i, x) in [0.0, 0.015, 0.03, 0.045, 0.06].iter().enumerate().rev() {
                    let q = h.c + Vec3::new(*x, b - 0.02, a);
                    if c.sdf.dist(q) < 0.0 {
                        img.put_pixel(pxl, py, image::Rgb(colors[i]));
                    }
                }
                // Right: from above (x across, z down) at y = brow, eyes, cheekbone, mouth, chin.
                for (i, y) in [-0.012, -0.03, -0.055, -0.1, -0.13].iter().enumerate() {
                    let q = h.c + Vec3::new(a, *y, -b);
                    if c.sdf.dist(q) < 0.0 {
                        img.put_pixel(w + pxl, py, image::Rgb(colors[i]));
                    }
                }
                if (a / 0.01).fract().abs() < 0.003 || (b / 0.01).fract().abs() < 0.003 {
                    for x in [pxl, w + pxl] {
                        let o = img.get_pixel(x, py).0;
                        img.put_pixel(
                            x,
                            py,
                            image::Rgb([o[0].saturating_sub(40), o[1].saturating_sub(40), o[2].saturating_sub(40)]),
                        );
                    }
                }
            }
        }
        let path = std::env::temp_dir().join(format!("velay_forge_head_sections_{name}{}.png", tag()));
        img.save(&path).unwrap();
        eprintln!("wrote {}", path.display());
    }
}

/// Where to aim a face close-up: just below the head bone's rest position plus the cranium
/// offset (the face's centre, around the cheekbones).
fn rest_head(a: &Asset, s: f32) -> Vec3 {
    let skel = a.skeleton.as_ref().unwrap();
    let i = skel.bones.iter().position(|b| b.name == "head").unwrap();
    let heads = velay_forge::glb::rest_heads(skel);
    heads[i] + Vec3::new(0.0, 0.05 * s, -0.04 * s)
}

fn hero() -> Asset {
    let p: velay_forge::humanoid::HumanoidParams = serde_json::from_value(json!({
        "name": "hero",
        "height": 1.8,
        "build": 0.55,
        "muscle": 0.6,
        "skin": "red_earth",
        "hair": {"style": "curly", "beard": "short"},
        "clothing": [{"kind": "loincloth"}],
        "detail": "medium",
        "textures": false
    }))
    .unwrap();
    let t = std::time::Instant::now();
    let a = velay_forge::humanoid::build(&p, None).unwrap();
    eprintln!("hero: {} triangles in {:?}", a.triangle_count(), t.elapsed());
    a
}

#[test]
fn humanoid_renders() {
    let a = hero();
    let views = [("front", 0.0), ("three_quarter", 35.0), ("side", 90.0)];
    let body = Some((Vec3::new(0.0, 0.92, 0.0), 0.98));
    shoot(&a, "hero_rest", &views, (420, 560), body);
    let idle = velay_forge::preview::posed(&a, "idle", 0.5).unwrap();
    shoot(&idle, "hero_idle", &views, (420, 560), body);
    shoot(&a, "hero_face", &[("front", 15.0), ("side", 70.0)], (400, 400), Some((Vec3::new(0.0, 1.69, 0.0), 0.15)));
}

#[test]
fn robed_and_female_figures_render() {
    let elder: velay_forge::humanoid::HumanoidParams = serde_json::from_value(json!({
        "name": "elder", "height": 1.76, "age": 60, "skin": "olive", "build": 0.45,
        "hair": {"style": "long", "beard": "full"},
        "clothing": [{"kind": "robe", "color": [0.62, 0.55, 0.43]}, {"kind": "cloak", "color": [0.22, 0.1, 0.05]}],
        "textures": false
    }))
    .unwrap();
    let mira: velay_forge::humanoid::HumanoidParams = serde_json::from_value(json!({
        "name": "mira", "height": 1.68, "sex": "female", "build": 0.4, "skin": "red_earth",
        "hair": {"style": "long", "color": [0.06, 0.035, 0.02]},
        "clothing": [{"kind": "tunic", "color": [0.5, 0.42, 0.3], "hem": 0.28, "sleeves": 0.2}],
        "textures": false
    }))
    .unwrap();
    let views = [("front", 0.0), ("three_quarter", 35.0), ("side", 90.0)];
    for p in [elder, mira] {
        let a = velay_forge::humanoid::build(&p, None).unwrap();
        let idle = velay_forge::preview::posed(&a, "idle", 0.5).unwrap();
        shoot(&idle, &format!("{}_idle", p.name), &views, (420, 560), Some((Vec3::new(0.0, 0.9, 0.0), 0.96)));
    }
}

/// Renders clip frames side by side into one contact sheet.
fn sheet(asset: &Asset, clip: &str, times: &[f32], yaw: f32, key: &str) {
    let mut tiles = vec![];
    for (i, t) in times.iter().enumerate() {
        let posed = velay_forge::preview::posed(asset, clip, *t).unwrap();
        let shots =
            shoot(&posed, &format!("{key}_{i}"), &[("f", yaw)], (220, 330), Some((Vec3::new(0.0, 0.9, 0.0), 1.0)));
        match shots.first() {
            Some(p) => tiles.push(image::open(p).unwrap().to_rgba8()),
            None => return,
        }
    }
    let (w, h) = (tiles[0].width(), tiles[0].height());
    let mut out = image::RgbaImage::new(w * tiles.len() as u32, h);
    for (i, t) in tiles.iter().enumerate() {
        image::imageops::overlay(&mut out, t, (i as u32 * w) as i64, 0);
    }
    let path = std::env::temp_dir().join(format!("velay_forge_{key}_sheet{}.png", tag()));
    out.save(&path).unwrap();
    eprintln!("wrote {}", path.display());
}

#[test]
fn walk_and_gestures_render() {
    let a = hero();
    let walk = a.clips.iter().find(|c| c.name == "walk").unwrap().duration;
    let times: Vec<f32> = (0..6).map(|i| walk * i as f32 / 6.0).collect();
    sheet(&a, "walk", &times, 90.0, "hero_walk");
    let run = a.clips.iter().find(|c| c.name == "run").unwrap().duration;
    let times: Vec<f32> = (0..6).map(|i| run * i as f32 / 6.0).collect();
    sheet(&a, "run", &times, 90.0, "hero_run");
    for (clip, t) in [("point", 1.2), ("kneel", 2.0), ("raise_arms", 2.5), ("turn_left", 0.6)] {
        sheet(&a, clip, &[t], 35.0, &format!("hero_{clip}"));
    }
    // Waking (lying → sitting up → one knee → standing), lying down, sitting, looking, talking.
    sheet(&a, "wake_up", &[0.0, 1.2, 2.0, 3.0, 3.8, 4.6, 5.2], 60.0, "hero_wake_up");
    sheet(&a, "lie_down", &[0.0, 1.3, 2.8, 4.4], 60.0, "hero_lie_down");
    sheet(&a, "sit", &[0.0, 1.1, 3.0], 45.0, "hero_sit");
    sheet(&a, "look_around", &[0.0, 1.5, 3.4, 6.0], 15.0, "hero_look_around");
    sheet(&a, "talk", &[0.0, 1.0, 2.0, 3.0], 25.0, "hero_talk");
}

/// Step 3's check: a column meshed at 3 cm voxels carries sharp 1 cm cracks
/// under a raking light, all from the baked maps, and baking twice gives the same bytes.
#[test]
fn baked_cracks_show_under_a_raking_light() {
    let column = |detail: bool| {
        let shaft = json!({"type": "cylinder", "radius": 0.22, "height": 2.0});
        let sdf = if detail {
            json!({"type": "detail", "pattern": "cells", "amplitude": 0.008, "frequency": 5, "width": 0.07, "child": shaft})
        } else {
            shaft
        };
        let p: velay_forge::model::ModelParams = serde_json::from_value(json!({
            "name": "column", "voxel_size": 0.03, "bake": true,
            "parts": [{"sdf": sdf, "material": {"color": [0.55, 0.5, 0.43], "roughness": 0.85}}]
        }))
        .unwrap();
        velay_forge::model::build(&p, None).unwrap()
    };
    let cracked = column(true);
    let bytes = velay_forge::glb::write_glb(&cracked).unwrap();
    assert_eq!(bytes, velay_forge::glb::write_glb(&column(true)).unwrap(), "the bake must be deterministic");
    let plain = column(false);
    // Same coarse mesh budget: the cracks cost no triangles.
    let (tc, tp) = (cracked.triangle_count() as f32, plain.triangle_count() as f32);
    assert!((tc / tp - 1.0).abs() < 0.03, "{tc} vs {tp} triangles");

    let Ok(gpu) = Gpu::headless() else { return };
    let spread = |asset: &Asset, key: &str| {
        let mut r = Renderer::new(&gpu);
        let (mut w, _) = stage_with(&mut r, &gpu, asset, key, 1.0, false);
        // Rake: the sun skims the shaft from the side.
        let lights: Vec<(EntityId, Light)> = w.view::<Light>().iter().map(|(e, l)| (e, l.clone())).collect();
        for (e, l) in lights {
            if l.cast_shadows {
                w.insert(
                    e,
                    Transform::default().with_rotation(Quat::from_euler(
                        glam::EulerRot::YXZ,
                        75f32.to_radians(),
                        -10f32.to_radians(),
                        0.0,
                    )),
                );
            }
        }
        let view = View::look_at(Vec3::new(0.0, 1.0, -1.4), Vec3::new(0.0, 1.0, 0.0), 35.0);
        let img = r.capture(&gpu, &w, &view, 400, 500).unwrap();
        let path = std::env::temp_dir().join(format!("velay_forge_{key}{}.png", tag()));
        img.save(&path).unwrap();
        eprintln!("wrote {}", path.display());
        // Sharp brightness steps between neighbouring pixels across the shaft (lit and shaded
        // sides alike: a crack's walls catch or lose the raking light).
        let lum = |x: u32, y: u32| {
            let p = img.get_pixel(x, y);
            0.3 * p[0] as f32 + 0.59 * p[1] as f32 + 0.11 * p[2] as f32
        };
        let mut edges = 0;
        for y in 100..400 {
            for x in 95..300 {
                if (lum(x + 1, y) - lum(x, y)).abs() > 10.0 || (lum(x, y + 1) - lum(x, y)).abs() > 10.0 {
                    edges += 1;
                }
            }
        }
        edges
    };
    let (with, without) = (spread(&cracked, "baked_cracks"), spread(&plain, "baked_plain"));
    eprintln!("sharp edges: {with} with cracks, {without} without");
    assert!(with > without * 4 + 150, "cracks should read as sharp edges: {with} vs {without}");
}

/// The golden lookdev scene: every material preset on a sphere
/// and a short column under a fixed studio rig, compared with `tests/golden/lookdev.png`. A
/// missing golden is written (look at it, then commit it); delete it to accept a deliberate
/// change. Skips without a GPU.
#[test]
fn golden_lookdev_matches() {
    let Ok(gpu) = Gpu::headless() else { return };
    let dir = std::env::temp_dir().join("velay_forge_lookdev_golden");
    std::fs::create_dir_all(&dir).unwrap();
    let mut w = World::new();
    let env = w.spawn();
    w.insert(
        env,
        Environment {
            sky_zenith: [0.3, 0.32, 0.36],
            sky_horizon: [0.4, 0.39, 0.38],
            ground: [0.18, 0.17, 0.16],
            ambient_intensity: 0.55,
            painterly: 0.0,
            bloom: 0.0,
            vignette: 0.0,
            ..Default::default()
        },
    );
    let key = w.spawn();
    w.insert(key, Light { color: [1.0, 0.9, 0.78], intensity: 3.0, ..Default::default() });
    w.insert(
        key,
        Transform::default().with_rotation(Quat::from_euler(
            glam::EulerRot::YXZ,
            (-35f32).to_radians(),
            (-40f32).to_radians(),
            0.0,
        )),
    );
    for (pos, color, lux) in
        [(Vec3::new(6.0, 2.0, 5.0), [0.62, 0.72, 0.95], 0.45), (Vec3::new(-2.0, 4.0, -6.0), [1.0, 0.95, 0.88], 1.6)]
    {
        let l = w.spawn();
        let d = pos.length();
        w.insert(
            l,
            Light {
                kind: LightKind::Point,
                color,
                intensity: lux * (d * d + 1.0),
                range: d * 4.0,
                cast_shadows: false,
                ..Default::default()
            },
        );
        w.insert(l, Transform::from_xyz(pos.x, pos.y, pos.z));
    }
    let ground = w.spawn();
    w.insert(ground, MeshRenderer::new(Primitive::Plane { size: [20.0, 20.0] }, Material::color(0.16, 0.15, 0.14)));
    for (k, preset) in velay_forge::layers::PRESETS.iter().enumerate() {
        let x = (k as f32 - 2.5) * 0.9;
        for (shape, z, sdf) in [
            (
                "sphere",
                0.5,
                json!({"type": "transform", "translate": [0, 0.3, 0], "child": {"type": "sphere", "radius": 0.3}}),
            ),
            (
                "column",
                -0.5,
                json!({"type": "transform", "translate": [0, 0.45, 0], "child": {"type": "round_box", "size": [0.4, 0.9, 0.4], "radius": 0.06}}),
            ),
        ] {
            let p: velay_forge::model::ModelParams = serde_json::from_value(json!({
                "name": format!("{preset}_{shape}"), "voxel_size": 0.03, "bake": {"texel_density": 128},
                "sdf": {"type": "detail", "pattern": "fbm", "amplitude": 0.004, "frequency": 10, "child": sdf},
                "material": {"preset": preset}
            }))
            .unwrap();
            let asset = velay_forge::model::build(&p, None).unwrap();
            let file = format!("{preset}_{shape}.glb");
            std::fs::write(dir.join(&file), velay_forge::glb::write_glb(&asset).unwrap()).unwrap();
            let e = w.spawn();
            w.insert(e, Transform::from_xyz(x, 0.0, z));
            w.insert(e, MeshRenderer { mesh: MeshSource::Asset { asset: file }, ..Default::default() });
        }
    }
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let view = View::look_at(Vec3::new(0.0, 2.2, 4.6), Vec3::new(0.0, 0.4, 0.0), 40.0);
    let img = r.capture(&gpu, &w, &view, 960, 480).unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    let out = std::env::temp_dir().join(format!("velay_forge_lookdev{}.png", tag()));
    img.save(&out).unwrap();
    eprintln!("wrote {}", out.display());

    let golden = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/lookdev.png");
    if !golden.exists() {
        std::fs::create_dir_all(golden.parent().unwrap()).unwrap();
        img.save(&golden).unwrap();
        eprintln!("no golden yet: wrote {} (look at it, then commit it)", golden.display());
        return;
    }
    let want = image::open(&golden).unwrap().to_rgba8();
    assert_eq!(want.dimensions(), img.dimensions());
    let diff: f64 = want
        .pixels()
        .zip(img.pixels())
        .map(|(a, b)| (0..3).map(|c| (a[c] as f64 - b[c] as f64).abs()).sum::<f64>())
        .sum::<f64>()
        / (want.width() * want.height() * 3) as f64
        / 255.0;
    assert!(
        diff < 0.02,
        "lookdev differs from the golden by {:.2}% (see {}); delete the golden to accept a deliberate change",
        diff * 100.0,
        out.display()
    );
}
