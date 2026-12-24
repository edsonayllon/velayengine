//! Finer materials (`Material::surface`): lacquer, cloth, brushed metal, films, leaves, weather,
//! wear and relief.

mod common;

use common::*;
use glam::Vec3;
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
use velay_core::World;
use velay_render::{Gpu, Renderer, View};

const SIZE: (u32, u32) = (240, 240);

/// One shape on a grey floor under a clear sky, the sun over the camera's left shoulder.
fn stage(mesh: Value, material: Value) -> World {
    lit_from(mesh, material, [-45.0, -35.0, 0.0])
}

fn lit_from(mesh: Value, material: Value, sun: [f32; 3]) -> World {
    world_of(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0.0, "fog_density": 0.0}}},
        {"op": "spawn", "name": "sun", "components": {"Transform": {"rotation": sun}, "Light": {"intensity": 3.0}}},
        {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": {"base_color": [0.3, 0.3, 0.3, 1], "roughness": 0.9}}}},
        {"op": "spawn", "name": "thing", "components": {"Transform": {"translation": [0, 0.8, 0]}, "MeshRenderer": {"mesh": mesh, "material": material}}},
    ]))
}

fn ball() -> Value {
    json!({"shape": "sphere", "radius": 0.8})
}

fn shot(r: &mut Renderer, gpu: &Gpu, w: &World) -> RgbaImage {
    let v = View::look_at(Vec3::new(0.0, 1.5, 3.0), Vec3::new(0.0, 0.75, 0.0), 42.0);
    r.capture(gpu, w, &v, SIZE.0, SIZE.1).unwrap()
}

fn bright(img: &RgbaImage, area: [u32; 4]) -> f32 {
    mean(img, area).iter().sum::<f32>() / 3.0
}

/// How much neighbouring pixels differ, over a rectangle.
fn busy(img: &RgbaImage, [x0, y0, x1, y1]: [u32; 4]) -> f32 {
    let mut sum = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += (img.get_pixel(x, y)[1] as f32 - img.get_pixel(x + 1, y)[1] as f32).abs();
        }
    }
    sum / ((x1 - x0) * (y1 - y0)) as f32
}

fn moved(a: &RgbaImage, b: &RgbaImage) -> f32 {
    a.pixels().zip(b.pixels()).map(|(a, b)| (0..3).map(|k| a[k].abs_diff(b[k]) as f32).sum::<f32>()).sum::<f32>()
        / (a.width() * a.height() * 3) as f32
}

#[test]
fn an_empty_surface_is_the_plain_material() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut take = |m: Value| shot(&mut r, &gpu, &stage(ball(), m));
    let plain = take(json!({"base_color": [0.7, 0.3, 0.2, 1], "roughness": 0.6}));
    let same = take(json!({"base_color": [0.7, 0.3, 0.2, 1], "roughness": 0.6, "surface": {}}));
    assert!(moved(&plain, &same) < 1.0, "{}", moved(&plain, &same));
}

#[test]
fn coats_cloth_films_and_grain_each_shine_their_own_way() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut take = |m: Value| shot(&mut r, &gpu, &stage(ball(), m));
    let red = |surface: Value| json!({"base_color": [0.45, 0.02, 0.02, 1], "roughness": 0.7, "surface": surface});
    let steel = |surface: Value| json!({"base_color": [0.6, 0.6, 0.62, 1], "metallic": 1, "roughness": 0.45, "surface": surface});
    let dark = |surface: Value| json!({"base_color": [0.03, 0.03, 0.05, 1], "roughness": 0.25, "surface": surface});
    let shots = [
        take(red(json!({}))),
        take(red(json!({"coat": 1.0, "coat_roughness": 0.05}))),
        take(red(json!({"sheen": [0.9, 0.5, 0.5], "sheen_roughness": 0.4}))),
        take(steel(json!({}))),
        take(steel(json!({"anisotropy": 0.8}))),
        take(steel(json!({"anisotropy": 0.8, "grain_deg": 90}))),
        take(dark(json!({}))),
        take(dark(json!({"film": 1.0, "film_nm": 350}))),
        take(dark(json!({"film": 1.0, "film_nm": 600}))),
    ];
    sheet(&shots, 3).save(out_dir().join("surfaces_shine.png")).unwrap();
    let peak = |img: &RgbaImage| (0..900).map(|i| img.get_pixel(85 + i % 30, 70 + i / 30)[1]).max().unwrap();
    assert!(peak(&shots[1]) > peak(&shots[0]).saturating_add(60), "a sharp glint on the lacquer");
    // Cloth glows at its edge, not in its middle.
    let rim = [42, 100, 50, 125];
    let middle = [112, 130, 128, 146];
    let gain = |a: [u32; 4]| bright(&shots[2], a) - bright(&shots[0], a);
    assert!(gain(rim) > gain(middle) + 10.0, "{} {}", gain(rim), gain(middle));
    assert!(moved(&shots[4], &shots[5]) > 1.5, "the grain turns: {}", moved(&shots[4], &shots[5]));
    // A film has colour where the bare ball has none, and thickness changes which.
    let hue = |img: &RgbaImage| {
        let c = mean(img, [70, 60, 170, 180]);
        [c[0] - c[1], c[2] - c[1]]
    };
    let (a, b) = (hue(&shots[7]), hue(&shots[8]));
    assert!((a[0] - b[0]).abs() + (a[1] - b[1]).abs() > 8.0, "{a:?} {b:?}");
}

#[test]
fn a_leaf_glows_against_the_sun() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // A card facing the camera, with the sun behind it.
    let card = json!({"shape": "cube", "size": [1.4, 1.4, 0.01]});
    let leaf = |t: [f32; 3]| json!({"base_color": [0.05, 0.12, 0.03, 1], "roughness": 0.6, "surface": {"translucent": t, "wet": 0.0001}});
    let mut take = |t: [f32; 3], sun: [f32; 3]| shot(&mut r, &gpu, &lit_from(card.clone(), leaf(t), sun));
    let behind = [-30.0, 180.0, 0.0];
    let shut = take([0.0; 3], behind);
    let open = take([0.2, 0.5, 0.05], behind);
    let front = take([0.2, 0.5, 0.05], [-30.0, 0.0, 0.0]);
    sheet(&[shut.clone(), open.clone(), front], 3).save(out_dir().join("surfaces_leaf.png")).unwrap();
    let face = [90, 90, 150, 150];
    let (s, o) = (mean(&shut, face), mean(&open, face));
    assert!(o[1] > s[1] + 40.0 && o[1] > o[2] + 40.0, "{s:?} {o:?}");
}

#[test]
fn weather_and_wear_settle_where_they_should() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("surfaces_weather");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("crate.glb"), rounded_box_glb(0.6, 0.05)).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let mut take = |mesh: Value, surface: Value| {
        let m = json!({"base_color": [0.25, 0.32, 0.2, 1], "roughness": 0.7, "surface": surface});
        shot(&mut r, &gpu, &stage(mesh, m))
    };
    let slab = json!({"shape": "cube", "size": [9, 0.3, 9]});
    let bin = json!({"asset": "crate.glb"});
    let shots = [
        take(ball(), json!({"wet": 1.0})),
        take(ball(), json!({"cover": {"amount": 0.35}})),
        take(ball(), json!({"cover": {"amount": 0.9}})),
        take(
            ball(),
            json!({"cover": {"amount": 0.8, "color": [0.06, 0.11, 0.02], "roughness": 0.95, "slope": 0.6, "breadth": 0.4}}),
        ),
        take(slab.clone(), json!({"puddles": 0.4})),
        take(slab.clone(), json!({"puddles": 0.8})),
        take(bin.clone(), json!({"wear": {"amount": 0.35}})),
        take(bin.clone(), json!({"wear": {"amount": 0.9}, "grime": 0.6})),
        take(bin, json!({})),
        take(ball(), json!({})),
    ];
    sheet(&shots, 3).save(out_dir().join("surfaces_weather.png")).unwrap();
    let (top, side, bare) = ([105, 48, 135, 60], [105, 175, 135, 190], &shots[9]);
    assert!(bright(&shots[2], top) > bright(bare, top) + 40.0, "snow on the top");
    assert!((bright(&shots[2], side) - bright(bare, side)).abs() < 12.0, "and none underneath");
    let some = [80, 45, 160, 90];
    assert!(bright(&shots[1], some) < bright(&shots[2], some) - 5.0, "more of it lies wider");
    let low = [150, 130, 165, 150];
    assert!(bright(&shots[0], low) < bright(bare, low) - 3.0, "wet is darker");
    assert!(moved(&shots[4], &shots[5]) > 1.0, "puddles grow");
    // The flat front of the crate keeps its paint; its front top edge doesn't.
    let (flat, edge) = ([100, 120, 140, 150], [80, 57, 160, 62]);
    let change = |a: [u32; 4]| bright(&shots[7], a) - bright(&shots[8], a);
    assert!(change(edge) > 15.0, "worn: {}", change(edge));
    let little = (bright(&shots[6], flat) - bright(&shots[8], flat)).abs();
    assert!(little < 3.0, "the flats keep their paint: {little}");
}

#[test]
fn maps_can_be_laid_from_three_sides_untiled_and_given_depth() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("surfaces_project");
    std::fs::create_dir_all(&dir).unwrap();
    // Bricks: a colour map, and how high they stand from the mortar.
    let brick = |x: u32, y: u32| {
        let row = y / 32;
        let u = (x + (row % 2) * 32) % 64;
        let edge = u.min(63 - u).min(y % 32).min(31 - y % 32);
        (edge as f32 / 5.0).min(1.0)
    };
    RgbaImage::from_fn(128, 128, |x, y| {
        let k = brick(x, y);
        let id = ((x + (y / 32 % 2) * 32) / 64 + y / 32 * 3) % 4;
        let c = [150.0 + 18.0 * id as f32, 75.0 + 8.0 * id as f32, 55.0];
        Rgba(
            [0, 1, 2]
                .map(|i| (110.0 + (c[i] - 110.0) * k) as u8)
                .into_iter()
                .chain([255])
                .collect::<Vec<_>>()
                .try_into()
                .unwrap(),
        )
    })
    .save(dir.join("brick.png"))
    .unwrap();
    RgbaImage::from_fn(128, 128, |x, y| {
        let h = (brick(x, y) * 255.0) as u8;
        Rgba([h, h, h, 255])
    })
    .save(dir.join("brick_height.png"))
    .unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let mut take = |mesh: Value, surface: Value| {
        let m = json!({"base_color": [1, 1, 1, 1], "roughness": 0.8, "texture": "brick.png", "surface": surface});
        shot(&mut r, &gpu, &stage(mesh, m))
    };
    let block = json!({"shape": "cube", "size": [1.5, 1.5, 1.5]});
    let relief = |bump: f32, depth: f32| json!({"map": "brick_height.png", "bump": bump, "depth": depth});
    let shots = [
        take(block.clone(), json!({})),
        take(block.clone(), json!({"relief": relief(1.0, 0.0)})),
        take(block.clone(), json!({"relief": relief(1.0, 0.06)})),
        take(ball(), json!({"triplanar": 1.0})),
        take(ball(), json!({"triplanar": 1.0, "relief": relief(1.0, 0.0)})),
        take(block, json!({"untile": true})),
    ];
    sheet(&shots, 3).save(out_dir().join("surfaces_maps.png")).unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    let face = [80, 100, 160, 180];
    assert!(
        busy(&shots[1], face) > busy(&shots[0], face) * 1.05,
        "{} {}",
        busy(&shots[1], face),
        busy(&shots[0], face)
    );
    assert!(moved(&shots[1], &shots[2]) > 0.8, "depth shifts the bricks: {}", moved(&shots[1], &shots[2]));
    assert!(busy(&shots[3], face) > 0.5, "the ball has bricks on it");
    assert!(moved(&shots[0], &shots[5]) > 1.0);
    // A height map that isn't there is named.
    shot(&mut r, &gpu, &stage(ball(), json!({"surface": {"relief": {"map": "gone.png"}}})));
    assert!(r.asset_errors().join("\n").contains("gone.png"));
}

/// A cube's side faces, whose texture runs along other axes than the front's, sink as the front does.
#[test]
fn relief_and_grain_run_the_same_way_on_every_side_of_a_cube() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("sides_project");
    std::fs::create_dir_all(&dir).unwrap();
    RgbaImage::from_fn(64, 64, |x, y| {
        let h = if (x / 16 + y / 8) % 2 == 0 { 255 } else { 60 };
        Rgba([h, h / 2, 90, 255])
    })
    .save(dir.join("tiles.png"))
    .unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let mut take = |turn: f32, surface: Value| {
        // Light alike from every side, so only the texture tells the faces apart.
        let w = world_of(json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0.0, "fog_density": 0.0, "sky_zenith": [1, 1, 1], "sky_horizon": [1, 1, 1], "ground": [1, 1, 1]}}},
            {"op": "spawn", "name": "thing", "components": {"Transform": {"translation": [0, 0.75, 0], "rotation": [0, turn, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [1.5, 1.5, 1.5]}, "material": {"base_color": [1, 1, 1, 1], "roughness": 0.8, "texture": "tiles.png", "surface": surface}}}},
        ]));
        shot(&mut r, &gpu, &w)
    };
    let deep = json!({"relief": {"map": "tiles.png", "bump": 0.0, "depth": 0.08}});
    let (flat, front) = (take(0.0, json!({})), take(0.0, deep.clone()));
    let sides = [90.0, 180.0, 270.0].map(|turn| (take(turn, json!({})), take(turn, deep.clone())));
    sheet(&[flat.clone(), front.clone(), sides[0].0.clone(), sides[0].1.clone()], 2)
        .save(out_dir().join("surfaces_sides.png"))
        .unwrap();
    let depth = moved(&flat, &front);
    assert!(depth > 1.0, "{depth}");
    for (flat_side, side) in &sides {
        assert!(moved(&flat, flat_side) < 0.2, "the faces are alike flat: {}", moved(&flat, flat_side));
        assert!(moved(&front, side) < depth * 0.1, "and deep: {} of {depth}", moved(&front, side));
    }
}

/// Eyes look where their ball is turned, and their pupils open.
#[test]
fn a_ball_can_be_an_eye() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut take = |eye: Value, turn: [f32; 3]| {
        let mut w =
            stage(ball(), json!({"base_color": [0.8, 0.77, 0.74, 1], "roughness": 0.3, "surface": {"eye": eye}}));
        let e = w.find("thing").unwrap();
        let mut t = w.get::<velay_core::Transform>(e).unwrap();
        t.rotation = glam::Quat::from_euler(glam::EulerRot::YXZ, turn[1].to_radians(), turn[0].to_radians(), 0.0);
        w.insert(e, t);
        shot(&mut r, &gpu, &w)
    };
    let shots = [
        take(json!({}), [-14.0, 0.0, 0.0]),
        take(json!({"pupil": 0.8, "color": [0.25, 0.12, 0.04]}), [-14.0, 0.0, 0.0]),
        take(json!({"red": 1.0, "color": [0.1, 0.25, 0.08]}), [-14.0, 40.0, 0.0]),
        take(json!({"slit": 1.0, "iris": 0.8, "color": [0.4, 0.35, 0.05]}), [-14.0, -15.0, 0.0]),
    ];
    for (i, img) in shots.iter().enumerate() {
        img.save(out_dir().join(format!("eye_{i}.png"))).unwrap();
    }
    // The middle of the picture is the pupil, the iris lies about it, and the white beyond.
    let mid = [112, 112, 128, 128];
    assert!(bright(&shots[0], mid) < 60.0, "{}", bright(&shots[0], mid));
    assert!(bright(&shots[0], [40, 100, 60, 130]) > 90.0);
    let ring = [92, 112, 98, 128];
    assert!(bright(&shots[1], ring) < bright(&shots[0], ring) * 0.8, "a wide pupil covers more of the iris");
    assert!(bright(&shots[2], mid) > bright(&shots[0], mid) + 20.0, "turned, its white is in the middle");
}

/// Snow fills the hollows of cobbles before it covers their tops, and comes to the same in the end.
#[test]
fn what_lies_on_a_surface_goes_by_its_height_map() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_hollows_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Round stones, white high, on black joints.
    RgbaImage::from_fn(64, 64, |x, y| {
        let d = ((x as f32 - 31.5).powi(2) + (y as f32 - 31.5).powi(2)).sqrt() / 32.0;
        let v = ((1.0 - d.powi(4)).clamp(0.0, 1.0) * 255.0) as u8;
        Rgba([v, v, v, 255])
    })
    .save(dir.join("stones.png"))
    .unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let mut take = |amount: f32, hollows: f32| {
        let m = json!({"base_color": [0.12, 0.1, 0.09, 1], "roughness": 0.9, "surface": {
            "relief": {"map": "stones.png", "tiles": 4}, "cover": {"amount": amount, "breadth": 4, "hollows": hollows}}});
        shot(&mut r, &gpu, &stage(json!({"shape": "cube", "size": [2, 0.4, 2]}), m))
    };
    let [even, low, high, all, all_low] =
        [take(0.5, 0.0), take(0.5, 1.0), take(0.5, -1.0), take(1.0, 0.0), take(1.0, 1.0)];
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    for (n, i) in [("even", &even), ("low", &low), ("high", &high)] {
        i.save(out_dir().join(format!("hollows_{n}.png"))).unwrap();
    }
    std::fs::remove_dir_all(&dir).ok();
    let top = [70, 85, 170, 125];
    assert!(busy(&low, top) > busy(&even, top) * 1.5, "{} {}", busy(&low, top), busy(&even, top));
    assert!(busy(&high, top) > busy(&even, top) * 1.5);
    assert!(moved(&all, &all_low) < 0.5, "all of it is covered whichever way");
}

/// A slab lying flat, its left half open and its right half in hollows by its occlusion map.
fn hollowed_slab(path: &std::path::Path, rough: u8, metal: u8) {
    let mut g = Glb::default();
    let p = g.f32s(&[-1.5, 0.0, -1.5, 1.5, 0.0, -1.5, 1.5, 0.0, 1.5, -1.5, 0.0, 1.5], "VEC3", 3, true);
    let n = g.f32s(&[0.0, 1.0, 0.0].repeat(4), "VEC3", 3, false);
    let uv = g.f32s(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], "VEC2", 2, false);
    let i = g.u32s(&[0, 2, 1, 0, 3, 2]);
    // Occlusion is the red channel, roughness the green, metal the blue.
    let img = RgbaImage::from_fn(16, 16, |x, _| Rgba([if x < 8 { 255 } else { 150 }, rough, metal, 255]));
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let view = g.image_view(&png);
    let glb = g.finish(json!({
        "images": [{"bufferView": view, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [{"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}}, "occlusionTexture": {"index": 0}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": p, "NORMAL": n, "TEXCOORD_0": uv}, "indices": i, "material": 0}]}],
        "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0,
    }));
    std::fs::write(path, glb).unwrap();
}

/// A low sun leaves the hollows of the occlusion map dark, and one overhead reaches them.
#[test]
fn fine_hollows_keep_a_low_sun_out() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_micro_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    hollowed_slab(&dir.join("slab.glb"), 255, 0);
    hollowed_slab(&dir.join("mirror.glb"), 40, 255);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    // How dark the hollow half is beside the open one.
    let mut ratio = |sun: f32, micro: f32| {
        let m = json!({"surface": {"micro_shadow": micro}});
        let img = shot(&mut r, &gpu, &lit_from(json!({"asset": "slab.glb"}), m, [sun, 0.0, 0.0]));
        assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
        bright(&img, [150, 110, 180, 130]) / bright(&img, [60, 110, 90, 130])
    };
    let (low, low_plain) = (ratio(-20.0, 1.0), ratio(-20.0, 0.0));
    let (high, high_plain) = (ratio(-88.0, 1.0), ratio(-88.0, 0.0));
    // A polished one, with the sun gone and only the sky to mirror: seen from the side its hollows are darker
    // still, and looked straight into they give more of it back.
    let at = Vec3::new(0.0, 0.8, 0.0);
    let mut mirrors = |eye: Vec3, micro: f32| {
        let m = json!({"surface": {"micro_shadow": micro}});
        let w = lit_from(json!({"asset": "mirror.glb"}), m, [40.0, 0.0, 0.0]);
        let img = r.capture(&gpu, &w, &View::look_at(at + eye, at, 30.0), 240, 240).unwrap();
        bright(&img, [135, 115, 150, 125]) / bright(&img, [90, 115, 105, 125])
    };
    let (side, above) = (Vec3::new(0.0, 0.9, 6.0), Vec3::new(0.0, 6.0, 0.6));
    let (glance, glance_plain) = (mirrors(side, 1.0), mirrors(side, 0.0));
    let (into, into_plain) = (mirrors(above, 1.0), mirrors(above, 0.0));
    std::fs::remove_dir_all(&dir).ok();
    assert!(glance < glance_plain - 0.05, "{glance} {glance_plain}");
    assert!(into > into_plain + 0.05, "{into} {into_plain}");
    assert!(low < low_plain - 0.12, "{low} {low_plain}");
    assert!(high_plain - high < (low_plain - low) * 0.7, "{high} {high_plain} against {low} {low_plain}");
}
