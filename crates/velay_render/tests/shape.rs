//! What a mesh brings beyond its triangles: colours at its vertices, and a shape taken from a height map.

mod common;

use common::*;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, TraceSettings, View, trace};

const SIZE: u32 = 160;

fn world(material: Value, more: Value) -> World {
    let mut thing = json!({"Transform": {}, "MeshRenderer": {"material": material}});
    thing.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    let ops = json!([
        {"op": "spawn", "components": {"Environment": {"bloom": 0, "ssao": 0, "vignette": 0, "ambient_color": [1, 1, 1], "ambient_sky_mix": 0}}},
        {"op": "spawn", "components": {"Light": {"intensity": 2}, "Transform": {"rotation": [-40, 40, 0]}}},
        {"op": "spawn", "name": "thing", "components": thing}
    ]);
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn front() -> View {
    View::look_at(glam::Vec3::new(0.0, 0.0, 4.0), glam::Vec3::ZERO, 40.0)
}

fn shot(r: &mut Renderer, gpu: &velay_render::Gpu, w: &World, view: &View, name: &str) -> image::RgbaImage {
    let img = r.capture(gpu, w, view, SIZE, SIZE).unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    img.save(out_dir().join(format!("shape_{name}.png"))).unwrap();
    img
}

/// A square of 2 m that faces +Z, red on its left and blue on its right.
const CORNERS: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0];
const COLORS: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];

fn square(colors: &[f32]) -> Value {
    let threes = |v: &[f32]| v.chunks(3).map(|c| c.to_vec()).collect::<Vec<_>>();
    json!({"positions": threes(&CORNERS), "normals": vec![[0, 0, 1]; 4], "colors": threes(colors), "indices": [0, 1, 2, 0, 2, 3], "version": 1})
}

fn colored_file(path: &std::path::Path) {
    let mut g = Glb::default();
    let p = g.f32s(&CORNERS, "VEC3", 3, true);
    let n = g.f32s(&[0.0, 0.0, 1.0].repeat(4), "VEC3", 3, false);
    let c = g.f32s(&COLORS, "VEC3", 3, false);
    let i = g.u32s(&[0, 1, 2, 0, 2, 3]);
    let glb = g.finish(json!({
        "meshes": [{"primitives": [{"attributes": {"POSITION": p, "NORMAL": n, "COLOR_0": c}, "indices": i}]}],
        "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0,
    }));
    std::fs::write(path, glb).unwrap();
}

#[test]
fn a_mesh_shows_the_colours_of_its_vertices() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_corners_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    colored_file(&dir.join("flag.glb"));
    // What soft bodies are made of has them too.
    let read = velay_assets::load_mesh(&dir.join("flag.glb")).unwrap();
    assert_eq!(read.colors.iter().flatten().copied().collect::<Vec<_>>(), COLORS);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let file = |material: Value| json!({"MeshRenderer": {"mesh": {"asset": "flag.glb"}, "material": material}});
    let red = |p: &image::Rgba<u8>| p[0] as i32 - p[2] as i32;
    let ends = |img: &image::RgbaImage| (red(img.get_pixel(35, 80)), red(img.get_pixel(125, 80)));

    let from_file = world(json!({}), file(json!({})));
    let (left, right) = ends(&shot(&mut r, &gpu, &from_file, &front(), "file"));
    assert!(left > 60 && right < -60, "{left} {right}");
    // Traced, it is the same thing.
    let s = TraceSettings { samples: 8, bounces: 1, clean: false, seconds: 0.0 };
    let t = trace(&from_file, Some(&dir), &front(), (SIZE, SIZE), s).unwrap();
    let still = r.capture_over(&gpu, &from_file, &front(), SIZE, SIZE, &t).unwrap();
    let (left, right) = ends(&still);
    assert!(left > 60 && right < -60, "{left} {right}");
    // A material in place of the file's own covers them.
    let grey = json!({"base_color": [0.5, 0.5, 0.5, 1]});
    let (left, right) = ends(&shot(&mut r, &gpu, &world(json!({}), file(grey)), &front(), "covered"));
    assert!(left.abs() < 12 && right.abs() < 12, "{left} {right}");
    // Geometry a game builds tints whatever its material is.
    let own = json!({"MeshGeometry": square(&COLORS)});
    let (left, right) = ends(&shot(&mut r, &gpu, &world(json!({"base_color": [1, 1, 1, 1]}), own), &front(), "own"));
    assert!(left > 60 && right < -60, "{left} {right}");
    std::fs::remove_dir_all(&dir).ok();
}

/// With `corners_place` they colour nothing, and moss grows where they are red.
#[test]
fn vertices_say_where_the_moss_is() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut take = |colors: &[f32], place: bool| {
        let m = json!({"base_color": [0.8, 0.8, 0.8, 1], "surface": {"corners_place": place,
            "cover": {"amount": 1, "color": [0.0, 0.3, 0.0], "slope": 1}}});
        let w = world(m, json!({"MeshGeometry": square(colors), "Transform": {"rotation": [-60, 0, 0]}}));
        let img = shot(&mut r, &gpu, &w, &front(), if place { "moss" } else { "all_moss" });
        let green = |x| {
            let p = img.get_pixel(x, 80);
            p[1] as i32 - p[0] as i32
        };
        (green(50), green(110))
    };
    let (left, right) = take(&COLORS, true);
    assert!(left > 60 && right < 12, "{left} {right}");
    let white = [1.0; 12];
    let (left, right) = take(&white, false);
    assert!(left > 60 && right > 60, "{left} {right}");
}

/// The outline of a slab seen from its side has the steps of its height map, and its far half throws a shadow.
#[test]
fn a_height_map_gives_a_mesh_its_shape() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_shape_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let step = image::RgbaImage::from_fn(64, 64, |x, _| {
        let v = if (16..48).contains(&x) { 255 } else { 0 };
        image::Rgba([v, v, v, 255])
    });
    step.save(dir.join("step.png")).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let side = View::look_at(glam::Vec3::new(0.0, 1.2, 4.0), glam::Vec3::ZERO, 40.0);
    let slab = |d: Value| {
        let mut c = json!({"MeshRenderer": {"mesh": {"shape": "plane", "size": [2, 2]}}});
        if !d.is_null() {
            c["Displace"] = d;
        }
        world(json!({}), c)
    };
    let d = json!({"map": "step.png", "height": 0.5, "level": 0, "detail": 0.05});
    let sky = shot(&mut r, &gpu, &slab(Value::Null), &side, "flat");
    let up = shot(&mut r, &gpu, &slab(d.clone()), &side, "step");
    // A point just over where the flat one ends, before a high stretch (the map repeats once a metre) and a low one.
    let at = |x: f32| {
        let p = (side.proj_matrix(1.0) * side.view_matrix()).project_point3(glam::Vec3::new(x, 0.35, -1.0));
        (((p.x + 1.0) * 0.5 * SIZE as f32) as u32, ((1.0 - p.y) * 0.5 * SIZE as f32) as u32)
    };
    let ((x, y), (bare, _)) = (at(0.5), at(0.0));
    let differs = |x: u32| up.get_pixel(x, y).0.iter().zip(sky.get_pixel(x, y).0).any(|(a, b)| a.abs_diff(b) > 12);
    assert!(differs(x) && !differs(bare), "at {x} and {bare}, {y}");
    // Without its map it is drawn as it was, and the map is asked for by name.
    let none = slab(json!({"map": "gone.png", "height": 0.5}));
    let img = r.capture(&gpu, &none, &side, SIZE, SIZE).unwrap();
    assert!(r.asset_errors().iter().any(|e| e.contains("gone.png")), "{:?}", r.asset_errors());
    assert!(img == sky);
    // The tracer sees the same shape.
    let s = TraceSettings { samples: 4, bounces: 1, clean: false, seconds: 0.0 };
    let t = trace(&slab(d), Some(&dir), &side, (SIZE, SIZE), s).unwrap();
    let shown = |x: u32| t.light[(y * SIZE + x) as usize][3];
    assert!(shown(x) > 0.9 && shown(bare) == 0.0, "{} {}", shown(x), shown(bare));
    std::fs::remove_dir_all(&dir).ok();
}

/// A folder with a white picture in it.
fn white_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("velay_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let img = image::RgbaImage::from_pixel(8, 8, image::Rgba([255; 4]));
    img.save(dir.join("up.png")).unwrap();
    dir
}

/// Decals lie on the raised surface, a mesh from memory is raised too, and a road isn't.
#[test]
fn what_meets_a_raised_mesh_knows_its_shape() {
    let Some(gpu) = gpu() else { return };
    let dir = white_dir("raised");
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    r.register_mesh(&gpu, "slab", &velay_core::mesh::plane(glam::Vec2::splat(2.0)));
    let side = View::look_at(glam::Vec3::new(0.0, 1.5, 4.0), glam::Vec3::ZERO, 40.0);
    let d = json!({"map": "up.png", "height": 0.5, "level": 0, "detail": 0.5});
    // Where the middle of the raised slab is seen, half a metre up.
    let p = (side.proj_matrix(1.0) * side.view_matrix()).project_point3(glam::Vec3::new(0.0, 0.5, 0.0));
    let (x, y) = (((p.x + 1.0) * 0.5 * SIZE as f32) as u32, ((1.0 - p.y) * 0.5 * SIZE as f32) as u32);
    let mut looks = Vec::new();
    for mesh in [json!({"shape": "plane", "size": [2, 2]}), json!({"asset": "slab"})] {
        let mut w = world(json!({}), json!({"MeshRenderer": {"mesh": mesh}, "Displace": d.clone()}));
        let bare = shot(&mut r, &gpu, &w, &side, "bare");
        looks.push(bare.clone());
        // It reaches only 0.2 m up and down from the raised surface, far from the flat one.
        let more = json!([{"op": "spawn", "components": {"Transform": {"translation": [0, 0.5, 0]},
            "Decal": {"size": [0.6, 0.6], "depth": 0.4, "material": {"base_color": [1, 0, 0, 1]}}}}]);
        apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(more).unwrap()).unwrap();
        let stuck = shot(&mut r, &gpu, &w, &side, "stuck");
        let q = stuck.get_pixel(x, y);
        assert!(q[0] as i32 - q[1] as i32 > 60, "{q:?}");
        assert!(bare.get_pixel(x, y)[0].abs_diff(bare.get_pixel(x, y)[1]) < 20);
    }
    assert!(looks[0] == looks[1], "the same plane, from memory");

    let road = |more: Value| {
        let mut c = json!({"Road": {"points": [[-2, 0, 0], [2, 0, 0]], "width": 1}});
        c.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        world(json!({}), c)
    };
    let plain = shot(&mut r, &gpu, &road(json!({})), &side, "road");
    assert!(plain == shot(&mut r, &gpu, &road(json!({"Displace": d.clone()})), &side, "road_too"));
    std::fs::remove_dir_all(&dir).ok();
}

/// A raised mesh still turns to face the camera as a billboard.
#[test]
fn a_raised_mesh_is_a_thing_like_any_other() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // From its side a card is nothing: turned to the camera it is all there.
    let thing = |more: Value| {
        let mut c = json!({"Billboard": {},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 0.01]}, "material": {"unlit": true, "base_color": [1, 0, 0, 1]}}});
        c.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        world(json!({}), c)
    };
    let (w, flat) = (thing(json!({"Displace": {"detail": 0.2}})), thing(json!({})));
    let aside = View::look_at(glam::Vec3::X * 4.0, glam::Vec3::ZERO, 40.0);
    let (a, b) = (shot(&mut r, &gpu, &w, &aside, "turned"), shot(&mut r, &gpu, &flat, &aside, "turned_flat"));
    let red = |i: &image::RgbaImage| i.pixels().filter(|p| p[0] as i32 - p[1] as i32 > 60).count();
    assert!(red(&b) > 500 && red(&a).abs_diff(red(&b)) < 100, "{} {}", red(&a), red(&b));
}

/// Glass painted at its vertices colours what is seen through it.
#[test]
fn traced_glass_has_the_colours_of_its_vertices() {
    let glass = json!({"base_color": [1, 1, 1, 1], "roughness": 0, "surface": {"glass": {"clear": 1, "bend": 1}}});
    let take = |colors: &[f32]| {
        let mut w = world(glass.clone(), json!({"MeshGeometry": square(colors)}));
        let more = json!([{"op": "spawn", "components": {"Transform": {"translation": [0, 0, -1], "scale": [6, 6, 0.1]},
            "MeshRenderer": {"material": {"unlit": true, "base_color": [1, 1, 1, 1]}}}}]);
        apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(more).unwrap()).unwrap();
        let s = TraceSettings { samples: 8, bounces: 2, clean: false, seconds: 0.0 };
        let t = trace(&w, None, &front(), (SIZE, SIZE), s).unwrap();
        t.light[(80 * SIZE + 40) as usize]
    };
    let (white, red) = (take(&[1.0; 12]), take(&COLORS));
    assert!(white[2] > 0.5 && red[2] < white[2] * 0.5 && red[0] > white[0] * 0.6, "{white:?} {red:?}");
}

/// A sheet of three strips, 2 m long and 1 m high: red for what is half a metre wide, green for a quarter, blue for
/// less, each dark at its top edge.
fn sheet_png(path: &std::path::Path) {
    let img = image::RgbaImage::from_fn(256, 128, |x, y| {
        let (c, top) = match y {
            0..64 => ([220, 40, 40], y < 8),
            64..96 => ([40, 200, 40], y < 68),
            _ => ([40, 60, 220], y < 98),
        };
        let dim = if top { 4 } else { 1 + (x < 8) as u8 };
        image::Rgba([c[0] / dim, c[1] / dim, c[2] / dim, 255])
    });
    img.save(path).unwrap();
}

#[test]
fn a_trim_sheet_lies_along_every_face() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_trim_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    sheet_png(&dir.join("sheet.png"));
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let material = json!({"texture": "sheet.png", "unlit": true});
    let mesh = json!({"shape": "cube", "size": [2.4, 0.5, 0.25]});
    let trim = json!({"strips": [[0, 0.5], [0.5, 0.75], [0.75, 1]], "size": [2, 1]});
    let thing = |trims: bool| {
        let mut more = json!({"MeshRenderer": {"mesh": mesh, "material": material}});
        if trims {
            more["Trim"] = trim.clone();
        }
        world(json!({}), more)
    };
    let front = front();
    let above = View::look_at(glam::Vec3::new(0.0, 4.0, 0.01), glam::Vec3::ZERO, 40.0);
    let (w, plain) = (thing(true), thing(false));
    let middle = SIZE / 2;
    let of = |img: &image::RgbaImage, y: u32| mean(img, [middle + 20, y, middle + 30, y + 2]);
    // Its front is half a metre high and red, darker along the top; its upper side a quarter wide and green.
    let seen = shot(&mut r, &gpu, &w, &front, "trim_front");
    let [red, green, _] = of(&seen, middle + 5);
    assert!(red > 3.0 * green && of(&seen, middle - 13)[0] < red * 0.6, "{red} {green} {:?}", of(&seen, middle - 13));
    let [red, green, _] = of(&shot(&mut r, &gpu, &w, &above, "trim_above"), middle + 2);
    assert!(green > 3.0 * red, "{red} {green}");
    // Without it the whole sheet is on every face.
    let [_, _, blue] = of(&shot(&mut r, &gpu, &plain, &front, "trim_none"), middle + 9);
    assert!(blue > 100.0, "{blue}");
    // Rays meet the same.
    let s = TraceSettings { samples: 8, bounces: 1, clean: false, seconds: 0.0 };
    let t = trace(&w, Some(&dir), &front, (SIZE, SIZE), s).unwrap();
    let traced = r.capture_over(&gpu, &w, &front, SIZE, SIZE, &t).unwrap();
    traced.save(out_dir().join("shape_trim_traced.png")).unwrap();
    let [red, green, _] = of(&traced, middle + 5);
    assert!(red > 3.0 * green, "{red} {green}");
    std::fs::remove_dir_all(&dir).unwrap();
}
