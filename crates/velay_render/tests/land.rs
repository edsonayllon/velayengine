//! Ground, roads and scattered things as they are drawn.

mod common;

use common::*;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

fn world(ops: Value) -> World {
    let mut all = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0.0}}}),
        json!({"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 2.0}, "Transform": {"rotation": [-60, 30, 0]}}}),
        json!({"op": "spawn", "name": "camera", "components": {
            "Transform": {"translation": [0, 60, 0], "rotation": [-90, 0, 0]}, "Camera": {"fov_y_deg": 50}}}),
    ];
    all.extend(ops.as_array().unwrap().iter().cloned());
    let ops: Vec<Op> = serde_json::from_value(Value::Array(all)).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn draw(r: &mut Renderer, gpu: &velay_render::Gpu, w: &World) -> image::RgbaImage {
    r.capture(gpu, w, &View::for_world(w), 320, 320).unwrap()
}

/// How many pixels `is` holds for.
fn count(img: &image::RgbaImage, is: impl Fn([i32; 3]) -> bool) -> usize {
    img.pixels().filter(|p| is([p[0] as i32, p[1] as i32, p[2] as i32])).count()
}

fn green([r, g, b]: [i32; 3]) -> bool {
    g > r + 8 && g > b + 8
}

#[test]
fn ground_needs_no_mesh_and_a_material_tints_its_paint() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = world(json!([{"op": "spawn", "name": "land", "components": {
        "Transform": {}, "Terrain": {"size": [40, 40], "hills": []}}}]));
    let grass = count(&draw(&mut r, &gpu, &w), green);
    // 40 of the 56 metres in view, each way.
    assert!((45_000..60_000).contains(&grass), "{grass} green pixels");

    let land = w.find("land").unwrap();
    let red = |[r, g, b]: [i32; 3]| r > g + 25 && r > b + 25;
    w.set_json(land, "MeshRenderer", json!({"material": {"base_color": [1, 0.05, 0.05, 1]}})).unwrap();
    assert!(count(&draw(&mut r, &gpu, &w), red) > 40_000);
    w.set_json(land, "MeshRenderer", json!({})).unwrap();
    assert!(count(&draw(&mut r, &gpu, &w), green) > 40_000, "one that says nothing leaves its paint");

    // Painted by a stroke, and seen at once.
    let paint = json!([{}, {"color": [0.6, 0.02, 0.02], "by_hand": true}]);
    let dab = json!([{"tool": "paint", "layer": 1, "at": [8, 0], "radius": 6, "soft": 0.1}]);
    w.set_json(land, "Terrain", json!({"size": [40, 40], "hills": [], "paint": paint, "strokes": dab})).unwrap();
    let dabbed = count(&draw(&mut r, &gpu, &w), red);
    assert!((2_000..5_500).contains(&dabbed), "{dabbed} red pixels for a round of 6 m");
    w.set_json(land, "Terrain", json!({"visible": false})).unwrap();
    assert_eq!(count(&draw(&mut r, &gpu, &w), green), 0);
}

#[test]
fn a_road_shows_from_far_above_without_the_ground_coming_through() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = world(json!([
        {"op": "spawn", "name": "land", "components": {"Transform": {},
            "Terrain": {"size": [400, 400], "hills": [{"height": 30, "breadth": 90}]}}},
        {"op": "spawn", "name": "lane", "components": {"Transform": {},
            "Road": {"width": 12, "color": [0.7, 0.02, 0.02]},
            "Spline": {"points": [[-150, 0, 0], [-40, 0, 30], [40, 0, -30], [150, 0, 0]]}}}
    ]));
    let red = |[r, g, b]: [i32; 3]| r > g + 40 && r > b + 40;
    let camera = w.find("camera").unwrap();
    for up in [120.0, 400.0] {
        w.set_json(camera, "Transform", json!({"translation": [0, up, 0], "rotation": [-90, 0, 0]})).unwrap();
        let img = draw(&mut r, &gpu, &w);
        // Every column the road crosses shows it, as wide as it is and without a hole.
        let metres = 2.0 * up * 25f32.to_radians().tan() / 320.0;
        let reach = (100.0 / metres) as u32;
        for x in (160u32.saturating_sub(reach)..(160 + reach).min(320)).step_by(3) {
            let rows: Vec<u32> = (0..320).filter(|y| red([0, 1, 2].map(|c| img.get_pixel(x, *y)[c] as i32))).collect();
            let (Some(a), Some(b)) = (rows.first(), rows.last()) else { panic!("no road in column {x} from {up} m") };
            assert_eq!((b - a + 1) as usize, rows.len(), "the ground comes through in column {x} from {up} m");
            assert!(rows.len() as f32 * metres > 8.0, "{} m wide in column {x}", rows.len() as f32 * metres);
        }
    }
}

#[test]
fn a_scatter_draws_its_mesh_everywhere_it_stands_and_no_further_than_its_reach() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let post =
        json!({"mesh": {"shape": "cube", "size": [1, 1, 1]}, "material": {"base_color": [1, 0, 0, 1], "unlit": true}});
    let mut w = world(json!([{"op": "spawn", "name": "posts", "components": {"Transform": {}, "MeshRenderer": post,
        "Scatter": {"area": [40, 40], "count": 30, "spacing": 4, "scale": [1, 1], "turn_deg": 0}}}]));
    let red = |[r, g, b]: [i32; 3]| r > 150 && g < 90 && b < 90;
    let all = count(&draw(&mut r, &gpu, &w), red);
    // Each is a metre across: about 33 pixels, and a little of its sides.
    assert!((750..1_800).contains(&all), "{all}");
    let posts = w.find("posts").unwrap();
    let mut s = w.get::<velay_core::Scatter>(posts).unwrap();
    s.reach = 30.0;
    w.insert(posts, s.clone());
    assert_eq!(count(&draw(&mut r, &gpu, &w), red), 0, "60 m below the camera");
    s.reach = 200.0;
    w.insert(posts, s);
    assert_eq!(count(&draw(&mut r, &gpu, &w), red), all);
}

#[test]
fn hills_without_a_camera_are_seen_from_outside() {
    for height in [5.0, 60.0] {
        let mut w = World::new();
        let ops = json!([{"op": "spawn", "components": {"Transform": {}, "Terrain": {"hills": [{"height": height}]}}}]);
        apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(ops).unwrap()).unwrap();
        let v = View::for_world(&w);
        let land = w.entities().next().unwrap();
        let h = velay_core::land::height_under(&w, land, v.eye).unwrap();
        assert!(v.eye.y > h + 2.0 && !v.is_ortho() && v.eye.length() > 20.0, "{} over {h}", v.eye);
    }
}

#[test]
fn a_picture_that_comes_late_is_laid_on_the_ground() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_land_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let _ = std::fs::remove_file(dir.join("clay.png"));
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    r.set_watch_files(true);
    let w = world(json!([{"op": "spawn", "name": "land", "components": {"Transform": {},
        "Terrain": {"size": [40, 40], "seed": 4294967295u32, "hills": [], "paint": [{"color": [1, 1, 1], "texture": "clay.png"}, {"slope_deg": [80, 90]}]}}},
        {"op": "spawn", "name": "stone", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "cylinder", "radius": 3, "height": 0.4},
            "material": {"base_color": [0.4, 0.4, 0.4, 1], "surface": {"into_ground": 5}}}}}]));
    let red = |[r, g, b]: [i32; 3]| r > g + 40 && r > b + 40;
    assert_eq!(count(&draw(&mut r, &gpu, &w), red), 0);
    image::RgbaImage::from_pixel(8, 8, image::Rgba([200, 20, 20, 255])).save(dir.join("clay.png")).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(700));
    let late = draw(&mut r, &gpu, &w);
    assert!(count(&late, red) > 40_000);
    // And so does what blends into it.
    let stone = late.get_pixel(160, 160).0.map(i32::from);
    assert!(red([stone[0], stone[1], stone[2]]), "{stone:?}");
}

#[test]
fn a_cloth_is_seen_from_both_sides_before_and_while_it_runs() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = world(json!([{"op": "spawn", "name": "banner", "components": {
        "Transform": {"translation": [0, 2, 0]}, "Cloth": {"size": [4, 4]},
        "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.1}, "material": {"base_color": [1, 0.05, 0.05, 1]}}}}]));
    let red = |[r, g, b]: [i32; 3]| r > g + 25 && r > b + 25;
    let banner = w.find("banner").unwrap();
    let mut from = |w: &World, z: f32| {
        let v = View::look_at(glam::Vec3::new(0.0, 0.0, z), glam::Vec3::ZERO, 50.0);
        count(&r.capture(&gpu, w, &v, 320, 320).unwrap(), red)
    };
    let (front, back) = (from(&w, 10.0), from(&w, -10.0));
    assert!((12_000..24_000).contains(&front) && front.abs_diff(back) < 600, "{front} and {back} red pixels");
    // Half of it, as the simulation would write it.
    let cloth = w.get::<velay_core::Cloth>(banner).unwrap();
    let half: Vec<_> = cloth.laid_out().iter().map(|p| *p * 0.5).collect();
    let m = cloth.sheet(&half);
    let own = velay_core::MeshGeometry {
        positions: m.positions,
        normals: m.normals,
        uvs: m.uvs,
        indices: m.indices,
        version: 1,
        smooth_deg: 0.0,
        colors: Vec::new(),
    };
    w.insert(banner, own);
    let small = from(&w, 10.0);
    assert!((front / 5..front / 3).contains(&small), "{small} of {front}");
    // A cloth needs no MeshRenderer.
    w.remove::<velay_core::MeshRenderer>(banner);
    w.remove::<velay_core::MeshGeometry>(banner);
    let v = View::look_at(glam::Vec3::new(0.0, 0.0, 10.0), glam::Vec3::ZERO, 50.0);
    let with = r.capture(&gpu, &w, &v, 320, 320).unwrap();
    w.remove::<velay_core::Cloth>(banner);
    let without = r.capture(&gpu, &w, &v, 320, 320).unwrap();
    assert!(with.pixels().zip(without.pixels()).filter(|(a, b)| a != b).count() > 12_000);
}

/// A stone with `into_ground` takes on the grass where it meets it, wherever and however the land lies, and
/// keeps its own look above.
#[test]
fn a_stone_grows_out_of_the_ground_it_stands_on() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = world(json!([
        {"op": "spawn", "name": "land", "components": {"Transform": {"translation": [3, 2, 0], "rotation": [0, 30, 0]},
            "Terrain": {"size": [80, 80], "paint": [{"color": [0.05, 0.2, 0.02]}], "hills": [{"height": 6, "breadth": 30}]}}},
        {"op": "spawn", "name": "stones", "components": {"Transform": {}, "Scatter": {"area": [5, 5], "count": 6, "spacing": 1.8, "seed": 2, "scale": [1, 1]},
            "MeshRenderer": {"mesh": {"shape": "cylinder", "radius": 0.5, "height": 2.4}, "material": {"base_color": [0.5, 0.42, 0.4, 1], "roughness": 0.8}}}},
    ]));
    let land = w.find("land").unwrap();
    let up = velay_core::ground(&w, land).unwrap().height(0.0, 0.0).unwrap() + 2.0;
    let view = View::look_at(glam::Vec3::new(0.0, up + 2.5, 9.0), glam::Vec3::new(0.0, up, 0.0), 45.0);
    let mut shot = |w: &World, name: &str| {
        let img = r.capture(&gpu, w, &view, 480, 320).unwrap();
        img.save(out_dir().join(format!("{name}.png"))).unwrap();
        img
    };
    let plain = shot(&w, "into_ground_off");
    let stones = w.find("stones").unwrap();
    let mut look = w.get_json(stones, "MeshRenderer").unwrap();
    look["material"]["surface"] = json!({"into_ground": 0.5});
    w.set_json(stones, "MeshRenderer", look.clone()).unwrap();
    let grown = shot(&w, "into_ground");
    // Where they differ it is stone that has gone green, and it is the foot of each: a third of it or so.
    let stone = |p: &image::Rgba<u8>| !green([p[0] as i32, p[1] as i32, p[2] as i32]);
    let below = |img: &image::RgbaImage| img.enumerate_pixels().filter(|(_, y, p)| *y > 60 && stone(p)).count();
    let (before, after) = (below(&plain), below(&grown));
    assert!((before / 2..before * 9 / 10).contains(&after), "{after} of {before} pixels of stone are left");
    let moved = plain.pixels().zip(grown.pixels()).filter(|(a, b)| !stone(a) && stone(b)).count();
    assert!(moved < 60, "{moved} pixels of ground have turned to stone");
    // Without a terrain there is nothing to grow out of.
    w.despawn(land);
    let bare = shot(&w, "into_ground_no_land");
    look["material"]["surface"] = json!({"into_ground": 0.0, "micro_shadow": 0.0001});
    w.set_json(stones, "MeshRenderer", look).unwrap();
    let off = shot(&w, "into_ground_no_land_off");
    assert!(bare.pixels().zip(off.pixels()).all(|(a, b)| (0..3).all(|c| a[c].abs_diff(b[c]) <= 1)));
}

/// What a game builds with its points shared is drawn with crisp edges where it asks for them.
#[test]
fn built_geometry_gets_its_normals_worked_out() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut points = Vec::new();
    for i in 0..8 {
        points.push([1, 2, 4].map(|b| if i & b == 0 { -1.0 } else { 1.0 }));
    }
    let faces = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
    let indices: Vec<i32> = faces.iter().flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]]).collect();
    let mut w = world(json!([{"op": "spawn", "name": "block", "components": {"Transform": {}, "MeshRenderer": {},
        "MeshGeometry": {"positions": points, "indices": indices, "smooth_deg": 40}}}]));
    let view = View::look_at(glam::Vec3::new(3.0, 3.0, 5.0), glam::Vec3::ZERO, 40.0);
    // How many shades the front has: one, if it is flat.
    let mut shades = |w: &World| {
        let img = r.capture(&gpu, w, &view, 240, 240).unwrap();
        let mut seen: Vec<u8> =
            (110..130).flat_map(|x| (130..150).map(move |y| (x, y))).map(|(x, y)| img.get_pixel(x, y)[1]).collect();
        seen.sort_unstable();
        seen[seen.len() - 1] - seen[0]
    };
    let crisp = shades(&w);
    let block = w.find("block").unwrap();
    let mut g = w.get_json(block, "MeshGeometry").unwrap();
    g["smooth_deg"] = json!(120);
    w.set_json(block, "MeshGeometry", g).unwrap();
    let round = shades(&w);
    assert!(crisp <= 3 && round > crisp + 3, "{crisp} shades on a flat face, {round} on a round one");
}
