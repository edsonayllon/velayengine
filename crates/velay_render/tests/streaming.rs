//! Pictures of materials held no finer than they are seen (`Environment::texture_memory_mb`).

mod common;

use common::*;
use glam::Vec3;
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn target(gpu: &velay_render::Gpu) -> wgpu::TextureView {
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    target.create_view(&Default::default())
}

/// A folder of `n` pictures, each `side` a side with detail at every size.
fn pictures(name: &str, n: u32, side: u32) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("velay-streaming-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for k in 0..n {
        let img = RgbaImage::from_fn(side, side, |x, y| {
            let c = |s: u32| ((x / s + y / s) % 2) as f32 * 60.0;
            let v = c(1) + c(7) + c(side / 5) + 20.0;
            let hue = (k as f32 * 1.7).sin() * 0.4 + 0.6;
            Rgba([v as u8, (v * hue) as u8, (v * (1.2 - hue)) as u8, 255])
        });
        img.save(dir.join(format!("{k}.png"))).unwrap();
    }
    dir
}

fn world(env: Value, things: Vec<Value>) -> World {
    let mut all = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": env}}),
        json!({"op": "spawn", "name": "sun", "components": {
            "Transform": {"rotation": [-50, 30, 0]}, "Light": {"kind": "directional", "intensity": 3}}}),
    ];
    all.extend(things);
    let ops: Vec<Op> = serde_json::from_value(Value::Array(all)).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn thing(k: u32, at: [f32; 3], mesh: Value, surface: Value) -> Value {
    json!({"op": "spawn", "name": format!("t{k}"), "components": {"Transform": {"translation": at},
        "MeshRenderer": {"mesh": mesh, "material": {"texture": format!("{k}.png"), "surface": surface}}}})
}

/// Things of every shape going off into the distance, a long wall beside the camera and ground under it.
fn row() -> Vec<Value> {
    let mut all: Vec<Value> = (0..6)
        .map(|k| {
            let mesh = match k % 3 {
                0 => json!({"shape": "cube", "size": [1, 1.4, 0.6]}),
                1 => json!({"shape": "sphere", "radius": 0.6}),
                _ => json!({"shape": "cylinder", "radius": 0.4, "height": 1.3}),
            };
            let surface = if k == 4 { json!({"triplanar": 0.7}) } else { Value::Null };
            thing(k, [k as f32 * 1.1 - 1.6, 0.0, -2.0 * 1.7f32.powi(k as i32)], mesh, surface)
        })
        .collect();
    all.push(thing(6, [-2.5, 0.0, -10.0], json!({"shape": "cube", "size": [0.2, 4, 30]}), Value::Null));
    all.push(thing(7, [0.0, -1.0, -10.0], json!({"shape": "plane", "size": [30, 30]}), json!({"triplanar": 2.0})));
    all
}

fn renderer(gpu: &velay_render::Gpu, dir: &std::path::Path) -> Renderer {
    let mut r = Renderer::new(gpu);
    r.set_asset_root(dir.to_path_buf());
    r
}

fn furthest(a: &RgbaImage, b: &RgbaImage) -> u8 {
    a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| a.abs_diff(*b)).max().unwrap()
}

#[test]
fn the_picture_is_the_same_from_a_fraction_of_the_memory() {
    let Some(gpu) = gpu() else { return };
    let dir = pictures("same", 8, 1024);
    let mut whole = renderer(&gpu, &dir);
    let mut part = renderer(&gpu, &dir);
    let all = world(json!({}), row());
    let some = world(json!({"texture_memory_mb": 64}), row());
    let look = |x: f32, z: f32| View::look_at(Vec3::new(x, 0.6, z), Vec3::new(x * 0.5, 0.0, z - 8.0), 60.0);
    // Coming nearer, going back, and once more.
    let mut held = Vec::new();
    for view in [look(0.0, 3.0), look(0.4, -1.0), look(0.0, 14.0), look(0.4, -1.0), look(-1.0, -9.0)] {
        let a = whole.capture(&gpu, &all, &view, W, H).unwrap();
        let b = part.capture(&gpu, &some, &view, W, H).unwrap();
        let off = furthest(&a, &b);
        assert!(off <= 2, "{off} levels off from {:?}", view.eye);
        assert_eq!(part.stats.textures_waiting, 0);
        held.push(part.stats.textures_mb);
    }
    eprintln!("{} of {} MB", held[0], whole.stats.textures_mb);
    assert!(whole.stats.textures_mb > 42.0);
    assert!(held[0] < whole.stats.textures_mb * 0.3, "{held:?}");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn what_is_held_stays_under_the_limit() {
    let Some(gpu) = gpu() else { return };
    let dir = pictures("limit", 8, 1024);
    let mut r = renderer(&gpu, &dir);
    let near = View::look_at(Vec3::new(0.4, 0.6, -1.0), Vec3::new(0.0, 0.0, -9.0), 60.0);
    for mb in [6.0, 2.0, 9.0] {
        r.capture(&gpu, &world(json!({"texture_memory_mb": mb}), row()), &near, W, H).unwrap();
        assert!(r.stats.textures_mb <= mb, "{} of {mb}", r.stats.textures_mb);
        assert!(r.stats.textures_mb > mb * 0.4, "{} of {mb}", r.stats.textures_mb);
    }
    // No limit any more: every one whole.
    r.capture(&gpu, &world(json!({}), row()), &near, W, H).unwrap();
    assert!(r.stats.textures_mb > 42.0, "{}", r.stats.textures_mb);
    std::fs::remove_dir_all(dir).ok();
}

/// A game being played goes on with what there is, and has the rest a few frames later.
#[test]
fn finer_levels_come_in_while_the_game_goes_on() {
    let Some(gpu) = gpu() else { return };
    let dir = pictures("later", 8, 1024);
    let mut r = renderer(&gpu, &dir);
    r.set_stream_in_background(true);
    let w = world(json!({"texture_memory_mb": 64}), row());
    let far = View::look_at(Vec3::new(0.0, 0.6, 40.0), Vec3::ZERO, 60.0);
    let near = View::look_at(Vec3::new(0.4, 0.6, -1.0), Vec3::new(0.2, 0.0, -9.0), 60.0);
    let target = target(&gpu);
    r.render(&gpu, &w, &far, &target, FORMAT, W, H);
    let little = r.stats.textures_mb;
    r.render(&gpu, &w, &near, &target, FORMAT, W, H);
    assert!(r.stats.textures_waiting > 0 && !r.stats.settled && !r.stats.unchanged);
    let mut frames = 0;
    while r.stats.textures_waiting > 0 {
        std::thread::sleep(std::time::Duration::from_millis(5));
        r.render(&gpu, &w, &near, &target, FORMAT, W, H);
        frames += 1;
        assert!(frames < 4000, "{} still waiting", r.stats.textures_waiting);
    }
    assert!(r.stats.textures_mb > little * 2.0, "{} from {little}", r.stats.textures_mb);
    let seen = r.capture(&gpu, &w, &near, W, H).unwrap();
    let whole = renderer(&gpu, &dir).capture(&gpu, &world(json!({}), row()), &near, W, H).unwrap();
    assert!(furthest(&seen, &whole) <= 2);
    std::fs::remove_dir_all(dir).ok();
}

/// A model's own pictures, two of them packed into one, are read from inside its file again.
#[test]
fn a_models_own_pictures_are_held_in_part_too() {
    let Some(gpu) = gpu() else { return };
    let dir = pictures("model", 3, 512);
    let quad: [[f32; 3]; 4] = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]];
    let uvs: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut bin: Vec<u8> = Vec::new();
    bin.extend(quad.iter().flatten().flat_map(|f| f.to_le_bytes()));
    bin.extend([[0.0f32, 0.0, 1.0]; 4].iter().flatten().flat_map(|f| f.to_le_bytes()));
    bin.extend(uvs.iter().flatten().flat_map(|f| f.to_le_bytes()));
    bin.extend([0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()));
    std::fs::write(dir.join("quad.bin"), &bin).unwrap();
    let doc = json!({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3,
            "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
            "metallicRoughnessTexture": {"index": 1}}, "occlusionTexture": {"index": 2, "strength": 0.5}}],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
        "images": [{"uri": "0.png"}, {"uri": "1.png"}, {"uri": "2.png"}],
        "buffers": [{"uri": "quad.bin", "byteLength": bin.len()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 32}, {"buffer": 0, "byteOffset": 128, "byteLength": 12}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}]});
    std::fs::write(dir.join("quad.gltf"), doc.to_string()).unwrap();
    let thing = vec![json!({"op": "spawn", "name": "hero", "components": {"Transform": {},
        "MeshRenderer": {"mesh": {"asset": "quad.gltf"}}}})];
    let (all, some) = (world(json!({}), thing.clone()), world(json!({"texture_memory_mb": 16}), thing));
    let (mut whole, mut part) = (renderer(&gpu, &dir), renderer(&gpu, &dir));
    let mut held = Vec::new();
    for z in [40.0, 1.0, 12.0] {
        let view = View::look_at(Vec3::new(0.3, 0.2, z), Vec3::ZERO, 50.0);
        let a = whole.capture(&gpu, &all, &view, W, H).unwrap();
        let b = part.capture(&gpu, &some, &view, W, H).unwrap();
        assert!(furthest(&a, &b) <= 2, "{z} m off");
        held.push(part.stats.textures_mb);
    }
    assert!(held[0] < 0.1 && held[1] > 1.0, "{held:?} of {}", whole.stats.textures_mb);
    assert_eq!(whole.asset_errors(), Vec::<String>::new());
    std::fs::remove_dir_all(dir).ok();
}

/// Colours picked out of a strip of them by coordinates that don't move across a face, and bumps finer and
/// coarser than the picture they go with.
#[test]
fn colours_from_a_strip_and_bumps_of_another_size_are_the_same() {
    let Some(gpu) = gpu() else { return };
    let dir = pictures("strip", 2, 512);
    RgbaImage::from_fn(1024, 1, |x, _| if x % 2 == 0 { Rgba([230, 30, 20, 255]) } else { Rgba([20, 40, 230, 255]) })
        .save(dir.join("strip.png"))
        .unwrap();
    let u = 301.5 / 1024.0;
    let flat = json!({"op": "spawn", "components": {"Transform": {"translation": [-1.2, 0, 0]},
        "MeshRenderer": {"material": {"texture": "strip.png"}},
        "Geometry": {"positions": [[-0.8, -0.8, 0], [0.8, -0.8, 0], [0.8, 0.8, 0], [-0.8, 0.8, 0]],
            "normals": [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]],
            "uvs": [[u, 0.5], [u, 0.5], [u, 0.5], [u, 0.5]], "indices": [0, 1, 2, 0, 2, 3]}}});
    let mut things = vec![flat];
    for (k, tiles) in [(0, 0.2), (1, 4.0)] {
        let relief = json!({"relief": {"map": "1.png", "tiles": tiles, "bump": 1.0}});
        things.push(thing(
            k,
            [0.6 + k as f32 * 1.4, 0.0, 0.0],
            json!({"shape": "cube", "size": [1.2, 1.2, 0.2]}),
            relief,
        ));
    }
    let (all, some) = (world(json!({}), things.clone()), world(json!({"texture_memory_mb": 64}), things));
    for z in [30.0, 9.0, 3.0] {
        let view = View::look_at(Vec3::new(0.0, 0.0, z), Vec3::ZERO, 50.0);
        let a = renderer(&gpu, &dir).capture(&gpu, &all, &view, W, H).unwrap();
        let b = renderer(&gpu, &dir).capture(&gpu, &some, &view, W, H).unwrap();
        assert!(furthest(&a, &b) <= 2, "{} levels off {z} m away", furthest(&a, &b));
    }
    std::fs::remove_dir_all(dir).ok();
}

/// A capture taken while finer levels are halfway in, and a picture the screen's UI shows too.
#[test]
fn a_capture_waits_for_what_is_halfway_in() {
    let Some(gpu) = gpu() else { return };
    let dir = pictures("halfway", 1, 2048);
    let wall = |env| world(env, vec![thing(0, [0.0; 3], json!({"shape": "cube", "size": [4, 4, 0.1]}), Value::Null)]);
    let (all, some) = (wall(json!({})), wall(json!({"texture_memory_mb": 64})));
    let at = |z| View::look_at(Vec3::new(0.0, 0.0, z), Vec3::ZERO, 60.0);
    let target = target(&gpu);
    let whole = renderer(&gpu, &dir).capture(&gpu, &all, &at(1.0), W, H).unwrap();
    let mut r = renderer(&gpu, &dir);
    r.set_stream_in_background(true);
    r.render(&gpu, &some, &at(60.0), &target, FORMAT, W, H);
    // Some way in, a level is asked for, and then a finer one before it is there.
    for wait in [0, 60, 400] {
        r.render(&gpu, &some, &at(4.0), &target, FORMAT, W, H);
        std::thread::sleep(std::time::Duration::from_millis(wait));
    }
    assert!(furthest(&r.capture(&gpu, &some, &at(1.0), W, H).unwrap(), &whole) <= 2);
    // Its file gone, what there is stays, and it is tried again later.
    let mut r = renderer(&gpu, &dir);
    r.set_watch_files(false);
    r.capture(&gpu, &some, &at(60.0), W, H).unwrap();
    let (file, away) = (dir.join("0.png"), dir.join("away.png"));
    std::fs::rename(&file, &away).unwrap();
    assert!(furthest(&r.capture(&gpu, &some, &at(1.0), W, H).unwrap(), &whole) > 8);
    std::fs::rename(&away, &file).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(1100));
    assert!(furthest(&r.capture(&gpu, &some, &at(1.0), W, H).unwrap(), &whole) <= 2);
    r.set_watch_files(true);
    std::fs::remove_dir_all(dir).ok();
}
