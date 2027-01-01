//! What a wide world's squares bring as they come and go: models read before they are seen and let go after, and
//! ground that was cut up.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use velay_core::{Coming, Op, Terrain, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("velay-wide-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn world(root: &Path, env: Value, things: Vec<Value>) -> World {
    let mut all = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": env}}),
        json!({"op": "spawn", "name": "sun", "components": {
            "Transform": {"rotation": [-50, 30, 0]}, "Light": {"kind": "directional", "intensity": 3}}}),
    ];
    all.extend(things);
    let ops: Vec<Op> = serde_json::from_value(Value::Array(all)).unwrap();
    let mut w = World::new();
    w.insert_resource(velay_core::AssetRoot(root.to_path_buf()));
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn renderer(gpu: &velay_render::Gpu, root: &Path) -> Renderer {
    let mut r = Renderer::new(gpu);
    r.set_asset_root(root.to_path_buf());
    r
}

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

/// A sheet of `n` by `n` squares in a file of its own.
fn sheet(root: &Path, name: &str, n: usize) {
    let (mut bin, side) = (Vec::new(), n + 1);
    let at = |i: usize| [(i % side) as f32 / n as f32 - 0.5, (i / side) as f32 / n as f32 - 0.5, 0.0];
    bin.extend((0..side * side).flat_map(at).flat_map(|f: f32| f.to_le_bytes()));
    bin.extend((0..side * side).flat_map(|_| [0.0f32, 0.0, 1.0]).flat_map(|f| f.to_le_bytes()));
    for c in 0..n * n {
        let a = (c / n * side + c % n) as u32;
        let s = side as u32;
        bin.extend([a, a + 1, a + s + 1, a, a + s + 1, a + s].iter().flat_map(|i| i.to_le_bytes()));
    }
    std::fs::write(root.join(format!("{name}.bin")), &bin).unwrap();
    let (points, corners) = (side * side, n * n * 6);
    let doc = json!({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "buffers": [{"uri": format!("{name}.bin"), "byteLength": bin.len()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": points * 12},
            {"buffer": 0, "byteOffset": points * 12, "byteLength": points * 12},
            {"buffer": 0, "byteOffset": points * 24, "byteLength": corners * 4}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": points, "type": "VEC3", "min": [-0.5, -0.5, 0], "max": [0.5, 0.5, 0]},
            {"bufferView": 1, "componentType": 5126, "count": points, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": corners, "type": "SCALAR"}]});
    std::fs::write(root.join(format!("{name}.gltf")), doc.to_string()).unwrap();
}

fn stands(name: &str) -> Vec<Value> {
    vec![json!({"op": "spawn", "name": name, "components": {"Transform": {},
        "MeshRenderer": {"mesh": {"asset": format!("{name}.gltf")}}}})]
}

#[test]
fn models_nothing_names_are_let_go_where_memory_runs_short_and_read_again() {
    let Some(gpu) = gpu() else { return };
    let root = folder("models");
    for n in ["a", "b", "c"] {
        sheet(&root, n, 120);
    }
    let view = View::look_at(Vec3::new(0.2, 0.3, 2.0), Vec3::ZERO, 50.0);
    let mut r = renderer(&gpu, &root);
    let show = |r: &mut Renderer, env: Value, n: &str| {
        let w = world(&root, env, stands(n));
        // (It looks now and then, not at every frame.)
        (0..33).fold(None, |_, _| Some(r.capture(&gpu, &w, &view, W, H).unwrap())).unwrap()
    };
    let first = show(&mut r, json!({}), "a");
    let one = r.file_models().0;
    show(&mut r, json!({}), "b");
    show(&mut r, json!({}), "c");
    assert_eq!(r.file_models(), (one * 3, 3), "with no limit they stay");
    let mb = one as f32 * 2.5 / (1 << 20) as f32;
    show(&mut r, json!({"model_memory_mb": mb}), "c");
    assert_eq!(r.file_models().1, 2, "the one not seen the longest went");
    let again = show(&mut r, json!({"model_memory_mb": mb}), "a");
    assert!(first == again && r.file_models().1 == 2);
    // What is in the world stays, however little room it is given.
    show(&mut r, json!({"model_memory_mb": 0.001}), "a");
    assert_eq!(r.file_models().1, 1);
    assert_eq!(r.asset_errors(), Vec::<String>::new());
    std::fs::remove_dir_all(root).ok();
}

#[test]
fn a_model_that_is_coming_is_read_before_it_is_seen() {
    let Some(gpu) = gpu() else { return };
    let root = folder("coming");
    sheet(&root, "a", 8);
    let view = View::look_at(Vec3::new(0.2, 0.3, 2.0), Vec3::ZERO, 50.0);
    let mut r = renderer(&gpu, &root);
    r.set_stream_in_background(true);
    let target = target(&gpu);
    let mut w = world(&root, json!({}), vec![]);
    w.insert_resource(Coming { meshes: vec!["a.gltf".to_string(), "none.gltf".into()].into() });
    for _ in 0..400 {
        r.render(&gpu, &w, &view, &target, FORMAT, W, H);
        if r.models_ready() == 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!((r.models_ready(), r.file_models().1), (2, 0));
    assert_eq!(r.asset_errors(), Vec::<String>::new(), "nobody has wanted the one that isn't there");
    let mut w = world(&root, json!({}), stands("a"));
    w.insert_resource(Coming { meshes: vec!["none.gltf".to_string()].into() });
    let seen = r.capture(&gpu, &w, &view, W, H).unwrap();
    assert_eq!((r.models_ready(), r.file_models().1), (1, 1));
    assert!(seen == renderer(&gpu, &root).capture(&gpu, &w, &view, W, H).unwrap());
    std::fs::remove_dir_all(root).ok();
}

/// The land of `t` cut into squares of `side` metres, as what spawns it.
fn cut(root: &Path, t: &Terrain, side: f32, far: bool) -> Vec<Value> {
    let mut w = World::new();
    let e = w.spawn();
    w.insert(e, t.clone());
    let c = velay_core::land::cut(&w, e, side).unwrap();
    let mut out = Vec::new();
    for s in c.squares {
        let heights = format!("{}_{}.heights", s.at[0], s.at[1]);
        std::fs::write(root.join(&heights), s.heights.to_bytes()).unwrap();
        out.push(json!({"op": "spawn", "components": {"Transform": {"translation": [s.middle.x, 0, s.middle.y]},
            "Terrain": Terrain { heights, ..s.terrain }}}));
    }
    if far {
        std::fs::write(root.join("far.heights"), c.backdrop_heights.to_bytes()).unwrap();
        let heights = "far.heights".into();
        out.push(json!({"op": "spawn", "components": {"Transform": {}, "Terrain": Terrain { heights, ..c.backdrop }}}));
    }
    out
}

fn land() -> Terrain {
    serde_json::from_value(json!({"size": [256, 256], "spacing": 1, "erosion": 0.3,
        "hills": [{"height": 24, "breadth": 90}, {"height": 3, "breadth": 20}]}))
    .unwrap()
}

#[test]
fn a_land_cut_up_looks_as_it_did_whole() {
    let Some(gpu) = gpu() else { return };
    let root = folder("cut");
    let view = View::look_at(Vec3::new(6.0, 40.0, 90.0), Vec3::new(0.0, 0.0, 0.0), 60.0);
    let whole =
        world(&root, json!({}), vec![json!({"op": "spawn", "components": {"Transform": {}, "Terrain": land()}})]);
    let a = renderer(&gpu, &root).capture(&gpu, &whole, &view, W, H).unwrap();
    let squares = world(&root, json!({}), cut(&root, &land(), 64.0, true));
    let b = renderer(&gpu, &root).capture(&gpu, &squares, &view, W, H).unwrap();
    a.save(out_dir().join("wide_whole.png")).unwrap();
    b.save(out_dir().join("wide_cut.png")).unwrap();
    let off: u64 = a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| a.abs_diff(*b) as u64).sum();
    let mean = off as f64 / a.as_raw().len() as f64;
    assert!(mean < 1.5, "{mean} levels off");
    std::fs::remove_dir_all(root).ok();
}

#[test]
fn a_square_of_ground_comes_in_coarse_while_a_game_goes_on_and_is_soon_fine() {
    let Some(gpu) = gpu() else { return };
    let root = folder("later");
    let w = world(&root, json!({}), cut(&root, &land(), 128.0, false));
    let view = View::look_at(Vec3::new(6.0, 30.0, 60.0), Vec3::new(0.0, 0.0, 0.0), 60.0);
    let mut r = renderer(&gpu, &root);
    r.set_stream_in_background(true);
    let target = target(&gpu);
    r.render(&gpu, &w, &view, &target, FORMAT, W, H);
    assert!(r.stats.textures_waiting > 0 && !r.stats.settled);
    let mut frames = 0;
    while r.stats.textures_waiting > 0 {
        std::thread::sleep(std::time::Duration::from_millis(10));
        r.render(&gpu, &w, &view, &target, FORMAT, W, H);
        frames += 1;
        assert!(frames < 4000);
    }
    let fine = renderer(&gpu, &root).capture(&gpu, &w, &view, W, H).unwrap();
    assert!(r.capture(&gpu, &w, &view, W, H).unwrap() == fine);
    // A picture to keep doesn't wait for frames to go by.
    let mut r = renderer(&gpu, &root);
    r.set_stream_in_background(true);
    r.render(&gpu, &w, &view, &target, FORMAT, W, H);
    assert!(r.capture(&gpu, &w, &view, W, H).unwrap() == fine);
    std::fs::remove_dir_all(root).ok();
}
