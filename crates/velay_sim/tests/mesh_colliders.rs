//! Mesh colliders from mesh assets: `mesh_from_renderer` and `auto` on
//! a `MeshRenderer {asset}` read the same `.glb` the renderer draws, and rebuild when it changes.

use glam::Vec3;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use velay_core::mesh::MeshData;
use velay_core::{AssetRoot, EntityId, Input, Schedule, Time, Transform, World};
use velay_sim::PhysicsState;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("velay_mesh_colliders_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("assets")).unwrap();
    d
}

fn new_world(root: &Path) -> (World, Schedule) {
    let mut w = World::new();
    w.insert_resource(AssetRoot(root.to_path_buf()));
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    (w, velay_sim::schedule())
}

fn spawn(w: &mut World, name: &str, components: Value) -> EntityId {
    let e = w.spawn();
    w.set_name(e, Some(name.into())).unwrap();
    for (c, v) in components.as_object().unwrap() {
        w.set_json(e, c, v.clone()).unwrap();
    }
    e
}

/// A square grid of `n`×`n` quads spanning `size` meters, heights from `h(x, z)`.
fn terrain(n: usize, size: f32, h: impl Fn(f32, f32) -> f32) -> MeshData {
    let mut m = MeshData::default();
    for i in 0..=n {
        for j in 0..=n {
            let (x, z) = (j as f32 / n as f32 * size - size * 0.5, i as f32 / n as f32 * size - size * 0.5);
            m.positions.push([x, h(x, z), z]);
        }
    }
    let row = (n + 1) as u32;
    for i in 0..n as u32 {
        for j in 0..n as u32 {
            let a = i * row + j;
            m.indices.extend_from_slice(&[a, a + row, a + 1, a + 1, a + row, a + row + 1]);
        }
    }
    m
}

fn write_glb(root: &Path, name: &str, mesh: &MeshData) {
    let path = root.join("assets").join(name);
    std::fs::write(&path, velay_assets::glb_from_mesh(mesh)).unwrap();
}

fn pos(w: &World, e: EntityId) -> Vec3 {
    w.get::<Transform>(e).unwrap().translation
}

fn ray_down(w: &World, x: f32, z: f32) -> Option<f32> {
    let ps = w.resource::<PhysicsState>().unwrap();
    ps.ray_cast(Vec3::new(x, 10.0, z), Vec3::NEG_Y, 50.0, None).map(|(_, d)| 10.0 - d)
}

#[test]
fn mesh_from_renderer_loads_the_glb_and_hot_reloads() {
    let root = scratch("reload");
    write_glb(&root, "ground.glb", &terrain(4, 20.0, |_, _| 1.0));
    let (mut w, mut s) = new_world(&root);
    spawn(
        &mut w,
        "ground",
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"asset": "assets/ground.glb"}}, "Collider": {"shape": {"type": "mesh_from_renderer"}}}),
    );
    let ball = spawn(
        &mut w,
        "ball",
        json!({"Transform": {"translation": [3, 4, -2]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}}, "RigidBody": {}}),
    );
    s.run_ticks(&mut w, 240);
    let p = pos(&w, ball);
    assert!((p.y - 1.5).abs() < 0.03, "ball rests on the mesh at y = 1 (not a 1 m box): {p}");
    // Far from the origin, where a fallback 1 m box would not reach.
    let h = ray_down(&w, 8.0, 8.0).expect("the mesh covers the whole 20 m square");
    assert!((h - 1.0).abs() < 1e-4, "ground height {h}");

    // Edit the file: the collider follows within the poll interval.
    write_glb(&root, "ground.glb", &terrain(4, 20.0, |_, _| 2.0));
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    std::fs::File::options().write(true).open(root.join("assets/ground.glb")).unwrap().set_modified(later).unwrap();
    s.run_ticks(&mut w, 31);
    let h = ray_down(&w, 8.0, 8.0).unwrap();
    assert!((h - 2.0).abs() < 1e-4, "collider rebuilt from the edited file, ground height {h}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn auto_collider_on_assets_trimesh_static_hull_dynamic_and_missing_falls_back() {
    let root = scratch("auto");
    write_glb(&root, "crate.glb", &velay_core::mesh::cube(Vec3::splat(2.0)));
    let (mut w, mut s) = new_world(&root);
    spawn(
        &mut w,
        "floor",
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}}, "Collider": {}}),
    );
    // Dynamic + auto on a 2 m cube asset: a convex hull, so it rests with its centre 1 m up.
    let crate_ = spawn(
        &mut w,
        "crate",
        json!({"Transform": {"translation": [0, 3, 0]}, "MeshRenderer": {"mesh": {"asset": "assets/crate.glb"}}, "RigidBody": {}}),
    );
    // Static + auto: the exact triangles.
    spawn(
        &mut w,
        "block",
        json!({"Transform": {"translation": [6, 1, 0]}, "MeshRenderer": {"mesh": {"asset": "assets/crate.glb"}}, "Collider": {}}),
    );
    // A missing file still gets a (1 m) collider instead of failing the world.
    spawn(
        &mut w,
        "ghost",
        json!({"Transform": {"translation": [-6, 0.5, 0]}, "MeshRenderer": {"mesh": {"asset": "assets/missing.glb"}}, "Collider": {}}),
    );
    s.run_ticks(&mut w, 240);
    let p = pos(&w, crate_);
    assert!((p.y - 1.0).abs() < 0.03, "2 m hull rests at y = 1, got {p}");
    let top = ray_down(&w, 6.5, 0.5).unwrap();
    assert!((top - 2.0).abs() < 1e-4, "static block's top at 2 m, got {top}");
    let ghost = ray_down(&w, -6.0, 0.0).unwrap();
    assert!((ghost - 1.0).abs() < 1e-4, "missing asset falls back to a 1 m box, got {ghost}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn character_walks_across_forged_style_terrain() {
    let root = scratch("walk");
    // Rolling ground: gentle bumps everywhere, like a forged garden floor.
    let hill = |x: f32, z: f32| 0.4 * (x * 0.35).sin() * (z * 0.3).cos();
    write_glb(&root, "hill_ground.glb", &terrain(60, 60.0, hill));
    let (mut w, mut s) = new_world(&root);
    spawn(
        &mut w,
        "ground",
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"asset": "assets/hill_ground.glb"}}, "Collider": {"shape": {"type": "mesh_from_renderer"}}}),
    );
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {"translation": [-10, 1.0, -10]}, "CharacterController": {"speed": 2.0, "camera_relative": false}}),
    );
    let mut input = Input::default();
    input.axes.insert("move_x".into(), 0.7);
    input.axes.insert("move_y".into(), -0.7); // north-east-ish: +X, +Z
    w.insert_resource(input);
    let mut last = pos(&w, hero);
    s.run_ticks(&mut w, 30); // land
    for t in 0..600 {
        s.run_ticks(&mut w, 1);
        let p = pos(&w, hero);
        if t > 0 {
            assert!((p - last).length() > 0.01, "stalled on the mesh at tick {t}: {p}");
        }
        let ground = hill(p.x, p.z);
        assert!((p.y - ground).abs() < 0.1, "feet follow the terrain: y {} vs ground {ground} at tick {t}", p.y);
        last = p;
    }
    assert!(last.x > 0.0 && last.z > 0.0, "walked across: {last}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn heightfield_collider() {
    let root = scratch("hf");
    let (mut w, mut s) = new_world(&root);
    // 3x3 grid over 10 m: a ramp rising 2 m along +X.
    let heights: Vec<f32> = (0..3).flat_map(|_| [0.0, 1.0, 2.0]).collect();
    spawn(
        &mut w,
        "terrain",
        json!({"Transform": {}, "Collider": {"shape": {"type": "heightfield", "heights": heights, "rows": 3, "cols": 3, "size": [10, 10]}}}),
    );
    s.run_ticks(&mut w, 1);
    for (x, want) in [(-5.0, 0.0), (0.0, 1.0), (2.5, 1.5), (4.9, 1.98)] {
        let h = ray_down(&w, x, 1.0).unwrap();
        assert!((h - want).abs() < 0.01, "height at x = {x}: {h}, want {want}");
    }
    let _ = std::fs::remove_dir_all(&root);
}
