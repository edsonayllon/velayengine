use serde_json::json;
use velay_core::mesh::MeshData;
use velay_core::ops::apply_batch;
use velay_core::*;

fn ops(v: serde_json::Value) -> Vec<Op> {
    serde_json::from_value(v).unwrap()
}

#[test]
fn spawn_set_patch_remove_by_name() {
    let mut w = World::new();
    apply_batch(
        &mut w,
        &ops(json!([
            {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 4}, "Transform": {"rotation": [-45, 30, 0]}}},
            {"op": "spawn", "name": "crate", "components": {"Transform": {"translation": [0, 0.5, 0]}, "MeshRenderer": {}, "Health": {"hp": 10}}},
            {"op": "patch", "entity": "crate", "component": "Transform", "value": {"scale": 2}},
            {"op": "patch", "entity": "crate", "component": "Health", "value": {"armor": 3}},
        ])),
    )
    .unwrap();
    let c = w.find("crate").unwrap();
    let t = w.get::<Transform>(c).unwrap();
    assert_eq!(t.translation.y, 0.5);
    assert_eq!(t.scale, glam::Vec3::splat(2.0));
    // Dynamic components need no Rust type.
    assert_eq!(w.get_json(c, "Health").unwrap(), json!({"hp": 10, "armor": 3}));
    assert_eq!(w.with_components(&["Health", "Transform"]), vec![c]);
    Op::Remove { entity: "crate".into(), component: "Health".into() }.apply(&mut w).unwrap();
    assert!(w.get_json(c, "Health").is_none());
}

#[test]
fn batch_is_atomic() {
    let mut w = World::new();
    let before = w.hash();
    let err = apply_batch(
        &mut w,
        &ops(json!([
            {"op": "spawn", "name": "a"},
            {"op": "set", "entity": "a", "component": "Transform", "value": {"translation": "not a vector"}},
        ])),
    );
    assert!(err.is_err());
    assert_eq!(w.hash(), before);
    assert_eq!(w.entity_count(), 0);
}

#[test]
fn undo_restores_hash() {
    let mut log = OpLog::new(World::new());
    log.commit("t", &ops(json!([{"op": "spawn", "name": "a", "components": {"Transform": {}}}]))).unwrap();
    let h1 = log.world.hash();
    log.commit(
        "t",
        &ops(json!([
            {"op": "patch", "entity": "a", "component": "Transform", "value": {"translation": [1, 2, 3]}},
            {"op": "despawn", "entity": "a"},
        ])),
    )
    .unwrap();
    assert_ne!(log.world.hash(), h1);
    log.undo("t", 2).unwrap();
    assert_eq!(log.world.hash(), h1);
}

#[test]
fn replay_gives_same_hash() {
    let mut log = OpLog::new(World::new());
    log.commit(
        "t",
        &ops(json!([
            {"op": "spawn", "name": "a", "components": {"Transform": {"translation": [1, 2, 3]}}},
            {"op": "spawn", "name": "b", "components": {"Parent": {"entity": "a"}, "Transform": {}}},
            {"op": "rename", "entity": "a", "name": "root"},
        ])),
    )
    .unwrap();
    let mut replay = World::new();
    for e in &log.entries {
        e.op.apply(&mut replay).unwrap();
    }
    assert_eq!(replay.hash(), log.world.hash());
    // Snapshots round-trip too.
    let mut w2 = World::new();
    w2.load_snapshot(&log.world.snapshot()).unwrap();
    assert_eq!(w2.hash(), log.world.hash());
    let globals = global_transforms(&log.world);
    for (e, m) in &globals {
        assert_eq!(velay_core::global_transform(&log.world, *e), *m);
    }
    let b = log.world.find("b").unwrap();
    assert_eq!(globals[&b].w_axis.truncate(), glam::Vec3::new(1.0, 2.0, 3.0));
}

#[test]
fn branches_merge_and_report_conflicts() {
    let mut trunk = OpLog::new(World::new());
    trunk.commit("t", &ops(json!([{"op": "spawn", "name": "tree", "components": {"Transform": {}}}]))).unwrap();
    let mut a = trunk.fork("a");
    let mut b = trunk.fork("b");
    // Both branches spawn new entities (same ids!) and both edit the tree's Transform.
    a.log
        .commit(
            "a",
            &ops(json!([
                {"op": "spawn", "name": "rock", "components": {"Transform": {"translation": [5, 0, 0]}}},
                {"op": "patch", "entity": "tree", "component": "Transform", "value": {"scale": 2}},
            ])),
        )
        .unwrap();
    b.log
        .commit(
            "b",
            &ops(json!([
                {"op": "spawn", "name": "bush", "components": {"Transform": {}}},
                {"op": "patch", "entity": "bush", "component": "Transform", "value": {"translation": [1, 0, 0]}},
                {"op": "patch", "entity": "tree", "component": "Transform", "value": {"scale": 3}},
            ])),
        )
        .unwrap();
    let ra = trunk.merge(&a, "merge-a");
    assert_eq!(ra.applied, 2);
    assert!(ra.conflicts.is_empty());
    let rb = trunk.merge(&b, "merge-b");
    assert_eq!(rb.applied, 2, "{rb:?}");
    assert_eq!(rb.conflicts.len(), 1);
    let bush = trunk.world.find("bush").unwrap();
    let rock = trunk.world.find("rock").unwrap();
    assert_ne!(bush, rock);
    assert_eq!(trunk.world.get::<Transform>(bush).unwrap().translation.x, 1.0);
    let tree = trunk.world.find("tree").unwrap();
    assert_eq!(trunk.world.get::<Transform>(tree).unwrap().scale.x, 2.0);
}

#[test]
fn primitives_wind_outward() {
    let shapes = [
        Primitive::Cube { size: [1.0; 3] },
        Primitive::Sphere { radius: 0.5 },
        Primitive::Cylinder { radius: 0.5, height: 1.0 },
        Primitive::Cone { radius: 0.5, height: 1.0 },
        Primitive::Capsule { radius: 0.25, height: 1.0 },
        Primitive::Torus { radius: 0.5, tube: 0.15 },
        Primitive::Plane { size: [1.0, 1.0] },
    ];
    for s in shapes {
        let m = MeshData::from_primitive(&s);
        let mut bad = 0;
        for t in m.indices.as_chunks::<3>().0 {
            let p = |i: u32| glam::Vec3::from_array(m.positions[i as usize]);
            let face = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
            if face.length_squared() < 1e-12 {
                continue;
            }
            let n = glam::Vec3::from_array(m.normals[t[0] as usize]);
            if face.dot(n) < 0.0 {
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "{s:?} has {bad} inward triangles");
    }
}

#[test]
fn schedule_insertion_order() {
    let mut s = Schedule::new();
    s.add("a", |_| {}).add("c", |_| {});
    s.add_before("c", "b", |_| {}).add_after("c", "d", |_| {}).add_before("missing", "e", |_| {});
    assert_eq!(s.names(), ["a", "b", "c", "d", "e"]);
    assert!(s.remove("e"));
    assert_eq!(s.names(), ["a", "b", "c", "d"]);
}

#[test]
fn shared_resources_survive_clone() {
    #[derive(Clone)]
    struct Data(std::sync::Arc<Vec<u32>>);
    struct Cache;
    let mut w = World::new();
    w.insert_shared_resource(Data(std::sync::Arc::new(vec![1, 2, 3])));
    w.insert_resource(Cache);
    let c = w.clone();
    assert_eq!(c.resource::<Data>().unwrap().0.len(), 3);
    assert!(c.resource::<Cache>().is_none());
}
