//! Levels that come into the world and go again.

use glam::Vec3;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use velay_core::{AssetRoot, EntityId, Input, Schedule, Time, Transform, World, place_of};
use velay_sim::LevelInstance;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("velay_levels_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("assets")).unwrap();
    d
}

fn write(root: &Path, name: &str, level: Value) {
    std::fs::write(root.join("assets").join(name), level.to_string()).unwrap();
}

fn house() -> Value {
    json!({"entities": [
        {"name": "wall", "components": {"Transform": {"translation": [0, 1, 0]}, "Collider": {}}},
        {"name": "door", "parent": "wall", "components": {"Transform": {"translation": [1, 0, 0]}}},
        {"name": "watcher", "components": {"Transform": {}, "LookAt": {"target": "door"}, "ParticleEmitter": {"surface_of": "wall"}}},
        {"components": {"Transform": {"translation": [0, 0, 5]}, "Tags": ["stone"]}}
    ]})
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

fn own(w: &World, e: EntityId) -> LevelInstance {
    w.get::<LevelInstance>(e).unwrap()
}

#[test]
fn a_level_stands_in_two_places_under_names_of_their_own() {
    let root = scratch("two");
    write(&root, "house.json", house());
    let (mut w, mut s) = new_world(&root);
    for (n, x) in [("north", 0.0), ("south", 50.0)] {
        let place = json!({"Transform": {"translation": [x, 0, 0], "scale": 2}, "LevelInstance": {"level": "assets/house.json"}});
        spawn(&mut w, n, place);
    }
    s.step(&mut w);
    let watcher = w.find("south/watcher").unwrap();
    assert_eq!(w.get::<velay_core::ParticleEmitter>(watcher).unwrap().surface_of, "south/wall");
    assert_eq!(w.entity_count(), 10);
    let door = w.find("south/door").unwrap();
    assert!(place_of(&w, door).w_axis.truncate().distance(Vec3::new(52.0, 2.0, 0.0)) < 1e-4);
    let look: Value = w.components_json(w.find("south/watcher").unwrap())["LookAt"].clone();
    assert_eq!(look["target"], "south/door", "its names mean its own things");
    // Turned off, all of it goes; removed, too.
    let north = w.find("north").unwrap();
    w.insert(north, LevelInstance { loaded: false, ..own(&w, north) });
    s.step(&mut w);
    assert_eq!((w.entity_count(), w.find("north/wall")), (6, None));
    w.despawn(w.find("south").unwrap());
    s.step(&mut w);
    assert_eq!(w.entity_count(), 1);
}

/// Guards think of their own gate, not of one in another level or of none at all.
#[test]
fn the_minds_in_a_level_know_its_things_by_their_new_names() {
    let root = scratch("minds");
    let tree = json!({"sequence": [
        {"remember": {"post": "gate", "mood": "calm"}},
        {"check": {"memory": "gate", "value": "calm"}},
        {"patrol": {"points": ["gate", [1, 0, 0], "$home"]}},
        {"move_to": {"to": "gate", "face": "mira"}},
        {"face": "gate"}, {"emit": {"event": "gate"}}, {"despawn": "gate"}]});
    let guard = json!({
        "NavAgent": {"target": "gate", "face": "gate"},
        "Senses": {"notices": ["player", "gate"]},
        "Brain": {"like": "gate", "memory": {"gate": "gate"}, "tree": tree}});
    let level = json!({"entities": [
        {"name": "gate", "components": {"Transform": {}}}, {"name": "guard", "components": guard}]});
    write(&root, "camp.json", level);
    let (mut w, mut s) = new_world(&root);
    spawn(&mut w, "camp", json!({"Transform": {}, "LevelInstance": {"level": "assets/camp.json"}}));
    s.step(&mut w);
    let own = w.components_json(w.find("camp/guard").unwrap());
    assert_eq!(own["NavAgent"], json!({"target": "camp/gate", "face": "camp/gate"}));
    assert_eq!(own["Senses"]["notices"], json!(["player", "camp/gate"]));
    let brain = &own["Brain"];
    assert_eq!((&brain["like"], &brain["memory"]), (&json!("camp/gate"), &json!({"gate": "camp/gate"})));
    let steps = &brain["tree"]["sequence"];
    assert_eq!(steps[0]["remember"], json!({"post": "camp/gate", "mood": "calm"}));
    assert_eq!(steps[1]["check"]["memory"], "gate", "a name it remembers by stays");
    assert_eq!(steps[2]["patrol"]["points"], json!(["camp/gate", [1, 0, 0], "$home"]));
    assert_eq!(steps[3]["move_to"], json!({"to": "camp/gate", "face": "mira"}));
    assert_eq!((&steps[4]["face"], &steps[6]["despawn"]), (&json!("camp/gate"), &json!("camp/gate")));
    assert_eq!(steps[5]["emit"]["event"], "gate");
}

#[test]
fn levels_come_as_the_camera_nears_and_go_behind_it() {
    let root = scratch("near");
    write(&root, "house.json", house());
    let (mut w, mut s) = new_world(&root);
    let camera = spawn(&mut w, "camera", json!({"Transform": {}, "Camera": {}}));
    let near = json!({"level": "assets/house.json", "near": 20, "size": [10, 10]});
    for i in 0..6 {
        let x = i as f32 * 40.0;
        spawn(&mut w, &format!("cell{i}"), json!({"Transform": {"translation": [x, 0, 0]}, "LevelInstance": near}));
    }
    let here = |w: &World| (0..6).filter(|i| w.find(&format!("cell{i}/wall")).is_some()).collect::<Vec<_>>();
    s.step(&mut w);
    assert_eq!(here(&w), [0]);
    let mut go = |w: &mut World, x: f32| {
        w.insert(camera, Transform { translation: Vec3::new(x, 0.0, 0.0), ..Default::default() });
        s.run_ticks(w, 3);
    };
    go(&mut w, 20.0);
    assert_eq!(here(&w), [0, 1], "both are 15 m from their edge");
    // 23 m from the first one's edge: past where it comes, not yet where it goes.
    go(&mut w, 28.0);
    assert_eq!(here(&w), [0, 1]);
    go(&mut w, 31.0);
    assert_eq!(here(&w), [1]);
    go(&mut w, 200.0);
    assert_eq!(here(&w), [5]);
    let kinds: Vec<String> = velay_sim::drain_events(&mut w).into_iter().map(|e| e.kind).collect();
    assert_eq!(kinds.iter().filter(|k| *k == "level_came").count(), 3);
    assert_eq!(kinds.iter().filter(|k| *k == "level_left").count(), 2);
}

#[test]
fn a_level_that_can_not_be_says_why_and_leaves_nothing_behind() {
    let root = scratch("bad");
    write(
        &root,
        "inside.json",
        json!({"entities": [
        {"name": "same", "components": {"LevelInstance": {"level": "assets/inside.json"}}}]}),
    );
    write(
        &root,
        "torn.json",
        json!({"entities": [
        {"name": "a", "components": {}}, {"name": "b", "parent": "nobody", "components": {}}]}),
    );
    let (mut w, mut s) = new_world(&root);
    for (n, says) in [("missing", "can't read"), ("torn", "nobody"), ("inside", "")] {
        let e = spawn(&mut w, n, json!({"Transform": {}, "LevelInstance": {"level": format!("assets/{n}.json")}}));
        s.run_ticks(&mut w, 40);
        if says.is_empty() {
            assert_eq!(w.entity_count(), 2, "a level that holds itself is there once");
            let why = own(&w, w.find("inside/same").unwrap()).error.unwrap();
            assert!(why.contains("holds itself"), "{why}");
        } else {
            assert!(own(&w, e).error.unwrap().contains(says));
            assert_eq!(w.entity_count(), 1);
            w.despawn(e);
        }
    }
    // Put right, a file is read again.
    let e = spawn(&mut w, "late", json!({"Transform": {}, "LevelInstance": {"level": "assets/late.json"}}));
    s.run_ticks(&mut w, 5);
    assert!(own(&w, e).error.is_some());
    write(&root, "late.json", house());
    s.run_ticks(&mut w, 40);
    assert!(own(&w, e).error.is_none() && w.find("late/door").is_some());
}

#[test]
fn levels_come_the_same_way_every_time() {
    let root = scratch("same");
    write(&root, "house.json", house());
    let run = || {
        let (mut w, mut s) = new_world(&root);
        let c = spawn(&mut w, "camera", json!({"Transform": {}, "Camera": {}}));
        for i in 0..5 {
            let place = json!({"Transform": {"translation": [i * 15, 0, 0]},
                "LevelInstance": {"level": "assets/house.json", "near": 30}});
            spawn(&mut w, &format!("n{i}"), place);
        }
        for t in 0..120 {
            w.insert(c, Transform { translation: Vec3::X * t as f32 * 0.8, ..Default::default() });
            s.step(&mut w);
        }
        w.hash()
    };
    assert_eq!(run(), run());
}

#[test]
fn a_square_is_there_for_someone_high_above_it() {
    let root = scratch("high");
    write(&root, "house.json", house());
    let (mut w, mut s) = new_world(&root);
    spawn(&mut w, "camera", json!({"Transform": {"translation": [0, 300, 0]}, "Camera": {}}));
    for (n, size) in [("square", 20), ("place", 0)] {
        let own = json!({"level": "assets/house.json", "near": 50, "size": [size, size]});
        spawn(&mut w, n, json!({"Transform": {}, "LevelInstance": own}));
    }
    s.step(&mut w);
    assert!(w.find("square/wall").is_some() && w.find("place/wall").is_none());
}

#[test]
fn what_names_or_holds_another_means_its_own_in_a_level() {
    let root = scratch("refs");
    let (mut w, mut s) = new_world(&root);
    let body = spawn(&mut w, "body", json!({"Transform": {}}));
    let skin = spawn(&mut w, "skin", json!({"Transform": {}, "Squash": {"of": "body"}}));
    let mist = spawn(&mut w, "mist", json!({"Transform": {}, "Mist": {"space": body.0}}));
    let moss =
        spawn(&mut w, "moss", json!({"Transform": {}, "Scatter": {"near": [{"scatter": "body", "metres": [0, 3]}]}}));
    let level = velay_sim::levels::Level::of(&w, &[body, skin, mist, moss], Vec3::ZERO);
    write(&root, "hero.json", serde_json::to_value(&level).unwrap());
    let outside = velay_sim::levels::id_in("Mist", &w.components_json(mist)["Mist"]);
    assert_eq!(outside, Some(body));
    for e in [body, skin, mist, moss] {
        w.despawn(e);
    }
    spawn(&mut w, "hero", json!({"Transform": {}, "LevelInstance": {"level": "assets/hero.json"}}));
    s.step(&mut w);
    let own = |n: &str, c: &str| w.components_json(w.find(n).unwrap())[c].clone();
    assert_eq!(own("hero/skin", "Squash")["of"], "hero/body");
    assert_eq!(own("hero/moss", "Scatter")["near"][0]["scatter"], "hero/body");
    assert_eq!(own("hero/mist", "Mist")["space"], json!(w.find("hero/body").unwrap()));
}

#[test]
fn a_car_in_a_level_has_its_own_wheels_and_a_broken_crate_goes_with_it() {
    let root = scratch("car");
    let level = json!({"entities": [
        {"name": "car", "components": {"Transform": {}, "Vehicle": {"wheels": [{"shown": "wheel"}]}}},
        {"name": "wheel", "parent": "car", "components": {"Transform": {}}},
        {"name": "crate", "components": {"Transform": {}, "Collider": {}, "Breakable": {"broken": true, "lasts": 0, "inside": [1, 1, 1]},
            "MeshRenderer": {"mesh": {"shape": "cube"}}}}]});
    write(&root, "street.json", level);
    let (mut w, mut s) = new_world(&root);
    let street = spawn(&mut w, "street", json!({"Transform": {}, "LevelInstance": {"level": "assets/street.json"}}));
    s.step(&mut w);
    s.step(&mut w);
    let car = w.get::<velay_sim::Vehicle>(w.find("street/car").unwrap()).unwrap();
    assert_eq!(car.wheels[0].shown, "street/wheel");
    assert!(w.find("street/crate").is_none() && w.entity_count() > 10, "the crate is in pieces");
    w.insert(street, LevelInstance { loaded: false, ..own(&w, street) });
    s.step(&mut w);
    assert_eq!(w.entity_count(), 1, "which are part of the level too");
}

#[test]
fn a_layers_levels_are_there_only_while_it_is_on() {
    let root = scratch("layers");
    write(&root, "market.json", house());
    let (mut w, mut s) = new_world(&root);
    let market = spawn(
        &mut w,
        "market",
        json!({"Transform": {}, "LevelInstance": {"level": "assets/market.json", "layer": "day"}}),
    );
    s.step(&mut w);
    assert!(w.find("market/wall").is_none() && own(&w, market).error.is_none());
    let layers = spawn(&mut w, "layers", json!({"Layers": {"active": ["night", "day"]}}));
    s.step(&mut w);
    assert!(w.find("market/wall").is_some());
    w.set_json(layers, "Layers", json!({"active": ["night"]})).unwrap();
    s.step(&mut w);
    assert!(w.find("market/wall").is_none());
}

#[test]
fn a_large_level_comes_in_a_share_at_a_time_and_what_moves_last() {
    let root = scratch("share");
    let mut things: Vec<Value> = vec![
        json!({"name": "crate", "components": {"RigidBody": {}, "Collider": {}, "Transform": {"translation": [0, 1, 0]}}}),
    ];
    for i in 0..25 {
        things.push(json!({"name": format!("slab{i}"), "components": {"Collider": {}, "LookAt": {"target": "crate"}}}));
    }
    write(&root, "yard.json", json!({"entities": things}));
    let play = || {
        let (mut w, mut s) = new_world(&root);
        let place = json!({"Transform": {}, "LevelInstance": {"level": "assets/yard.json", "a_tick": 10}});
        let yard = spawn(&mut w, "yard", place);
        let mut seen = Vec::new();
        for _ in 0..4 {
            s.step(&mut w);
            let filled = w.view::<velay_sim::LookAt>().entities().len();
            seen.push((
                filled,
                w.has::<velay_sim::RigidBody>(w.find("yard/crate").unwrap()),
                own(&w, yard).shown.clone(),
            ));
        }
        (seen, w.hash(), yard, w, s)
    };
    let (seen, hash, yard, mut w, mut s) = play();
    let there = "assets/yard.json".to_string();
    assert_eq!(
        seen,
        [(10, false, String::new()), (20, false, String::new()), (25, false, String::new()), (25, true, there)]
    );
    assert!(!w.has::<velay_sim::Arriving>(yard));
    assert_eq!(play().1, hash);
    // Taken out half way, nothing of it stays.
    let second =
        spawn(&mut w, "second", json!({"Transform": {}, "LevelInstance": {"level": "assets/yard.json", "a_tick": 5}}));
    s.step(&mut w);
    assert!(w.find("second/slab3").is_some() && w.has::<velay_sim::Arriving>(second));
    let was = own(&w, second);
    w.insert(second, LevelInstance { loaded: false, ..was });
    s.step(&mut w);
    assert!(w.find("second/slab3").is_none() && !w.has::<velay_sim::Arriving>(second));
}

#[test]
fn a_level_is_read_before_it_is_near_enough_and_its_meshes_are_told_of() {
    let root = scratch("ahead");
    write(
        &root,
        "far.json",
        json!({"entities": [
            {"name": "rock", "components": {"MeshRenderer": {"mesh": {"asset": "assets/rock.glb"}}}}
        ]}),
    );
    let (mut w, mut s) = new_world(&root);
    spawn(&mut w, "camera", json!({"Transform": {}, "Camera": {}}));
    spawn(
        &mut w,
        "far",
        json!({"Transform": {"translation": [15, 0, 0]}, "LevelInstance": {"level": "assets/far.json", "near": 10}}),
    );
    spawn(
        &mut w,
        "farther",
        json!({"Transform": {"translation": [95, 0, 0]}, "LevelInstance": {"level": "assets/none.json", "near": 10}}),
    );
    let coming = |w: &World| w.resource::<velay_core::Coming>().map(|c| c.meshes.to_vec()).unwrap_or_default();
    for _ in 0..200 {
        s.step(&mut w);
        if !coming(&w).is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(coming(&w), ["assets/rock.glb"]);
    assert!(w.find("far/rock").is_none());
}
