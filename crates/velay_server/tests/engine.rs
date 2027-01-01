use serde_json::json;
use velay_core::Game;
use velay_server::{Engine, Project};

fn engine(name: &str) -> (Engine, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("velay_engine_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let p = Project::create(&dir, "t").unwrap();
    (Engine::new(Game::empty(), Some(p)).unwrap(), dir)
}

#[test]
fn ops_persist_and_reload() {
    let (e, dir) = engine("persist");
    e.call(
        "world.apply_ops",
        json!({"ops": [{"op": "spawn", "name": "a", "components": {"Transform": {"translation": [1, 2, 3]}}}]}),
    )
    .unwrap();
    let hash = e.trunk().world.hash();
    // world.json is written in the background; the op log alone must be enough to reload.
    let reloaded = Engine::new(Game::empty(), Some(Project::open(&dir).unwrap())).unwrap();
    assert_eq!(reloaded.trunk().world.hash(), hash);
    assert_eq!(reloaded.trunk().head(), 2, "op numbering continues after reload");
    drop(reloaded);

    // After a flush, world.json records its head and nothing is replayed twice.
    e.call("world.apply_ops", json!({"ops": [{"op": "spawn", "name": "b"}]})).unwrap();
    e.flush().unwrap();
    e.call(
        "world.apply_ops",
        json!({"ops": [{"op": "patch", "entity": "a", "component": "Transform", "value": {"translation": [4, 5, 6]}}]}),
    )
    .unwrap();
    let hash = e.trunk().world.hash();
    drop(e);
    let reloaded = Engine::new(Game::empty(), Some(Project::open(&dir).unwrap())).unwrap();
    assert_eq!(reloaded.trunk().world.hash(), hash);
    assert_eq!(reloaded.trunk().head(), 4);
}

#[test]
fn tools_cover_every_dispatch() {
    let (e, _) = engine("tools");
    let tools = e.call("engine.tools", json!({})).unwrap();
    let names: Vec<&str> = tools.as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    for n in names.iter().filter(|n| !n.starts_with("forge.")) {
        // Every listed method dispatches (it may fail on params, but never as unknown).
        if let Err(err) = e.call(n, json!({"__probe": true})) {
            assert!(!format!("{err:#}").contains("unknown method"), "{n} is listed but not dispatched");
        }
    }
    for n in [
        "world.apply_ops",
        "world.query",
        "view.capture",
        "sim.step",
        "world.merge",
        "playtest.run",
        "view.record",
        "view.compare",
        "code.build",
        "code.reload",
        "perf.stats",
        "perf.frames",
        "physics.debug",
    ] {
        assert!(names.contains(&n), "{n} missing from engine.tools");
    }
    for t in tools.as_array().unwrap() {
        assert!(t["inputSchema"]["type"] == "object", "{} needs an object schema", t["name"]);
    }
}

#[test]
fn branches_and_sessions() {
    let (e, _) = engine("branches");
    e.call("world.apply_ops", json!({"ops": [{"op": "spawn", "name": "a", "components": {"Transform": {}}}]})).unwrap();
    e.call("world.branch", json!({"name": "agent1"})).unwrap();
    e.call("world.apply_ops", json!({"branch": "agent1", "ops": [{"op": "spawn", "name": "b"}]})).unwrap();
    assert!(e.trunk().world.find("b").is_none());
    let r = e.call("world.merge", json!({"name": "agent1"})).unwrap();
    assert_eq!(r["applied"], 1);
    assert!(e.trunk().world.find("b").is_some());
    let r = e.call("sim.step", json!({"ticks": 120})).unwrap();
    assert_eq!(r["tick"], 120);
    let err = e.call("world.query", json!({"entities": ["nobody"]})).unwrap_err();
    assert!(format!("{err:#}").contains("nobody"));
    let err = e.call("world.apply_ops", json!({"branch": "gone", "ops": []})).unwrap_err();
    assert!(format!("{err:#}").contains("world_branch"), "errors say how to fix them: {err:#}");
}

#[test]
fn kept_branch_does_not_replay_merged_ops() {
    let (e, _) = engine("keep");
    e.call("world.branch", json!({"name": "a"})).unwrap();
    e.call("world.apply_ops", json!({"branch": "a", "ops": [{"op": "spawn", "name": "x"}]})).unwrap();
    assert_eq!(e.call("world.merge", json!({"name": "a", "keep": true})).unwrap()["applied"], 1);
    e.call("world.apply_ops", json!({"branch": "a", "ops": [{"op": "spawn", "name": "y"}]})).unwrap();
    assert_eq!(e.call("world.merge", json!({"name": "a"})).unwrap()["applied"], 1);
    assert_eq!(e.trunk().world.entity_count(), 2);
}

#[test]
fn stats_track_latency() {
    let (e, _) = engine("stats");
    for _ in 0..10 {
        e.call("world.query", json!({})).unwrap();
    }
    let s = e.call("perf.stats", json!({})).unwrap();
    assert_eq!(s["methods"]["world.query"]["count"], 10);
    assert!(s["methods"]["world.query"]["p99_ms"].as_f64().is_some());
    let st = e.call("engine.status", json!({})).unwrap();
    assert!(st.get("gpu").is_some() && st.get("last_capture_ms").is_some());
}

#[test]
fn forged_models_come_back_with_a_lookdev_sheet_and_measures() {
    let (e, _) = engine("lookdev");
    let model = json!({
        "name": "post",
        "resolution": 24,
        "parts": [
            {"sdf": {"type": "round_box", "size": [0.3, 1.2, 0.3], "radius": 0.03}, "transform": {"translate": [0, 0.6, 0]}},
            {"sdf": {"type": "sphere", "radius": 0.2}, "transform": {"translate": [0, 1.35, 0]}}
        ]
    });
    let r = e.call("forge.model", model.clone()).unwrap();
    let m = &r["measures"];
    assert!((m["height"].as_f64().unwrap() - 1.55).abs() < 0.05, "{m}");
    assert_eq!(m["parts"].as_array().unwrap().len(), 2, "{m}");
    match r.get("images") {
        Some(images) => {
            let png = base64::Engine::decode(
                &base64::engine::general_purpose::STANDARD,
                images[0]["png_base64"].as_str().unwrap(),
            )
            .unwrap();
            let img = image::load_from_memory(&png).unwrap();
            assert_eq!(img.width(), 1200);
            assert_eq!(images[0]["kind"], "lookdev");
        }
        // No GPU here: the measures still come, with the reason the picture didn't.
        None => assert!(r["preview_error"].as_str().unwrap().contains("GPU"), "{r}"),
    }

    // Opting out skips the sheet and the measures.
    let mut q = model.clone();
    q["preview"] = json!(false);
    let quiet = e.call("forge.model", q).unwrap();
    assert_eq!(quiet["cached"], true, "preview must not change the cache key");
    assert!(quiet.get("images").is_none() && quiet.get("measures").is_none());

    // Any project asset on demand.
    let p = e.call("forge.preview", json!({"name": "post", "width": 600})).unwrap();
    assert_eq!(p["path"], "assets/forge/post.glb");
    assert!(p["measures"]["triangles"].as_u64().unwrap() > 0);
    let err = e.call("forge.preview", json!({"name": "nope"})).unwrap_err();
    assert!(format!("{err:#}").contains("no asset at"), "{err:#}");
}

/// A live game copies its world for tools only while one is reading it: a read keeps it copying
/// for seconds, but a change asks for no more than the one copy its ops are checked against.
/// (Five seconds of copies after each change cost an iPhone enough frames to lose 120.)
#[test]
fn a_change_to_a_live_game_wants_one_copy_not_seconds_of_them() {
    let (e, _dir) = engine("want_once");
    let e = std::sync::Arc::new(e);
    let mut world = velay_core::World::new();
    let g = world.spawn();
    world.set_name(g, Some("Game".into())).unwrap();
    let link = e.attach_live("device", &world).unwrap();
    assert!(!link.wanted());

    e.call("world.apply_ops", json!({"session": "device", "ops": [{"op": "spawn", "name": "dev_touch"}]})).unwrap();
    // The game copies once for it (here, after the call gave up waiting), and then no more.
    assert!(link.wanted(), "a change must get the copy its ops are checked against");
    link.publish(&world);
    assert!(!link.wanted(), "a change still had the game copying its world after one copy");

    e.call("world.query", json!({"session": "device", "entities": ["Game"]})).unwrap();
    assert!(link.wanted(), "a read must keep the game copying for the reader");
    // A change while a reader is at work doesn't cut the reader's copies short.
    e.call("world.apply_ops", json!({"session": "device", "ops": [{"op": "spawn", "name": "other"}]})).unwrap();
    assert!(link.wanted());
}

/// `light.bake` finds the volume, leaves out what moves, writes the file and points the volume at
/// it, on the trunk by an op that is logged and on a branch in a file of its own.
#[test]
fn light_bake_writes_the_light_and_points_the_volume_at_it() {
    let (e, dir) = engine("bake");
    let cube = |name: &str, extra: serde_json::Value| {
        let mut c = json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "cube"}}});
        c.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        json!({"op": "spawn", "name": name, "components": c})
    };
    let missing = e.call("light.bake", json!({})).unwrap_err();
    assert!(format!("{missing:#}").contains("no LightProbes"), "{missing:#}");
    e.call(
        "world.apply_ops",
        json!({"ops": [
            cube("floor", json!({"RigidBody": {"kind": "fixed"}})),
            cube("crate", json!({"RigidBody": {}})),
            cube("lid", json!({"Parent": {"entity": "crate"}})),
            cube("door", json!({"Tags": ["no_bake"]})),
            cube("guard", json!({"NavAgent": {}})),
            {"op": "spawn", "name": "curtain", "components": {"Transform": {}, "Cloth": {}}},
            {"op": "spawn", "name": "bounce", "components": {"Transform": {"translation": [0, 1, 0]}, "LightProbes": {"size": [4, 2, 4], "spacing": 2}}}
        ]}),
    )
    .unwrap();
    let r = e.call("light.bake", json!({"rays": 64})).unwrap();
    assert_eq!(r["asset"], "assets/probes/bounce.probes");
    assert_eq!(r["counts"], json!([3, 2, 3]));
    let mut out: Vec<&str> = r["left_out"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    out.sort();
    assert_eq!(out, ["crate", "curtain", "door", "guard", "lid"]);
    assert!(dir.join("assets/probes/bounce.probes").exists());
    let set = |e: &Engine| {
        let w = &e.trunk().world;
        w.get::<velay_core::LightProbes>(w.find("bounce").unwrap()).unwrap().asset
    };
    assert_eq!(set(&e), "assets/probes/bounce.probes");
    e.call("world.branch", json!({"name": "dusk"})).unwrap();
    let r = e.call("light.bake", json!({"rays": 64, "branch": "dusk", "entity": "bounce"})).unwrap();
    assert_eq!(r["asset"], "assets/probes/bounce-dusk.probes");
    assert_eq!(set(&e), "assets/probes/bounce.probes");
    std::fs::remove_dir_all(&dir).ok();
}

/// It bakes every `LightMap` as well, or one alone, and won't bake light onto what moves.
#[test]
fn light_bake_lays_light_onto_what_asks_for_it() {
    let (e, dir) = engine("bake_maps");
    let thing = |name: &str, extra: serde_json::Value| {
        let mut c = json!({"Transform": {}, "LightMap": {"texels": 2}, "MeshRenderer": {"mesh": {"shape": "cube"}}});
        c.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        json!({"op": "spawn", "name": name, "components": c})
    };
    e.call("world.apply_ops", json!({"ops": [thing("shelf", json!({})), thing("bench", json!({}))]})).unwrap();
    let r = e.call("light.bake", json!({"rays": 16})).unwrap();
    let maps = r["maps"].as_array().unwrap();
    assert_eq!(maps.len(), 2, "{r}");
    assert!(r.get("probes").is_none(), "{r}");
    for name in ["shelf", "bench"] {
        let asset = format!("assets/lightmaps/{name}.light");
        assert!(maps.iter().any(|m| m["entity"] == name && m["asset"] == asset.as_str()), "{r}");
        let w = &e.trunk().world;
        assert_eq!(w.get::<velay_core::LightMap>(w.find(name).unwrap()).unwrap().asset, asset);
        velay_render::LightMapFile::from_bytes(&std::fs::read(dir.join(asset)).unwrap()).unwrap();
    }
    let r = e.call("light.bake", json!({"rays": 16, "entity": "shelf"})).unwrap();
    assert_eq!(r["maps"].as_array().unwrap().len(), 1, "{r}");
    e.call("world.apply_ops", json!({"ops": [thing("cart", json!({"RigidBody": {}}))]})).unwrap();
    let why = e.call("light.bake", json!({"rays": 16})).unwrap_err().to_string();
    assert!(why.contains("cart moves"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}

/// `view.trace` returns the true picture and the game's own, and says what it couldn't trace.
#[test]
fn view_trace_shows_the_scene_as_light_would() {
    let (e, dir) = engine("trace");
    if velay_render::Gpu::headless().is_err() {
        return;
    }
    let ball = json!({"mesh": {"shape": "sphere"}, "material": {"surface": {"cover": {"amount": 1}}}});
    e.call(
        "world.apply_ops",
        json!({"ops": [
            {"op": "spawn", "name": "floor", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [9, 9]}}}},
            {"op": "spawn", "name": "snowball", "components": {"Transform": {"translation": [0, 1, 0]}, "MeshRenderer": ball}}
        ]}),
    )
    .unwrap();
    let from = json!([{"eye": [0, 2, 6], "target": [0, 0.5, 0]}]);
    let r = e.call("view.trace", json!({"cameras": from, "width": 64, "height": 48, "samples": 9})).unwrap();
    assert_eq!((&r["samples"], &r["simplified"]), (&json!(9), &json!(["snowball"])));
    let images = r["images"].as_array().unwrap();
    assert_eq!((images.len(), &images[0]["what"]), (2, &json!("traced")));
    assert!(r["differs_by"].as_f64().unwrap() < 0.3 && images[0]["brightness"].as_f64().unwrap() > 0.2, "{r}");
    let long = json!({"cameras": from, "width": 200, "height": 100, "samples": 4096, "seconds": 0.01, "beside": false});
    let r = e.call("view.trace", long).unwrap();
    assert!(r["samples"].as_u64().unwrap() < 4096 && r["stopped_early"].is_string(), "{r}");
    assert_eq!(r["images"].as_array().unwrap().len(), 1);
    let none = e.call("view.trace", json!({"samples": 0})).unwrap_err();
    assert!(format!("{none:#}").contains("samples is 0"), "{none:#}");
    // A game on a device has no project, only the folder its files were unpacked in.
    let bundle = dir.join("bundle");
    std::fs::create_dir_all(&bundle).unwrap();
    image::RgbaImage::from_pixel(4, 4, image::Rgba([200, 40, 40, 255])).save(bundle.join("red.png")).unwrap();
    let e = Engine::with_assets(velay_core::Game::empty(), bundle).unwrap();
    let wall = json!({"mesh": {"shape": "cube"}, "material": {"texture": "red.png"}});
    e.call("world.apply_ops", json!({"ops": [{"op": "spawn", "components": {"Transform": {}, "MeshRenderer": wall}}]}))
        .unwrap();
    e.call("view.trace", json!({"cameras": from, "width": 32, "height": 24, "samples": 1, "beside": false})).unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// `reflection.bake` looks around from every probe, leaves out what moves, and points each at its file.
#[test]
fn reflection_bake_writes_what_each_probe_sees() {
    let (e, dir) = engine("mirror");
    let none = e.call("reflection.bake", json!({})).unwrap_err();
    assert!(format!("{none:#}").contains("no ReflectionProbe"), "{none:#}");
    let cube = json!({"Transform": {"translation": [0, 0, -3]}, "MeshRenderer": {"mesh": {"shape": "cube"}}});
    let mut crate_ = cube.clone();
    crate_["RigidBody"] = json!({});
    let probe = |x: f32| json!({"Transform": {"translation": [x, 0, 0]}, "ReflectionProbe": {"size": [4, 3, 8]}});
    e.call(
        "world.apply_ops",
        json!({"ops": [
            {"op": "spawn", "name": "wall", "components": cube},
            {"op": "spawn", "name": "crate", "components": crate_},
            {"op": "spawn", "name": "curtain", "components": {"Transform": {}, "Cloth": {}}},
            {"op": "spawn", "name": "mud", "components": {"Transform": {}, "Parent": {"entity": "crate"}, "Decal": {}}},
            {"op": "spawn", "name": "hall", "components": probe(0.0)},
            {"op": "spawn", "name": "attic", "components": probe(9.0)}
        ]}),
    )
    .unwrap();
    let r = match e.call("reflection.bake", json!({})) {
        Err(err) if format!("{err:#}").contains("no GPU") => return,
        r => r.unwrap(),
    };
    assert_eq!(r["left_out"], json!(["crate", "curtain", "mud"]));
    assert_eq!(r["baked"].as_array().unwrap().len(), 2, "{r}");
    let asset = |n: &str| {
        let w = &e.trunk().world;
        w.get::<velay_core::ReflectionProbe>(w.find(n).unwrap()).unwrap().asset
    };
    assert_eq!(
        (asset("hall").as_str(), asset("attic").as_str()),
        ("assets/reflections/hall.mirror", "assets/reflections/attic.mirror")
    );
    assert!(dir.join("assets/reflections/hall.mirror").exists());
    // Names that lose their letters on the way to a file still get a file each.
    e.call(
        "world.apply_ops",
        json!({"ops": [
            {"op": "spawn", "name": "厨房", "components": probe(20.0)},
            {"op": "spawn", "name": "客厅", "components": probe(30.0)},
            {"op": "spawn", "name": "Attic", "components": probe(40.0)}
        ]}),
    )
    .unwrap();
    e.call("reflection.bake", json!({})).unwrap();
    assert_ne!(asset("厨房"), asset("客厅"));
    assert!(!asset("attic").eq_ignore_ascii_case(&asset("Attic")), "one file on a Mac's disk");
    // A room with a part missing isn't baked as if it had none.
    let lost = json!({"Transform": {}, "MeshRenderer": {"mesh": {"asset": "assets/lost.glb"}}});
    e.call("world.apply_ops", json!({"ops": [{"op": "spawn", "name": "lost", "components": lost}]})).unwrap();
    let err = e.call("reflection.bake", json!({"entity": "attic"})).unwrap_err();
    assert!(format!("{err:#}").contains("assets/lost.glb"), "{err:#}");
    e.call("world.apply_ops", json!({"ops": [{"op": "despawn", "entity": "lost"}]})).unwrap();
    let bad = e.call("world.apply_ops", json!({"ops": [{"op": "patch", "entity": "hall", "component": "ReflectionProbe", "value": {"size": [4, 0, 4]}}]}));
    bad.unwrap();
    let err = e.call("reflection.bake", json!({"entity": "hall"})).unwrap_err();
    assert!(format!("{err:#}").contains("above 0"), "{err:#}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A small street of three houses, a sun, a camera that looks at one of them, and a player.
fn street(e: &Engine) {
    let house =
        |n: &str, x: f32| json!({"op": "spawn", "name": n, "components": {"Transform": {"translation": [x, 0, 0]}}});
    e.call(
        "world.apply_ops",
        json!({"ops": [
            house("first", 10.0), house("second", 90.0), house("third", 170.0),
            {"op": "spawn", "name": "door", "components": {"Transform": {"translation": [1, 0, 2]}, "Parent": {"entity": "second"}}},
            {"op": "spawn", "name": "camera", "components": {"Transform": {}, "Camera": {}, "LookAt": {"target": "third"}}},
            {"op": "spawn", "name": "sun", "components": {"Transform": {}, "Light": {"intensity": 2}}},
        ]}),
    )
    .unwrap();
}

fn standard(name: &str) -> (Engine, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("velay_engine_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let p = Project::create(&dir, "t").unwrap();
    let game = Game { name: "t", setup: |w| velay_sim::setup(w), schedule: velay_sim::schedule };
    (Engine::new(game, Some(p)).unwrap(), dir)
}

#[test]
fn a_part_of_the_world_is_kept_as_a_level_and_put_back() {
    let (e, dir) = standard("level_save");
    street(&e);
    let before = e.trunk().world.hash();
    let r = e.call("level.save", json!({"entities": ["second", "third"], "name": "row"})).unwrap();
    assert_eq!((r["path"].as_str(), r["entities"].as_u64()), (Some("assets/levels/row.json"), Some(3)));
    assert_eq!(r["still_named"], json!([{"by": "camera", "names": "third"}]));
    assert!(dir.join("assets/levels/row.json").exists());
    let mut w = e.trunk().world.clone();
    assert!(w.find("door").is_none() && w.find("row").is_some());
    // What a picture of it shows: all of it, where it was.
    w.insert_resource(velay_core::AssetRoot(dir.clone()));
    velay_sim::bring_in_levels(&mut w, &[]);
    let door = velay_core::place_of(&w, w.find("row/door").unwrap()).w_axis;
    assert!((door.x - 91.0).abs() < 1e-4 && (door.z - 2.0).abs() < 1e-4, "{door}");
    e.call("world.undo", json!({"n": r["ops"]})).unwrap();
    assert_eq!(e.trunk().world.hash(), before, "undone, it is as it was");
}

#[test]
fn a_wide_world_is_cut_into_squares() {
    let (e, dir) = standard("level_partition");
    street(&e);
    let r = e.call("level.partition", json!({"cell": 50, "keep": []})).unwrap();
    let names: Vec<&str> = r["cells"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["cell_0_0", "cell_1_0"]);
    let stayed = r["stayed"].as_array().unwrap();
    assert!(["third", "camera", "sun"].iter().all(|n| stayed.contains(&json!(n))), "{stayed:?}");
    assert!(dir.join("assets/levels/world/cell_1_0.json").exists());
    let cell = e.trunk().world.find("cell_1_0").unwrap();
    let own = e.trunk().world.get::<velay_sim::LevelInstance>(cell).unwrap();
    assert_eq!((own.near, own.size), (75.0, [50.0, 50.0]));
    // Played, only what is near is there, in its place.
    e.call("sim.step", json!({"ticks": 3})).unwrap();
    let find = |n: &str| {
        let q = json!({"session": "play", "entities": [n]});
        e.call("world.query", q).is_ok_and(|r| r["entities"].as_array().is_some_and(|a| a.len() == 1))
    };
    assert!(find("cell_0_0/first") && find("cell_1_0/door"), "50 m from its edge");
    // A refused batch leaves the files as they were.
    let was = std::fs::read(dir.join("assets/levels/world/cell_1_0.json")).unwrap();
    e.call(
        "world.apply_ops",
        json!({"ops": [{"op": "spawn", "name": "x", "components": {"Transform": {"translation": [60, 0, 9]}}}]}),
    )
    .unwrap();
    let err = e.call("level.partition", json!({"cell": 50})).unwrap_err().to_string();
    assert!(err.contains("there already"), "{err}");
    let err = e.call("level.partition", json!({"cell": 50, "overwrite": true})).unwrap_err().to_string();
    assert!(err.contains("cell_1_0"), "{err}");
    assert_eq!(std::fs::read(dir.join("assets/levels/world/cell_1_0.json")).unwrap(), was);
    for path in ["../x.json", "/tmp/x.json", "assets/x.txt", "velay.json", "assets/../velay.json", "assets/.x/y.json"] {
        let p = json!({"entities": ["third"], "path": path});
        assert!(e.call("level.save", p).unwrap_err().to_string().contains("kept in the project"));
    }
}

#[test]
fn a_level_is_not_written_over_another_or_over_the_trunks() {
    let (e, dir) = standard("level_twice");
    street(&e);
    e.call("world.branch", json!({"name": "try"})).unwrap();
    e.call("level.save", json!({"entities": ["second"]})).unwrap();
    let kept = || std::fs::read_to_string(dir.join("assets/levels/second.json")).unwrap();
    let was = kept();
    assert!(was.contains("door"));
    let again = json!({"entities": ["second", "third"]});
    let err = e.call("level.save", again.clone()).unwrap_err().to_string();
    assert!(err.contains("there already"), "{err}");
    let mut over = again.clone();
    over["overwrite"] = json!(true);
    let err = e.call("level.save", over).unwrap_err().to_string();
    assert!(err.contains("hold itself"), "{err}");
    // On a branch it is a file of the branch's own.
    let r = e.call("level.save", json!({"entities": ["second", "third"], "branch": "try"})).unwrap();
    assert_eq!(r["path"], "assets/levels/second-try.json");
    assert_eq!(kept(), was);
    let r = e.call("level.partition", json!({"cell": 50, "branch": "try"})).unwrap();
    assert_eq!(r["cells"][0]["path"], "assets/levels/world-try/cell_0_0.json");
}

#[test]
fn a_bake_takes_in_far_levels_and_leaves_their_probes() {
    let (e, _dir) = standard("level_bake");
    street(&e);
    let probes = json!({"Transform": {}, "LightProbes": {"size": [8, 4, 8], "spacing": 4}});
    let red = json!({"Transform": {"translation": [0, 0, 0]}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}}});
    e.call("world.apply_ops", json!({"ops": [{"op": "spawn", "name": "floor", "components": red}]})).unwrap();
    e.call("world.apply_ops", json!({"ops": [{"op": "spawn", "name": "glow", "components": probes}]})).unwrap();
    e.call("world.apply_ops", json!({"ops": [{"op": "set", "entity": "camera", "component": "Transform", "value": {"translation": [900, 2, 0]}}]}))
        .unwrap();
    let bake = || {
        let r = e.call("light.bake", json!({"rays": 16, "bounces": 1})).unwrap();
        std::fs::read(e.project().unwrap().root.join(r["asset"].as_str().unwrap())).unwrap()
    };
    let whole = bake();
    let r = e.call("level.partition", json!({"cell": 50, "near": 60})).unwrap();
    assert!(r["stayed"].as_array().unwrap().contains(&json!("glow")), "{r}");
    assert_eq!(bake(), whole, "the floor's square is far from the camera, and still in the bake");
    // One that is in a level itself can't be told what was found.
    e.call("level.save", json!({"entities": ["glow"], "name": "lit"})).unwrap();
    let err = e.call("light.bake", json!({"rays": 16})).unwrap_err().to_string();
    assert!(err.contains("lit/glow comes from the level of lit"), "{err}");
}

#[test]
fn a_land_is_cut_up_with_what_grows_on_it_and_the_road_over_it() {
    let (e, dir) = standard("level_ground");
    e.call(
        "world.apply_ops",
        json!({"ops": [
            {"op": "spawn", "name": "land", "components": {"Transform": {"translation": [10, 2, 0]}, "Collider": {},
                "Terrain": {"size": [128, 64], "spacing": 1, "hills": [{"height": 8, "breadth": 40}]}}},
            {"op": "spawn", "name": "path", "components": {"Transform": {}, "Road": {"width": 3}, "Spline": {"points": [[-40, 0, 5], [60, 0, 5]]}}},
            {"op": "spawn", "name": "posts", "components": {"Transform": {}, "Scatter": {"along": "path", "every": 10, "beside": 3}}},
            {"op": "spawn", "name": "grass", "components": {"Transform": {"translation": [10, 0, 0]}, "Scatter": {"area": [100, 50], "count": 400, "on": "land"}}},
            {"op": "spawn", "name": "inn", "components": {"Transform": {"translation": [1, 0, 0]}}},
            {"op": "spawn", "name": "stall", "components": {"Transform": {"translation": [2, 0, 0]}, "Tags": ["market"]}},
        ]}),
    )
    .unwrap();
    let before = e.trunk().world.clone();
    let at = velay_core::glam::Vec3::new(21.3, 0.0, -14.2);
    let land = before.find("land").unwrap();
    let high = velay_core::land::height_under(&before, land, at).unwrap();
    let posts = velay_core::scattered(&before, before.find("posts").unwrap()).unwrap();
    let r = e
        .call(
            "level.partition",
            json!({"cell": 64, "near": 30, "ground": true, "ground_cell": 64, "layers": ["market"]}),
        )
        .unwrap();
    assert_eq!(r["ground"].as_array().unwrap().len(), 2);
    assert_eq!(r["layers"], json!(["market"]));
    assert!(r["note"].as_str().unwrap().contains("Layers"));
    let names: Vec<&str> = r["cells"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["cell_0_0", "cell_0_0_market"]);
    let stayed = r["stayed"].as_array().unwrap();
    assert!(stayed.contains(&json!("land")) && !stayed.contains(&json!("grass")), "{stayed:?}");

    let mut w = e.trunk().world.clone();
    w.insert_resource(velay_core::AssetRoot(dir.clone()));
    velay_sim::bring_in_levels(&mut w, &[]);
    // The same ground where it was, now in the square that is there.
    let square = w.find("land_1_0/ground").unwrap();
    assert!((velay_core::land::height_under(&w, square, at).unwrap() - high).abs() < 2e-3);
    assert!(w.has::<velay_sim::Collider>(square) && !w.has::<velay_sim::Collider>(land));
    assert!(velay_core::land::height_under(&w, land, at).unwrap() < high);
    assert!(w.get::<velay_core::Terrain>(land).unwrap().backdrop);
    // The grass is shared out, on the ground and off the road.
    let mut blades = 0;
    for n in ["land_0_0", "land_1_0"] {
        let (g, t) = (w.find(&format!("{n}/grass")).unwrap(), w.find(&format!("{n}/ground")).unwrap());
        let place = velay_core::place_of(&w, g);
        for m in velay_core::scattered(&w, g).unwrap().iter() {
            let p = (place * *m).w_axis.truncate();
            assert!((velay_core::land::height_under(&w, t, p).unwrap() - p.y).abs() < 1e-2);
            assert!((p.z - 5.0).abs() > 2.0 || !(-42.0..62.0).contains(&p.x), "{p}");
            blades += 1;
        }
    }
    assert!((340..=400).contains(&blades), "{blades}");
    // The posts by the road stand where they stood.
    let now = velay_core::scattered(&w, w.find("posts").unwrap()).unwrap();
    assert_eq!(now.len(), posts.len());
    for (a, b) in now.iter().zip(posts.iter()) {
        assert!((a.w_axis - b.w_axis).truncate().with_y(0.0).length() < 0.15, "{} {}", a.w_axis, b.w_axis);
        assert!((a.w_axis.y - b.w_axis.y).abs() < 0.35, "{} {}", a.w_axis, b.w_axis);
    }
    assert!(w.find("cell_0_0/inn").is_some() && w.find("cell_0_0_market/stall").is_none());
    e.call("world.undo", json!({"n": r["ops"]})).unwrap();
    assert_eq!(e.trunk().world.hash(), before.hash());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_layout_is_made_and_made_again() {
    let (e, dir) = standard("layout");
    e.call(
        "world.apply_ops",
        json!({"ops": [{"op": "spawn", "name": "camp", "components": {"Transform": {"translation": [5, 0, 0]}}}]}),
    )
    .unwrap();
    let steps = json!([
        {"id": "tent", "places": {"ring": {"radius": 6, "count": 5}}, "face": "in", "put": [{"components": {"Tags": ["tent"]}}]},
        {"id": "spot", "from": "tent", "offset": [0, 0, -2]},
        {"id": "pack", "from": "spot", "places": {"anywhere": {"area": [2, 2], "count": 2}}, "put": [{"components": {"Tags": ["pack"]}}]}
    ]);
    let r = e.call("layout.make", json!({"entity": "camp", "steps": steps})).unwrap();
    assert_eq!(r["steps"][0], json!({"id": "tent", "places": 5, "made": 5}));
    assert_eq!(r["steps"][1], json!({"id": "spot", "places": 5, "made": 0}));
    let w = e.trunk().world.clone();
    let (tent, pack) = (w.find("camp/tent_2").unwrap(), w.find("camp/pack_10").unwrap());
    let from = velay_core::place_of(&w, tent).w_axis.truncate().distance(velay_core::glam::Vec3::X * 5.0);
    assert!((from - 6.0).abs() < 1e-3 && w.has::<velay_core::FromLayout>(pack));
    // One taken out of its hands stays; the others are made anew.
    e.call("world.apply_ops", json!({"ops": [{"op": "remove", "entity": "camp/tent_2", "component": "FromLayout"}]}))
        .unwrap();
    let r = e.call("layout.make", json!({"entity": "camp", "seed": 9})).unwrap();
    assert_eq!(r["replaced"], 14);
    let w = e.trunk().world.clone();
    assert!(w.contains(tent) && !w.contains(pack) && w.find("camp/tent_2b").is_some());
    let n = w.entities().count();
    let dry = e.call("layout.make", json!({"entity": "camp", "dry_run": true})).unwrap();
    assert_eq!((dry["places"].as_array().unwrap().len(), e.trunk().world.entities().count()), (20, n));
    let missing = json!({"entity": "camp", "steps": [{"id": "a", "put": [{"level": "assets/no.json"}]}]});
    assert!(e.call("layout.make", missing).unwrap_err().to_string().contains("assets/no.json"));
    // (A component written as something else than its fields is said, with the step it is in.)
    std::fs::write(dir.join("box.glb"), b"").unwrap();
    let odd = json!({"id": "b", "places": {"ring": {"radius": 1, "count": 1}}, "put": [{"mesh": "box.glb", "components": {"MeshRenderer": "box"}}]});
    let why = format!("{:#}", e.call("layout.make", json!({"entity": "camp", "steps": [odd]})).unwrap_err());
    assert!(why.contains("step \"b\"") && why.contains("MeshRenderer is an object"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}
