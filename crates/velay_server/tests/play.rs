//! playtest.run, view.record and view.compare on a small game with a real system.

use serde_json::json;
use velay_core::{Game, Input, Schedule, Transform, World};
use velay_server::{Engine, Project};

/// Moves `player` by input axis `move_x` (2 m/s) and lets anything with `Fall` drop at 1 m/s
/// until it reaches the ground.
fn schedule() -> Schedule {
    let mut s = Schedule::new();
    s.add("move", |w: &mut World| {
        let dx = w.resource::<Input>().map(|i| i.axis("move_x")).unwrap_or(0.0);
        let dt = w.resource::<velay_core::Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
        if let Some(p) = w.find("player") {
            let mut tr = w.view_mut::<Transform>();
            if let Some(t) = tr.get_mut(p) {
                t.translation.x += dx * 2.0 * dt;
            }
        }
        let falling = w.with_components(&["Fall", "Transform"]);
        let mut tr = w.view_mut::<Transform>();
        for e in falling {
            if let Some(t) = tr.get_mut(e) {
                t.translation.y = (t.translation.y - dt).max(0.0);
            }
        }
    });
    s
}

const GAME: Game = Game { name: "test_game", setup: |_| {}, schedule };

fn engine(name: &str) -> Engine {
    let dir = std::env::temp_dir().join(format!("velay_play_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let e = Engine::new(GAME, Some(Project::create(&dir, name).unwrap())).unwrap();
    e.call("world.apply_ops", json!({"ops": [
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3}, "Transform": {"rotation": [-40, 30, 0]}}},
        {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}}}},
        {"op": "spawn", "name": "player", "components": {"Transform": {"translation": [0, 0.5, 0]}, "MeshRenderer": {"material": {"base_color": [0.9, 0.2, 0.2, 1]}}}},
        {"op": "spawn", "name": "crate", "components": {"Transform": {"translation": [2, 3, 0]}, "MeshRenderer": {}, "Fall": {}}},
        {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 3, 9], "rotation": [-15, 0, 0]}, "Camera": {}}},
    ]}))
    .unwrap();
    e
}

fn has_gpu(e: &Engine) -> bool {
    match e.call("view.capture", json!({"width": 32, "height": 32})) {
        Ok(_) => true,
        Err(err) => {
            eprintln!("skipping GPU parts: {err:#}");
            false
        }
    }
}

#[test]
fn playtest_reports_assertions_and_is_deterministic() {
    let e = engine("playtest");
    let script = json!({"steps": [
        {"ticks": 60, "input": {"axes": {"move_x": 1}}, "expect": [
            {"entity": "player", "component": "Transform", "path": "/translation/0", "op": ">", "value": 1.9},
            {"entity": "player", "component": "Transform", "path": "/translation/0", "op": "==", "value": 2.0, "tolerance": 0.01},
            {"entity": "crate", "component": "Transform", "path": "/translation/1", "op": "<", "value": 2.5},
        ]},
        {"ticks": 240, "expect": [
            {"entity": "player", "component": "Transform", "path": "/translation/0", "op": "<=", "value": 2.01},
            {"entity": "crate", "component": "Transform", "path": "/translation/1", "op": "==", "value": 0},
            {"entity": "crate", "component": "Fall", "op": "exists"},
            {"entity": "ghost", "component": "Transform", "op": "absent"},
            {"entity": "player", "component": "Transform", "path": "/translation/1", "op": "==", "value": 99},
            // A field holding null counts as absent.
            {"entity": "player", "component": "Note", "path": "/target", "op": "absent"},
            {"entity": "player", "component": "Note", "path": "/target", "op": "==", "value": null},
        ]},
    ]});
    e.call(
        "world.apply_ops",
        json!({"ops": [{"op": "set", "entity": "player", "component": "Note", "value": {"target": null}}]}),
    )
    .unwrap();
    let r = e.call("playtest.run", script.clone()).unwrap();
    assert_eq!(r["assertions"], 10);
    assert_eq!(r["failed"], 1, "{r:#}");
    assert_eq!(r["passed"], false);
    let fail = r["results"].as_array().unwrap().iter().find(|x| x["pass"] == false).unwrap();
    assert_eq!(fail["expected"], 99);
    assert!((fail["actual"].as_f64().unwrap() - 0.5).abs() < 1e-6, "actual value reported: {fail}");
    assert_eq!(r["final"]["tick"], 300);
    // Same script, fresh session: same result, same hash.
    let again = e.call("playtest.run", script).unwrap();
    assert_eq!(again["final"]["hash"], r["final"]["hash"]);
    eprintln!("playtest timing: {}", r["timing"]);
}

#[test]
fn record_and_compare() {
    let e = engine("record");
    if !has_gpu(&e) {
        return;
    }
    let r = e
        .call(
            "view.record",
            json!({"session": "rec", "ticks": 120, "every": 15, "input": {"axes": {"move_x": 1}},
            "cameras": [{"entity": "cam"}], "width": 240, "height": 135}),
        )
        .unwrap();
    assert_eq!(r["frames"], 9);
    assert_eq!(r["labels"][8], "t=120");
    let png = base64_decode(r["images"][0]["png_base64"].as_str().unwrap());
    let sheet = image::load_from_memory(&png).unwrap();
    assert_eq!(sheet.width(), 3 * 240 + 4 * 4);
    std::fs::write(std::env::temp_dir().join("velay_record_sheet.png"), &png).unwrap();

    // Golden round trip: create, match, then change the world and see the difference.
    let created =
        e.call("view.compare", json!({"golden": "scene", "update": true, "width": 320, "height": 180})).unwrap();
    assert_eq!(created["updated"], true);
    let same = e.call("view.compare", json!({"golden": "scene", "width": 320, "height": 180})).unwrap();
    assert_eq!(same["pass"], true, "{same}");
    assert!(same["similarity"].as_f64().unwrap() > 0.999);
    e.call("world.apply_ops", json!({"ops": [{"op": "patch", "entity": "player", "component": "MeshRenderer", "value": {"material": {"base_color": [0.1, 0.9, 0.1, 1]}}}]}))
        .unwrap();
    let diff = e.call("view.compare", json!({"golden": "scene", "width": 320, "height": 180})).unwrap();
    assert!(diff["changed_fraction"].as_f64().unwrap() > 0.0, "{diff}");
    assert!(diff["images"][0]["png_base64"].is_string());
    let err = e.call("view.compare", json!({"golden": "../escape"})).unwrap_err();
    assert!(format!("{err:#}").contains("tests/golden"));
    let err = e.call("view.compare", json!({"golden": "scene", "width": 64, "height": 64})).unwrap_err();
    assert!(format!("{err:#}").contains("320x180"), "{err:#}");
}

fn base64_decode(s: &str) -> Vec<u8> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.decode(s).unwrap()
}

#[test]
fn panicking_system_is_an_error_not_a_crash() {
    fn boom() -> Schedule {
        let mut s = Schedule::new();
        s.add("boom", |w: &mut World| {
            if w.resource::<velay_core::Time>().is_some_and(|t| t.tick == 5) {
                panic!("boom at tick 5");
            }
        });
        s
    }
    let e = Engine::new(Game { name: "boom", setup: |_| {}, schedule: boom }, None).unwrap();
    let err = e.call("sim.step", json!({"ticks": 10})).unwrap_err();
    assert!(format!("{err:#}").contains("boom at tick 5"), "{err:#}");
    // The engine still works afterwards.
    e.call("world.query", json!({})).unwrap();
}

#[test]
fn apply_ops_on_a_session_patches_it_without_touching_the_trunk() {
    let e = engine("session_ops");
    let head = e.trunk().head();
    e.call("sim.step", json!({"session": "dbg", "ticks": 30, "input": {"axes": {"move_x": 1.0}}})).unwrap();
    let r = e
        .call(
            "world.apply_ops",
            json!({"session": "dbg", "ops": [
                {"op": "patch", "entity": "player", "component": "Transform", "value": {"translation": [10, 0.5, 0]}},
                {"op": "spawn", "name": "probe", "components": {"Transform": {}}}
            ]}),
        )
        .unwrap();
    assert_eq!(r["persisted"], false);
    assert_eq!(r["spawned"][0]["name"], "probe");
    e.call("sim.step", json!({"session": "dbg", "ticks": 30})).unwrap();
    let q = e.call("world.query", json!({"session": "dbg", "entities": ["player"]})).unwrap();
    let x = q["entities"][0]["components"]["Transform"]["translation"][0].as_f64().unwrap();
    assert!((x - 11.0).abs() < 1e-3, "the session kept running from the patched state: x = {x}");
    // The trunk and its log never saw it.
    assert_eq!(e.trunk().head(), head);
    assert!(e.trunk().world.find("probe").is_none());
    // All-or-none, and a missing session says how to start one.
    let err = e
        .call(
            "world.apply_ops",
            json!({"session": "dbg", "ops": [{"op": "spawn", "name": "ok"}, {"op": "despawn", "entity": "nobody"}]}),
        )
        .unwrap_err();
    assert!(format!("{err:#}").contains("nothing was applied"), "{err:#}");
    assert!(e.call("world.query", json!({"session": "dbg", "entities": ["ok"]})).is_err());
    let err = e.call("world.apply_ops", json!({"session": "nope", "ops": []})).unwrap_err();
    assert!(format!("{err:#}").contains("sim_reset"), "{err:#}");
}

fn sim_schedule() -> Schedule {
    velay_sim::schedule()
}

#[test]
fn walk_to_steers_a_camera_relative_character_in_world_space() {
    let dir = std::env::temp_dir().join(format!("velay_play_test_{}_walk_to", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let game = Game { name: "walk", setup: velay_sim::setup, schedule: sim_schedule };
    let e = Engine::new(game, Some(Project::create(&dir, "walk").unwrap())).unwrap();
    e.call("world.apply_ops", json!({"ops": [
        {"op": "spawn", "name": "floor", "components": {"Transform": {"translation": [0, -0.5, 0]}, "Collider": {"shape": {"type": "box", "half_extents": [50, 0.5, 50]}}}},
        {"op": "spawn", "name": "hero", "components": {"Transform": {"translation": [0, 0.02, 0]}, "CharacterController": {"speed": 3.0}}},
        // A follow camera makes move_x/move_y camera-relative; walk_to must not care.
        {"op": "spawn", "name": "cam", "components": {"Camera": {}, "FollowCamera": {"target": "hero"}}},
        {"op": "spawn", "name": "well", "components": {"Transform": {"translation": [-6, 0, -4]}}},
    ]}))
    .unwrap();
    let steps = json!([
        {"walk_to": {"to": [5, 8]}, "expect": [
            {"entity": "hero", "component": "Transform", "path": "/translation/0", "op": "==", "value": 5, "tolerance": 0.5},
            {"entity": "hero", "component": "Transform", "path": "/translation/2", "op": "==", "value": 8, "tolerance": 0.5}]},
        {"walk_to": {"entity": "hero", "to": "well", "arrive": 1.0, "run": true}},
        {"walk_to": {"to": [400, 0], "max_ticks": 30}}
    ]);
    let r = e.call("playtest.run", json!({"steps": steps})).unwrap();
    let res = r["results"].as_array().unwrap();
    assert_eq!(res[0]["arrived"], true, "{r:#}");
    assert!(res[0]["ticks"].as_u64().unwrap() < 300, "about 9.4 m at 3 m/s: {r:#}");
    assert_eq!(res[1]["pass"], true);
    assert_eq!(res[2]["pass"], true);
    assert_eq!(res[3]["arrived"], true, "walked to the well: {r:#}");
    assert_eq!(res[4]["arrived"], false, "400 m is out of reach in 30 ticks");
    assert!(res[4]["note"].as_str().unwrap().contains("physics_debug"));
    assert_eq!(r["failed"], 1);
    // Same script, same result: the steering is deterministic.
    let again = e.call("playtest.run", json!({"steps": steps})).unwrap();
    assert_eq!(r["final"], again["final"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_capture_without_ui_shows_the_scene_alone() {
    let e = engine("no_ui");
    if !has_gpu(&e) {
        return;
    }
    // A solid magenta panel over the whole screen: the game's own UI.
    e.call(
        "world.apply_ops",
        json!({"ops": [{"op": "spawn", "name": "curtain", "components": {"UiPanel": {"size": [0, 0], "color": [1, 0, 1, 1]}}}]}),
    )
    .unwrap();
    let centre = |params: serde_json::Value| -> [u8; 4] {
        use base64::Engine as _;
        let r = e.call("view.capture", params).unwrap();
        let png =
            base64::engine::general_purpose::STANDARD.decode(r["images"][0]["png_base64"].as_str().unwrap()).unwrap();
        image::load_from_memory(&png).unwrap().to_rgba8().get_pixel(32, 32).0
    };
    let with = centre(json!({"width": 64, "height": 64}));
    assert!(with[0] > 200 && with[1] < 60 && with[2] > 200, "the panel covers the scene: {with:?}");
    let without = centre(json!({"width": 64, "height": 64, "ui": false}));
    assert!(!(without[0] > 200 && without[1] < 60 && without[2] > 200), "the scene alone: {without:?}");
    // The world keeps its UI: only the picture left it out.
    assert_eq!(centre(json!({"width": 64, "height": 64})), with);
}

#[test]
fn a_capture_reports_its_gpu_time_by_stage() {
    let e = engine("gpu_time");
    if !has_gpu(&e) {
        return;
    }
    let r = e.call("view.capture", json!({"width": 64, "height": 64})).unwrap();
    let img = &r["images"][0];
    // A GPU without timestamp queries leaves both out; Apple, desktop and Quest GPUs have them.
    let Some(ms) = img["gpu_ms"].as_f64() else {
        assert!(img.get("gpu_stages").is_none(), "{img:#}");
        return;
    };
    assert!(ms > 0.0, "{img:#}");
    let stages = img["gpu_stages"].as_array().unwrap();
    assert_eq!(stages[0]["stage"], "shadow", "{stages:#?}");
    assert_eq!(stages[0]["passes"], 4, "the sun's four cascades add up as one stage");
    let sum: f64 = stages.iter().map(|s| s["ms"].as_f64().unwrap()).sum();
    assert!(sum <= ms + 0.01, "stages add up to at most the frame: {sum} > {ms}");
}

/// A scenario named by `sim.reset` or `playtest.run` reaches the game's setup, which starts in
/// that state; without one the game starts as usual, and each reset starts over.
#[test]
fn a_scenario_reaches_the_games_setup() {
    fn setup(w: &mut World) {
        let level = match w.resource::<velay_core::Scenario>() {
            Some(s) if s.0 == "boss_fight" => 9,
            Some(s) => panic!("unknown scenario {:?}", s.0),
            None => 1,
        };
        let e = w.spawn();
        w.set_name(e, Some("state".into())).unwrap();
        w.set_json(e, "Level", json!({"n": level})).unwrap();
    }
    const SCENARIOS: Game = Game { name: "scenario_game", setup, schedule: Schedule::new };
    let dir = std::env::temp_dir().join(format!("velay_play_test_{}_scenario", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let e = Engine::new(SCENARIOS, Some(Project::create(&dir, "scenario").unwrap())).unwrap();
    let level = |e: &Engine, session: &str| {
        e.call("world.query", json!({"session": session, "name": "state"})).unwrap()["entities"][0]["components"]["Level"]["n"].clone()
    };
    e.call("sim.reset", json!({"scenario": "boss_fight"})).unwrap();
    assert_eq!(level(&e, "play"), 9);
    e.call("sim.reset", json!({})).unwrap();
    assert_eq!(level(&e, "play"), 1, "a plain reset is a normal start");
    let r = e
        .call(
            "playtest.run",
            json!({"scenario": "boss_fight", "steps": [{"ticks": 1, "expect": [
                {"entity": "state", "component": "Level", "path": "/n", "op": "==", "value": 9}]}]}),
        )
        .unwrap();
    assert_eq!(r["passed"], true, "{r:#}");
}
