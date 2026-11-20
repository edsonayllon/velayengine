//! AI-first verification, move 2: playtests check events, properties over time and the layout
//! by default; fuzzing finds a seeded fault, shrinks it to a trace of a few steps and saves it as
//! a playtest that fails until the bug is fixed.

use serde_json::{Value, json};
use velay_core::{Game, Input, Schedule, World};
use velay_server::{Engine, Project};

/// Counts the ticks `ui_right` is held into the `Counter` component; past 20 the label grows
/// too long for its card (the seeded fault).
fn count(world: &mut World) {
    let held = world.resource::<Input>().is_some_and(|i| i.held("ui_right"));
    let Ok(e) = world.resolve(&velay_core::EntityRef::Name("counter".into())) else { return };
    let mut n = world.get_json(e, "Counter").and_then(|c| c["n"].as_u64()).unwrap_or(0);
    if held {
        n += 1;
        world.set_json(e, "Counter", json!({"n": n})).unwrap();
    }
    if n > 20
        && let Ok(label) = world.resolve(&velay_core::EntityRef::Name("label".into()))
    {
        let mut t = world.get::<velay_core::UiText>(label).unwrap();
        if !t.text.starts_with("This") {
            t.text = "This label became far too long for its card".into();
            world.insert(label, t);
        }
    }
}

fn schedule() -> Schedule {
    let mut s = velay_sim::schedule();
    s.add("count", count);
    s
}

const GAME: Game = Game { name: "verify_game", setup: velay_sim::setup, schedule };

fn engine(name: &str) -> (Engine, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("velay_verify_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let e = Engine::new(GAME, Some(Project::create(&dir, name).unwrap())).unwrap();
    e.call("world.apply_ops", json!({"ops": [
        {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 0, 5]}, "Camera": {"fov_y_deg": 50}}},
        {"op": "spawn", "name": "cube", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [2, 2, 2]}}}},
        {"op": "spawn", "name": "counter", "components": {"Counter": {"n": 0}}},
        {"op": "spawn", "name": "card", "components": {"UiPanel": {"anchor": "top_left", "offset": [20, 20], "size": [200, 60], "color": [0, 0, 0, 0.8]}}},
        {"op": "spawn", "name": "label", "components": {"UiText": {"text": "Level 1", "font_size": 24, "anchor": "left", "offset": [10, 0]}, "Parent": {"entity": "card"}}},
        {"op": "spawn", "name": "play", "components": {"UiPanel": {"anchor": "bottom", "offset": [0, -40], "size": [200, 60], "color": [0.2, 0.3, 0.5, 1]},
            "UiButton": {"action": "play"}, "UiText": {"text": "Play", "font_size": 24}}}
    ]}))
    .unwrap();
    (e, dir)
}

#[test]
fn playtests_check_events_taps_and_properties_over_time() {
    let (e, _) = engine("events");
    let r = e
        .call(
            "playtest.run",
            json!({"steps": [
                {"tap": {"entity": "cube"}, "events": [
                    {"kind": "tap", "name": "cube", "data": {"face": "+z"}},
                    {"kind": "ui_click", "absent": true}
                ]},
                {"tap": {"ui": "play"}, "events": [{"kind": "ui_click", "data": {"action": "play", "via": "pointer"}, "count": 1}]},
                {"ticks": 10, "input": {"held": ["ui_right"]}, "expect": [
                    {"entity": "counter", "component": "Counter", "path": "/n", "op": ">=", "value": 5, "when": "any"},
                    {"entity": "counter", "component": "Counter", "path": "/n", "op": "<", "value": 8, "when": "always"}
                ]}
            ]}),
        )
        .unwrap();
    let results = r["results"].as_array().unwrap();
    let pass = |i: usize| results[i]["pass"].as_bool().unwrap();
    assert!(pass(0) && pass(1) && pass(2), "{results:#?}");
    assert!(pass(3), "counter reaches 5 within the step: {:#}", results[3]);
    assert!(!pass(4), "the always-check breaks when the counter hits 8");
    assert_eq!(results[4]["broke_at_tick"], json!(4 + 8), "two tap ticks per tap step, then the 8th held tick");
    assert_eq!(r["failed"], 1, "{r:#}");
    assert_eq!(r["events"]["tap"], 2);
}

#[test]
fn layout_checks_run_by_default_and_turning_them_off_needs_a_reason() {
    let (e, _) = engine("layout");
    // Hold ui_right past 20 ticks: the label outgrows its card.
    let r = e.call("playtest.run", json!({"steps": [{"ticks": 25, "input": {"held": ["ui_right"]}}]})).unwrap();
    assert_eq!(r["passed"], false);
    let issue = &r["results"][0]["layout"];
    assert_eq!((issue["kind"].as_str(), issue["name"].as_str()), (Some("overflows_parent"), Some("label")), "{r:#}");

    let err = e.call("playtest.run", json!({"layout": false, "steps": [{"ticks": 1}]})).unwrap_err();
    assert!(format!("{err:#}").contains("layout_reason"), "{err:#}");
    let r = e
        .call("playtest.run", json!({"layout": false, "layout_reason": "testing the counter only", "steps": [{"ticks": 25, "input": {"held": ["ui_right"]}}]}))
        .unwrap();
    assert_eq!(r["passed"], true);
}

fn fuzz(e: &Engine) -> Value {
    e.call("playtest.fuzz", json!({"seed": 7, "traces": 50, "length": 300, "actions": ["ui_right", "ui_left", "ui_confirm"], "name": "too-long-label"}))
        .unwrap()
}

#[test]
fn fuzzing_finds_shrinks_and_saves_the_seeded_fault() {
    let (e, dir) = engine("fuzz");
    let r = fuzz(&e);
    assert_eq!(r["failed"], true, "{r:#}");
    assert!(r["failure"]["key"].as_str().unwrap().starts_with("layout:overflows_parent:"), "{r:#}");
    // The shortest trace that shows it: hold ui_right for exactly 21 ticks, nothing else.
    let steps = r["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 1, "{steps:#?}");
    assert_eq!(steps[0]["ticks"], 21);
    assert_eq!(steps[0]["input"]["held"], json!(["ui_right"]));
    assert!(r["trace"]["original"]["ticks"].as_u64().unwrap() >= 21);

    // Saved as a playtest that fails until the bug is fixed.
    assert_eq!(r["saved"], "tests/playtests/too-long-label.json");
    assert!(dir.join("tests/playtests/too-long-label.json").exists());
    let run = e.call("playtest.run", json!({"file": "tests/playtests/too-long-label.json"})).unwrap();
    assert_eq!(run["passed"], false, "{run:#}");
    // The fix: a wider card that wraps its label.
    e.call(
        "world.apply_ops",
        json!({"ops": [
            {"op": "patch", "entity": "card", "component": "UiPanel", "value": {"size": [560, 60]}},
            {"op": "patch", "entity": "label", "component": "UiText", "value": {"max_width": 540}}
        ]}),
    )
    .unwrap();
    let run = e.call("playtest.run", json!({"file": "tests/playtests/too-long-label.json"})).unwrap();
    assert_eq!(run["passed"], true, "{run:#}");

    // Deterministic: the same params find and shrink to the same trace.
    let (e2, _) = engine("fuzz2");
    assert_eq!(fuzz(&e2)["steps"], r["steps"]);
}

#[test]
fn fuzzing_with_invariants_and_nothing_wrong_passes() {
    let (e, _) = engine("clean");
    e.call(
        "world.apply_ops",
        json!({"ops": [
            {"op": "patch", "entity": "card", "component": "UiPanel", "value": {"size": [560, 60]}},
            {"op": "patch", "entity": "label", "component": "UiText", "value": {"max_width": 540}}
        ]}),
    )
    .unwrap();
    let r = e
        .call(
            "playtest.fuzz",
            json!({"seed": 3, "traces": 10, "length": 120, "actions": ["ui_right"],
                   "invariants": [{"entity": "counter", "component": "Counter", "path": "/n", "op": "<=", "value": 120}],
                   "forbid_events": ["expired"]}),
        )
        .unwrap();
    assert_eq!(r["failed"], false, "{r:#}");
    assert_eq!(r["traces"], 10);
    // An invariant that does break is shrunk to the shortest trace that breaks it.
    let r = e
        .call(
            "playtest.fuzz",
            json!({"seed": 3, "traces": 10, "length": 120, "actions": ["ui_right"], "layout": false,
                   "invariants": [{"entity": "counter", "component": "Counter", "path": "/n", "op": "<", "value": 3}], "save": false}),
        )
        .unwrap();
    assert_eq!(r["failure"]["key"], "invariant:0", "{r:#}");
    assert_eq!(
        r["steps"],
        json!([{"ticks": 3, "input": {"held": ["ui_right"], "screen": [1280.0, 720.0]},
        "expect": [{"entity": "counter", "component": "Counter", "path": "/n", "op": "<", "value": 3, "when": "always"}]}]),
        "{r:#}"
    );
}

/// A playtest taps a sprite in the middle of its picture, wherever its pivot puts that: a
/// character standing on its feet (pivot at the bottom) is tapped on its body, not its soles.
#[test]
fn a_playtest_taps_a_sprite_on_its_picture() {
    let dir = std::env::temp_dir().join(format!("velay_verify_test_{}_sprite_tap", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let e = Engine::new(GAME, Some(Project::create(&dir, "sprite_tap").unwrap())).unwrap();
    e.call("world.apply_ops", json!({"ops": [
        {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 0, 100]}, "Camera": {"ortho_height": 720}}},
        {"op": "spawn", "name": "hero", "components": {"Transform": {}, "Sprite": {"size": [40, 80], "pivot": [0.5, 0]}}},
        // Right under the hero's feet, where its origin is: a tap there would land on this.
        {"op": "spawn", "name": "floor", "components": {"Transform": {"translation": [0, -10, 0]}, "Sprite": {"size": [300, 20], "layer": 1}}},
        {"op": "spawn", "name": "ghost", "components": {"Transform": {}, "Sprite": {"size": [10, 10], "visible": false}}}
    ]}))
    .unwrap();
    let r = e
        .call(
            "playtest.run",
            json!({"steps": [
                {"tap": {"entity": "hero"}, "events": [{"kind": "tap", "name": "hero", "data": {"sprite": true}}]},
                {"tap": {"entity": "floor"}, "events": [{"kind": "tap", "name": "floor"}]}
            ]}),
        )
        .unwrap();
    assert_eq!(r["passed"], true, "{r:#}");
    let err = e.call("playtest.run", json!({"steps": [{"tap": {"entity": "ghost"}}]})).unwrap_err();
    assert!(format!("{err:#}").contains("isn't drawn"), "{err:#}");
}
