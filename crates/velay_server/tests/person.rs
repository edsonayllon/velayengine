//! The person's side (plan: "The person's side"): the agent speaks only through ui.say and
//! ui.ask, taste questions are variants on branches whose choice becomes approved values, and
//! the history can be watched as a timelapse.

use serde_json::json;
use std::sync::Arc;
use velay_core::Game;
use velay_server::{Engine, Project};

fn engine(name: &str) -> Arc<Engine> {
    let dir = std::env::temp_dir().join(format!("velay_person_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let e = Engine::new(Game::empty(), Some(Project::create(&dir, name).unwrap())).unwrap();
    e.call("world.apply_ops", json!({"ops": [
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3}, "Transform": {"rotation": [-40, 30, 0]}}},
        {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 2, 8], "rotation": [-10, 0, 0]}, "Camera": {}}},
        {"op": "spawn", "name": "tower", "components": {"Transform": {"translation": [0, 1, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 2, 1]}}}}
    ]}))
    .unwrap();
    Arc::new(e)
}

#[test]
fn say_and_status_reach_the_feed() {
    let e = engine("say");
    assert!(e.call("ui.say", json!({"text": "  "})).is_err(), "an empty line is a mistake");
    e.call("ui.status", json!({"state": "working", "note": "The statue's face, about 10 minutes"})).unwrap();
    let r = e.call("ui.say", json!({"text": "The tower is ready to look at."})).unwrap();
    assert_eq!(r["spoken"], true, "speech is on by default");
    e.call("ui.tell", json!({"text": "make that one taller", "pointing": [{"name": "tower"}]})).unwrap();
    let f = e.call("ui.feed", json!({})).unwrap();
    let kinds: Vec<&str> = f["lines"].as_array().unwrap().iter().map(|l| l["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["note", "said", "person"]);
    assert_eq!(f["state"], "working");
    assert_eq!(f["lines"][2]["data"][0]["name"], "tower");
    // The cursor returns only what's new.
    let next = f["next"].as_u64().unwrap();
    e.call("ui.status", json!({"speech": false})).unwrap();
    let r = e.call("ui.say", json!({"text": "Done."})).unwrap();
    assert_eq!(r["spoken"], false, "speech off: lines go to the history as text");
    let f = e.call("ui.feed", json!({"since": next})).unwrap();
    assert_eq!(f["lines"].as_array().unwrap().len(), 1);
}

#[test]
fn a_question_waits_for_the_person() {
    let e = engine("ask");
    let asker = {
        let e = e.clone();
        std::thread::spawn(move || {
            e.call("ui.ask", json!({"question": "Stone or wood?", "choices": ["stone", "wood"], "wait_s": 10})).unwrap()
        })
    };
    // The app sees an open question and the sphere asking for the person.
    let mut id = None;
    for _ in 0..200 {
        let f = e.call("ui.feed", json!({})).unwrap();
        if let Some(q) = f["questions"].as_array().and_then(|q| q.first()) {
            assert_eq!(f["state"], "needs_you");
            id = q["id"].as_u64();
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let id = id.expect("the question shows up");
    e.call("ui.answer", json!({"question": id, "choice": "Wood"})).unwrap();
    let r = asker.join().unwrap();
    assert_eq!(r["answered"], true);
    assert_eq!(r["answer"]["choice"], "wood");
    assert!(e.call("ui.answer", json!({"question": id, "choice": 0})).is_err(), "answered once");
    // Without waiting, ask returns at once.
    let r = e.call("ui.ask", json!({"question": "Ready?"})).unwrap();
    assert_eq!(r["answered"], false);
}

#[test]
fn choosing_a_variant_merges_it_and_approves_it() {
    let e = engine("variants");
    for (b, h) in [("short", 2.0), ("tall", 4.0)] {
        e.call("world.branch", json!({"name": b})).unwrap();
        e.call("world.apply_ops", json!({"branch": b, "ops": [
            {"op": "patch", "entity": "tower", "component": "MeshRenderer", "value": {"mesh": {"shape": "cube", "size": [1, h, 1]}}}
        ]}))
        .unwrap();
    }
    assert!(
        e.call("ui.ask", json!({"question": "Which tower?", "variants": [{"label": "x", "branch": "nope"}]})).is_err(),
        "variants must exist before the person is asked"
    );
    let lock = json!([{"entity": "tower", "component": "MeshRenderer", "path": "/mesh/size"}]);
    let q = e
        .call(
            "ui.ask",
            json!({"question": "Which tower?", "variants": [
                {"label": "Short", "branch": "short", "locks": lock},
                {"label": "Tall", "branch": "tall", "locks": lock}
            ]}),
        )
        .unwrap();
    let r = e.call("ui.answer", json!({"question": q["question"], "choice": "Tall"})).unwrap();
    assert_eq!(r["answer"]["choice"], "Tall");
    let t = e.call("world.query", json!({"entities": ["tower"]})).unwrap();
    assert_eq!(t["entities"][0]["components"]["MeshRenderer"]["mesh"]["size"][1], 4.0, "the tall branch landed");
    let lock = &t["entities"][0]["components"]["Approved"]["locks"][0];
    assert_eq!(lock["by"], "person");
    assert!(lock["evidence"].as_str().unwrap().contains("chose \"Tall\" over Short"), "{lock:#}");
    // A later session can't silently undo the person's choice.
    let err = e
        .call("world.apply_ops", json!({"ops": [
            {"op": "patch", "entity": "tower", "component": "MeshRenderer", "value": {"mesh": {"shape": "cube", "size": [1, 1, 1]}}}
        ]}))
        .unwrap_err();
    assert!(format!("{err:#}").contains("chosen from variants"), "{err:#}");
}

#[test]
fn demos_queue_for_the_app_and_the_timelapse_shows_each_step() {
    let e = engine("timelapse");
    let d = e.call("ui.demo", json!({"title": "Watch the door", "steps": [{"ticks": 60}]})).unwrap();
    let demo = e.ui_next_demo().expect("queued for the app");
    assert_eq!(demo.id, d["demo"].as_u64().unwrap());
    assert_eq!(demo.params["steps"][0]["ticks"], 60);
    assert!(e.ui_next_demo().is_none());

    e.call("history.step", json!({"request": "a tower", "summary": "added a tower"})).unwrap();
    e.call("world.apply_ops", json!({"ops": [
        {"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [2, 0.5, 0]}, "MeshRenderer": {}}}
    ]}))
    .unwrap();
    e.call("history.step", json!({"request": "a wall too", "summary": "added a wall"})).unwrap();
    match e.call("history.timelapse", json!({"width": 160, "height": 90})) {
        Ok(r) => {
            assert_eq!(r["steps"], 2);
            assert_eq!(r["labels"][1], "#2 added a wall");
            assert_eq!(r["images"][0]["kind"], "timelapse");
        }
        Err(err) => eprintln!("skipping the GPU part: {err:#}"),
    }
}
