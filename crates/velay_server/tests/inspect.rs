//! `view.inspect` end to end (plan: AI-first verification, move 1): occlusion, off-screen and
//! behind-camera states, UI covering the world, pixel picks, layout issues and contrast, and no
//! image unless asked. GPU parts skip themselves without an adapter.

use serde_json::{Value, json};
use velay_core::Game;
use velay_server::{Engine, Project};

fn engine(name: &str) -> Engine {
    let dir = std::env::temp_dir().join(format!("velay_inspect_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let e = Engine::new(Game::empty(), Some(Project::create(&dir, name).unwrap())).unwrap();
    e.call("world.apply_ops", json!({"ops": [
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3}, "Transform": {"rotation": [-40, 30, 0]}}},
        {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 0, 8]}, "Camera": {"fov_y_deg": 40}}},
        {"op": "spawn", "name": "back", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [2, 2, 2]}}}},
        {"op": "spawn", "name": "front", "components": {"Transform": {"translation": [0.8, 0, 3]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 1]}}}},
        {"op": "spawn", "name": "far_right", "components": {"Transform": {"translation": [100, 0, 0]}, "MeshRenderer": {}}},
        {"op": "spawn", "name": "behind", "components": {"Transform": {"translation": [0, 0, 20]}, "MeshRenderer": {}}},
        // A UI column over the left part of the back cube (the "column over the spinning cube" bug).
        {"op": "spawn", "name": "column", "components": {"UiPanel": {"anchor": "left", "offset": [460, 0], "size": [120, 720], "color": [0.1, 0.1, 0.1, 0.9]}}},
        // Dim grey text on that dark column: low contrast.
        {"op": "spawn", "name": "dim", "components": {"UiText": {"text": "Hint", "font_size": 20, "color": [0.15, 0.15, 0.15, 1], "anchor": "left", "offset": [480, 0]}}},
        {"op": "spawn", "name": "tiny", "components": {"UiText": {"text": "v1.0", "font_size": 6, "color": [1, 1, 1, 1], "anchor": "bottom_right", "offset": [-20, -20]}}}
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

fn by_name<'a>(list: &'a Value, name: &str) -> &'a Value {
    list.as_array().unwrap().iter().find(|v| v["name"] == name).unwrap_or_else(|| panic!("no {name} in {list:#}"))
}

#[test]
fn inspect_reports_occlusion_states_ui_and_issues() {
    let e = engine("states");
    if !has_gpu(&e) {
        return;
    }
    let r = e
        .call(
            "view.inspect",
            json!({"entities": ["back", "front", "far_right", "behind", "dim"], "points": [[640, 360], [5, 5], [520, 360]]}),
        )
        .unwrap();
    let ents = &r["entities"];
    let back = by_name(ents, "back");
    assert_eq!(back["state"], "on_screen", "{back:#}");
    let occ = back["occluded_fraction"].as_f64().unwrap();
    assert!(occ > 0.02 && occ < 0.6, "the small front cube hides part of the back one: {occ}");
    assert_eq!(back["occluded_by"][0]["name"], "front");
    assert_eq!(by_name(&back["ui_over"], "column")["name"], "column", "the column covers the cube: {back:#}");
    assert_eq!(by_name(ents, "front")["occluded_fraction"], 0.0);
    assert_eq!(by_name(ents, "far_right")["state"], "off_screen");
    assert_eq!(by_name(ents, "behind")["state"], "behind_camera");
    let dim = by_name(ents, "dim");
    assert_eq!(dim["ui"], true);
    assert!(dim["contrast"].as_f64().unwrap() < 3.0, "{dim:#}");

    let pts = r["points"].as_array().unwrap();
    assert_eq!(pts[0]["name"], "back", "the screen centre sees the back cube's face: {:#}", pts[0]);
    assert!((pts[0]["point"][2].as_f64().unwrap() - 1.0).abs() < 0.02, "on the +z face at z=1: {:#}", pts[0]);
    assert_eq!(pts[1]["entity"], Value::Null, "sky");
    assert_eq!(pts[2]["ui"]["name"], "column");

    let issues = r["issues"].as_array().unwrap();
    let has = |kind: &str, who: &str| issues.iter().any(|i| i["kind"] == kind && i["name"] == who);
    assert!(has("low_contrast", "dim"), "{issues:#?}");
    assert!(has("small_glyphs", "tiny"), "{issues:#?}");
    assert!(r.get("images").is_none(), "no image unless asked");

    // A crop is cut to the entities asked about.
    let c = e.call("view.inspect", json!({"entities": ["front"], "image": "crop", "ui": false})).unwrap();
    assert_eq!(c["issues"], json!([]), "ui: false skips the layout checks");
    let img = &c["images"][0];
    assert_eq!(img["kind"], "crop");

    // Fixing the contrast clears that issue.
    e.call(
        "world.apply_ops",
        json!({"ops": [{"op": "patch", "entity": "dim", "component": "UiText", "value": {"color": [1, 1, 0.9, 1]}}]}),
    )
    .unwrap();
    let r = e.call("view.inspect", json!({})).unwrap();
    assert!(!r["issues"].as_array().unwrap().iter().any(|i| i["kind"] == "low_contrast"), "{:#}", r["issues"]);
}

#[test]
fn inspect_rejects_unknown_params() {
    let e = engine("strict");
    let err = e.call("view.inspect", json!({"entites": ["back"]})).unwrap_err();
    assert!(format!("{err:#}").contains("entites"), "{err:#}");
}
