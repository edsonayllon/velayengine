//! Regression tests for the character controller on flat ground: a
//! character walking across a large floor box must never stop dead while input is held.

use glam::{Quat, Vec3};
use serde_json::{Value, json};
use velay_core::{EntityId, Input, Schedule, Time, Transform, World};
use velay_sim::CharacterState;

fn new_world() -> (World, Schedule) {
    let mut w = World::new();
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

/// A large flat floor: a 180 m box whose top is y = 0.
fn slab(w: &mut World) {
    spawn(
        w,
        "floor",
        json!({"Transform": {"translation": [0, -0.5, 0]}, "Collider": {"shape": {"type": "box", "half_extents": [90, 0.5, 90]}}}),
    );
}

fn set_axes(w: &mut World, x: f32, y: f32) {
    let mut input = Input::default();
    input.axes.insert("move_x".into(), x);
    input.axes.insert("move_y".into(), y);
    w.insert_resource(input);
}

/// The exact state a recorded playtest stuck in: the hero at (0.494, 0.0111, 7.315), 9 mm below the
/// controller's 2 cm skin, walking camera-relative with the follow camera to his south-east.
#[test]
fn character_inside_its_skin_still_walks() {
    let (mut w, mut s) = new_world();
    slab(&mut w);
    let hero = spawn(
        &mut w,
        "hero",
        json!({
            "Transform": {"translation": [0.49409914, 0.011149074, 7.3145766], "rotation": [0.0, 0.9345555, 0.0, -0.35581753]},
            "CharacterController": {"speed": 2.0, "run_speed": 3.2, "turn_smoothing": 8.0, "camera_relative": false}
        }),
    );
    // The camera's yaw at the stuck tick, applied here so the controller sees the same direction.
    let cam = Quat::from_xyzw(-0.04402049, 0.5789541, 0.03132601, 0.8135681);
    let f = cam * Vec3::NEG_Z;
    let yaw = Quat::from_rotation_y((-f.x).atan2(-f.z));
    let wish = yaw * Vec3::new(-0.49, 0.0, 0.87);
    set_axes(&mut w, wish.x, -wish.z);
    let start = w.get::<Transform>(hero).unwrap().translation;
    let mut stalls = 0;
    let mut last = start;
    for _ in 0..120 {
        s.run_ticks(&mut w, 1);
        let p = w.get::<Transform>(hero).unwrap().translation;
        if (p - last).length() < 1e-4 {
            stalls += 1;
        }
        last = p;
    }
    let st = w.get::<CharacterState>(hero).unwrap();
    assert!(st.grounded, "still on the floor");
    assert_eq!(stalls, 0, "the character stalled {stalls} of 120 ticks");
    assert!((last - start).length() > 3.5, "walked {} m in 2 s at 2 m/s", (last - start).length());
    assert!((last.y - 0.02).abs() < 0.005, "rests on its 2 cm skin, got y = {}", last.y);
}

/// Long walks in every direction over the slab: no stall on any tick, and the resting height never
/// creeps into the skin (the drift that eventually trapped that recording).
#[test]
fn long_walks_never_stall_or_sink() {
    for k in 0..16 {
        let (mut w, mut s) = new_world();
        slab(&mut w);
        let a = k as f32 / 16.0 * std::f32::consts::TAU;
        let ch = spawn(
            &mut w,
            "ch",
            json!({"Transform": {"translation": [0.3 * k as f32, 0.02, -0.2 * k as f32]},
                   "CharacterController": {"speed": 2.0, "camera_relative": false}}),
        );
        // Wander: change heading every second so every quadrant of the slab gets crossed.
        let mut last = w.get::<Transform>(ch).unwrap().translation;
        let mut min_y = f32::MAX;
        for t in 0..1800 {
            let h = a + (t / 60) as f32 * 0.7;
            set_axes(&mut w, h.cos(), h.sin());
            s.run_ticks(&mut w, 1);
            let p = w.get::<Transform>(ch).unwrap().translation;
            assert!((p - last).length() > 0.02, "heading {k}: stalled at tick {t}, {p}");
            min_y = min_y.min(p.y);
            last = p;
        }
        assert!(min_y > 0.015, "heading {k}: sank into the skin, min y {min_y}");
    }
}

#[test]
fn debug_report_explains_the_ground_and_neighbours() {
    let (mut w, mut s) = new_world();
    slab(&mut w);
    spawn(
        &mut w,
        "crate",
        json!({"Transform": {"translation": [1.0, 0.5, 0]}, "Collider": {"shape": {"type": "box", "half_extents": [0.5, 0.5, 0.5]}}}),
    );
    let ch = spawn(
        &mut w,
        "ch",
        json!({"Transform": {"translation": [0, 0.02, 0]}, "CharacterController": {"disabled": true}}),
    );
    // Before any step there is no live physics state: the report builds one on a copy.
    let cold = velay_sim::debug_report(&w, ch, 3.0, 10);
    assert_eq!(cold["live"], false);
    assert_eq!(cold["nearby"][0]["name"], "floor", "{cold:#}");
    s.run_ticks(&mut w, 5);
    let r = velay_sim::debug_report(&w, ch, 3.0, 10);
    assert_eq!(r["live"], true);
    assert_eq!(r["body"]["kind"], "kinematic");
    assert_eq!(r["colliders"][0]["shape"], "capsule");
    let nearby = r["nearby"].as_array().unwrap();
    assert_eq!(nearby[0]["name"], "floor", "{r:#}");
    assert!(nearby[0]["distance"].as_f64().unwrap().abs() < 0.03, "{r:#}");
    assert_eq!(nearby[0]["normal"], json!([0.0, 1.0, 0.0]));
    assert_eq!(nearby[1]["name"], "crate");
    assert!((nearby[1]["distance"].as_f64().unwrap() - 0.2).abs() < 0.01, "{r:#}");
    assert_eq!(r["ground"]["probe"]["walkable"], true);
    assert!(r["ground"]["probe"]["correction"].as_f64().unwrap().abs() < 1e-3);
    assert_eq!(r["state"]["grounded"], true);
    assert!(r["warnings"][0].as_str().unwrap().contains("disabled"));
}

#[test]
fn world_axes_ignore_the_camera() {
    let (mut w, mut s) = new_world();
    slab(&mut w);
    // A camera looking along +X: camera-relative move_y would walk +X; world axes must not turn.
    spawn(&mut w, "cam", json!({"Transform": {"translation": [-5, 2, 0], "rotation": [0, -90, 0]}, "Camera": {}}));
    let ch = spawn(&mut w, "ch", json!({"Transform": {"translation": [0, 0.02, 0]}, "CharacterController": {}}));
    let mut input = Input::default();
    input.axes.insert(velay_sim::MOVE_WORLD_Z.into(), 1.0);
    input.axes.insert("move_y".into(), 1.0); // ignored while a world axis is set
    w.insert_resource(input);
    s.run_ticks(&mut w, 60);
    let p = w.get::<Transform>(ch).unwrap().translation;
    assert!((p.z - 4.0).abs() < 0.1 && p.x.abs() < 0.01, "walked 4 m along world +Z: {p}");
}
