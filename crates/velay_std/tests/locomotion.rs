//! Standard locomotion: any entity with an `Animator` walks, runs and
//! idles from how it actually moves, whatever moves it.

use serde_json::{Value, json};
use velay_core::{EntityId, Input, Schedule, Time, Transform, World};
use velay_forge::Animator;

fn new_world() -> (World, Schedule) {
    let mut w = World::new();
    velay_std::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    (w, velay_std::schedule())
}

fn spawn(w: &mut World, name: &str, components: Value) -> EntityId {
    let e = w.spawn();
    w.set_name(e, Some(name.into())).unwrap();
    for (c, v) in components.as_object().unwrap() {
        w.set_json(e, c, v.clone()).unwrap();
    }
    e
}

/// The clip it is playing or fading into.
fn clip(w: &World, e: EntityId) -> String {
    let a = w.get::<Animator>(e).unwrap();
    a.blend_to.unwrap_or(a.clip)
}

#[test]
fn waypoint_npc_walks_then_idles() {
    let (mut w, mut s) = new_world();
    let mira = spawn(
        &mut w,
        "mira",
        json!({"Transform": {}, "Animator": {"clip": "idle"},
               "Waypoints": {"points": [[0, 0, 0], [4, 0, 0]], "speed": 1.2, "mode": "once", "face_direction": true}}),
    );
    s.run_ticks(&mut w, 30);
    assert_eq!(clip(&w, mira), "walk");
    let rate = w.get::<Animator>(mira).unwrap().speed;
    assert!((rate - 1.2 / 1.25).abs() < 0.1, "walk playback matches 1.2 m/s: {rate}");
    s.run_ticks(&mut w, 300); // arrives after ~3.3 s
    assert_eq!(clip(&w, mira), "idle");
}

#[test]
fn scripted_mover_runs_and_turns_to_face_its_travel() {
    let (mut w, mut s) = new_world();
    let ox = spawn(
        &mut w,
        "ox",
        json!({"Transform": {}, "Animator": {"clip": "idle"}, "Locomotion": {"face_movement": true, "turn_smoothing": 0}}),
    );
    // A game system moving it 4 m/s along +X (like a scene's `move` step): no controller at all.
    for _ in 0..60 {
        let mut t = w.get::<Transform>(ox).unwrap();
        t.translation.x += 4.0 / 60.0;
        w.insert(ox, t);
        s.run_ticks(&mut w, 1);
    }
    assert_eq!(clip(&w, ox), "run");
    let fwd = w.get::<Transform>(ox).unwrap().rotation * glam::Vec3::NEG_Z;
    assert!(fwd.x > 0.99, "faces +X, the way it moves: {fwd}");

    // Gestures are left alone, and so is an entity that opts out.
    let mut a = w.get::<Animator>(ox).unwrap();
    a.clip = "wave".into();
    a.blend_to = None;
    w.insert(ox, a);
    s.run_ticks(&mut w, 5);
    assert_eq!(clip(&w, ox), "wave");
    let frozen = spawn(
        &mut w,
        "statue",
        json!({"Transform": {}, "Animator": {"clip": "walk"}, "Locomotion": {"enabled": false}}),
    );
    s.run_ticks(&mut w, 30);
    assert_eq!(clip(&w, frozen), "walk", "enabled: false leaves the Animator to the game");
}

#[test]
fn teleport_is_not_a_sprint() {
    let (mut w, mut s) = new_world();
    let e = spawn(&mut w, "hero", json!({"Transform": {}, "Animator": {"clip": "idle"}}));
    s.run_ticks(&mut w, 2);
    let mut t = w.get::<Transform>(e).unwrap();
    t.translation.x = 50.0;
    w.insert(e, t);
    s.run_ticks(&mut w, 5);
    assert_eq!(clip(&w, e), "idle");
}
