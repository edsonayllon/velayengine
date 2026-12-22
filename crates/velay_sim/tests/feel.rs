//! What makes controls and blows feel right: late and early jumps, hit stop, camera shake, wind.

use serde_json::{Value, json};
use velay_core::{CameraShake, EntityId, Environment, Input, Schedule, Time, Transform, World};
use velay_sim::CharacterState;

fn new_world() -> (World, Schedule) {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    (w, velay_sim::schedule())
}

fn spawn(w: &mut World, components: Value) -> EntityId {
    let e = w.spawn();
    for (c, v) in components.as_object().unwrap() {
        w.set_json(e, c, v.clone()).unwrap();
    }
    e
}

/// A ledge 5 m up whose edge is at z = -2, and a character on it.
fn ledge(controller: Value) -> (World, Schedule, EntityId) {
    let (mut w, mut s) = new_world();
    spawn(
        &mut w,
        json!({"Transform": {"translation": [0, 4.5, 3]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [10, 1, 10]}}, "Collider": {}}),
    );
    spawn(
        &mut w,
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [60, 60]}}, "Collider": {}}),
    );
    let mut c = json!({"camera_relative": false});
    c.as_object_mut().unwrap().extend(controller.as_object().unwrap().clone());
    let p = spawn(&mut w, json!({"Transform": {"translation": [0, 5.02, -1]}, "CharacterController": c}));
    s.run_ticks(&mut w, 5);
    assert!(w.get::<CharacterState>(p).unwrap().grounded);
    (w, s, p)
}

fn press(w: &mut World, jump: bool, forward: f32) {
    let mut i = Input::default();
    if jump {
        i.held.insert("jump".into());
    }
    i.axes.insert("move_y".into(), forward);
    w.insert_resource(i);
}

fn y(w: &World, e: EntityId) -> f32 {
    w.get::<Transform>(e).unwrap().translation.y
}

fn rising(w: &World, e: EntityId) -> bool {
    w.get::<CharacterState>(e).unwrap().vertical_speed > 1.0
}

/// Walks off the edge, waits `ticks` in the air, presses jump, and says whether it jumped.
fn jump_after_edge(controller: Value, ticks: u64) -> bool {
    let (mut w, mut s, p) = ledge(controller);
    press(&mut w, false, 1.0);
    let mut n = 0;
    while w.get::<CharacterState>(p).unwrap().grounded {
        s.step(&mut w);
        n += 1;
        assert!(n < 200, "it never left the ledge");
    }
    s.run_ticks(&mut w, ticks);
    press(&mut w, true, 1.0);
    s.step(&mut w);
    let jumped = rising(&w, p);
    // Let go and press again in the air: never a second jump.
    press(&mut w, false, 1.0);
    s.step(&mut w);
    press(&mut w, true, 1.0);
    let before = w.get::<CharacterState>(p).unwrap().vertical_speed;
    s.step(&mut w);
    assert!(w.get::<CharacterState>(p).unwrap().vertical_speed < before, "a second jump in the air");
    jumped
}

#[test]
fn a_jump_just_past_the_edge_still_counts() {
    assert!(jump_after_edge(json!({}), 3));
    assert!(!jump_after_edge(json!({}), 12), "far past the edge it is too late");
    assert!(!jump_after_edge(json!({"coyote_time": 0}), 1), "and with the grace off, at once");
}

/// Falls from a jump, taps jump `early` ticks before the ground, and says whether it jumps again.
fn jump_before_landing(controller: Value, early: u32) -> bool {
    let (mut w, mut s, p) = ledge(controller);
    let flight = |w: &mut World, s: &mut Schedule, tap: Option<u32>| {
        press(w, true, 0.0);
        s.step(w);
        press(w, false, 0.0);
        let mut n = 0;
        while !w.get::<CharacterState>(p).unwrap().grounded {
            if tap == Some(n) {
                press(w, true, 0.0);
            }
            s.step(w);
            if tap == Some(n) {
                press(w, false, 0.0);
            }
            n += 1;
            assert!(n < 200);
        }
        n
    };
    let n = flight(&mut w, &mut s, None);
    s.run_ticks(&mut w, 5);
    flight(&mut w, &mut s, Some(n - early));
    (0..3).any(|_| {
        s.step(&mut w);
        rising(&w, p)
    })
}

#[test]
fn a_jump_just_before_landing_is_kept() {
    assert!(jump_before_landing(json!({}), 4));
    assert!(!jump_before_landing(json!({}), 15), "long before landing it is forgotten");
    assert!(!jump_before_landing(json!({"jump_buffer": 0}), 4), "and with the buffer off, at once");
}

#[test]
fn a_hit_stop_holds_the_world_for_its_length() {
    let (mut w, mut s) = new_world();
    let ball = spawn(
        &mut w,
        json!({"Transform": {"translation": [0, 50, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere"}}, "RigidBody": {}}),
    );
    let lift = spawn(
        &mut w,
        json!({"Transform": {}, "MeshRenderer": {}, "RigidBody": {"kind": "kinematic"}, "Velocity": {"linear": [0, 1, 0]}}),
    );
    let timer = spawn(&mut w, json!({"Timer": {"seconds": 9}}));
    s.run_ticks(&mut w, 10);
    spawn(&mut w, json!({"HitStop": {"seconds": 0.05}}));
    let at = |w: &World| (y(w, ball), y(w, lift), w.get_json(timer, "Timer").unwrap()["elapsed"].as_f64().unwrap());
    let before = at(&w);
    s.run_ticks(&mut w, 3);
    assert_eq!(at(&w), before, "three ticks of a sixtieth stand still");
    s.step(&mut w);
    let after = at(&w);
    assert!(after.0 < before.0 && after.1 > before.1 && after.2 > before.2, "{before:?} -> {after:?}");
    assert!(!velay_core::held_still(&w));

    // A jump tapped while the world is held happens when it goes on.
    let (mut w, mut s, p) = ledge(json!({}));
    spawn(&mut w, json!({"HitStop": {"seconds": 0.1}}));
    s.step(&mut w);
    press(&mut w, true, 0.0);
    s.step(&mut w);
    press(&mut w, false, 0.0);
    s.run_ticks(&mut w, 5);
    assert!(rising(&w, p), "the jump was lost");
}

#[test]
fn shaking_moves_the_picture_not_the_camera_and_dies_away() {
    let run = || {
        let (mut w, mut s) = new_world();
        let cam = spawn(&mut w, json!({"Transform": {"translation": [0, 2, 5]}, "Camera": {}, "CameraShake": {}}));
        s.run_ticks(&mut w, 5);
        let calm = w.get::<CameraShake>(cam).unwrap();
        assert_eq!(calm.turn_deg, [0.0; 3]);
        w.set_json(cam, "CameraShake", json!({"trauma": 1.0})).unwrap();
        let mut most = 0.0f32;
        for _ in 0..20 {
            s.step(&mut w);
            let k = w.get::<CameraShake>(cam).unwrap();
            most = k.turn_deg.iter().fold(most, |m, v| m.max(v.abs()));
        }
        assert!(most > 0.4 && most <= 2.5, "turned {most} degrees");
        assert_eq!(w.get::<Transform>(cam).unwrap().translation, glam::Vec3::new(0.0, 2.0, 5.0));
        let hash = w.hash();
        s.run_ticks(&mut w, 60);
        let k = w.get::<CameraShake>(cam).unwrap();
        assert_eq!((k.trauma, k.turn_deg, k.offset), (0.0, [0.0; 3], [0.0; 3]));
        hash
    };
    assert_eq!(run(), run(), "the same shake every time");
}

#[test]
fn the_wind_keeps_time_only_when_something_sways() {
    let (mut w, mut s) = new_world();
    let env = spawn(&mut w, json!({"Environment": {}}));
    s.run_ticks(&mut w, 30);
    let clock = |w: &World| w.get::<Environment>(env).unwrap().wind.clock;
    assert_eq!(clock(&w), 0.0);
    spawn(&mut w, json!({"Transform": {}, "MeshRenderer": {}, "Sway": {}}));
    s.run_ticks(&mut w, 30);
    assert!((clock(&w) - 0.5).abs() < 1e-3);
    let mut e = w.get::<Environment>(env).unwrap();
    e.wind.strength = 0.0;
    w.insert(env, e);
    s.run_ticks(&mut w, 30);
    assert!((clock(&w) - 0.5).abs() < 1e-3, "still air");
}
