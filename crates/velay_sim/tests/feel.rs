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

#[test]
fn water_keeps_its_own_time_and_a_new_speed_changes_only_what_comes() {
    use velay_core::WaterBody;
    let (mut w, mut s) = new_world();
    let e = spawn(&mut w, json!({"Transform": {}, "WaterBody": {}}));
    let clock = |w: &World| w.get::<WaterBody>(e).unwrap().clock;
    s.run_ticks(&mut w, 60);
    assert!((clock(&w) - 1.0).abs() < 1e-3);
    // Copies of the world (captures, recordings) have it too.
    assert_eq!(clock(&w.clone()), clock(&w));
    let mut water = w.get::<WaterBody>(e).unwrap();
    water.speed = 0.0;
    w.insert(e, water);
    s.run_ticks(&mut w, 60);
    assert!((clock(&w) - 1.0).abs() < 1e-3, "held still where it was");
}

#[test]
fn every_ease_starts_at_the_start_and_lands_on_the_end() {
    use velay_sim::Ease::*;
    for e in [Linear, In, Out, InOut, BackOut, BackIn, BackInOut, Sine, ExpoOut, ElasticOut, BounceOut] {
        assert!(e.apply(0.0).abs() < 1e-5 && (e.apply(1.0) - 1.0).abs() < 1e-5, "{e:?}");
        // No jumps on the way.
        let most = (0..1000).map(|i| (e.apply((i + 1) as f32 / 1000.0) - e.apply(i as f32 / 1000.0)).abs());
        assert!(most.fold(0.0, f32::max) < 0.03, "{e:?}");
    }
    assert!((1..10).any(|i| BackIn.apply(i as f32 / 10.0) < -0.05), "draws back");
    assert!((1..10).any(|i| ElasticOut.apply(i as f32 / 10.0) > 1.05), "springs past");
    assert!((0..=100).all(|i| BounceOut.apply(i as f32 / 100.0) <= 1.0 + 1e-5), "never through the floor");
}

#[test]
fn a_landing_flattens_what_is_drawn_and_it_springs_back() {
    let (mut w, mut s) = new_world();
    spawn(
        &mut w,
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [60, 60]}}, "Collider": {}}),
    );
    let body = spawn(
        &mut w,
        json!({"Transform": {"translation": [0, 3, 0]}, "Collider": {"shape": {"type": "sphere", "radius": 0.5}}, "RigidBody": {}}),
    );
    let look = spawn(&mut w, json!({"Transform": {"scale": [2, 2, 2]}, "Squash": {}}));
    w.insert(look, velay_core::Parent { entity: body });
    let (mut lowest, mut volume) = (f32::MAX, 0.0f32);
    for _ in 0..240 {
        s.run_ticks(&mut w, 1);
        let k = w.get::<Transform>(look).unwrap().scale;
        lowest = lowest.min(k.y);
        volume = volume.max((k.x * k.y * k.z - 8.0).abs());
    }
    assert!((1.0..1.8).contains(&lowest), "it flattened: {lowest}");
    assert!(volume < 0.01, "and kept its volume: {volume}");
    let k = w.get::<Transform>(look).unwrap().scale;
    assert!((k.y - 2.0).abs() < 0.02, "and is back in shape: {k}");
    // A kick flattens it standing still.
    w.view_mut::<velay_sim::Squash>().get_mut(look).unwrap().kick = -0.3;
    s.run_ticks(&mut w, 1);
    assert!(w.get::<Transform>(look).unwrap().scale.y < 1.7);
}

#[test]
fn the_camera_leads_a_runner_and_ignores_small_moves() {
    // Runs a target along x at 5 m/s for two seconds, or hops it, and says where the camera is.
    let end = |settings: Value, path: &dyn Fn(f32) -> [f32; 3]| {
        let (mut w, mut s) = new_world();
        let t = spawn(&mut w, json!({"Transform": {}}));
        w.set_name(t, Some("hero".into())).unwrap();
        let mut c = json!({"target": "hero", "collide": false, "auto_behind": false, "smoothing": 0});
        c.as_object_mut().unwrap().extend(settings.as_object().unwrap().clone());
        let cam = spawn(&mut w, json!({"Transform": {}, "FollowCamera": c}));
        for i in 0..120 {
            w.view_mut::<Transform>().get_mut(t).unwrap().translation = path(i as f32 / 60.0).into();
            s.run_ticks(&mut w, 1);
        }
        w.get::<Transform>(cam).unwrap().translation
    };
    let run = |t: f32| [t * 5.0, 0.0, 0.0];
    let ahead = end(json!({"look_ahead": 0.4}), &run).x - end(json!({}), &run).x;
    assert!((1.8..2.1).contains(&ahead), "2 m of lead: {ahead}");
    let hop = |t: f32| [0.0, if t > 1.0 { 1.0 } else { 0.0 }, 0.0];
    let (held, free) = (end(json!({"dead_zone": [0, 1.5]}), &hop).y, end(json!({}), &hop).y);
    assert!((free - held - 1.0).abs() < 1e-3, "{free} {held}");
    let trailing = end(json!({"dead_zone": [0.5, 0]}), &run).x - end(json!({}), &run).x;
    assert!((trailing + 0.5).abs() < 1e-3, "it follows at the zone's edge: {trailing}");
}

#[test]
fn the_day_goes_round_and_moves_its_light() {
    let (mut w, mut s) = new_world();
    let sun =
        spawn(&mut w, json!({"Transform": {}, "Light": {}, "TimeOfDay": {"hour": 23.9, "hours_per_second": 1.0}}));
    s.run_ticks(&mut w, 60);
    let hour = w.get::<velay_core::TimeOfDay>(sun).unwrap().hour;
    assert!((hour - 0.9).abs() < 0.01, "past midnight: {hour}");
    let night = w.get::<velay_core::Light>(sun).unwrap().intensity;
    w.view_mut::<velay_core::TimeOfDay>().get_mut(sun).unwrap().hour = 12.0;
    s.run_ticks(&mut w, 1);
    let noon = w.get::<velay_core::Light>(sun).unwrap().intensity;
    assert!(noon > night * 3.0, "{noon} {night}");
    let down = w.get::<Transform>(sun).unwrap().rotation * glam::Vec3::NEG_Z;
    assert!(down.y < -0.3, "from above at noon: {down}");
}

#[test]
fn a_respawn_is_no_landing() {
    let (mut w, mut s) = new_world();
    let body = spawn(&mut w, json!({"Transform": {"translation": [0, 40, 0]}}));
    let look = spawn(&mut w, json!({"Transform": {}, "Squash": {}}));
    w.insert(look, velay_core::Parent { entity: body });
    let mut lowest = f32::MAX;
    for i in 0..90 {
        // Falls at 12 m/s, and half way is put back where it was.
        let y = 40.0 - (i % 45) as f32 * 0.2;
        w.view_mut::<Transform>().get_mut(body).unwrap().translation.y = y;
        s.run_ticks(&mut w, 1);
        // (Falling again from a stop does stretch it, a little.)
        if (45..50).contains(&i) {
            lowest = lowest.min(w.get::<Transform>(look).unwrap().scale.y);
        }
    }
    assert!(lowest > 0.99, "{lowest}");
}

#[test]
fn a_leading_camera_stays_on_the_runners_side_of_a_wall() {
    let (mut w, mut s) = new_world();
    spawn(
        &mut w,
        json!({"Transform": {"translation": [10.75, 2, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.5, 8, 20]}}, "Collider": {}}),
    );
    let t = spawn(&mut w, json!({"Transform": {}}));
    w.set_name(t, Some("hero".into())).unwrap();
    let cam = spawn(
        &mut w,
        json!({"Transform": {}, "FollowCamera": {"target": "hero", "auto_behind": false, "smoothing": 0, "look_ahead": 0.6}}),
    );
    for i in 0..118 {
        w.view_mut::<Transform>().get_mut(t).unwrap().translation.x = i as f32 / 12.0;
        s.run_ticks(&mut w, 1);
        let x = w.get::<Transform>(cam).unwrap().translation.x;
        assert!(x < 10.5, "through the wall at tick {i}: {x}");
    }
}
