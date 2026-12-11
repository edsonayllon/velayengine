//! End-to-end sim tests. Scenes are built the way agents build them: JSON components set by
//! name, then the standard schedule stepped headless with scripted `Input`.

use serde_json::{Value, json};
use velay_core::{EntityId, Input, Schedule, Time, Transform, World};
use velay_sim::{CharacterState, Event, Velocity};

fn new_world() -> (World, Schedule) {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    (w, velay_sim::schedule())
}

fn spawn(w: &mut World, name: &str, components: Value) -> EntityId {
    let e = w.spawn();
    if !name.is_empty() {
        w.set_name(e, Some(name.into())).unwrap();
    }
    for (c, v) in components.as_object().unwrap() {
        w.set_json(e, c, v.clone()).unwrap();
    }
    e
}

fn floor(w: &mut World) {
    spawn(
        w,
        "floor",
        json!({
            "Transform": {},
            "MeshRenderer": {"mesh": {"shape": "plane", "size": [60, 60]}},
            "Collider": {}
        }),
    );
}

fn player(w: &mut World, cc: Value) -> EntityId {
    spawn(
        w,
        "player",
        json!({
            "Transform": {"translation": [0, 0.02, 0]},
            "MeshRenderer": {"mesh": {"shape": "capsule", "radius": 0.3, "height": 1.8}},
            "CharacterController": cc
        }),
    )
}

fn walk(w: &mut World, move_y: f32) {
    let mut input = Input::default();
    input.axes.insert("move_y".into(), move_y);
    w.insert_resource(input);
}

fn pos(w: &World, e: EntityId) -> glam::Vec3 {
    w.get::<Transform>(e).unwrap().translation
}

#[test]
fn ball_comes_to_rest_on_floor() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let ball = spawn(
        &mut w,
        "ball",
        json!({
            "Transform": {"translation": [0, 3, 0]},
            "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}},
            "RigidBody": {}
        }),
    );
    s.run_ticks(&mut w, 300);
    let p = pos(&w, ball);
    assert!((p.y - 0.5).abs() < 0.02, "ball should rest with its center 0.5 m up, got {p}");
    assert!(p.x.abs() < 0.01 && p.z.abs() < 0.01, "ball drifted: {p}");
    let v = w.get::<Velocity>(ball).unwrap();
    assert!(glam::Vec3::from_array(v.linear).length() < 0.05, "ball still moving: {v:?}");
}

#[test]
fn bouncy_ball_and_gravity_settings() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    spawn(&mut w, "settings", json!({"PhysicsSettings": {"gravity": [0, -1.62, 0]}}));
    let ball = spawn(
        &mut w,
        "ball",
        json!({
            "Transform": {"translation": [0, 5.5, 0]},
            "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}},
            "RigidBody": {}
        }),
    );
    // Moon gravity: after 1 s a free fall covers 0.81 m (vs 4.9 m on Earth).
    s.run_ticks(&mut w, 60);
    let fell = 5.5 - pos(&w, ball).y;
    assert!((fell - 0.81).abs() < 0.05, "fell {fell} m in 1 s of moon gravity");
}

/// A 2D world at a unit per pixel: sprite bodies with box colliders, gravity in pixels. A crate
/// knocked off-centre and across the plane stays at z = 0 and turns only about Z, and comes to
/// rest on the ground sprite.
#[test]
fn flat_bodies_stay_in_the_plane() {
    let (mut w, mut s) = new_world();
    spawn(&mut w, "settings", json!({"PhysicsSettings": {"gravity": [0, -1500, 0]}}));
    spawn(
        &mut w,
        "ground",
        json!({
            "Transform": {"translation": [0, -16, 0]},
            "Sprite": {"size": [640, 32]},
            "RigidBody": {"kind": "fixed"},
            "Collider": {"shape": {"type": "box", "half_extents": [320, 16, 16]}}
        }),
    );
    let crate_ = spawn(
        &mut w,
        "crate",
        json!({
            "Transform": {"translation": [0, 200, 0], "rotation": [0, 0, 20]},
            "Sprite": {"size": [32, 32]},
            "RigidBody": {"flat": true},
            "Collider": {"shape": {"type": "box", "half_extents": [16, 16, 16]}},
            // Thrown sideways, out of the plane, and tumbling about every axis.
            "Velocity": {"linear": [60, 0, 400], "angular": [3, 5, 1]}
        }),
    );
    s.run_ticks(&mut w, 180);
    let t = w.get::<velay_core::Transform>(crate_).unwrap();
    assert!(t.translation.z.abs() < 1e-3, "it left the plane: {}", t.translation);
    assert!((t.translation.y - 16.0).abs() < 1.0, "it rests on the ground: {}", t.translation);
    assert!(t.translation.x > 10.0, "it kept its sideways throw: {}", t.translation);
    let (axis, _) = t.rotation.to_axis_angle();
    assert!(axis.x.abs() < 1e-3 && axis.y.abs() < 1e-3, "it turned out of the plane: {axis}");
}

#[test]
fn setting_velocity_launches_a_body_and_teleport_works() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let ball = spawn(
        &mut w,
        "ball",
        json!({"Transform": {"translation": [0, 0.5, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere"}}, "RigidBody": {}}),
    );
    s.run_ticks(&mut w, 30);
    w.set_json(ball, "Velocity", json!({"linear": [0, 6, 0]})).unwrap();
    s.run_ticks(&mut w, 20);
    assert!(pos(&w, ball).y > 1.5, "launched ball should be in the air: {}", pos(&w, ball));
    // An agent moving the Transform teleports the body.
    w.set_json(ball, "Transform", json!({"translation": [10, 0.5, 0]})).unwrap();
    s.run_ticks(&mut w, 1);
    assert!((pos(&w, ball).x - 10.0).abs() < 0.1, "teleport ignored: {}", pos(&w, ball));
}

#[test]
fn character_walks_forward() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let p = player(&mut w, json!({"camera_relative": false}));
    s.run_ticks(&mut w, 10); // settle
    let start = pos(&w, p);
    walk(&mut w, 1.0);
    s.run_ticks(&mut w, 60);
    let end = pos(&w, p);
    let moved = start.z - end.z;
    assert!((moved - 4.0).abs() < 0.3, "walked {moved} m in 1 s at 4 m/s");
    assert!((end.y - start.y).abs() < 0.05, "should stay on flat ground: {start} -> {end}");
    let st = w.get::<CharacterState>(p).unwrap();
    assert!(st.grounded);
    // Faces the direction of travel (-Z).
    let f = w.get::<Transform>(p).unwrap().forward();
    assert!(f.z < -0.95, "facing {f}");
}

#[test]
fn character_runs_and_jumps() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let p = player(&mut w, json!({"camera_relative": false}));
    s.run_ticks(&mut w, 10);
    let mut input = Input::default();
    input.held.insert("jump".into());
    w.insert_resource(input);
    let mut peak = 0.0f32;
    for _ in 0..40 {
        s.step(&mut w);
        peak = peak.max(pos(&w, p).y);
    }
    // v²/2g = 49/40 ≈ 1.2 m above the start height.
    assert!(peak > 0.02 + 1.0, "jump peak {peak}");
    s.run_ticks(&mut w, 60);
    assert!(w.get::<CharacterState>(p).unwrap().grounded, "should land again");
    assert!(pos(&w, p).y < 1.0, "holding jump must not bunny-hop");
}

#[test]
fn character_climbs_small_step() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    // A 20 cm step starting 2 m ahead, 10 m deep.
    spawn(
        &mut w,
        "step",
        json!({
            "Transform": {"translation": [0, 0.1, -7]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [4, 0.2, 10]}},
            "Collider": {}
        }),
    );
    let p = player(&mut w, json!({"camera_relative": false}));
    s.run_ticks(&mut w, 10);
    let y0 = pos(&w, p).y;
    walk(&mut w, 1.0);
    s.run_ticks(&mut w, 90);
    let end = pos(&w, p);
    assert!(end.z < -4.0, "should have walked onto the step: {end}");
    assert!((end.y - (y0 + 0.2)).abs() < 0.06, "should stand on the step: y0 {y0}, now {end}");
}

fn ramp(w: &mut World, deg: f32) {
    // A 10 m ramp whose low end touches the floor at z = -2 and rises toward -Z.
    let t = deg.to_radians();
    let (zc, yc) = (-2.0 - 5.0 * t.cos(), 5.0 * t.sin() - 0.1 * t.cos());
    spawn(
        w,
        "ramp",
        json!({
            "Transform": {"translation": [0, yc, zc], "rotation": [deg, 0, 0]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [4, 0.2, 10]}},
            "Collider": {}
        }),
    );
}

#[test]
fn character_climbs_gentle_slope_but_not_steep_one() {
    for (deg, climbs) in [(20.0, true), (60.0, false)] {
        let (mut w, mut s) = new_world();
        floor(&mut w);
        ramp(&mut w, deg);
        let p = player(&mut w, json!({"camera_relative": false, "max_slope_deg": 45}));
        s.run_ticks(&mut w, 10);
        let y0 = pos(&w, p).y;
        walk(&mut w, 1.0);
        s.run_ticks(&mut w, 90);
        let rise = pos(&w, p).y - y0;
        if climbs {
            assert!(rise > 1.0, "{deg}° slope: should climb, rose {rise}");
        } else {
            assert!(rise < 0.4, "{deg}° slope: should be blocked, rose {rise}");
        }
    }
}

#[test]
fn character_pushes_dynamic_boxes() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let crate_ = spawn(
        &mut w,
        "crate",
        json!({"Transform": {"translation": [0, 0.5, -2]}, "MeshRenderer": {"mesh": {"shape": "cube"}}, "RigidBody": {"mass": 5}}),
    );
    player(&mut w, json!({"camera_relative": false}));
    s.run_ticks(&mut w, 10);
    walk(&mut w, 1.0);
    s.run_ticks(&mut w, 90);
    assert!(pos(&w, crate_).z < -2.5, "the character should shove the crate along: {}", pos(&w, crate_));
}

fn kinds(events: &[Event]) -> Vec<String> {
    events.iter().map(|e| format!("{}:{}", e.kind, e.data["other"].as_str().unwrap_or("?"))).collect()
}

#[test]
fn trigger_emits_enter_and_exit() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    spawn(
        &mut w,
        "gate",
        json!({
            "Transform": {"translation": [0, 1, -3]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [3, 2, 1]}, "visible": false},
            "Trigger": {}
        }),
    );
    player(&mut w, json!({"camera_relative": false}));
    s.run_ticks(&mut w, 10);
    assert!(velay_sim::drain_events(&mut w).is_empty(), "no overlap yet");
    walk(&mut w, 1.0);
    s.run_ticks(&mut w, 120);
    let ev = velay_sim::drain_events(&mut w);
    assert_eq!(kinds(&ev), vec!["trigger_enter:player", "trigger_exit:player"], "{ev:?}");
    assert_eq!(ev[0].name.as_deref(), Some("gate"));
    assert!(ev[0].tick < ev[1].tick);
}

#[test]
fn trigger_filter_and_once() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    spawn(
        &mut w,
        "pad",
        json!({"Transform": {"translation": [0, 0.5, 0]}, "Collider": {"shape": {"type": "box", "half_extents": [3, 0.5, 3]}},
               "Trigger": {"filter": "coin", "once": true, "enter_event": "collected"}}),
    );
    // A dynamic ball without the tag falls through the pad: no event.
    spawn(
        &mut w,
        "rock",
        json!({"Transform": {"translation": [1, 3, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.2}}, "RigidBody": {}}),
    );
    // Two tagged balls: only the first one counts (`once`).
    spawn(
        &mut w,
        "c1",
        json!({"Transform": {"translation": [-1, 3, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.2}}, "RigidBody": {}, "Tags": ["coin"]}),
    );
    spawn(
        &mut w,
        "c2",
        json!({"Transform": {"translation": [-2, 4, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.2}}, "RigidBody": {}, "Tags": ["coin"]}),
    );
    s.run_ticks(&mut w, 120);
    let ev = velay_sim::drain_events(&mut w);
    assert_eq!(kinds(&ev), vec!["collected:c1"], "{ev:?}");
}

#[test]
fn follow_camera_ends_up_behind_target() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let p = player(&mut w, json!({"camera_relative": false}));
    let cam = spawn(
        &mut w,
        "cam",
        json!({"Camera": {}, "FollowCamera": {"target": "player", "distance": 5, "height": 1.5, "pitch_deg": 15, "yaw_deg": 70}}),
    );
    walk(&mut w, 1.0);
    s.run_ticks(&mut w, 240);
    let (pp, cp) = (pos(&w, p), pos(&w, cam));
    // The player walks toward -Z, so "behind" is +Z of it.
    assert!((cp.x - pp.x).abs() < 0.5, "camera should be centered behind: player {pp}, camera {cp}");
    assert!(cp.z - pp.z > 3.5, "camera should trail the player: player {pp}, camera {cp}");
    assert!(cp.y > pp.y + 1.5, "camera should look down from above: {cp}");
    let f = w.get::<Transform>(cam).unwrap().forward();
    assert!(f.z < -0.8, "camera should look at the player: {f}");
}

#[test]
fn follow_camera_is_pulled_in_by_walls() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let p = player(&mut w, json!({"camera_relative": false}));
    spawn(
        &mut w,
        "wall",
        json!({"Transform": {"translation": [0, 2, 2]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [10, 4, 0.2]}}, "Collider": {}}),
    );
    let cam = spawn(&mut w, "cam", json!({"Camera": {}, "FollowCamera": {"target": "player", "pitch_deg": 0}}));
    s.run_ticks(&mut w, 30);
    let (pp, cp) = (pos(&w, p), pos(&w, cam));
    assert!(cp.z < 1.9 && cp.z > pp.z, "camera should stay in front of the wall: player {pp}, camera {cp}");
}

#[test]
fn camera_relative_movement_follows_camera_yaw() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let p = player(&mut w, json!({}));
    // Camera looking along +X: "forward" input should walk the player toward +X.
    spawn(&mut w, "cam", json!({"Camera": {}, "Transform": {"translation": [-5, 2, 0], "rotation": [0, -90, 0]}}));
    s.run_ticks(&mut w, 5);
    walk(&mut w, 1.0);
    s.run_ticks(&mut w, 30);
    let end = pos(&w, p);
    assert!(end.x > 1.5 && end.z.abs() < 0.1, "should walk along +X: {end}");
}

#[test]
fn behaviours_spin_bob_waypoints_timer_lifetime() {
    let (mut w, mut s) = new_world();
    let spinner = spawn(&mut w, "spinner", json!({"Transform": {}, "Spin": {"degrees_per_second": 90}}));
    let bob = spawn(
        &mut w,
        "bob",
        json!({"Transform": {"translation": [0, 1, 0]}, "Bob": {"amplitude": [0, 0.5, 0], "frequency_hz": 1}}),
    );
    let walker = spawn(
        &mut w,
        "walker",
        json!({"Transform": {}, "Waypoints": {"points": [[0, 0, 0], [2, 0, 0]], "speed": 2, "mode": "pingpong"}}),
    );
    spawn(&mut w, "clock", json!({"Timer": {"seconds": 0.5, "repeat": true, "event": "tick"}}));
    let fx = spawn(&mut w, "fx", json!({"Transform": {}, "Lifetime": {"seconds": 1}}));
    s.run_ticks(&mut w, 60); // 1 s

    let f = w.get::<Transform>(spinner).unwrap().forward();
    assert!(f.x < -0.99, "90°/s for 1 s turns -Z to -X: {f}");
    // sin(2π·1 s·1 Hz) = 0: back at rest height.
    assert!((pos(&w, bob).y - 1.0).abs() < 1e-3, "bob at {}", pos(&w, bob));
    // 2 m/s for 1 s: reached [2,0,0] exactly... then turned back.
    s.run_ticks(&mut w, 30);
    assert!((pos(&w, walker).x - 1.0).abs() < 0.05, "pingpong walker at {}", pos(&w, walker));
    assert!(!w.contains(fx), "lifetime should despawn");

    let ev = velay_sim::drain_events(&mut w);
    let ticks = ev.iter().filter(|e| e.kind == "tick").count();
    assert_eq!(ticks, 3, "timer every 0.5 s over 1.5 s: {ev:?}");
    assert!(ev.iter().any(|e| e.kind == "expired" && e.name.as_deref() == Some("fx")));
    assert!(ev.iter().any(|e| e.kind == "waypoint_reached"));
}

#[test]
fn follow_and_look_at() {
    let (mut w, mut s) = new_world();
    spawn(
        &mut w,
        "leader",
        json!({"Transform": {"translation": [3, 0, 0]}, "Waypoints": {"points": [[3, 0, -10]], "speed": 1}}),
    );
    let pet = spawn(&mut w, "pet", json!({"Transform": {}, "Follow": {"target": "leader", "offset": [0, 0, 1]}}));
    let turret =
        spawn(&mut w, "turret", json!({"Transform": {"translation": [0, 0, 0]}, "LookAt": {"target": "leader"}}));
    s.run_ticks(&mut w, 60);
    let lp = pos(&w, w.find("leader").unwrap());
    assert!(pos(&w, pet).abs_diff_eq(lp + glam::Vec3::Z, 1e-4), "pet {} leader {lp}", pos(&w, pet));
    let f = w.get::<Transform>(turret).unwrap().forward();
    assert!(f.abs_diff_eq((lp - glam::Vec3::ZERO).normalize(), 1e-3), "turret faces {f}");
}

#[test]
fn audio_is_a_no_op_headless() {
    let (mut w, mut s) = new_world();
    spawn(&mut w, "music", json!({"AudioSource": {"asset": "assets/missing.ogg", "looping": true}}));
    spawn(&mut w, "ears", json!({"AudioListener": {}}));
    s.run_ticks(&mut w, 10);
    assert!(w.resource::<velay_sim::AudioEnabled>().is_none());
}

#[test]
fn components_round_trip_and_schemas() {
    let (w, _) = new_world();
    for name in [
        "RigidBody",
        "Collider",
        "Velocity",
        "PhysicsSettings",
        "Trigger",
        "CharacterController",
        "CharacterState",
        "FollowCamera",
        "Spin",
        "Bob",
        "Follow",
        "LookAt",
        "Lifetime",
        "Timer",
        "Waypoints",
        "AudioSource",
        "AudioListener",
    ] {
        assert!(w.is_registered(name), "{name} not registered");
        let info = w.component_infos().iter().find(|i| i.name == name).unwrap();
        assert!(info.schema().is_object());
    }
}

#[test]
fn removing_components_and_despawning_removes_bodies() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let a = spawn(&mut w, "a", json!({"Transform": {"translation": [0, 2, 0]}, "MeshRenderer": {}, "RigidBody": {}}));
    let b = spawn(&mut w, "b", json!({"Transform": {"translation": [3, 2, 0]}, "MeshRenderer": {}, "RigidBody": {}}));
    s.run_ticks(&mut w, 5);
    w.remove_json(a, "RigidBody");
    w.despawn(b);
    s.run_ticks(&mut w, 30);
    let y = pos(&w, a).y;
    s.run_ticks(&mut w, 30);
    assert_eq!(pos(&w, a).y, y, "a body without RigidBody must stop simulating");
    let st = w.resource::<velay_sim::PhysicsState>().unwrap();
    assert!(st.body_handle(a).is_none() && st.body_handle(b).is_none());
    // Turning it back into a fixed body keeps it in place.
    w.set_json(a, "RigidBody", json!({"kind": "fixed"})).unwrap();
    s.run_ticks(&mut w, 30);
    assert_eq!(pos(&w, a).y, y);
}

#[test]
fn kinematic_platform_carries_and_pushes() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    // A pusher sliding along +X with a kinematic Velocity shoves a crate.
    spawn(
        &mut w,
        "pusher",
        json!({"Transform": {"translation": [-2, 0.5, 0]}, "MeshRenderer": {}, "RigidBody": {"kind": "kinematic"}, "Velocity": {"linear": [2, 0, 0]}}),
    );
    let c =
        spawn(&mut w, "crate", json!({"Transform": {"translation": [0, 0.5, 0]}, "MeshRenderer": {}, "RigidBody": {}}));
    s.run_ticks(&mut w, 60);
    let pusher = pos(&w, w.find("pusher").unwrap());
    assert!((pusher.x - 0.0).abs() < 0.05, "kinematic velocity moves the transform: {pusher}");
    assert!(pos(&w, c).x > 0.9, "crate should be pushed ahead: {}", pos(&w, c));
}

#[test]
fn compound_collider_on_child_entity() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    // A body with no mesh of its own and a wide child collider: it lands on the child's shape.
    let body = spawn(
        &mut w,
        "body",
        json!({"Transform": {"translation": [0, 3, 0]}, "RigidBody": {"lock_rotation": true}, "Collider": {"shape": {"type": "sphere", "radius": 0.1}}}),
    );
    spawn(
        &mut w,
        "foot",
        json!({"Transform": {"translation": [0, -1, 0]}, "Parent": {"entity": body}, "Collider": {"shape": {"type": "box", "half_extents": [0.5, 0.1, 0.5]}}}),
    );
    s.run_ticks(&mut w, 180);
    let y = pos(&w, body).y;
    assert!((y - 1.1).abs() < 0.03, "body should rest on its child collider (1 m + 0.1 m): {y}");
}

#[test]
fn cloned_worlds_rebuild_physics_and_stay_deterministic() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    for i in 0..20 {
        spawn(
            &mut w,
            "",
            json!({"Transform": {"translation": [i as f32 * 0.3 - 3.0, 1.0 + i as f32 * 0.7, 0]}, "MeshRenderer": {}, "RigidBody": {}}),
        );
    }
    s.run_ticks(&mut w, 60);
    // World::clone drops resources (the rapier cache): both copies rebuild it from components.
    let run_copy = || {
        let mut c = w.clone();
        velay_sim::setup(&mut c);
        c.insert_resource(Time::default());
        let mut s2 = velay_sim::schedule();
        s2.run_ticks(&mut c, 120);
        c.hash()
    };
    let (a, b) = (run_copy(), run_copy());
    assert_eq!(a, b);
}

/// A busy scene: 200 dynamic bodies piling up plus a character walking through them under a
/// follow camera, 600 ticks, twice. The hashes must match exactly.
#[test]
fn determinism_200_bodies_and_character() {
    fn run() -> (String, String) {
        let (mut w, mut s) = new_world();
        floor(&mut w);
        for i in 0..200 {
            let (x, z, y) =
                ((i % 10) as f32 * 0.9 - 4.0, ((i / 10) % 5) as f32 * 0.9 - 6.0, 1.0 + (i / 50) as f32 * 1.1);
            let shape = if i % 3 == 0 {
                json!({"shape": "sphere", "radius": 0.35})
            } else {
                json!({"shape": "cube", "size": [0.6, 0.6, 0.6]})
            };
            spawn(
                &mut w,
                "",
                json!({
                    "Transform": {"translation": [x, y, z], "rotation": [i as f32 * 7.0, i as f32 * 13.0, 0]},
                    "MeshRenderer": {"mesh": shape},
                    "RigidBody": {"mass": 1.0 + (i % 4) as f32},
                    "Collider": {"restitution": 0.2, "friction": 0.6}
                }),
            );
        }
        player(&mut w, json!({}));
        spawn(&mut w, "cam", json!({"Camera": {}, "FollowCamera": {"target": "player"}}));
        spawn(
            &mut w,
            "gate",
            json!({"Transform": {"translation": [0, 1, -4]}, "Collider": {"shape": {"type": "box", "half_extents": [5, 1, 0.5]}}, "Trigger": {}}),
        );
        let start = w.hash();
        for t in 0..600u32 {
            let mut input = Input::default();
            input.axes.insert("move_y".into(), 1.0);
            input.axes.insert("move_x".into(), if (t / 120) % 2 == 0 { 0.5 } else { -0.5 });
            if t % 90 == 0 {
                input.held.insert("jump".into());
            }
            w.insert_resource(input);
            s.step(&mut w);
        }
        let n_events = velay_sim::drain_events(&mut w).len();
        assert!(n_events > 0, "the character should cross the gate");
        assert_ne!(w.hash(), start, "the scene should have moved");
        (w.hash(), format!("{n_events}"))
    }
    let a = run();
    let b = run();
    assert_eq!(a, b, "two runs of the same scene diverged");
}

/// An emitter's clock runs with the simulation, starts again from 0 when set there, and two
/// runs hash alike.
#[test]
fn particle_emitters_age_with_the_simulation() {
    let run = || {
        let (mut w, mut s) = new_world();
        let dust =
            spawn(&mut w, "dust", json!({"Transform": {}, "ParticleEmitter": {"shape": "ring", "velocity": "radial"}}));
        let age = |w: &World| w.get::<velay_core::ParticleEmitter>(dust).unwrap().age;
        assert_eq!(age(&w), 0.0);
        for _ in 0..30 {
            s.step(&mut w);
        }
        assert!((age(&w) - 0.5).abs() < 1e-3, "half a second in: {}", age(&w));
        // Set back to 0, a burst plays again from now.
        let mut p = w.get::<velay_core::ParticleEmitter>(dust).unwrap();
        p.age = 0.0;
        w.insert(dust, p);
        s.step(&mut w);
        assert!((age(&w) - 1.0 / 60.0).abs() < 1e-4);
        w.hash()
    };
    assert_eq!(run(), run());
}

/// Wind on a character: it drifts while standing still, walks slower into it and faster with
/// it, and keeps facing the way it walks.
#[test]
fn an_external_velocity_pushes_a_character() {
    let travel = |external: [f32; 3], move_y: f32| {
        let (mut w, mut s) = new_world();
        floor(&mut w);
        let p = player(&mut w, json!({"camera_relative": false, "external_velocity": external}));
        walk(&mut w, move_y);
        for _ in 0..60 {
            s.step(&mut w);
        }
        w.get::<Transform>(p).unwrap().translation
    };
    let still = travel([0.0; 3], 0.0);
    assert!(still[0].abs() < 0.01 && still[2].abs() < 0.01, "{still:?}");
    let blown = travel([2.0, 0.0, 0.0], 0.0);
    assert!((blown[0] - 2.0).abs() < 0.15 && blown[1].abs() < 0.1, "blown a second at 2 m/s: {blown:?}");
    // Walking is world -Z at 4 m/s; a 3 m/s headwind leaves 1, a tailwind makes 7.
    let (calm, head, tail) =
        (travel([0.0; 3], 1.0)[2], travel([0.0, 0.0, 3.0], 1.0)[2], travel([0.0, 0.0, -3.0], 1.0)[2]);
    assert!((calm + 4.0).abs() < 0.3, "{calm}");
    assert!((head + 1.0).abs() < 0.3, "into the wind: {head}");
    assert!((tail + 7.0).abs() < 0.3, "with the wind: {tail}");
}

/// Bodies can join a world that is already running: spawned on a later tick (with other bodies
/// about, or into an empty world), they fall and land like any other.
#[test]
fn a_body_spawned_mid_run_joins_the_simulation() {
    for with_floor in [true, false] {
        let (mut w, mut s) = new_world();
        if with_floor {
            floor(&mut w);
        }
        s.run_ticks(&mut w, 30);
        let ball = |w: &mut World, name: &str, x: f32| {
            let mesh = json!({"shape": "sphere", "radius": 0.5});
            spawn(
                w,
                name,
                json!({"Transform": {"translation": [x, 3, 0]}, "MeshRenderer": {"mesh": mesh}, "RigidBody": {}}),
            )
        };
        let first = ball(&mut w, "first", 0.0);
        s.run_ticks(&mut w, 5);
        let second = ball(&mut w, "second", 2.0);
        s.run_ticks(&mut w, 240);
        for b in [first, second] {
            let y = pos(&w, b).y;
            if with_floor {
                assert!((y - 0.5).abs() < 0.05, "it rests on the floor: {y}");
            } else {
                assert!(y < -20.0, "it keeps falling: {y}");
            }
        }
    }
}
