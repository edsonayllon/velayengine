//! Figures in the standard game's real physics: feet on stairs, ragdolls on floors, clips that
//! move their entity, and graphs that pick the clips.

use glam::{Mat4, Vec3};
use serde_json::{Value, json};
use velay_core::{EntityId, Input, Pose, Schedule, Time, Transform, World};
use velay_forge::animator::standard_rig;
use velay_forge::humanoid::bone;
use velay_forge::{Animator, Ragdoll, RootMotion};
use velay_std::AnimationStates;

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

fn block(w: &mut World, name: &str, at: [f32; 3], half: [f32; 3]) -> EntityId {
    let shape = json!({"type": "box", "half_extents": half});
    spawn(w, name, json!({"Transform": {"translation": at}, "Collider": {"shape": shape}}))
}

/// Where a bone is, in the world.
fn at(w: &World, e: EntityId, name: &str) -> Vec3 {
    let rig = standard_rig();
    let i = bone(name);
    let bind = Mat4::from_cols_array(&rig.skeleton.bones[i].inverse_bind).inverse();
    let m = Mat4::from_cols_array(&w.get::<Pose>(e).unwrap().joints[i]) * bind;
    (velay_core::global_transforms(w)[&e] * m).w_axis.truncate()
}

#[test]
fn a_character_on_a_kerb_has_a_foot_on_each_level() {
    let (mut w, mut s) = new_world();
    block(&mut w, "road", [0.0, -0.5, 0.0], [10.0, 0.5, 10.0]);
    block(&mut w, "kerb", [5.05, 0.0, 0.0], [5.0, 0.15, 10.0]);
    let place = json!({"translation": [0, 0.16, 0]});
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": place, "CharacterController": {}, "Animator": {"clip": "idle"}, "FootPlant": {}}),
    );
    s.run_ticks(&mut w, 90);
    let sole = standard_rig().skeleton.bones[bone("foot_l")].inverse_bind;
    let ankle = Mat4::from_cols_array(&sole).inverse().w_axis.y;
    assert!((at(&w, hero, "foot_r").y - ankle - 0.15).abs() < 0.03, "{}", at(&w, hero, "foot_r").y);
    assert!((at(&w, hero, "foot_l").y - ankle).abs() < 0.03, "{}", at(&w, hero, "foot_l").y);
}

#[test]
fn a_ragdoll_lies_on_the_real_floor_and_not_on_itself() {
    let (mut w, mut s) = new_world();
    block(&mut w, "floor", [0.0, -0.5, 0.0], [10.0, 0.5, 10.0]);
    block(&mut w, "wall", [0.0, 1.0, -1.2], [5.0, 1.0, 0.2]);
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {}, "CharacterController": {}, "Animator": {"clip": "idle"},
            "Ragdoll": {"limp": true, "push": [0, 0, -6]}}),
    );
    s.run_ticks(&mut w, 240);
    for name in ["head", "hips", "hand_l", "hand_r", "foot_l", "foot_r"] {
        let p = at(&w, hero, name);
        assert!(p.y > -0.02 && p.y < 1.0 && p.z > -1.05, "{name} is at {p}");
    }
    assert!(at(&w, hero, "hips").y < 0.5);
    let hips = w.get::<Ragdoll>(hero).unwrap().hips;
    assert!(hips[2] < -0.2, "the push carries it: {hips:?}");
}

/// Wedged between a wall and the floor, its knees are pulled one way and pushed the other.
#[test]
fn a_fallen_figure_lies_still() {
    for (x, z) in [(0, -6), (0, -3), (3, -6), (-5, -8), (2, -2), (0, 5), (7, 0)] {
        let (mut w, mut s) = new_world();
        block(&mut w, "floor", [0.0, -0.5, 0.0], [20.0, 0.5, 20.0]);
        block(&mut w, "wall", [0.0, 1.0, -1.2], [5.0, 1.0, 0.2]);
        let doll = json!({"limp": true, "push": [x, 0, z]});
        let parts = json!({"Transform": {}, "CharacterController": {}, "Animator": {"clip": "idle"}, "Ragdoll": doll});
        let hero = spawn(&mut w, "hero", parts);
        s.run_ticks(&mut w, 150);
        let hips = |w: &World| Vec3::from_array(w.get::<Ragdoll>(hero).unwrap().hips);
        let lies = hips(&w);
        assert!(lies.y < 0.3, "pushed by {x}, {z} it is still up at {lies}");
        for _ in 0..90 {
            s.step(&mut w);
            assert!(hips(&w).distance(lies) < 0.15, "pushed by {x}, {z} it lay at {lies} and then was at {}", hips(&w));
        }
    }
}

#[test]
fn a_clip_carries_its_entity_and_lands_where_it_is_sent() {
    let (mut w, mut s) = new_world();
    let turned = json!({"rotation": [0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2]});
    let hero = spawn(&mut w, "hero", json!({"Transform": turned, "Animator": {"clip": "walk"}, "RootMotion": {}}));
    s.run_ticks(&mut w, 120);
    let speed = standard_rig().clip("walk").unwrap().speed;
    let p = w.get::<Transform>(hero).unwrap().translation;
    // Turned a quarter to the left, ahead is -X.
    assert!((p.x + speed * 2.0).abs() < 0.05 && p.z.abs() < 0.05, "{p}");
    assert_eq!(w.get::<Animator>(hero).unwrap().clip, "walk", "its own speed doesn't pick its clip");

    // A warp has it at a place at a moment, though the clip would have gone elsewhere.
    let goal = Vec3::new(0.4, 0.3, -2.5);
    let hero = spawn(
        &mut w,
        "mira",
        json!({"Transform": {}, "Animator": {"clip": "walk"}, "RootMotion": {"warp": {"point": goal, "by": 1.0}}}),
    );
    s.run_ticks(&mut w, 61);
    let p = w.get::<Transform>(hero).unwrap().translation;
    assert!(p.distance(goal) < 0.05, "{p}");
}

#[test]
fn a_controller_walks_its_clip_into_a_wall_and_stops() {
    let (mut w, mut s) = new_world();
    block(&mut w, "floor", [0.0, -0.5, 0.0], [10.0, 0.5, 10.0]);
    block(&mut w, "wall", [0.0, 1.0, -2.0], [5.0, 1.0, 0.2]);
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {}, "CharacterController": {}, "Animator": {"clip": "walk"}, "RootMotion": {}}),
    );
    s.run_ticks(&mut w, 60);
    let p = w.get::<Transform>(hero).unwrap().translation;
    assert!(p.z < -0.8, "{p}");
    s.run_ticks(&mut w, 200);
    let p = w.get::<Transform>(hero).unwrap().translation;
    assert!(p.z > -1.6 && p.z < -1.3, "{p}");
    assert!((w.get::<RootMotion>(hero).unwrap().velocity[2] + 1.25).abs() < 0.3);
}

#[test]
fn a_graph_goes_where_its_conditions_lead() {
    let (mut w, mut s) = new_world();
    let graph = json!({
        "state": "stand",
        "states": {
            "stand": {"clip": "idle"},
            "go": {"clip": "walk", "speed": 1.2},
            "bow": {"clip": "kneel", "then": "stand"},
        },
        "transitions": [
            {"to": "bow", "event": "greeted"},
            {"from": "bow", "to": "go", "after": 0.5, "when": [{"param": "speed", "above": 0.3}]},
            {"from": "stand", "to": "go", "when": [{"param": "speed", "above": 0.3}]},
            {"from": "go", "to": "stand", "when": [{"param": "speed", "below": 0.2}]},
        ],
    });
    let hero = spawn(&mut w, "hero", json!({"Transform": {}, "Animator": {}, "AnimationStates": graph}));
    let mut walk = |w: &mut World, v: f32, ticks: u32| {
        for _ in 0..ticks {
            let mut t = w.get::<Transform>(hero).unwrap();
            t.translation.z -= v / 60.0;
            w.insert(hero, t);
            s.step(w);
        }
    };
    let now = |w: &World| (w.get::<AnimationStates>(hero).unwrap().state, w.get::<Animator>(hero).unwrap());
    walk(&mut w, 0.0, 10);
    assert_eq!((now(&w).0.as_str(), now(&w).1.clip.as_str()), ("stand", "idle"));
    walk(&mut w, 2.0, 30);
    let (state, a) = now(&w);
    assert_eq!((state.as_str(), a.clip.as_str(), a.speed), ("go", "walk", 1.2));
    // Greeted, it bows at once, and may be walked out of it only after half a second.
    velay_sim::emit_next(&mut w, "greeted", Some(hero), json!({}));
    walk(&mut w, 2.0, 2);
    assert_eq!(now(&w).0, "bow");
    walk(&mut w, 2.0, 20);
    assert_eq!(now(&w).0, "bow");
    walk(&mut w, 2.0, 15);
    assert_eq!(now(&w).0, "go");
    // Left alone the bow ends and leads on by itself.
    walk(&mut w, 0.0, 60);
    velay_sim::emit_next(&mut w, "greeted", Some(hero), json!({}));
    walk(&mut w, 0.0, 60);
    assert_eq!(now(&w).0, "bow");
    walk(&mut w, 0.0, 80);
    assert_eq!(now(&w).0, "stand");
    let told: Vec<_> = velay_sim::drain_events(&mut w)
        .into_iter()
        .filter(|e| e.kind == "animation_state")
        .map(|e| e.data["to"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(told, ["stand", "go", "bow", "go", "stand", "bow", "stand"]);
    // A state that isn't there is said, and changes nothing.
    let mut g = w.get::<AnimationStates>(hero).unwrap();
    g.state = "fly".into();
    w.insert(hero, g);
    walk(&mut w, 0.0, 1);
    let g = w.get::<AnimationStates>(hero).unwrap();
    assert!(g.error.unwrap().contains("stand") && g.playing == "stand");
}

/// Every kind of ground there is, flat at y = 0.
fn grounds() -> [Value; 3] {
    [
        json!({"Transform": {"translation": [0, -0.5, 0]},
            "Collider": {"shape": {"type": "box", "half_extents": [10, 0.5, 10]}}}),
        json!({"Transform": {}, "Collider": {"shape": {"type": "heightfield", "rows": 9, "cols": 9,
            "heights": vec![0.0; 81], "size": [20, 20]}}}),
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}},
            "Collider": {"shape": {"type": "mesh_from_renderer"}}}),
    ]
}

#[test]
fn a_ragdoll_lies_on_ground_made_of_triangles_too() {
    for ground in grounds() {
        let (mut w, mut s) = new_world();
        spawn(&mut w, "ground", ground.clone());
        let hero = spawn(
            &mut w,
            "hero",
            json!({"Transform": {"translation": [0.3, 0.02, 0.2]}, "Animator": {"clip": "idle"},
                "Ragdoll": {"limp": true, "push": [0, -4, 5]}}),
        );
        for t in 0..240 {
            s.run_ticks(&mut w, 1);
            for name in ["head", "hips", "hand_l", "hand_r", "foot_l", "foot_r"] {
                let y = at(&w, hero, name).y;
                assert!(y > -0.03, "{name} is at {y} on tick {t}, through {ground}");
            }
        }
        assert!(at(&w, hero, "hips").y < 0.5);
    }
}

#[test]
fn feet_leave_the_ground_with_a_jump() {
    let foot = |plant: bool| {
        let (mut w, mut s) = new_world();
        block(&mut w, "road", [0.0, -0.5, 0.0], [10.0, 0.5, 10.0]);
        let mut parts = json!({"Transform": {}, "CharacterController": {}, "Animator": {"clip": "idle"}});
        if plant {
            parts["FootPlant"] = json!({});
        }
        let hero = spawn(&mut w, "hero", parts);
        s.run_ticks(&mut w, 60);
        w.resource_mut::<Input>().unwrap().held.insert("jump".into());
        s.run_ticks(&mut w, 8);
        (at(&w, hero, "foot_l").y, w.get::<velay_sim::CharacterState>(hero).unwrap().grounded)
    };
    let (free, planted) = (foot(false), foot(true));
    assert!(!planted.1);
    assert!((free.0 - planted.0).abs() < 0.04, "{} and {}", free.0, planted.0);
}

#[test]
fn travel_ends_with_root_motion_and_leaves_the_wind_alone() {
    let (mut w, mut s) = new_world();
    block(&mut w, "floor", [0.0, -0.5, 0.0], [20.0, 0.5, 20.0]);
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {}, "CharacterController": {"external_velocity": [1, 0, 0]},
            "Animator": {"clip": "walk"}, "RootMotion": {}}),
    );
    s.run_ticks(&mut w, 60);
    let p = w.get::<Transform>(hero).unwrap().translation;
    assert!(p.z < -0.8 && p.x > 0.8, "carried by its clip and by the wind: {p}");
    w.insert(hero, RootMotion { enabled: false, ..Default::default() });
    s.run_ticks(&mut w, 2);
    let before = w.get::<Transform>(hero).unwrap().translation;
    s.run_ticks(&mut w, 60);
    let gone = w.get::<Transform>(hero).unwrap().translation - before;
    assert!(gone.z.abs() < 0.01 && gone.x > 0.8, "{gone}");
    // Nor does it slide on when its clip is taken from under it.
    w.insert(hero, RootMotion::default());
    s.run_ticks(&mut w, 5);
    let mut a = w.get::<Animator>(hero).unwrap();
    a.clip = "nothing".into();
    w.insert(hero, a);
    s.run_ticks(&mut w, 2);
    let before = w.get::<Transform>(hero).unwrap().translation;
    s.run_ticks(&mut w, 30);
    assert!((w.get::<Transform>(hero).unwrap().translation - before).z.abs() < 0.01);
}

#[test]
fn a_controller_is_warped_up_onto_a_ledge() {
    let (mut w, mut s) = new_world();
    block(&mut w, "floor", [0.0, -0.5, 0.0], [10.0, 0.5, 10.0]);
    let goal = Vec3::new(0.0, 1.0, -1.0);
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {}, "CharacterController": {}, "Animator": {"clip": "idle"},
            "RootMotion": {"warp": {"point": goal, "by": 0.8}}}),
    );
    s.run_ticks(&mut w, 30);
    // Standing still, the clip doesn't get to its moment, and nothing pulls.
    let mut a = w.get::<Animator>(hero).unwrap();
    a.playing = false;
    w.insert(hero, a.clone());
    s.run_ticks(&mut w, 2);
    let x = w.get::<Transform>(hero).unwrap().translation;
    s.run_ticks(&mut w, 20);
    assert!((w.get::<Transform>(hero).unwrap().translation - x).z.abs() < 0.01);
    a.playing = true;
    w.insert(hero, a);
    let mut nearest = f32::MAX;
    for _ in 0..30 {
        s.run_ticks(&mut w, 1);
        nearest = nearest.min(w.get::<Transform>(hero).unwrap().translation.distance(goal));
    }
    assert!(nearest < 0.06, "{nearest}");
    assert!(w.get::<RootMotion>(hero).unwrap().warp.is_none(), "its moment past, it is done");
}

#[test]
fn a_warp_goes_by_the_clip_it_was_given_for() {
    let (mut w, mut s) = new_world();
    let hero = spawn(&mut w, "hero", json!({"Transform": {}, "Animator": {"clip": "idle"}, "RootMotion": {}}));
    s.run_ticks(&mut w, 90);
    // Well into one clip, it fades to another and is to be somewhere half a second into that one.
    let goal = Vec3::new(0.0, 0.0, -2.0);
    let mut a = w.get::<Animator>(hero).unwrap();
    a.blend_to = Some("walk".into());
    w.insert(hero, a);
    let warp = json!({"warp": {"point": goal, "by": 0.5}});
    w.set_json(hero, "RootMotion", warp).unwrap();
    let mut on_time = f32::MAX;
    for _ in 0..32 {
        s.run_ticks(&mut w, 1);
        if w.get::<RootMotion>(hero).unwrap().warp.is_some() {
            assert_eq!(w.get::<RootMotion>(hero).unwrap().warp.unwrap().clip, "walk");
        }
        on_time = on_time.min(w.get::<Transform>(hero).unwrap().translation.distance(goal));
    }
    assert!(on_time < 0.05, "{on_time}");
}

#[test]
fn travel_is_that_of_everything_that_plays() {
    let gone = |parts: Value| {
        let (mut w, mut s) = new_world();
        let hero = spawn(&mut w, "hero", parts);
        s.run_ticks(&mut w, 120);
        -w.get::<Transform>(hero).unwrap().translation.z
    };
    let walk = gone(json!({"Transform": {}, "Animator": {"clip": "walk"}, "RootMotion": {}}));
    let run = gone(json!({"Transform": {}, "Animator": {"clip": "run"}, "RootMotion": {}}));
    let mixed = gone(json!({"Transform": {}, "RootMotion": {},
        "Animator": {"clip": "walk", "mix": "run", "mix_weight": 0.5}}));
    assert!(mixed > walk * 1.2 && mixed < run * 0.95, "{walk} {mixed} {run}");
    let space = json!({"at": [2, 0], "clips": [{"clip": "walk", "at": [1, 0]}, {"clip": "run", "at": [3, 0]}]});
    let between = gone(json!({"Transform": {}, "RootMotion": {}, "Animator": {"clip": "idle"}, "BlendSpace": space}));
    assert!(between > walk * 1.2 && between < run * 0.95, "{walk} {between} {run}");
}

fn graph_of(w: &World, e: EntityId) -> AnimationStates {
    w.get::<AnimationStates>(e).unwrap()
}

#[test]
fn a_state_can_start_itself_again_and_hears_what_comes_late() {
    let (mut w, mut s) = new_world();
    // A system after everything else in the tick says it was hit.
    s.add("late", |w: &mut World| {
        let tick = w.resource::<Time>().unwrap().tick;
        if tick == 10 || tick == 30 {
            let e = w.find("hero");
            velay_sim::emit(w, "struck", e, json!({}));
        }
    });
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {}, "Animator": {}, "AnimationStates": {
            "state": "stand",
            "states": {"stand": {"clip": "idle"}, "hit": {"clip": "kneel"}},
            "transitions": [{"from": "stand", "to": "hit", "event": "struck"},
                {"from": "hit", "to": "hit", "event": "struck"}]}}),
    );
    s.run_ticks(&mut w, 9);
    assert_eq!(graph_of(&w, hero).state, "stand");
    s.run_ticks(&mut w, 2);
    assert_eq!(graph_of(&w, hero).state, "hit");
    s.run_ticks(&mut w, 19);
    assert!(w.get::<Animator>(hero).unwrap().time > 0.3);
    s.run_ticks(&mut w, 2);
    assert_eq!(graph_of(&w, hero).state, "hit");
    assert!(w.get::<Animator>(hero).unwrap().time < 0.05, "hit again, it starts again");
}

#[test]
fn a_state_that_is_not_there_is_said_until_it_is_put_right() {
    let (mut w, mut s) = new_world();
    let states = json!({"stand": {"clip": "idle"}});
    for wrong in ["", "stnad"] {
        let hero = spawn(
            &mut w,
            if wrong.is_empty() { "hero" } else { "mira" },
            json!({"Transform": {}, "Animator": {}, "AnimationStates": {"state": wrong, "states": states}}),
        );
        s.run_ticks(&mut w, 5);
        assert!(graph_of(&w, hero).error.unwrap().contains("stand"));
        let mut g = graph_of(&w, hero);
        g.state = "stand".into();
        w.insert(hero, g);
        s.run_ticks(&mut w, 1);
        assert_eq!((graph_of(&w, hero).error, graph_of(&w, hero).playing), (None, "stand".into()));
    }
}

#[test]
fn a_figure_with_a_graph_still_turns_to_where_it_goes() {
    let (mut w, mut s) = new_world();
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {}, "Animator": {}, "Locomotion": {"face_movement": true},
            "AnimationStates": {"state": "stand", "states": {"stand": {"clip": "idle"}}}}),
    );
    for _ in 0..90 {
        let mut t = w.get::<Transform>(hero).unwrap();
        t.translation.x += 2.0 / 60.0;
        w.insert(hero, t);
        s.step(&mut w);
    }
    let ahead = w.get::<Transform>(hero).unwrap().rotation * Vec3::NEG_Z;
    assert!(ahead.x > 0.95, "{ahead}");
}

#[test]
fn a_matched_figure_walks_as_it_goes() {
    let (mut w, mut s) = new_world();
    block(&mut w, "road", [0.0, -0.5, 0.0], [50.0, 0.5, 50.0]);
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {"translation": [0, 0.01, 0]}, "Animator": {}, "MotionMatch": {}, "Velocity": {"linear": [0, 0, 0]}}),
    );
    let clip = |w: &World| w.get::<Animator>(hero).unwrap().clip;
    s.run_ticks(&mut w, 60);
    assert_eq!(clip(&w), "idle");
    let mut before: Option<Vec<Vec3>> = None;
    let bones = ["foot_l", "foot_r", "hand_l", "head"];
    for (speed, want) in [(1.25, "walk"), (3.2, "run"), (0.0, "idle")] {
        for _ in 0..120 {
            let mut t = w.get::<Transform>(hero).unwrap();
            t.translation.z -= speed / 60.0;
            w.insert(hero, t);
            s.run_ticks(&mut w, 1);
            // Passing from clip to clip, nothing on it leaps.
            let now: Vec<Vec3> = bones.iter().map(|b| at(&w, hero, b)).collect();
            if let Some(b) = &before {
                let most = b.iter().zip(&now).map(|(a, b)| a.distance(*b)).fold(0.0, f32::max);
                assert!(most < 0.22, "{most} m in a tick at {speed}");
            }
            before = Some(now);
        }
        assert_eq!(clip(&w), want);
    }
    // One that turns is told so.
    w.set_json(hero, "Spin", json!({"axis": [0, 1, 0], "degrees_per_second": 90})).unwrap();
    s.run_ticks(&mut w, 60);
    let m = w.get::<velay_forge::MotionMatch>(hero).unwrap();
    assert!((m.turning - 90.0).abs() < 5.0 && m.error.is_none(), "{m:?}");
    w.set_json(hero, "MotionMatch", json!({"clips": ["fly"]})).unwrap();
    s.run_ticks(&mut w, 1);
    assert!(w.get::<velay_forge::MotionMatch>(hero).unwrap().error.unwrap().contains("fly"));
}

#[test]
fn bones_are_worked_by_hand() {
    let (mut w, mut s) = new_world();
    let pose = |w: &World, e, a: &str, b: &str| (at(w, e, b) - at(w, e, a)).normalize();
    let plain = spawn(&mut w, "plain", json!({"Transform": {}, "Animator": {"clip": "idle", "playing": false}}));
    spawn(&mut w, "lamp", json!({"Transform": {"translation": [5, 1.4, 0]}}));
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {}, "Animator": {"clip": "idle", "playing": false}, "BoneControls": {"controls": [
            {"bone": "upper_arm_r", "aim": {"target": "lamp", "along": true, "max_deg": 180}},
            {"bone": "upper_arm_l", "turn_deg": [90, 0, 0], "weight": 0.5},
            {"bone": "head", "move": [0, 0.2, 0]},
        ]}}),
    );
    s.run_ticks(&mut w, 120);
    let b = w.get::<velay_forge::BoneControls>(hero).unwrap();
    assert_eq!(b.error, None);
    // The right arm points at the lamp on its right; the left has gone half of a quarter turn forward.
    let arm = pose(&w, hero, "upper_arm_r", "lower_arm_r");
    let to = (Vec3::new(5.0, 1.4, 0.0) - at(&w, hero, "upper_arm_r")).normalize();
    assert!(arm.dot(to) > 0.97, "{arm} {to}");
    let (was, is) = (pose(&w, plain, "upper_arm_l", "lower_arm_l"), pose(&w, hero, "upper_arm_l", "lower_arm_l"));
    let up = |v: Vec3| (-v.z).atan2(-v.y).to_degrees();
    assert!((up(is) - up(was) - 45.0).abs() < 4.0, "{} {}", up(was), up(is));
    assert!((at(&w, hero, "head").y - at(&w, plain, "head").y - 0.2).abs() < 0.01);
    // A bone that follows another takes its turn over; one there isn't says so.
    let turning = json!({"op": "patch", "entity": "hero", "component": "BoneControls",
        "value": {"controls": [{"bone": "head", "turn_deg": [0, 40, 0]}]}});
    let turning: velay_core::Op = serde_json::from_value(turning).unwrap();
    // (Told again every tick, it gets there all the same.)
    for _ in 0..90 {
        velay_core::ops::apply_batch(&mut w, std::slice::from_ref(&turning)).unwrap();
        s.run_ticks(&mut w, 1);
    }
    assert!(w.get::<velay_forge::BoneControls>(hero).unwrap().now[0].shown > 0.99);
    let follow = json!({"controls": [{"bone": "upper_arm_l", "turn_deg": [60, 0, 0], "ease_time": 0},
        {"bone": "upper_arm_r", "follow": "upper_arm_l", "ease_time": 0}, {"bone": "tail"}]});
    w.set_json(hero, "BoneControls", follow).unwrap();
    s.run_ticks(&mut w, 2);
    assert!(up(pose(&w, hero, "upper_arm_r", "lower_arm_r")) > 45.0);
    assert!(w.get::<velay_forge::BoneControls>(hero).unwrap().error.unwrap().contains("tail"));
}
