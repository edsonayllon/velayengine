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
    assert!(w.get::<Ragdoll>(hero).unwrap().hips[2] < -0.2);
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
    assert!(g.error.unwrap().contains("stand") && g.state == "stand");
}
