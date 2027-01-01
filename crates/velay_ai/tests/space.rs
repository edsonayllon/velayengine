//! Characters that fly and swim (`NavAgent::through`), through the same schedule a game runs.

use glam::Vec3;
use serde_json::{Value, json};
use velay_ai::{NavState, NavStatus};
use velay_core::{Schedule, Transform, World};

fn world(things: &[(&str, Value)]) -> World {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    velay_ai::setup(&mut w);
    add(&mut w, "floor", solid([0.0, -0.5, 0.0], [60.0, 1.0, 60.0]));
    for (name, parts) in things {
        add(&mut w, name, parts.clone());
    }
    w
}

fn add(w: &mut World, name: &str, parts: Value) {
    let e = w.spawn();
    w.set_name(e, Some(name.into())).unwrap();
    for (c, v) in parts.as_object().unwrap() {
        w.set_json(e, c, v.clone()).unwrap();
    }
}

fn solid(at: [f32; 3], size: [f32; 3]) -> Value {
    json!({"Transform": {"translation": at},
           "Collider": {"shape": {"type": "box", "half_extents": size.map(|s| s / 2.0)}}})
}

fn schedule() -> Schedule {
    let mut s = velay_sim::schedule();
    velay_ai::add_systems(&mut s);
    s
}

fn at(w: &World, name: &str) -> Vec3 {
    w.get::<Transform>(w.find(name).unwrap()).unwrap().translation
}

fn nav(w: &World, name: &str) -> NavState {
    w.get::<NavState>(w.find(name).unwrap()).unwrap_or_default()
}

/// Steps until the agent rests, for at most so many seconds, looking at every place it is in.
fn travel(w: &mut World, s: &mut Schedule, name: &str, seconds: f32, mut look: impl FnMut(Vec3)) -> Option<f32> {
    for i in 0..(seconds * 60.0) as u32 {
        s.step(w);
        look(at(w, name));
        if matches!(nav(w, name).status, NavStatus::Arrived | NavStatus::Blocked) {
            return Some(i as f32 / 60.0);
        }
    }
    None
}

/// A wall 20 m high and as wide as the floor, with one window of 2 m a side, 8 m up and to the right.
fn wall_with_window() -> Vec<(&'static str, Value)> {
    vec![
        ("left", solid([-13.0, 10.0, 0.0], [34.0, 20.0, 0.5])),
        ("right", solid([18.0, 10.0, 0.0], [24.0, 20.0, 0.5])),
        ("under", solid([5.0, 3.5, 0.0], [2.0, 7.0, 0.5])),
        ("over", solid([5.0, 14.5, 0.0], [2.0, 11.0, 0.5])),
        ("roof", solid([0.0, 20.5, 0.0], [60.0, 1.0, 60.0])),
    ]
}

#[test]
fn a_bird_finds_the_window() {
    // By nothing but its place, by a character's controller and as a body.
    for legs in [json!({}), json!({"CharacterController": {}}), json!({"RigidBody": {"kind": "dynamic"}})] {
        let mut things = wall_with_window();
        let mut bird = json!({"Transform": {"translation": [-6, 2, 8]},
            "NavAgent": {"through": "air", "goal": [-6, 3, -8], "speed": 6.0, "radius": 0.3}});
        bird.as_object_mut().unwrap().extend(legs.as_object().unwrap().clone());
        if legs != json!({}) {
            bird["Collider"] = json!({"shape": {"type": "sphere", "radius": 0.28}});
        }
        things.push(("bird", bird));
        let mut w = world(&things);
        let mut s = schedule();
        let mut through = None;
        let mut last = at(&w, "bird");
        let took = travel(&mut w, &mut s, "bird", 20.0, |p| {
            if last.z > 0.0 && p.z <= 0.0 {
                through = Some(p);
            }
            last = p;
        });
        let p = through
            .unwrap_or_else(|| panic!("{legs}: it never got through: {:?} {:?}", at(&w, "bird"), nav(&w, "bird")));
        assert!((p.x - 5.0).abs() < 1.0 && (p.y - 8.0).abs() < 1.0, "{legs}: through the window, not at {p}");
        assert!(took.is_some_and(|t| t < 9.0), "{legs}: {took:?}");
        assert_eq!(nav(&w, "bird").status, NavStatus::Arrived);
        assert!(at(&w, "bird").distance(Vec3::new(-6.0, 3.0, -8.0)) < 0.6, "{legs}: {}", at(&w, "bird"));
        // It stays up there.
        for _ in 0..120 {
            s.step(&mut w);
        }
        assert!(at(&w, "bird").distance(Vec3::new(-6.0, 3.0, -8.0)) < 0.6, "{legs}: {}", at(&w, "bird"));
    }
}

#[test]
fn it_hunts_what_walks_and_knows_when_there_is_no_way() {
    let mut w = world(&[
        ("prey", json!({"Transform": {"translation": [0, 0, -10]}})),
        (
            "hawk",
            json!({"Transform": {"translation": [0, 12, 10]}, "NavAgent": {"through": "air", "target": "prey", "speed": 8.0}}),
        ),
    ]);
    let mut s = schedule();
    assert!(travel(&mut w, &mut s, "hawk", 6.0, |_| ()).is_some());
    assert!(at(&w, "hawk").distance(at(&w, "prey")) < 1.0, "{}", at(&w, "hawk"));
    assert_eq!(nav(&w, "hawk").status, NavStatus::Arrived);

    // In a closed box.
    let mut things = vec![(
        "bee",
        json!({"Transform": {"translation": [0, 2, 0]},
        "NavAgent": {"through": "air", "goal": [10, 2, 0], "radius": 0.2}}),
    )];
    for (i, (c, size)) in [
        ([2.0, 2.0, 0.0], [0.2, 4.0, 4.0]),
        ([-2.0, 2.0, 0.0], [0.2, 4.0, 4.0]),
        ([0.0, 2.0, 2.0], [4.0, 4.0, 0.2]),
        ([0.0, 2.0, -2.0], [4.0, 4.0, 0.2]),
        ([0.0, 4.0, 0.0], [4.2, 0.2, 4.2]),
    ]
    .into_iter()
    .enumerate()
    {
        things.push((["a", "b", "c", "d", "e"][i], solid(c, size)));
    }
    let mut w = world(&things);
    let start = std::time::Instant::now();
    assert!(travel(&mut w, &mut s, "bee", 6.0, |p| assert!(p.x.abs() < 2.0 && p.y < 4.0)).is_some());
    assert_eq!(nav(&w, "bee").status, NavStatus::Blocked);
    println!("shut in: {:?}", start.elapsed());
}

#[test]
fn a_fish_keeps_to_the_water() {
    // A lake 20 m wide and 4 deep, with a rock across most of it.
    let mut w = world(&[
        ("lake", json!({"Transform": {"translation": [0, 4, 0]}, "WaterBody": {"size": [20, 20], "depth": 4}})),
        ("rock", solid([-2.0, 2.5, 0.0], [16.0, 5.0, 1.0])),
        (
            "fish",
            json!({"Transform": {"translation": [-6, 2, 6]},
            "NavAgent": {"through": "water", "goal": [-6, 3, -6], "speed": 4.0, "radius": 0.25}}),
        ),
    ]);
    let mut s = schedule();
    let inside = |p: Vec3| assert!(p.x.abs() <= 10.0 && p.z.abs() <= 10.0 && p.y < 4.0 && p.y > 0.0, "{p}");
    assert!(travel(&mut w, &mut s, "fish", 15.0, inside).is_some());
    assert_eq!(nav(&w, "fish").status, NavStatus::Arrived);
    assert!(at(&w, "fish").distance(Vec3::new(-6.0, 3.0, -6.0)) < 0.6);
    // After someone on the shore it comes as near as the water goes.
    let fish = w.find("fish").unwrap();
    w.set_json(fish, "NavAgent", json!({"through": "water", "goal": [16, 6, 0], "speed": 4.0, "radius": 0.25}))
        .unwrap();
    s.step(&mut w);
    assert!(travel(&mut w, &mut s, "fish", 15.0, inside).is_some());
    assert_eq!(nav(&w, "fish").status, NavStatus::Blocked);
    assert!(at(&w, "fish").x > 9.0, "{}", at(&w, "fish"));
}

#[test]
fn a_brain_sends_it_about_and_a_copy_goes_the_same_way() {
    let mut things = wall_with_window();
    things.push((
        "bird",
        json!({"Transform": {"translation": [-6, 5, 8]},
        "NavAgent": {"through": "air", "speed": 6.0}, "Brain": {"tree": {"wander": {"radius": 8}}}}),
    ));
    things.push(("other", json!({"Transform": {"translation": [6, 5, 8]},
        "NavAgent": {"through": "air", "speed": 6.0}, "Brain": {"tree": {"patrol": {"points": [[-6, 5, -8], [6, 9, 8]]}}}})));
    let mut w = world(&things);
    let mut s = schedule();
    for _ in 0..90 {
        s.step(&mut w);
    }
    let mut copy = w.clone();
    let mut far = 0.0f32;
    for _ in 0..600 {
        s.step(&mut w);
        far = far.max(at(&w, "bird").distance(Vec3::new(-6.0, 5.0, 8.0)));
    }
    assert!(far > 2.0, "it wandered: {far}");
    assert!(at(&w, "other").distance(Vec3::new(6.0, 5.0, 8.0)) > 1.0);
    let mut again = schedule();
    for _ in 0..600 {
        again.step(&mut copy);
    }
    assert_eq!(w.hash(), copy.hash());
}
