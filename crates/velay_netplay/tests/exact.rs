//! Going back and running again gives the very same world, to the last bit.

use serde_json::json;
use velay_core::{Input, Op, Time, World};
use velay_sim::{PlayerInputs, Velocity};

/// A heap of `n` crates and balls falling onto the ground, a player running into it.
fn heap(n: usize) -> World {
    let mut w = World::new();
    velay_std::setup(&mut w);
    let mut ops = vec![
        json!({"op": "spawn", "name": "ground", "components": {
            "Transform": {"translation": [0, -0.5, 0]}, "RigidBody": {"kind": "fixed"},
            "Collider": {"shape": {"type": "box", "half_extents": [30, 0.5, 30]}}}}),
        json!({"op": "spawn", "name": "hero", "components": {
            "Transform": {"translation": [0, 0, 5]}, "CharacterController": {}, "PlayerSlot": {}}}),
    ];
    for i in 0..n {
        let shape = if i % 3 == 0 { json!({"type": "sphere", "radius": 0.4}) } else { json!({"type": "box"}) };
        let at = [(i % 5) as f32 * 0.9 - 2.0, 1.0 + (i / 5) as f32 * 1.1, (i % 7) as f32 * 0.2];
        ops.push(json!({"op": "spawn", "name": format!("b{i}"), "components": {
            "Transform": {"translation": at}, "RigidBody": {}, "Collider": {"shape": shape, "restitution": 0.3}}}));
    }
    let ops: Vec<Op> = ops.into_iter().map(|o| serde_json::from_value(o).unwrap()).collect();
    velay_core::ops::apply_batch(&mut w, &ops).unwrap();
    w.insert_resource(Time::default());
    w
}

fn press(w: &mut World, tick: u32) {
    let mut i = Input::default();
    i.axes.insert("move_world_z".into(), if tick % 90 < 60 { -1.0 } else { 1.0 });
    i.axes.insert("move_y".into(), 1.0);
    if tick % 40 < 5 {
        i.held.insert("jump".into());
    }
    w.insert_resource(PlayerInputs { inputs: vec![i], present: vec![true] });
}

/// Every number of every moving thing, unrounded (`World::hash` rounds).
fn bits(w: &World) -> Vec<u32> {
    let (t, v) = (w.view::<velay_core::Transform>(), w.view::<Velocity>());
    w.entities()
        .flat_map(|e| {
            let t = t.get(e).map(|t| (t.translation.to_array(), t.rotation.to_array()));
            let v = v.get(e).map(|v| (v.linear, v.angular));
            let t = t.into_iter().flat_map(|(p, r)| p.into_iter().chain(r).collect::<Vec<_>>());
            t.chain(v.into_iter().flat_map(|(l, a)| l.into_iter().chain(a).collect::<Vec<_>>()))
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// What bends, drives, breaks and falls limp, beside a heap.
fn yard() -> World {
    let mut w = heap(8);
    let crate_ = |x: f32| {
        json!({"op": "spawn", "components": {"Transform": {"translation": [x, 0.5, -6]}, "RigidBody": {"mass": 20},
            "Collider": {"shape": {"type": "box"}}, "MeshRenderer": {}, "Breakable": {"strength": 30, "pieces": 6, "lasts": 1}}})
    };
    let ops = vec![
        json!({"op": "spawn", "name": "flag", "components": {"Transform": {"translation": [6, 3, 0]},
            "Cloth": {"spacing": 0.25, "pinned": "left"}}}),
        json!({"op": "spawn", "name": "air", "components": {"Environment": {"wind": {"strength": 2, "heading_deg": 37}}}}),
        json!({"op": "spawn", "name": "jelly", "components": {"Transform": {"translation": [-6, 1.5, 0]},
            "SoftBody": {"detail": 2}, "MeshRenderer": {}}}),
        json!({"op": "spawn", "name": "car", "components": {"Transform": {"translation": [0, 0.9, 12]},
            "RigidBody": {"mass": 1200}, "Collider": {"shape": {"type": "box", "half_extents": [0.85, 0.35, 2]}},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [1.7, 0.7, 4]}},
            "Vehicle": {"player": true, "throttle": 1}, "PlayerSlot": {}}}),
        json!({"op": "spawn", "name": "mira", "components": {"Transform": {"translation": [3, 0, 3]},
            "Animator": {"clip": "idle"}, "Ragdoll": {"limp": true, "push": [2, 0, -5]}}}),
        crate_(-1.0),
        crate_(0.5),
    ];
    let ops: Vec<Op> = ops.into_iter().map(|o| serde_json::from_value(o).unwrap()).collect();
    velay_core::ops::apply_batch(&mut w, &ops).unwrap();
    w
}

#[test]
fn a_restored_world_carries_on_to_the_last_bit() {
    back_and_on(|| heap(40), 400);
}

/// Smoke and water with something that swings through both.
fn flowing() -> World {
    let mut w = heap(4);
    let spawn = |w: &mut World, parts: serde_json::Value| {
        let e = w.spawn();
        parts.as_object().unwrap().iter().for_each(|(c, v)| w.set_json(e, c, v.clone()).unwrap());
        e
    };
    spawn(&mut w, serde_json::json!({"Transform": {"translation": [20, 0, 0]}, "Smoke": {"fire": 1, "detail": 0.25}}));
    spawn(
        &mut w,
        serde_json::json!({"Transform": {"translation": [20, 0, 4]}, "MeshRenderer": {},
            "Liquid": {"fill": 0.3, "detail": 0.12, "pours": [{}], "most": 400}}),
    );
    for z in [0.0, 4.0] {
        spawn(
            &mut w,
            serde_json::json!({"Transform": {"translation": [20, 3, z]}, "Collider": {"shape": {"type": "sphere", "radius": 0.25}},
                "RigidBody": {"kind": "dynamic"}}),
        );
    }
    w
}

#[test]
fn what_flows_is_restored_too() {
    let w = back_and_on(flowing, 130);
    assert!(!w.view::<velay_core::SmokeState>().is_empty() && !w.view::<velay_core::LiquidState>().is_empty());
}

#[test]
fn what_bends_drives_and_breaks_is_restored_too() {
    let w = back_and_on(yard, 260);
    let drove = w.get::<velay_core::Transform>(w.find("car").unwrap()).unwrap().translation;
    assert!(drove.z < 8.0, "the player drives the car: {drove}");
}

fn back_and_on(make: impl Fn() -> World, ticks: u32) -> World {
    let mut straight = make();
    let mut back_and_forth = make();
    let (mut s1, mut s2) = (velay_std::schedule(), velay_std::schedule());
    for tick in 0..ticks {
        press(&mut straight, tick);
        s1.step(&mut straight);
        // Every seventh tick: five ticks of a wrong future, then back.
        if tick % 7 == 0 {
            let here = back_and_forth.save_state();
            for wrong in 0..5 {
                press(&mut back_and_forth, tick + 45 + wrong);
                s2.step(&mut back_and_forth);
            }
            // Something is made and something is gone in that future.
            back_and_forth.spawn();
            let gone = back_and_forth.find("b3").unwrap();
            back_and_forth.despawn(gone);
            s2.step(&mut back_and_forth);
            back_and_forth.restore_state(&here);
        }
        press(&mut back_and_forth, tick);
        s2.step(&mut back_and_forth);
        assert!(bits(&straight) == bits(&back_and_forth), "they part at tick {tick}");
        assert_eq!(straight.hash(), back_and_forth.hash(), "they part at tick {tick}");
        assert_eq!(straight.next_id(), back_and_forth.next_id());
        assert_eq!(straight.resource::<Time>(), back_and_forth.resource::<Time>());
    }
    straight
}

/// `cargo test -p velay_netplay --test exact --release -- --ignored --nocapture`
#[test]
#[ignore = "a measurement, not a check"]
fn what_saving_costs() {
    for n in [50, 200, 1000] {
        let mut w = heap(n);
        let mut s = velay_std::schedule();
        let (mut save, mut load, mut step, mut hash) = (0.0, 0.0, 0.0, 0.0);
        let ms = |t: web_time::Instant| t.elapsed().as_secs_f64() * 1000.0;
        for tick in 0..300 {
            press(&mut w, tick);
            let t = web_time::Instant::now();
            let state = w.save_state();
            save += ms(t);
            let t = web_time::Instant::now();
            w.restore_state(&state);
            load += ms(t);
            let t = web_time::Instant::now();
            s.step(&mut w);
            step += ms(t);
            if tick % 60 == 0 {
                let t = web_time::Instant::now();
                w.hash();
                hash += ms(t) * 60.0;
            }
        }
        let each = |x: f64| x / 300.0;
        println!(
            "{n} bodies: save {:.3} ms, restore {:.3} ms, step {:.3} ms, hash {:.3} ms",
            each(save),
            each(load),
            each(step),
            each(hash)
        );
    }
}
