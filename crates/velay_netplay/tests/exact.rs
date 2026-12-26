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

#[test]
fn a_restored_world_carries_on_to_the_last_bit() {
    let mut straight = heap(40);
    let mut back_and_forth = heap(40);
    let (mut s1, mut s2) = (velay_std::schedule(), velay_std::schedule());
    for tick in 0..400 {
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
        assert_eq!(straight.next_id(), back_and_forth.next_id());
        assert_eq!(straight.resource::<Time>(), back_and_forth.resource::<Time>());
    }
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
