//! Simulation benchmarks. Run in release:
//!
//! ```sh
//! cargo run -p velay_sim --release --example sim_bench
//! ```
//!
//! (a) 10k active dynamic bodies at 60 Hz, ms per tick: spheres rolling and colliding, and the
//!     worst case of a tower collapsing into one dense pile.
//! (b) a typical small scene (floor, props, a character walking under a follow camera, triggers,
//!     patrols, pickups) for ten simulated minutes: speed as a multiple of real time.

use serde_json::{Value, json};
use std::time::Instant;
use velay_core::{EntityId, Input, Schedule, Time, World};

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

fn awake(w: &World) -> usize {
    let st = w.resource::<velay_sim::PhysicsState>().unwrap();
    st.rapier.bodies.iter().filter(|(_, b)| b.is_dynamic() && !b.is_sleeping()).count()
}

/// Steps `ticks` times and prints timing; then splits one second of ticks into rapier's own step
/// and our ECS sync, to show which side any cost is on.
fn measure(label: &str, mut w: World, mut s: Schedule, ticks: usize) {
    let t0 = Instant::now();
    s.step(&mut w);
    let create_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut times = Vec::with_capacity(ticks);
    let mut awake_min = usize::MAX;
    for t in 0..ticks {
        let t0 = Instant::now();
        s.step(&mut w);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        if t % 30 == 0 {
            awake_min = awake_min.min(awake(&w));
        }
    }
    let avg = times.iter().sum::<f64>() / ticks as f64;
    let mut sorted = times.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p95 = sorted[ticks * 95 / 100];

    let mut st = w.take_resource::<velay_sim::PhysicsState>().unwrap();
    let t0 = Instant::now();
    for _ in 0..60 {
        st.rapier.step();
    }
    let rapier_ms = t0.elapsed().as_secs_f64() * 1e3 / 60.0;
    w.insert_resource(st);
    let t0 = Instant::now();
    for _ in 0..60 {
        velay_sim::physics::physics_sync(&mut w);
    }
    let sync_ms = t0.elapsed().as_secs_f64() * 1e3 / 60.0;

    println!("{label}");
    println!("    first tick (creates the rapier bodies): {create_ms:.1} ms");
    println!(
        "    avg {avg:.2} ms/tick, p95 {p95:.2}, max {:.2} ({ticks} ticks at 60 Hz; 16.7 ms budget: {})",
        sorted[ticks - 1],
        if avg < 16.7 { "fits" } else { "over" }
    );
    println!("    fewest awake bodies at any sample: {awake_min}");
    println!("    split: rapier step {rapier_ms:.2} ms, Velay ECS sync {sync_ms:.2} ms");
}

/// 10k spheres rolling and bumping on a walled floor: every body awake, a contact or two each.
fn bench_10k_rolling() {
    let (mut w, s) = new_world();
    spawn(
        &mut w,
        "floor",
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [130, 130]}}, "Collider": {"friction": 0.2}}),
    );
    for (i, (x, z, sx, sz)) in
        [(0.0, -65.0, 130.0, 1.0), (0.0, 65.0, 130.0, 1.0), (-65.0, 0.0, 1.0, 130.0), (65.0, 0.0, 1.0, 130.0)]
            .into_iter()
            .enumerate()
    {
        spawn(
            &mut w,
            &format!("wall{i}"),
            json!({"Transform": {"translation": [x, 1.0, z]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [sx, 2.0, sz]}}, "Collider": {"restitution": 0.8}}),
        );
    }
    for i in 0..10_000u32 {
        let (x, z) = ((i % 100) as f32 * 1.2 - 60.0, (i / 100) as f32 * 1.2 - 60.0);
        // Deterministic pseudo-random velocities (a small LCG on the index).
        let h = i.wrapping_mul(2_654_435_761);
        let (vx, vz) = (((h >> 8) % 600) as f32 / 100.0 - 3.0, ((h >> 20) % 600) as f32 / 100.0 - 3.0);
        spawn(
            &mut w,
            "",
            json!({
                "Transform": {"translation": [x, 0.3, z]},
                "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.3}},
                "RigidBody": {"angular_damping": 0.0},
                "Collider": {"restitution": 0.6, "friction": 0.2},
                "Velocity": {"linear": [vx, 0.0, vz]}
            }),
        );
    }
    measure("(a) 10k active dynamic bodies: spheres rolling and colliding on a walled floor", w, s, 240);
}

/// The worst case: a 25×25×16 tower of 10k boxes and balls collapsing into one dense pile.
fn bench_10k_pile() {
    let (mut w, s) = new_world();
    spawn(
        &mut w,
        "floor",
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [200, 200]}}, "Collider": {}}),
    );
    let (nx, nz, ny) = (25, 25, 16);
    for i in 0..nx * nz * ny {
        let (x, z, y) = (i % nx, (i / nx) % nz, i / (nx * nz));
        let shape = if i % 4 == 0 {
            json!({"shape": "sphere", "radius": 0.4})
        } else {
            json!({"shape": "cube", "size": [0.8, 0.8, 0.8]})
        };
        spawn(
            &mut w,
            "",
            json!({
                "Transform": {"translation": [x as f32 * 1.2 - 15.0, 1.0 + y as f32 * 1.2, z as f32 * 1.2 - 15.0], "rotation": [0, (i * 17 % 360) as f32, 0]},
                "MeshRenderer": {"mesh": shape},
                "RigidBody": {}
            }),
        );
    }
    measure("(a') worst case: 10k boxes/balls collapsing into one dense pile (one huge island)", w, s, 240);
}

fn bench_small_scene() {
    let (mut w, mut s) = new_world();
    spawn(
        &mut w,
        "floor",
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [80, 80]}}, "Collider": {}}),
    );
    spawn(&mut w, "sun", json!({"Transform": {"rotation": [-50, 30, 0]}, "Light": {}}));
    // Walls around the arena.
    for (i, (x, z, sx, sz)) in
        [(0.0, -40.0, 80.0, 1.0), (0.0, 40.0, 80.0, 1.0), (-40.0, 0.0, 1.0, 80.0), (40.0, 0.0, 1.0, 80.0)]
            .into_iter()
            .enumerate()
    {
        spawn(
            &mut w,
            &format!("wall{i}"),
            json!({"Transform": {"translation": [x, 1.5, z]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [sx, 3.0, sz]}}, "Collider": {}}),
        );
    }
    // Props: crates and barrels to push around.
    for i in 0..30 {
        let (x, z) = ((i % 6) as f32 * 3.0 - 7.5, (i / 6) as f32 * 3.0 - 12.0);
        let mesh = if i % 2 == 0 {
            json!({"shape": "cube"})
        } else {
            json!({"shape": "cylinder", "radius": 0.4, "height": 1.0})
        };
        spawn(
            &mut w,
            "",
            json!({"Transform": {"translation": [x, 0.5, z]}, "MeshRenderer": {"mesh": mesh}, "RigidBody": {"mass": 5}}),
        );
    }
    // Stairs and a ramp.
    for i in 0..6 {
        spawn(
            &mut w,
            "",
            json!({"Transform": {"translation": [10.0, 0.1 + i as f32 * 0.2, -5.0 - i as f32 * 0.5]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [3.0, 0.2 + i as f32 * 0.4, 0.5]}}, "Collider": {}}),
        );
    }
    // Pickups that spin and bob, each a trigger.
    for i in 0..10 {
        spawn(
            &mut w,
            &format!("coin{i}"),
            json!({"Transform": {"translation": [i as f32 * 2.0 - 9.0, 1.0, -20.0]}, "MeshRenderer": {"mesh": {"shape": "torus", "radius": 0.3, "tube": 0.08}},
                   "Spin": {}, "Bob": {"phase": i as f32 * 0.1}, "Trigger": {"filter": "player", "once": true, "enter_event": "coin"}}),
        );
    }
    // Patrolling NPCs on kinematic bodies, plus a moving platform.
    for i in 0..4 {
        let z = i as f32 * 4.0 + 5.0;
        spawn(
            &mut w,
            &format!("npc{i}"),
            json!({"Transform": {"translation": [-10, 0.9, z]}, "MeshRenderer": {"mesh": {"shape": "capsule", "radius": 0.3, "height": 1.8}},
                   "RigidBody": {"kind": "kinematic"}, "Waypoints": {"points": [[-10, 0.9, z], [10, 0.9, z]], "mode": "pingpong", "face_direction": true}}),
        );
    }
    spawn(
        &mut w,
        "gate",
        json!({"Transform": {"translation": [0, 1, -10]}, "Collider": {"shape": {"type": "box", "half_extents": [4, 1, 0.5]}}, "Trigger": {}}),
    );
    spawn(&mut w, "spawner", json!({"Timer": {"seconds": 2, "repeat": true, "event": "wave"}}));
    spawn(
        &mut w,
        "player",
        json!({"Transform": {"translation": [0, 0.92, 10]}, "MeshRenderer": {"mesh": {"shape": "capsule", "radius": 0.3, "height": 1.8}}, "CharacterController": {}}),
    );
    spawn(&mut w, "cam", json!({"Camera": {}, "FollowCamera": {"target": "player"}, "AudioListener": {}}));

    let ticks = 60 * 60 * 10; // ten minutes at 60 Hz
    let t0 = Instant::now();
    let mut events = 0;
    for t in 0..ticks {
        // A scripted player: wander in arcs, run sometimes, jump now and then.
        let mut input = Input::default();
        let phase = (t / 240) % 4;
        input.axes.insert("move_y".into(), if phase == 3 { -1.0 } else { 1.0 });
        input.axes.insert("move_x".into(), [0.0, 0.6, -0.6, 0.3][phase as usize]);
        if t % 600 < 200 {
            input.held.insert("run".into());
        }
        if t % 150 == 0 {
            input.held.insert("jump".into());
        }
        w.insert_resource(input);
        s.step(&mut w);
        if t % 60 == 0 {
            events += velay_sim::drain_events(&mut w).len();
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let sim_secs = ticks as f64 / 60.0;
    println!(
        "(b) small scene ({} entities: 30 props, character, follow camera, 11 triggers, 4 patrols), 10 min at 60 Hz",
        w.entity_count()
    );
    println!(
        "    {:.2} s wall for {sim_secs:.0} s simulated = {:.0}x real time ({:.3} ms/tick), {events} events",
        secs,
        sim_secs / secs,
        secs * 1e3 / ticks as f64
    );
    println!(
        "    target >= 100x (a 10-minute playthrough in under 6 s): {}",
        if sim_secs / secs >= 100.0 { "met" } else { "missed" }
    );
}

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("note: debug build; run with --release for meaningful numbers");
    }
    bench_10k_rolling();
    bench_10k_pile();
    bench_small_scene();
}
