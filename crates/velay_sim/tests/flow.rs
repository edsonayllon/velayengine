//! Smoke and fire, and water that pours.

use glam::Vec3;
use serde_json::{Value, json};
use velay_core::flow::Packed;
use velay_core::{
    EntityId, Input, Liquid, LiquidState, MeshGeometry, Schedule, Smoke, SmokeState, Time, Transform, World,
};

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

fn run(w: &mut World, s: &mut Schedule, ticks: usize) {
    for _ in 0..ticks {
        s.step(w);
    }
}

/// How much smoke there is where `of` holds (metres from the entity, which is in the middle of the floor).
fn smoke_where(w: &World, e: EntityId, of: impl Fn(Vec3) -> bool) -> f32 {
    let (g, k) = (w.get::<Smoke>(e).unwrap(), w.get::<SmokeState>(e).unwrap());
    let n = k.cells;
    let cell = Vec3::from_array(g.size) / Vec3::from_array(n.map(|n| n as f32));
    let mut sum = 0.0;
    for (i, c) in k.air.0.chunks(SmokeState::WIDE).enumerate() {
        let i = i as u32;
        let at = Vec3::new((i % n[0]) as f32, (i / n[0] % n[1]) as f32, (i / (n[0] * n[1])) as f32) + 0.5;
        let p = at * cell - Vec3::new(g.size[0] * 0.5, 0.0, g.size[2] * 0.5);
        if of(p) {
            sum += c[0] as f32 / 65535.0;
        }
    }
    sum
}

#[test]
fn hot_smoke_rises_and_a_roof_turns_it_aside() {
    let (mut w, mut s) = new_world();
    let open = spawn(&mut w, json!({"Transform": {}, "Smoke": {"wind": 0}}));
    let under = spawn(&mut w, json!({"Transform": {"translation": [10, 0, 0]}, "Smoke": {"wind": 0}}));
    spawn(
        &mut w,
        json!({"Transform": {"translation": [10, 1.5, 0]}, "Collider": {"shape": {"type": "box", "half_extents": [0.6, 0.02, 0.6]}}}),
    );
    run(&mut w, &mut s, 180);
    let over = |p: Vec3| p.y > 1.7 && p.x.abs() < 0.4 && p.z.abs() < 0.4;
    let beside = |p: Vec3| p.y < 1.4 && p.y > 1.0 && (p.x.abs() > 0.5 || p.z.abs() > 0.5);
    let (free, held) = (smoke_where(&w, open, over), smoke_where(&w, under, over));
    assert!(free > 2.0 && held < free * 0.2, "{free} {held}");
    assert!(smoke_where(&w, under, beside) > smoke_where(&w, open, beside) * 2.0 + 0.5);
    // It is let out no more, and all is gone after a while: nothing is kept of it.
    for e in [open, under] {
        let mut g = w.get::<Smoke>(e).unwrap();
        (g.on, g.fades) = (false, 8.0);
        w.insert(e, g);
    }
    run(&mut w, &mut s, 240);
    assert!(!w.has::<SmokeState>(open) && !w.has::<SmokeState>(under));
}

#[test]
fn the_wind_takes_smoke_and_so_does_what_moves_through_it() {
    let (mut w, mut s) = new_world();
    spawn(&mut w, json!({"Environment": {"wind": {"strength": 2, "heading_deg": 0}}}));
    let e = spawn(&mut w, json!({"Transform": {}, "Smoke": {}}));
    run(&mut w, &mut s, 120);
    let (with, against) = (smoke_where(&w, e, |p| p.x > 0.4), smoke_where(&w, e, |p| p.x < -0.4));
    assert!(with > 1.0 && against < with * 0.1, "{with} {against}");

    // Smoke that is carried along stays behind.
    let (mut w, mut s) = new_world();
    let e = spawn(&mut w, json!({"Transform": {}, "Smoke": {"rise": 0, "wind": 0, "size": [4, 1, 1]}}));
    run(&mut w, &mut s, 20);
    for _ in 0..60 {
        let mut t = w.get::<Transform>(e).unwrap();
        t.translation.x += 0.02;
        w.insert(e, t);
        s.step(&mut w);
    }
    let (behind, before) = (smoke_where(&w, e, |p| p.x < -0.4), smoke_where(&w, e, |p| p.x > 0.4));
    assert!(behind > 1.0 && before < behind * 0.1, "{behind} {before}");
}

/// A world that is saved in the middle goes on just as the one it was saved from.
#[test]
fn saved_and_loaded_they_go_on_the_same() {
    let (mut w, mut s) = new_world();
    let smoke = spawn(&mut w, json!({"Transform": {}, "Smoke": {"fire": 1}}));
    let water = spawn(
        &mut w,
        json!({"Transform": {"translation": [5, 0, 0]}, "Liquid": {"most": 600, "pours": [{"at": [0, 0.9, 0]}]}}),
    );
    run(&mut w, &mut s, 40);
    let saved = serde_json::to_string(&w.snapshot()).unwrap();
    let (mut v, mut t) = new_world();
    v.load_snapshot(&serde_json::from_str(&saved).unwrap()).unwrap();
    // (The clock isn't part of what is saved.)
    v.insert_resource(*w.resource::<Time>().unwrap());
    run(&mut w, &mut s, 40);
    run(&mut v, &mut t, 40);
    assert!(w.get::<SmokeState>(smoke) == v.get::<SmokeState>(smoke));
    assert!(w.get::<LiquidState>(water) == v.get::<LiquidState>(water));
}

fn drops(w: &World, e: EntityId) -> Vec<Vec3> {
    let k = w.get::<LiquidState>(e).unwrap();
    k.at.0.chunks(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect()
}

#[test]
fn water_finds_its_level_and_comes_to_rest() {
    let (mut w, mut s) = new_world();
    // All on one side of a box to begin with: a wall holds it there, then is gone.
    let e = spawn(
        &mut w,
        json!({"Transform": {"rotation": [0, 0, 35]}, "MeshRenderer": {}, "Liquid": {"size": [1.2, 0.8, 0.4], "fill": 0.5, "detail": 0.07}}),
    );
    run(&mut w, &mut s, 60);
    let n = drops(&w, e).len();
    assert!(n > 400, "{n}");
    // Tipped, it lies to the lower side.
    let mean = |w: &World| drops(w, e).iter().sum::<Vec3>() / n as f32;
    let tipped = mean(&w);
    w.insert(e, Transform::default());
    run(&mut w, &mut s, 900);
    let at = drops(&w, e);
    assert!(mean(&w).x.abs() < 0.05 && tipped.x.abs() > 0.1, "{} {}", tipped.x, mean(&w).x);
    // As much of it as there was: it fills the box as high as it did.
    let top = |x: f32| at.iter().filter(|p| (p.x - x).abs() < 0.12).map(|p| p.y).fold(0.0, f32::max);
    let (l, r) = (top(-0.45), top(0.45));
    assert!((l - r).abs() < 0.08 && (0.3..0.45).contains(&l), "{l} {r}");
    assert!(at.iter().all(|p| p.x.abs() <= 0.6 && p.z.abs() <= 0.2 && (0.0..=0.8).contains(&p.y)));
    // At rest nothing changes any more, not even its surface.
    let g = w.get::<MeshGeometry>(e).unwrap();
    assert!(g.indices.len() > 600);
    run(&mut w, &mut s, 30);
    assert_eq!(w.get::<MeshGeometry>(e).unwrap().version, g.version);
    // Without a `Liquid` nothing of it is left.
    w.remove::<Liquid>(e);
    run(&mut w, &mut s, 1);
    assert!(!w.has::<MeshGeometry>(e) && !w.has::<LiquidState>(e));
}

#[test]
fn water_pours_into_a_bowl_and_not_through_it() {
    let (mut w, mut s) = new_world();
    let wall = |x: f32, z: f32, hx: f32, hz: f32| json!({"Transform": {"translation": [x, 0.2, z]}, "Collider": {"shape": {"type": "box", "half_extents": [hx, 0.2, hz]}}});
    for c in
        [wall(0.3, 0.0, 0.01, 0.3), wall(-0.3, 0.0, 0.01, 0.3), wall(0.0, 0.3, 0.3, 0.01), wall(0.0, -0.3, 0.3, 0.01)]
    {
        spawn(&mut w, c);
    }
    spawn(
        &mut w,
        json!({"Transform": {"translation": [0, 0.01, 0]}, "Collider": {"shape": {"type": "box", "half_extents": [0.3, 0.01, 0.3]}}}),
    );
    let e = spawn(
        &mut w,
        json!({"Transform": {}, "Liquid": {"size": [2, 1.5, 2], "fill": 0, "walls": false, "detail": 0.06, "most": 200,
            "pours": [{"at": [0, 1.2, 0], "radius": 0.07, "push": [0, -2, 0]}]}}),
    );
    run(&mut w, &mut s, 300);
    let mut l = w.get::<Liquid>(e).unwrap();
    l.on = false;
    w.insert(e, l);
    run(&mut w, &mut s, 200);
    let at = drops(&w, e);
    let within = at.iter().filter(|p| p.x.abs() < 0.3 && p.z.abs() < 0.3 && p.y > 0.0 && p.y < 0.45).count();
    assert!(at.len() > 150 && within as f32 > at.len() as f32 * 0.95, "{within} of {}", at.len());
}

/// Drops far apart, weak gravity: slow to begin with, and they fall all the same. Paused, they wait.
#[test]
fn nothing_hangs_in_the_air_unless_physics_is_off() {
    for (gravity, dt) in [(1.0, 1.0 / 60.0), (0.3, 1.0 / 60.0), (1.0, 1.0 / 120.0)] {
        let (mut w, mut s) = new_world();
        w.insert_resource(Time { dt, ..Default::default() });
        let l = json!({"size": [4, 2, 4], "fill": 0.5, "walls": false, "gravity_scale": gravity});
        let e = spawn(&mut w, json!({"Transform": {"translation": [0, 5, 0]}, "Liquid": l}));
        let smoke = spawn(&mut w, json!({"Transform": {}, "Smoke": {}}));
        let off = spawn(&mut w, json!({"PhysicsSettings": {"enabled": false}}));
        run(&mut w, &mut s, 3);
        assert!(!w.has::<LiquidState>(e) && !w.has::<SmokeState>(smoke));
        w.despawn(off);
        run(&mut w, &mut s, 1);
        let before = drops(&w, e).iter().map(|p| p.y).sum::<f32>();
        run(&mut w, &mut s, 12);
        let at = drops(&w, e);
        let fell = before / at.len() as f32 - at.iter().map(|p| p.y).sum::<f32>() / at.len() as f32;
        let free = 0.5 * 9.81 * gravity * (12.0 * dt).powi(2);
        assert!(fell > free * 0.8, "{fell} of {free}");
    }
}

#[test]
fn odd_numbers_do_no_harm() {
    let (mut w, mut s) = new_world();
    let fast = spawn(&mut w, json!({"Transform": {}, "Liquid": {"fill": 0, "pours": [{"push": [0, -1e9, 0]}]}}));
    let gone =
        spawn(&mut w, json!({"Transform": {"translation": [9, 0, 0], "scale": [0, 0, 0]}, "Liquid": {"most": 100}}));
    let smoke = spawn(&mut w, json!({"Transform": {"translation": [19, 0, 0], "scale": [0, 0, 0]}, "Smoke": {}}));
    run(&mut w, &mut s, 20);
    assert!(drops(&w, fast).len() < 2000);
    for e in [fast, gone] {
        let g = w.get::<MeshGeometry>(e).unwrap();
        assert!(g.positions.iter().chain(&g.normals).flatten().all(|v| v.is_finite()));
    }
    assert!(w.get::<SmokeState>(smoke).is_some());
}

/// Half the size, what comes out does so at half the height.
#[test]
fn what_was_written_by_hand_does_no_harm() {
    let (mut w, mut s) = new_world();
    let pool = spawn(&mut w, json!({"Transform": {}, "Liquid": {}}));
    run(&mut w, &mut s, 1);
    let many = drops(&w, pool).len();
    let mut k = w.get::<LiquidState>(pool).unwrap();
    k.at = Packed(std::sync::Arc::new(vec![1e30; k.at.0.len()]));
    w.insert(pool, k);
    w.insert(pool, MeshGeometry::default());
    run(&mut w, &mut s, 1);
    assert_eq!(drops(&w, pool).len(), many, "it begins anew");
    assert!(drops(&w, pool).iter().all(|p| p.length() < 2.0));
    // A wide, empty floor; a box scaled past all bounds; and a hint of water on a wide floor.
    let wide = json!({"Transform": {}, "Liquid": {"size": [1000, 1, 1000], "fill": 0, "detail": 0.001}});
    let vast = json!({"Transform": {"scale": [1e6, 1e6, 1e6]}, "Liquid": {}});
    let thin = json!({"Transform": {}, "Liquid": {"size": [1000, 1, 1000], "fill": 1e-6, "detail": 0.01}});
    let all = [wide, vast, thin].map(|c| spawn(&mut w, c));
    let start = std::time::Instant::now();
    run(&mut w, &mut s, 1);
    assert!(start.elapsed().as_secs_f32() < 20.0);
    assert!(all.iter().all(|e| drops(&w, *e).iter().all(|p| p.is_finite())));
}

#[test]
fn sources_are_scaled_with_their_box() {
    let (mut w, mut s) = new_world();
    let c = json!({"Transform": {"scale": [0.5, 0.5, 0.5]},
        "Liquid": {"fill": 0, "detail": 0.04, "pours": [{"at": [0.4, 0.8, 0], "radius": 0, "push": [0, -0.1, 0]}]},
        "Smoke": {"rise": 0, "wind": 0, "swirl": 0, "sources": [{"at": [0.5, 2, 0], "heat": 0}]}});
    let e = spawn(&mut w, c);
    run(&mut w, &mut s, 1);
    // (In the space of the box, as it is asked for.)
    assert!(smoke_where(&w, e, |p| (p - Vec3::new(0.5, 2.0, 0.0)).length() < 0.35) > 1.0);
    assert!(smoke_where(&w, e, |p| (p - Vec3::new(0.5, 2.0, 0.0)).length() > 0.35) < 0.1);
    let mut first = Vec::new();
    while first.is_empty() {
        run(&mut w, &mut s, 1);
        first = drops(&w, e);
    }
    assert!((first[0] - Vec3::new(0.2, 0.4, 0.0)).length() < 0.03, "{}", first[0]);
}

/// A paddle that turns about its middle takes the smoke round with it.
#[test]
fn a_fan_stirs_smoke() {
    let stirred = |spin: f32| {
        let (mut w, mut s) = new_world();
        let smoke = json!({"rise": 0, "wind": 0, "swirl": 0, "size": [2, 1, 2], "sources": [{"at": [0.4, 0.5, 0], "heat": 0, "flicker": 0}]});
        let e = spawn(&mut w, json!({"Transform": {}, "Smoke": smoke}));
        spawn(
            &mut w,
            json!({"Transform": {"translation": [0, 0.5, 0]}, "RigidBody": {"kind": "kinematic"}, "Spin": {"axis": [0, 1, 0], "degrees_per_second": spin},
                "Collider": {"shape": {"type": "box", "half_extents": [0.6, 0.3, 0.08]}}}),
        );
        run(&mut w, &mut s, 90);
        smoke_where(&w, e, |p| p.x < -0.2)
    };
    let (still, turning) = (stirred(0.0), stirred(300.0));
    assert!(turning > still * 3.0 + 1.0, "{still} {turning}");
}
