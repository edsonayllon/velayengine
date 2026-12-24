//! Steps are counted by the ground covered, and know what they are on.
use serde_json::json;
use velay_core::{Parent, Schedule, Time, Transform, World};
use velay_sim::{Collider, Footsteps, Underfoot, drain_events};

struct Stage {
    world: World,
    schedule: Schedule,
}

impl Stage {
    fn new() -> Stage {
        let mut world = World::new();
        velay_sim::setup(&mut world);
        world.insert_resource(Time::default());
        Stage { world, schedule: velay_sim::schedule() }
    }

    /// Moves `e` by `v` m/s for `seconds` and gives the footsteps heard.
    fn walk(&mut self, e: velay_core::EntityId, v: [f32; 3], seconds: f32) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        for _ in 0..(seconds * 60.0) as usize {
            let mut t = self.world.get::<Transform>(e).unwrap();
            t.translation += glam::Vec3::from(v) / 60.0;
            self.world.insert(e, t);
            self.schedule.step(&mut self.world);
            out.extend(drain_events(&mut self.world).into_iter().filter(|x| x.kind == "footstep").map(|x| x.data));
        }
        out
    }
}

#[test]
fn a_walker_steps_on_what_is_under_it() {
    let mut s = Stage::new();
    let slab = |x: f32| Transform { translation: [x, -0.5, 0.0].into(), ..Default::default() };
    let shape = velay_sim::ColliderShape::Box { half_extents: [5.0, 0.5, 5.0] };
    let wood = s.world.spawn();
    s.world.insert(wood, slab(0.0));
    s.world.insert(wood, Collider { shape: shape.clone(), ..Default::default() });
    s.world.insert(wood, Underfoot { surface: "wood".into() });
    // This one is named by the entity above it.
    let yard = s.world.spawn();
    s.world.insert(yard, Transform::default());
    s.world.insert(yard, Underfoot { surface: "gravel".into() });
    let gravel = s.world.spawn();
    s.world.insert(gravel, slab(10.0));
    s.world.insert(gravel, Collider { shape, ..Default::default() });
    s.world.insert(gravel, Parent { entity: yard });

    let e = s.world.spawn();
    s.world.insert(e, Transform::default());
    s.world.insert(e, Footsteps::default());
    let steps = s.walk(e, [1.5, 0.0, 0.0], 3.0);
    assert!((5..=7).contains(&steps.len()), "4.5 m in steps of about 0.78: {}", steps.len());
    assert!(steps.iter().all(|x| x["surface"] == json!("wood") && x["landing"] == json!(false)));
    assert_ne!(steps[0]["foot"], steps[1]["foot"]);
    let steps = s.walk(e, [3.0, 0.0, 0.0], 2.0);
    assert_eq!(steps.last().unwrap()["surface"], json!("gravel"));
    // Standing still, and in the air, no foot comes down; landing is a step of its own.
    assert!(s.walk(e, [0.0; 3], 1.0).is_empty());
    assert!(s.walk(e, [0.0, 4.0, 0.0], 0.5).is_empty());
    let landing = s.walk(e, [0.0, -4.0, 0.0], 0.5);
    assert_eq!(landing.len(), 1);
    assert_eq!(landing[0]["landing"], json!(true));
}

#[test]
fn a_teleport_is_not_a_walk() {
    let mut s = Stage::new();
    let floor = s.world.spawn();
    s.world.insert(floor, Transform { translation: [0.0, -0.5, 0.0].into(), ..Default::default() });
    let shape = velay_sim::ColliderShape::Box { half_extents: [500.0, 0.5, 500.0] };
    s.world.insert(floor, Collider { shape, ..Default::default() });
    let e = s.world.spawn();
    s.world.insert(e, Transform::default());
    s.world.insert(e, Footsteps::default());
    s.walk(e, [0.0; 3], 0.1);
    s.world.insert(e, Transform { translation: [200.0, 0.0, 0.0].into(), ..Default::default() });
    assert!(s.walk(e, [0.0; 3], 0.2).is_empty());
}

#[test]
fn a_passenger_takes_no_steps_and_a_body_is_not_its_own_ground() {
    let mut s = Stage::new();
    let body = |kind| velay_sim::RigidBody { kind, ..Default::default() };
    let deck = s.world.spawn();
    s.world.insert(deck, Transform { translation: [0.0, -0.5, 0.0].into(), ..Default::default() });
    let shape = velay_sim::ColliderShape::Box { half_extents: [5.0, 0.5, 5.0] };
    s.world.insert(deck, Collider { shape, ..Default::default() });
    s.world.insert(deck, body(velay_sim::BodyKind::Kinematic));
    s.world.insert(deck, Underfoot { surface: "wood".into() });
    // A walker whose body has its middle at its middle, with the feet a child of it.
    let walker = s.world.spawn();
    s.world.insert(walker, Transform { translation: [0.0, 0.95, 0.0].into(), ..Default::default() });
    let shape = velay_sim::ColliderShape::Capsule { radius: 0.3, height: 1.8 };
    s.world.insert(walker, Collider { shape, ..Default::default() });
    s.world.insert(walker, body(velay_sim::BodyKind::Kinematic));
    s.world.insert(walker, Parent { entity: deck });
    s.world.insert(walker, Transform { translation: [0.0, 1.45, 0.0].into(), ..Default::default() });
    let feet = s.world.spawn();
    s.world.insert(feet, Transform { translation: [0.0, -0.9, 0.0].into(), ..Default::default() });
    s.world.insert(feet, Parent { entity: walker });
    s.world.insert(feet, Footsteps::default());
    assert!(s.walk(deck, [10.0, 0.0, 0.0], 1.0).is_empty(), "the deck moves, not the feet");
    let steps = s.walk(walker, [2.0, 0.0, 0.0], 1.0);
    assert!((1..=3).contains(&steps.len()));
    assert!(steps.iter().all(|x| x["surface"] == json!("wood")));
}

/// A track follows whoever treads, ends as long ago as it takes to rise, and stays put once they stand.
#[test]
fn a_tread_leaves_a_track() {
    use velay_core::Treads;
    let mut s = Stage::new();
    let e = s.world.spawn();
    s.world.insert(e, Transform::default());
    s.world.insert(e, Treads { radius: 0.5, recover: 2.0, trail: vec![] });
    s.walk(e, [1.5, 0.0, 0.0], 4.0);
    let t = s.world.get::<Treads>(e).unwrap();
    assert!((5..=7).contains(&t.trail.len()), "{:?}", t.trail);
    assert!(t.trail.windows(2).all(|p| p[0][0] < p[1][0] && p[0][3] > p[1][3]));
    assert!(t.trail[0][0] > 2.4 && t.trail.last().unwrap()[0] > 5.0, "{:?}", t.trail);
    s.walk(e, [0.0; 3], 3.0);
    let rest = s.world.get::<Treads>(e).unwrap();
    assert_eq!(rest.trail.len(), 1);
    let before = s.world.hash();
    s.world.insert(e, rest.clone());
    assert_eq!(before, s.world.hash());
    s.walk(e, [0.0; 3], 1.0);
    assert_eq!(s.world.get::<Treads>(e).unwrap(), rest);
}

/// However long the track, its far end rises little by little.
#[test]
fn a_long_track_ends_softly() {
    use velay_core::Treads;
    let mut s = Stage::new();
    let e = s.world.spawn();
    s.world.insert(e, Transform::default());
    s.world.insert(e, Treads { radius: 0.3, recover: 60.0, trail: vec![] });
    let mut last: Option<Vec<[f32; 4]>> = None;
    for _ in 0..1500 {
        s.walk(e, [4.0, 0.0, 0.0], 1.0 / 60.0);
        let t = s.world.get::<Treads>(e).unwrap().trail;
        assert!(t.len() <= 200);
        if let Some(gone) = last.filter(|l| l[0][0] != t[0][0]) {
            assert!(gone[0][3] > 45.0, "one that was still down is gone: {:?}", gone[0]);
        }
        last = Some(t);
    }
    assert!(last.unwrap().len() > 60);
}
