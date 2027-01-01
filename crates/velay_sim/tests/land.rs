//! Ground, roads, scattered things and paths in the running simulation.

use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{EntityId, Input, Schedule, Time, Transform, World};
use velay_sim::{Ray, raycast};

fn new_world() -> (World, Schedule) {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    (w, velay_sim::schedule())
}

fn spawn(w: &mut World, name: &str, components: Value) -> EntityId {
    let e = w.spawn();
    w.set_name(e, Some(name.into())).unwrap();
    for (c, v) in components.as_object().unwrap() {
        w.set_json(e, c, v.clone()).unwrap();
    }
    e
}

fn hills() -> Value {
    json!({"Transform": {"translation": [0, 3, 0]}, "Collider": {},
        "Terrain": {"size": [80, 60], "hills": [{"height": 8, "breadth": 25}]}})
}

fn at(w: &World, e: EntityId) -> Vec3 {
    w.get::<Transform>(e).unwrap().translation
}

fn under(w: &World, land: EntityId, p: Vec3) -> f32 {
    velay_core::land::height_under(w, land, p).unwrap()
}

#[test]
fn things_rest_on_the_ground_and_figures_walk_it() {
    let (mut w, mut s) = new_world();
    let land = spawn(&mut w, "land", hills());
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {"translation": [5, 14, 5]}, "CharacterController": {"camera_relative": false}}),
    );
    let ball = spawn(
        &mut w,
        "ball",
        json!({"Transform": {"translation": [-12, 14, -8]}, "RigidBody": {"linear_damping": 3, "angular_damping": 3},
            "Collider": {"shape": {"type": "sphere", "radius": 0.5}}}),
    );
    s.run_ticks(&mut w, 400);
    let p = at(&w, hero);
    assert!((p.y - under(&w, land, p)).abs() < 0.15, "{} over the ground", p.y - under(&w, land, p));
    let b = at(&w, ball);
    assert!((b.y - under(&w, land, b) - 0.5).abs() < 0.12, "{}", b.y - under(&w, land, b));
    w.resource_mut::<Input>().unwrap().axes.insert("move_x".into(), 1.0);
    for _ in 0..180 {
        s.step(&mut w);
        let p = at(&w, hero);
        assert!((p.y - under(&w, land, p)).abs() < 0.4, "at {p}");
    }
    assert!(at(&w, hero).x > p.x + 4.0);

    // Sculpted while it runs, the ground is solid where it is now.
    let mut t = w.get::<velay_core::Terrain>(land).unwrap();
    let c = at(&w, hero);
    t.strokes.push(velay_core::Stroke { at: [c.x, c.z], radius: 6.0, height: Some(-3.0), ..Default::default() });
    w.insert(land, t);
    w.resource_mut::<Input>().unwrap().axes.clear();
    s.run_ticks(&mut w, 90);
    let p = at(&w, hero);
    assert!(p.y < c.y - 1.5 && (p.y - under(&w, land, p)).abs() < 0.15, "{p} and {}", under(&w, land, p));
}

#[test]
fn every_scattered_thing_is_solid_and_can_be_picked() {
    let (mut w, mut s) = new_world();
    let land = spawn(&mut w, "land", hills());
    let wood = spawn(
        &mut w,
        "wood",
        json!({"Transform": {}, "Collider": {}, "MeshRenderer": {"mesh": {"shape": "cylinder", "radius": 0.4, "height": 6}},
            "Scatter": {"area": [50, 40], "count": 40, "spacing": 4}}),
    );
    s.step(&mut w);
    let places = velay_core::scattered(&w, wood).unwrap();
    assert!(places.len() > 30);
    for m in places.iter().take(12) {
        let p = m.w_axis.truncate();
        let size = m.x_axis.truncate().length();
        // From the side, at the middle of the trunk.
        let from = p + Vec3::new(1.4 * size, 0.5, 0.0);
        let hit = raycast(&w, Ray { origin: from, dir: Vec3::NEG_X }, 5.0).unwrap();
        assert_eq!(hit.name.as_deref(), Some("wood"));
        assert!((hit.distance - size).abs() < 0.05, "{} for {size}", hit.distance);
        let felt = velay_sim::touch_push(&w, land, from, p + Vec3::Y * 0.5, 0.1).unwrap();
        assert!((felt.0 - p).with_y(0.0).length() > 0.4 * size - 0.05, "{felt:?}");
    }
    // The ground is picked too, from above and where it is.
    let hit = raycast(&w, Ray { origin: Vec3::new(38.0, 50.0, 28.0), dir: Vec3::NEG_Y }, 100.0).unwrap();
    assert_eq!(hit.name.as_deref(), Some("land"));
    assert!((hit.point[1] - under(&w, land, Vec3::new(38.0, 0.0, 28.0))).abs() < 1e-2);
    // Nowhere to stand: nothing there, and nothing breaks.
    w.set_json(wood, "Scatter", json!({"area": [50, 40], "height": [500, 600]})).unwrap();
    s.run_ticks(&mut w, 3);
    assert!(raycast(&w, Ray { origin: Vec3::new(38.0, 50.0, 28.0), dir: Vec3::NEG_Y }, 100.0).is_some());
}

#[test]
fn a_cart_follows_its_road_uphill_and_round() {
    let (mut w, mut s) = new_world();
    let land = spawn(&mut w, "land", hills());
    let road = json!({"Transform": {}, "Road": {"level": 8}, "Spline": {"closed": true,
        "points": [[-25, 0, -15], [25, 0, -15], [25, 0, 15], [-25, 0, 15]]}});
    spawn(&mut w, "lane", road);
    let cart =
        spawn(&mut w, "cart", json!({"Transform": {}, "FollowSpline": {"spline": "lane", "speed": 6, "beside": 1.5}}));
    s.step(&mut w);
    let mut was = at(&w, cart);
    let mut gone = 0.0;
    for _ in 0..1500 {
        s.step(&mut w);
        let p = at(&w, cart);
        let step = p.distance(was);
        assert!(step < 0.16 && step > 0.05, "{step} in a tick at {p}");
        assert!((p.y - under(&w, land, p)).abs() < 0.35, "{} over the ground at {p}", p.y - under(&w, land, p));
        // It looks where it goes.
        let t = w.get::<Transform>(cart).unwrap();
        assert!((t.rotation * Vec3::NEG_Z).dot((p - was).normalize()) > 0.95);
        (was, gone) = (p, gone + step);
    }
    assert!(gone > 120.0);
}

#[test]
fn a_path_ends_once_or_turns_back() {
    let (mut w, mut s) = new_world();
    spawn(
        &mut w,
        "track",
        json!({"Transform": {"translation": [0, 1, 0]}, "Spline": {"points": [[0, 0, 0], [6, 0, 0]]}}),
    );
    let one = |mode: &str| json!({"Transform": {}, "FollowSpline": {"spline": "track", "speed": 3, "mode": mode}});
    let once = spawn(&mut w, "once", one("once"));
    let back = spawn(&mut w, "back", one("pingpong"));
    s.run_ticks(&mut w, 180);
    assert!(at(&w, once).distance(Vec3::new(6.0, 1.0, 0.0)) < 1e-3);
    assert!(at(&w, back).distance(Vec3::new(3.0, 1.0, 0.0)) < 0.1, "{}", at(&w, back));
    let ended = velay_sim::drain_events(&mut w).into_iter().filter(|e| e.kind == "path_finished").count();
    assert_eq!(ended, 1);
    let ahead = w.get::<Transform>(back).unwrap().rotation * Vec3::NEG_Z;
    assert!(ahead.x < -0.99, "on its way back it looks back: {ahead}");
}

#[test]
fn ground_with_a_fixed_body_is_the_ground_and_a_road_carries_at_its_height() {
    let (mut w, mut s) = new_world();
    let mut land = hills();
    land["RigidBody"] = json!({"kind": "fixed"});
    let land = spawn(&mut w, "land", land);
    let ball = json!({"Transform": {"translation": [20, 20, 12]}, "RigidBody": {"linear_damping": 3, "angular_damping": 3},
        "Collider": {"shape": {"type": "sphere", "radius": 0.5}}});
    let ball = spawn(&mut w, "ball", ball);
    let road = json!({"Transform": {}, "Road": {"lift": 0.5}, "Spline": {"straight": true, "points": [[-35, 0, -20], [35, 0, -20]]}});
    spawn(&mut w, "lane", road);
    let cart = spawn(&mut w, "cart", json!({"Transform": {}, "FollowSpline": {"spline": "lane", "speed": 8}}));
    for _ in 0..400 {
        s.step(&mut w);
        let c = at(&w, cart);
        let over = c.y - under(&w, land, c);
        assert!((over - 0.5).abs() < 0.3, "{over} over the ground at {c}, on a road that lies half a metre up");
    }
    let b = at(&w, ball);
    assert!((b.y - under(&w, land, b) - 0.5).abs() < 0.15, "{b}");
}
