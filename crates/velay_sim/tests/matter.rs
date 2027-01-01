//! Cloth, soft bodies, vehicles, and things that hit each other and break.

use glam::{Quat, Vec3};
use serde_json::{Value, json};
use velay_core::{EntityId, Input, MeshGeometry, Schedule, Time, Transform, World};
use velay_sim::{Events, Ray, RigidBody, SoftState, Vehicle, raycast};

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

fn floor(w: &mut World) -> EntityId {
    spawn(
        w,
        "floor",
        json!({"Transform": {"translation": [0, -0.5, 0]}, "Collider": {"shape": {"type": "box", "half_extents": [200, 0.5, 200]}}}),
    )
}

fn run(w: &mut World, s: &mut Schedule, ticks: usize) {
    for _ in 0..ticks {
        s.step(w);
    }
}

fn at(w: &World, e: EntityId) -> Vec3 {
    w.get::<Transform>(e).unwrap().translation
}

fn points(w: &World, e: EntityId) -> Vec<Vec3> {
    w.get::<SoftState>(e).unwrap().at.iter().map(|p| Vec3::from_array(*p)).collect()
}

fn told<'a>(w: &'a World, name: &str) -> Vec<&'a velay_sim::Event> {
    w.resource::<Events>().unwrap().events.iter().filter(|e| e.kind == name).collect()
}

#[test]
fn a_curtain_hangs_and_the_wind_takes_a_flag() {
    let (mut w, mut s) = new_world();
    let curtain = spawn(
        &mut w,
        "curtain",
        json!({"Transform": {"translation": [0, 3, 0]}, "Cloth": {"size": [2, 2], "wind": 0}}),
    );
    let flag = spawn(
        &mut w,
        "flag",
        json!({"Transform": {"translation": [10, 3, 0]},
        "Cloth": {"size": [1.5, 1], "pinned": "left"}}),
    );
    spawn(&mut w, "air", json!({"Environment": {"wind": {"heading_deg": 90, "strength": 2}}}));
    run(&mut w, &mut s, 240);
    let hangs = points(&w, curtain);
    let (low, high) = hangs.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.y), b.max(p.y)));
    assert!((high - 3.0).abs() < 0.01 && (0.85..1.1).contains(&low), "{low} to {high}");
    assert!(hangs.iter().all(|p| p.z.abs() < 0.1));
    let blown = points(&w, flag);
    assert!(blown.iter().any(|p| p.z > 0.6), "the flag flies downwind");
    assert!(blown.iter().all(|p| p.distance(Vec3::new(9.25, 2.5, 0.0)) < 2.2), "and stays on its pole");
    assert!(at(&w, flag).distance(Vec3::new(10.0, 3.0, 0.0)) < 1e-5);
    let mesh = w.get::<MeshGeometry>(flag).unwrap();
    assert_eq!(mesh.positions.len(), mesh.normals.len());
}

#[test]
fn a_cloth_lies_on_what_it_meets_and_figures_go_through_it() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    spawn(
        &mut w,
        "ball",
        json!({"Transform": {"translation": [0, 1, 0]}, "Collider": {"shape": {"type": "sphere", "radius": 0.5}}}),
    );
    let lay = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    let sheet = spawn(
        &mut w,
        "sheet",
        json!({"Transform": {"translation": [0, 1.7, -1], "rotation": lay.to_array()},
        "Cloth": {"size": [2, 2], "pinned": "none"}}),
    );
    run(&mut w, &mut s, 240);
    let lies = points(&w, sheet);
    let top = lies.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    assert!((1.48..1.62).contains(&top), "{top}");
    for p in &lies {
        assert!(p.distance(Vec3::new(0.0, 1.0, 0.0)) > 0.46 && p.y > -0.03, "{p}");
    }
    assert!(lies.iter().any(|p| p.y < 0.9), "its edges hang down");

    spawn(&mut w, "door", json!({"Transform": {"translation": [5, 2.2, 0]}, "Cloth": {"size": [2, 2]}}));
    let hero = spawn(
        &mut w,
        "hero",
        json!({"Transform": {"translation": [5, 1, 2]}, "CharacterController": {"camera_relative": false}}),
    );
    run(&mut w, &mut s, 30);
    let (from, along) = (Vec3::new(5.0, 1.5, 1.0), Vec3::NEG_Z);
    let physics = w.resource::<velay_sim::PhysicsState>().unwrap();
    assert!(physics.ray_cast(from, along, 5.0, None).is_none(), "nothing solid is there");
    assert_eq!(
        raycast(&w, Ray::new(from, along), 5.0).unwrap().name.as_deref(),
        Some("door"),
        "but it can be pointed at"
    );
    w.resource_mut::<Input>().unwrap().axes.insert("move_y".into(), 1.0);
    run(&mut w, &mut s, 90);
    assert!(at(&w, hero).z < -1.5, "{}", at(&w, hero));
}

#[test]
fn a_jelly_squashes_and_comes_back_to_its_shape() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let jelly = spawn(
        &mut w,
        "jelly",
        json!({"Transform": {"translation": [0, 2, 0]},
        "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}}, "SoftBody": {"softness": 0.4}}),
    );
    let tall = |w: &World| {
        let (a, b) = w
            .get::<MeshGeometry>(jelly)
            .unwrap()
            .positions
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p[1]), b.max(p[1])));
        b - a
    };
    let mut least = f32::MAX;
    for _ in 0..90 {
        s.step(&mut w);
        least = least.min(tall(&w));
    }
    run(&mut w, &mut s, 240);
    let rests = tall(&w);
    assert!(least < 0.93, "it squashes: {least}");
    assert!(rests > least + 0.02 && rests > 0.8, "and comes back: {least}, {rests}");
    assert!((0.3..0.55).contains(&at(&w, jelly).y), "{}", at(&w, jelly));
}

#[test]
fn a_copied_world_goes_on_alike() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    spawn(
        &mut w,
        "flag",
        json!({"Transform": {"translation": [0, 3, 0]}, "Cloth": {"size": [1, 1], "pinned": "left"}}),
    );
    spawn(
        &mut w,
        "jelly",
        json!({"Transform": {"translation": [3, 1, 0]},
        "MeshRenderer": {"mesh": {"shape": "cube"}}, "SoftBody": {}}),
    );
    spawn(&mut w, "car", car(json!({"throttle": 0.7, "turn": 0.2})));
    let mut again = w.clone();
    again.insert_resource(Time::default());
    again.insert_resource(Input::default());
    let mut s2 = velay_sim::schedule();
    run(&mut w, &mut s, 90);
    run(&mut again, &mut s2, 90);
    assert_eq!(w.hash(), again.hash());
}

fn car(v: Value) -> Value {
    json!({"Transform": {"translation": [0, 0.9, 20]}, "RigidBody": {"mass": 1200},
        "Collider": {"shape": {"type": "box", "half_extents": [0.85, 0.35, 2]}},
        "MeshRenderer": {"mesh": {"shape": "cube", "size": [1.7, 0.7, 4]}}, "Vehicle": v})
}

fn set(w: &mut World, e: EntityId, change: impl Fn(&mut Vehicle)) {
    let mut v = w.get::<Vehicle>(e).unwrap();
    change(&mut v);
    w.insert(e, v);
}

#[test]
fn a_car_stands_drives_turns_and_stops() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let e = spawn(&mut w, "car", car(json!({})));
    run(&mut w, &mut s, 120);
    let v = w.get::<Vehicle>(e).unwrap();
    assert_eq!(v.wheels.len(), 4);
    assert!(v.wheels.iter().all(|w| w.on_ground && w.pressed.abs() < 0.02), "{v:?}");
    let stands = at(&w, e);
    assert!((stands.y - 0.71).abs() < 0.05, "{stands}");
    run(&mut w, &mut s, 120);
    assert!(at(&w, e).distance(stands) < 0.02, "it doesn't creep");

    set(&mut w, e, |v| v.throttle = 1.0);
    run(&mut w, &mut s, 180);
    let v = w.get::<Vehicle>(e).unwrap();
    assert!((10.0..20.0).contains(&v.speed), "{}", v.speed);
    assert!(at(&w, e).z < -5.0 + 10.0 && at(&w, e).x.abs() < 0.3, "forward is -z: {}", at(&w, e));
    assert!(v.wheels[0].rolled != 0.0);

    set(&mut w, e, |v| (v.throttle, v.turn) = (0.2, 1.0));
    let from = at(&w, e);
    run(&mut w, &mut s, 60);
    assert!(at(&w, e).x > from.x + 0.5, "right is +x: {} to {}", from, at(&w, e));
    let up = w.get::<Transform>(e).unwrap().rotation * Vec3::Y;
    assert!(up.y > 0.9, "it stays on its wheels");

    set(&mut w, e, |v| (v.throttle, v.turn, v.brake) = (0.0, 0.0, 1.0));
    run(&mut w, &mut s, 240);
    assert!(w.get::<Vehicle>(e).unwrap().speed.abs() < 0.1);
}

#[test]
fn a_car_follows_a_way_and_shows_its_wheels() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let r = 25.0;
    let ring: Vec<Value> = (0..12)
        .map(|i| {
            let a = i as f32 / 12.0 * std::f32::consts::TAU;
            json!([a.cos() * r, 0, a.sin() * r])
        })
        .collect();
    spawn(&mut w, "track", json!({"Transform": {}, "Spline": {"points": ring, "closed": true}}));
    let wheels: Vec<Value> = [(-0.8, -1.3), (0.8, -1.3), (-0.8, 1.3), (0.8, 1.3)]
        .iter()
        .enumerate()
        .map(|(i, (x, z))| json!({"at": [x, -0.3, z], "radius": 0.35, "steers": i < 2, "shown": format!("wheel{i}")}))
        .collect();
    let mut c = car(json!({"along": "track", "pace": 9, "wheels": wheels}));
    c["Transform"] =
        json!({"translation": [r, 0.9, 0], "rotation": Quat::from_rotation_y(std::f32::consts::PI).to_array()});
    let e = spawn(&mut w, "car", c);
    for i in 0..4 {
        spawn(
            &mut w,
            &format!("wheel{i}"),
            json!({"Transform": {}, "Parent": {"entity": e.0},
            "MeshRenderer": {"mesh": {"shape": "cylinder", "radius": 0.35, "height": 0.2}}}),
        );
    }
    let mut turned = 0.0;
    let mut last = at(&w, e);
    for _ in 0..1200 {
        s.step(&mut w);
        let p = at(&w, e);
        let away = Vec3::new(p.x, 0.0, p.z).length() - r;
        assert!(away.abs() < 2.5, "on its way: {away}");
        turned += last.angle_between(p);
        last = p;
    }
    assert!(turned > std::f32::consts::TAU, "all the way round: {turned}");
    let wheel = w.get::<Transform>(w.find("wheel0").unwrap()).unwrap();
    let axle = wheel.rotation * Vec3::Y;
    assert!(axle.x.abs() > 0.8 && axle.y.abs() < 0.01, "on its side, steering: {axle}");
}

#[test]
fn a_crate_breaks_when_it_is_hit_hard_enough() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let crate_ = |x: f32, strength: f32| {
        json!({"Transform": {"translation": [x, 0.5, 0]}, "RigidBody": {"mass": 20},
        "Collider": {}, "MeshRenderer": {"mesh": {"shape": "cube"}},
        "Breakable": {"strength": strength, "pieces": 12, "lasts": 2.0, "inside": [0.5, 0.3, 0.1]}})
    };
    let weak = spawn(&mut w, "weak", crate_(0.0, 30.0));
    let strong = spawn(&mut w, "strong", crate_(10.0, 3000.0));
    run(&mut w, &mut s, 60);
    assert!(w.contains(weak), "standing on the ground doesn't break it");
    for x in [0.0, 10.0] {
        spawn(
            &mut w,
            &format!("ball{x}"),
            json!({"Transform": {"translation": [x, 0.6, 4]}, "Velocity": {"linear": [0, 0, -15]},
            "RigidBody": {"mass": 10}, "Collider": {"shape": {"type": "sphere", "radius": 0.2}},
            "Impact": {"above": 20, "shake": 0.5, "particles": {}}}),
        );
    }
    run(&mut w, &mut s, 40);
    assert!(!w.contains(weak) && w.contains(strong));
    let broke = told(&w, "broke");
    assert_eq!(broke.len(), 1);
    assert_eq!(broke[0].data["by"], json!("ball0"));
    let pieces = w.view::<MeshGeometry>().len();
    assert!(pieces >= 12, "{pieces}");
    let heavy: f32 = w.view::<RigidBody>().values().iter().map(|b| b.mass).filter(|m| *m < 10.0).sum();
    assert!((heavy - 20.0).abs() < 0.1, "{heavy}");
    let hit = told(&w, "impact");
    assert_eq!(hit.iter().filter(|h| h.data["other"] == json!("weak")).count(), 1);
    let on_strong = hit.iter().find(|h| h.data["other"] == json!("strong")).unwrap();
    let where_: Vec<f32> = serde_json::from_value(on_strong.data["at"].clone()).unwrap();
    assert!((where_[2] - 0.5).abs() < 0.2, "on the face it hit: {where_:?}");
    assert!(on_strong.data["faces"][2].as_f64().unwrap() > 0.9, "facing back at the ball");
    run(&mut w, &mut s, 200);
    assert_eq!(w.view::<MeshGeometry>().len(), 0, "the pieces are taken away");
}

#[test]
fn anything_can_be_broken_by_hand() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let pane = spawn(
        &mut w,
        "pane",
        json!({"Transform": {"translation": [0, 1, 0], "scale": [2, 2, 1]}, "Collider": {},
        "MeshRenderer": {"mesh": {"shape": "plane", "size": [1, 1]}}, "Breakable": {"pieces": 30, "lasts": 0}}),
    );
    let frame = spawn(&mut w, "sticker", json!({"Transform": {}, "Parent": {"entity": pane.0}}));
    run(&mut w, &mut s, 5);
    w.set_json(pane, "Breakable", json!({"pieces": 30, "lasts": 0, "broken": true})).unwrap();
    run(&mut w, &mut s, 120);
    assert!(!w.contains(pane) && !w.contains(frame));
    assert!(w.view::<MeshGeometry>().len() > 20);
    for e in w.view::<MeshGeometry>().entities().to_vec() {
        assert!(at(&w, e).y > -0.1, "they lie on the ground: {}", at(&w, e));
    }
}

#[test]
fn a_soft_box_stands_on_the_ground() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let soft = spawn(
        &mut w,
        "cushion",
        json!({"Transform": {"translation": [0, 1, 0], "scale": [1.5, 0.5, 1]}, "MeshRenderer": {"mesh": {"shape": "cube"}},
            "SoftBody": {"softness": 0.3, "damping": 0.6}}),
    );
    run(&mut w, &mut s, 240);
    let mesh = w.get::<MeshGeometry>(soft).unwrap();
    assert!(mesh.positions.len() > 100, "it is fine enough to bend: {}", mesh.positions.len());
    let place = velay_core::place_of(&w, soft);
    let low = mesh.positions.iter().map(|p| place.transform_point3(Vec3::from_array(*p)).y).fold(f32::MAX, f32::min);
    assert!((-0.02..0.04).contains(&low), "{low}");
}

#[test]
fn a_cushion_catches_a_stone() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    spawn(
        &mut w,
        "cushion",
        json!({"Transform": {"translation": [0, 0.3, 0], "scale": [1.2, 0.5, 1.2]},
            "MeshRenderer": {"mesh": {"shape": "cube"}}, "SoftBody": {}}),
    );
    let stone = spawn(
        &mut w,
        "stone",
        json!({"Transform": {"translation": [0, 2.5, 0]}, "RigidBody": {"mass": 1},
            "Collider": {"shape": {"type": "sphere", "radius": 0.25}}}),
    );
    run(&mut w, &mut s, 120);
    let y = at(&w, stone).y;
    assert!((0.55..0.85).contains(&y), "it lies on it, a little sunk in: {y}");
}

#[test]
fn standing_is_no_hit_and_running_into_something_is() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let heavy = spawn(
        &mut w,
        "heavy",
        json!({"Transform": {"translation": [8, 0.5, 0]}, "RigidBody": {"mass": 400}, "Collider": {},
            "MeshRenderer": {"mesh": {"shape": "cube"}}, "Breakable": {}, "Impact": {}}),
    );
    let pane = spawn(
        &mut w,
        "pane",
        json!({"Transform": {"translation": [0, 1, -3]}, "Collider": {"shape": {"type": "box", "half_extents": [1, 1, 0.05]}},
            "Breakable": {"strength": 100}, "Impact": {"hold": 0.1}}),
    );
    spawn(
        &mut w,
        "hero",
        json!({"Transform": {"translation": [0, 1, 2]}, "CharacterController": {"camera_relative": false}}),
    );
    run(&mut w, &mut s, 60);
    assert!(w.contains(heavy) && told(&w, "impact").is_empty(), "standing hits nothing: {:?}", told(&w, "impact"));
    w.resource_mut::<Input>().unwrap().axes.insert("move_y".into(), 1.0);
    let mut held = false;
    for _ in 0..180 {
        s.step(&mut w);
        held |= !w.contains(pane) && velay_core::held_still(&w);
    }
    assert!(!w.contains(pane), "the hero runs through it");
    assert_eq!(told(&w, "broke")[0].data["by"], json!("hero"));
    assert!(held, "and the world holds its breath, though what was hit is gone");
    assert!(at(&w, w.find("hero").unwrap()).z < -4.0);
}

#[test]
fn what_hangs_on_a_broken_thing_goes_with_it() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let table = spawn(
        &mut w,
        "table",
        json!({"Transform": {"translation": [0, 5, 0]}, "RigidBody": {"mass": 0},
        "Collider": {"density": 40}, "MeshRenderer": {"mesh": {"shape": "cube"}}, "Velocity": {"linear": [6, 0, 0]}}),
    );
    let vase = json!({"Transform": {"translation": [0, 1, 0]}, "Parent": {"entity": table.0}, "Collider": {}, "Breakable": {}});
    let vase = spawn(&mut w, "vase", vase);
    let glass = spawn(
        &mut w,
        "glass",
        json!({"Transform": {"translation": [2, 0, 0]}, "Parent": {"entity": table.0},
        "Collider": {}, "MeshRenderer": {"mesh": {"shape": "cube"}}, "Breakable": {"broken": true, "burst": 0}}),
    );
    run(&mut w, &mut s, 2);
    assert!(!w.contains(glass));
    for e in w.view::<MeshGeometry>().entities().to_vec() {
        let v = w.get::<velay_sim::Velocity>(e).unwrap();
        assert!(v.linear[0] > 4.0, "the pieces go on with what they were part of: {v:?}");
    }
    let before = w.view::<MeshGeometry>().len();
    w.set_json(table, "Breakable", json!({"broken": true})).unwrap();
    run(&mut w, &mut s, 2);
    assert!(!w.contains(table) && !w.contains(vase) && w.view::<MeshGeometry>().len() > before);
}

#[test]
fn a_soft_ball_enters_a_goal_and_rests() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    spawn(
        &mut w,
        "goal",
        json!({"Transform": {"translation": [0, 0.5, 0]}, "Trigger": {},
        "Collider": {"shape": {"type": "box", "half_extents": [2, 0.5, 2]}}}),
    );
    let ball = spawn(
        &mut w,
        "ball",
        json!({"Transform": {"translation": [0, 3, 0], "rotation": [0.3, 0.2, 0.1, 0.927]},
        "MeshRenderer": {"mesh": {"shape": "cube"}}, "SoftBody": {"damping": 1}}),
    );
    run(&mut w, &mut s, 600);
    assert_eq!(told(&w, "trigger_enter").iter().filter(|e| e.data["other"] == json!("ball")).count(), 1);
    let version = w.get::<MeshGeometry>(ball).unwrap().version;
    run(&mut w, &mut s, 60);
    assert_eq!(w.get::<MeshGeometry>(ball).unwrap().version, version, "once it lies still it costs nothing to draw");
    w.remove::<velay_sim::SoftBody>(ball);
    run(&mut w, &mut s, 1);
    assert!(!w.has::<MeshGeometry>(ball) && !w.has::<SoftState>(ball));
}

#[test]
fn a_car_of_a_stretched_cube_has_wheels_its_size_and_stops_where_its_way_ends() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let mut c = car(json!({"along": "nowhere"}));
    c["Transform"] = json!({"translation": [0, 1, 0], "scale": [1.7, 0.7, 4]});
    c["Collider"] = json!({});
    c["MeshRenderer"] = json!({"mesh": {"shape": "cube"}});
    c["Velocity"] = json!({"linear": [0, 0, -10]});
    let e = spawn(&mut w, "car", c);
    run(&mut w, &mut s, 240);
    let v = w.get::<Vehicle>(e).unwrap();
    assert!((v.wheels[0].radius * 0.7 - 0.36).abs() < 0.01, "{}", v.wheels[0].radius);
    assert!(v.error.as_ref().unwrap().contains("nowhere") && v.speed.abs() < 0.1, "{v:?}");
}

#[test]
fn a_built_wall_breaks_in_its_own_shape_and_a_crushed_jelly_starts_over() {
    let (mut w, mut s) = new_world();
    floor(&mut w);
    let wall = velay_core::mesh::MeshData::from_primitive(&velay_core::Primitive::Cube { size: [6.0, 2.0, 0.3] });
    let e = spawn(
        &mut w,
        "wall",
        json!({"Transform": {"translation": [0, 1, 0]}, "MeshRenderer": {}, "Collider": {},
        "Breakable": {"broken": true, "burst": 0}}),
    );
    let (positions, indices) = (wall.positions, wall.indices);
    w.insert(e, MeshGeometry { positions, indices, version: 1, ..Default::default() });
    let jelly =
        spawn(&mut w, "jelly", json!({"Transform": {"translation": [9, 2, 0]}, "MeshRenderer": {}, "SoftBody": {}}));
    run(&mut w, &mut s, 1);
    let pieces = w.view::<MeshGeometry>().entities().to_vec();
    let widest = pieces.iter().filter(|p| **p != jelly).map(|p| at(&w, *p).x.abs()).fold(0.0, f32::max);
    assert!(widest > 1.5, "{widest}");

    let mut state = w.get::<SoftState>(jelly).unwrap();
    state.at[0] = [f32::NAN; 3];
    w.insert(jelly, state);
    run(&mut w, &mut s, 90);
    assert!(points(&w, jelly).iter().all(|p| p.is_finite()));
    assert!(at(&w, jelly).y < 1.0, "it falls again: {}", at(&w, jelly));
}

/// The pieces of a painted thing are painted as it was.
#[test]
fn pieces_keep_the_colours_of_the_vertices() {
    let (mut w, mut s) = new_world();
    let cube = velay_core::mesh::cube(Vec3::ONE);
    let side = |x: f32| if x < 0.0 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let colors: Vec<_> = cube.positions.iter().map(|p| side(p[0])).collect();
    let vase = spawn(
        &mut w,
        "vase",
        json!({"Transform": {}, "Collider": {}, "MeshRenderer": {}, "Breakable": {"broken": true, "burst": 0, "pieces": 8},
            "MeshGeometry": {"positions": cube.positions, "normals": cube.normals, "indices": cube.indices, "colors": colors, "version": 1}}),
    );
    run(&mut w, &mut s, 1);
    let pieces: Vec<_> = w.view::<MeshGeometry>().iter().filter(|(e, _)| *e != vase).map(|(_, g)| g.clone()).collect();
    assert!(pieces.len() > 3);
    assert!(pieces.iter().all(|g| g.colors.len() == g.positions.len()));
    let all: Vec<_> = pieces.iter().flat_map(|g| g.colors.iter().copied()).collect();
    assert!(all.contains(&[1.0, 0.0, 0.0]) && all.contains(&[0.0, 0.0, 1.0]));
}
