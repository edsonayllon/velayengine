//! Characters finding their way, noticing and deciding, through the same schedule a game runs.

use glam::{Vec2, Vec3};
use serde_json::{Value, json};
use velay_ai::{Awareness, BrainState, NavMap, NavState, NavStatus, Profile};
use velay_core::{Extension, Input, Schedule, Transform, World};
use velay_sim::Events;

/// A world with a 40 m floor whose top is at 0, and these things in it.
fn world(things: &[(&str, Value)]) -> World {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    velay_ai::setup(&mut w);
    add(&mut w, "floor", solid([0.0, -0.5, 0.0], [40.0, 1.0, 40.0]));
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

/// A box that stays put.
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

fn doing(w: &World, name: &str) -> String {
    w.get::<BrainState>(w.find(name).unwrap()).unwrap_or_default().doing.join(" ")
}

fn happened(w: &World, kind: &str) -> usize {
    w.resource::<Events>().unwrap().events.iter().filter(|e| e.kind == kind).count()
}

/// Steps until `done`, for at most so many seconds; how long it took.
fn until(w: &mut World, s: &mut Schedule, seconds: f32, mut done: impl FnMut(&World) -> bool) -> Option<f32> {
    for i in 0..(seconds * 60.0) as u32 {
        s.step(w);
        if done(w) {
            return Some(i as f32 / 60.0);
        }
    }
    None
}

fn person() -> Profile {
    Profile::new(0.3, 1.8, 0.35, 45.0)
}

/// The mesh of a world as its first tick has it.
fn mesh(w: &mut World) -> NavMap {
    velay_sim::physics::physics_sync(w);
    let mut m = NavMap::default();
    m.update(w);
    m
}

fn length(from: Vec3, path: &velay_ai::Path) -> f32 {
    let mut at = from;
    path.points.iter().fold(0.0, |n, p| {
        let to = Vec3::from_array(p.at);
        n + std::mem::replace(&mut at, to).distance(to)
    })
}

#[test]
fn a_path_over_open_ground_is_straight() {
    let mut w = world(&[]);
    let mut m = mesh(&mut w);
    let (a, b) = (Vec3::new(-15.0, 0.0, -13.0), Vec3::new(16.0, 0.0, 9.0));
    let p = m.path(person(), a, b).unwrap();
    assert!(p.complete);
    assert_eq!(p.points.len(), 1, "{:?}", p.points);
    assert!((p.length - a.distance(b)).abs() < 0.05, "{} for {}", p.length, a.distance(b));
}

#[test]
fn a_path_takes_the_short_way_round_a_wall_and_keeps_off_it() {
    // A wall 10 m long across the way, nearer its right end.
    let mut w = world(&[("wall", solid([-2.0, 1.0, 0.0], [10.0, 2.0, 0.5]))]);
    let mut m = mesh(&mut w);
    let (a, b) = (Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -5.0));
    let p = m.path(person(), a, b).unwrap();
    assert!(p.complete);
    // By way of the corner at (3, ±0.25), with the walker's width to spare.
    let best = 2.0 * Vec2::new(3.3, 4.45).length() + 1.1;
    assert!(p.length > best - 0.3 && p.length < best + 0.4, "{} for {best}: {:?}", p.length, p.points);
    assert!((length(a, &p) - p.length).abs() < 1e-3);
    for q in &p.points[..p.points.len() - 1] {
        assert!(q.at[0] >= 3.28 && q.at[0] < 3.6, "{:?}", p.points);
    }
}

/// The length of the shortest way around boxes `[x, z, half width, half depth]` already grown by
/// a walker's width, by trying every corner.
fn shortest(a: Vec2, b: Vec2, boxes: &[[f32; 4]]) -> f32 {
    let mut spots = vec![a, b];
    let inside = |p: Vec2, k: &[f32; 4], by: f32| (p.x - k[0]).abs() < k[2] - by && (p.y - k[1]).abs() < k[3] - by;
    for k in boxes {
        for (x, z) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let p = Vec2::new(k[0] + x * k[2], k[1] + z * k[3]);
            // (Nor over the edge of the floor.)
            if p.abs().max_element() < 19.6 && !boxes.iter().any(|k| inside(p, k, 1e-3)) {
                spots.push(p);
            }
        }
    }
    let open = |p: Vec2, q: Vec2| {
        !boxes.iter().any(|k| {
            let (mut lo, mut hi) = (0.0f32, 1.0f32);
            for (p, d, c, h) in [(p.x, q.x - p.x, k[0], k[2] - 1e-3), (p.y, q.y - p.y, k[1], k[3] - 1e-3)] {
                if d.abs() < 1e-6 {
                    if (p - c).abs() >= h {
                        return false;
                    }
                    continue;
                }
                let (s, t) = ((c - h - p) / d, (c + h - p) / d);
                (lo, hi) = (lo.max(s.min(t)), hi.min(s.max(t)));
            }
            lo < hi
        })
    };
    let mut far = vec![f32::MAX; spots.len()];
    let mut done = vec![false; spots.len()];
    far[0] = 0.0;
    while let Some(i) =
        (0..spots.len()).filter(|&i| !done[i] && far[i] < f32::MAX).min_by(|&i, &j| far[i].total_cmp(&far[j]))
    {
        done[i] = true;
        for j in 0..spots.len() {
            if !done[j] && far[i] + spots[i].distance(spots[j]) < far[j] && open(spots[i], spots[j]) {
                far[j] = far[i] + spots[i].distance(spots[j]);
            }
        }
    }
    far[1]
}

/// Numbers from 0 to 1, the same ones each time.
fn dice(mut seed: u64) -> impl FnMut() -> f32 {
    move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u32 << 24) as f32
    }
}

/// Walls all over the floor, and the same grown by a walker's width.
fn maze(chance: &mut impl FnMut() -> f32) -> (Vec<(String, Value)>, Vec<[f32; 4]>) {
    let (mut things, mut boxes) = (Vec::new(), Vec::new());
    for i in 0..45 {
        let (x, z) = ((chance() - 0.5) * 34.0, (chance() - 0.5) * 34.0);
        // One way or the other.
        let (long, thin) = (0.5 + chance() * 3.5, 0.2 + chance() * 0.3);
        let (w, d) = if chance() < 0.5 { (long, thin) } else { (thin, long) };
        things.push((format!("b{i}"), solid([x, 1.0, z], [w * 2.0, 2.0, d * 2.0])));
        boxes.push([x, z, w + 0.3, d + 0.3]);
    }
    (things, boxes)
}

/// Whether a walker has room to stand somewhere in a maze.
fn clear_of(boxes: &[[f32; 4]], p: Vec3) -> bool {
    !boxes.iter().any(|k| (p.x - k[0]).abs() < k[2] + 0.2 && (p.z - k[1]).abs() < k[3] + 0.2)
}
#[test]
fn paths_are_nearly_the_shortest_there_are() {
    let mut chance = dice(7);
    let (mut all, mut worst, mut n) = (0.0, 0.0f32, 0);
    for round in 0..12 {
        let (things, boxes) = maze(&mut chance);
        let things: Vec<(&str, Value)> = things.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
        let mut m = mesh(&mut world(&things));
        for _ in 0..12 {
            let mut spot = || Vec3::new((chance() - 0.5) * 36.0, 0.0, (chance() - 0.5) * 36.0);
            let (a, b) = (spot(), spot());
            if !clear_of(&boxes, a) || !clear_of(&boxes, b) || a.distance(b) < 6.0 {
                continue;
            }
            let best = shortest(Vec2::new(a.x, a.z), Vec2::new(b.x, b.z), &boxes);
            let p = m.path(person(), a, b).unwrap();
            if best > 100.0 || !p.complete {
                continue;
            }
            let over = p.length / best;
            // (Not shorter: that would be through a wall.)
            assert!(over > 0.985, "round {round}: {} for {best}", p.length);
            (all, worst, n) = (all + over, worst.max(over), n + 1);
        }
    }
    println!("{n} paths: {} of the shortest on average, {worst} at worst", all / n as f32);
    assert!(
        n > 60 && all / (n as f32) < 1.01 && worst < 1.08,
        "{n} paths, {} on average, {worst} at worst",
        all / n as f32
    );
}

#[test]
fn a_walker_goes_through_a_door_it_fits_and_not_one_it_does_not() {
    // A wall right across, with a gap 0.8 m wide and 2 m high.
    let things = [
        ("left", solid([-10.2, 1.5, 0.0], [19.6, 3.0, 0.3])),
        ("right", solid([10.2, 1.5, 0.0], [19.6, 3.0, 0.3])),
        ("lintel", solid([0.0, 2.5, 0.0], [0.8, 1.0, 0.3])),
    ];
    let mut w = world(&things);
    let mut m = mesh(&mut w);
    let (a, b) = (Vec3::new(4.0, 0.0, 4.0), Vec3::new(4.0, 0.0, -4.0));
    let p = m.path(person(), a, b).unwrap();
    assert!(p.complete, "0.6 m wide goes through 0.8");
    assert!(p.points.iter().any(|q| q.at[0].abs() < 0.15), "{:?}", p.points);
    for (what, big) in [("wide", Profile::new(0.6, 1.8, 0.35, 45.0)), ("tall", Profile::new(0.3, 2.3, 0.35, 45.0))] {
        let p = m.path(big, a, b).unwrap();
        assert!(!p.complete, "too {what}: {:?}", p.points);
        // It still comes as near as it can.
        let end = p.points.last().unwrap().at;
        assert!(end[2] > 0.0 && end[2] < 1.2, "{end:?}");
    }
}

#[test]
fn walkers_climb_stairs_and_ramps_and_not_ledges_or_cliffs() {
    let mut things = vec![("top".to_string(), solid([0.0, 1.0, -8.0], [6.0, 2.0, 6.0]))];
    for i in 0..8 {
        let h = 0.25 * (i + 1) as f32;
        things.push((format!("stair{i}"), solid([0.0, h / 2.0, -2.0 - 0.4 * i as f32], [2.0, h, 0.4])));
    }
    let things: Vec<(&str, Value)> = things.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    let mut w = world(&things);
    let up = Vec3::new(0.0, 2.0, -8.0);
    let p = mesh(&mut w).path(person(), Vec3::new(8.0, 0.0, -8.0), up).unwrap();
    assert!(p.complete);
    assert!(p.points.iter().any(|q| q.at[0].abs() < 1.0 && q.at[2] > -3.0), "by the stairs: {:?}", p.points);

    let mut w = world(&things[..1]);
    let p = mesh(&mut w).path(person(), Vec3::new(8.0, 0.0, -8.0), up).unwrap();
    assert!(!p.complete, "no stairs, no way up");

    for (deg, goes) in [(30.0f32, true), (60.0, false)] {
        // A ramp from the floor up to the ledge's edge at z = -5.
        let run = 2.0 / deg.to_radians().tan();
        let (l, half) = (run.hypot(2.0) + 0.3, deg.to_radians() / 2.0);
        let mut ramp = solid([0.0, 1.0, -5.0 + run / 2.0], [2.0, 0.1, l]);
        ramp["Transform"]["rotation"] = json!([half.sin(), 0.0, 0.0, half.cos()]);
        let mut w = world(&[things[0].clone(), ("ramp", ramp)]);
        let p = mesh(&mut w).path(person(), Vec3::new(8.0, 0.0, -8.0), up).unwrap();
        assert_eq!(p.complete, goes, "{deg} degrees: {:?}", p.points);
    }
}

#[test]
fn storeys_are_kept_apart() {
    // An upper floor over the whole room, reached by nothing.
    let mut w = world(&[("upper", solid([0.0, 3.1, 0.0], [10.0, 0.2, 10.0]))]);
    let mut m = mesh(&mut w);
    let below = m.path(person(), Vec3::new(8.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)).unwrap();
    assert!(below.complete && below.points.last().unwrap().at[1].abs() < 0.1);
    let above = m.path(person(), Vec3::new(8.0, 0.0, 0.0), Vec3::new(0.0, 3.2, 0.0)).unwrap();
    assert!(!above.complete);
}

#[test]
fn terrain_and_meshes_are_ground_too() {
    let n = 41;
    let heights: Vec<f32> = (0..n * n).map(|i| ((i % n) as f32 * 0.5).sin() * 0.8).collect();
    let mut w = World::new();
    velay_sim::setup(&mut w);
    velay_ai::setup(&mut w);
    add(
        &mut w,
        "land",
        json!({"Transform": {}, "Collider": {"shape":
        {"type": "heightfield", "rows": n, "cols": n, "size": [40.0, 40.0], "heights": heights}}}),
    );
    let p = mesh(&mut w).path(person(), Vec3::new(-15.0, 0.0, 0.0), Vec3::new(15.0, 0.0, 3.0)).unwrap();
    assert!(p.complete);
    let mut w = World::new();
    velay_sim::setup(&mut w);
    velay_ai::setup(&mut w);
    add(
        &mut w,
        "ring",
        json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [20.0, 20.0]}},
        "Collider": {"shape": {"type": "mesh_from_renderer"}}}),
    );
    let p = mesh(&mut w).path(person(), Vec3::new(-8.0, 0.0, 0.0), Vec3::new(8.0, 0.0, 3.0)).unwrap();
    assert!(p.complete && p.points.len() == 1, "{p:?}");
}

#[test]
fn hard_ground_is_gone_round_and_shut_ground_not_entered() {
    let area = |v: Value| json!({"Transform": {}, "NavArea": v});
    let (a, b) = (Vec3::new(0.0, 0.0, 6.0), Vec3::new(0.0, 0.0, -6.0));
    let widest = |w: &mut World| {
        let p = mesh(w).path(person(), a, b).unwrap();
        (p.complete, p.points.iter().map(|q| q.at[0].abs()).fold(0.0, f32::max))
    };
    let mut w = world(&[("mud", area(json!({"size": [6.0, 1.0, 4.0], "cost": 10.0})))]);
    let (ok, x) = widest(&mut w);
    assert!(ok && x > 2.9, "round the mud: {x}");
    let mut w = world(&[("mud", area(json!({"size": [36.0, 1.0, 1.0], "cost": 2.0})))]);
    let (ok, x) = widest(&mut w);
    assert!(ok && x < 1.0, "through a little mud rather than far round: {x}");
    let mut w = world(&[("gate", area(json!({"size": [40.0, 1.0, 1.0], "blocked": true})))]);
    assert!(!widest(&mut w).0);
}

#[test]
fn a_mesh_that_follows_changes_is_the_one_built_afresh() {
    let mut w = world(&[("wall", solid([0.0, 1.0, 0.0], [10.0, 2.0, 0.5]))]);
    let mut m = mesh(&mut w);
    let (a, b) = (Vec3::new(1.0, 0.0, 5.0), Vec3::new(1.0, 0.0, -5.0));
    let round = m.path(person(), a, b).unwrap();
    assert!(round.points.len() > 1);
    // The wall slides over, another comes, and then the first goes.
    let wall = w.find("wall").unwrap();
    w.view_mut::<Transform>().get_mut(wall).unwrap().translation.x = 7.0;
    add(&mut w, "other", solid([-3.0, 1.0, 2.0], [9.0, 2.0, 0.5]));
    velay_sim::physics::physics_sync(&mut w);
    m.update(&w);
    let moved = m.path(person(), a, b).unwrap();
    assert_ne!(moved, round);
    assert_eq!(moved, mesh(&mut w.clone()).path(person(), a, b).unwrap());
    w.despawn(wall);
    velay_sim::physics::physics_sync(&mut w);
    m.update(&w);
    assert_eq!(m.path(person(), a, b).unwrap(), mesh(&mut w.clone()).path(person(), a, b).unwrap());
}

const HERO: &str = "hero";

fn walker(from: [f32; 3], agent: Value) -> Value {
    json!({"Transform": {"translation": from}, "NavAgent": agent})
}

fn character(from: [f32; 3], agent: Value) -> Value {
    json!({"Transform": {"translation": from}, "CharacterController": {}, "NavAgent": agent})
}

#[test]
fn agents_walk_there_whatever_moves_them() {
    let wall = ("wall", solid([0.0, 1.0, 0.0], [10.0, 2.0, 0.5]));
    let goal = json!({"goal": [1.0, 0.0, -5.0]});
    let mut ball = walker([1.0, 0.4, 5.0], goal.clone());
    ball["RigidBody"] = json!({"lock_rotation": true});
    ball["Collider"] = json!({"shape": {"type": "sphere", "radius": 0.3}});
    for (what, mover) in [
        ("free", walker([1.0, 0.0, 5.0], goal.clone())),
        ("character", character([1.0, 0.0, 5.0], goal.clone())),
        ("body", ball),
    ] {
        let mut w = world(&[wall.clone(), ("mira", mover)]);
        let mut s = schedule();
        // The player's keys are for the player.
        let mut keys = Input::default();
        keys.axes.insert("move_x".into(), 1.0);
        w.insert_resource(keys);
        let took = until(&mut w, &mut s, 12.0, |w| nav(w, "mira").status == NavStatus::Arrived);
        let end = at(&w, "mira");
        assert!(took.is_some(), "{what} is at {end}: {:?}", nav(&w, "mira"));
        assert!(Vec2::new(end.x - 1.0, end.z + 5.0).length() < 0.35, "{what}: {end}");
        assert!(took.unwrap() < 6.5, "{what} took {took:?} s for 13 m");
        assert_eq!(happened(&w, "nav_arrived"), 1, "{what}");
        until(&mut w, &mut s, 1.0, |_| false);
        assert!(at(&w, "mira").distance(end) < 0.15, "{what} stays");
        assert_eq!(happened(&w, "nav_arrived"), 1, "{what}");
    }
}

#[test]
fn an_agent_follows_someone_and_stops_beside_them() {
    let mut w = world(&[
        (
            HERO,
            json!({"Transform": {"translation": [0.0, 0.0, 0.0]}, "CharacterController": {"camera_relative": false}}),
        ),
        ("mira", character([8.0, 0.0, 8.0], json!({"target": HERO, "speed": 5.0}))),
        ("wall", solid([4.0, 1.0, 4.0], [4.0, 2.0, 0.5])),
    ]);
    let mut s = schedule();
    assert!(until(&mut w, &mut s, 6.0, |w| nav(w, "mira").status == NavStatus::Arrived).is_some());
    let near = |w: &World| at(w, "mira").distance(at(w, HERO));
    assert!(near(&w) > 0.6 && near(&w) < 1.0, "{}", near(&w));
    let mut keys = Input::default();
    keys.axes.insert("move_x".into(), -1.0);
    w.insert_resource(keys);
    until(&mut w, &mut s, 3.0, |_| false);
    assert!(at(&w, HERO).x < -10.0 && near(&w) < 2.0, "kept up: {}", near(&w));
}

#[test]
fn an_agent_says_when_no_way_leads_there() {
    let mut w = world(&[
        ("roof", solid([5.0, 2.0, 0.0], [4.0, 4.0, 4.0])),
        ("mira", character([-5.0, 0.0, 0.0], json!({"goal": [5.0, 4.0, 0.0]}))),
    ]);
    let mut s = schedule();
    assert!(until(&mut w, &mut s, 8.0, |w| nav(w, "mira").status == NavStatus::Blocked).is_some());
    assert_eq!(happened(&w, "nav_blocked"), 1);
    let end = at(&w, "mira");
    assert!((end.x - 2.7).abs() < 0.4, "as near as it can be: {end}");
}

#[test]
fn a_link_is_leapt_there_and_back() {
    for legs in ["free", "character"] {
        // Two roofs 3 m apart, the far one a little lower.
        let mut w = world(&[
            ("near", solid([0.0, 2.0, 5.0], [6.0, 4.0, 6.0])),
            ("far", solid([0.0, 1.75, -4.0], [6.0, 3.5, 6.0])),
            ("jump", json!({"Transform": {"translation": [0.0, 4.0, 2.4]}, "NavLink": {"to": [0.0, -0.5, -3.8]}})),
            ("mira", character([2.0, 4.0, 7.0], json!({"goal": [2.0, 3.5, -6.0]}))),
        ]);
        let e = w.find("mira").unwrap();
        if legs == "free" {
            w.remove_json(e, "CharacterController");
        }
        let mut s = schedule();
        let mut top: f32 = 0.0;
        let there = until(&mut w, &mut s, 10.0, |w| {
            top = top.max(at(w, "mira").y);
            nav(w, "mira").status == NavStatus::Arrived
        });
        assert!(there.is_some(), "{legs}: {} {:?}", at(&w, "mira"), nav(&w, "mira"));
        assert!(top > 4.2, "{legs} rises: {top}");
        assert!((at(&w, "mira").y - 3.5).abs() < 0.1, "{legs}: {}", at(&w, "mira"));
        w.set_json(e, "NavAgent", json!({"goal": [2.0, 4.0, 7.0]})).unwrap();
        s.step(&mut w);
        let back = until(&mut w, &mut s, 10.0, |w| nav(w, "mira").status == NavStatus::Arrived);
        assert!(back.is_some() && at(&w, "mira").y > 3.95, "{legs} and back: {}", at(&w, "mira"));
    }
}

#[test]
fn crowds_pass_through_each_other_without_touching() {
    let mut things = Vec::new();
    for i in 0..24 {
        let a = i as f32 / 24.0 * std::f32::consts::TAU;
        let (x, z) = (a.cos() * 8.0, a.sin() * 8.0);
        things.push((format!("w{i}"), walker([x, 0.0, z], json!({"goal": [-x, 0.0, -z]}))));
    }
    let things: Vec<(&str, Value)> = things.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    let mut w = world(&things);
    let mut s = schedule();
    let mut nearest = f32::MAX;
    let done = until(&mut w, &mut s, 30.0, |w| {
        let all: Vec<Vec3> = things.iter().map(|(n, _)| at(w, n)).collect();
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                nearest = nearest.min(a.distance(*b));
            }
        }
        things.iter().all(|(n, _)| nav(w, n).status == NavStatus::Arrived)
    });
    assert!(done.is_some(), "{:?}", things.iter().map(|(n, _)| nav(&w, n).status).collect::<Vec<_>>());
    assert!(nearest > 0.5, "two of 0.6 m came to {nearest} m");
    for (i, (n, _)) in things.iter().enumerate() {
        let a = i as f32 / 24.0 * std::f32::consts::TAU;
        assert!(at(&w, n).distance(Vec3::new(-a.cos() * 8.0, 0.0, -a.sin() * 8.0)) < 2.0, "{n} is at {}", at(&w, n));
    }
}

#[test]
fn those_sent_to_one_spot_settle_around_it() {
    let names = ["a", "b", "c", "d", "e", "f"];
    let things: Vec<(&str, Value)> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (*n, walker([i as f32 * 2.0 - 5.0, 0.0, 8.0], json!({"goal": [0.0, 0.0, 0.0]}))))
        .collect();
    let mut w = world(&things);
    let mut s = schedule();
    until(&mut w, &mut s, 8.0, |_| false);
    let before: Vec<Vec3> = names.iter().map(|n| at(&w, n)).collect();
    velay_sim::drain_events(&mut w);
    until(&mut w, &mut s, 4.0, |_| false);
    for (n, was) in names.iter().zip(before) {
        assert_eq!(nav(&w, n).status, NavStatus::Arrived, "{n}");
        assert!(at(&w, n).length() < 2.3 && at(&w, n).distance(was) < 0.3, "{n}: {was} then {}", at(&w, n));
    }
    assert_eq!(happened(&w, "nav_arrived"), 0, "they have said so already");
}

#[test]
fn an_agent_let_go_stops() {
    let mut w = world(&[("mira", character([0.0, 0.0, 9.0], json!({"goal": [0.0, 0.0, -9.0]})))]);
    let e = w.find("mira").unwrap();
    let mut s = schedule();
    s.run_ticks(&mut w, 60);
    w.remove_json(e, "NavAgent");
    s.run_ticks(&mut w, 2);
    let here = at(&w, "mira");
    s.run_ticks(&mut w, 60);
    assert!(at(&w, "mira").distance(here) < 0.05);
    assert!(!w.has::<NavState>(e));
}

fn guard(from: [f32; 3], tree: Value) -> Value {
    let mut g = character(from, json!({}));
    g["Senses"] = json!({"notices": [HERO]});
    g["Brain"] = json!({"tree": tree});
    g
}

fn hero(from: [f32; 3]) -> (&'static str, Value) {
    (
        HERO,
        json!({"Transform": {"translation": from}, "CharacterController": {"camera_relative": false}, "Health": {"hp": 30}}),
    )
}

fn knows(w: &World, name: &str) -> Awareness {
    w.get::<Awareness>(w.find(name).unwrap()).unwrap_or_default()
}

#[test]
fn sight_has_a_cone_and_stops_at_walls() {
    let eyes = json!({"Transform": {}, "Senses": {"notices": [HERO]}});
    for (what, from, wall, seen) in [
        ("ahead", [0.0, 0.0, -8.0], false, true),
        ("behind", [0.0, 0.0, 8.0], false, false),
        ("right behind", [0.0, 0.0, 1.2], false, true),
        ("too far", [0.0, 0.0, -18.0], false, false),
        ("behind a wall", [0.0, 0.0, -8.0], true, false),
    ] {
        let mut things = vec![("eyes", eyes.clone()), hero(from)];
        if wall {
            things.push(("wall", solid([0.0, 1.5, -4.0], [4.0, 3.0, 0.3])));
        }
        let mut w = world(&things);
        let mut s = schedule();
        s.run_ticks(&mut w, 60);
        assert_eq!(knows(&w, "eyes").spotted, seen, "{what}");
        assert_eq!(happened(&w, "spotted"), seen as usize, "{what}");
    }
}

#[test]
fn a_target_out_of_sight_is_remembered_then_lost() {
    let mut w = world(&[
        ("eyes", json!({"Transform": {}, "Senses": {"notices": [HERO], "memory_seconds": 2.0, "hearing": 0.0}})),
        hero([0.0, 0.0, -6.0]),
    ]);
    let mut s = schedule();
    s.run_ticks(&mut w, 30);
    let e = w.find(HERO).unwrap();
    w.view_mut::<Transform>().get_mut(e).unwrap().translation = Vec3::new(0.0, 0.0, 9.0);
    s.run_ticks(&mut w, 60);
    let a = knows(&w, "eyes");
    assert!(a.spotted && !a.visible && Vec3::from_array(a.at).distance(Vec3::new(0.0, 0.0, -6.0)) < 0.1, "{a:?}");
    s.run_ticks(&mut w, 90);
    assert!(!knows(&w, "eyes").spotted);
    assert_eq!(happened(&w, "lost"), 1);
}

#[test]
fn noises_and_running_feet_are_heard() {
    let ears = json!({"Transform": {}, "Senses": {"notices": [HERO], "sight": 0.0}});
    let mut w = world(&[("ears", ears), hero([0.0, 0.0, 6.0])]);
    let mut s = schedule();
    s.run_ticks(&mut w, 30);
    assert!(knows(&w, "ears").noise.is_none(), "standing still is silent");
    let mut keys = Input::default();
    keys.axes.insert("move_x".into(), 1.0);
    keys.held.insert("run".into());
    w.insert_resource(keys);
    s.run_ticks(&mut w, 10);
    assert!(knows(&w, "ears").noise.is_some());
    // And what the game says makes a noise.
    let ears = json!({"Transform": {}, "Senses": {"notices": []}});
    let mut w = world(&[("ears", ears)]);
    let mut s = schedule();
    s.add("shot", |w: &mut World| {
        if w.resource::<velay_core::Time>().unwrap().tick == 5 {
            velay_sim::emit(w, "noise", None, json!({"at": [7.0, 0.0, 0.0], "radius": 9.0}));
            velay_sim::emit(w, "noise", None, json!({"at": [20.0, 0.0, 0.0], "radius": 9.0}));
        }
    });
    s.run_ticks(&mut w, 8);
    assert_eq!(knows(&w, "ears").noise, Some([7.0, 0.0, 0.0]));
    assert_eq!(happened(&w, "heard"), 1);
}

fn guard_tree() -> Value {
    json!({"selector": [
        {"named": {"name": "attack", "do": {"sequence": ["sees", {"near": {"within": 1.6}}, {"cooldown": {"seconds": 1.0,
            "do": {"sequence": [
                {"add": {"entity": "$target", "component": "Health", "field": "hp", "amount": -10, "min": 0}},
                {"emit": {"event": "hit"}}]}}}]}}},
        {"named": {"name": "chase", "do": {"sequence": ["sees", {"move_to": {"within": 1.2, "speed": 4.5}}]}}},
        {"named": {"name": "search", "do": {"sequence": ["knows", {"move_to": {"to": "$last_seen"}}, {"wait": {"seconds": 1}}]}}},
        {"named": {"name": "rounds", "do": {"patrol": {"points": [[-6, 0, 6], [6, 0, 6]], "wait": 0.5}}}}
    ]})
}

#[test]
fn a_guard_patrols_chases_attacks_searches_and_goes_back() {
    let mut w = world(&[
        ("wall", solid([0.0, 1.5, 0.0], [16.0, 3.0, 0.4])),
        ("guard", guard([-6.0, 0.0, 6.0], guard_tree())),
        hero([0.0, 0.0, -4.0]),
    ]);
    let mut s = schedule();
    let mut ends = (false, false);
    until(&mut w, &mut s, 10.0, |w| {
        let x = at(w, "guard").x;
        ends = (ends.0 || (ends.1 && x < -5.5), ends.1 || x > 5.5);
        assert!(doing(w, "guard").starts_with("rounds") || doing(w, "guard").is_empty(), "{}", doing(w, "guard"));
        ends == (true, true)
    });
    assert_eq!(ends, (true, true), "walked its rounds, there and back");
    // The hero steps out in front of it.
    let e = w.find(HERO).unwrap();
    let put = |w: &World, v: Vec3| w.view_mut::<Transform>().get_mut(e).unwrap().translation = v;
    put(&w, Vec3::new(0.0, 0.0, 6.0));
    assert!(until(&mut w, &mut s, 6.0, |w| doing(w, "guard").starts_with("chase move_to")).is_some());
    assert!(until(&mut w, &mut s, 6.0, |w| happened(w, "hit") >= 2).is_some(), "{}", doing(&w, "guard"));
    let hp = |w: &World| w.get_json(e, "Health").unwrap()["hp"].as_i64().unwrap();
    assert_eq!(hp(&w), 10);
    // And away behind the wall: it looks where it last was, then goes back.
    put(&w, Vec3::new(0.0, 0.0, -4.0));
    assert!(
        until(&mut w, &mut s, 3.0, |w| doing(w, "guard").starts_with("search")).is_some(),
        "{}",
        doing(&w, "guard")
    );
    assert!(
        until(&mut w, &mut s, 14.0, |w| doing(w, "guard").starts_with("rounds")).is_some(),
        "{}",
        doing(&w, "guard")
    );
    assert_eq!(hp(&w), 10);
}

/// Runs a lone brain, with no way to walk, and gives its memory.
fn thinks(tree: Value, ticks: u64) -> serde_json::Map<String, Value> {
    let mut w = world(&[("mira", json!({"Transform": {}, "Health": {"hp": 5}, "Brain": {"tree": tree}}))]);
    schedule().run_ticks(&mut w, ticks);
    let s = w.get::<BrainState>(w.find("mira").unwrap()).unwrap();
    s.memory.into_iter().collect()
}

#[test]
fn trees_choose_repeat_wait_and_give_up() {
    let mark = |k: &str| json!({"remember": {k: true}});
    let m = thinks(
        json!({"selector": [{"sequence": [{"check": {"component": "Health", "field": "hp", "is": "lt", "value": 3}}, mark("weak")]}, mark("well")]}),
        1,
    );
    assert!(m.contains_key("well") && !m.contains_key("weak"));
    let wait = |s: f32| json!({"wait": {"seconds": s}});
    let after = json!({"sequence": [wait(0.5), mark("waited")]});
    assert!(thinks(after.clone(), 28).is_empty());
    assert!(thinks(after, 31).contains_key("waited"));
    let limited = json!({"selector": [{"limit": {"seconds": 0.2, "do": wait(5.0)}}, mark("gave up")]});
    assert!(thinks(limited.clone(), 11).is_empty());
    assert!(thinks(limited, 14).contains_key("gave up"));
    let both = json!({"sequence": [{"parallel": [wait(0.1), wait(0.3)]}, mark("both")]});
    assert!(!thinks(both.clone(), 12).contains_key("both"));
    assert!(thinks(both, 20).contains_key("both"));
    let race = json!({"sequence": [{"race": [wait(0.1), wait(9.0)]}, mark("first")]});
    assert!(thinks(race, 8).contains_key("first"));
    let times = json!({"sequence": [{"repeat": {"times": 3, "do": wait(0.1)}}, mark("thrice")]});
    assert!(!thinks(times.clone(), 15).contains_key("thrice"));
    assert!(thinks(times, 22).contains_key("thrice"));
    assert!(thinks(json!({"sequence": [{"not": "sees"}, {"always": "sees"}, mark("ok")]}), 1).contains_key("ok"));
}

#[test]
fn an_event_reaches_the_brain_that_waits_for_it() {
    let tree = json!({"sequence": [{"event": {"kind": "hit", "about": "$self"}}, {"remember": {"hurt": true}}]});
    let mut w = world(&[
        ("mira", json!({"Transform": {}, "Brain": {"tree": tree}})),
        ("twin", json!({"Transform": {}, "Brain": {"like": "mira"}})),
    ]);
    let mut s = schedule();
    s.add("blow", |w: &mut World| {
        if w.resource::<velay_core::Time>().unwrap().tick == 3 {
            velay_sim::emit(w, "hit", None, json!({"other": "twin"}));
        }
    });
    for _ in 0..6 {
        s.step(&mut w);
        // As a host does that takes the events between ticks.
        velay_sim::drain_events(&mut w);
    }
    let hurt = |n: &str| w.get::<BrainState>(w.find(n).unwrap()).unwrap().memory.contains_key("hurt");
    assert!(hurt("twin") && !hurt("mira"));
}

#[test]
fn the_frightened_flee_and_the_idle_wander() {
    let flee = json!({"flee": {"from": HERO, "distance": 10.0, "speed": 5.0}});
    let mut w = world(&[hero([0.0, 0.0, 0.0]), ("mira", guard([2.0, 0.0, 0.0], flee))]);
    let mut s = schedule();
    let far = |w: &World| at(w, "mira").distance(at(w, HERO));
    assert!(until(&mut w, &mut s, 6.0, |w| far(w) >= 9.9).is_some(), "{}", far(&w));

    let mut w = world(&[("mira", guard([5.0, 0.0, 5.0], json!({"wander": {"radius": 4.0}})))]);
    let mut s = schedule();
    let mut places = std::collections::BTreeSet::new();
    until(&mut w, &mut s, 20.0, |w| {
        let p = at(w, "mira");
        assert!(p.distance(Vec3::new(5.0, 0.0, 5.0)) < 4.5, "{p}");
        places.insert((p.x.round() as i32, p.z.round() as i32));
        false
    });
    assert!(places.len() > 8, "{places:?}");

    let mut w = world(&[hero([0.0, 0.0, 0.0]), ("mira", guard([3.0, 0.0, 0.0], json!({"circle": {"around": HERO}})))]);
    let mut s = schedule();
    let mut sides = std::collections::BTreeSet::new();
    until(&mut w, &mut s, 9.0, |w| {
        let p = at(w, "mira");
        assert!((p.length() - 3.0).abs() < 0.8, "{p}");
        sides.insert((p.x > 0.0, p.z > 0.0));
        false
    });
    assert_eq!(sides.len(), 4);
}

fn busy() -> World {
    let mut things = vec![
        ("wall".to_string(), solid([0.0, 1.5, 0.0], [16.0, 3.0, 0.4])),
        ("crate".to_string(), json!({"Transform": {"translation": [3.0, 0.5, 3.0]}, "RigidBody": {}, "Collider": {}})),
        (
            "lead".to_string(),
            guard(
                [-6.0, 0.0, 6.0],
                json!({"selector": [
            {"sequence": ["sees", {"random": [{"circle": {}}, {"move_to": {}}, {"flee": {"distance": 5.0}}]}]},
            {"sequence": [{"chance": 0.5}, {"wait": {"seconds": 0.1, "up_to": 0.6}}]},
            {"wander": {"radius": 9.0}}]}),
            ),
        ),
        (HERO.to_string(), hero([0.0, 0.0, 5.0]).1),
    ];
    for i in 0..8 {
        let mut g = guard([i as f32 - 4.0, 0.0, 9.0], json!("stop"));
        g["Brain"] = json!({"like": "lead"});
        things.push((format!("g{i}"), g));
    }
    let things: Vec<(&str, Value)> = things.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    world(&things)
}

#[test]
fn the_same_world_goes_the_same_way() {
    let run = || {
        let mut w = busy();
        schedule().run_ticks(&mut w, 600);
        w.hash()
    };
    assert_eq!(run(), run());
}

#[test]
fn a_world_taken_up_from_a_save_thinks_and_walks_on() {
    // Only what the AI itself keeps is under test, so nothing that physics carries between
    // ticks: agents that need no body.
    let strip = |w: &mut World| {
        w.despawn(w.find("crate").unwrap());
        for e in w.entities().collect::<Vec<_>>() {
            if w.name(e) != Some(HERO) {
                w.remove_json(e, "CharacterController");
            }
        }
    };
    let mut a = busy();
    strip(&mut a);
    let mut s = schedule();
    s.run_ticks(&mut a, 217);
    let text = serde_json::to_string(&a.snapshot()).unwrap();
    let mut b = busy();
    b.load_snapshot(&serde_json::from_str(&text).unwrap()).unwrap();
    b.insert_resource(*a.resource::<velay_core::Time>().unwrap());
    assert_eq!(a.hash(), b.hash());
    let mut t = schedule();
    for i in 0..300 {
        s.step(&mut a);
        t.step(&mut b);
        assert_eq!(a.hash(), b.hash(), "{i} ticks on");
    }
}

#[test]
fn a_slip_in_a_tree_is_refused() {
    let mut w = world(&[]);
    let e = w.spawn();
    for tree in [json!({"move_too": {}}), json!({"move_to": {"wihtin": 2.0}}), json!({"sequence": "sees"})] {
        assert!(w.set_json(e, "Brain", json!({"tree": tree})).is_err(), "{tree}");
    }
    w.set_json(e, "Brain", json!({"tree": guard_tree()})).unwrap();
    let back = w.get_json(e, "Brain").unwrap();
    w.set_json(e, "Brain", back.clone()).unwrap();
    assert_eq!(w.get_json(e, "Brain").unwrap(), back);
}

#[test]
fn the_map_shows_where_one_can_go() {
    let mut w = world(&[
        ("wall", solid([0.0, 1.0, 0.0], [40.0, 2.0, 0.5])),
        ("mira", walker([0.0, 0.0, 5.0], json!({}))),
        (HERO, json!({"Transform": {"translation": [0.0, 0.0, -5.0]}})),
    ]);
    let call = |w: &World, p: Value| {
        let mut log = velay_core::OpLog::resume(w.clone(), 0);
        velay_ai::Ai.call(velay_core::ExtContext { project_root: None, trunk: &mut log }, "ai.map", p)
    };
    let out = call(&w, json!({"from": "mira", "to": HERO})).unwrap();
    assert_eq!(out["way"]["complete"], false);
    let (all, some) = (out["walkable_m2"].as_f64().unwrap(), out["reachable_m2"].as_f64().unwrap());
    assert!((all / some - 2.0).abs() < 0.02, "{all} {some}");
    assert!(out["images"][0]["png_base64"].as_str().unwrap().len() > 500);
    w.despawn(w.find("wall").unwrap());
    let out = call(&w, json!({"from": "mira", "to": [0, 0, -5], "image": false})).unwrap();
    assert_eq!(out["way"]["complete"], true);
    assert!(out.get("images").is_none());
    // A map of nowhere is empty, and one for a mouse is no more work than one for a person.
    let out = call(&w, json!({"center": [1e30, -1e30], "image": false})).unwrap();
    assert_eq!(out["walkable_m2"], 0.0);
    let out = call(&w, json!({"radius": 0.05, "size": 200, "image": false})).unwrap();
    assert_eq!(out["shows"], json!({"min": [-50.0, -50.0], "max": [50.0, 50.0]}));
    assert!(call(&w, json!({"from": "nobody"})).unwrap_err().to_string().contains("nobody"));
}

/// Someone on a character controller, with somewhere to go.
fn sent(from: Vec3, to: Vec3) -> Value {
    json!({"Transform": {"translation": from.to_array()}, "CharacterController": {},
           "NavAgent": {"goal": to.to_array()}})
}

#[test]
fn nobody_is_left_hanging_on_a_corner() {
    // Down narrow stairs beside a drop, from all over the landing: the way bends right at the edge.
    let mut things = vec![("deck".to_string(), solid([-9.9, 0.75, -3.7], [3.8, 1.5, 3.8]))];
    for i in 0..6 {
        let h = 0.25 * (i + 1) as f32;
        things.push((format!("stair{i}"), solid([-10.5, h / 2.0, -7.8 + i as f32 * 0.4], [2.6, h, 0.4])));
    }
    let things: Vec<(&str, Value)> = things.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    for i in 0..24 {
        let from = Vec3::new(-11.2 + (i % 6) as f32 * 0.52, 1.5, -5.0 + (i / 6) as f32 * 0.8);
        let mut w = world(&things);
        add(&mut w, "hero", sent(from, Vec3::new(9.0, 0.0, 6.0)));
        let mut s = schedule();
        let took = until(&mut w, &mut s, 15.0, |w| nav(w, "hero").status == NavStatus::Arrived);
        assert!(took.is_some(), "from {from}: at {}, {:?}", at(&w, "hero"), nav(&w, "hero"));
    }
}

#[test]
fn walkers_get_through_mazes_without_stopping() {
    let mut chance = dice(11);
    for round in 0..8 {
        let (things, boxes) = maze(&mut chance);
        let things: Vec<(&str, Value)> = things.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
        let mut w = world(&things);
        let mut m = mesh(&mut world(&things));
        let mut all = Vec::new();
        while all.len() < 6 {
            let mut spot = || Vec3::new((chance() - 0.5) * 36.0, 0.0, (chance() - 0.5) * 36.0);
            let (a, b) = (spot(), spot());
            if !clear_of(&boxes, a) || !clear_of(&boxes, b) {
                continue;
            }
            let Some(p) = m.path(person(), a, b).filter(|p| p.complete) else { continue };
            let name = format!("w{}", all.len());
            add(&mut w, &name, sent(a, b));
            all.push((name, p.length));
        }
        let mut s = schedule();
        let mut took = vec![None; all.len()];
        for i in 0..60 * 30 {
            s.step(&mut w);
            for (t, (n, _)) in took.iter_mut().zip(&all) {
                if t.is_none() && nav(&w, n).status == NavStatus::Arrived {
                    *t = Some(i as f32 / 60.0);
                }
            }
        }
        let speed = velay_ai::NavAgent::default().speed;
        for (t, (n, length)) in took.iter().zip(&all) {
            let most = length / speed * 1.15 + 1.5;
            assert!(t.is_some_and(|t| t < most), "round {round}, {n}: {t:?} for {length} m, {:?}", nav(&w, n));
        }
    }
}

#[test]
fn an_agent_switched_off_comes_to_a_stand() {
    let goal = json!({"goal": [0.0, 0.0, -9.0]});
    let start = [0.0, 0.0, 9.0];
    for parts in [character(start, goal.clone()), walker(start, goal.clone())] {
        let mut w = world(&[("mira", parts)]);
        let mut s = schedule();
        s.run_ticks(&mut w, 60);
        let e = w.find("mira").unwrap();
        let mut a = w.get::<velay_ai::NavAgent>(e).unwrap();
        a.enabled = false;
        w.insert(e, a);
        s.run_ticks(&mut w, 30);
        let here = at(&w, "mira");
        s.run_ticks(&mut w, 60);
        assert!(at(&w, "mira").distance(here) < 0.01, "from {here} to {}", at(&w, "mira"));
        assert_eq!(nav(&w, "mira").velocity, [0.0; 2]);
    }
}

#[test]
fn an_agent_with_a_collider_and_no_body_is_not_in_its_own_way() {
    // Nor is what it wears, or another like it.
    let shell = json!({"shape": {"type": "capsule", "radius": 0.3, "height": 1.8}, "offset": [0.0, 0.9, 0.0]});
    let one = |x: f32| {
        let mut p = walker([x, 0.0, 9.0], json!({"goal": [x, 0.0, -9.0]}));
        p["Collider"] = shell.clone();
        p
    };
    let mut w = world(&[("mira", one(0.0)), ("hero", one(0.7))]);
    let mira = w.find("mira").unwrap();
    add(
        &mut w,
        "hat",
        json!({"Transform": {"translation": [0.0, 1.9, 0.0]}, "Collider": {}, "Parent": {"entity": mira}}),
    );
    let mut m = mesh(&mut w);
    let p = m.path(person(), Vec3::new(0.0, 0.0, 9.0), Vec3::new(0.0, 0.0, -9.0)).unwrap();
    assert_eq!((p.complete, p.points.len()), (true, 1), "{p:?}");
    let mut s = schedule();
    let mut top = 0.0f32;
    let took = until(&mut w, &mut s, 8.0, |w| {
        top = top.max(at(w, "mira").y).max(at(w, "hero").y);
        ["mira", "hero"].iter().all(|n| nav(w, n).status == NavStatus::Arrived)
    });
    assert!(took.is_some() && top < 0.01, "{top} {:?}", nav(&w, "mira"));
}

#[test]
fn wild_numbers_do_no_harm() {
    let mut w = world(&[
        ("mira", walker([0.0, 0.0, 9.0], json!({"goal": [0.0, 0.0, -9.0], "speed": 1e39, "acceleration": 1e39}))),
        ("hero", character([3.0, 0.0, 9.0], json!({"goal": [1e30, 0.0, 0.0], "radius": 1e39}))),
    ]);
    schedule().run_ticks(&mut w, 30);
    assert!(at(&w, "mira").is_finite() && at(&w, "hero").is_finite());
}

#[test]
fn one_with_nowhere_to_wander_keeps_trying_now_and_then() {
    // On an island too small to walk about on, `wander` fails, and the rest of the tree goes on.
    let tree =
        json!({"selector": [{"wander": {"radius": 6.0, "around": [12.0, 0.0, 12.0]}}, {"wait": {"seconds": 100}}]});
    let mut w = world(&[("rock", solid([0.0, 2.0, 0.0], [1.4, 4.0, 1.4])), ("mira", guard([0.0, 4.0, 0.0], tree))]);
    let mut s = schedule();
    s.run_ticks(&mut w, 90);
    assert!(doing(&w, "mira").contains("wait"), "{}", doing(&w, "mira"));
}

#[test]
fn a_branch_that_fails_sends_nobody_anywhere() {
    // It sets out, but only while it sees someone; nobody is there, so it waits where it is.
    let tree = json!({"selector": [
        {"parallel": [{"move_to": {"to": [0.0, 0.0, -9.0]}}, {"face": [9.0, 0.0, 0.0]}, "sees"]},
        {"wait": {"seconds": 100}}]});
    let mut w = world(&[("mira", guard([0.0, 0.0, 9.0], tree))]);
    schedule().run_ticks(&mut w, 60);
    assert_eq!(doing(&w, "mira"), "wait");
    assert!(at(&w, "mira").distance(Vec3::new(0.0, 0.0, 9.0)) < 0.1, "{}", at(&w, "mira"));
}
