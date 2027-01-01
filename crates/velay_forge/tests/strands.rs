//! Hair grown strand by strand, and what a figure wears.

use glam::{Mat4, Vec3};
use serde_json::json;
use velay_core::{Op, Pose, Schedule, Time, World};
use velay_forge::glb::{read_glb, write_glb};
use velay_forge::{Animator, Worn, strands};

fn grown(p: serde_json::Value, of: &[u8]) -> anyhow::Result<velay_forge::glb::Asset> {
    strands::grow(&serde_json::from_value(p).unwrap(), of)
}

fn figure() -> Vec<u8> {
    let p = json!({"name": "hero", "detail": "low", "textures": false, "hair": {"style": "none"}, "motion": {"clips": ["idle", "walk"]}});
    write_glb(&velay_forge::humanoid::build(&serde_json::from_value(p).unwrap(), None).unwrap()).unwrap()
}

#[test]
fn hair_grows_on_the_scalp_and_moves_with_who_wears_it() {
    let dir = std::env::temp_dir().join(format!("velay_strands_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let body = figure();
    std::fs::write(dir.join("hero.glb"), &body).unwrap();
    let ask =
        json!({"name": "hair", "source": "hero.glb", "scalp": true, "count": 800, "length": 0.15, "comb": [0, 0, 0.4]});
    let hair = grown(ask.clone(), &body).unwrap();
    assert_eq!(hair, grown(ask, &body).unwrap(), "the same every time");
    let (m, skel) = (&hair.parts[0].mesh, hair.skeleton.as_ref().unwrap());
    let strands = hair.extras["strands"].as_u64().unwrap() as usize;
    assert!((650..950).contains(&strands) && m.positions.len() == strands * 7 * 3, "{strands}");
    let src = read_glb(&body).unwrap();
    let bones = src.skeleton.unwrap().bones.len();
    assert_eq!(skel.bones.len(), bones + 12 * 3);
    let head = skel.bones.iter().position(|b| b.name == "head").unwrap();
    let neck = Mat4::from_cols_array(&skel.bones[head].inverse_bind).inverse().w_axis.truncate();
    let skin: Vec<Vec3> = src.parts.iter().flat_map(|p| &p.1.positions).map(|p| Vec3::from_array(*p)).collect();
    for s in m.positions.chunks(21).step_by(17) {
        let at = |i: usize| (0..3).map(|k| Vec3::from_array(s[i * 3 + k])).sum::<Vec3>() / 3.0;
        let (root, tip) = (at(0), at(6));
        assert!(root.y > neck.y - 0.03 && root.distance(neck) < 0.35, "{root} {neck}");
        assert!(skin.iter().any(|p| p.distance(root) < 0.02), "{root} is off the skin");
        let long: f32 = (0..6).map(|i| at(i).distance(at(i + 1))).sum();
        assert!((0.07..0.25).contains(&long), "{long}");
        assert!(tip.is_finite());
    }
    for (w, j) in m.weights.iter().zip(&m.joints) {
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-3 && j.iter().all(|j| (*j as usize) < skel.bones.len()));
    }
    std::fs::write(dir.join("hair.glb"), write_glb(&hair).unwrap()).unwrap();

    let mut world = World::new();
    velay_forge::setup_with_assets(&mut world, Some(dir.clone()));
    world.insert_resource(Time::default());
    let mut schedule = Schedule::new();
    velay_forge::add_systems(&mut schedule);
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "hero", "components": {
            "Transform": {}, "MeshRenderer": {"mesh": {"asset": "hero.glb"}}, "Animator": {"clip": "walk"}}},
        {"op": "spawn", "name": "hair", "components": {
            "Transform": {}, "MeshRenderer": {"mesh": {"asset": "hair.glb"}}, "Worn": {"of": "hero"},
            "BoneSprings": {"chains": hair.extras["chains"]}}},
    ]))
    .unwrap();
    velay_core::ops::apply_batch(&mut world, &ops).unwrap();
    let (e, h) = (world.find("hero").unwrap(), world.find("hair").unwrap());
    let mut run = |w: &mut World, n: usize| (0..n).for_each(|_| schedule.step(w));
    run(&mut world, 40);
    assert_eq!(world.get::<Worn>(h).unwrap().error, None);
    let (a, b) = (world.get::<Pose>(e).unwrap(), world.get::<Pose>(h).unwrap());
    for i in 0..bones {
        let far = (0..16).map(|k| (a.joints[i][k] - b.joints[i][k]).abs()).fold(0.0, f32::max);
        assert!(far < 1e-3, "{}: {far}", skel.bones[i].name);
    }
    // The ends of the hair lag behind a head that is carried off.
    let end = bones + 2;
    let place = |w: &World, i: usize| {
        let bind = Mat4::from_cols_array(&skel.bones[i].inverse_bind).inverse();
        (Mat4::from_cols_array(&w.get::<Pose>(h).unwrap().joints[i]) * bind).w_axis.truncate()
    };
    let at = |w: &World| place(w, end) - place(w, head);
    world.insert(e, Animator { playing: false, ..world.get::<Animator>(e).unwrap() });
    run(&mut world, 120);
    let still = at(&world);
    for i in 1..=12 {
        let mut t = world.get::<velay_core::Transform>(h).unwrap();
        t.translation.x = i as f32 * 0.05;
        world.insert(h, t);
        run(&mut world, 1);
    }
    assert!(at(&world).x < still.x - 0.005, "{} {still}", at(&world));
    run(&mut world, 240);
    assert!(at(&world).distance(still) < 5e-3);
    // Nobody to wear it is said.
    world.insert(h, Worn { of: "nobody".into(), ..Default::default() });
    run(&mut world, 1);
    assert!(world.get::<Worn>(h).unwrap().error.unwrap().contains("nobody"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn what_cannot_grow_is_said() {
    let body = figure();
    let why = |p| format!("{:#}", grown(p, &body).unwrap_err());
    assert!(why(json!({"part": "tail"})).contains("its parts are"));
    assert!(why(json!({"bone": "tail"})).contains("no bone \"tail\""));
    assert!(why(json!({"within": {"min": [9, 9, 9], "max": [10, 10, 10]}})).contains("within"));
    assert!(why(json!({"length": 0})).contains("metres"));
}

/// `glb` with the first number that the accessor `which` picks out of its JSON set to `to`.
fn spoilt(glb: &[u8], which: impl Fn(&serde_json::Value) -> u64, to: u32) -> Vec<u8> {
    let mut out = glb.to_vec();
    let long = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let said: serde_json::Value = serde_json::from_slice(&glb[20..20 + long]).unwrap();
    let list = &said["accessors"][which(&said) as usize];
    let view = &said["bufferViews"][list["bufferView"].as_u64().unwrap() as usize];
    let off = |v: &serde_json::Value| v["byteOffset"].as_u64().unwrap_or(0) as usize;
    let wide = match list["componentType"].as_u64() {
        Some(5121) => 1,
        Some(5123) => 2,
        _ => 4,
    };
    let at = 28 + long + off(view) + off(list);
    out[at..at + wide].copy_from_slice(&to.to_le_bytes()[..wide]);
    out
}

#[test]
fn a_damaged_source_is_said_and_not_followed() {
    let body = figure();
    let part = |v: &serde_json::Value| v["meshes"][0]["primitives"][0].clone();
    for bad in [
        spoilt(&body, |v| part(v)["indices"].as_u64().unwrap(), u32::MAX),
        spoilt(&body, |v| part(v)["attributes"]["JOINTS_0"].as_u64().unwrap(), u32::MAX),
    ] {
        let why = format!("{:#}", grown(json!({}), &bad).unwrap_err());
        assert!(why.contains("is damaged"), "{why}");
    }
}
