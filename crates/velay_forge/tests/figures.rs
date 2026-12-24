//! What a figure does over its clip: layers, blend spaces, reaching, planting its feet, swinging
//! and falling, on the standard rig in a world of one tilted floor.
use glam::{Mat4, Vec3};
use serde_json::json;
use velay_core::{EntityId, Op, Pose, Schedule, Time, Transform, World};
use velay_forge::animator::standard_rig;
use velay_forge::humanoid::bone;
use velay_forge::{Animator, Ragdoll, Reach, Touch};

struct Stage {
    world: World,
    schedule: Schedule,
}

/// The ground of these tests: flat to the left of the middle, a step 0.2 m high to the right.
fn step(x: f32) -> f32 {
    if x > 0.0 { 0.2 } else { 0.0 }
}

fn stage(touch: Option<Touch>, components: serde_json::Value) -> (Stage, EntityId) {
    let mut world = World::new();
    velay_forge::setup(&mut world);
    world.insert_resource(Time::default());
    if let Some(t) = touch {
        world.insert_resource(t);
    }
    let mut schedule = Schedule::new();
    velay_forge::add_systems(&mut schedule);
    let ops: Vec<Op> =
        serde_json::from_value(json!([{"op": "spawn", "name": "hero", "components": components}])).unwrap();
    velay_core::ops::apply_batch(&mut world, &ops).unwrap();
    let e = world.find("hero").unwrap();
    (Stage { world, schedule }, e)
}

fn flat() -> Touch {
    Touch {
        ray: |_, _, o, d, far| {
            let t = -o.y / d.y;
            (t > 0.0 && t < far).then(|| (o + d * t, Vec3::Y))
        },
        push: |_, _, at, r| (at.y < r).then(|| (at.with_y(r), Vec3::Y)),
    }
}

fn stepped() -> Touch {
    Touch {
        ray: |_, _, o, d, far| {
            let t = (step(o.x) - o.y) / d.y;
            (t > 0.0 && t < far).then(|| (o + d * t, Vec3::Y))
        },
        ..flat()
    }
}

impl Stage {
    fn run(&mut self, ticks: u64) {
        self.schedule.run_ticks(&mut self.world, ticks);
    }

    /// Where the hero's bones are, in the figure's own space.
    fn bones(&self, e: EntityId) -> Vec<Mat4> {
        let rig = standard_rig();
        let pose = self.world.get::<Pose>(e).unwrap();
        pose.joints
            .iter()
            .zip(&rig.skeleton.bones)
            .map(|(j, b)| Mat4::from_cols_array(j) * Mat4::from_cols_array(&b.inverse_bind).inverse())
            .collect()
    }

    fn at(&self, e: EntityId, name: &str) -> Vec3 {
        self.bones(e)[bone(name)].w_axis.truncate()
    }
}

/// No bone is longer or shorter than it was made (the hips move as one with their bone).
fn assert_whole(s: &Stage, e: EntityId) {
    let rig = standard_rig();
    let m = s.bones(e);
    for (i, b) in rig.skeleton.bones.iter().enumerate() {
        if let Some(p) = b.parent {
            let long = m[i].w_axis.truncate().distance(m[p as usize].w_axis.truncate());
            assert!((long - b.rest.translation.length()).abs() < 1e-3, "{} is {long} m long", b.name);
        }
    }
}

#[test]
fn feet_stand_on_the_step_that_is_there() {
    let (mut plain, p) = stage(Some(stepped()), json!({"Transform": {}, "Animator": {"clip": "idle"}}));
    let (mut s, e) = stage(Some(stepped()), json!({"Transform": {}, "Animator": {"clip": "idle"}, "FootPlant": {}}));
    plain.run(60);
    s.run(60);
    let rise = |n: &str| s.at(e, n).y - plain.at(p, n).y;
    assert!((rise("foot_r") - 0.2).abs() < 0.01, "right foot rose {}", rise("foot_r"));
    assert!(rise("foot_l").abs() < 0.01, "left foot rose {}", rise("foot_l"));
    assert_whole(&s, e);
    // The knee over the step bends forward.
    assert!(s.at(e, "shin_r").z < plain.at(p, "shin_r").z - 0.05);

    // Below the origin the hips come down so the lower foot reaches.
    s.world.insert(e, Transform { translation: Vec3::Y * 0.2, ..Default::default() });
    s.run(60);
    let ankle = s.at(e, "foot_l").y + 0.2;
    assert!((ankle - plain.at(p, "foot_l").y).abs() < 0.015, "the left ankle is at {ankle}");
    assert!(s.at(e, "hips").y < plain.at(p, "hips").y - 0.15);
    assert_whole(&s, e);
}

#[test]
fn flat_ground_and_no_ground_leave_the_clip_as_it_is() {
    let (mut plain, p) = stage(None, json!({"Transform": {}, "Animator": {"clip": "walk"}}));
    let (mut s, e) = stage(Some(flat()), json!({"Transform": {}, "Animator": {"clip": "walk"}, "FootPlant": {}}));
    for _ in 0..40 {
        plain.run(1);
        s.run(1);
        assert_eq!(s.world.get::<Pose>(e), plain.world.get::<Pose>(p));
    }
    let (mut s, e) = stage(
        Some(flat()),
        json!({"Transform": {"translation": [0, 5, 0]}, "Animator": {"clip": "walk"}, "FootPlant": {}}),
    );
    s.run(40);
    assert_eq!(s.world.get::<Pose>(e), plain.world.get::<Pose>(p));
}

#[test]
fn a_foot_tilts_to_the_slope() {
    let slope = Touch {
        ray: |_, _, o, d, far| {
            let n = Vec3::new(0.0, 1.0, 0.36).normalize();
            let t = -o.dot(n) / d.dot(n);
            (t > 0.0 && t < far).then(|| (o + d * t, n))
        },
        ..flat()
    };
    let (mut plain, p) = stage(None, json!({"Transform": {}, "Animator": {"clip": "idle"}}));
    let (mut s, e) = stage(Some(slope), json!({"Transform": {}, "Animator": {"clip": "idle"}, "FootPlant": {}}));
    plain.run(60);
    s.run(60);
    let up = |s: &Stage, e| s.bones(e)[bone("foot_l")].transform_vector3(Vec3::Y).normalize();
    let turned = up(&s, e).angle_between(up(&plain, p)).to_degrees();
    assert!((turned - 19.8).abs() < 1.5, "the foot turned {turned} degrees");
}

#[test]
fn a_hand_reaches_what_it_is_sent_to_and_comes_back() {
    let (mut s, e) =
        stage(None, json!({"Transform": {"translation": [3, 0, 1]}, "Animator": {"clip": "idle"}, "Reach": {}}));
    let to = |s: &mut Stage, x: serde_json::Value| s.world.insert(e, serde_json::from_value::<Reach>(x).unwrap());
    // In reach: exactly there, whatever way the figure is placed.
    let goal = Vec3::new(3.25, 1.25, 0.65);
    to(&mut s, json!({"limbs": {"hand_r": {"point": goal}}}));
    s.run(90);
    let hand = s.at(e, "hand_r") + Vec3::new(3.0, 0.0, 1.0);
    assert!(hand.distance(goal) < 0.01, "{hand}");
    assert_whole(&s, e);
    // A little too far: the back helps, and more so the more it may.
    let far = Vec3::new(3.2, 0.9, 0.2);
    let near = |s: &mut Stage, lean: f32| {
        to(s, json!({"lean": lean, "limbs": {"hand_r": {"point": far}}}));
        s.run(90);
        (s.at(e, "hand_r") + Vec3::new(3.0, 0.0, 1.0)).distance(far)
    };
    let (stiff, bent) = (near(&mut s, 0.0), near(&mut s, 1.0));
    assert!(bent < stiff - 0.1, "{stiff} {bent}");
    assert_whole(&s, e);
    // Nothing to reach for: back in the clip.
    to(&mut s, json!({"limbs": {"hand_r": {}}}));
    s.run(90);
    let (mut plain, p) = stage(None, json!({"Transform": {}, "Animator": {"clip": "idle"}}));
    plain.run(360);
    assert!(s.at(e, "hand_r").distance(plain.at(p, "hand_r")) < 1e-3);
    // What isn't there is said.
    to(&mut s, json!({"limbs": {"hand_r": {"target": "door"}}}));
    s.run(1);
    assert!(s.world.get::<Reach>(e).unwrap().error.unwrap().contains("door"));
    to(&mut s, json!({"limbs": {"paw": {"point": [0, 0, 0]}}}));
    s.run(1);
    assert!(s.world.get::<Reach>(e).unwrap().error.unwrap().contains("paw"));
}

#[test]
fn a_layer_moves_its_bones_and_no_others() {
    let walk = json!({"clip": "walk"});
    let (mut plain, p) = stage(None, json!({"Animator": walk}));
    let layer = json!({"layers": [{"clip": "raise_arms", "bones": ["upper_arm_r"], "hold": true}]});
    let (mut s, e) = stage(None, json!({"Animator": walk, "AnimationLayers": layer}));
    plain.run(120);
    s.run(120);
    for (i, (a, b)) in s.bones(e).iter().zip(plain.bones(p)).enumerate() {
        let name = velay_forge::humanoid::BONES[i].0;
        let moved = (a.x_axis - b.x_axis).length() > 1e-3 || (a.w_axis - b.w_axis).length() > 1e-3;
        assert_eq!(moved, ["upper_arm_r", "lower_arm_r", "hand_r"].contains(&name), "{name}");
    }
    // Not held, it is gone when it has ended.
    let once = json!({"layers": [{"clip": "raise_arms"}]});
    let (mut s, e) = stage(None, json!({"Animator": walk, "AnimationLayers": once}));
    s.run(200);
    plain.run(80);
    assert_eq!(s.world.get::<Pose>(e), plain.world.get::<Pose>(p));
    let l = &s.world.get::<velay_forge::AnimationLayers>(e).unwrap().layers[0];
    assert!(l.finished && l.shown == 0.0);
}

#[test]
fn an_added_layer_adds_only_what_its_clip_changes() {
    // The first frame of a clip over itself adds nothing; its movement comes on top of the walk.
    let walk = json!({"clip": "walk"});
    let added =
        |speed: f32| json!({"layers": [{"clip": "raise_arms", "additive": true, "speed": speed, "hold": true}]});
    let (mut plain, p) = stage(None, json!({"Animator": walk}));
    let (mut still, q) = stage(None, json!({"Animator": walk, "AnimationLayers": added(0.0)}));
    let (mut s, e) = stage(None, json!({"Animator": walk, "AnimationLayers": added(1.0)}));
    for x in [&mut plain, &mut still, &mut s] {
        x.run(90);
    }
    let apart = |a: &Stage, b: EntityId| {
        a.bones(b).iter().zip(plain.bones(p)).map(|(a, b)| (a.w_axis - b.w_axis).length()).fold(0.0, f32::max)
    };
    assert!(apart(&still, q) < 1e-4);
    assert!(apart(&s, e) > 0.2);
}

#[test]
fn a_blend_space_is_a_clip_alone_at_its_own_place() {
    let space =
        |at: f32| json!({"clips": [{"clip": "walk", "at": [0, 1]}, {"clip": "run", "at": [0, 3]}], "at": [0, at]});
    for (at, clip) in [(1.0, "walk"), (3.0, "run")] {
        let (mut plain, p) = stage(None, json!({"Animator": {"clip": clip}}));
        let (mut s, e) = stage(None, json!({"Animator": {"clip": "idle"}, "BlendSpace": space(at)}));
        plain.run(25);
        s.run(25);
        for (a, b) in s.bones(e).iter().zip(plain.bones(p)) {
            assert!((a.w_axis - b.w_axis).length() < 1e-3, "{clip}");
        }
    }
    let (mut s, e) = stage(None, json!({"BlendSpace": space(2.0), "Animator": {}}));
    s.run(200);
    assert_whole(&s, e);
}

#[test]
fn a_change_of_clip_that_is_carried_does_not_jump() {
    let (mut s, e) = stage(None, json!({"Animator": {"clip": "run"}}));
    s.run(31);
    let step = |s: &mut Stage| {
        let before = s.bones(e);
        s.run(1);
        before.iter().zip(s.bones(e)).map(|(a, b)| (a.w_axis - b.w_axis).length()).fold(0.0, f32::max)
    };
    let usual = step(&mut s);
    let mut a = s.world.get::<Animator>(e).unwrap();
    (a.clip, a.time) = ("kneel".into(), 1.0);
    s.world.insert(e, a.clone());
    let cut = step(&mut s);
    assert!(cut > usual * 3.0, "cut: {cut}, usual {usual}");
    (a.clip, a.time) = ("run".into(), 0.3);
    s.world.insert(e, a);
    s.world.insert(e, velay_forge::PoseCarry { over: 0.3, ..Default::default() });
    let mut worst: f32 = 0.0;
    for _ in 0..20 {
        worst = worst.max(step(&mut s));
    }
    assert!(worst < cut * 0.4, "carried: {worst}, cut {cut}");
    assert!(!s.world.has::<velay_forge::PoseCarry>(e), "used up, it goes");
}

#[test]
fn a_limp_figure_lies_on_the_floor_in_one_piece() {
    let (mut s, e) = stage(Some(flat()), json!({"Transform": {}, "Animator": {"clip": "walk"}, "Ragdoll": {}}));
    s.run(20);
    let (mut plain, p) = stage(None, json!({"Animator": {"clip": "walk"}}));
    plain.run(20);
    assert_eq!(s.world.get::<Pose>(e), plain.world.get::<Pose>(p), "until it is limp nothing changes");
    let mut d = s.world.get::<Ragdoll>(e).unwrap();
    (d.limp, d.push, d.push_at) = (true, [0.0, 1.0, 4.0], "chest".into());
    s.world.insert(e, d);
    let mut highest: f32 = 0.0;
    for t in 0..240 {
        s.run(1);
        let all = s.bones(e);
        assert!(all.iter().all(|m| m.is_finite()));
        assert!(all.iter().all(|m| m.w_axis.y > -0.05), "nothing falls through the floor (tick {t})");
        highest = all.iter().map(|m| m.w_axis.y).fold(0.0, f32::max);
    }
    assert!(highest < 0.6, "it lies: its highest joint is {highest} m up");
    assert_whole(&s, e);
    // It comes to rest.
    let before = s.bones(e);
    s.run(30);
    let drift = before.iter().zip(s.bones(e)).map(|(a, b)| (a.w_axis - b.w_axis).length()).fold(0.0, f32::max);
    assert!(drift < 0.05, "it still moves: {drift}");
    let d = s.world.get::<Ragdoll>(e).unwrap();
    assert!(d.hips[2] > 0.1, "the push carried it: {:?}", d.hips);
    // And gets up into its clip.
    s.world.insert(e, Ragdoll { limp: false, ..d });
    s.run(60);
    plain.run(330);
    assert_eq!(s.world.get::<Pose>(e), plain.world.get::<Pose>(p));
}

#[test]
fn a_chain_swings_after_the_body_and_settles() {
    // The arms stand in for a tail: the forge's figure has none.
    let chains = json!({"chains": [{"from": "upper_arm_l", "gravity": 0.0}]});
    let (mut plain, p) = stage(None, json!({"Animator": {"clip": "idle", "playing": false}}));
    let (mut s, e) =
        stage(None, json!({"Transform": {}, "Animator": {"clip": "idle", "playing": false}, "BoneSprings": chains}));
    plain.run(10);
    s.run(10);
    let lag = |s: &Stage| s.at(e, "hand_l").distance(plain.at(p, "hand_l"));
    assert!(lag(&s) < 1e-3);
    let mut most: f32 = 0.0;
    for i in 1..=20 {
        s.world.insert(e, Transform { translation: Vec3::X * (i as f32 * 0.05), ..Default::default() });
        s.run(1);
        most = most.max(lag(&s));
        assert_whole(&s, e);
    }
    assert!(most > 0.05, "it lags by {most}");
    s.run(180);
    assert!(lag(&s) < 0.005, "it settles: {}", lag(&s));
}

#[test]
fn poses_are_the_same_every_time() {
    let run = || {
        let (mut s, e) = stage(
            Some(stepped()),
            json!({"Transform": {}, "Animator": {"clip": "walk"}, "FootPlant": {}, "Ragdoll": {},
                "BoneSprings": {"chains": [{"from": "neck"}]}, "Reach": {"limbs": {"hand_l": {"point": [0, 1, -1]}}}}),
        );
        s.run(40);
        let d = s.world.get::<Ragdoll>(e).unwrap();
        s.world.insert(e, Ragdoll { limp: true, ..d });
        s.run(60);
        s.world.hash()
    };
    assert_eq!(run(), run());
}
