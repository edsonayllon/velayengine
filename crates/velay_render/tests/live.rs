//! Light worked out while the game runs (`Environment.live_light`).

mod common;

use common::*;
use glam::{Mat4, Vec3};
use serde_json::{Value, json};
use velay_core::{Environment, LightProbes, LiveLight, Op, Transform, World, ops::apply_batch};
use velay_render::{BakeSettings, Renderer, View, bake_probes};

const W: u32 = 480;
const H: u32 = 300;

fn world(ops: Value) -> World {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn cube(name: &str, at: [f32; 3], size: [f32; 3], color: [f32; 3]) -> Value {
    json!({"op": "spawn", "name": name, "components": {"Transform": {"translation": at},
        "MeshRenderer": {"mesh": {"shape": "cube", "size": size}, "material": {"base_color": [color[0], color[1], color[2], 1], "roughness": 0.9}}}})
}

/// A room 6 m wide, 4 deep and 3 high, open to the camera (+z), its left wall red, its right
/// green, lit by the sun through a hole in the roof.
fn room() -> World {
    let white = [0.8, 0.8, 0.8];
    world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.3, 0.45, 0.8], "sky_horizon": [0.6, 0.7, 0.9], "ambient_intensity": 0.6, "bloom": 0}}},
        {"op": "spawn", "name": "sun", "components": {"Transform": {"rotation": [-75, 0, 0]}, "Light": {"intensity": 6}}},
        cube("floor", [0.0, -0.1, 0.0], [6.4, 0.2, 4.4], white),
        cube("back", [0.0, 1.5, -2.1], [6.4, 3.0, 0.2], white),
        cube("red", [-3.1, 1.5, 0.0], [0.2, 3.0, 4.4], [0.8, 0.08, 0.06]),
        cube("green", [3.1, 1.5, 0.0], [0.2, 3.0, 4.4], [0.08, 0.6, 0.1]),
        cube("roof_l", [-2.0, 3.1, 0.0], [2.4, 0.2, 4.4], white),
        cube("roof_r", [2.0, 3.1, 0.0], [2.4, 0.2, 4.4], white),
        cube("short", [1.2, 0.5, 0.2], [0.8, 1.0, 0.8], white),
        cube("tall", [-1.4, 0.75, -0.6], [0.7, 1.5, 0.7], white),
    ]))
}

fn set_live(w: &mut World, l: Option<LiveLight>) {
    let e = w.view::<Environment>().iter().next().map(|(e, _)| e).unwrap();
    let mut env = w.get::<Environment>(e).unwrap();
    env.live_light = l;
    w.insert(e, env);
}

fn in_front() -> View {
    View::look_at(Vec3::new(0.0, 1.5, 7.2), Vec3::new(0.0, 1.4, 0.0), 40.0)
}

/// The mean of a small square of the picture about where `at` shows.
fn near(img: &image::RgbaImage, v: &View, at: Vec3) -> [f32; 3] {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let c: Mat4 = v.proj_matrix(w / h) * v.view_matrix();
    let c = c * at.extend(1.0);
    let (x, y) = ((c.x / c.w * 0.5 + 0.5) * w, (0.5 - c.y / c.w * 0.5) * h);
    let mut sum = [0.0; 3];
    for dy in -2..=2 {
        for dx in -2..=2 {
            let q = img.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32).0;
            (0..3).for_each(|k| sum[k] += q[k] as f32 / 25.0);
        }
    }
    sum
}

/// Beside the same light baked, which is worked out ray by ray with the real shapes.
#[test]
fn a_room_is_lit_as_the_bake_lights_it() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_live_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut w = room();
    let v = in_front();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let flat = r.capture(&gpu, &w, &v, W, H).unwrap();
    flat.save(out_dir().join("live_off.png")).unwrap();
    set_live(&mut w, Some(LiveLight { reach: 6.0, spacing: 1.0, ..LiveLight::default() }));
    let live = r.capture(&gpu, &w, &v, W, H).unwrap();
    live.save(out_dir().join("live_on.png")).unwrap();
    set_live(&mut w, None);
    assert_eq!(r.capture(&gpu, &w, &v, W, H).unwrap().as_raw(), flat.as_raw(), "off again is as before");

    let p = LightProbes { size: [5.6, 2.8, 3.8], spacing: 0.7, ..LightProbes::default() };
    let g = bake_probes(&w, None, &p, Vec3::new(0.0, 1.5, 0.0), BakeSettings::default(), &|_| false).unwrap();
    std::fs::write(dir.join("room.probes"), g.to_bytes()).unwrap();
    let e = w.spawn();
    w.insert(e, Transform::from_xyz(0.0, 1.5, 0.0));
    w.insert(e, LightProbes { asset: "room.probes".into(), ..p });
    let baked = r.capture(&gpu, &w, &v, W, H).unwrap();
    baked.save(out_dir().join("live_baked.png")).unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    std::fs::remove_dir_all(&dir).ok();
    for at in [
        Vec3::new(-2.6, 1.6, -2.0),
        Vec3::new(2.6, 1.6, -2.0),
        Vec3::new(0.0, 2.4, -2.0),
        Vec3::new(-2.6, 0.0, 1.0),
        Vec3::new(2.6, 0.0, 1.0),
        Vec3::new(-2.0, 3.0, 0.0),
        Vec3::new(2.0, 3.0, 0.0),
    ] {
        let [off, on, by] = [&flat, &live, &baked].map(|img| near(img, &v, at));
        let far = |a: [f32; 3]| (0..3).map(|k| (a[k] - by[k]).abs()).fold(0.0, f32::max);
        assert!(far(on) < 22.0 && far(on) < far(off) + 1.0, "{at}: off {off:.0?} live {on:.0?} baked {by:.0?}");
    }
}

/// A shut room about the origin, 6 m each way inside, its walls `thick`, with a camera in it.
fn shut(thick: f32, more: &[Value]) -> World {
    let mut all = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"ambient_intensity": 1.0, "bloom": 0, "exposure": 1.0}}}),
        json!({"op": "spawn", "name": "sun", "components": {"Transform": {"rotation": [-50, 30, 0]}, "Light": {"intensity": 6}}}),
    ];
    for a in 0..3 {
        for s in [-1.0f32, 1.0] {
            let (mut at, mut size) = ([0.0; 3], [6.0 + 2.0 * thick; 3]);
            at[a] = s * (3.0 + thick * 0.5);
            size[a] = thick;
            all.push(cube(&format!("wall{a}{s}"), at, size, [0.8; 3]));
        }
    }
    all.extend_from_slice(more);
    world(Value::Array(all))
}

fn mean(img: &image::RgbaImage) -> f32 {
    img.pixels().map(|p| p.0[..3].iter().map(|&v| v as f32).sum::<f32>() / 3.0).sum::<f32>() / img.pixels().len() as f32
}

#[test]
fn no_light_comes_through_walls() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(2.5, 1.5, 2.5), Vec3::new(-2.0, -1.0, -2.0), 70.0);
    for (thick, limit) in [(0.4, 3.0), (0.1, 6.0), (0.02, 6.0)] {
        let mut w = shut(thick, &[]);
        let sky = mean(&r.capture(&gpu, &w, &v, W, H).unwrap());
        set_live(&mut w, Some(LiveLight::default()));
        let img = r.capture(&gpu, &w, &v, W, H).unwrap();
        img.save(out_dir().join(format!("live_shut_{thick}.png"))).unwrap();
        assert!(mean(&img) < limit, "walls {thick} thick: {} (without: {sky})", mean(&img));
    }
}

fn put(w: &mut World, name: &str, at: Vec3) {
    let e = w.find(name).unwrap();
    let mut t = w.get::<Transform>(e).unwrap();
    t.translation = at;
    w.insert(e, t);
}

/// A lamp beside a red screen lights the far side red, and takes its light with it as it moves; shown frame by frame the
/// light ends where a capture has it, and then nothing more is worked out.
#[test]
fn light_follows_what_moves_and_then_rests() {
    let Some(gpu) = gpu() else { return };
    let lamp = json!({"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [-1.5, 0, 0]},
        "Light": {"kind": "point", "intensity": 4, "range": 12}}});
    // Something between the lamp and the wall the camera sees most of.
    let screen = cube("screen", [0.0, 0.0, 0.0], [0.3, 6.0, 4.0], [0.9, 0.1, 0.1]);
    let mut w = shut(0.4, &[lamp, screen]);
    set_live(&mut w, Some(LiveLight { reach: 6.0, spacing: 1.2, center: Some([0.0; 3]), ..LiveLight::default() }));
    let v = View::look_at(Vec3::new(2.5, 1.0, 2.5), Vec3::new(2.0, -1.0, -2.5), 70.0);
    let at = Vec3::new(2.0, -3.0, -1.0);
    let mut r = Renderer::new(&gpu);
    let screen = Screen::new(&gpu, W, H);
    let settle = |r: &mut Renderer, w: &World| {
        let mut n = 0;
        while !r.stats.scene_unchanged || n < 3 {
            screen.draw(r, &gpu, w, &v);
            n += 1;
            assert!(n < 600, "never rests");
        }
        n
    };
    settle(&mut r, &w);
    let shaded = screen.read(&gpu);
    // The lamp comes over to this side.
    put(&mut w, "lamp", Vec3::new(1.5, 1.0, 0.0));
    (0..40).for_each(|_| screen.draw(&mut r, &gpu, &w, &v));
    let soon = screen.read(&gpu);
    settle(&mut r, &w);
    let lit = screen.read(&gpu);
    // And the screen goes, with the frame before last still on it.
    put(&mut w, "screen", Vec3::new(0.0, 20.0, 0.0));
    screen.draw(&mut r, &gpu, &w, &v);
    settle(&mut r, &w);
    let open = screen.read(&gpu);
    let shot = r.capture(&gpu, &w, &v, W, H).unwrap();
    let fresh = Renderer::new(&gpu).capture(&gpu, &w, &v, W, H).unwrap();
    for (name, img) in
        [("shaded", &shaded), ("soon", &soon), ("lit", &lit), ("open", &open), ("shot", &shot), ("fresh", &fresh)]
    {
        img.save(out_dir().join(format!("live_move_{name}.png"))).unwrap();
    }
    assert_eq!(shot.as_raw(), fresh.as_raw(), "a capture is the same whatever was drawn before");
    let [shaded, soon, lit, open, shot] = [&shaded, &soon, &lit, &open, &shot].map(|img| near(img, &v, at));
    assert!(shaded[0] > shaded[1] * 1.5, "all it gets came off the red screen: {shaded:?}");
    assert!(soon[1] > shaded[1] * 1.5 && (soon[1] - lit[1]).abs() < 8.0, "{shaded:?} {soon:?} {lit:?}");
    assert!(lit[0] - lit[1] > open[0] - open[1] + 5.0, "without the red screen it is less red: {lit:?} {open:?}");
    (0..3).for_each(|k| assert!((open[k] - shot[k]).abs() < 6.0, "{open:?} {shot:?}"));
}

/// Walking through a street, the light on a wall stays as it is while the blocks move with the camera.
#[test]
fn light_stays_put_as_the_camera_goes() {
    let Some(gpu) = gpu() else { return };
    let mut w = room();
    set_live(&mut w, Some(LiveLight { reach: 6.0, spacing: 1.0, ..LiveLight::default() }));
    let mut r = Renderer::new(&gpu);
    let screen = Screen::new(&gpu, W, H);
    let spots =
        [Vec3::new(-2.0, 1.6, -2.0), Vec3::new(2.0, 1.6, -2.0), Vec3::new(1.6, 0.0, 1.0), Vec3::new(-1.6, 3.0, 0.0)];
    let mut before: Option<[[f32; 3]; 4]> = None;
    let mut worst = 0.0f32;
    for k in 0..100 {
        let x = (k as f32 - 40.0).max(0.0) * 0.04;
        let v = View::look_at(Vec3::new(-1.2 + x, 1.5, 8.0 - x), Vec3::new(0.0, 1.4, 0.0), 45.0);
        screen.draw(&mut r, &gpu, &w, &v);
        if k < 40 {
            continue;
        }
        let img = screen.read(&gpu);
        let now = spots.map(|s| near(&img, &v, s));
        if let Some(was) = before {
            for (a, b) in was.iter().flatten().zip(now.iter().flatten()) {
                worst = worst.max((a - b).abs());
            }
        }
        before = Some(now);
    }
    assert!(worst < 4.0, "{worst}");
}

/// Both eyes are lit alike.
#[test]
fn both_eyes_see_the_same_light() {
    let Some(gpu) = gpu() else { return };
    let mut w = room();
    let left = in_front();
    let right = View { eye: left.eye + Vec3::X * 0.064, ..left };
    let mut r = Renderer::new(&gpu);
    set_live(&mut w, Some(LiveLight { reach: 6.0, spacing: 1.0, ..LiveLight::default() }));
    let one = r.capture(&gpu, &w, &left, W, H).unwrap();
    let [l, rr] = r.capture_stereo(&gpu, &w, [&left, &right], W, H).unwrap();
    for at in [Vec3::new(-2.6, 1.6, -2.0), Vec3::new(2.6, 1.6, -2.0), Vec3::new(2.0, 3.0, 0.0)] {
        let (a, b, c) = (near(&one, &left, at), near(&l, &left, at), near(&rr, &right, at));
        (0..3).for_each(|k| assert!((a[k] - b[k]).abs() < 6.0 && (b[k] - c[k]).abs() < 2.0, "{a:?} {b:?} {c:?}"));
    }
}

/// Streets of houses under a low sun, at the settings it comes with.
#[test]
fn a_town_out_of_doors() {
    let Some(gpu) = gpu() else { return };
    let mut all = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0, "live_light": {}}}}),
        json!({"op": "spawn", "name": "sun", "components": {"Transform": {"rotation": [-35, 40, 0]}, "Light": {"intensity": 4}}}),
        cube("ground", [0.0, -0.5, -20.0], [120.0, 1.0, 120.0], [0.5, 0.5, 0.45]),
    ];
    for x in -4..=3 {
        for z in 0..6 {
            let c = ((x * 5 + z * 3) as f32 * 0.7).sin() * 0.3 + 0.5;
            let at = [x as f32 * 9.0 + 4.5, 3.0, -8.0 - z as f32 * 9.0];
            all.push(cube(&format!("house{x}_{z}"), at, [5.5, 6.0, 5.5], [0.85, c, 0.3]));
        }
    }
    let mut w = world(Value::Array(all));
    let v = View::look_at(Vec3::new(1.0, 1.7, 2.0), Vec3::new(-1.0, 2.5, -30.0), 65.0);
    let mut r = Renderer::new(&gpu);
    let on = r.capture(&gpu, &w, &v, W, H).unwrap();
    on.save(out_dir().join("live_town.png")).unwrap();
    set_live(&mut w, None);
    let off = r.capture(&gpu, &w, &v, W, H).unwrap();
    off.save(out_dir().join("live_town_off.png")).unwrap();
    // The shaded ground between the houses is blue under the sky alone, and warm from the walls beside it.
    let at = Vec3::new(0.0, 0.0, -9.0);
    let (on, off) = (near(&on, &v, at), near(&off, &v, at));
    assert!(on[0] / on[2] > off[0] / off[2] * 1.4, "{on:?} {off:?}");
}
