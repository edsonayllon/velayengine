//! Clear things (`Surface::glass`).

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 300;
const H: u32 = 200;

fn world(env: Value, things: &[Value]) -> World {
    let mut e =
        json!({"sky_zenith": [0.3, 0.3, 0.3], "sky_horizon": [0.3, 0.3, 0.3], "ground": [0.3, 0.3, 0.3], "bloom": 0});
    e.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
    let mut all = vec![json!({"op": "spawn", "name": "env", "components": {"Environment": e}})];
    all.extend_from_slice(things);
    let ops: Vec<Op> = serde_json::from_value(Value::Array(all)).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn thing(name: &str, at: [f32; 3], mesh: Value, material: Value) -> Value {
    json!({"op": "spawn", "name": name, "components": {
        "Transform": {"translation": at}, "MeshRenderer": {"mesh": mesh, "material": material}}})
}

/// A wall five metres off, red on the left and green on the right, that glows evenly.
fn wall() -> Vec<Value> {
    let half = |name: &str, x: f32, c: [f32; 4]| {
        thing(
            name,
            [x, 0.0, -5.5],
            json!({"shape": "cube", "size": [20, 20, 1]}),
            json!({"base_color": c, "unlit": true}),
        )
    };
    vec![half("red", -10.0, [0.6, 0.05, 0.05, 1.0]), half("green", 10.0, [0.05, 0.6, 0.05, 1.0])]
}

fn glass(color: [f32; 3], frost: f32, mut more: Value) -> Value {
    more["frost"] = json!(frost);
    json!({"base_color": [color[0], color[1], color[2], 1.0], "surface": {"glass": more}})
}

fn view() -> View {
    View::look_at(Vec3::ZERO, Vec3::NEG_Z, 50.0)
}

fn shoot(gpu: &velay_render::Gpu, w: &World) -> RgbaImage {
    Renderer::new(gpu).capture(gpu, w, &view(), W, H).unwrap()
}

fn with(extra: Value) -> World {
    let mut all = wall();
    all.push(extra);
    world(json!({}), &all)
}

/// Across the middle, how red and how green a pixel is.
fn at(img: &RgbaImage, x: u32) -> [i32; 2] {
    let p = img.get_pixel(x, H / 2);
    [p[0] as i32, p[1] as i32]
}

#[test]
fn a_pane_shows_what_is_behind_it_in_its_tint() {
    let Some(gpu) = gpu() else { return };
    let pane = json!({"shape": "cube", "size": [2, 2, 0.02]});
    let bare = shoot(&gpu, &world(json!({}), &wall()));
    let clear = shoot(&gpu, &with(thing("pane", [0.0, 0.0, -2.0], pane.clone(), glass([1.0; 3], 0.02, json!({})))));
    for x in [100, 140, 160, 200] {
        for c in 0..2 {
            assert!((at(&clear, x)[c] - at(&bare, x)[c]).abs() < 14, "{x}: {:?} not {:?}", at(&clear, x), at(&bare, x));
        }
    }
    assert_eq!(at(&clear, 5), at(&bare, 5), "and beside it nothing has changed");
    // A red pane lets the red wall through and not the green.
    let red =
        shoot(&gpu, &with(thing("pane", [0.0, 0.0, -2.0], pane.clone(), glass([1.0, 0.02, 0.02], 0.02, json!({})))));
    assert!(at(&red, 110)[0] > 150 && at(&red, 190)[1] < 90, "{:?} {:?}", at(&red, 110), at(&red, 190));
    // Milk glass is a solid of its colour, and in the way of the light.
    let milk = shoot(&gpu, &with(thing("pane", [0.0, 0.0, -2.0], pane, glass([0.9; 3], 0.5, json!({"clear": 0.0})))));
    assert!((at(&milk, 110)[0] - at(&milk, 110)[1]).abs() < 6, "{:?}", at(&milk, 110));
}

#[test]
fn a_ball_bends_what_is_behind_it_and_frost_blurs_it() {
    let Some(gpu) = gpu() else { return };
    // Where the wall turns from red to green, and over how many pixels. (Not at a ball's rim, which
    // mirrors the grey sky.)
    let edge = |img: &RgbaImage| {
        let share = |x: u32| {
            let [r, g] = at(img, x);
            g as f32 / (r + g).max(1) as f32
        };
        let first = (124..240).find(|x| share(*x) > 0.35).unwrap();
        let last = (124..240).find(|x| share(*x) > 0.65).unwrap();
        (first, last - first)
    };
    let ball = |rough: f32, more: Value| {
        shoot(
            &gpu,
            &with(thing(
                "ball",
                [0.2, 0.0, -2.5],
                json!({"shape": "sphere", "radius": 0.9}),
                glass([1.0; 3], rough, more),
            )),
        )
    };
    let still = edge(&ball(0.02, json!({"thickness": 0.0}))).0;
    assert!(still.abs_diff(W / 2) <= 2, "with no way through it nothing is shifted: {still}");
    let bent = edge(&ball(0.02, json!({"thickness": 1.5}))).0;
    assert!(still.abs_diff(bent) > 8, "shifted from {still} to {bent}");
    let water = edge(&ball(0.02, json!({"thickness": 1.5, "bend": 1.1}))).0;
    assert!(still.abs_diff(water) < still.abs_diff(bent), "less bent, less shifted: {water}");
    let pane = |rough: f32| {
        let mesh = json!({"shape": "cube", "size": [3, 2, 0.02]});
        edge(&shoot(&gpu, &with(thing("pane", [0.0, 0.0, -2.0], mesh, glass([1.0; 3], rough, json!({}))))))
    };
    assert!(pane(0.02).1 < 4 && pane(0.4).1 > 6, "frost blurs: {:?} then {:?}", pane(0.02), pane(0.4));
}

/// The nearest of two shows, something in front hides it, it is there to be clicked on, and it casts no
/// shadow.
#[test]
fn clear_things_stand_among_the_others() {
    let Some(gpu) = gpu() else { return };
    let pane = |name: &str, z: f32, c: [f32; 3]| {
        thing(name, [0.0, 0.0, z], json!({"shape": "cube", "size": [2, 2, 0.02]}), glass(c, 0.02, json!({})))
    };
    let post = thing(
        "post",
        [0.0, 0.0, -1.0],
        json!({"shape": "cube", "size": [0.1, 2, 0.1]}),
        json!({"base_color": [0, 0, 1, 1], "unlit": true}),
    );
    let mut all = wall();
    all.extend([pane("near", -2.0, [1.0, 0.0, 0.0]), pane("far", -3.0, [0.0, 1.0, 0.0]), post]);
    let w = world(json!({}), &all);
    let mut r = Renderer::new(&gpu);
    let img = r.capture(&gpu, &w, &view(), W, H).unwrap();
    assert!(at(&img, 110)[0] > 150, "the near pane is the red one: {:?}", at(&img, 110));
    let mid = img.get_pixel(W / 2, H / 2);
    assert!(mid[2] > 200 && mid[0] < 60, "the post stands before it: {mid:?}");
    let ids = r.capture_ids(&gpu, &w, &view(), W, H, None).unwrap();
    assert_eq!(ids.id_at(110, H / 2), w.find("near"));

    let ground = |clear: f32| {
        world(
            json!({"ambient_intensity": 0.2}),
            &[
                json!({"op": "spawn", "components": {"Transform": {"rotation": [-90, 0, 0]}, "Light": {"kind": "directional", "intensity": 3}}}),
                thing("floor", [0.0, -1.5, -4.0], json!({"shape": "plane", "size": [20, 20]}), json!({})),
                thing(
                    "lid",
                    [0.0, 3.0, -4.0],
                    json!({"shape": "cube", "size": [3, 0.1, 3]}),
                    glass([1.0; 3], 0.1, json!({"clear": clear})),
                ),
            ],
        )
    };
    let spot = |clear: f32| {
        let q = view().project(W, H, Vec3::new(0.0, -1.5, -4.0)).unwrap();
        shoot(&gpu, &ground(clear)).get_pixel(q.x as u32, q.y as u32)[0]
    };
    assert!(spot(1.0) > spot(0.2) + 60, "{} and {}", spot(1.0), spot(0.2));
}

/// A view that rests, and one of a single sample a pixel, draw the same glass.
#[test]
fn glass_rests_with_the_scene() {
    let Some(gpu) = gpu() else { return };
    let mesh = json!({"shape": "sphere", "radius": 0.9});
    let look = |samples: u32| {
        let mut all = wall();
        all.push(thing(
            "ball",
            [0.0, 0.0, -2.5],
            mesh.clone(),
            glass([0.9, 1.0, 1.0], 0.02, json!({"thickness": 1.0, "rainbow": 1.0})),
        ));
        let w = world(json!({"edge_samples": samples}), &all);
        let mut r = Renderer::new(&gpu);
        let first = r.capture(&gpu, &w, &view(), W, H).unwrap();
        for _ in 0..3 {
            assert_eq!(first, r.capture(&gpu, &w, &view(), W, H).unwrap());
        }
        first
    };
    let (one, four) = (look(1), look(4));
    let far = (0..W).filter(|x| at(&one, *x).iter().zip(at(&four, *x)).any(|(a, b)| (a - b).abs() > 12)).count();
    assert!(far < 8, "{far} pixels of a row differ");
}

/// In fog, whichever kind, a pane is no brighter and no plainer than what is round it.
#[test]
fn glass_stands_in_the_fog() {
    let Some(gpu) = gpu() else { return };
    let plain = json!({"fog_density": 0.08, "fog_color": [0.3, 0.3, 0.3]});
    let lit = json!({"lit_fog": {"density": 0.2, "ambient": 1.0, "reach": 60}});
    for (kind, env) in [("plain", plain), ("lit", lit)] {
        let look = |clear: Option<f32>| {
            let mut all = vec![thing(
                "back",
                [0.0, 0.0, -40.0],
                json!({"shape": "cube", "size": [200, 200, 1]}),
                json!({"base_color": [0.02, 0.02, 0.02, 1.0]}),
            )];
            if let Some(clear) = clear {
                let mesh = json!({"shape": "cube", "size": [12, 12, 0.02]});
                all.push(thing("pane", [0.0, 0.0, -25.0], mesh, glass([1.0; 3], 0.0, json!({"clear": clear}))));
            }
            shoot(&gpu, &world(env.clone(), &all)).get_pixel(W / 2, H / 2)[0] as i32
        };
        let (bare, clear, milky) = (look(None), look(Some(1.0)), look(Some(0.3)));
        assert!((clear - bare).abs() < 14, "{kind} fog: {clear} through a clear pane, {bare} without");
        assert!((milky - bare).abs() < 26, "{kind} fog: {milky} for a milky one, {bare} without");
    }
}

/// Beside surfaces that mirror the screen, whose pass has nothing to do with it.
#[test]
fn glass_goes_with_screen_reflections() {
    let Some(gpu) = gpu() else { return };
    let mut all = wall();
    all.push(thing(
        "floor",
        [0.0, -1.0, -3.0],
        json!({"shape": "plane", "size": [20, 20]}),
        json!({"roughness": 0.05}),
    ));
    let bare = shoot(&gpu, &world(json!({"screen_reflections": 1.0}), &all));
    let pane = json!({"shape": "cube", "size": [1, 1, 0.02]});
    all.push(thing("pane", [0.0, 0.0, -2.0], pane, glass([1.0; 3], 0.0, json!({}))));
    let with = shoot(&gpu, &world(json!({"screen_reflections": 1.0}), &all));
    assert!((at(&with, 130)[0] - at(&bare, 130)[0]).abs() < 14, "{:?} {:?}", at(&with, 130), at(&bare, 130));
}

/// Something too bright for a half float behind it is white through glass, clear or frosted, not black squares.
#[test]
fn glass_bears_any_brightness() {
    let Some(gpu) = gpu() else { return };
    let pane = json!({"shape": "cube", "size": [6, 6, 0.02]});
    for frost in [0.0, 0.4] {
        let mut all = wall();
        let blaze = json!({"base_color": [0, 0, 0, 1], "emissive": [1e9, 1e9, 1e9]});
        all.push(thing("blaze", [0.0, 0.0, -4.0], json!({"shape": "sphere", "radius": 0.3}), blaze));
        let mut clear = glass([1.0; 3], frost, json!({}));
        clear["roughness"] = json!(frost.max(0.02));
        all.push(thing("pane", [0.0, 0.0, -2.0], pane.clone(), clear));
        let shot = shoot(&gpu, &world(json!({}), &all));
        let middle = shot.get_pixel(W / 2, H / 2).0;
        assert!(middle[..3].iter().all(|c| *c > 240), "{middle:?} at {frost}");
        let darkest = shot.pixels().map(|p| p.0[0].max(p.0[1])).min().unwrap();
        assert!(darkest > 60, "{darkest} at {frost}");
    }
}
