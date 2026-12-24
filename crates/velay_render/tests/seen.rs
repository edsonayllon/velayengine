//! What shows from how far (`DrawDistance`), what turns to the camera (`Billboard`), and a picture whose
//! parts are each exposed for themselves (`Film::local_exposure`).

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 240;
const H: u32 = 160;

fn world(env: Value, things: &[(&str, Value)]) -> World {
    let mut e = json!({"sky_zenith": [0, 0, 0], "sky_horizon": [0, 0, 0], "ground": [0, 0, 0], "bloom": 0});
    e.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
    let mut all = vec![json!({"op": "spawn", "name": "env", "components": {"Environment": e}})];
    all.extend(things.iter().map(|(name, c)| json!({"op": "spawn", "name": name, "components": c})));
    let ops: Vec<Op> = serde_json::from_value(Value::Array(all)).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn flat(color: [f32; 3]) -> Value {
    json!({"base_color": [color[0], color[1], color[2], 1.0], "unlit": true})
}

/// The view from `z` metres off, as wide as a one-metre box there.
fn from(z: f32) -> View {
    View::look_at(Vec3::new(0.0, 0.0, z), Vec3::ZERO, 2.0 * (0.5 / z).atan().to_degrees())
}

/// The share of the picture that is red, and that is green.
fn shares(img: &RgbaImage) -> (f32, f32) {
    let n = |c: usize| img.pixels().filter(|p| p[c] > 100 && p[1 - c] < 60).count() as f32 / (W * H) as f32;
    (n(0), n(1))
}

fn versions(fade: f32) -> World {
    let wall = |color, range: Value| {
        json!({"Transform": {}, "DrawDistance": range,
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [4, 4, 0.01]}, "material": flat(color)}})
    };
    world(
        json!({}),
        &[
            ("near", wall([0.8, 0.0, 0.0], json!({"to": 20, "fade": fade}))),
            ("far", wall([0.0, 0.8, 0.0], json!({"from": 20, "to": 40, "fade": fade}))),
        ],
    )
}

#[test]
fn one_version_melts_into_the_next_and_the_last_ends() {
    let Some(gpu) = gpu() else { return };
    let w = versions(4.0);
    let mut r = Renderer::new(&gpu);
    let mut at = |z: f32| shares(&r.capture(&gpu, &w, &from(z), W, H).unwrap());
    assert_eq!(at(15.0), (1.0, 0.0));
    assert_eq!(at(30.0), (0.0, 1.0));
    assert_eq!(at(41.0), (0.0, 0.0));
    for (z, share) in [(17.0, 0.25), (18.0, 0.5), (19.0, 0.75)] {
        let (red, green) = at(z);
        assert_eq!(red + green, 1.0, "at {z} m every pixel is one's or the other's");
        assert!((green - share).abs() < 0.03, "at {z} m the far one has {green}");
    }
    // What is clicked on is the one there is more of.
    let ids = |r: &mut Renderer, z: f32| r.capture_ids(&gpu, &w, &from(z), W, H, None).unwrap().id_at(W / 2, H / 2);
    assert_eq!(ids(&mut r, 17.0), w.find("near"));
    assert_eq!(ids(&mut r, 19.0), w.find("far"));
}

/// A range counts for what is under it, from where its own entity stands; and for each of a scatter's things.
#[test]
fn a_range_covers_what_is_under_it() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = world(
        json!({}),
        &[
            ("house", json!({"Transform": {}, "DrawDistance": {"to": 10, "fade": 0}})),
            (
                "door",
                json!({"Parent": {"entity": "house"}, "Transform": {"translation": [0, 0, -6]},
                    "MeshRenderer": {"mesh": {"shape": "cube", "size": [4, 4, 0.1]}, "material": flat([0.8, 0.0, 0.0])}}),
            ),
        ],
    );
    assert!(shares(&r.capture(&gpu, &w, &from(9.0), W, H).unwrap()).0 > 0.9, "15 m off, but its house is 9");
    assert_eq!(shares(&r.capture(&gpu, &w, &from(11.0), W, H).unwrap()).0, 0.0);

    let field = |range: Option<Value>| {
        let mut c = json!({"Transform": {}, "Scatter": {"area": [60, 60], "count": 900},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.6, 0.6, 0.6]}, "material": flat([0.8, 0.0, 0.0])}});
        if let Some(range) = range {
            c["DrawDistance"] = range;
        }
        world(json!({}), &[("stones", c)])
    };
    let down = View::look_at(Vec3::new(0.0, 12.0, 0.01), Vec3::ZERO, 120.0);
    let mut seen = |w: &World| {
        let img = r.capture(&gpu, w, &down, W, H).unwrap();
        let red = |x: u32, y: u32| (img.get_pixel(x, y)[0] > 100) as u32;
        let mid: u32 = (H / 2 - 10..H / 2 + 10)
            .flat_map(|y| (W / 2 - 10..W / 2 + 10).map(move |x| (x, y)))
            .map(|(x, y)| red(x, y))
            .sum();
        let side: u32 = (0..H).flat_map(|y| (0..30).map(move |x| (x, y))).map(|(x, y)| red(x, y)).sum();
        (mid, side)
    };
    let (all, some) = (seen(&field(None)), seen(&field(Some(json!({"to": 16})))));
    assert!(all.1 > 50 && some.1 == 0, "the far stones go: {all:?} {some:?}");
    assert!(some.0 > 0 && some.0 == all.0, "the near ones stay: {all:?} {some:?}");
}

#[test]
fn a_mesh_more_than_half_gone_casts_no_shadow() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // The camera is 10 metres from the lid, whose range ends so that it is 0, 40% or 60% gone.
    let mut dark = |to: f32| {
        let w = world(
            json!({"ambient_intensity": 0.2, "ambient_color": [1, 1, 1]}),
            &[
                (
                    "sun",
                    json!({"Transform": {"rotation": [-90, 0, 0]}, "Light": {"kind": "directional", "intensity": 3}}),
                ),
                ("floor", json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}}})),
                (
                    "lid",
                    json!({"Transform": {"translation": [0, 5, 0]}, "DrawDistance": {"to": to, "fade": 5},
                    "MeshRenderer": {"mesh": {"shape": "cube", "size": [3, 0.1, 3]}}}),
                ),
            ],
        );
        let view = View::look_at(Vec3::new(10.0, 5.0, 0.0), Vec3::ZERO, 40.0);
        let p = view.project(W, H, Vec3::ZERO).unwrap();
        r.capture(&gpu, &w, &view, W, H).unwrap().get_pixel(p.x as u32, p.y as u32)[0]
    };
    let (whole, less, more) = (dark(20.0), dark(13.0), dark(12.0));
    assert!(whole.abs_diff(less) < 8, "{whole} {less}");
    assert!(more > less + 60, "{less} {more}");
}

#[test]
fn a_billboard_turns_to_the_camera() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut covered = |board: Option<Value>, eye: Vec3| {
        let mut c = json!({"Transform": {"rotation": [90, 0, 0]},
            "MeshRenderer": {"mesh": {"shape": "plane", "size": [2, 2]}, "material": flat([0.8, 0.0, 0.0])}});
        if let Some(b) = board {
            c["Billboard"] = b;
        }
        shares(
            &r.capture(&gpu, &world(json!({}), &[("card", c)]), &View::look_at(eye, Vec3::ZERO, 40.0), W, H).unwrap(),
        )
        .0
    };
    let front = covered(None, Vec3::Z * 5.0);
    assert!(front > 0.1);
    for eye in [Vec3::X * 5.0, Vec3::NEG_Z * 5.0, Vec3::new(-3.0, 0.0, 4.0)] {
        assert!((covered(Some(json!({})), eye) - front).abs() < 0.01, "from {eye}");
    }
    let above = Vec3::new(0.0, 4.0, 3.0);
    let (upright, tilted) = (covered(Some(json!({})), above), covered(Some(json!({"upright": false})), above));
    assert!((tilted - front).abs() < 0.01 && upright < front * 0.8, "{upright} {tilted} {front}");
}

/// A dark half and a bright one come nearer to each other, with no rim along the edge between them, and
/// the detail in each keeps its contrast.
#[test]
fn each_part_can_be_exposed_for_itself() {
    let Some(gpu) = gpu() else { return };
    let half = |x: f32, light: f32| {
        json!({"Transform": {"translation": [x, 0, 0]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [4, 8, 0.1]}, "material": flat([light, light, light])}})
    };
    let speck = |x: f32, light: f32| {
        json!({"Transform": {"translation": [x, 0, 0.1]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.08, 0.08, 0.1]}, "material": flat([light, light, light])}})
    };
    let things = [("dark", half(-2.0, 0.03)), ("bright", half(2.0, 0.75)), ("speck", speck(-0.8, 0.06))];
    let mut r = Renderer::new(&gpu);
    let view = View::look_at(Vec3::Z * 4.0, Vec3::ZERO, 40.0);
    let mut row = |film: Value| {
        let img = r.capture(&gpu, &world(json!({"film": film}), &things), &view, W, H).unwrap();
        (0..W).map(|x| img.get_pixel(x, H / 2)[0] as i32).collect::<Vec<_>>()
    };
    let (plain, even) = (row(json!({"tone": "linear"})), row(json!({"tone": "linear", "local_exposure": 0.8})));
    let speck_at = view.project(W, H, Vec3::new(-0.8, 0.0, 0.15)).unwrap().x as usize;
    assert!(even[20] > plain[20] + 15, "the dark is lifted: {} from {}", even[20], plain[20]);
    assert!(even[220] < plain[220] - 15, "the bright is held back: {} from {}", even[220], plain[220]);
    let ratio = |r: &[i32]| r[speck_at] as f32 / r[20] as f32;
    assert!(ratio(&even) > ratio(&plain) * 0.8, "{} from {}", ratio(&even), ratio(&plain));
    for (x, side) in [(W as usize / 2 - 4, 20), (W as usize / 2 + 4, 220)] {
        assert!((even[x] - even[side]).abs() < 26, "no rim at {x}: {} beside {}", even[x], even[side]);
    }
    assert_eq!(plain, row(json!({"tone": "linear", "local_exposure": 0.0})));
}

/// Half see-through versions melt into each other too: together they never cover more or less than one does.
#[test]
fn versions_that_leave_pixels_out_melt_as_well() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = versions(4.0);
    for name in ["near", "far"] {
        let op = json!([{"op": "patch", "entity": name, "component": "MeshRenderer", "value": {"material": {"opacity": 0.6}}}]);
        apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(op).unwrap()).unwrap();
    }
    for (z, share) in [(10.0, 0.0), (17.0, 0.25), (18.0, 0.5), (19.0, 0.75), (30.0, 1.0)] {
        let (red, green) = shares(&r.capture(&gpu, &w, &from(z), W, H).unwrap());
        assert!((red + green - 0.6).abs() < 0.02, "at {z} m {red} and {green}");
        assert!((green - 0.6 * share).abs() < 0.03, "at {z} m {green}");
    }
}

/// A range on a group counts from the group for a scatter in it as well.
#[test]
fn a_groups_range_takes_all_of_a_scatter_at_once() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = world(
        json!({}),
        &[
            ("village", json!({"Transform": {}, "DrawDistance": {"to": 30, "fade": 0}})),
            (
                "stones",
                json!({"Parent": {"entity": "village"}, "Transform": {}, "Scatter": {"area": [60, 60], "count": 900},
                    "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.6, 0.6, 0.6]}, "material": flat([0.8, 0.0, 0.0])}}),
            ),
        ],
    );
    let mut at = |y: f32| {
        let view = View::look_at(Vec3::new(0.0, y, 0.01), Vec3::ZERO, 90.0);
        shares(&r.capture(&gpu, &w, &view, W, H).unwrap()).0
    };
    let (inside, outside) = (at(29.0), at(31.0));
    assert!(inside > 0.01, "{inside}");
    assert_eq!(outside, 0.0);
}

/// A decal goes as far as what it lies on has gone.
#[test]
fn a_decal_fades_with_its_wall() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = world(
        json!({}),
        &[
            (
                "wall",
                json!({"Transform": {}, "DrawDistance": {"to": 20, "fade": 4},
                "MeshRenderer": {"mesh": {"shape": "cube", "size": [4, 4, 0.1]}, "material": flat([0.8, 0.0, 0.0])}}),
            ),
            (
                "poster",
                json!({"Transform": {"translation": [0, 0, 0.05], "rotation": [90, 0, 0]},
                "Decal": {"size": [3, 3], "depth": 0.5, "material": flat([0.0, 0.8, 0.0])}}),
            ),
        ],
    );
    for (z, there) in [(15.0, 1.0), (17.0, 0.75), (19.0, 0.25), (21.0, 0.0)] {
        let (red, green) = shares(&r.capture(&gpu, &w, &from(z), W, H).unwrap());
        assert!((green - there).abs() < 0.03 && red < 0.01, "at {z} m {green}, and {red} of the wall");
    }
}
