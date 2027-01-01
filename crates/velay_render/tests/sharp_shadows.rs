//! The sun's shadows as sharp as the picture (`Environment::sharp_shadows`): the edge of one near the eye is as thin as
//! the pixels, one far off is there at all, and what stands still is drawn once.

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View, wgpu};

const W: u32 = 640;
const H: u32 = 360;

/// A plain with a fence by the eye and a tower 450 m off, the sun from the left.
fn plain(env: Value) -> World {
    let solid = |size: [f32; 3], at: [f32; 3]| {
        json!({"Transform": {"translation": at}, "MeshRenderer": {
            "mesh": {"shape": "cube", "size": size}, "material": {"base_color": [0.6, 0.6, 0.6, 1]}}})
    };
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": env}}),
        json!({"op": "spawn", "name": "sun", "components": {
            "Light": {"intensity": 3.0}, "Transform": {"rotation": [-35, -70, 0]}}}),
        json!({"op": "spawn", "name": "ground", "components": solid([2000.0, 1.0, 2000.0], [0.0, -0.5, 0.0])}),
        json!({"op": "spawn", "name": "tower", "components": solid([12.0, 60.0, 12.0], [-60.0, 30.0, -450.0])}),
        json!({"op": "spawn", "name": "ball", "components": {
            "Transform": {"translation": [0.8, 0.4, -3.0]},
            "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.25}}}}),
    ];
    for k in 0..6 {
        let at = [-1.6, 0.5, -1.5 - k as f32 * 0.25];
        ops.push(json!({"op": "spawn", "name": format!("post {k}"), "components": solid([0.03, 1.0, 0.03], at)}));
    }
    let mut w = World::new();
    apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(json!(ops)).unwrap()).unwrap();
    w
}

fn eye() -> View {
    View::look_at(Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 0.0, -4.0), 60.0)
}

fn light(img: &RgbaImage, x: u32, y: u32) -> u8 {
    img.get_pixel(x, y).0[0]
}

/// The mean difference between two pictures.
fn apart(a: &RgbaImage, b: &RgbaImage) -> f32 {
    a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| a.abs_diff(*b) as f32).sum::<f32>() / a.as_raw().len() as f32
}

#[test]
fn shadows_are_as_sharp_as_the_picture() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut shot = |env: Value, view: &View, name: &str| {
        let img = r.capture(&gpu, &plain(env), view, W, H).unwrap();
        img.save(out_dir().join(format!("sharp_shadows_{name}.png"))).unwrap();
        assert_eq!(r.stats.shadow_squares_waiting, 0, "a capture waits for none");
        img
    };
    let far = View::look_at(Vec3::new(0.0, 30.0, 0.0), Vec3::new(0.0, 0.0, -450.0), 30.0);
    let shots = |shot: &mut dyn FnMut(Value, &View, &str) -> RgbaImage, view: &View, name: &str| {
        [("maps", json!({})), ("squares", json!({"sharp_shadows": true}))]
            .map(|(how, env)| shot(env, view, &format!("{name}_{how}")))
    };
    // Down through the shadows of the six posts, which are 3 cm wide: as dark as the ball's, or washed out.
    let dark = |img: &RgbaImage| {
        let whole = light(img, 430, 206);
        let in_it = |y: u32| light(img, 200, y) < whole + 20;
        (200..320).filter(|y| in_it(*y) && !in_it(y - 1)).count()
    };
    let near = shots(&mut shot, &eye(), "near");
    assert_eq!(near.each_ref().map(dark), [0, 6]);
    // The tower is past the usual maps.
    let darkest = |img: &RgbaImage| (170..190).map(|y| light(img, 290, y)).min().unwrap();
    let [maps, squares] = shots(&mut shot, &far, "far").map(|i| darkest(&i));
    assert!(maps > squares + 40, "{maps} {squares}");
}

/// A sun with a width softens them by how far off what casts is, as the usual maps do, and one sample a pixel
/// or a world with more in it than there is room for changes nothing but how fine they are.
#[test]
fn a_wide_sun_and_other_pictures_take_them_too() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut shot = |env: Value, wide: f32, name: &str| {
        let mut w = plain(env);
        let ops = json!([{"op": "patch", "entity": "sun", "component": "Light", "value": {"width_deg": wide}}]);
        apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(ops).unwrap()).unwrap();
        let img = r.capture(&gpu, &w, &eye(), W, H).unwrap();
        img.save(out_dir().join(format!("sharp_shadows_{name}.png"))).unwrap();
        img
    };
    let (hard, soft) =
        (shot(json!({"sharp_shadows": true}), 0.0, "hard"), shot(json!({"sharp_shadows": true}), 4.0, "wide"));
    let maps = shot(json!({}), 4.0, "wide_maps");
    // By its foot a post's shadow is the same; at its end it is all but gone.
    let least = |img: &RgbaImage, x: u32| (185..330).map(|y| light(img, x, y)).min().unwrap() as i32;
    eprintln!("hard {} {}, soft {} {}", least(&hard, 90), least(&hard, 280), least(&soft, 90), least(&soft, 280));
    assert!(least(&soft, 280) > least(&hard, 280) + 20);
    assert!(apart(&soft, &maps) < 1.5, "{}", apart(&soft, &maps));
    let one = shot(json!({"sharp_shadows": true, "edge_samples": 1}), 0.0, "one_sample");
    assert!(apart(&one, &hard) < 1.0, "{}", apart(&one, &hard));
}

#[test]
fn what_stands_still_is_drawn_once() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let screen = Screen::new(&gpu, W, H);
    let mut w = plain(json!({"sharp_shadows": true}));
    let view = eye();
    // Draws frames until one is the last one's again, and counts the squares they drew.
    let rest = |w: &World, r: &mut Renderer| {
        let mut drawn = 0;
        for _ in 0..200 {
            screen.draw(r, &gpu, w, &view);
            drawn += r.stats.shadow_squares;
            let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            if r.stats.scene_unchanged {
                return (drawn, screen.read(&gpu));
            }
        }
        panic!("it never comes to rest: {:?}", r.stats);
    };
    let (all, before) = rest(&w, &mut r);
    let (none, again) = rest(&w, &mut r);
    assert!(all > 50 && none == 0 && before == again, "{all} {none}");
    let whole = r.capture(&gpu, &w, &view, W, H).unwrap();
    assert!(apart(&before, &whole) < 0.05, "a capture is the same: {}", apart(&before, &whole));

    // One thing moves: what it casts into is drawn again, and nothing else.
    let moved = json!([{"op": "patch", "entity": "ball", "component": "Transform", "value": {"translation": [0.8, 0.9, -3.2]}}]);
    apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(moved).unwrap()).unwrap();
    let (few, after) = rest(&w, &mut r);
    let fresh = Renderer::new(&gpu).capture(&gpu, &w, &view, W, H).unwrap();
    eprintln!("{all} squares, then {few}");
    assert!(few > 0 && few * 2 < all, "{few} of {all}");
    assert!(apart(&after, &fresh) < 0.05, "{}", apart(&after, &fresh));

    // The sun moves: the usual maps serve that frame, and the squares are drawn once it holds still.
    let turned =
        json!([{"op": "patch", "entity": "sun", "component": "Transform", "value": {"rotation": [-50, -40, 0]}}]);
    apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(turned).unwrap()).unwrap();
    screen.draw(&mut r, &gpu, &w, &view);
    assert_eq!(r.stats.shadow_squares, 0);
    let first = screen.read(&gpu);
    let (new, then) = rest(&w, &mut r);
    let fresh = Renderer::new(&gpu).capture(&gpu, &w, &view, W, H).unwrap();
    assert!(new > 50 && apart(&then, &fresh) < 0.05, "{new}, {}", apart(&then, &fresh));
    assert!(apart(&first, &fresh) < 1.5, "its shadows fall the same way at once: {}", apart(&first, &fresh));
}

/// What is moved by its joints casts too, and a round thing seen from close by has no shadow on its lit side.
#[test]
fn a_figure_casts_and_a_lit_side_is_clean() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("sharp_shadows_project");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mira.glb"), skinned_column_glb(0.0, [0.6, 0.6, 0.6, 1.0])).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let mut shot = |sharp: bool, at: f32, view: &View, name: &str| {
        let mut w = plain(json!({"sharp_shadows": sharp}));
        let ops = json!([{"op": "spawn", "name": "mira", "components": {
            "Transform": {"translation": [0.0, 0.0, at]}, "MeshRenderer": {"mesh": {"asset": "mira.glb"}}}}]);
        apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(ops).unwrap()).unwrap();
        let img = r.capture(&gpu, &w, view, W, H).unwrap();
        img.save(out_dir().join(format!("sharp_shadows_{name}.png"))).unwrap();
        img
    };
    let (maps, squares) = (shot(false, -3.0, &eye(), "figure_maps"), shot(true, -3.0, &eye(), "figure"));
    assert!(apart(&maps, &squares) < 1.0, "{}", apart(&maps, &squares));
    let close = View::look_at(Vec3::new(0.2, 0.6, -2.7), Vec3::new(0.8, 0.4, -3.0), 50.0);
    let (maps, squares) = (shot(false, -8.0, &close, "close_maps"), shot(true, -8.0, &close, "close"));
    assert!(apart(&maps, &squares) < 1.0, "{}", apart(&maps, &squares));
}
