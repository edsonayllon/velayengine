//! Sprites under an orthographic camera: a world unit is a pixel, texels land square and in the
//! file's exact colours, and layers, pivots, flips and turns place them as documented.

mod common;

use common::*;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const YELLOW: [u8; 4] = [255, 255, 0, 255];
const MAGENTA: [u8; 4] = [255, 0, 255, 255];

/// A project folder with `sheet.png`: two 16x16 frames side by side. The first is four 8x8
/// squares (red and green above blue and yellow); the second is magenta with a clear left half.
fn project(name: &str) -> std::path::PathBuf {
    let dir = out_dir().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let img = image::RgbaImage::from_fn(32, 16, |x, y| {
        image::Rgba(match (x, y) {
            (0..8, 0..8) => RED,
            (8..16, 0..8) => GREEN,
            (0..8, _) => BLUE,
            (8..16, _) => YELLOW,
            (16..24, _) => [0, 0, 0, 0],
            _ => MAGENTA,
        })
    });
    img.save(dir.join("sheet.png")).unwrap();
    dir
}

/// A world seen by an orthographic camera at the origin, 720 units tall: on a 1280x720 capture
/// world `[x, y]` is pixel `[640 + x, 360 - y]`.
fn world(spawns: Vec<Value>) -> World {
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0.0}}}),
        json!({"op": "spawn", "name": "camera", "components": {
            "Transform": {"translation": [0, 0, 100]}, "Camera": {"ortho_height": 720, "near": 1, "far": 500}}}),
    ];
    ops.extend(spawns);
    let ops: Vec<Op> = serde_json::from_value(Value::Array(ops)).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn sprite(name: &str, transform: Value, sprite: Value) -> Value {
    json!({"op": "spawn", "name": name, "components": {"Transform": transform, "Sprite": sprite}})
}

fn shot(r: &mut Renderer, gpu: &velay_render::Gpu, w: &World, name: &str) -> image::RgbaImage {
    let img = r.capture(gpu, w, &View::for_world(w), 1280, 720).unwrap();
    img.save(out_dir().join(name)).unwrap();
    img
}

fn at(img: &image::RgbaImage, x: u32, y: u32) -> [u8; 4] {
    img.get_pixel(x, y).0
}

#[test]
fn a_sprite_lands_texel_for_pixel_in_the_files_colours() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(project("sprites_exact"));
    // The first frame, four times its size: 64 pixels square about the screen's middle.
    let w = world(vec![sprite(
        "hero",
        json!({"scale": [4, 4, 1]}),
        json!({"texture": "sheet.png", "rect": [0, 0, 16, 16]}),
    )]);
    let img = shot(&mut r, &gpu, &w, "sprites_exact.png");
    let sky = at(&img, 10, 10);
    // Each square's far corner and the corner where the four meet: exact, and not blended
    // with its neighbours (enlarged texels stay square).
    for (x, y, c) in [
        (608, 328, RED),
        (639, 359, RED),
        (640, 359, GREEN),
        (671, 328, GREEN),
        (639, 360, BLUE),
        (608, 391, BLUE),
        (640, 360, YELLOW),
        (671, 391, YELLOW),
    ] {
        assert_eq!(at(&img, x, y), c, "pixel ({x}, {y})");
    }
    // One pixel outside each edge is untouched, and the next frame of the sheet never shows.
    for (x, y) in [(607, 360), (672, 360), (640, 327), (640, 392)] {
        assert_eq!(at(&img, x, y), sky, "pixel ({x}, {y})");
    }
    assert!(!img.pixels().any(|p| p.0 == MAGENTA));
}

#[test]
fn flips_pivots_turns_and_clear_texels_place_the_picture() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(project("sprites_placed"));
    let frame = |extra: Value| {
        let mut s = json!({"texture": "sheet.png", "rect": [0, 0, 16, 16], "size": [64, 64]});
        s.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        s
    };
    let w = world(vec![
        // Mirrored left to right, 200 to the left: green is now top-left.
        sprite("flipped", json!({"translation": [-200, 0, 0]}), frame(json!({"flip": [true, false]}))),
        // Turned a quarter anticlockwise about its middle: red (top-left) goes to bottom-left.
        sprite("turned", json!({"translation": [0, 0, 0], "rotation": [0, 0, 90]}), frame(json!({}))),
        // Pivot at its bottom-left corner, 200 to the right: it sits up and right of its place.
        sprite("cornered", json!({"translation": [200, 0, 0]}), frame(json!({"pivot": [0, 0]}))),
        // A negative x scale mirrors it too.
        sprite("mirrored", json!({"translation": [-200, 200, 0], "scale": [-1, 1, 1]}), frame(json!({}))),
        // The second frame: its clear half shows what is behind it.
        sprite(
            "holed",
            json!({"translation": [0, -200, 0]}),
            json!({"texture": "sheet.png", "rect": [16, 0, 16, 16], "size": [64, 64]}),
        ),
        // A tint multiplies the picture: red through a half-bright tint.
        sprite("dimmed", json!({"translation": [200, -200, 0]}), frame(json!({"tint": [0.5, 0.5, 0.5, 1]}))),
    ]);
    let img = shot(&mut r, &gpu, &w, "sprites_placed.png");
    let sky = at(&img, 10, 10);
    assert_eq!(at(&img, 440 - 16, 360 - 16), GREEN, "flipped: top-left");
    assert_eq!(at(&img, 440 + 16, 360 + 16), BLUE, "flipped: bottom-right");
    assert_eq!(at(&img, 640 - 16, 360 + 16), RED, "turned: bottom-left");
    assert_eq!(at(&img, 640 - 16, 360 - 16), GREEN, "turned: top-left");
    assert_eq!(at(&img, 840 + 16, 360 - 16), BLUE, "cornered: its bottom-left square is above and right");
    assert_eq!(at(&img, 840 + 16, 360 - 48), RED, "cornered: red above it");
    assert_eq!(at(&img, 840 - 16, 360 + 16), sky, "cornered: nothing below or left of its place");
    assert_eq!(at(&img, 440 - 16, 160 - 16), GREEN, "mirrored by scale: top-left");
    assert_eq!(at(&img, 640 - 16, 560), sky, "holed: the clear half");
    assert_eq!(at(&img, 640 + 16, 560), MAGENTA, "holed: the painted half");
    let dim = at(&img, 840 - 16, 560 - 16);
    assert!((126..=129).contains(&dim[0]) && dim[1] == 0 && dim[2] == 0, "dimmed red: {dim:?}");
}

#[test]
fn layers_then_depth_decide_what_is_on_top_under_the_screen_ui() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let block = |name: &str, x: f32, z: f32, layer: i32, tint: [f32; 4]| {
        sprite(name, json!({"translation": [x, 0, z]}), json!({"size": [100, 100], "tint": tint, "layer": layer}))
    };
    let (red, green, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
    let w = world(vec![
        // A lit cube behind everything: sprites draw over the 3D scene.
        json!({"op": "spawn", "name": "cube", "components": {
            "Transform": {"translation": [0, 0, -50]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [600, 300, 10]}, "material": {"base_color": [1, 1, 1, 1], "unlit": true}}}}),
        // Left pair: the higher layer wins though it is farther away.
        block("far_top", -200.0, -20.0, 5, red),
        block("near_under", -200.0, 20.0, 0, green),
        // Middle pair, one layer: the nearer one wins.
        block("far", 0.0, -20.0, 1, red),
        block("near", 0.0, 20.0, 1, blue),
        // Right: a sprite under a UI panel.
        block("under_ui", 200.0, 0.0, 9, red),
        json!({"op": "spawn", "name": "hud", "components": {"UiPanel": {
            "anchor": "center", "offset": [200, 0], "size": [40, 40], "color": [0, 1, 0, 1]}}}),
    ]);
    let img = shot(&mut r, &gpu, &w, "sprites_layers.png");
    assert_eq!(at(&img, 440, 360), RED, "the higher layer is on top");
    assert_eq!(at(&img, 640, 360), BLUE, "within a layer the nearer sprite is on top");
    assert_eq!(at(&img, 840, 360), GREEN, "screen UI is over sprites");
    assert_eq!(at(&img, 840 + 40, 360), RED, "and the sprite shows around it");
    // The cube is drawn through the same orthographic camera: 600 by 300 pixels of it.
    let lit = at(&img, 640, 360 - 120);
    assert!(lit[0] > 200 && lit[1] > 200 && lit[2] > 200, "the cube above the sprites: {lit:?}");
    assert_ne!(at(&img, 640, 360 - 160), lit, "and it ends 150 pixels above the middle");
    assert_ne!(at(&img, 640 - 310, 360 - 120), lit, "and 300 pixels to the side");
}

/// Two thousand sprites in a frame: how long a capture takes, for the record.
#[test]
fn two_thousand_sprites_draw_in_one_frame() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(project("sprites_many"));
    let spawns = (0..2000)
        .map(|i| {
            let (x, y) = ((i % 50) as f32 * 24.0 - 588.0, (i / 50) as f32 * 16.0 - 312.0);
            sprite(
                &format!("tile{i}"),
                json!({"translation": [x, y, 0]}),
                json!({"texture": "sheet.png", "rect": [0, 0, 16, 16], "layer": i % 3}),
            )
        })
        .collect();
    let w = world(spawns);
    let view = View::for_world(&w);
    r.capture(&gpu, &w, &view, 1280, 720).unwrap();
    let t0 = std::time::Instant::now();
    let frames = 20;
    let mut img = None;
    for _ in 0..frames {
        img = Some(r.capture(&gpu, &w, &view, 1280, 720).unwrap());
    }
    eprintln!("2000 sprites: {:.2} ms per 1280x720 capture", t0.elapsed().as_secs_f64() * 1000.0 / frames as f64);
    let img = img.unwrap();
    img.save(out_dir().join("sprites_many.png")).unwrap();
    // The first tile's red square, and the last one's.
    assert_eq!(at(&img, 640 - 588 - 4, 360 + 312 - 4), RED);
    assert_eq!(at(&img, 640 - 588 + 49 * 24 - 4, 360 + 312 - 39 * 16 - 4), RED);
}

fn to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn to_srgb(l: f32) -> f32 {
    (if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }) * 255.0
}

/// Art with soft edges, as most sprite packs have: at a unit per texel every pixel is the file's
/// texel laid over what was behind it (blended in linear light, as the screen UI is).
#[test]
fn soft_edges_blend_over_what_is_behind() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let dir = out_dir().join("sprites_soft");
    std::fs::create_dir_all(&dir).unwrap();
    // A shaded disc whose edge fades out over six texels.
    let art = image::RgbaImage::from_fn(64, 64, |x, y| {
        let d = ((x as f32 - 31.5).powi(2) + (y as f32 - 31.5).powi(2)).sqrt();
        let a = ((30.0 - d) / 6.0).clamp(0.0, 1.0);
        image::Rgba([230, 120 + x as u8, 40 + 2 * y as u8, (a * 255.0 + 0.5) as u8])
    });
    art.save(dir.join("orb.png")).unwrap();
    r.set_asset_root(dir);
    let mut w = world(vec![sprite("orb", json!({}), json!({"texture": "orb.png"}))]);
    let with = shot(&mut r, &gpu, &w, "sprites_soft.png");
    let orb = w.find("orb").unwrap();
    w.set_json(orb, "Sprite", json!({"texture": "orb.png", "visible": false})).unwrap();
    let behind = r.capture(&gpu, &w, &View::for_world(&w), 1280, 720).unwrap();
    let mut worst = 0.0f32;
    for (x, y, texel) in art.enumerate_pixels() {
        let (px, py) = (640 - 32 + x, 360 - 32 + y);
        let (got, back, a) = (at(&with, px, py), at(&behind, px, py), texel[3] as f32 / 255.0);
        for c in 0..3 {
            let want = to_srgb(to_linear(texel[c]) * a + to_linear(back[c]) * (1.0 - a));
            worst = worst.max((got[c] as f32 - want).abs());
        }
    }
    assert!(worst <= 2.0, "a pixel is {worst} levels from the file's texel over the background");
}

/// A picture shown smaller than it was drawn keeps its colour to the edge: clear texels around
/// it (black in the file, as exporters write them) don't darken its rim.
#[test]
fn a_shrunk_sprite_has_no_dark_rim() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let dir = out_dir().join("sprites_shrunk");
    std::fs::create_dir_all(&dir).unwrap();
    let art = image::RgbaImage::from_fn(64, 64, |x, y| {
        let inside = (x as f32 - 31.5).powi(2) + (y as f32 - 31.5).powi(2) < 24.0 * 24.0;
        image::Rgba(if inside { [255, 255, 255, 255] } else { [0, 0, 0, 0] })
    });
    art.save(dir.join("disc.png")).unwrap();
    r.set_asset_root(dir);
    // White on white at a quarter, a third and three quarters of its size: any rim would show.
    let mut spawns = vec![sprite("paper", json!({}), json!({"size": [400, 200], "tint": [1, 1, 1, 1]}))];
    for (i, size) in [16.0, 21.0, 48.0].into_iter().enumerate() {
        let x = -120.0 + 120.0 * i as f32;
        spawns.push(sprite(
            &format!("disc{i}"),
            json!({"translation": [x, 0.3, 0]}),
            json!({"texture": "disc.png", "size": [size, size], "layer": 1}),
        ));
    }
    let img = shot(&mut r, &gpu, &world(spawns), "sprites_shrunk.png");
    let darkest = (640 - 190..640 + 190)
        .flat_map(|x| (360 - 90..360 + 90).map(move |y| (x, y)))
        .map(|(x, y)| *at(&img, x, y)[..3].iter().min().unwrap())
        .min()
        .unwrap();
    assert!(darkest >= 250, "white on white went as dark as {darkest}");
}

/// A 2D world with no camera yet is still shown as one: head on, a unit per pixel at 720p.
#[test]
fn sprites_without_a_camera_are_seen_head_on() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let ops: Vec<Op> = serde_json::from_value(json!([sprite(
        "block",
        json!({"translation": [100, 50, 0]}),
        json!({"size": [40, 20], "tint": [1, 0, 0, 1]})
    )]))
    .unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    let img = shot(&mut r, &gpu, &w, "sprites_no_camera.png");
    assert_eq!(at(&img, 740, 310), RED);
    assert_eq!(at(&img, 740 - 19, 310 + 9), RED);
    assert_ne!(at(&img, 740 - 21, 310), RED);
    assert_ne!(at(&img, 740, 310 + 11), RED);
}
