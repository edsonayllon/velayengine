//! Screen-space UI: text, panels and images drawn over the frame, in captures, at any size.

mod common;

use common::*;
use serde_json::json;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

fn world(ops: serde_json::Value) -> World {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

/// A dim warm stage with a title card, a subtitle box with a child line, a prompt and an image.
fn ui_scene(card_opacity: f32) -> World {
    world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {
            "sky_zenith": [0.05, 0.06, 0.09], "sky_horizon": [0.4, 0.26, 0.12], "ground": [0.04, 0.03, 0.025],
            "ambient_intensity": 0.5}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0, "color": [1.0, 0.8, 0.55]}, "Transform": {"rotation": [-30, -40, 0]}}},
        {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [30, 30]}, "material": {"base_color": [0.3, 0.2, 0.12, 1]}}}},
        {"op": "spawn", "name": "urn", "components": {"Transform": {"translation": [0, 0.7, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.7}, "material": {"base_color": [0.85, 0.62, 0.25, 1], "metallic": 1.0, "roughness": 0.3}}}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0, 1.5, 4.0], "rotation": [-12, 0, 0]}, "Camera": {"fov_y_deg": 45}}},
        {"op": "spawn", "name": "title", "components": {"UiText": {
            "text": "The Harbour", "font": "serif", "font_size": 64, "color": [0.96, 0.84, 0.55, 1],
            "anchor": "top", "offset": [0, 60], "opacity": card_opacity, "shadow": 0.8}}},
        {"op": "spawn", "name": "date", "components": {"UiText": {
            "text": "Spring, Day 3", "font": "sans", "font_size": 18, "color": [0.9, 0.86, 0.78, 0.85],
            "anchor": "top_left", "offset": [24, 20], "align": "left"}}},
        {"op": "spawn", "name": "box", "components": {"UiPanel": {
            "anchor": "bottom", "offset": [0, -32], "size": [760, 110], "color": [0.06, 0.04, 0.03, 0.72],
            "corner_radius": 14, "border_width": 1.5, "border_color": [0.8, 0.62, 0.3, 0.9]}}},
        {"op": "spawn", "name": "line", "components": {"Parent": {"entity": "box"}, "UiText": {
            "text": "The lanterns were lit one by one along the harbour wall, and the boats came home before dark.",
            "font": "serif", "font_size": 26, "max_width": 680, "color": [0.97, 0.93, 0.85, 1]}}},
        {"op": "spawn", "name": "prompt", "components": {"UiText": {
            "text": "Press E to light", "font": "sans", "font_size": 20, "anchor": "bottom_right", "offset": [-28, -160],
            "align": "right", "color": [1, 1, 1, 0.9], "shadow": 1.0}}},
        {"op": "spawn", "name": "badge", "components": {"UiImage": {
            "texture": "textures/badge.png", "anchor": "top_right", "offset": [-20, 20], "size": [64, 0]}}},
    ]))
}

fn badge(dir: &std::path::Path) {
    std::fs::create_dir_all(dir.join("textures")).unwrap();
    let img = image::RgbaImage::from_fn(64, 64, |x, y| {
        let d = ((x as f32 - 31.5).powi(2) + (y as f32 - 31.5).powi(2)).sqrt();
        if d < 30.0 { image::Rgba([200, 60 + (d * 4.0) as u8, 40, 255]) } else { image::Rgba([0, 0, 0, 0]) }
    });
    img.save(dir.join("textures/badge.png")).unwrap();
}

fn mean_diff(a: &image::RgbaImage, b: &image::RgbaImage) -> f64 {
    a.pixels()
        .zip(b.pixels())
        .map(|(x, y)| (0..3).map(|c| (x.0[c] as f64 - y.0[c] as f64).abs()).sum::<f64>())
        .sum::<f64>()
        / (a.width() * a.height()) as f64
}

#[test]
fn ui_draws_in_captures_and_fades() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("ui_project");
    badge(&dir);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);

    let shown = ui_scene(1.0);
    let view = View::for_world(&shown);
    let img = r.capture(&gpu, &shown, &view, 1280, 720).unwrap();
    img.save(out_dir().join("ui_1280.png")).unwrap();
    // The same layout at another resolution: everything scales with the screen height.
    let small = r.capture(&gpu, &shown, &view, 640, 360).unwrap();
    small.save(out_dir().join("ui_640.png")).unwrap();
    let big = r.capture(&gpu, &shown, &view, 2560, 1440).unwrap();
    big.save(out_dir().join("ui_2560.png")).unwrap();
    eprintln!("wrote {}", out_dir().join("ui_1280.png").display());

    let mut bare = shown.clone();
    for name in ["title", "date", "box", "line", "prompt", "badge"] {
        let e = bare.find(name).unwrap();
        bare.despawn(e);
    }
    let plain = r.capture(&gpu, &bare, &view, 1280, 720).unwrap();
    assert!(mean_diff(&img, &plain) > 2.0, "the UI changed nothing");

    // The title card fades with opacity.
    let faded = r.capture(&gpu, &ui_scene(0.0), &view, 1280, 720).unwrap();
    let d = mean_diff(&img, &faded);
    assert!(d > 0.05 && d < mean_diff(&img, &plain), "fading the title changed {d}");

    // The dialogue box is dark and at the bottom centre; its text is light.
    let px = |x: u32, y: u32| img.get_pixel(x, y).0;
    let box_px = px(640 - 370, 720 - 32 - 55);
    assert!(box_px[0] < 60, "box colour {box_px:?}");
    let lit =
        (440..840).flat_map(|x| (720 - 142..720 - 32).map(move |y| (x, y))).filter(|&(x, y)| px(x, y)[0] > 200).count();
    assert!(lit > 300, "no light text in the dialogue box ({lit} px)");
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
}

/// A menu standing in the world (`UiWorld`): its UI is drawn on a quad facing its +Z, seen only
/// from the front, picked by the ID buffer, and kept off the screen overlay.
#[test]
fn world_space_panels_draw_in_the_scene() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = world(json!([
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-30, -40, 0]}}},
        {"op": "spawn", "name": "menu", "components": {"Transform": {"translation": [0, 0, 0]}, "UiWorld": {"size": [1.6, 0.9], "pixels_per_metre": 400}}},
        {"op": "spawn", "name": "card", "components": {"Parent": {"entity": "menu"}, "UiPanel": {"size": [0, 0], "color": [0.85, 0.12, 0.1, 1], "corner_radius": 40}}},
        {"op": "spawn", "name": "label", "components": {"Parent": {"entity": "menu"}, "UiText": {"text": "Play", "font_size": 160, "color": [1, 1, 1, 1]}}}
    ]));
    let front = View::look_at(glam::Vec3::new(0.0, 0.0, 2.5), glam::Vec3::ZERO, 45.0);
    let (img, ids) = r.capture_with_ids(&gpu, &w, &front, 320, 180, None).unwrap();
    img.save(out_dir().join("world_panel.png")).unwrap();
    let menu = w.resolve(&velay_core::EntityRef::Name("menu".into())).unwrap();
    // Left of the label: the red card, on the quad (not a full-screen overlay).
    let card = img.get_pixel(110, 70).0;
    assert!(card[0] > 150 && card[1] < 90, "red card on the quad: {card:?}");
    let corner = img.get_pixel(4, 4).0;
    assert!(!(corner[0] > 150 && corner[1] < 90), "the panel's UI isn't drawn over the whole screen: {corner:?}");
    // The label's white text sits in the middle.
    let mut white = 0;
    for x in 130..190 {
        for y in 75..105 {
            let p = img.get_pixel(x, y).0;
            if p[0] > 220 && p[1] > 220 && p[2] > 220 {
                white += 1;
            }
        }
    }
    assert!(white > 20, "the label is drawn on the panel ({white} white pixels)");
    assert_eq!(ids.id_at(160, 90), Some(menu), "the panel picks");
    // From behind there's nothing to see.
    let back = View::look_at(glam::Vec3::new(0.0, 0.0, -2.5), glam::Vec3::ZERO, 45.0);
    let (_, ids) = r.capture_with_ids(&gpu, &w, &back, 320, 180, None).unwrap();
    assert_eq!(ids.id_at(160, 90), None, "a panel faces one way");
}

/// Mixed reality: `Environment.passthrough` leaves the background transparent so a headset's
/// camera view shows behind the game; meshes stay opaque. The default stays opaque everywhere.
#[test]
fn passthrough_leaves_the_room_visible() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let scene = |pass: bool| {
        world(json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {"passthrough": pass, "painterly": 0.6}}},
            {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-30, -40, 0]}}},
            {"op": "spawn", "name": "cube", "components": {"Transform": {}, "MeshRenderer": {}}}
        ]))
    };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 3.0), glam::Vec3::ZERO, 45.0);
    let img = r.capture(&gpu, &scene(true), &view, 160, 90).unwrap();
    assert_eq!(img.get_pixel(4, 4).0[3], 0, "the room shows where nothing is drawn");
    assert_eq!(img.get_pixel(80, 45).0[3], 255, "the cube is solid");
    let img = r.capture(&gpu, &scene(false), &view, 160, 90).unwrap();
    assert_eq!(img.get_pixel(4, 4).0[3], 255, "by default the sky fills the frame");
}

/// `UiPanel.wash` paints a watercolor wash on the GPU: the body varies, pigment pools at the
/// edge; with no wash the fill stays flat.
#[test]
fn panels_can_be_washed_like_watercolor() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let shot = |r: &mut Renderer, wash: f32| {
        let w = world(json!([
            {"op": "spawn", "name": "card", "components": {"UiPanel": {"anchor": "center", "size": [400, 400],
                "color": [0.95, 0.55, 0.5, 1], "wash": wash}}}
        ]));
        r.capture(&gpu, &w, &View::look_at(glam::Vec3::new(0.0, 0.0, 5.0), glam::Vec3::ZERO, 45.0), 720, 720).unwrap()
    };
    let lum = |img: &image::RgbaImage, x: u32, y: u32| {
        let p = img.get_pixel(x, y).0;
        p[0] as f32 * 0.3 + p[1] as f32 * 0.59 + p[2] as f32 * 0.11
    };
    let stats = |img: &image::RgbaImage| {
        let (mut centre, mut edge, mut n) = (0.0, 0.0, 0.0);
        let mut values = Vec::new();
        for k in 0..40 {
            let t = k as f32 / 40.0;
            let x = (200.0 + t * 320.0) as u32;
            centre += lum(img, x, 360);
            edge += lum(img, x, 168);
            n += 1.0;
            for y in (240..480).step_by(24) {
                values.push(lum(img, x, y));
            }
        }
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32;
        (centre / n, edge / n, var)
    };
    let flat = shot(&mut r, 0.0);
    let washed = shot(&mut r, 1.0);
    washed.save(out_dir().join("wash.png")).unwrap();
    let (_, _, flat_var) = stats(&flat);
    let (centre, edge, var) = stats(&washed);
    assert!(flat_var < 0.5, "a flat panel is even: {flat_var}");
    assert!(var > 4.0, "a washed panel breathes: {var}");
    assert!(edge < centre - 3.0, "pigment pools at the edge: edge {edge} vs centre {centre}");
}

/// A panel drawn as an orb: bright at its core, tinted in its body, and gone before the panel's
/// edge, so no square ever shows. The same time gives the same picture; another time moves it.
#[test]
fn an_orb_panel_is_rings_of_light_with_no_square_edge() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let orb = |time: f32, turn: f32| {
        world(json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.02, 0.02, 0.03], "sky_horizon": [0.02, 0.02, 0.03], "ground": [0.02, 0.02, 0.03]}}},
            {"op": "spawn", "name": "orb", "components": {"UiPanel": {"size": [400, 400], "color": [0.3, 0.6, 1.0, 1.0], "border_color": [0.7, 0.85, 1.0, 1.0], "orb": 0.8, "orb_time": time, "orb_turn": turn}}}
        ]))
    };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 5.0), glam::Vec3::ZERO, 45.0);
    let shot = |r: &mut Renderer, time: f32, turn: f32| r.capture(&gpu, &orb(time, turn), &view, 640, 360).unwrap();
    let a = shot(&mut r, 1.0, 0.0);
    a.save(out_dir().join("orb.png")).unwrap();
    let lum = |p: [u8; 4]| p[0] as u32 + p[1] as u32 + p[2] as u32;
    // Nothing glows in the middle: only the faint halo, in the orb's own hue (more blue than
    // red), and the brightest light along a line out from the centre is on a ring.
    let middle = a.get_pixel(320, 180).0;
    assert!(middle[2] > middle[0] + 10 && lum(middle) < 300, "a dim, tinted middle: {middle:?}");
    let (peak_at, peak) = (0..100).map(|dx| (dx, lum(a.get_pixel(320 + dx, 180).0))).max_by_key(|&(_, l)| l).unwrap();
    assert!(peak > lum(middle) + 150 && peak_at > 25, "the light is on the rings: {peak} at {peak_at}px");
    // The panel's corner and edge midpoint are as dark as the empty frame.
    let empty = lum(a.get_pixel(5, 5).0);
    for (x, y) in [(124, 4), (516, 356), (122, 180), (320, 2)] {
        assert!(lum(a.get_pixel(x, y).0) <= empty + 12, "light at the panel's edge ({x}, {y})");
    }
    assert_eq!(a.as_raw(), shot(&mut r, 1.0, 0.0).as_raw(), "the same time draws the same frame");
    assert_ne!(a.as_raw(), shot(&mut r, 2.5, 0.0).as_raw(), "time moves it");
    let turned = shot(&mut r, 1.0, 1.2);
    turned.save(out_dir().join("orb-turned.png")).unwrap();
    assert_ne!(a.as_raw(), turned.as_raw(), "turning moves the rings in 3D");
}

/// `corner_radii`: each corner rounds on its own (a tag's round end, square corners elsewhere).
#[test]
fn a_panel_rounds_each_corner_on_its_own() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.0, 0.0, 0.0], "sky_horizon": [0.0, 0.0, 0.0], "ground": [0.0, 0.0, 0.0]}}},
        {"op": "spawn", "name": "tag", "components": {"UiPanel": {"size": [400, 400], "color": [1.0, 1.0, 1.0, 1.0], "corner_radius": 30, "corner_radii": [120, 0, 40, 0]}}}
    ]));
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 5.0), glam::Vec3::ZERO, 45.0);
    let a = r.capture(&gpu, &w, &view, 640, 360).unwrap();
    a.save(out_dir().join("corner_radii.png")).unwrap();
    // The panel spans 220..420 x 80..280 pixels (half a pixel per UI unit).
    let lit = |x, y| a.get_pixel(x, y).0[0] > 200;
    assert!(!lit(224, 84), "the top left corner is cut by its 60 px radius");
    assert!(lit(417, 83), "the top right corner is square");
    assert!(lit(223, 277), "the bottom left corner is square");
    assert!(!lit(418, 278), "the bottom right corner is rounded");
    assert!(lit(320, 180), "filled in the middle");
}
