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

/// A shadow catcher darkens what shows through the world too: where nothing else drew (the
/// room in passthrough, a UI backdrop), the shadow is black at the catcher's strength, so laying
/// the frame over what is behind it darkens that. The rest of the catcher stays clear.
#[test]
fn a_shadow_catcher_darkens_what_shows_through() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"passthrough": true}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-60, 0, 0]}}},
        {"op": "spawn", "name": "cube", "components": {"Transform": {"translation": [0, 0.5, 0]}, "MeshRenderer": {}}},
        {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [10, 10]}, "material": {"shadow_catcher": 0.5}}}}
    ]));
    // Seen from the side the shadow falls on.
    let view = View::look_at(glam::Vec3::new(0.0, 5.0, -4.0), glam::Vec3::new(0.0, 0.0, -0.5), 45.0);
    let img = r.capture(&gpu, &w, &view, 160, 90).unwrap();
    assert_eq!(img.get_pixel(4, 4).0[3], 0, "the catcher itself is clear");
    let shadow = img.pixels().filter(|p| (90..=165).contains(&p.0[3]) && p.0[..3].iter().all(|&c| c < 8)).count();
    assert!(shadow > 60, "the cube's shadow is half-opaque black on the catcher: {shadow} pixels");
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

/// A liquid panel shows what is under it, softened and bent, both the frame and the UI drawn
/// before it, and leaves every pixel outside it exactly as it was. It moves only when its flow does.
#[test]
fn a_liquid_panel_bends_what_is_behind_it_and_touches_nothing_else() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 5.0), glam::Vec3::ZERO, 45.0);
    // A red half and a blue half meet down the middle, under a clear drop 200x100 at the centre.
    let mut shot = |liquid: serde_json::Value| {
        let mut ops = json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {"ambient_intensity": 0.5}}},
            {"op": "spawn", "name": "ball", "components": {"MeshRenderer": {"mesh": {"shape": "sphere", "radius": 2.0}}}},
            {"op": "spawn", "name": "red", "components": {"UiPanel": {"anchor": "center", "offset": [-150, 0], "size": [300, 300], "color": [0.9, 0.1, 0.1, 1.0], "z": 1}}},
            {"op": "spawn", "name": "blue", "components": {"UiPanel": {"anchor": "center", "offset": [150, 0], "size": [300, 300], "color": [0.1, 0.1, 0.9, 1.0], "z": 1}}}
        ]);
        if !liquid.is_null() {
            let panel = json!({"op": "spawn", "name": "drop", "components": {"UiPanel": liquid}});
            ops.as_array_mut().unwrap().push(panel);
        }
        r.capture(&gpu, &world(ops), &view, 1280, 720).unwrap()
    };
    let drop = |body: f32, opacity: f32, flow: f32| {
        json!({"anchor": "center", "size": [200, 100], "corner_radius": 50, "color": [0.1, 0.1, 0.1, body],
            "border_color": [0.95, 0.78, 0.4, 1.0], "opacity": opacity, "z": 2,
            "liquid": 1.0, "gild": 1.0, "border_width": 6, "liquid_flow": flow})
    };
    let bare = shot(json!(null));
    let clear = shot(drop(0.02, 1.0, 0.0));
    clear.save(out_dir().join("liquid.png")).unwrap();
    for (x, y, p) in clear.enumerate_pixels() {
        let inside = (538..742).contains(&x) && (308..412).contains(&y);
        assert!(inside || p == bare.get_pixel(x, y), "({x}, {y}) is outside the drop and changed");
    }
    // The hard edge between the halves is soft through the glass, and each side still shows.
    let [red, _, blue, _] = clear.get_pixel(636, 360).0;
    assert!(red > 60 && blue > 60, "the halves run together at the middle: {red}, {blue}");
    let (left, right) = (clear.get_pixel(590, 360).0, clear.get_pixel(690, 360).0);
    assert!(left[0] > left[2] + 60 && right[2] > right[0] + 60, "{left:?} {right:?}");
    // Its edge is gold all the way round, from bronze to champagne, never the grey of the body.
    for (x, y) in [(640, 312), (640, 407), (542, 360), (737, 360)] {
        let [r, g, b, _] = clear.get_pixel(x, y).0;
        assert!(r > 90 && r >= g && g > b, "gold at ({x}, {y}): {r} {g} {b}");
    }
    // A solid body hides what is behind it; a faded one leaves nothing at all.
    let solid = shot(drop(1.0, 1.0, 0.0)).get_pixel(600, 360).0;
    assert!(solid[0] < 50 && solid[2] < 50, "{solid:?}");
    assert_eq!(shot(drop(0.02, 0.0, 0.0)).as_raw(), bare.as_raw());
    // Still until its flow moves.
    assert_eq!(shot(drop(0.02, 1.0, 0.0)).as_raw(), clear.as_raw());
    assert_ne!(shot(drop(0.02, 1.0, 0.6)).as_raw(), clear.as_raw());
}

/// Polished gold is told from yellow by its range: bronze and champagne in one surface, every
/// tone of it warm, the same each time it's drawn. Calmer (`liquid_calm`), it ranges less, so words
/// read on it.
#[test]
fn liquid_metal_runs_from_bronze_to_champagne_and_lies_calmer_under_words() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 5.0), glam::Vec3::ZERO, 45.0);
    let mut shot = |calm: f32| {
        let w = world(
            json!([{"op": "spawn", "name": "gold", "components": {"UiPanel": {"anchor": "center", "size": [240, 80],
            "corner_radius": 40, "liquid": 1.0, "liquid_metal": 1.0, "liquid_calm": calm, "gild": 1.0, "border_width": 1.0, "seed": 26}}}]),
        );
        r.capture(&gpu, &w, &view, 1280, 720).unwrap()
    };
    // The darkest and lightest of its body, as red + green + blue.
    let range = |img: &image::RgbaImage| {
        let (mut lo, mut hi) = (765, 0);
        for (x, y) in (560..720).flat_map(|x| (324..396).map(move |y| (x, y))) {
            let [r, g, b, _] = img.get_pixel(x, y).0.map(i32::from);
            assert!(r >= g && g >= b, "warm at ({x}, {y}): {r} {g} {b}");
            (lo, hi) = (lo.min(r + g + b), hi.max(r + g + b));
        }
        (lo, hi)
    };
    let folded = shot(0.0);
    folded.save(out_dir().join("liquid-metal.png")).unwrap();
    assert_eq!(folded.as_raw(), shot(0.0).as_raw(), "one piece of metal, always the same");
    let (lo, hi) = range(&folded);
    assert!(lo < 330 && hi > 620, "from bronze to champagne: {lo}..{hi}");
    let (calm_lo, calm_hi) = range(&shot(0.5));
    assert!(calm_lo > lo && calm_hi - calm_lo < hi - lo, "calmer: {calm_lo}..{calm_hi} in {lo}..{hi}");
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

/// One panel on black, 720 pixels square (a pixel a UI unit), with these extra fields.
fn painted(r: &mut Renderer, gpu: &velay_render::Gpu, size: [f32; 2], fields: serde_json::Value) -> image::RgbaImage {
    let mut panel = json!({"anchor": "center", "size": size, "color": [0.9, 0.5, 0.4, 1.0]});
    for (k, v) in fields.as_object().unwrap() {
        panel[k] = v.clone();
    }
    let w = world(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.0, 0.0, 0.0], "sky_horizon": [0.0, 0.0, 0.0], "ground": [0.0, 0.0, 0.0]}}},
        {"op": "spawn", "name": "card", "components": {"UiPanel": panel}}
    ]));
    r.capture(gpu, &w, &View::look_at(glam::Vec3::new(0.0, 0.0, 5.0), glam::Vec3::ZERO, 45.0), 720, 720).unwrap()
}

fn red(img: &image::RgbaImage, x: u32, y: u32) -> f32 {
    img.get_pixel(x, y).0[0] as f32
}

/// `UiPanel.bleed` lets the fill run like wet paint: a lobed outline that frays into feathered
/// layers, inside the panel's box, with a tide line when it is also washed. Seeded, never timed.
#[test]
fn a_bled_panel_runs_like_wet_paint_inside_its_box() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let flat = painted(&mut r, &gpu, [400.0, 400.0], json!({}));
    let bled = painted(&mut r, &gpu, [400.0, 400.0], json!({"bleed": 1.0, "seed": 7}));
    bled.save(out_dir().join("bleed.png")).unwrap();
    let full = red(&flat, 360, 360);
    assert!(full > 200.0 && (red(&bled, 360, 360) - full).abs() < 2.0, "the middle is filled as a flat panel's is");
    // The flat panel fills its box (160..560) to the edge; the paint stops short of it all round.
    assert!(red(&flat, 162, 360) > 200.0);
    for k in (160..560).step_by(8) {
        for (x, y) in [(k, 161), (k, 558), (161, k), (558, k)] {
            assert!(red(&bled, x, y) < 8.0, "paint at the box's edge ({x}, {y})");
        }
    }
    // Where the paint starts on each row: not one straight line, and not a regular wave.
    let starts: Vec<f32> =
        (220..500).map(|y| (160..360).find(|&x| red(&bled, x, y) > full * 0.5).unwrap() as f32).collect();
    let mean = starts.iter().sum::<f32>() / starts.len() as f32;
    let spread = (starts.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / starts.len() as f32).sqrt();
    assert!(spread > 3.0, "the outline wanders: it strays {spread} px about its mean");
    assert!(mean > 175.0 && mean < 260.0, "the body sits inset from the box: it starts {mean} px in");
    // It frays in layers: a good many pixels are part covered, in more than two steps.
    let mut steps = std::collections::BTreeSet::new();
    let mut part = 0;
    for p in bled.pixels() {
        let v = p.0[0] as f32 / full;
        if v > 0.08 && v < 0.92 {
            part += 1;
            steps.insert((v * 6.0).round() as i32);
        }
    }
    assert!(part > 4000 && steps.len() >= 4, "a feathered edge: {part} part-covered pixels in {} steps", steps.len());
    // Seeded: the same seed paints the same picture, another seed another one.
    assert_eq!(bled.as_raw(), painted(&mut r, &gpu, [400.0, 400.0], json!({"bleed": 1.0, "seed": 7})).as_raw());
    assert_ne!(bled.as_raw(), painted(&mut r, &gpu, [400.0, 400.0], json!({"bleed": 1.0, "seed": 8})).as_raw());
    // With a wash, pigment gathers where the paint dried: darker at the frayed edge than inside.
    let tide = painted(&mut r, &gpu, [400.0, 400.0], json!({"bleed": 1.0, "seed": 7, "wash": 1.0}));
    tide.save(out_dir().join("bleed_tide.png")).unwrap();
    let darkest = |img: &image::RgbaImage, y: u32| {
        let start = (160..360).find(|&x| red(img, x, y) > full * 0.5).unwrap();
        (start..start + 30).map(|x| red(img, x, y)).fold(f32::MAX, f32::min)
    };
    let rows: Vec<u32> = (240..480).step_by(4).collect();
    let edge = rows.iter().map(|&y| darkest(&tide, y)).sum::<f32>() / rows.len() as f32;
    let middle = rows.iter().map(|&y| red(&tide, 360, y)).sum::<f32>() / rows.len() as f32;
    assert!(edge < middle - 6.0, "a tide line: {edge} at the edge, {middle} in the middle");
}

/// `blend: "screen"` lightens what is under the panel, most where it is darkest, and never
/// passes white, where `"add"` clips; black changes nothing.
#[test]
fn a_screened_panel_lightens_without_clipping() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let shot = |r: &mut Renderer, blend: &str, top: f32| {
        let w = world(json!([
            {"op": "spawn", "name": "under", "components": {"UiPanel": {"anchor": "center", "size": [400, 400], "color": [0.8, 0.5, 0.2, 1.0]}}},
            {"op": "spawn", "name": "over", "components": {"UiPanel": {"anchor": "center", "size": [200, 200], "color": [top, top, top, 1.0], "blend": blend, "z": 1}}}
        ]));
        r.capture(&gpu, &w, &View::look_at(glam::Vec3::new(0.0, 0.0, 5.0), glam::Vec3::ZERO, 45.0), 720, 720).unwrap()
    };
    let screened = shot(&mut r, "screen", 0.9);
    let (under, over) = (screened.get_pixel(200, 360).0, screened.get_pixel(360, 360).0);
    for c in 0..3 {
        assert!(over[c] > under[c] + 10 && over[c] < 252, "channel {c}: {} under, {} screened", under[c], over[c]);
    }
    // The darker the ground, the more it gains: screening is not adding.
    assert!(over[2] - under[2] > over[0] - under[0], "{under:?} to {over:?}");
    assert_eq!(shot(&mut r, "add", 0.9).get_pixel(360, 360).0[0], 255, "adding the same light clips");
    assert_eq!(shot(&mut r, "screen", 0.0).get_pixel(360, 360).0, under, "black changes nothing");
}

/// `grain` and `cloud` give a flat fill the tooth of paper or the folds of stone with no
/// picture: seeded, and the same at any resolution.
#[test]
fn grain_and_cloud_paint_a_surface_without_a_picture() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // The spread of the red channel inside the panel, and its mean.
    let stats = |img: &image::RgbaImage| {
        let v: Vec<f32> = (180..540)
            .step_by(3)
            .flat_map(|y| (180..540).step_by(3).map(move |x| (x, y)))
            .map(|(x, y)| red(img, x, y))
            .collect();
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        (
            mean,
            (v.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / v.len() as f32).sqrt(),
            v.iter().cloned().fold(f32::MAX, f32::min),
            v.iter().cloned().fold(0.0, f32::max),
        )
    };
    let (flat, flat_spread, ..) = stats(&painted(&mut r, &gpu, [400.0, 400.0], json!({})));
    assert!(flat_spread < 0.01, "a plain panel is flat");

    let grain = painted(&mut r, &gpu, [400.0, 400.0], json!({"grain": 1.0, "seed": 3}));
    grain.save(out_dir().join("grain.png")).unwrap();
    let (mean, spread, lo, hi) = stats(&grain);
    assert!(spread > 0.8 && spread < 8.0, "a fine tooth, not a pattern: spread {spread}");
    assert!(
        (mean - flat).abs() < 2.0 && lo < flat - 2.0 && hi > flat + 2.0,
        "lighter and darker about the colour: {lo}..{hi} around {flat}"
    );

    let cloud = painted(&mut r, &gpu, [400.0, 400.0], json!({"cloud": 1.0, "seed": 3}));
    cloud.save(out_dir().join("cloud.png")).unwrap();
    let (_, spread, lo, hi) = stats(&cloud);
    assert!(
        spread > 4.0 && lo < flat - 15.0 && hi > flat,
        "folds sink and rise: {lo}..{hi} around {flat}, spread {spread}"
    );
    // Stone is smooth: neighbouring pixels are close, where grain's are not.
    let rough = |img: &image::RgbaImage| {
        (200..520).map(|x| (red(img, x, 360) - red(img, x + 1, 360)).abs()).sum::<f32>() / 320.0
    };
    assert!(rough(&cloud) < rough(&grain), "cloud {} vs grain {}", rough(&cloud), rough(&grain));

    for fields in [json!({"grain": 1.0, "seed": 3}), json!({"cloud": 1.0, "seed": 3})] {
        let mut other = fields.clone();
        other["seed"] = json!(4);
        let a = painted(&mut r, &gpu, [400.0, 400.0], fields.clone());
        assert_eq!(a.as_raw(), painted(&mut r, &gpu, [400.0, 400.0], fields).as_raw(), "the same every frame");
        assert_ne!(a.as_raw(), painted(&mut r, &gpu, [400.0, 400.0], other).as_raw(), "a seed changes it");
    }
}

/// `stroke` draws the panel as one hand-drawn line: ruled without `sketch`, wandering inside
/// the panel with it, its weight swelling and easing; `dry` breaks it up like chalk.
#[test]
fn a_stroke_is_a_line_that_wavers_and_breaks_up_like_chalk() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // The lit pixels in each column of the panel's box (60..660 x 345..375): how many, and
    // where their middle is.
    let columns = |img: &image::RgbaImage| -> Vec<(f32, f32)> {
        (80..640)
            .map(|x| {
                let lit: Vec<f32> = (330..390).map(|y| red(img, x, y) / 230.0).collect();
                let n: f32 = lit.iter().sum();
                (n, lit.iter().enumerate().map(|(k, v)| (330 + k) as f32 * v).sum::<f32>() / n.max(1e-3))
            })
            .collect()
    };
    let range = |v: &mut dyn Iterator<Item = f32>| v.fold((f32::MAX, f32::MIN), |(lo, hi), a| (lo.min(a), hi.max(a)));

    let ruled = painted(&mut r, &gpu, [600.0, 30.0], json!({"stroke": 6.0, "seed": 5}));
    let cols = columns(&ruled);
    let (lo, hi) = range(&mut cols.iter().map(|c| c.0));
    assert!((lo - 6.0).abs() < 0.6 && (hi - 6.0).abs() < 0.6, "a ruled line keeps its weight: {lo}..{hi}");
    let (lo, hi) = range(&mut cols.iter().map(|c| c.1));
    assert!(hi - lo < 0.2 && (lo - 359.5).abs() < 0.6, "down the middle of the panel: {lo}..{hi}");

    let drawn = painted(&mut r, &gpu, [600.0, 30.0], json!({"stroke": 6.0, "sketch": 1.0, "seed": 5}));
    drawn.save(out_dir().join("stroke.png")).unwrap();
    let cols = columns(&drawn);
    let (lo, hi) = range(&mut cols.iter().map(|c| c.1));
    assert!(hi - lo > 5.0, "a drawn line wavers: its middle moves {} px", hi - lo);
    assert!(lo > 347.0 && hi < 373.0, "inside the panel: {lo}..{hi}");
    let (lo, hi) = range(&mut cols.iter().map(|c| c.0));
    assert!(lo > 3.5 && hi < 8.5 && hi - lo > 0.8, "its weight swells and eases: {lo}..{hi}");
    // Nothing is drawn outside the panel's box.
    assert!((300..420).all(|y| red(&drawn, 55, y) < 8.0 && red(&drawn, 664, y) < 8.0));
    assert!((60..660).all(|x| red(&drawn, x, 341) < 8.0 && red(&drawn, x, 378) < 8.0));

    let chalk = painted(&mut r, &gpu, [600.0, 30.0], json!({"stroke": 6.0, "sketch": 1.0, "dry": 1.0, "seed": 5}));
    chalk.save(out_dir().join("stroke_chalk.png")).unwrap();
    let ink: f32 = cols.iter().map(|c| c.0).sum();
    let left: f32 = columns(&chalk).iter().map(|c| c.0).sum();
    assert!(left < ink * 0.9 && left > ink * 0.3, "chalk skips the pits and no more: {left} of {ink}");
    let gaps = (80..640).filter(|&x| (330..390).all(|y| red(&chalk, x, y) < 200.0)).count();
    assert!(gaps > 3, "it breaks up along its length: {gaps} columns with no full chalk");
    assert_ne!(
        drawn.as_raw(),
        painted(&mut r, &gpu, [600.0, 30.0], json!({"stroke": 6.0, "sketch": 1.0, "seed": 6})).as_raw(),
        "a seed changes it"
    );
}

/// `veins` draws a crack from one side of the panel to another, with branches, and nothing else.
#[test]
fn veins_cross_the_panel_from_side_to_side() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let veined = painted(&mut r, &gpu, [400.0, 400.0], json!({"veins": 5.0, "seed": 9}));
    veined.save(out_dir().join("veins.png")).unwrap();
    let lit = |img: &image::RgbaImage, x: u32, y: u32| red(img, x, y) > 110.0;
    let count = (160..560).flat_map(|y| (160..560).map(move |x| (x, y))).filter(|&(x, y)| lit(&veined, x, y)).count();
    assert!(count > 600 && count < 8000, "a line, not a fill: {count} of 160000 pixels");
    // It reaches two of the box's sides (top, right, bottom, left).
    let sides = [
        (160..560).any(|x| lit(&veined, x, 162)),
        (160..560).any(|y| lit(&veined, 557, y)),
        (160..560).any(|x| lit(&veined, x, 557)),
        (160..560).any(|y| lit(&veined, 162, y)),
    ];
    assert_eq!(sides.iter().filter(|s| **s).count(), 2, "from one side to another: {sides:?}");
    assert!(
        (0..720)
            .all(|k| !lit(&veined, k, 150) && !lit(&veined, k, 570) && !lit(&veined, 150, k) && !lit(&veined, 570, k)),
        "inside the box"
    );
    assert_eq!(veined.as_raw(), painted(&mut r, &gpu, [400.0, 400.0], json!({"veins": 5.0, "seed": 9})).as_raw());
    assert_ne!(
        veined.as_raw(),
        painted(&mut r, &gpu, [400.0, 400.0], json!({"veins": 5.0, "seed": 10})).as_raw(),
        "a seed changes it"
    );
}

/// The painted fills are the same picture at any resolution, and leave the panels that don't
/// use them exactly as they were: the fields are skipped when unset, and a washed panel takes
/// nothing from a seed.
#[test]
fn painted_fills_scale_with_the_target_and_leave_plain_panels_alone() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let scene = |fields: serde_json::Value| {
        let mut panel = json!({"anchor": "center", "size": [400, 400], "color": [0.9, 0.5, 0.4, 1.0]});
        for (k, v) in fields.as_object().unwrap() {
            panel[k] = v.clone();
        }
        world(json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.0, 0.0, 0.0], "sky_horizon": [0.0, 0.0, 0.0], "ground": [0.0, 0.0, 0.0]}}},
            {"op": "spawn", "name": "card", "components": {"UiPanel": panel}}
        ]))
    };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 5.0), glam::Vec3::ZERO, 45.0);
    for fields in [
        json!({"bleed": 1.0, "seed": 2}),
        json!({"cloud": 1.0, "seed": 2}),
        json!({"veins": 6.0, "seed": 2}),
        json!({"stroke": 40.0, "sketch": 1.0, "seed": 2}),
    ] {
        let w = scene(fields.clone());
        let small = r.capture(&gpu, &w, &view, 360, 360).unwrap();
        let big = r.capture(&gpu, &w, &view, 1440, 1440).unwrap();
        // The big picture, averaged down four to one, is the small one.
        let mut off = 0.0;
        for y in 0..360 {
            for x in 0..360 {
                let mut sum = 0.0;
                for (dx, dy) in (0..4).flat_map(|dy| (0..4).map(move |dx| (dx, dy))) {
                    sum += red(&big, x * 4 + dx, y * 4 + dy);
                }
                off += (sum / 16.0 - red(&small, x, y)).abs();
            }
        }
        let off = off / (360.0 * 360.0);
        assert!(off < 2.5, "{fields}: 360 px and 1440 px differ by {off} levels a pixel");
    }
    // Unset, the new fields aren't even written.
    let plain = velay_core::UiPanel::default();
    let written = serde_json::to_value(&plain).unwrap();
    for field in ["bleed", "grain", "cloud", "dry", "stroke", "veins", "seed"] {
        assert!(written.get(field).is_none(), "`{field}` is written when unset");
    }
    // A washed panel is drawn by the wash alone: a seed changes nothing in it.
    let washed = r.capture(&gpu, &scene(json!({"wash": 1.0, "corner_radius": 20})), &view, 720, 720).unwrap();
    let seeded =
        r.capture(&gpu, &scene(json!({"wash": 1.0, "corner_radius": 20, "seed": 11})), &view, 720, 720).unwrap();
    assert_eq!(washed.as_raw(), seeded.as_raw());
}

/// The box `[x0, y0, x1, y1]` around the pixels of `img` that `lit` picks out.
fn extent(img: &image::RgbaImage, lit: impl Fn([u8; 4]) -> bool) -> [u32; 4] {
    let mut b = [u32::MAX, u32::MAX, 0, 0];
    for (x, y, p) in img.enumerate_pixels() {
        if lit(p.0) {
            b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
        }
    }
    b
}

fn black_env() -> serde_json::Value {
    json!({"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.0, 0.0, 0.0], "sky_horizon": [0.0, 0.0, 0.0], "ground": [0.0, 0.0, 0.0]}}})
}

fn head_on() -> View {
    View::look_at(glam::Vec3::new(0.0, 0.0, 5.0), glam::Vec3::ZERO, 45.0)
}

/// `UiPanel.rotation` turns a panel about its centre with its own text and picture, and
/// `UiText.rotation` a text block about its own; children keep their place. Unset, nothing
/// changes, down to the pixel.
#[test]
fn panels_and_text_turn_about_their_centres() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("ui_turn_project");
    badge(&dir);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let scene = |panel_turn: f32, text_turn: f32| {
        world(json!([
            black_env(),
            {"op": "spawn", "name": "card", "components": {
                "UiPanel": {"anchor": "center", "size": [300, 60], "color": [0.9, 0.1, 0.1, 1.0], "rotation": panel_turn},
                "UiText": {"text": "TURNED", "font_size": 40, "color": [1, 1, 1, 1]},
                "UiImage": {"texture": "textures/badge.png", "anchor": "left", "size": [40, 40]}}},
            {"op": "spawn", "name": "child", "components": {"Parent": {"entity": "card"},
                "UiPanel": {"anchor": "right", "size": [20, 20], "color": [0.1, 0.9, 0.1, 1.0]}}},
            {"op": "spawn", "name": "stamp", "components": {
                "UiText": {"text": "IIIIIIIIII", "font_size": 30, "color": [0.2, 0.4, 1.0, 1], "anchor": "top", "offset": [0, 120], "rotation": text_turn}}},
        ]))
    };
    let red = |p: [u8; 4]| p[0] > 150 && p[1] < 90 && p[2] < 90;
    let white = |p: [u8; 4]| p[0] > 200 && p[1] > 200 && p[2] > 200;
    let green = |p: [u8; 4]| p[1] > 150 && p[0] < 90 && p[2] < 90;
    let blue = |p: [u8; 4]| p[2] > 150 && p[0] < 110;

    let flat = r.capture(&gpu, &scene(0.0, 0.0), &head_on(), 720, 720).unwrap();
    let [x0, y0, x1, y1] = extent(&flat, red);
    assert!((x1 - x0) as i32 - 300 <= 1 && (y1 - y0) as i32 - 60 <= 1, "the card lies flat: {:?}", [x0, y0, x1, y1]);
    let label = extent(&flat, white);
    assert!(label[2] - label[0] > 2 * (label[3] - label[1]), "its label reads across: {label:?}");

    // A quarter turn: the card stands on end about the same centre, its label and picture with
    // it, and its child stays where the unturned box put it.
    let stood = r.capture(&gpu, &scene(90.0, 90.0), &head_on(), 720, 720).unwrap();
    stood.save(out_dir().join("ui_turned.png")).unwrap();
    let [x0, y0, x1, y1] = extent(&stood, red);
    assert!(
        (x1 - x0).abs_diff(60) <= 1 && (y1 - y0).abs_diff(300) <= 1,
        "the card stands on end: {:?}",
        [x0, y0, x1, y1]
    );
    assert!((x0 + x1).abs_diff(720) <= 1 && (y0 + y1).abs_diff(720) <= 1, "about its centre");
    let label = extent(&stood, white);
    assert!(label[3] - label[1] > 2 * (label[2] - label[0]), "its label reads down: {label:?}");
    assert!(label[0] >= x0 && label[2] <= x1, "and stays on the card");
    // Clockwise: the picture at the card's left end is now at its top.
    let badge_at = extent(&stood, |p| p[0] > 150 && p[1] > 60 && p[1] < 200 && p[2] < 70 && !red(p));
    assert!(badge_at[3] < 360 - 80, "the picture went round to the top: {badge_at:?}");
    assert_eq!(extent(&stood, green), extent(&flat, green), "a child keeps the unturned box");
    let (lying, standing) = (extent(&flat, blue), extent(&stood, blue));
    assert!(lying[2] - lying[0] > 3 * (lying[3] - lying[1]), "{lying:?}");
    assert!(standing[3] - standing[1] > 3 * (standing[2] - standing[0]), "a text block turns by itself: {standing:?}");
    // (The block's centre, which its glyphs sit a little above.)
    assert!(
        (standing[0] + standing[2]).abs_diff(lying[0] + lying[2]) <= 16
            && (standing[1] + standing[3]).abs_diff(lying[1] + lying[3]) <= 16,
        "about its own centre: {lying:?} to {standing:?}"
    );

    // A small turn is the same card, a little askew: wider and taller than its box, no more.
    let askew = r.capture(&gpu, &scene(10.0, 0.0), &head_on(), 720, 720).unwrap();
    askew.save(out_dir().join("ui_askew.png")).unwrap();
    let [x0, y0, x1, y1] = extent(&askew, red);
    let (c, s) = (10f32.to_radians().cos(), 10f32.to_radians().sin());
    assert!(
        ((x1 - x0) as f32 - (300.0 * c + 60.0 * s)).abs() < 3.0
            && ((y1 - y0) as f32 - (300.0 * s + 60.0 * c)).abs() < 3.0,
        "{:?}",
        [x0, y0, x1, y1]
    );
    // Glyphs stay sharp when turned: as many fully lit pixels, give or take, as lying flat.
    let solid = |img: &image::RgbaImage| img.pixels().filter(|p| white(p.0)).count() as f32;
    assert!(
        solid(&askew) > 0.8 * solid(&flat),
        "turned glyphs keep their weight: {} of {}",
        solid(&askew),
        solid(&flat)
    );

    // Unset is zero, zero isn't written, and upright text sits on whole pixels as before.
    let mut unset = scene(0.0, 0.0);
    for name in ["card", "stamp"] {
        let e = unset.resolve(&velay_core::EntityRef::Name(name.into())).unwrap();
        let t = unset.get::<velay_core::UiText>(e).unwrap();
        assert!(serde_json::to_value(&t).unwrap().get("rotation").is_none());
        unset.insert(e, velay_core::UiText { rotation: 0.0, ..t });
    }
    assert_eq!(r.capture(&gpu, &unset, &head_on(), 720, 720).unwrap().as_raw(), flat.as_raw());
}

/// The most any channel of two pictures differs by, inside `[x0, y0, x1, y1]`.
fn worst(a: &image::RgbaImage, b: &image::RgbaImage, at: [u32; 4]) -> u8 {
    let mut worst = 0;
    for y in at[1]..at[3] {
        for x in at[0]..at[2] {
            for c in 0..3 {
                worst = worst.max(a.get_pixel(x, y).0[c].abs_diff(b.get_pixel(x, y).0[c]));
            }
        }
    }
    worst
}

/// A board with paint on it, something laid over it afterwards, and (kept or not) the same
/// picture. `at` moves the board; `tint` recolours the wash inside it.
fn board_scene(keep: bool, at: [f32; 2], tint: [f32; 4]) -> World {
    let mut w = world(json!([
        black_env(),
        {"op": "spawn", "name": "board", "components": {
            "UiPanel": {"anchor": "top_left", "offset": at, "size": [400, 300], "color": [0.96, 0.93, 0.86, 1.0], "grain": 0.5, "seed": 5}}},
        {"op": "spawn", "name": "pool", "components": {"Parent": {"entity": "board"},
            "UiPanel": {"anchor": "center", "size": [220, 220], "color": tint, "bleed": 1.0, "blend": "multiply", "seed": 3}}},
        {"op": "spawn", "name": "old", "components": {"Parent": {"entity": "board"},
            "UiPanel": {"anchor": "top_left", "offset": [10, 10], "size": [120, 70], "color": [0.3, 0.5, 0.9, 1.0], "wash": 1.0, "corner_radius": 12}}},
        {"op": "spawn", "name": "label", "components": {"Parent": {"entity": "board"},
            "UiText": {"text": "Kept", "font_size": 48, "color": [0.1, 0.1, 0.12, 1], "anchor": "bottom", "offset": [0, -10]}}},
        {"op": "spawn", "name": "spill", "components": {"Parent": {"entity": "board"},
            "UiPanel": {"anchor": "right", "offset": [60, 0], "size": [100, 40], "color": [0.9, 0.1, 0.1, 1.0]}}},
        {"op": "spawn", "name": "over", "components": {
            "UiPanel": {"anchor": "top_left", "offset": [350, 260], "size": [260, 200], "color": [0.5, 0.8, 0.95, 1.0], "blend": "multiply", "z": 1}}},
    ]));
    if keep {
        let board = w.resolve(&velay_core::EntityRef::Name("board".into())).unwrap();
        w.insert(board, velay_core::UiKeep {});
    }
    w
}

/// `UiKeep` draws an element and its children into a picture of their own, laid down where the
/// element sits: the frame is the one it would be unkept (what is drawn over it afterwards
/// still blends against it), the picture follows what changes inside it, is cut to the
/// element's box, and isn't drawn again when the element only moves.
#[test]
fn a_kept_element_is_the_same_picture_drawn_once() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let rose = [0.95, 0.6, 0.6, 1.0];
    let shot = |r: &mut Renderer, w: &World| r.capture(&gpu, w, &head_on(), 720, 720).unwrap();
    let board = [100, 100, 500, 400];

    let plain = shot(&mut r, &board_scene(false, [100.0, 100.0], rose));
    let mut kept_world = board_scene(true, [100.0, 100.0], rose);
    let kept = shot(&mut r, &kept_world);
    kept.save(out_dir().join("ui_kept.png")).unwrap();
    // The same inside the board, under the panel multiplied over its corner, and beside it.
    assert!(
        worst(&plain, &kept, board) <= 1,
        "kept and unkept differ by {} levels on the board",
        worst(&plain, &kept, board)
    );
    assert!(
        worst(&plain, &kept, [500, 400, 720, 720]) <= 1,
        "and by {} beside it",
        worst(&plain, &kept, [500, 400, 720, 720])
    );
    let under = kept.get_pixel(420, 330).0;
    let beside = kept.get_pixel(300, 330).0;
    assert!(
        under[0] < beside[0] && under[0] > 60,
        "what is laid over a kept picture blends against it: {under:?} beside {beside:?}"
    );
    // The picture is the board's box: the child that runs past its edge is cut there.
    assert!(
        plain.get_pixel(530, 250).0[0] > 150 && kept.get_pixel(530, 250).0[0] < 20,
        "a kept child is cut at the box"
    );
    assert!(kept.get_pixel(495, 250).0[0] > 150, "and drawn up to it");

    // The board moves by whole pixels: its picture is laid down again, not drawn again. A
    // washed panel shows it: its blotches are drawn from where its pixels are, so drawn again
    // they would change (as they do unkept), and laid down again they come along as they were.
    let crop = |img: &image::RgbaImage, x: u32| image::imageops::crop_imm(img, x + 10, 110, 120, 70).to_image();
    // (Straight after the kept frame: a renderer shown a world that keeps nothing lets its
    // pictures go.)
    let moved = shot(&mut r, &board_scene(true, [117.0, 100.0], rose));
    let moved_plain = shot(&mut r, &board_scene(false, [117.0, 100.0], rose));
    assert_eq!(
        crop(&moved, 117).as_raw(),
        crop(&kept, 100).as_raw(),
        "a kept picture that only moves isn't drawn again"
    );
    assert_ne!(
        crop(&moved_plain, 117).as_raw(),
        crop(&plain, 100).as_raw(),
        "(unkept, the wash is drawn again where it now is)"
    );

    // Something inside changes: the picture follows.
    let sea = [0.5, 0.7, 0.95, 1.0];
    let pool = kept_world.resolve(&velay_core::EntityRef::Name("pool".into())).unwrap();
    let kept = shot(&mut r, &kept_world);
    let recoloured_world = {
        let was = kept_world.get::<velay_core::UiPanel>(pool).unwrap();
        kept_world.insert(pool, velay_core::UiPanel { color: sea, ..was });
        kept_world
    };
    let recoloured = shot(&mut r, &recoloured_world);
    let plain_sea = shot(&mut r, &board_scene(false, [100.0, 100.0], sea));
    assert!(worst(&recoloured, &kept, board) > 30, "the kept picture is drawn again when a child changes");
    assert!(worst(&recoloured, &plain_sea, board) <= 1);

    // Faded with what it sits in, as one picture, and gone when hidden.
    let faded_world = |keep: bool| {
        let mut w = board_scene(keep, [100.0, 100.0], rose);
        let board = w.resolve(&velay_core::EntityRef::Name("board".into())).unwrap();
        let p = w.get::<velay_core::UiPanel>(board).unwrap();
        let sheet = w.spawn();
        w.insert(sheet, velay_core::UiPanel { size: [0.0, 0.0], color: [0.0; 4], opacity: 0.5, ..Default::default() });
        w.insert(board, velay_core::Parent { entity: sheet });
        w.insert(board, velay_core::UiPanel { visible: keep, ..p });
        w
    };
    let faded = shot(&mut r, &faded_world(true));
    let ground = |img: &image::RgbaImage| img.get_pixel(480, 110).0[0] as f32;
    assert!(
        (ground(&faded) - ground(&kept) * 0.74).abs() < 12.0,
        "half as opaque over black: {} of {}",
        ground(&faded),
        ground(&kept)
    );
    assert_eq!(
        extent(&shot(&mut r, &faded_world(false)), |p| p[0] > 8),
        [u32::MAX, u32::MAX, 0, 0],
        "a hidden kept element draws nothing"
    );

    // Not written when absent; nothing to write when present.
    assert_eq!(serde_json::to_value(velay_core::UiKeep {}).unwrap(), json!({}));
}

/// A kept element inside a world-space panel is part of the panel's texture (and of its smaller
/// levels) exactly as it would be unkept.
#[test]
fn a_kept_element_works_inside_a_world_space_panel() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let scene = |keep: bool, digit: &str| {
        let mut w = world(json!([
            {"op": "spawn", "name": "sign", "components": {"Transform": {"translation": [0, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 512}}},
            {"op": "spawn", "name": "ground", "components": {"Parent": {"entity": "sign"},
                "UiPanel": {"size": [0, 0], "color": [0.9, 0.85, 0.7, 1.0], "cloud": 1.0, "seed": 9}}},
            {"op": "spawn", "name": "pool", "components": {"Parent": {"entity": "ground"},
                "UiPanel": {"anchor": "center", "size": [500, 500], "color": [0.6, 0.8, 0.95, 1.0], "bleed": 1.0, "blend": "multiply", "seed": 4}}},
            {"op": "spawn", "name": "vein", "components": {"Parent": {"entity": "ground"},
                "UiPanel": {"size": [0, 0], "color": [0.2, 0.15, 0.1, 0.8], "veins": 6.0, "seed": 2}}},
            {"op": "spawn", "name": "digit", "components": {"Parent": {"entity": "sign"},
                "UiText": {"text": digit, "font_size": 300, "color": [0.1, 0.1, 0.3, 1], "z": 1}}},
            {"op": "spawn", "name": "glow", "components": {"Parent": {"entity": "sign"},
                "UiPanel": {"anchor": "top_left", "size": [360, 360], "color": [0.9, 0.7, 0.7, 1.0], "blend": "multiply", "z": 2}}},
        ]));
        if keep {
            let ground = w.resolve(&velay_core::EntityRef::Name("ground".into())).unwrap();
            w.insert(ground, velay_core::UiKeep {});
        }
        w
    };
    // Head on and filling the frame, then small and far (the panel's smaller levels).
    let near = View::look_at(glam::Vec3::new(0.0, 0.0, 1.3), glam::Vec3::ZERO, 45.0);
    let far = View::look_at(glam::Vec3::new(1.5, 0.0, 6.0), glam::Vec3::ZERO, 45.0);
    let whole = [0, 0, 360, 360];
    for view in [&near, &far] {
        let plain = r.capture(&gpu, &scene(false, "5"), view, 360, 360).unwrap();
        let mut w = scene(true, "5");
        let kept = r.capture(&gpu, &w, view, 360, 360).unwrap();
        kept.save(out_dir().join("ui_kept_world.png")).unwrap();
        assert!(worst(&plain, &kept, whole) <= 2, "kept and unkept differ by {} levels", worst(&plain, &kept, whole));
        assert!(extent(&kept, |p| p[0] > 120).iter().all(|v| *v != u32::MAX), "the panel shows");
        // What changes over the kept ground is drawn again on it; the ground stays as it was.
        let digit = w.resolve(&velay_core::EntityRef::Name("digit".into())).unwrap();
        let t = w.get::<velay_core::UiText>(digit).unwrap();
        w.insert(digit, velay_core::UiText { text: "8".into(), ..t });
        let next = r.capture(&gpu, &w, view, 360, 360).unwrap();
        let plain_next = r.capture(&gpu, &scene(false, "8"), view, 360, 360).unwrap();
        assert!(worst(&next, &kept, whole) > 30, "the digit changed");
        assert!(
            worst(&next, &plain_next, whole) <= 2,
            "over the same ground: {} levels",
            worst(&next, &plain_next, whole)
        );
    }
}

/// `UiImage.mask` reveals a picture through a second texture: it shows where the mask is at
/// most `reach`, with a soft edge. `mask_region` picks part of the mask, and at the default
/// `reach` of 1 the picture is whole, as if it had no mask.
#[test]
fn a_picture_is_revealed_through_its_mask() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("ui_mask_project");
    std::fs::create_dir_all(dir.join("textures")).unwrap();
    image::RgbaImage::from_pixel(64, 64, image::Rgba([255, 255, 255, 255]))
        .save(dir.join("textures/white.png"))
        .unwrap();
    // The mask: left to right, first to last; its lower half never.
    image::GrayImage::from_fn(256, 64, |x, y| image::Luma([if y < 32 { x as u8 } else { 255 }]))
        .save(dir.join("textures/order.png"))
        .unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let scene = |fields: serde_json::Value| {
        let mut im = json!({"texture": "textures/white.png", "anchor": "center", "size": [512, 512]});
        for (k, v) in fields.as_object().unwrap() {
            im[k] = v.clone();
        }
        world(json!([black_env(), {"op": "spawn", "name": "pic", "components": {"UiImage": im}}]))
    };
    let lit = |p: [u8; 4]| p[0] > 128;
    // Rows well inside the upper half, clear of the lower half's edge.
    let top = json!([0.0, 0.125, 1.0, 0.25]);
    let mut shot = |fields: serde_json::Value| r.capture(&gpu, &scene(fields), &head_on(), 720, 720).unwrap();

    let whole = shot(json!({}));
    assert_eq!(extent(&whole, lit), [104, 104, 616, 616]);
    // Half way: the half of the picture the mask reaches first, and a soft edge.
    let half = shot(json!({"mask": "textures/order.png", "mask_region": top, "reach": 0.5}));
    half.save(out_dir().join("ui_masked.png")).unwrap();
    let [x0, y0, x1, y1] = extent(&half, lit);
    assert!(x0 <= 106 && [y0, y1] == [104, 616], "from the picture's left edge, top to bottom: {:?}", [x0, y0, x1, y1]);
    assert!(x1.abs_diff(104 + 256 + 4) <= 3, "shown up to half way: {x1}");
    let edge = (x1 - 12..x1 + 12).filter(|&x| (20..236).contains(&half.get_pixel(x, 300).0[0])).count();
    assert!((3..=12).contains(&edge), "a soft edge about a 64th of the mask wide ({edge} px)");
    // Further on, more of it; nothing at the start; the part of the mask marked never, never.
    let most = shot(json!({"mask": "textures/order.png", "mask_region": top, "reach": 0.75}));
    assert!(extent(&most, lit)[2].abs_diff(104 + 384 + 4) <= 3);
    let none = shot(json!({"mask": "textures/order.png", "mask_region": top, "reach": 0.0}));
    assert!(
        extent(&none, lit)[2] == 0 || extent(&none, lit)[2] < 104 + 12,
        "next to nothing shows before the reveal starts"
    );
    let never = shot(json!({"mask": "textures/order.png", "mask_region": [0.0, 0.625, 1.0, 0.25], "reach": 0.9}));
    assert_eq!(extent(&never, lit)[2], 0, "255 in the mask never shows short of the end");
    // Without a region the whole mask lies over the picture: here its upper half reveals.
    let both = shot(json!({"mask": "textures/order.png", "reach": 0.5}));
    let b = extent(&both, lit);
    assert!(b[3].abs_diff(360) <= 6 && b[2].abs_diff(104 + 256 + 4) <= 3, "{b:?}");
    // At the end (the default) it is the picture, to the pixel, and unset nothing is written.
    let done = shot(json!({"mask": "textures/order.png", "mask_region": top}));
    assert_eq!(done.as_raw(), whole.as_raw());
    assert_eq!(shot(json!({"mask": "textures/order.png", "reach": 1.0})).as_raw(), whole.as_raw());
    let written = serde_json::to_value(velay_core::UiImage::default()).unwrap();
    for field in ["mask", "mask_region", "reach", "rotation", "region", "tint_to", "soften"] {
        assert!(written.get(field).is_none(), "`{field}` is written when unset");
    }
}

/// `UiText.fill_lines` wraps centred text as a paragraph, the first line full; unset, centred
/// text keeps its even lines.
#[test]
fn centred_text_wraps_evenly_unless_it_fills_its_lines() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let scene = |fill: Option<bool>| {
        let mut text = json!({"text": "Drag anywhere to turn the cube and look at another of its faces", "font_size": 24, "max_width": 420, "color": [1, 1, 1, 1]});
        if let Some(fill) = fill {
            text["fill_lines"] = json!(fill);
        }
        world(json!([black_env(), {"op": "spawn", "name": "hint", "components": {"UiText": text}}]))
    };
    let lit = |p: [u8; 4]| p[0] > 100;
    let mut lines = |fill: Option<bool>| {
        let img = r.capture(&gpu, &scene(fill), &head_on(), 720, 720).unwrap();
        let [_, y0, _, y1] = extent(&img, lit);
        let mid = (y0 + y1) / 2;
        let width = |from: u32, to: u32| {
            let e = extent(&image::imageops::crop_imm(&img, 0, from, 720, to - from).to_image(), lit);
            e[2] - e[0]
        };
        let (first, last) = (width(y0, mid), width(mid, y1));
        (img, first, last)
    };
    let (even, first, last) = lines(None);
    assert!(first.abs_diff(last) < 80, "even lines by default: {first} and {last}");
    let (filled, first_filled, last_filled) = lines(Some(true));
    filled.save(out_dir().join("ui_fill_lines.png")).unwrap();
    assert!(
        first_filled > first + 40 && first_filled <= 421,
        "the first line fills the width: {first_filled} (even: {first})"
    );
    assert!(last_filled + 80 < first_filled, "the last line is what is left: {last_filled}");
    assert_eq!(lines(Some(false)).0.as_raw(), even.as_raw(), "unset is off");
}

/// `UiImage.tint_to` shades a picture from its tint at the top-left corner to a second one at
/// the bottom-right, and `soften` spreads it into a blur to lay under a sharp copy.
#[test]
fn a_picture_shades_between_two_tints_and_softens() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("ui_tint_project");
    badge(&dir);
    image::RgbaImage::from_pixel(64, 64, image::Rgba([255, 255, 255, 255]))
        .save(dir.join("textures/white.png"))
        .unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let mut shot = |texture: &str, fields: serde_json::Value| {
        let mut im = json!({"texture": texture, "anchor": "center", "size": [400, 400]});
        for (k, v) in fields.as_object().unwrap() {
            im[k] = v.clone();
        }
        let w = world(json!([black_env(), {"op": "spawn", "name": "pic", "components": {"UiImage": im}}]));
        r.capture(&gpu, &w, &head_on(), 720, 720).unwrap()
    };
    let shaded = shot("textures/white.png", json!({"tint": [1.0, 0.0, 0.0, 1.0], "tint_to": [0.0, 0.0, 1.0, 1.0]}));
    shaded.save(out_dir().join("ui_tint_to.png")).unwrap();
    let at = |x: u32, y: u32| shaded.get_pixel(x, y).0;
    assert!(at(165, 165)[0] > 240 && at(165, 165)[2] < 60, "the first tint at the top left: {:?}", at(165, 165));
    assert!(at(555, 555)[2] > 240 && at(555, 555)[0] < 60, "the second at the bottom right: {:?}", at(555, 555));
    assert!(at(360, 360)[0].abs_diff(at(360, 360)[2]) < 12, "half and half in the middle: {:?}", at(360, 360));
    assert!(
        worst(&shaded, &image::imageops::flip_horizontal(&image::imageops::rotate90(&shaded)), [161, 161, 559, 559])
            <= 2,
        "even along the other diagonal"
    );
    // With no second tint the picture is its tint throughout.
    let flat = shot("textures/white.png", json!({"tint": [1.0, 0.0, 0.0, 1.0]}));
    assert_eq!(flat.get_pixel(165, 165), flat.get_pixel(555, 555));

    // Softened, the badge (a disc 30 of 64 texels across each way) spreads past its edge and
    // fades out over many pixels where the sharp one ends in one or two.
    let lit = |p: [u8; 4]| p[0] > 12;
    let sharp = shot("textures/badge.png", json!({}));
    let soft = shot("textures/badge.png", json!({"soften": 24.0}));
    soft.save(out_dir().join("ui_soften.png")).unwrap();
    let (a, b) = (extent(&sharp, lit), extent(&soft, lit));
    assert!(b[0] + 6 < a[0] && b[2] > a[2] + 6 && b[2] < a[2] + 40, "it spreads by about its radius: {a:?} to {b:?}");
    let ramp = |img: &image::RgbaImage| (360..720).filter(|&x| (20..180).contains(&img.get_pixel(x, 360).0[0])).count();
    assert!(ramp(&soft) > ramp(&sharp) + 10, "and fades out softly: {} px against {}", ramp(&soft), ramp(&sharp));
    let (m, s) = (soft.get_pixel(360, 360).0, sharp.get_pixel(360, 360).0);
    assert!((0..3).all(|c| m[c].abs_diff(s[c]) < 40), "the same picture in the middle: {m:?} and {s:?}");
}

/// A shipped game (`Renderer::set_watch_files(false)`) keeps a world-space panel's layout until
/// something it is laid out from changes; while files can change, it is laid out again every
/// half second in case a picture or font did.
#[test]
fn a_shipped_game_lays_a_panel_out_only_when_it_changes() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 1.3), glam::Vec3::ZERO, 45.0);
    let mut w = world(json!([
        {"op": "spawn", "name": "sign", "components": {"Transform": {"translation": [0, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 256}}},
        {"op": "spawn", "name": "digit", "components": {"Parent": {"entity": "sign"},
            "UiText": {"text": "5", "font_size": 120, "color": [0.1, 0.1, 0.3, 1]}}},
    ]));
    for watch in [false, true] {
        let mut r = Renderer::new(&gpu);
        r.set_watch_files(watch);
        r.capture(&gpu, &w, &view, 160, 160).unwrap();
        assert!(r.stats.ui_layouts >= 1, "the first frame lays the panel out");
        std::thread::sleep(std::time::Duration::from_millis(600));
        r.capture(&gpu, &w, &view, 160, 160).unwrap();
        assert_eq!(r.stats.ui_layouts > 0, watch, "after half a second, watching files: {watch}");
    }
    let mut r = Renderer::new(&gpu);
    r.set_watch_files(false);
    r.capture(&gpu, &w, &view, 160, 160).unwrap();
    let digit = w.resolve(&velay_core::EntityRef::Name("digit".into())).unwrap();
    let t = w.get::<velay_core::UiText>(digit).unwrap();
    w.insert(digit, velay_core::UiText { text: "8".into(), ..t });
    r.capture(&gpu, &w, &view, 160, 160).unwrap();
    assert!(r.stats.ui_layouts > 0, "a changed digit is laid out again");
}

/// A world-space panel is laid out again when something in it changes, not when another panel
/// does: a digit written on one face of a cube leaves the other faces' layouts as they were.
#[test]
fn a_change_in_one_panel_leaves_the_others_laid_out() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 3.0), glam::Vec3::ZERO, 45.0);
    let mut w = world(json!([
        {"op": "spawn", "name": "left", "components": {"Transform": {"translation": [-0.6, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 128}}},
        {"op": "spawn", "name": "a", "components": {"Parent": {"entity": "left"}, "UiText": {"text": "1", "font_size": 120, "color": [0, 0, 0, 1]}}},
        {"op": "spawn", "name": "right", "components": {"Transform": {"translation": [0.6, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 128}}},
        {"op": "spawn", "name": "b", "components": {"Parent": {"entity": "right"}, "UiText": {"text": "2", "font_size": 120, "color": [0, 0, 0, 1]}}},
    ]));
    let mut r = Renderer::new(&gpu);
    r.set_watch_files(false);
    r.capture(&gpu, &w, &view, 200, 120).unwrap();
    assert!(r.stats.ui_layouts >= 2, "both panels are laid out at first");
    let a = w.resolve(&velay_core::EntityRef::Name("a".into())).unwrap();
    let t = w.get::<velay_core::UiText>(a).unwrap();
    w.insert(a, velay_core::UiText { text: "7".into(), ..t });
    r.capture(&gpu, &w, &view, 200, 120).unwrap();
    assert_eq!(
        (r.stats.panels_redrawn, r.stats.ui_layouts),
        (1, 1),
        "only the panel that changed (the screen has no UI)"
    );
    // Shaded anew as it turns (`UiWorld::tint`), a panel keeps its layout and its picture.
    let left = w.resolve(&velay_core::EntityRef::Name("left".into())).unwrap();
    let before = r.capture(&gpu, &w, &view, 200, 120).unwrap();
    let p = w.get::<velay_core::UiWorld>(left).unwrap();
    w.insert(left, velay_core::UiWorld { tint: [1.0, 1.0, 1.0, 0.4], ..p });
    let shaded = r.capture(&gpu, &w, &view, 200, 120).unwrap();
    assert_eq!((r.stats.panels_redrawn, r.stats.ui_layouts), (0, 0), "a tint draws nothing again");
    assert!(shaded != before, "and shows");
    // A panel that gains an element is laid out again.
    let right = w.resolve(&velay_core::EntityRef::Name("right".into())).unwrap();
    let c = w.spawn();
    w.insert(c, velay_core::Parent { entity: right });
    w.insert(c, velay_core::UiText { text: "3".into(), font_size: 60.0, ..Default::default() });
    r.capture(&gpu, &w, &view, 200, 120).unwrap();
    assert_eq!(r.stats.panels_redrawn, 1, "the right panel, with its new element");
}

/// With a budget, a change across many panels is drawn over a few frames, the ones facing the
/// eye first: the first frame already shows what can be seen as it now is, and a panel turned
/// away catches up after. A tap's highlight across a cube's six faces drew them all in one 40 ms
/// frame on a Quest 3.
#[test]
fn a_panel_budget_draws_what_faces_the_eye_first_and_the_rest_after() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 3.0), glam::Vec3::ZERO, 45.0);
    // One panel facing the eye, one beside it turned away, one further back facing it.
    let turned = glam::Quat::from_rotation_y(std::f32::consts::PI).to_array();
    let mut w = world(json!([
        {"op": "spawn", "name": "away", "components": {"Transform": {"translation": [-0.6, 0, 0.5], "rotation": turned}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 128}}},
        {"op": "spawn", "name": "a", "components": {"Parent": {"entity": "away"}, "UiText": {"text": "1", "font_size": 120, "color": [0, 0, 0, 1]}}},
        {"op": "spawn", "name": "far", "components": {"Transform": {"translation": [-0.6, 0, -1]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 128}}},
        {"op": "spawn", "name": "b", "components": {"Parent": {"entity": "far"}, "UiText": {"text": "2", "font_size": 120, "color": [0, 0, 0, 1]}}},
        {"op": "spawn", "name": "near", "components": {"Transform": {"translation": [0.6, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 128}}},
        {"op": "spawn", "name": "c", "components": {"Parent": {"entity": "near"}, "UiText": {"text": "3", "font_size": 120, "color": [0, 0, 0, 1]}}},
    ]));
    let mut r = Renderer::new(&gpu);
    r.set_watch_files(false);
    r.capture(&gpu, &w, &view, 200, 120).unwrap();
    assert_eq!(r.stats.panels_redrawn, 3, "with no budget every panel is drawn at once");
    // A budget of nothing: after the first panel, every other waits for a frame of its own.
    r.set_panel_budget(Some(0.0));
    for name in ["a", "b", "c"] {
        let e = w.resolve(&velay_core::EntityRef::Name(name.into())).unwrap();
        let t = w.get::<velay_core::UiText>(e).unwrap();
        w.insert(e, velay_core::UiText { text: "7".into(), ..t });
    }
    let first = r.capture(&gpu, &w, &view, 200, 120).unwrap();
    assert_eq!(r.stats.panels_redrawn, 1, "one panel this frame");
    // The panel drawn was the nearest facing the eye: the picture is the one a renderer with
    // every panel up to date shows, but for the far panel (the one turned away can't be seen).
    let mut fresh = Renderer::new(&gpu);
    fresh.set_watch_files(false);
    let all = fresh.capture(&gpu, &w, &view, 200, 120).unwrap();
    let right_half_diff = |a: &image::RgbaImage, b: &image::RgbaImage| {
        let mut d = 0u64;
        for y in 0..120 {
            for x in 100..200 {
                let (p, q) = (a.get_pixel(x, y), b.get_pixel(x, y));
                d += (0..3).map(|i| (p[i] as i64 - q[i] as i64).unsigned_abs()).sum::<u64>();
            }
        }
        d
    };
    assert_eq!(right_half_diff(&first, &all), 0, "the near panel, facing the eye, is drawn first");
    r.capture(&gpu, &w, &view, 200, 120).unwrap();
    assert_eq!(r.stats.panels_redrawn, 1, "then the far one facing the eye");
    r.capture(&gpu, &w, &view, 200, 120).unwrap();
    assert_eq!(r.stats.panels_redrawn, 1, "then the one turned away");
    r.capture(&gpu, &w, &view, 200, 120).unwrap();
    assert_eq!(r.stats.panels_redrawn, 0, "and every panel is up to date");
}

/// A layer of a panel (`UiWorld::blend`) is drawn into the panel's picture as its elements would
/// be drawn on the panel itself, multiplied or added; and when only the layer changes (a
/// highlight moving over a painted board), the layer alone is drawn again.
#[test]
fn a_panel_layer_blends_in_as_if_drawn_on_the_panel_and_changes_alone() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 1.2), glam::Vec3::ZERO, 50.0);
    let tint = |blend: &str, color: [f32; 4]| json!({"anchor": "center", "size": [300, 300], "corner_radius": 40, "color": color, "blend": blend, "z": 5});
    // Paper and a word on a sheet, then the tint: on the sheet itself, or on a layer of it over
    // a backing that changes nothing (white to multiply, black to add). Light is added on dark
    // ground (a glowing skin), where nothing it adds runs past white.
    let sheet = |blend: &str, color: [f32; 4], layer: bool| {
        let (ground, ink) = if blend == "add" {
            ([0.08, 0.09, 0.14, 1.0], [0.8, 0.85, 0.95, 1.0])
        } else {
            ([0.93, 0.89, 0.8, 1.0], [0.1, 0.1, 0.2, 1.0])
        };
        let mut ops = vec![
            json!({"op": "spawn", "name": "sheet", "components": {"Transform": {"translation": [0, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 512}}}),
            json!({"op": "spawn", "name": "paper", "components": {"Parent": {"entity": "sheet"},
                "UiPanel": {"size": [0, 0], "color": ground, "cloud": 1.0, "seed": 9}}}),
            json!({"op": "spawn", "name": "word", "components": {"Parent": {"entity": "sheet"},
                "UiText": {"text": "48", "font_size": 300, "color": ink}}}),
        ];
        let on = if layer {
            let backing = if blend == "add" { [0.0, 0.0, 0.0, 1.0] } else { [1.0; 4] };
            ops.push(
                json!({"op": "spawn", "name": "layer", "components": {"Parent": {"entity": "sheet"}, "Transform": {},
                "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 512, "blend": blend}}}),
            );
            ops.push(json!({"op": "spawn", "name": "backing", "components": {"Parent": {"entity": "layer"},
                "UiPanel": {"size": [0, 0], "color": backing}}}));
            "layer"
        } else {
            "sheet"
        };
        ops.push(json!({"op": "spawn", "name": "tint", "components": {"Parent": {"entity": on}, "UiPanel": tint(blend, color)}}));
        world(serde_json::Value::Array(ops))
    };
    let inline = |blend: &str, color: [f32; 4]| sheet(blend, color, false);
    let layered = |blend: &str, color: [f32; 4]| sheet(blend, color, true);
    let shoot = |w: &World| {
        let mut r = Renderer::new(&gpu);
        r.set_watch_files(false);
        r.capture(&gpu, w, &view, 200, 200).unwrap()
    };
    let frame = [0, 0, 200, 200];
    for (blend, color) in [("multiply", [0.55, 0.7, 0.95, 1.0]), ("add", [0.15, 0.1, 0.02, 1.0])] {
        let (a, b) = (shoot(&inline(blend, color)), shoot(&layered(blend, color)));
        let plain = shoot(&inline(blend, if blend == "add" { [0.0, 0.0, 0.0, 1.0] } else { [1.0; 4] }));
        assert!(worst(&plain, &b, frame) > 20, "the {blend} layer shows");
        // The same, but where the tint's edge crosses the word's: filtered apart and multiplied,
        // two edges in one pixel come out a little apart from filtering their product.
        let (mut off, mut most) = (0, 0);
        for (p, q) in a.pixels().zip(b.pixels()) {
            let d = (0..3).map(|i| (p[i] as i32 - q[i] as i32).abs()).max().unwrap();
            off += (d > 2) as u32;
            most = most.max(d);
        }
        assert!(
            off < 40 && most <= 16,
            "a {blend} layer differs from the tint drawn in place: {off} pixels, by up to {most}"
        );
    }
    // The layer changes alone: it is drawn again, the panel under it isn't.
    let mut w = layered("multiply", [0.55, 0.7, 0.95, 1.0]);
    let mut r = Renderer::new(&gpu);
    r.set_watch_files(false);
    r.capture(&gpu, &w, &view, 200, 200).unwrap();
    let e = w.resolve(&velay_core::EntityRef::Name("tint".into())).unwrap();
    let p = w.get::<velay_core::UiPanel>(e).unwrap();
    w.insert(e, velay_core::UiPanel { color: [0.95, 0.7, 0.6, 1.0], ..p });
    r.capture(&gpu, &w, &view, 200, 200).unwrap();
    assert_eq!((r.stats.panels_redrawn, r.stats.ui_layouts), (1, 1), "the layer alone");
}

/// A panel drawn again every frame (a digit written stroke by stroke on the nearest face) takes
/// a frame's budget each time; another panel that changed still gets its turn the next frame,
/// not when the first one stops.
#[test]
fn a_panel_redrawn_every_frame_leaves_the_others_a_turn() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 3.0), glam::Vec3::ZERO, 45.0);
    let scene = |near: &str, far: &str| {
        world(json!([
            {"op": "spawn", "name": "far", "components": {"Transform": {"translation": [-0.6, 0, -1]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 128}}},
            {"op": "spawn", "name": "b", "components": {"Parent": {"entity": "far"}, "UiText": {"text": far, "font_size": 120, "color": [0, 0, 0, 1]}}},
            {"op": "spawn", "name": "near", "components": {"Transform": {"translation": [0.6, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 128}}},
            {"op": "spawn", "name": "c", "components": {"Parent": {"entity": "near"}, "UiText": {"text": near, "font_size": 120, "color": [0, 0, 0, 1]}}},
        ]))
    };
    let mut w = scene("1", "2");
    let mut r = Renderer::new(&gpu);
    r.set_watch_files(false);
    r.capture(&gpu, &w, &view, 200, 120).unwrap();
    r.set_panel_budget(Some(0.0));
    let set = |w: &mut World, name: &str, text: &str| {
        let e = w.resolve(&velay_core::EntityRef::Name(name.into())).unwrap();
        let t = w.get::<velay_core::UiText>(e).unwrap();
        w.insert(e, velay_core::UiText { text: text.into(), ..t });
    };
    // The far panel changes once; the near one changes every frame from then on.
    set(&mut w, "b", "7");
    let mut shown = None;
    for (frame, digit) in ["3", "4", "5"].iter().enumerate() {
        set(&mut w, "c", digit);
        shown = Some((frame, r.capture(&gpu, &w, &view, 200, 120).unwrap()));
        assert_eq!(r.stats.panels_redrawn, 1, "one panel a frame");
    }
    // By the last frame the far panel shows its change, as a renderer with no budget draws it.
    let (_, last) = shown.unwrap();
    let mut fresh = Renderer::new(&gpu);
    fresh.set_watch_files(false);
    let all = fresh.capture(&gpu, &scene("5", "7"), &view, 200, 120).unwrap();
    assert!(worst(&last, &all, [0, 0, 100, 120]) <= 1, "the far panel got its turn");
}

/// A change to part of a world-space panel (a row's hover fill in a settings sheet) draws only
/// that part again, and the panel comes out exactly as drawing all of it again would: the
/// painted fills read their noise at panel pixels, so the redrawn part meets the rest without a
/// seam. Drawing a whole painted sheet again took longer than a frame on a Quest 3's GPU, and the
/// compositor's misses flickered the whole view.
#[test]
fn a_change_to_part_of_a_panel_draws_only_that_part_and_matches_a_whole_redraw() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 1.2), glam::Vec3::ZERO, 50.0);
    let sheet = |row_color: [f32; 4]| {
        world(json!([
            {"op": "spawn", "name": "sheet", "components": {"Transform": {"translation": [0, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 512}}},
            {"op": "spawn", "name": "paper", "components": {"Parent": {"entity": "sheet"},
                "UiPanel": {"size": [0, 0], "color": [0.93, 0.89, 0.8, 1.0], "cloud": 1.0, "bleed": 0.6, "seed": 9}}},
            {"op": "spawn", "name": "row", "components": {"Parent": {"entity": "paper"},
                "UiPanel": {"anchor": "center", "size": [420, 110], "color": row_color, "bleed": 0.5, "seed": 4}}},
            {"op": "spawn", "name": "label", "components": {"Parent": {"entity": "row"},
                "UiText": {"text": "Sound", "font_size": 60, "color": [0.1, 0.1, 0.15, 1]}}},
            {"op": "spawn", "name": "other", "components": {"Parent": {"entity": "paper"},
                "UiPanel": {"anchor": "top_left", "size": [300, 160], "color": [0.6, 0.75, 0.9, 1.0], "cloud": 0.6, "seed": 2}}},
        ]))
    };
    let (rest, hover) = ([0.95, 0.75, 0.6, 1.0], [0.5, 0.7, 0.95, 1.0]);
    // Drawn whole with the row resting, then the row's hover: only the row's part again.
    let mut w = sheet(rest);
    let mut r = Renderer::new(&gpu);
    r.set_watch_files(false);
    let resting = r.capture(&gpu, &w, &view, 200, 200).unwrap();
    let row = w.resolve(&velay_core::EntityRef::Name("row".into())).unwrap();
    let p = w.get::<velay_core::UiPanel>(row).unwrap();
    w.insert(row, velay_core::UiPanel { color: hover, ..p });
    let partial = r.capture(&gpu, &w, &view, 200, 200).unwrap();
    assert_eq!((r.stats.panels_redrawn, r.stats.panels_partial), (1, 1), "the row's part alone");
    let whole_frame = [0, 0, 200, 200];
    assert!(worst(&resting, &partial, whole_frame) > 30, "the hover shows");
    // The same panel drawn whole from the start, with the row hovered.
    let mut whole = Renderer::new(&gpu);
    whole.set_watch_files(false);
    let full = whole.capture(&gpu, &sheet(hover), &view, 200, 200).unwrap();
    assert_eq!(whole.stats.panels_partial, 0);
    partial.save(out_dir().join("ui_partial_redraw.png")).unwrap();
    assert!(
        worst(&partial, &full, whole_frame) <= 1,
        "the part drawn again differs from a whole redraw by {} levels",
        worst(&partial, &full, whole_frame)
    );
}

/// Two small changes far apart (a tool lighting up at the top of a column, a key's count at its
/// foot) draw two small parts again, not the box round both: that box was most of the panel,
/// and the whole pad column was drawn again, 5 to 7 ms on a Quest 3. Up close and seen small,
/// the panel comes out as drawing it whole would.
#[test]
fn changes_at_both_ends_of_a_panel_draw_two_small_parts() {
    let Some(gpu) = gpu() else { return };
    let sheet = |a: [f32; 4], b: [f32; 4]| {
        world(json!([
            {"op": "spawn", "name": "sheet", "components": {"Transform": {"translation": [0, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 512}}},
            {"op": "spawn", "name": "paper", "components": {"Parent": {"entity": "sheet"},
                "UiPanel": {"size": [0, 0], "color": [0.93, 0.89, 0.8, 1.0], "cloud": 1.0, "seed": 9}}},
            {"op": "spawn", "name": "top", "components": {"Parent": {"entity": "paper"},
                "UiPanel": {"anchor": "top_left", "size": [120, 80], "color": a, "seed": 4}}},
            {"op": "spawn", "name": "foot", "components": {"Parent": {"entity": "paper"},
                "UiPanel": {"anchor": "bottom_right", "size": [120, 80], "color": b, "seed": 5}}},
        ]))
    };
    let (rest, lit) = ([0.95, 0.75, 0.6, 1.0], [0.2, 0.3, 0.9, 1.0]);
    let near = View::look_at(glam::Vec3::new(0.0, 0.0, 1.2), glam::Vec3::ZERO, 50.0);
    let far = View::look_at(glam::Vec3::new(0.0, 0.0, 6.0), glam::Vec3::ZERO, 50.0);
    let mut w = sheet(rest, rest);
    let mut r = Renderer::new(&gpu);
    r.set_watch_files(false);
    r.capture(&gpu, &w, &near, 200, 200).unwrap();
    for name in ["top", "foot"] {
        let e = w.resolve(&velay_core::EntityRef::Name(name.into())).unwrap();
        let p = w.get::<velay_core::UiPanel>(e).unwrap();
        w.insert(e, velay_core::UiPanel { color: lit, ..p });
    }
    let partial = r.capture(&gpu, &w, &near, 200, 200).unwrap();
    assert_eq!((r.stats.panels_redrawn, r.stats.panels_partial), (1, 1), "drawn in parts, not whole");
    let (_, _, [_, _, bw, bh]) = r.stats.slowest_panel.expect("the panel drawn");
    assert!(bw > 400 && bh > 400, "the parts are at both ends: {bw}x{bh}");
    let far_partial = r.capture(&gpu, &w, &far, 200, 200).unwrap();
    let mut whole = Renderer::new(&gpu);
    whole.set_watch_files(false);
    let both = sheet(lit, lit);
    let full = whole.capture(&gpu, &both, &near, 200, 200).unwrap();
    let far_full = whole.capture(&gpu, &both, &far, 200, 200).unwrap();
    let frame = [0, 0, 200, 200];
    assert!(worst(&partial, &full, frame) <= 1, "up close, off by {}", worst(&partial, &full, frame));
    assert!(worst(&far_partial, &far_full, frame) <= 1, "seen small, off by {}", worst(&far_partial, &far_full, frame));
}

/// A panel seen small reads its smaller levels; a part drawn again makes them again under that
/// part alone, and they come out as making them whole would. A digit written stroke by stroke
/// redraws one cell a frame, and halving the whole face's texture each time cost more than the
/// cell did.
#[test]
fn a_part_drawn_again_remakes_the_smaller_levels_under_it_as_a_whole_redraw_would() {
    let Some(gpu) = gpu() else { return };
    let sheet = |row_color: [f32; 4]| {
        world(json!([
            {"op": "spawn", "name": "sheet", "components": {"Transform": {"translation": [0, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 512}}},
            {"op": "spawn", "name": "paper", "components": {"Parent": {"entity": "sheet"},
                "UiPanel": {"size": [0, 0], "color": [0.93, 0.89, 0.8, 1.0], "cloud": 1.0, "seed": 9}}},
            {"op": "spawn", "name": "row", "components": {"Parent": {"entity": "paper"},
                "UiPanel": {"anchor": "top_right", "size": [260, 200], "color": row_color, "seed": 4}}},
        ]))
    };
    let (rest, hover) = ([0.95, 0.75, 0.6, 1.0], [0.2, 0.3, 0.9, 1.0]);
    let mut w = sheet(rest);
    let mut r = Renderer::new(&gpu);
    r.set_watch_files(false);
    // Up close, then far off: the far views read levels a few halvings down.
    let near = View::look_at(glam::Vec3::new(0.0, 0.0, 1.2), glam::Vec3::ZERO, 50.0);
    let views = [
        View::look_at(glam::Vec3::new(0.0, 0.0, 4.0), glam::Vec3::ZERO, 50.0),
        View::look_at(glam::Vec3::new(0.0, 0.0, 9.0), glam::Vec3::ZERO, 50.0),
    ];
    r.capture(&gpu, &w, &near, 200, 200).unwrap();
    let before: Vec<_> = views.iter().map(|v| r.capture(&gpu, &w, v, 200, 200).unwrap()).collect();
    let row = w.resolve(&velay_core::EntityRef::Name("row".into())).unwrap();
    let p = w.get::<velay_core::UiPanel>(row).unwrap();
    w.insert(row, velay_core::UiPanel { color: hover, ..p });
    r.capture(&gpu, &w, &near, 200, 200).unwrap();
    assert_eq!((r.stats.panels_redrawn, r.stats.panels_partial), (1, 1), "the row's part alone");
    let mut whole = Renderer::new(&gpu);
    whole.set_watch_files(false);
    let hovered = sheet(hover);
    for (i, v) in views.iter().enumerate() {
        let partial = r.capture(&gpu, &w, v, 200, 200).unwrap();
        let full = whole.capture(&gpu, &hovered, v, 200, 200).unwrap();
        assert!(worst(&before[i], &partial, [0, 0, 200, 200]) > 30, "the change shows from {:?}", v.eye);
        assert!(
            worst(&partial, &full, [0, 0, 200, 200]) <= 1,
            "seen from {:?}, the smaller levels differ from a whole redraw's by {}",
            v.eye,
            worst(&partial, &full, [0, 0, 200, 200])
        );
    }
}

#[test]
fn a_change_inside_a_kept_picture_draws_only_that_part_of_it_and_of_the_panel() {
    // A board face keeps its ground and washes as one picture; a box's wash spreading changed
    // all of it every frame, and the whole face was drawn again, past a headset's frame.
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(glam::Vec3::new(0.0, 0.0, 1.2), glam::Vec3::ZERO, 50.0);
    let sheet = |wash: [f32; 2]| {
        world(json!([
            {"op": "spawn", "name": "sheet", "components": {"Transform": {"translation": [0, 0, 0]}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 512}}},
            {"op": "spawn", "name": "paper", "components": {"Parent": {"entity": "sheet"}, "UiKeep": {},
                "UiPanel": {"size": [0, 0], "color": [0.93, 0.89, 0.8, 1.0], "cloud": 1.0, "bleed": 0.6, "seed": 9}}},
            {"op": "spawn", "name": "wash", "components": {"Parent": {"entity": "paper"},
                "UiPanel": {"anchor": "top_left", "offset": [40, 40], "size": wash, "color": [0.5, 0.7, 0.95, 0.6], "cloud": 0.8, "bleed": 0.5, "seed": 4}}},
            {"op": "spawn", "name": "digit", "components": {"Parent": {"entity": "sheet"},
                "UiText": {"text": "7", "font_size": 90, "color": [0.1, 0.1, 0.15, 1]}}},
        ]))
    };
    let (small, grown) = ([60.0, 60.0], [150.0, 150.0]);
    let mut w = sheet(small);
    let mut r = Renderer::new(&gpu);
    r.set_watch_files(false);
    let before = r.capture(&gpu, &w, &view, 200, 200).unwrap();
    let wash = w.resolve(&velay_core::EntityRef::Name("wash".into())).unwrap();
    let p = w.get::<velay_core::UiPanel>(wash).unwrap();
    w.insert(wash, velay_core::UiPanel { size: grown, ..p });
    let partial = r.capture(&gpu, &w, &view, 200, 200).unwrap();
    assert_eq!((r.stats.panels_redrawn, r.stats.panels_partial), (1, 1), "the wash's part alone");
    let whole_frame = [0, 0, 200, 200];
    assert!(worst(&before, &partial, whole_frame) > 30, "the wash grows");
    let mut whole = Renderer::new(&gpu);
    whole.set_watch_files(false);
    let full = whole.capture(&gpu, &sheet(grown), &view, 200, 200).unwrap();
    partial.save(out_dir().join("ui_partial_kept.png")).unwrap();
    assert!(
        worst(&partial, &full, whole_frame) <= 1,
        "the part drawn again differs from a whole redraw by {} levels",
        worst(&partial, &full, whole_frame)
    );
}

/// A fill painted from noise (stone and grain here) is painted once into a picture of its own
/// and laid down from it after: painted again only when it changes, not when it fades, with
/// its shadow still cast outside its box, and a plain fill isn't kept at all.
#[test]
fn a_stone_fill_is_painted_once_and_laid_down_after() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let scene = |button: serde_json::Value| {
        world(json!([
            black_env(),
            {"op": "spawn", "name": "ground", "components": {
                "UiPanel": {"anchor": "top_left", "size": [720, 720], "color": [1.0, 1.0, 1.0, 1.0], "z": -1}}},
            {"op": "spawn", "name": "button", "components": {"UiPanel": button}},
            {"op": "spawn", "components": {"Parent": {"entity": "button"},
                "UiText": {"text": "MARK", "font_size": 40, "color": [0.1, 0.1, 0.11, 1]}}},
        ]))
    };
    let stone = |color: [f32; 4], opacity: f32| {
        json!({"anchor": "center", "size": [300, 120], "color": color, "corner_radius": 16, "border_width": 3,
            "border_color": [0.3, 0.25, 0.2, 1.0], "cloud": 0.35, "grain": 0.3, "opacity": opacity,
            "shadow_color": [0.0, 0.0, 0.0, 1.0], "shadow_offset": [0.0, 12.0]})
    };
    let shot = |r: &mut Renderer, w: &World| r.capture(&gpu, w, &head_on(), 720, 720).unwrap();
    let pale = [0.8, 0.77, 0.7, 0.97];

    let first = shot(&mut r, &scene(stone(pale, 1.0)));
    assert_eq!(r.stats.ui_pictures_painted, 1, "the stone is painted when it first shows");
    let again = shot(&mut r, &scene(stone(pale, 1.0)));
    assert_eq!(r.stats.ui_pictures_painted, 0, "and laid down after");
    assert_eq!(again.as_raw(), first.as_raw(), "the same picture");
    // The hard shadow below the button's box is still there, over the white ground.
    assert!(first.get_pixel(360, 425).0[0] < 40, "its shadow, outside its box: {:?}", first.get_pixel(360, 425).0);
    assert!(first.get_pixel(360, 445).0[0] > 240, "and past the shadow, the ground");

    let blue = shot(&mut r, &scene(stone([0.3, 0.5, 0.7, 0.97], 1.0)));
    assert_eq!(r.stats.ui_pictures_painted, 1, "a change paints it again");
    assert!(worst(&blue, &first, [220, 310, 500, 410]) > 60, "in its new colour");

    shot(&mut r, &scene(stone(pale, 1.0)));
    let faded = shot(&mut r, &scene(stone(pale, 0.5)));
    assert_eq!(r.stats.ui_pictures_painted, 0, "a fade is applied where it is laid down");
    // Above where its own shadow shows through it.
    let (f, o) = (faded.get_pixel(360, 307).0[0] as f32, first.get_pixel(360, 307).0[0] as f32);
    assert!(f > o + 10.0 && f < 250.0, "half faded over white: {f} against {o}");

    let plain = json!({"anchor": "center", "size": [300, 120], "color": pale, "corner_radius": 16});
    shot(&mut r, &scene(plain));
    assert_eq!(r.stats.ui_pictures_painted, 0, "a plain fill is drawn as it is, not kept");
}
