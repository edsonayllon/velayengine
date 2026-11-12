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
    let starts: Vec<f32> = (220..500).map(|y| (160..360).find(|&x| red(&bled, x, y) > full * 0.5).unwrap() as f32).collect();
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
        let v: Vec<f32> = (180..540).step_by(3).flat_map(|y| (180..540).step_by(3).map(move |x| (x, y))).map(|(x, y)| red(img, x, y)).collect();
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        (mean, (v.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / v.len() as f32).sqrt(), v.iter().cloned().fold(f32::MAX, f32::min), v.iter().cloned().fold(0.0, f32::max))
    };
    let (flat, flat_spread, ..) = stats(&painted(&mut r, &gpu, [400.0, 400.0], json!({})));
    assert!(flat_spread < 0.01, "a plain panel is flat");

    let grain = painted(&mut r, &gpu, [400.0, 400.0], json!({"grain": 1.0, "seed": 3}));
    grain.save(out_dir().join("grain.png")).unwrap();
    let (mean, spread, lo, hi) = stats(&grain);
    assert!(spread > 0.8 && spread < 8.0, "a fine tooth, not a pattern: spread {spread}");
    assert!((mean - flat).abs() < 2.0 && lo < flat - 2.0 && hi > flat + 2.0, "lighter and darker about the colour: {lo}..{hi} around {flat}");

    let cloud = painted(&mut r, &gpu, [400.0, 400.0], json!({"cloud": 1.0, "seed": 3}));
    cloud.save(out_dir().join("cloud.png")).unwrap();
    let (_, spread, lo, hi) = stats(&cloud);
    assert!(spread > 4.0 && lo < flat - 15.0 && hi > flat, "folds sink and rise: {lo}..{hi} around {flat}, spread {spread}");
    // Stone is smooth: neighbouring pixels are close, where grain's are not.
    let rough = |img: &image::RgbaImage| (200..520).map(|x| (red(img, x, 360) - red(img, x + 1, 360)).abs()).sum::<f32>() / 320.0;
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
    assert_ne!(drawn.as_raw(), painted(&mut r, &gpu, [600.0, 30.0], json!({"stroke": 6.0, "sketch": 1.0, "seed": 6})).as_raw(), "a seed changes it");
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
    assert!((0..720).all(|k| !lit(&veined, k, 150) && !lit(&veined, k, 570) && !lit(&veined, 150, k) && !lit(&veined, 570, k)), "inside the box");
    assert_eq!(veined.as_raw(), painted(&mut r, &gpu, [400.0, 400.0], json!({"veins": 5.0, "seed": 9})).as_raw());
    assert_ne!(veined.as_raw(), painted(&mut r, &gpu, [400.0, 400.0], json!({"veins": 5.0, "seed": 10})).as_raw(), "a seed changes it");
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
    for fields in [json!({"bleed": 1.0, "seed": 2}), json!({"cloud": 1.0, "seed": 2}), json!({"veins": 6.0, "seed": 2}), json!({"stroke": 40.0, "sketch": 1.0, "seed": 2})] {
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
    let seeded = r.capture(&gpu, &scene(json!({"wash": 1.0, "corner_radius": 20, "seed": 11})), &view, 720, 720).unwrap();
    assert_eq!(washed.as_raw(), seeded.as_raw());
}
