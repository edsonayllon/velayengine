//! Environment and light controls: ambient colour, the sky band, the sun disc, bloom radius and
//! threshold, and painterly grain on flat sky.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A turquoise ceiling over a gold horizon, a low sun behind the
/// camera's left, a white sphere and a small glowing fruit. `env` and `sun` are merged in.
fn garden(env: Value, sun: Value) -> World {
    let mut e = json!({
        "sky_zenith": [0.10, 0.42, 0.45], "sky_horizon": [0.95, 0.62, 0.22], "ground": [0.12, 0.08, 0.05],
        "ambient_intensity": 0.8, "exposure": 1.0, "bloom": 0.15
    });
    e.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
    let mut s = json!({"intensity": 3.0, "color": [1.0, 0.85, 0.6]});
    s.as_object_mut().unwrap().extend(sun.as_object().unwrap().clone());
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": e}},
        {"op": "spawn", "name": "sun", "components": {"Light": s, "Transform": {"rotation": [-12, 20, 0]}}},
        {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}, "material": {"base_color": [0.3, 0.22, 0.14, 1]}}}},
        {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [0, 0.8, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.8}, "material": {"base_color": [0.85, 0.85, 0.85, 1]}}}},
        {"op": "spawn", "name": "fruit", "components": {"Transform": {"translation": [1.6, 0.4, 1.0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.06}, "material": {"base_color": [0.9, 0.6, 0.2, 1], "emissive": [30, 18, 4]}}}},
    ]))
    .unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn mean(img: &image::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let mut acc = [0.0f32; 3];
    let mut n = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y).0;
            for c in 0..3 {
                acc[c] += p[c] as f32;
            }
            n += 1.0;
        }
    }
    acc.map(|v| v / n)
}

/// Looking at the ball's shadowed side from behind it (the sun is in front of the camera).
fn shade_view() -> View {
    View::look_at(Vec3::new(-1.2, 1.2, -4.5), Vec3::new(0.0, 0.8, 0.0), 45.0)
}

#[test]
fn ambient_color_keeps_shadows_off_the_sky_hue() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let sky = r.capture(&gpu, &garden(json!({}), json!({})), &shade_view(), 480, 320).unwrap();
    let umber = r
        .capture(&gpu, &garden(json!({"ambient_color": [0.32, 0.2, 0.1]}), json!({})), &shade_view(), 480, 320)
        .unwrap();
    sky.save(out_dir().join("env_ambient_sky.png")).unwrap();
    umber.save(out_dir().join("env_ambient_umber.png")).unwrap();
    // The ball's shadowed side (centre of the frame) leans blue-green under the sky ambient and
    // warm under the umber ambient.
    let (a, b) = (mean(&sky, 225, 150, 255, 180), mean(&umber, 225, 150, 255, 180));
    assert!(a[2] > a[0] * 0.9, "sky ambient should cool the shade, got {a:?}");
    assert!(b[0] > b[2] * 1.4, "umber ambient should keep the shade warm, got {b:?}");
    // ambient_sky_mix = 1 brings the sky back.
    let mixed = r
        .capture(
            &gpu,
            &garden(json!({"ambient_color": [0.32, 0.2, 0.1], "ambient_sky_mix": 1.0}), json!({})),
            &shade_view(),
            480,
            320,
        )
        .unwrap();
    let m = mean(&mixed, 225, 150, 255, 180);
    assert!((m[0] - a[0]).abs() < 2.0 && (m[2] - a[2]).abs() < 2.0, "{m:?} vs {a:?}");
}

#[test]
fn sky_band_holds_a_warm_horizon_under_a_cool_ceiling() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let up = View::look_at(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.5, -10.0), 70.0);
    let plain = r.capture(&gpu, &garden(json!({}), json!({"disc": 0})), &up, 480, 320).unwrap();
    let band = r
        .capture(
            &gpu,
            &garden(json!({"sky_band": [0.98, 0.78, 0.4], "sky_band_height": 0.12}), json!({"disc": 0})),
            &up,
            480,
            320,
        )
        .unwrap();
    plain.save(out_dir().join("env_sky_plain.png")).unwrap();
    band.save(out_dir().join("env_sky_band.png")).unwrap();
    // A row a little above the horizon: the plain gradient has gone greyish; the band is warm.
    let row = |img: &image::RgbaImage| mean(img, 0, 95, 480, 105);
    let (p, b) = (row(&plain), row(&band));
    let warmth = |c: [f32; 3]| c[0] - c[2];
    assert!(warmth(b) > warmth(p) + 20.0, "band {b:?} vs plain {p:?}");
    // The default band height reproduces the original curve: an unset band changes nothing.
    let same = r.capture(&gpu, &garden(json!({"sky_band_height": 0.315}), json!({"disc": 0})), &up, 480, 320).unwrap();
    assert_eq!(mean(&same, 0, 0, 480, 320), mean(&plain, 0, 0, 480, 320));
}

#[test]
fn sun_disc_size_and_bloom_radius() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // Toward the low sun (the light travels along (-0.33, -0.21, -0.92)).
    let sunward = View::look_at(Vec3::new(0.0, 1.0, 6.0), Vec3::new(0.33, 1.21, 6.92), 40.0);
    // Sky only: the ground below y = 250 has its own specular glint.
    let count_bright = |img: &image::RgbaImage| {
        img.enumerate_pixels().filter(|(_, y, p)| *y < 250 && p.0[0] > 250 && p.0[1] > 235).count()
    };
    let disc = r.capture(&gpu, &garden(json!({}), json!({})), &sunward, 480, 320).unwrap();
    let none = r.capture(&gpu, &garden(json!({}), json!({"disc": 0})), &sunward, 480, 320).unwrap();
    let small = r.capture(&gpu, &garden(json!({}), json!({"disc": 0.4})), &sunward, 480, 320).unwrap();
    disc.save(out_dir().join("env_sun_disc.png")).unwrap();
    none.save(out_dir().join("env_sun_none.png")).unwrap();
    let (d, n, s) = (count_bright(&disc), count_bright(&none), count_bright(&small));
    assert!(d > 50 && n == 0 && s < d && s > 0, "bright pixels: disc {d}, small {s}, none {n}");

    // A small hot emissive: a tight bloom radius keeps the glow near the fruit.
    let fruit = View::look_at(Vec3::new(1.6, 0.6, 4.0), Vec3::new(1.6, 0.4, 1.0), 40.0);
    let glow = |img: &image::RgbaImage| img.pixels().filter(|p| p.0[0] > 150).count();
    let wide = r.capture(&gpu, &garden(json!({"bloom": 0.3}), json!({})), &fruit, 480, 320).unwrap();
    let tight =
        r.capture(&gpu, &garden(json!({"bloom": 0.3, "bloom_radius": 0.3}), json!({})), &fruit, 480, 320).unwrap();
    let thresh = r
        .capture(
            &gpu,
            &garden(json!({"bloom": 0.3, "bloom_radius": 0.3, "bloom_threshold": 2.0}), json!({})),
            &fruit,
            480,
            320,
        )
        .unwrap();
    wide.save(out_dir().join("env_bloom_wide.png")).unwrap();
    tight.save(out_dir().join("env_bloom_tight.png")).unwrap();
    thresh.save(out_dir().join("env_bloom_threshold.png")).unwrap();
    let centre = |img: &image::RgbaImage| mean(img, 230, 150, 250, 170);
    eprintln!("glow px: wide {} tight {} threshold {}", glow(&wide), glow(&tight), glow(&thresh));
    // Far from the fruit the wide bloom lifts the frame; the tight one doesn't.
    let far = |img: &image::RgbaImage| mean(img, 200, 100, 280, 120)[0];
    assert!(far(&wide) > far(&tight), "wide {} tight {}", far(&wide), far(&tight));
    // The threshold keeps the rest of the frame unbloomed (sharper, not hazier).
    assert!(centre(&thresh)[0] > 200.0, "the fruit still glows: {:?}", centre(&thresh));
}

#[test]
fn painterly_grain_is_quieter_on_flat_sky() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let up = View::look_at(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 6.0, -10.0), 50.0);
    let img = r.capture(&gpu, &garden(json!({"painterly": 0.85}), json!({"disc": 0})), &up, 480, 320).unwrap();
    img.save(out_dir().join("env_painterly_sky.png")).unwrap();
    // Neighbouring-pixel variation across a patch of open sky stays small.
    let mut sum = 0.0f32;
    let mut n = 0.0;
    for y in 20..80 {
        for x in 100..380 {
            let a = img.get_pixel(x, y).0;
            let b = img.get_pixel(x + 1, y).0;
            sum += (a[1] as f32 - b[1] as f32).abs();
            n += 1.0;
        }
    }
    let grain = sum / n;
    eprintln!("sky grain {grain}");
    assert!(grain < 1.5, "sky grain {grain}");
}

#[test]
fn grade_warms_lifts_and_desaturates_the_finished_image() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let view = shade_view();
    let shot = |r: &mut Renderer, grade: Value| {
        let w = garden(json!({"bloom": 0.0, "grade": grade}), json!({}));
        r.capture(&gpu, &w, &view, 320, 200).unwrap()
    };
    let plain = shot(&mut r, json!({}));
    // The default grade is no grade (and saved worlds don't grow a block).
    let unset = {
        let w = garden(json!({"bloom": 0.0}), json!({}));
        r.capture(&gpu, &w, &view, 320, 200).unwrap()
    };
    assert_eq!(plain.as_raw(), unset.as_raw());
    assert!(serde_json::to_value(velay_core::Environment::default()).unwrap().get("grade").is_none());

    let whole = |img: &image::RgbaImage| mean(img, 0, 0, img.width(), img.height());
    let (p, warm, grey, lifted) = (
        whole(&plain),
        whole(&shot(&mut r, json!({"temperature": 1.0}))),
        shot(&mut r, json!({"saturation": 0.0})),
        whole(&shot(&mut r, json!({"lift": [0.1, 0.1, 0.1]}))),
    );
    assert!(warm[0] - warm[2] > p[0] - p[2] + 10.0, "warmer: {warm:?} vs {p:?}");
    assert!(
        grey.pixels().all(|q| (q[0] as i32 - q[1] as i32).abs() <= 2 && (q[1] as i32 - q[2] as i32).abs() <= 2),
        "saturation 0 is grey"
    );
    assert!(lifted.iter().zip(&p).all(|(l, q)| l > q), "lift raises: {lifted:?} vs {p:?}");
}

#[test]
fn ssao_darkens_where_objects_meet() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // Ambient light only: any darkening at the box's foot is occlusion, not a sun shadow.
    let scene = |ssao: f32| {
        let ops: Vec<Op> = serde_json::from_value(json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.5, 0.5, 0.5], "sky_horizon": [0.5, 0.5, 0.5], "ground": [0.5, 0.5, 0.5],
                "ambient_intensity": 1.0, "bloom": 0.0, "ssao": ssao}}},
            {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [10, 10]}, "material": {"base_color": [0.6, 0.6, 0.6, 1]}}}},
            {"op": "spawn", "name": "box", "components": {"Transform": {"translation": [0, 0.5, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 1]}, "material": {"base_color": [0.6, 0.6, 0.6, 1]}}}},
        ]))
        .unwrap();
        let mut w = World::new();
        apply_batch(&mut w, &ops).unwrap();
        w
    };
    let view = View::look_at(Vec3::new(0.0, 1.6, 3.2), Vec3::new(0.0, 0.3, 0.0), 45.0);
    let (w, h) = (480u32, 320u32);
    let off = r.capture(&gpu, &scene(0.0), &view, w, h).unwrap();
    let on = r.capture(&gpu, &scene(1.0), &view, w, h).unwrap();
    on.save(out_dir().join("ssao_on.png")).unwrap();
    // The floor just in front of the box's foot, and open floor off to the side.
    let vp = view.proj_matrix(w as f32 / h as f32) * view.view_matrix();
    let px = |p: Vec3| {
        let c = vp.project_point3(p);
        (((c.x * 0.5 + 0.5) * w as f32) as u32, ((0.5 - c.y * 0.5) * h as f32) as u32)
    };
    let at = |img: &image::RgbaImage, p: Vec3| {
        let (x, y) = px(p);
        mean(img, x - 3, y - 3, x + 3, y + 3)[1]
    };
    let foot = Vec3::new(0.0, 0.0, 0.56);
    let open = Vec3::new(-1.4, 0.0, 0.56);
    assert!((at(&off, foot) - at(&off, open)).abs() < 6.0, "without SSAO the floor is even");
    assert!(at(&on, foot) + 12.0 < at(&on, open), "SSAO darkens the foot: {} vs {}", at(&on, foot), at(&on, open));
    assert!((at(&on, open) - at(&off, open)).abs() < 4.0, "and leaves open floor alone");
}

/// `edge_samples`: the scene drawn with 4, 2 or 1 samples a pixel is the same scene (contact
/// shadows and the water's mirror included, which read or draw into the same targets); fewer
/// samples only leave its edges rougher. Going back to 4 gives the first picture again.
#[test]
fn edge_samples_change_the_edges_and_nothing_else() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let shot = |r: &mut Renderer, samples: u32| {
        let w = garden(json!({"edge_samples": samples, "ssao": 0.6, "bloom": 0.0}), json!({}));
        r.capture(&gpu, &w, &shade_view(), 320, 200).unwrap()
    };
    let four = shot(&mut r, 4);
    // Pixels that differ by more than a little, as a share of the picture.
    let changed = |a: &image::RgbaImage, b: &image::RgbaImage| {
        let n = a.pixels().zip(b.pixels()).filter(|(p, q)| (0..3).any(|k| p[k].abs_diff(q[k]) > 12)).count();
        n as f32 / (a.width() * a.height()) as f32
    };
    for samples in [2, 1] {
        let fewer = shot(&mut r, samples);
        let share = changed(&four, &fewer);
        // The edges moved (unless this device can't do 2 and drew 4 again), the surfaces didn't.
        assert!(share < 0.04, "{samples} samples changed {share} of the picture");
        if samples == 1 {
            assert!(share > 0.0, "one sample a pixel draws the edges as four do");
        }
        let (a, b) = (mean(&four, 0, 0, 320, 200), mean(&fewer, 0, 0, 320, 200));
        assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1.5), "{samples} samples: {a:?} vs {b:?}");
    }
    assert_eq!(shot(&mut r, 4), four, "back at four samples");
    // Anything else counts as four.
    assert_eq!(shot(&mut r, 3), four);
}

/// A point light lights what its range reaches and nothing else, however many lights there are:
/// each surface is given only the lights whose range touches its bounds. Six lamps here, so
/// lights past the fourth are among them.
#[test]
fn point_lights_reach_their_range_and_no_further() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let world = |lamps: &[([f32; 3], f32)]| {
        let mut ops = vec![
            json!({"op": "spawn", "name": "env", "components": {"Environment": {
                "sky_zenith": [0, 0, 0], "sky_horizon": [0, 0, 0], "ground": [0, 0, 0], "ambient_intensity": 0.0, "bloom": 0.0}}}),
            json!({"op": "spawn", "name": "near", "components": {"Transform": {"translation": [-2, 0, 0]},
                "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.8}, "material": {"base_color": [0.9, 0.9, 0.9, 1], "roughness": 1.0}}}}),
            json!({"op": "spawn", "name": "far", "components": {"Transform": {"translation": [2, 0, 0]},
                "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.8}, "material": {"base_color": [0.9, 0.9, 0.9, 1], "roughness": 1.0}}}}),
            json!({"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0, 0, 7]}, "Camera": {"fov_y_deg": 45}}}),
        ];
        for (i, (at, range)) in lamps.iter().enumerate() {
            ops.push(
                json!({"op": "spawn", "name": format!("lamp{i}"), "components": {"Transform": {"translation": at},
                "Light": {"kind": "point", "intensity": 30.0, "range": range}}}),
            );
        }
        let ops: Vec<Op> = serde_json::from_value(Value::Array(ops)).unwrap();
        let mut w = World::new();
        apply_batch(&mut w, &ops).unwrap();
        w
    };
    let shot = |r: &mut Renderer, lamps: &[([f32; 3], f32)]| {
        let w = world(lamps);
        r.capture(&gpu, &w, &View::for_world(&w), 320, 200).unwrap()
    };
    let dark = shot(&mut r, &[]);
    // Five lamps too far from everything to light it, and one in front of the near ball whose
    // range stops short of the far one.
    let mut lamps = vec![([0.0, 40.0, 0.0], 3.0); 5];
    lamps.push(([-2.0, 0.0, 2.0], 2.5));
    let lit = shot(&mut r, &lamps);
    let (near_dark, far_dark) = (mean(&dark, 40, 60, 120, 140), mean(&dark, 200, 60, 280, 140));
    let (near_lit, far_lit) = (mean(&lit, 40, 60, 120, 140), mean(&lit, 200, 60, 280, 140));
    assert!(near_lit[0] > near_dark[0] + 40.0, "the near ball is lit: {near_dark:?} -> {near_lit:?}");
    assert_eq!(far_lit, far_dark, "the far ball is out of the lamp's range");
    // The same lamp with a range that takes in both balls lights both, the far one less.
    lamps[5].1 = 12.0;
    let wide = shot(&mut r, &lamps);
    let far_wide = mean(&wide, 200, 60, 280, 140);
    assert!(far_wide[0] > far_dark[0] + 2.0 && far_wide[0] < near_lit[0], "{far_dark:?} -> {far_wide:?}");
}
