//! The film and the lens (`Environment::film`) and the camera's own exposure (`Camera::cine`).

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Camera, Environment, Time, World};
use velay_render::{Gpu, Renderer, View};

const SIZE: (u32, u32) = (360, 240);

/// Coloured balls before a bright lamp, under a sun.
fn scene(film: Value) -> World {
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": {"film": film, "bloom": 0.0}}}),
        json!({"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 4.0}, "Transform": {"rotation": [-40, 30, 0]}}}),
        json!({"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}, "material": {"base_color": [0.4, 0.4, 0.4, 1]}}}}),
        json!({"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [1.5, 1.9, -2.0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.12}, "material": {"base_color": [1, 1, 1, 1], "emissive": [60, 50, 35]}}}}),
    ];
    for (i, c) in [[0.9, 0.08, 0.05], [0.1, 0.6, 0.1], [0.05, 0.15, 0.9]].iter().enumerate() {
        ops.push(json!({"op": "spawn", "name": format!("ball{i}"), "components": {"Transform": {"translation": [i as f32 * 1.1 - 1.1, 0.5, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}, "material": {"base_color": [c[0], c[1], c[2], 1], "roughness": 0.4}}}}));
    }
    world_of(Value::Array(ops))
}

fn view() -> View {
    View::look_at(Vec3::new(0.0, 1.3, 4.5), Vec3::new(0.0, 0.8, 0.0), 45.0)
}

fn shot(r: &mut Renderer, gpu: &Gpu, w: &World) -> RgbaImage {
    r.capture(gpu, w, &view(), SIZE.0, SIZE.1).unwrap()
}

fn whole(img: &RgbaImage) -> f32 {
    let m = mean(img, [0, 0, SIZE.0, SIZE.1]);
    (m[0] + m[1] + m[2]) / 3.0
}

/// The mean difference between two images, in display levels.
fn apart(a: &RgbaImage, b: &RgbaImage) -> f32 {
    let sum: u64 = a.as_raw().iter().zip(b.as_raw()).map(|(x, y)| x.abs_diff(*y) as u64).sum();
    sum as f32 / a.as_raw().len() as f32
}

#[test]
fn every_part_of_the_film_shows_and_a_plain_one_changes_nothing() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let plain = shot(&mut r, &gpu, &scene(json!({})));
    let mut images = vec![plain.clone()];
    for film in [
        json!({"tone": "aces"}),
        json!({"tone": "agx"}),
        json!({"tone": "filmic"}),
        json!({"tone": "linear"}),
        json!({"grain": 0.6}),
        json!({"sharpen": 1.0}),
        json!({"fringe": 0.03}),
        json!({"distortion": 0.3}),
        json!({"distortion": -0.2}),
        json!({"flare": 1.0}),
        json!({"streak": 1.0}),
    ] {
        let img = shot(&mut r, &gpu, &scene(film.clone()));
        let d = apart(&plain, &img);
        assert!(d > 0.1, "{film} changed the picture by only {d}");
        assert!(d < 60.0, "{film} changed the picture by {d}");
        images.push(img);
    }
    sheet(&images, 4).save(out_dir().join("film_sheet.png")).unwrap();
    // The film's own composite, asked for next to nothing, draws what the plain one does.
    let near = shot(&mut r, &gpu, &scene(json!({"sharpen": 1e-6})));
    assert!(apart(&plain, &near) < 0.05, "{}", apart(&plain, &near));
}

#[test]
fn exposure_adapts_to_the_picture_over_the_worlds_clock() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let exposed = |e: f32, film: Value| {
        let mut w = scene(film);
        let (id, mut env) = {
            let v = w.view::<Environment>();
            let (id, env) = v.iter().next().unwrap();
            (id, env.clone())
        };
        env.exposure = e;
        w.insert(id, env);
        w
    };
    // `exposure` says how bright the result is to be; the light it adapts to is the scene's. A
    // still world is shown adapted, whatever was drawn before it.
    let film = json!({"auto_exposure": {"key": 0.18}});
    let a = whole(&shot(&mut r, &gpu, &exposed(1.0, film.clone())));
    let twice = whole(&shot(&mut r, &gpu, &exposed(2.0, film)));
    assert!(twice > a + 10.0, "{a} {twice}");
    // Bright light and dim come out alike, and unlike without it.
    let lit = |k: f32, film: Value| {
        let mut w = exposed(1.0, film);
        let ids: Vec<_> = w.view::<velay_core::Light>().iter().map(|(e, l)| (e, l.clone())).collect();
        for (e, mut l) in ids {
            l.intensity *= k;
            w.insert(e, l);
        }
        let (id, mut env) = {
            let v = w.view::<Environment>();
            let (id, env) = v.iter().next().unwrap();
            (id, env.clone())
        };
        env.sky_zenith = env.sky_zenith.map(|c| c * k);
        env.sky_horizon = env.sky_horizon.map(|c| c * k);
        env.ground = env.ground.map(|c| c * k);
        w.insert(id, env);
        w
    };
    let auto = json!({"auto_exposure": {"key": 0.18}});
    let (dim, bright) =
        (whole(&shot(&mut r, &gpu, &lit(0.3, auto.clone()))), whole(&shot(&mut r, &gpu, &lit(3.0, auto.clone()))));
    assert!((dim - bright).abs() < 12.0, "{dim} {bright}");
    let (dim, bright) =
        (whole(&shot(&mut r, &gpu, &lit(0.3, json!({})))), whole(&shot(&mut r, &gpu, &lit(3.0, json!({})))));
    assert!(bright - dim > 40.0, "{dim} {bright}");
    // A running world gets there over time.
    let at = |k: f32, t: f64| {
        let mut w = lit(k, auto.clone());
        w.insert_resource(Time { elapsed: t, ..Default::default() });
        w
    };
    let settled = whole(&shot(&mut r, &gpu, &at(3.0, 10.0)));
    let first = whole(&shot(&mut r, &gpu, &at(0.3, 10.05)));
    let mut last = first;
    for i in 1..40 {
        last = whole(&shot(&mut r, &gpu, &at(0.3, 10.05 + i as f64 * 0.15)));
    }
    assert!(first < settled - 20.0, "a sudden dark is dark at first: {first} after {settled}");
    assert!((last - settled).abs() < 12.0, "then seen into: {last} after {settled}");
}

#[test]
fn a_colour_table_is_read_from_the_project_and_a_missing_one_reported() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("film_project");
    std::fs::create_dir_all(&dir).unwrap();
    // Red and blue swapped.
    let mut text = String::from("LUT_3D_SIZE 17\n");
    for i in 0..17 * 17 * 17 {
        let c = [i % 17, i / 17 % 17, i / 289].map(|v| v as f32 / 16.0);
        text += &format!("{} {} {}\n", c[2], c[1], c[0]);
    }
    std::fs::write(dir.join("swap.cube"), text).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let plain = shot(&mut r, &gpu, &scene(json!({})));
    let swapped = shot(&mut r, &gpu, &scene(json!({"lut": "swap.cube"})));
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    for (p, s) in plain.pixels().zip(swapped.pixels()).step_by(97) {
        for (a, b) in [(p[0], s[2]), (p[1], s[1]), (p[2], s[0])] {
            assert!(a.abs_diff(b) <= 3, "{p:?} {s:?}");
        }
    }
    shot(&mut r, &gpu, &scene(json!({"lut": "gone.cube"})));
    assert!(r.asset_errors().iter().any(|e| e.contains("gone.cube")), "{:?}", r.asset_errors());
}

#[test]
fn a_cine_camera_sees_as_its_lens_and_settings_say() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let through = |cine: Value| {
        let mut w = scene(json!({}));
        let ops = serde_json::from_value::<Vec<velay_core::Op>>(json!([{"op": "spawn", "name": "cam", "components": {
            "Transform": {"translation": [0, 0.8, 4.5]}, "Camera": {"active": true, "cine": cine}}}]))
        .unwrap();
        velay_core::ops::apply_batch(&mut w, &ops).unwrap();
        w
    };
    let take = |r: &mut Renderer, cine: Value| {
        let w = through(cine);
        let v = View::for_world(&w);
        (r.capture(&gpu, &w, &v, SIZE.0, SIZE.1).unwrap(), v)
    };
    let (wide, wv) = take(&mut r, json!({"focal_mm": 24}));
    let (long, lv) = take(&mut r, json!({"focal_mm": 85}));
    assert!((wv.fov_y_deg - 53.1).abs() < 0.3 && lv.fov_y_deg < 17.0, "{} {}", wv.fov_y_deg, lv.fov_y_deg);
    assert!(apart(&wide, &long) > 5.0);
    // One stop is twice the light.
    let expose = |iso: f32| json!({"focal_mm": 35, "aperture": 16, "shutter": 0.008, "iso": iso, "expose": true});
    let (_, a) = take(&mut r, expose(100.0));
    let (_, b) = take(&mut r, expose(200.0));
    assert!((b.exposure / a.exposure - 2.0).abs() < 1e-3, "{} {}", a.exposure, b.exposure);
    let cam: Camera = serde_json::from_value(json!({})).unwrap();
    assert_eq!((cam.fov_y(), cam.exposure()), (cam.fov_y_deg, 1.0));
}

#[test]
fn flares_follow_the_picture_when_its_size_changes() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let w = scene(json!({"flare": 1.0, "streak": 1.0}));
    // The lamp elsewhere in a picture of another size, then the picture asked for.
    let aside = View::look_at(Vec3::new(3.0, 1.3, 4.5), Vec3::new(3.5, 0.8, 0.0), 45.0);
    r.capture(&gpu, &w, &aside, 200, 120).unwrap();
    let after = shot(&mut r, &gpu, &w);
    let fresh = shot(&mut Renderer::new(&gpu), &gpu, &w);
    assert!(apart(&after, &fresh) < 0.01, "{}", apart(&after, &fresh));
}

#[test]
fn a_painted_world_has_grain_too() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut take = |film: Value, h: u32| {
        let w = scene(film);
        for e in w.view_mut::<Environment>().values_mut() {
            e.painterly = 0.5;
        }
        r.capture(&gpu, &w, &view(), h * 3 / 2, h).unwrap()
    };
    // At the painting's own size, and where it is smaller than the frame.
    for h in [240, 960] {
        let plain = take(json!({}), h);
        for film in [json!({"grain": 0.6}), json!({"fringe": 0.03}), json!({"sharpen": 1.0})] {
            let d = apart(&plain, &take(film.clone(), h));
            assert!(d > 0.05, "{film} at {h}: {d}");
        }
    }
}
