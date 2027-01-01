//! The weather over the scene (`Weather`): clouds, their shade, rain, snow, fog, lightning, heat.

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const W: u32 = 320;
const H: u32 = 200;

/// Level ground with a roof over part of it, a wall far off, and a high sun in a blue sky.
fn yard(weather: Value, env: Value, more: Value) -> World {
    let mut sky =
        json!({"sky_zenith": [0.05, 0.12, 0.4], "sky_horizon": [0.1, 0.2, 0.5], "ambient_intensity": 1, "bloom": 0});
    sky.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
    let mut ops = json!([
        {"op": "spawn", "components": {"Environment": sky}},
        {"op": "spawn", "components": {"Transform": {"rotation": [-0.6, 0.0, 0.0, 0.8]}, "Light": {"kind": "directional", "intensity": 3, "disc": 0}}},
        {"op": "spawn", "components": {"Transform": {"translation": [0, -0.5, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [400, 1, 400]}, "material": {"base_color": [0.3, 0.25, 0.2, 1], "roughness": 0.9}}}},
        {"op": "spawn", "components": {"Transform": {"translation": [3, 3, -6]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [4, 0.2, 4]}, "material": {"base_color": [0.5, 0.1, 0.1, 1]}}}},
        {"op": "spawn", "name": "weather", "components": {"Weather": weather}},
    ]);
    ops.as_array_mut().unwrap().extend(more.as_array().unwrap().iter().cloned());
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn plain(weather: Value) -> World {
    yard(weather, json!({}), json!([]))
}

fn view() -> View {
    View::look_at(Vec3::new(0.0, 2.0, 4.0), Vec3::new(0.0, 2.0, -10.0), 60.0)
}

fn on_screen(p: [f32; 3]) -> (u32, u32) {
    let v = view();
    let n = (v.proj_matrix(W as f32 / H as f32) * v.view_matrix()).project_point3(p.into());
    (((n.x * 0.5 + 0.5) * W as f32) as u32, ((0.5 - n.y * 0.5) * H as f32) as u32)
}

/// The mean of a few pixels round one.
fn at(img: &RgbaImage, (x, y): (u32, u32)) -> [f32; 3] {
    let mut sum = [0.0; 3];
    for (dx, dy) in (0..5).flat_map(|a| (0..5).map(move |b| (a, b))) {
        let p = img.get_pixel(x + dx - 2, y + dy - 2);
        (0..3).for_each(|k| sum[k] += p[k] as f32 / 25.0);
    }
    sum
}

fn apart(a: &RgbaImage, b: &RgbaImage) -> f32 {
    a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| a.abs_diff(*b) as f32).sum::<f32>() / a.as_raw().len() as f32
}

fn mean(img: &RgbaImage, rows: std::ops::Range<u32>) -> [f32; 3] {
    let mut sum = [0.0; 3];
    for y in rows.clone() {
        for x in 0..W {
            (0..3).for_each(|k| sum[k] += img.get_pixel(x, y)[k] as f32 / (rows.len() as f32 * W as f32));
        }
    }
    sum
}

#[test]
fn clear_weather_draws_what_none_does() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let none = r
        .capture(&gpu, &yard(json!({}), json!({}), json!([{"op": "despawn", "entity": "weather"}])), &view(), W, H)
        .unwrap();
    let clear = r.capture(&gpu, &plain(json!({"now": {"clouds": 0}})), &view(), W, H).unwrap();
    assert_eq!(none.as_raw(), clear.as_raw());
}

#[test]
fn clouds_whiten_a_blue_sky_and_shade_the_ground() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    for samples in [1, 4] {
        let mut shot = |clouds: f32| {
            let w = yard(json!({"now": {"clouds": clouds}}), json!({"edge_samples": samples}), json!([]));
            r.capture(&gpu, &w, &view(), W, H).unwrap()
        };
        let (clear, fair, closed) = (shot(0.0), shot(0.45), shot(1.0));
        fair.save(out_dir().join("weather_fair.png")).unwrap();
        let blue = |c: [f32; 3]| c[2] - c[0];
        let (sky_clear, sky_closed) = (mean(&clear, 0..60), mean(&closed, 0..60));
        assert!(blue(sky_clear) > 60.0 && blue(sky_closed) < 25.0, "{sky_clear:?} and {sky_closed:?}");
        assert!(apart(&clear, &fair) > 2.0);
        // Fair weather has both cloud and blue in it.
        let rows = |f: fn(f32) -> bool| (0..W).filter(|x| f(blue(at(&fair, ((*x).clamp(2, W - 3), 40))))).count();
        assert!(rows(|b| b > 50.0) > 20 && rows(|b| b < 30.0) > 20);
        let spot = on_screen([-2.0, 0.0, -4.0]);
        assert!(at(&closed, spot)[0] < at(&clear, spot)[0] * 0.8, "the sun is behind them");
    }
}

#[test]
fn a_roof_keeps_the_rain_and_the_snow_off() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let (out, under) = (on_screen([-2.0, 0.0, -4.0]), on_screen([3.0, 0.0, -6.5]));
    let mut shot = |weather: Value| r.capture(&gpu, &plain(weather), &view(), W, H).unwrap();
    let dry = shot(json!({"now": {"clouds": 1}}));
    let snowy = shot(json!({"now": {"clouds": 1}, "lying": 1}));
    snowy.save(out_dir().join("weather_snow.png")).unwrap();
    assert!(at(&snowy, out)[2] > at(&dry, out)[2] + 60.0, "white: {:?}", at(&snowy, out));
    assert!((at(&snowy, under)[0] - at(&dry, under)[0]).abs() < 6.0, "bare under the roof");
    let sunny = shot(json!({"now": {"clouds": 0}, "wet": 0.001}));
    let wet = shot(json!({"now": {"clouds": 0}, "wet": 0.6}));
    assert!((at(&wet, under)[0] - at(&sunny, under)[0]).abs() < 6.0);
    assert!(at(&wet, out)[0] < at(&sunny, out)[0] - 8.0, "darker: {:?}", at(&wet, out));
}

#[test]
fn rain_and_snow_fall_and_stop_with_the_clock() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // (No clouds, whose own drawing goes by the clock too.)
    for kind in ["rain", "snow"] {
        let mut shot = |much: f32, clock: f32| {
            let w = plain(json!({"now": {"clouds": 0, "fog": 0.001, (kind): much}, "clock": clock}));
            r.capture(&gpu, &w, &view(), W, H).unwrap()
        };
        let (none, some, later, again) = (shot(0.0, 5.0), shot(1.0, 5.0), shot(1.0, 5.1), shot(1.0, 5.0));
        some.save(out_dir().join(format!("weather_{kind}.png"))).unwrap();
        assert!(apart(&none, &some) > 0.5, "{kind}");
        assert!(apart(&some, &later) > 0.2, "{kind} falls");
        assert_eq!(some.as_raw(), again.as_raw(), "{kind} stands with the clock");
    }
}

#[test]
fn fog_takes_the_distance_and_the_sky() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let far = json!([{"op": "spawn", "components": {"Transform": {"translation": [-20, 5, -120]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [30, 30, 2]}, "material": {"base_color": [0, 0, 0, 1]}}}}]);
    let env = json!({"fog_color": [0.5, 0.5, 0.5]});
    let mut shot = |fog: f32| {
        r.capture(&gpu, &yard(json!({"now": {"clouds": 0, "fog": fog}}), env.clone(), far.clone()), &view(), W, H)
            .unwrap()
    };
    let (clear, thick) = (shot(0.0), shot(1.0));
    let wall = on_screen([-20.0, 8.0, -119.0]);
    assert!(at(&clear, wall)[0] < 60.0);
    let [sky, lost] = [at(&thick, (W - 20, 85)), at(&thick, wall)];
    assert!((0..3).all(|k| (sky[k] - lost[k]).abs() < 12.0), "{sky:?} and {lost:?}");
}

#[test]
fn lightning_lights_the_yard_and_hot_air_bends_only_what_is_far() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut shot = |weather: Value| r.capture(&gpu, &plain(weather), &view(), W, H).unwrap();
    let dark = shot(json!({"now": {"clouds": 1}}));
    let lit = shot(json!({"now": {"clouds": 1}, "flash": 1, "strike": [0, -1500]}));
    lit.save(out_dir().join("weather_lightning.png")).unwrap();
    assert!(mean(&lit, 0..H)[2] > mean(&dark, 0..H)[2] + 20.0);
    let still = shot(json!({"now": {"clouds": 0}, "clock": 3}));
    let hot = shot(json!({"now": {"clouds": 0, "heat": 1}, "clock": 3}));
    let rows = |a: &RgbaImage, b: &RgbaImage, from: u32, to: u32| {
        let part = |i: &RgbaImage| image::imageops::crop_imm(i, 0, from, W, to - from).to_image();
        apart(&part(a), &part(b))
    };
    assert!(rows(&still, &hot, 90, 105) > 0.1, "the horizon swims");
    assert!(rows(&still, &hot, 170, H) < 0.05, "the ground at one's feet doesn't");
}

#[test]
fn what_is_flat_to_the_eye_has_no_weather() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut v = view();
    v.ortho_height = 10.0;
    let clear = r.capture(&gpu, &plain(json!({"now": {"clouds": 0}})), &v, W, H).unwrap();
    let storm = r.capture(&gpu, &plain(json!({"now": {"clouds": 1, "rain": 1}, "wet": 1})), &v, W, H).unwrap();
    assert_eq!(clear.as_raw(), storm.as_raw());
}

/// A plate on the ground, seen from above through `over` it.
fn plate(weather: Value, over: Value) -> [f32; 3] {
    let gpu = gpu().unwrap();
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(-6.0, 6.0, 1.0), Vec3::new(-6.0, 0.0, 0.0), 50.0);
    at(&r.capture(&gpu, &yard(weather, json!({}), over), &v, W, H).unwrap(), (W / 2, H / 2))
}

#[test]
fn no_snow_lies_under_water_and_rain_rings_on_glass() {
    if gpu().is_none() {
        return;
    }
    let pond = |ripples: f32| json!([{"op": "spawn", "components": {"Transform": {"translation": [-6, 1, 0]}, "WaterBody": {"size": [8, 8], "waves": {"height": 0}, "ripples": ripples, "caustics": 0, "foam": 0, "clarity": 30}}}]);
    let (bare, snowy) = (plate(json!({"now": {}}), pond(0.0)), plate(json!({"now": {}, "lying": 1}), pond(0.0)));
    assert!((0..3).all(|k| (bare[k] - snowy[k]).abs() < 3.0), "{bare:?} and {snowy:?}");
    assert!(plate(json!({"now": {}, "lying": 1}), json!([]))[2] > bare[2] + 60.0);
    let gpu = gpu().unwrap();
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(-6.0, 2.5, 3.0), Vec3::new(-6.0, 1.0, 0.0), 40.0);
    let mut shot = |rain: f32, clock: f32| {
        let w = yard(json!({"now": {"rain": rain}, "clock": clock}), json!({}), pond(0.0));
        r.capture(&gpu, &w, &v, W, H).unwrap()
    };
    // Only the rings are there: the mist of the rain itself is the same everywhere, and its streaks few.
    let (dry, wet) = (shot(0.0, 9.0), shot(1.0, 9.0));
    wet.save(out_dir().join("weather_rings.png")).unwrap();
    let rough = |i: &RgbaImage| {
        (0..H - 1)
            .flat_map(|y| (0..W).map(move |x| (x, y)))
            .filter(|&(x, y)| i.get_pixel(x, y)[2].abs_diff(i.get_pixel(x, y + 1)[2]) > 6)
            .count()
    };
    assert!(rough(&wet) > rough(&dry) + 300, "{} and {}", rough(&wet), rough(&dry));
}

#[test]
fn the_weather_takes_no_lamp_its_shadow_and_far_roofs_still_shelter() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let lamps: Vec<Value> = (0..4)
        .map(|i| json!({"op": "spawn", "components": {"Transform": {"translation": [i as f32 * 2.0 - 6.0, 2, -3]}, "Light": {"kind": "point", "intensity": 5, "range": 8}}}))
        .collect();
    let v = view();
    r.capture(&gpu, &yard(json!({"now": {"clouds": 0}}), json!({}), json!(lamps)), &v, W, H).unwrap();
    let clear = r.stats.lamp_shadow_passes;
    let mut r = Renderer::new(&gpu);
    r.capture(&gpu, &yard(json!({"now": {}, "lying": 1}), json!({}), json!(lamps)), &v, W, H).unwrap();
    assert_eq!(r.stats.lamp_shadow_passes, clear + 2, "all of theirs, and the weather's two");

    let hall = json!([{"op": "spawn", "components": {"Transform": {"translation": [0, 9, -100]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [60, 0.5, 100]}, "material": {"base_color": [0.3, 0.3, 0.3, 1]}}}}]);
    let v = View::look_at(Vec3::new(0.0, 6.0, -20.0), Vec3::new(0.0, 0.0, -100.0), 30.0);
    let mut shot = |lying: f32| {
        let w = yard(json!({"now": {"clouds": 0}, "lying": lying}), json!({}), hall.clone());
        at(&r.capture(&gpu, &w, &v, W, H).unwrap(), (W / 2, H / 2))
    };
    let (bare, snowy) = (shot(0.0), shot(1.0));
    assert!((bare[0] - snowy[0]).abs() < 6.0, "{bare:?} and {snowy:?} eighty metres into the hall");
}

#[test]
fn a_veil_of_cloud_doesnt_close_the_sky() {
    let thick =
        velay_core::Weather { now: velay_core::Conditions { clouds: 1.0, ..Default::default() }, ..Default::default() };
    let thin = velay_core::Weather { cloud_density: 0.05, ..thick.clone() };
    assert!(thick.overcast() > 0.98 && thin.overcast() < 0.5);
}

#[test]
fn a_mirror_shows_the_weathers_sky() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = View::look_at(Vec3::new(-6.0, 3.0, 6.0), Vec3::new(-6.0, 0.5, 0.0), 50.0);
    let lake = json!([{"op": "spawn", "components": {"Transform": {"translation": [-6, 0.5, 0]}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [8, 8]}, "material": {"base_color": [0, 0, 0, 1]}}, "Reflection": {"strength": 1}}}]);
    let mut shot = |clouds: f32| {
        at(
            &r.capture(&gpu, &yard(json!({"now": {"clouds": clouds}}), json!({}), lake.clone()), &v, W, H).unwrap(),
            (W / 2, H / 2),
        )
    };
    let (blue, grey) = (shot(0.0), shot(1.0));
    assert!(blue[2] - blue[0] > 40.0 && grey[2] - grey[0] < 20.0, "{blue:?} and {grey:?}");
}

/// Light past what a half float holds is infinity once stored. Bent by hot air, and with clouds and fog
/// over it, it must come out as light, and stay in its place.
#[test]
fn a_blazing_light_far_off_spoils_nothing() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let weather = json!({"now": {"clouds": 1, "fog": 0.2, "heat": 1}, "clock": 3, "cloud_base": 200});
    // (With no bloom, and no light from it, the rest of the picture has nothing to do with it.)
    let mut shot = |glow: f32| {
        let lamp = json!([{"op": "spawn", "components": {"Transform": {"translation": [-20, 3, -100]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [20, 6, 2]}, "material": {"base_color": [0, 0, 0, 1], "emissive": [glow, glow, glow]}}}}]);
        r.capture(&gpu, &yard(weather.clone(), json!({}), lamp), &view(), W, H).unwrap()
    };
    let (lit, dark) = (shot(1e6), shot(0.0));
    lit.save(out_dir().join("weather_blazing.png")).unwrap();
    let on = at(&lit, on_screen([-20.0, 3.0, -99.0]));
    assert!(on.iter().all(|c| *c > 250.0), "it shines through: {on:?}");
    assert_eq!(at(&lit, (W - 30, 90)), at(&dark, (W - 30, 90)));
    assert!(lit.pixels().all(|p| p[0] as u32 + p[1] as u32 + p[2] as u32 > 0), "no holes");
}

/// Baked light takes its share of a lightning flash from the sky, not from the lamps in it.
#[test]
fn lightning_at_night_doesnt_blaze_in_a_lamplit_room() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_weather_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wall = |at: [f32; 3], size: [f32; 3]| {
        json!({"op": "spawn", "components": {"Transform": {"translation": at},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": size}, "material": {"base_color": [0.6, 0.6, 0.6, 1], "roughness": 1}}}})
    };
    let ops = json!([
        {"op": "spawn", "components": {"Environment": {"sky_zenith": [0.002, 0.002, 0.004], "sky_horizon": [0.002, 0.002, 0.004], "ground": [0.001, 0.001, 0.001], "ambient_intensity": 1, "bloom": 0}}},
        {"op": "spawn", "components": {"Transform": {"translation": [0, 2.4, 0]}, "Light": {"kind": "point", "intensity": 2, "range": 12}}},
        {"op": "spawn", "name": "light", "components": {"Transform": {"translation": [0, 1.5, 0]}, "LightProbes": {"size": [5.96, 2.96, 5.96], "spacing": 1}}},
        {"op": "spawn", "name": "weather", "components": {"Weather": {"now": {"clouds": 1}}}},
        wall([0.0, -0.1, 0.0], [6.0, 0.2, 6.0]), wall([0.0, 3.1, 0.0], [6.0, 0.2, 6.0]),
        wall([-3.1, 1.5, 0.0], [0.2, 3.0, 6.0]), wall([3.1, 1.5, 0.0], [0.2, 3.0, 6.0]),
        wall([0.0, 1.5, -3.1], [6.0, 3.0, 0.2]), wall([0.0, 1.5, 3.1], [6.0, 3.0, 0.2]),
    ]);
    let mut w = World::new();
    apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(ops).unwrap()).unwrap();
    let e = w.find("light").unwrap();
    let mut p = w.get::<velay_core::LightProbes>(e).unwrap();
    let grid =
        velay_render::bake_probes(&w, None, &p, Vec3::new(0.0, 1.5, 0.0), Default::default(), &|_| false).unwrap();
    std::fs::write(dir.join("room.probes"), grid.to_bytes()).unwrap();
    p.asset = "room.probes".into();
    w.insert(e, p);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let v = View::look_at(Vec3::new(0.0, 1.5, 2.8), Vec3::new(0.0, 1.0, -3.0), 60.0);
    let mut shot = |flash: f32| {
        let weather = w.find("weather").unwrap();
        w.set_json(weather, "Weather", json!({"now": {"clouds": 1}, "flash": flash, "strike": [0, -900]})).unwrap();
        r.capture(&gpu, &w, &v, W, H).unwrap()
    };
    let (before, flash) = (shot(0.0), shot(1.0));
    flash.save(out_dir().join("weather_night_room.png")).unwrap();
    let (a, b) = (mean(&before, 0..H), mean(&flash, 0..H));
    assert!(a[1] > 30.0, "the lamp lights it: {a:?}");
    assert!((b[1] - a[1]).abs() < 25.0, "and the sky hardly does: {a:?} then {b:?}");
}

#[test]
fn snow_under_a_closed_sky_is_white() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    for (name, env) in [("air", json!({"atmosphere": {}})), ("plain", json!({}))] {
        for c in [0.0, 0.8, 1.0] {
            let w = yard(json!({"now": {"clouds": c, "snow": 0.8}, "lying": 1}), env.clone(), json!([]));
            let img = r.capture(&gpu, &w, &view(), W, H).unwrap();
            img.save(out_dir().join(format!("weather_closed_{name}_{c}.png"))).unwrap();
            let (sky, ground) = (mean(&img, 0..60)[1], at(&img, on_screen([-2.0, 0.0, -4.0]))[1]);
            println!("{name} {c}: sky {sky} ground {ground}");
            // White ground is nearly as bright as the white sky that lights it, and no brighter.
            assert!(c == 0.0 || (ground > sky * 0.8 && ground < sky), "{name} {c}: {ground} under {sky}");
        }
    }
}
