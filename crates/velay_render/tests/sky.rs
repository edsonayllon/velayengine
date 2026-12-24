//! Skies that are pictures: the atmosphere (`Environment::atmosphere`) at any hour of a
//! `TimeOfDay`, and photographed ones (`Environment::hdri`).

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::World;
use velay_render::{Renderer, View};

const SIZE: (u32, u32) = (420, 240);

/// White, chrome and red balls on a plain, with hills of blocks into the distance.
fn plain(env: Value, sun: Value) -> World {
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": env}}),
        json!({"op": "spawn", "name": "sun", "components": sun}),
        json!({"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [4000, 4000]}, "material": {"base_color": [0.22, 0.25, 0.12, 1], "roughness": 0.95}}}}),
    ];
    for (i, m) in [
        json!({"base_color": [0.8, 0.8, 0.8, 1], "roughness": 0.9}),
        json!({"base_color": [0.95, 0.95, 0.95, 1], "metallic": 1.0, "roughness": 0.03}),
        json!({"base_color": [0.8, 0.1, 0.05, 1], "roughness": 0.35}),
    ]
    .into_iter()
    .enumerate()
    {
        ops.push(json!({"op": "spawn", "name": format!("ball{i}"), "components": {"Transform": {"translation": [i as f32 * 1.2 - 1.2, 0.5, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}, "material": m}}}));
    }
    for i in 0..12 {
        let (x, z) = ((i * 37 % 11) as f32 * 14.0 - 70.0, -40.0 - i as f32 * 45.0);
        ops.push(json!({"op": "spawn", "name": format!("hill{i}"), "components": {"Transform": {"translation": [x, 8, z]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [18, 16 + i * 2, 10]}, "material": {"base_color": [0.2, 0.22, 0.15, 1]}}}}));
    }
    world_of(Value::Array(ops))
}

fn at_hour(hour: f32, atmosphere: Value) -> World {
    plain(
        json!({"atmosphere": atmosphere, "ambient_intensity": 1.0, "fog_density": 0.0}),
        json!({"Light": {}, "TimeOfDay": {"hour": hour, "day": 80, "latitude_deg": 35}}),
    )
}

/// Looking west by default (-X): the evening sun.
fn view(west: bool) -> View {
    let eye = Vec3::new(0.0, 1.6, 5.0);
    if west {
        View::look_at(Vec3::new(5.0, 1.6, 0.0), Vec3::new(0.0, 1.5, 0.0), 55.0)
    } else {
        View::look_at(eye, Vec3::new(0.0, 1.3, 0.0), 55.0)
    }
}

#[test]
fn the_sky_and_its_light_follow_the_hour() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut take = |hour: f32, west: bool| {
        r.capture(&gpu, &at_hour(hour, json!({"aerial": 10, "stars": 1})), &view(west), SIZE.0, SIZE.1).unwrap()
    };
    let shots: Vec<RgbaImage> = [(12.0, false), (16.0, false), (17.5, true), (17.9, true), (18.4, true), (23.0, false)]
        .into_iter()
        .map(|(h, w)| take(h, w))
        .collect();
    sheet(&shots, 3).save(out_dir().join("sky_hours.png")).unwrap();
    let top = |i: usize| mean(&shots[i], [150, 5, 270, 25]);
    let low = |i: usize| mean(&shots[i], [190, 100, 230, 112]);
    let (noon, sunset, night) = (top(0), low(3), top(5));
    assert!(noon[2] > noon[0] * 1.4, "a noon sky is blue: {noon:?}");
    assert!(sunset[0] > sunset[2] * 1.3, "a sunset glows orange: {sunset:?}");
    assert!(night[2] > night[0], "moonlight in the air: {night:?}");
    assert!(night.iter().sum::<f32>() < 0.4 * noon.iter().sum::<f32>(), "{night:?}");
}

#[test]
fn far_things_pale_into_the_sky() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut take =
        |aerial: f32| r.capture(&gpu, &at_hour(10.0, json!({"aerial": aerial})), &view(false), SIZE.0, SIZE.1).unwrap();
    let shots = [take(0.0), take(100.0)];
    sheet(&shots, 2).save(out_dir().join("sky_aerial.png")).unwrap();
    // The ground just under the horizon, and underfoot.
    let blue = |i: usize, y| {
        let c = mean(&shots[i], [0, y, 40, y + 6]);
        c[2] - c[0]
    };
    assert!(blue(1, 112) > blue(0, 112) + 10.0, "{} {}", blue(1, 112), blue(0, 112));
    assert!((blue(1, 230) - blue(0, 230)).abs() < 4.0);
}

/// A Radiance picture: blue above, dark below, and a bright red lamp to the east (+X).
fn panorama(dir: &std::path::Path) {
    let (w, h) = (256u32, 128u32);
    let img = image::Rgb32FImage::from_fn(w, h, |x, y| {
        let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
        if (u - 0.75).abs() < 0.02 && (v - 0.42).abs() < 0.04 {
            image::Rgb([120.0, 12.0, 6.0])
        } else if v < 0.5 {
            image::Rgb([0.15, 0.3, 0.7])
        } else {
            image::Rgb([0.05, 0.05, 0.04])
        }
    });
    let file = std::fs::File::create(dir.join("sky.hdr")).unwrap();
    let px: Vec<image::Rgb<f32>> = img.pixels().copied().collect();
    image::codecs::hdr::HdrEncoder::new(file).encode(&px, w as usize, h as usize).unwrap();
}

#[test]
fn a_photographed_sky_is_seen_lights_and_reflects() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("sky_project");
    std::fs::create_dir_all(&dir).unwrap();
    panorama(&dir);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let mut take = |turn: f32| {
        let env = json!({"hdri": {"asset": "sky.hdr", "turn_deg": turn}, "ambient_intensity": 1.0, "fog_density": 0.0});
        r.capture(&gpu, &plain(env, json!({"Light": {"intensity": 0.0}})), &view(false), SIZE.0, SIZE.1).unwrap()
    };
    let (east, west) = (take(0.0), take(180.0));
    sheet(&[east.clone(), west.clone()], 2).save(out_dir().join("sky_hdri.png")).unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    // The white ball is redder on the side of the lamp.
    let side = |img: &RgbaImage| {
        let (l, r) = (mean(img, [134, 145, 142, 165]), mean(img, [167, 145, 175, 165]));
        (l[0] - l[2], r[0] - r[2])
    };
    let ((el, er), (wl, wr)) = (side(&east), side(&west));
    assert!(er > el + 20.0 && wl > wr + 20.0, "{el} {er} {wl} {wr}");
    let missing = plain(json!({"hdri": {"asset": "gone.hdr"}}), json!({"Light": {}}));
    r.capture(&gpu, &missing, &view(false), 64, 64).unwrap();
    assert!(r.asset_errors().iter().any(|e| e.contains("gone.hdr")), "{:?}", r.asset_errors());
}

/// What a passing day costs: `cargo test --test sky -- --ignored --nocapture` prints it.
#[test]
#[ignore]
fn what_a_new_sky_costs() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    for i in 0..8 {
        let w = at_hour(9.0 + i as f32 * 0.25, json!({}));
        r.capture(&gpu, &w, &view(false), 64, 64).unwrap();
        let moved = r.stats.cpu_ms;
        r.capture(&gpu, &w, &view(false), 64, 64).unwrap();
        eprintln!("{moved:.1} ms with a new sky, {:.1} ms without", r.stats.cpu_ms);
    }
}

#[test]
fn a_missing_photograph_leaves_the_atmosphere_and_stays_named() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut take = |env: Value| {
        let img = r.capture(&gpu, &plain(env, json!({"Light": {}})), &view(false), SIZE.0, SIZE.1).unwrap();
        (img, r.asset_errors().join("\n"))
    };
    let (air, _) = take(json!({"atmosphere": {}}));
    for _ in 0..3 {
        let (img, errors) = take(json!({"atmosphere": {}, "hdri": {"asset": "gone.hdr"}}));
        assert!(img == air && errors.contains("gone.hdr"), "{errors}");
    }
}

#[test]
fn a_photograph_dims_and_turns_as_one_made_so_does_and_comes_back_after_the_atmosphere() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("sky_turn_project");
    std::fs::create_dir_all(&dir).unwrap();
    panorama(&dir);
    let take = |r: &mut Renderer, env: Value| {
        let env = plain(env, json!({"Light": {"intensity": 0.0}}));
        r.capture(&gpu, &env, &view(false), SIZE.0, SIZE.1).unwrap()
    };
    let photo = |turn: f32, k: f32| json!({"hdri": {"asset": "sky.hdr", "turn_deg": turn, "intensity": k}, "ambient_intensity": 1.0});
    let fresh = || {
        let mut r = Renderer::new(&gpu);
        r.set_asset_root(dir.clone());
        r
    };
    let mut r = fresh();
    let bright = take(&mut r, photo(0.0, 1.0));
    let dim = take(&mut r, photo(120.0, 0.3));
    assert!(mean(&dim, [0, 0, 60, 60])[2] < mean(&bright, [0, 0, 60, 60])[2] - 20.0);
    assert!(dim == take(&mut fresh(), photo(120.0, 0.3)));
    take(&mut r, json!({"atmosphere": {}}));
    assert!(bright == take(&mut r, photo(0.0, 1.0)));
}
