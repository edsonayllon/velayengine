//! Frames laid over each other (`Environment::temporal`), drawing small and finishing large, and
//! the blur of what moves (`Environment::motion_blur`).

mod common;

use common::*;
use glam::{Quat, Vec3};
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::{Environment, Time, Transform, World};
use velay_render::{Gpu, Renderer, View, wgpu};

const W: u32 = 320;
const H: u32 = 200;

/// Thin leaning bars before a pale wall: nothing but edges. `ball` rolls in front of them.
fn fence(env: Value) -> World {
    let mut e = json!({"bloom": 0.0, "fog_density": 0.0, "edge_samples": 1, "edge_filter": false, "sky_zenith": [0.5, 0.6, 0.8], "sky_horizon": [0.7, 0.75, 0.8]});
    e.as_object_mut().unwrap().extend(env.as_object().unwrap().clone());
    let mesh = |shape: Value, color: [f32; 3]| json!({"mesh": shape, "material": {"base_color": [color[0], color[1], color[2], 1], "roughness": 0.9}});
    let mut ops = vec![
        json!({"op": "spawn", "name": "env", "components": {"Environment": e}}),
        json!({"op": "spawn", "name": "sun", "components": {"Transform": {"rotation": [-50, 30, 0]}, "Light": {"intensity": 3.0, "cast_shadows": false}}}),
        json!({"op": "spawn", "name": "floor", "components": {"MeshRenderer": mesh(json!({"shape": "plane", "size": [30, 30]}), [0.35, 0.33, 0.3])}}),
        json!({"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [0, 0.6, 1]}, "MeshRenderer": mesh(json!({"shape": "sphere", "radius": 0.5}), [0.8, 0.1, 0.05])}}),
    ];
    for i in 0..14 {
        let x = i as f32 * 0.45 - 3.0;
        ops.push(json!({"op": "spawn", "name": format!("bar{i}"), "components": {"Transform": {"translation": [x, 1, -1], "rotation": [0, 0, 8]}, "MeshRenderer": mesh(json!({"shape": "cube", "size": [0.05, 2.4, 0.05]}), [0.05, 0.05, 0.05])}}));
    }
    world_of(Value::Array(ops))
}

fn camera() -> View {
    View::look_at(Vec3::new(0.0, 1.3, 5.0), Vec3::new(0.0, 0.9, 0.0), 45.0)
}

fn at(w: &mut World, seconds: f64) {
    w.insert_resource(Time { tick: (seconds * 60.0) as u64, dt: 1.0 / 60.0, elapsed: seconds });
}

fn environment(w: &World, change: impl Fn(&mut Environment)) {
    let mut envs = w.view_mut::<Environment>();
    let ids: Vec<_> = envs.iter().map(|(e, _)| e).collect();
    ids.into_iter().for_each(|e| change(envs.get_mut(e).unwrap()));
}

fn off(a: &RgbaImage, b: &RgbaImage) -> f32 {
    a.pixels()
        .zip(b.pixels())
        .map(|(a, b)| (0..3).map(|k| (a[k] as f32 - b[k] as f32).powi(2)).sum::<f32>())
        .sum::<f32>()
        / (a.width() * a.height() * 3) as f32
}

/// The same picture, four times the size each way and averaged down.
fn ideal(r: &mut Renderer, gpu: &Gpu, w: &World, v: &View) -> RgbaImage {
    let plain = fence_like(w);
    let big = r.capture(gpu, &plain, v, W * 4, H * 4).unwrap();
    RgbaImage::from_fn(W, H, |x, y| {
        let c = mean(&big, [x * 4, y * 4, x * 4 + 4, y * 4 + 4]);
        image::Rgba([c[0].round() as u8, c[1].round() as u8, c[2].round() as u8, 255])
    })
}

/// `w` with nothing laid over anything.
fn fence_like(w: &World) -> World {
    let out = fence(json!({}));
    let ball = |w: &World| w.find("ball").unwrap();
    let t = w.get::<Transform>(ball(w)).unwrap();
    let mut out = out;
    let e = ball(&out);
    out.insert(e, t);
    out
}

/// A window's frames, read back.
struct Screen(wgpu::Texture);

impl Screen {
    fn new(gpu: &Gpu) -> Screen {
        Screen(gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }))
    }

    fn draw(&self, r: &mut Renderer, gpu: &Gpu, w: &World, v: &View) {
        r.render(gpu, w, v, &self.0.create_view(&Default::default()), self.0.format(), W, H);
    }

    fn read(&self, gpu: &Gpu) -> RgbaImage {
        let row = (W * 4).next_multiple_of(256);
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * H) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.0.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            self.0.size(),
        );
        gpu.queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = buf.slice(..).get_mapped_range().unwrap();
        RgbaImage::from_fn(W, H, |x, y| {
            let i = (y * row + x * 4) as usize;
            image::Rgba([data[i], data[i + 1], data[i + 2], data[i + 3]])
        })
    }
}

#[test]
fn a_capture_has_smooth_edges_and_builds_a_small_scene_up() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = camera();
    let mut take = |env: Value| r.capture(&gpu, &fence(env), &v, W, H).unwrap();
    let rough = take(json!({}));
    let four = take(json!({"edge_samples": 4}));
    let smooth = take(json!({"temporal": {}}));
    let again = take(json!({"temporal": {}}));
    let small = take(json!({"render_scale": 0.5}));
    let built = take(json!({"render_scale": 0.5, "temporal": {}}));
    let best = ideal(&mut r, &gpu, &fence(json!({})), &v);
    let images = [&rough, &four, &smooth, &small, &built, &best].map(|i| i.clone());
    sheet(&images, 3).save(out_dir().join("motion_edges.png")).unwrap();
    let [e_rough, e_four, e_smooth, e_small, e_built] = [&rough, &four, &smooth, &small, &built].map(|i| off(i, &best));
    println!("rough {e_rough} four {e_four} temporal {e_smooth}; half {e_small} built up {e_built}");
    assert!(e_smooth < e_rough * 0.35 && e_smooth < e_four * 1.2);
    assert!(e_built < e_small * 0.6, "half size, built up");
    assert_eq!(smooth.as_raw(), again.as_raw(), "a capture owes nothing to the one before");
}

#[test]
fn frames_settle_on_the_finished_picture_and_then_rest() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let (screen, v) = (Screen::new(&gpu), camera());
    let mut w = fence(json!({"temporal": {}}));
    at(&mut w, 0.0);
    let mut drawn = 0;
    while !r.stats.scene_unchanged && drawn < 80 {
        screen.draw(&mut r, &gpu, &w, &v);
        drawn += 1;
    }
    assert!((8..60).contains(&drawn), "{drawn}");
    let rest = screen.read(&gpu);
    screen.draw(&mut r, &gpu, &w, &v);
    assert!(r.stats.still, "nothing is drawn again");
    assert_eq!(rest.as_raw(), screen.read(&gpu).as_raw());
    let best = ideal(&mut Renderer::new(&gpu), &gpu, &w, &v);
    assert!(off(&rest, &best) < 40.0, "{}", off(&rest, &best));
    // Then something moves, and it is drawn.
    let ball = w.find("ball").unwrap();
    w.view_mut::<Transform>().get_mut(ball).unwrap().translation.x = 1.0;
    screen.draw(&mut r, &gpu, &w, &v);
    assert!(!r.stats.still);
}

#[test]
fn what_moves_stays_sharp_and_leaves_no_trail() {
    let Some(gpu) = gpu() else { return };
    let mut images = Vec::new();
    let mut errors = Vec::new();
    // The ball rolls past the fence; then the camera slides and turns instead.
    for (kind, scale) in [("ball", 1.0), ("ball", 0.6), ("camera", 1.0)] {
        for temporal in [false, true] {
            let mut r = Renderer::new(&gpu);
            let screen = Screen::new(&gpu);
            let mut w = fence(if temporal {
                json!({"temporal": {}, "render_scale": scale})
            } else {
                json!({"render_scale": scale})
            });
            let ball = w.find("ball").unwrap();
            let mut v = camera();
            for i in 0..24 {
                at(&mut w, i as f64 / 60.0);
                if kind == "ball" {
                    w.view_mut::<Transform>().get_mut(ball).unwrap().translation.x = -1.5 + i as f32 * 0.09;
                } else {
                    v.eye.x = i as f32 * 0.03;
                    v.rotation = camera().rotation * Quat::from_rotation_y(i as f32 * 0.004);
                }
                screen.draw(&mut r, &gpu, &w, &v);
            }
            let got = screen.read(&gpu);
            let best = ideal(&mut r, &gpu, &w, &v);
            errors.push(off(&got, &best));
            images.push(got);
            if temporal {
                images.push(best);
            }
        }
    }
    sheet(&images, 3).save(out_dir().join("motion_moving.png")).unwrap();
    println!("{errors:?}");
    for e in errors.chunks(2).take(2) {
        assert!(e[1] < e[0] * 0.6, "closer to the ideal picture than one frame alone: {errors:?}");
    }
    // Lines a pixel or two wide soften while the whole picture slides, but stay where they are.
    assert!(errors[5] < errors[4] * 1.25, "{errors:?}");
}

#[test]
fn what_moves_is_blurred_along_its_way_and_the_rest_is_not() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = camera();
    // Two captures a sixtieth of a second apart: the second is blurred by what moved between them.
    let mut take = |blur: f32, turn: f32, step: f32, wait: f64| {
        let mut w = fence(json!({"edge_samples": 4}));
        environment(&w, |e| e.motion_blur = blur);
        at(&mut w, 1.0);
        r.capture(&gpu, &w, &v, W, H).unwrap();
        at(&mut w, 1.0 + wait);
        let ball = w.find("ball").unwrap();
        w.view_mut::<Transform>().get_mut(ball).unwrap().translation.x = step;
        let turned = View { rotation: v.rotation * Quat::from_rotation_y(turn), ..v };
        r.capture(&gpu, &w, &turned, W, H).unwrap()
    };
    let frame = 1.0 / 60.0;
    let (sharp, ball) = (take(0.0, 0.0, 0.3, frame), take(1.0, 0.0, 0.3, frame));
    let (turned, pan) = (take(0.0, 0.04, 0.0, frame), take(1.0, 0.04, 0.0, frame));
    let (still, later) = (take(1.0, 0.0, 0.0, frame), take(1.0, 0.0, 0.3, 5.0));
    let images = [&sharp, &ball, &still, &turned, &pan, &later].map(|i| i.clone());
    sheet(&images, 3).save(out_dir().join("motion_blur.png")).unwrap();
    // The bars on the far left stand still while the ball rolls, and smear as the camera turns.
    let bars = [0, 40, 90, 110];
    let part =
        |i: &RgbaImage, a: [u32; 4]| image::imageops::crop_imm(i, a[0], a[1], a[2] - a[0], a[3] - a[1]).to_image();
    assert!(off(&part(&sharp, bars), &part(&ball, bars)) < 0.1);
    assert!(off(&part(&turned, bars), &part(&pan, bars)) > 100.0);
    let place = [130, 80, 220, 150];
    assert!(off(&part(&sharp, place), &part(&ball, place)) > 100.0, "the ball is smeared");
    assert!(off(&later, &sharp) < 1e-3, "after five seconds it is another scene: {}", off(&later, &sharp));
    assert!(off(&still, &take(0.0, 0.0, 0.0, frame)) < 1e-3, "nothing moved, nothing blurs");
}

#[test]
fn a_bending_limb_blurs_where_it_moves() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("motion_project");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("column.glb"), skinned_column_glb(0.0, [0.5, 0.5, 0.5, 1.0])).unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let v = View::look_at(Vec3::new(0.0, 1.0, 5.0), Vec3::new(0.0, 1.0, 0.0), 40.0);
    let mut take = |blur: f32| {
        let mut last = None;
        for (i, bend) in [20.0, 0.0].into_iter().enumerate() {
            let mut w = world_of(json!([
                {"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0.0, "motion_blur": blur}}},
                {"op": "spawn", "name": "column", "components": {"MeshRenderer": {"mesh": {"asset": "column.glb"}}, "Pose": {"joints": bend_pose(bend)}}},
            ]));
            at(&mut w, 1.0 + i as f64 / 60.0);
            last = Some(r.capture(&gpu, &w, &v, W, H).unwrap());
        }
        last.unwrap()
    };
    let (sharp, smeared) = (take(0.0), take(1.0));
    sheet(&[sharp.clone(), smeared.clone()], 2).save(out_dir().join("motion_limb.png")).unwrap();
    assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
    let part = |i: &RgbaImage, y: u32| image::imageops::crop_imm(i, 100, y, 120, 30).to_image();
    let (tip, foot) = (off(&part(&sharp, 45), &part(&smeared, 45)), off(&part(&sharp, 130), &part(&smeared, 130)));
    assert!(tip > 50.0 && foot < tip * 0.05, "tip {tip}, foot {foot}");
}

#[test]
fn a_tick_drawn_twice_is_blurred_twice_and_a_standing_clock_blurs_nothing() {
    let Some(gpu) = gpu() else { return };
    for env in [json!({"motion_blur": 1.0}), json!({"motion_blur": 1.0, "temporal": {}})] {
        let mut r = Renderer::new(&gpu);
        let (screen, v) = (Screen::new(&gpu), camera());
        let mut w = fence(env.clone());
        let ball = w.find("ball").unwrap();
        let place = |i: &RgbaImage| image::imageops::crop_imm(i, 110, 70, 130, 90).to_image();
        let mut seen = Vec::new();
        // A display twice as fast as the world's ticks.
        for frame in 0..12 {
            let tick = frame / 2;
            at(&mut w, 1.0 + tick as f64 / 60.0);
            w.view_mut::<Transform>().get_mut(ball).unwrap().translation.x = tick as f32 * 0.12 - 0.5;
            screen.draw(&mut r, &gpu, &w, &v);
            seen.push(place(&screen.read(&gpu)));
        }
        let (once, twice) = (&seen[10], &seen[11]);
        environment(&w, |e| e.motion_blur = 0.0);
        screen.draw(&mut r, &gpu, &w, &v);
        let sharp = place(&screen.read(&gpu));
        assert!(off(once, &sharp) > 15.0, "{env}: {}", off(once, &sharp));
        // (Frames laid over each other shimmer a little within a pixel, whatever moves.)
        let share = if env.get("temporal").is_some() { 0.5 } else { 0.1 };
        assert!(off(once, twice) < off(once, &sharp) * share, "{env}: {} {}", off(once, twice), off(once, &sharp));
        // Moved by hand while the clock stands: in no time, so without a smear, then and after.
        let edited = |blur: f32| {
            let mut r = Renderer::new(&gpu);
            let mut w = fence(env.clone());
            environment(&w, |e| e.motion_blur = blur);
            at(&mut w, 1.0);
            for i in 0..6 {
                if i == 3 {
                    w.view_mut::<Transform>().get_mut(ball).unwrap().translation.x = -0.4;
                }
                screen.draw(&mut r, &gpu, &w, &v);
            }
            place(&screen.read(&gpu))
        };
        let (smeared, plain) = (edited(1.0), edited(0.0));
        assert!(off(&smeared, &plain) < 0.05, "{env}: {}", off(&smeared, &plain));
    }
}

#[test]
fn captures_at_one_time_or_of_another_world_are_sharp() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let v = camera();
    let aside = View { rotation: v.rotation * Quat::from_rotation_y(0.05), ..v };
    let world = |blur: f32, seconds: f64| {
        let mut w = fence(json!({"motion_blur": blur}));
        at(&mut w, seconds);
        w
    };
    let sharp = r.capture(&gpu, &world(0.0, 1.0), &aside, W, H).unwrap();
    r.capture(&gpu, &world(1.0, 1.0), &v, W, H).unwrap();
    assert!(off(&r.capture(&gpu, &world(1.0, 1.0), &aside, W, H).unwrap(), &sharp) < 1e-3, "two views of a moment");
    r.capture(&gpu, &world(1.0, 1.0), &v, W, H).unwrap();
    r.cut();
    assert!(off(&r.capture(&gpu, &world(1.0, 1.02), &aside, W, H).unwrap(), &sharp) < 1e-3, "another world");
    r.capture(&gpu, &world(1.0, 1.0), &v, W, H).unwrap();
    assert!(off(&r.capture(&gpu, &world(1.0, 1.02), &aside, W, H).unwrap(), &sharp) > 30.0, "the next frame");
}

#[test]
fn a_picture_at_rest_stays_smooth_when_something_moves_again() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let (screen, v) = (Screen::new(&gpu), camera());
    let mut w = fence(json!({"temporal": {}, "mist": {"density": 0.0001, "drift": [0, 0]}}));
    for i in 0..300 {
        at(&mut w, i as f64 / 60.0);
        // (A player at rest draws ten times a second.)
        if !(60..=295).contains(&i) || i % 10 == 0 {
            screen.draw(&mut r, &gpu, &w, &v);
        }
    }
    assert!(r.stats.still, "it came to rest, still mist and all: {:?}", r.stats);
    let bars = |i: &RgbaImage| image::imageops::crop_imm(i, 0, 40, 90, 70).to_image();
    let rest = bars(&screen.read(&gpu));
    at(&mut w, 5.0);
    let ball = w.find("ball").unwrap();
    w.view_mut::<Transform>().get_mut(ball).unwrap().translation.x = 0.1;
    screen.draw(&mut r, &gpu, &w, &v);
    assert!(!r.stats.still);
    let after = bars(&screen.read(&gpu));
    let mut fresh = Renderer::new(&gpu);
    screen.draw(&mut fresh, &gpu, &w, &v);
    let rough = bars(&screen.read(&gpu));
    assert!(off(&after, &rest) < off(&rough, &rest) * 0.3, "{} {}", off(&after, &rest), off(&rough, &rest));
}

#[test]
fn a_headsets_eyes_are_left_as_they_are() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // Eyes that aren't parallel, which are drawn one after the other.
    let eye = |x: f32, turn: f32| {
        let v = camera();
        View { eye: v.eye + Vec3::X * x, rotation: v.rotation * Quat::from_rotation_y(turn), ..v }
    };
    let (left, right) = (eye(-0.032, 0.06), eye(0.032, -0.06));
    let mut take = |env: Value| {
        let mut last = None;
        for i in 0..2 {
            let mut w = fence(env.clone());
            at(&mut w, 1.0 + i as f64 / 60.0);
            last = Some(r.capture_stereo(&gpu, &w, [&left, &right], W, H).unwrap());
        }
        last.unwrap()
    };
    assert!(take(json!({})) == take(json!({"temporal": {}, "motion_blur": 1.0, "edge_filter": false})));
}

#[test]
fn sprites_stand_still_over_nudged_frames() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let (screen, v) = (Screen::new(&gpu), camera());
    let mut w = world_of(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"temporal": {}, "render_scale": 0.5, "bloom": 0.0, "sky_zenith": [0.2, 0.2, 0.2], "sky_horizon": [0.2, 0.2, 0.2], "ground": [0.2, 0.2, 0.2]}}},
        {"op": "spawn", "name": "mark", "components": {"Transform": {"translation": [0, 1, 0]}, "Sprite": {"size": [1, 1], "tint": [1, 0.2, 0.1, 1]}}},
    ]));
    let mut seen = Vec::new();
    for i in 0..5 {
        at(&mut w, i as f64 / 60.0);
        screen.draw(&mut r, &gpu, &w, &v);
        seen.push(screen.read(&gpu));
    }
    assert!(off(&seen[4], &seen[0]) < 0.05, "{}", off(&seen[4], &seen[0]));
    seen[4].save(out_dir().join("motion_sprite.png")).unwrap();
    let mid = seen[4].get_pixel(W / 2, 95);
    assert!(mid[0] as i32 > mid[2] as i32 + 50, "the sprite shows: {mid:?}");
}

#[test]
fn a_capture_in_parts_adapts_its_exposure_once() {
    let Some(gpu) = gpu() else { return };
    let second = |temporal: Value| {
        let mut r = Renderer::new(&gpu);
        let mut last = 0.0;
        for (i, sun) in [0.3, 6.0].into_iter().enumerate() {
            let mut env = json!({"film": {"auto_exposure": {"speed": 1.0}}});
            if !temporal.is_null() {
                env["temporal"] = temporal.clone();
            }
            let mut w = fence(env);
            let e = w.find("sun").unwrap();
            w.view_mut::<velay_core::Light>().get_mut(e).unwrap().intensity = sun;
            at(&mut w, 1.0 + i as f64 * 0.1);
            last = mean(&r.capture(&gpu, &w, &camera(), W, H).unwrap(), [0, 0, W, H])[1];
        }
        last
    };
    let (plain, parts) = (second(Value::Null), second(json!({})));
    assert!((plain - parts).abs() < 2.0, "{plain} {parts}");
}

#[test]
fn a_body_swapped_for_another_and_a_cut_out_laid_from_three_sides_keep_their_shapes() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("motion_swap_project");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("column.glb"), skinned_column_glb(0.0, [0.5, 0.5, 0.5, 1.0])).unwrap();
    std::fs::write(dir.join("other.glb"), skinned_column_glb(40.0, [0.5, 0.5, 0.5, 1.0])).unwrap();
    RgbaImage::from_fn(64, 64, |x, _| image::Rgba([200, 180, 90, if x % 32 < 16 { 255 } else { 0 }]))
        .save(dir.join("slats.png"))
        .unwrap();
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let mut last = |blur: f32, looks: [Value; 2]| {
        r.cut();
        let mut img = None;
        for (i, look) in looks.into_iter().enumerate() {
            let mut w = world_of(json!([
                {"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0.0, "motion_blur": blur}}},
                {"op": "spawn", "name": "thing", "components": look},
            ]));
            at(&mut w, 1.0 + i as f64 / 60.0);
            img = Some(r.capture(&gpu, &w, &camera(), W, H).unwrap());
        }
        img.unwrap()
    };
    let body = |file: &str| json!({"MeshRenderer": {"mesh": {"asset": file}}, "Pose": {"joints": bend_pose(0.0)}});
    let swap = || [body("column.glb"), body("other.glb")];
    let (a, b) = (last(1.0, swap()), last(0.0, swap()));
    sheet(&[a.clone(), b.clone()], 2).save(out_dir().join("motion_swap.png")).unwrap();
    assert!(off(&a, &b) < 0.05, "a new body has no motion yet: {}", off(&a, &b));
    // A wall of slats slides behind its own gaps: the sky in them stays sharp and the slats smear.
    let wall = |x: f32| {
        json!({"Transform": {"translation": [x, 1, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [3, 2, 0.05]},
        "material": {"texture": "slats.png", "alpha_cutoff": 0.5, "surface": {"triplanar": 1.0}}}})
    };
    let slide = || [wall(0.0), wall(0.15)];
    let (sharp, smeared) = (last(0.0, slide()), last(1.0, slide()));
    sheet(&[sharp.clone(), smeared.clone()], 2).save(out_dir().join("motion_slats.png")).unwrap();
    assert!(off(&sharp, &smeared) > 30.0);
}

#[test]
fn light_too_bright_to_store_leaves_nothing_behind() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let (screen, v) = (Screen::new(&gpu), camera());
    let mut w = fence(json!({"temporal": {}, "motion_blur": 0.5}));
    let ball = w.find("ball").unwrap();
    // Past what a half float holds, the ball's colour is stored as infinity.
    let glow = |w: &mut World, e: f32| {
        w.view_mut::<velay_core::MeshRenderer>().get_mut(ball).unwrap().material.emissive = [e, e, e]
    };
    let mut blazing = None;
    for i in 0..20 {
        at(&mut w, i as f64 / 60.0);
        glow(&mut w, if i < 8 { 1e6 } else { 0.0 });
        // (Always moving, so that the frames are held to one another as they are in play.)
        w.view_mut::<Transform>().get_mut(ball).unwrap().translation.x = i as f32 * 0.01;
        screen.draw(&mut r, &gpu, &w, &v);
        if i == 7 {
            blazing = Some(screen.read(&gpu));
        }
    }
    let (blazing, after) = (blazing.unwrap(), screen.read(&gpu));
    sheet(&[blazing.clone(), after.clone()], 2).save(out_dir().join("motion_blazing.png")).unwrap();
    let middle = mean(&blazing, [155, 105, 170, 120]);
    assert!(middle.iter().take(3).all(|c| *c > 250.0), "it shows white: {middle:?}");
    let best = ideal(&mut Renderer::new(&gpu), &gpu, &w, &v);
    assert!(off(&after, &best) < 60.0, "{}", off(&after, &best));
}
