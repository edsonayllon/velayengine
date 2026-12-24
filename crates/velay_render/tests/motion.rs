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
