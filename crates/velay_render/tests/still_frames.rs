//! A still view's scene is kept and copied back (`Environment::still_frames`): the frames that
//! reuse it are the same to the pixel as frames drawn whole, and anything that changes what the
//! scene passes read (a mesh moving, the camera turning, the environment) draws it again.

mod common;

use common::*;
use glam::Vec3;
use image::RgbaImage;
use serde_json::json;
use velay_core::{DepthOfField, Op, World, ops::apply_batch};
use velay_render::{Gpu, Renderer, View, wgpu};

const W: u32 = 480;
const H: u32 = 300;

/// A sunlit floor with a ball on it, a stone wall far behind it, and particles drifting
/// between them: shadow maps, the lens and particles over the kept scene, as a garden has.
fn garden() -> World {
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {
            "sky_zenith": [0.2, 0.3, 0.5], "sky_horizon": [0.5, 0.5, 0.5], "ground": [0.1, 0.1, 0.1],
            "ambient_intensity": 0.6, "edge_samples": 2}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-40, 30, 0]}}},
        {"op": "spawn", "name": "floor", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [60, 60]}, "material": {"base_color": [0.5, 0.45, 0.4, 1]}}}},
        {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [0, 1, 0]},
            "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 1.0}, "material": {"base_color": [0.9, 0.9, 0.9, 1]}}}},
        {"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [0, 3, -20]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [40, 6, 0.5]}, "material": {"base_color": [0.3, 0.3, 0.32, 1]}}}},
        {"op": "spawn", "name": "motes", "components": {"Transform": {"translation": [0, 2, -8]}, "ParticleEmitter": {
            "max": 40, "lifetime": 6.0, "shape": "disc", "radius": 4.0, "speed": [0.1, 0.2],
            "size": [0.3, 0.6], "color": [1.0, 0.9, 0.6, 0.8], "color_end": [1.0, 0.9, 0.6, 0.0], "age": 3.0}}},
    ]))
    .unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

/// Five metres from the ball, focused on it: the wall behind goes soft.
fn camera() -> View {
    let mut v = View::look_at(Vec3::new(0.0, 2.0, 5.0), Vec3::new(0.0, 1.0, 0.0), 50.0);
    v.depth_of_field = DepthOfField { blur: 0.02, distance: 5.0, depth: 1.0, samples: 0 };
    v
}

fn patch(w: &mut World, op: serde_json::Value) {
    let ops: Vec<Op> = serde_json::from_value(json!([op])).unwrap();
    apply_batch(w, &ops).unwrap();
}

/// A frame drawn as a window draws it (`render`), read back.
struct Screen {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
}

impl Screen {
    fn new(gpu: &Gpu) -> Screen {
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        Screen { tex, view }
    }

    fn frame(&self, r: &mut Renderer, gpu: &Gpu, w: &World, v: &View) {
        r.render(gpu, w, v, &self.view, wgpu::TextureFormat::Rgba8UnormSrgb, W, H);
    }

    fn read(&self, gpu: &Gpu) -> RgbaImage {
        let row = W * 4;
        let padded = row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (padded * H) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(H) },
            },
            wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
        let data = buf.slice(..).get_mapped_range().unwrap();
        let mut img = RgbaImage::new(W, H);
        for y in 0..H {
            let src = &data[(y * padded) as usize..(y * padded + row) as usize];
            img.as_mut()[(y * row) as usize..((y + 1) * row) as usize].copy_from_slice(src);
        }
        img
    }
}

#[test]
fn a_still_view_is_kept_and_is_the_same_to_the_pixel() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = garden();
    let view = camera();
    let screen = Screen::new(&gpu);

    // The first frame draws the scene, the second draws it and keeps it, the third copies it.
    screen.frame(&mut r, &gpu, &w, &view);
    assert!(!r.stats.still && r.stats.draw_calls > 0, "{:?}", r.stats);
    screen.frame(&mut r, &gpu, &w, &view);
    assert!(!r.stats.still, "{:?}", r.stats);
    screen.frame(&mut r, &gpu, &w, &view);
    assert!(r.stats.still && r.stats.settled, "the third still frame reuses the scene: {:?}", r.stats);
    assert_eq!((r.stats.draw_calls, r.stats.shadow_passes), (0, 0), "{:?}", r.stats);
    assert!(r.stats.particles > 0, "particles are drawn over it every frame: {:?}", r.stats);
    let kept = screen.read(&gpu);

    // The same frame drawn whole (a capture never reuses one).
    let whole = r.capture(&gpu, &w, &view, W, H).unwrap();
    assert!(!r.stats.still, "{:?}", r.stats);
    kept.save(out_dir().join("still_kept.png")).unwrap();
    whole.save(out_dir().join("still_whole.png")).unwrap();
    let differ = kept.pixels().zip(whole.pixels()).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "a kept frame must match a whole one to the pixel ({differ} pixels differ)");

    // Anything the scene is drawn from that changes draws it again: a mesh moving...
    for _ in 0..3 {
        screen.frame(&mut r, &gpu, &w, &view);
    }
    assert!(r.stats.still);
    patch(
        &mut w,
        json!({"op": "patch", "entity": "ball", "component": "Transform", "value": {"translation": [0.3, 1, 0]}}),
    );
    screen.frame(&mut r, &gpu, &w, &view);
    assert!(!r.stats.still && !r.stats.settled && r.stats.draw_calls > 0, "a moved mesh: {:?}", r.stats);
    let moved = screen.read(&gpu);
    assert_ne!(moved, kept, "the moved ball shows");
    // ...the camera turning...
    for _ in 0..3 {
        screen.frame(&mut r, &gpu, &w, &view);
    }
    assert!(r.stats.still);
    let mut turned = view;
    turned.eye.x += 0.2;
    screen.frame(&mut r, &gpu, &w, &turned);
    assert!(!r.stats.still && !r.stats.settled, "a turned camera: {:?}", r.stats);
    // ...a light changing...
    for _ in 0..3 {
        screen.frame(&mut r, &gpu, &w, &turned);
    }
    assert!(r.stats.still);
    patch(&mut w, json!({"op": "patch", "entity": "sun", "component": "Light", "value": {"intensity": 2.0}}));
    screen.frame(&mut r, &gpu, &w, &turned);
    assert!(!r.stats.still, "a changed light: {:?}", r.stats);
    // ...or the environment.
    for _ in 0..3 {
        screen.frame(&mut r, &gpu, &w, &turned);
    }
    assert!(r.stats.still);
    patch(
        &mut w,
        json!({"op": "patch", "entity": "env", "component": "Environment", "value": {"ambient_intensity": 0.5}}),
    );
    screen.frame(&mut r, &gpu, &w, &turned);
    assert!(!r.stats.still, "a changed environment: {:?}", r.stats);
}

#[test]
fn still_frames_off_draws_every_frame_whole() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = garden();
    patch(
        &mut w,
        json!({"op": "patch", "entity": "env", "component": "Environment", "value": {"still_frames": false}}),
    );
    let view = camera();
    let screen = Screen::new(&gpu);
    for _ in 0..5 {
        screen.frame(&mut r, &gpu, &w, &view);
        assert!(!r.stats.still && r.stats.draw_calls > 0, "{:?}", r.stats);
    }
    // And the renderer's own switch, for a host that measures.
    let w = garden();
    r.set_still_frames(false);
    for _ in 0..5 {
        screen.frame(&mut r, &gpu, &w, &view);
        assert!(!r.stats.still, "{:?}", r.stats);
    }
}

/// A still view over rippling water: the garden of `garden()` with a pool before the ball, one
/// sample a pixel, so only the water's clock moves from frame to frame.
fn pond() -> World {
    let mut w = garden();
    patch(&mut w, json!({"op": "patch", "entity": "env", "component": "Environment", "value": {"edge_samples": 1}}));
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "pool", "components": {"Transform": {"translation": [0, 0.02, 2.0]},
            "MeshRenderer": {"mesh": {"shape": "plane", "size": [4, 3]}, "material": {"base_color": [0.03, 0.04, 0.05, 1], "roughness": 0.2}},
            "Reflection": {"strength": 0.8, "ripple": 1.0, "resolution": 0.5}}},
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn at_time(w: &mut World, t: f64) {
    w.insert_resource(velay_core::Time { tick: (t * 60.0) as u64, dt: 1.0 / 60.0, elapsed: t });
}

#[test]
fn rippling_water_alone_redraws_only_the_water_and_is_the_same_to_the_pixel() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = pond();
    let view = camera();
    let screen = Screen::new(&gpu);

    // The first frame draws it all, the second (only the clock moved) keeps the scene under the
    // water, and from the third on only the water is drawn.
    for (i, t) in [1.0, 1.1, 1.2, 1.3].into_iter().enumerate() {
        at_time(&mut w, t);
        screen.frame(&mut r, &gpu, &w, &view);
        assert!(!r.stats.still, "the clock moves every frame: {:?}", r.stats);
        assert_eq!(r.stats.calm, i >= 2, "frame {i}: {:?}", r.stats);
    }
    assert!(r.stats.settled);
    assert_eq!((r.stats.mirror_draw_calls, r.stats.shadow_passes), (0, 0), "{:?}", r.stats);
    assert!(r.stats.draw_calls >= 1 && r.stats.draw_calls <= 2, "the water alone: {:?}", r.stats);
    let calm = screen.read(&gpu);

    // The same frame drawn whole.
    let whole = r.capture(&gpu, &w, &view, W, H).unwrap();
    calm.save(out_dir().join("calm_water.png")).unwrap();
    whole.save(out_dir().join("calm_whole.png")).unwrap();
    let differ = calm.pixels().zip(whole.pixels()).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "a calm frame must match a whole one to the pixel ({differ} pixels differ)");
    // The water did move between the frames: the clock reaches the picture. (A capture forgets
    // what was kept, so two frames go by before the next calm one.)
    for t in [2.5, 2.6, 2.7] {
        at_time(&mut w, t);
        screen.frame(&mut r, &gpu, &w, &view);
    }
    assert!(r.stats.calm, "{:?}", r.stats);
    assert_ne!(screen.read(&gpu), calm, "the ripples move");

    // A mesh moving draws it all again, and the frame after keeps the new scene.
    patch(
        &mut w,
        json!({"op": "patch", "entity": "ball", "component": "Transform", "value": {"translation": [0.3, 1, 0]}}),
    );
    at_time(&mut w, 2.8);
    screen.frame(&mut r, &gpu, &w, &view);
    assert!(!r.stats.calm && !r.stats.settled && r.stats.mirror_draw_calls > 0, "a moved mesh: {:?}", r.stats);
    for t in [2.9, 3.0] {
        at_time(&mut w, t);
        screen.frame(&mut r, &gpu, &w, &view);
    }
    assert!(r.stats.calm, "{:?}", r.stats);
    let moved = screen.read(&gpu);
    let whole = r.capture(&gpu, &w, &view, W, H).unwrap();
    let differ = moved.pixels().zip(whole.pixels()).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "after a change, the calm frames show the new scene ({differ} pixels differ)");

    // With the clock still too, the scene is kept whole as before.
    for _ in 0..3 {
        screen.frame(&mut r, &gpu, &w, &view);
    }
    assert!(r.stats.still, "{:?}", r.stats);
}

/// A plant in still air is as still as a stone, with the sun in the air as well; once the wind
/// blows every frame is drawn, its shadow too, and when it drops the view is kept again.
#[test]
fn a_view_is_still_until_the_wind_blows() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let mut w = garden();
    patch(&mut w, json!({"op": "set", "entity": "ball", "component": "Sway", "value": {}}));
    let air = |strength: f32, clock: f32| {
        json!({"op": "patch", "entity": "env", "component": "Environment",
            "value": {"light_shafts": 0.4, "wind": {"strength": strength, "clock": clock}}})
    };
    let view = camera();
    let screen = Screen::new(&gpu);
    patch(&mut w, air(0.0, 0.0));
    screen.frame(&mut r, &gpu, &w, &view);
    let drawn = screen.read(&gpu);
    screen.frame(&mut r, &gpu, &w, &view);
    screen.frame(&mut r, &gpu, &w, &view);
    assert!(r.stats.still, "{:?}", r.stats);
    assert_eq!(screen.read(&gpu).as_raw(), drawn.as_raw(), "the kept scene has its shafts, once");
    for t in 1..4 {
        patch(&mut w, air(1.0, t as f32 * 0.1));
        screen.frame(&mut r, &gpu, &w, &view);
        assert!(!r.stats.still && r.stats.shadow_passes > 0, "{:?}", r.stats);
    }
    patch(&mut w, air(0.0, 0.3));
    for _ in 0..3 {
        screen.frame(&mut r, &gpu, &w, &view);
    }
    assert!(r.stats.still, "{:?}", r.stats);
}

/// Mist drifts over a view at rest without the view being drawn again: the scene is copied back,
/// and the frame is the same to the pixel as one drawn whole. It is never `unchanged` while it
/// drifts.
#[test]
fn mist_drifts_over_a_kept_scene() {
    let Some(gpu) = gpu() else { return };
    let mut w = garden();
    patch(&mut w, json!({"op": "despawn", "entity": "motes"}));
    patch(
        &mut w,
        json!({"op": "patch", "entity": "env", "component": "Environment",
        "value": {"mist": {"density": 0.3, "depth": 1.0, "breadth": 5.0, "drift": [1.0, 0.0]}}}),
    );
    let (screen, view) = (Screen::new(&gpu), camera());
    let mut kept = Renderer::new(&gpu);
    let mut frames = Vec::new();
    for k in 0..5 {
        at_time(&mut w, k as f64 * 2.0);
        screen.frame(&mut kept, &gpu, &w, &view);
        assert_eq!(kept.stats.still, k >= 2, "frame {k}");
        assert!(!kept.stats.unchanged, "frame {k}: the mist moved");
        frames.push(screen.read(&gpu));
    }
    assert!(frames[3] != frames[4], "the mist drifts");
    let mut whole = Renderer::new(&gpu);
    screen.frame(&mut whole, &gpu, &w, &view);
    assert!(!whole.stats.still);
    assert!(screen.read(&gpu) == frames[4], "a frame over the kept scene is the frame drawn whole");
}

/// Glass (`UiPanel.liquid`) over a scene that is kept: every frame that reuses the scene shows
/// the same picture through it, and when the glass or the scene changes, neither shows an old one.
#[test]
fn glass_over_a_kept_scene_never_shows_an_old_picture() {
    let Some(gpu) = gpu() else { return };
    let (screen, view) = (Screen::new(&gpu), camera());
    let mut w = garden();
    patch(&mut w, json!({"op": "despawn", "entity": "motes"}));
    patch(
        &mut w,
        json!({"op": "spawn", "name": "glass", "components": {"UiPanel": {"size": [400, 240], "corner_radius": 22,
        "color": [0.1, 0.1, 0.1, 0.4], "border_color": [0.95, 0.78, 0.4, 0.6], "liquid": 1.0, "gild": 1.0, "border_width": 2.0}}}),
    );
    let mut r = Renderer::new(&gpu);
    let fresh = |w: &World| {
        let mut r = Renderer::new(&gpu);
        screen.frame(&mut r, &gpu, w, &view);
        screen.read(&gpu)
    };
    let first = fresh(&w);
    for frame in 1..7 {
        screen.frame(&mut r, &gpu, &w, &view);
        assert!(screen.read(&gpu).as_raw() == first.as_raw(), "frame {frame} differs");
    }
    assert!(r.stats.scene_unchanged && r.stats.unchanged, "the frame was held");
    // The pointer arrives on the glass over the kept scene; then the scene moves under it.
    for op in [
        json!({"op": "patch", "entity": "glass", "component": "UiPanel", "value": {"liquid_flow": 0.4}}),
        json!({"op": "patch", "entity": "ball", "component": "Transform", "value": {"translation": [0.8, 1, 0]}}),
    ] {
        patch(&mut w, op);
        screen.frame(&mut r, &gpu, &w, &view);
        assert!(screen.read(&gpu).as_raw() == fresh(&w).as_raw(), "an old picture shows");
    }
}

#[test]
fn a_cookie_saved_again_shows_in_a_still_view() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("still_cookie");
    std::fs::create_dir_all(&dir).unwrap();
    let paint = |v: u8| RgbaImage::from_pixel(8, 8, image::Rgba([v, v, v, 255])).save(dir.join("pane.png")).unwrap();
    paint(255);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir.clone());
    let mut w = garden();
    patch(&mut w, json!({"op": "patch", "entity": "sun", "component": "Light", "value": {"cookie": "pane.png"}}));
    let (view, screen) = (camera(), Screen::new(&gpu));
    for _ in 0..3 {
        screen.frame(&mut r, &gpu, &w, &view);
    }
    assert!(r.stats.still, "{:?}", r.stats);
    let lit = screen.read(&gpu);
    std::thread::sleep(std::time::Duration::from_millis(20));
    paint(0);
    screen.frame(&mut r, &gpu, &w, &view);
    assert!(!r.stats.still, "{:?}", r.stats);
    assert_ne!(screen.read(&gpu), lit);
}
