//! GPU timing: every pass is timed by stage, and a capture reports its own frame.

mod common;

use common::*;
use serde_json::json;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

fn world(painterly: f32, ssao: f32) -> World {
    let mut w = World::new();
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"painterly": painterly, "bloom": 0.3, "ssao": ssao}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.0}, "Transform": {"rotation": [-40, 35, 0]}}},
        {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}}}},
        {"op": "spawn", "name": "box", "components": {"Transform": {"translation": [0, 0.5, 0]}, "MeshRenderer": {}}},
        {"op": "spawn", "name": "title", "components": {"UiText": {"text": "Timed"}}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [3, 2.5, 5], "rotation": [-20, 30, 0]}, "Camera": {}}},
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    w
}

#[test]
fn a_capture_times_each_stage_of_its_own_frame() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    if !r.gpu_timing() {
        eprintln!("skipping: {} has no timestamp queries", gpu.adapter_name());
        assert_eq!(r.stats.gpu_ms, None);
        return;
    }
    let w = world(0.6, 0.5);
    r.capture(&gpu, &w, &View::for_world(&w), 640, 360).unwrap();
    let g = r.gpu_times().expect("a capture's frame is timed").clone();
    eprintln!("{} on {}", serde_json::to_string(&g).unwrap(), gpu.adapter_name());
    let names: Vec<_> = g.stages.iter().map(|s| s.name).collect();
    assert_eq!(names, ["shadow", "main", "ssao", "bloom", "tonemap", "painterly", "ui"], "{g:?}");
    assert_eq!(g.stages[0].passes, 4, "one shadow pass per cascade");
    assert_eq!(g.stages[5].passes, 5, "painterly: tensor, two blurs, filter, finish");
    assert!(g.frame_ms > 0.0 && g.frame_ms < 1000.0, "{g:?}");
    assert!(g.stages.iter().all(|s| s.ms >= 0.0 && s.ms <= g.frame_ms + 0.01), "{g:?}");
    assert_eq!(g.untimed_passes, 0);
    assert_eq!(r.stats.gpu_ms, Some(g.frame_ms));

    // The next capture reports its own frame: no painterly, no SSAO, so those stages are gone.
    let plain = world(0.0, 0.0);
    r.capture(&gpu, &plain, &View::for_world(&plain), 640, 360).unwrap();
    let names: Vec<_> = r.gpu_times().unwrap().stages.iter().map(|s| s.name).collect();
    assert_eq!(names, ["shadow", "main", "bloom", "tonemap", "ui"]);
}

#[test]
fn windowed_frames_report_a_frame_or_two_late_without_waiting() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    if !r.gpu_timing() {
        return;
    }
    let w = world(0.0, 0.0);
    let view = View::for_world(&w);
    let format = velay_render::wgpu::TextureFormat::Rgba8UnormSrgb;
    let tex = gpu.device.create_texture(&velay_render::wgpu::TextureDescriptor {
        label: None,
        size: velay_render::wgpu::Extent3d { width: 320, height: 180, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: velay_render::wgpu::TextureDimension::D2,
        format,
        usage: velay_render::wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = tex.create_view(&Default::default());
    // More frames than readback slots: the timer must recycle them, never stall or panic.
    for _ in 0..20 {
        r.render(&gpu, &w, &view, &target, format, 320, 180);
        let _ = gpu.device.poll(velay_render::wgpu::PollType::Wait { submission_index: None, timeout: None });
    }
    r.render(&gpu, &w, &view, &target, format, 320, 180);
    assert!(r.stats.gpu_ms.is_some_and(|ms| ms > 0.0), "{:?}", r.stats);

    // With nothing moving, the shadow maps drawn for an earlier frame are kept...
    assert_eq!((r.stats.shadow_passes, r.stats.shadow_draw_calls), (0, 0), "{:?}", r.stats);
    // ...a caster that moves has the maps it falls in drawn again, and only those...
    let mut moved = world(0.0, 0.0);
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "patch", "entity": "box", "component": "Transform", "value": {"translation": [0.5, 0.5, 0]}},
    ]))
    .unwrap();
    apply_batch(&mut moved, &ops).unwrap();
    r.render(&gpu, &moved, &view, &target, format, 320, 180);
    assert!(r.stats.shadow_passes >= 1 && r.stats.shadow_draw_calls >= 1, "{:?}", r.stats);
    r.render(&gpu, &moved, &view, &target, format, 320, 180);
    assert_eq!(r.stats.shadow_passes, 0, "{:?}", r.stats);
    // ...and so does a camera that moves, since the maps are fitted to what it sees.
    let mut turned = view;
    turned.eye.x += 1.0;
    r.render(&gpu, &moved, &turned, &target, format, 320, 180);
    assert!(r.stats.shadow_passes >= 1, "{:?}", r.stats);
    // A capture is a picture by itself: it draws them whatever is kept.
    r.capture(&gpu, &moved, &turned, 320, 180).unwrap();
    assert_eq!(r.stats.shadow_passes, 4, "{:?}", r.stats);
}

/// A window's frames are drawn smaller while they take longer than they may, a capture never.
#[test]
fn a_scene_too_slow_for_its_time_is_drawn_smaller() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    if !r.gpu_timing() {
        return;
    }
    let mut w = velay_core::World::new();
    let ops = serde_json::from_value::<Vec<velay_core::Op>>(serde_json::json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0}}},
        {"op": "spawn", "components": {"Light": {"intensity": 3}, "Transform": {"rotation": [-50, 30, 0]}}},
        {"op": "spawn", "components": {"Transform": {"rotation": [0, 30, 10]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [2, 2, 2]}}}},
    ]))
    .unwrap();
    velay_core::ops::apply_batch(&mut w, &ops).unwrap();
    let v = velay_render::View::look_at(glam::Vec3::new(0.0, 1.0, 5.0), glam::Vec3::ZERO, 45.0);
    let screen = Screen::new(&gpu, 320, 200);
    r.set_still_frames(false);
    let mut last = |w: &velay_core::World| {
        for _ in 0..40 {
            screen.draw(&mut r, &gpu, w, &v);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        (screen.read(&gpu), r.capture(&gpu, w, &v, 320, 200).unwrap())
    };
    let e = w.find("env").unwrap();
    let mut env = w.get::<velay_core::Environment>(e).unwrap();
    let (free, whole) = last(&w);
    env.frame_ms = 1e5;
    w.insert(e, env.clone());
    assert_eq!(last(&w).0.as_raw(), free.as_raw(), "there is time enough");
    env.frame_ms = 1e-3;
    w.insert(e, env);
    let (hurried, shot) = last(&w);
    assert_ne!(hurried.as_raw(), free.as_raw(), "it is drawn smaller");
    assert_eq!(shot.as_raw(), whole.as_raw());
}
