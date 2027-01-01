//! What is compiled is kept between runs: the next one makes its pipelines ahead of time.

use glam::Vec3;
use velay_core::{Light, Material, MeshRenderer, Primitive, Transform, World};
use velay_render::{Gpu, Renderer, View};

fn scene() -> World {
    let mut w = World::new();
    let sun = w.spawn();
    w.insert(sun, Light::default());
    w.insert(sun, Transform::default().with_rotation(glam::Quat::from_rotation_x(-0.8)));
    let cube = w.spawn();
    w.insert(cube, Transform::default());
    w.insert(cube, MeshRenderer::new(Primitive::Cube { size: [1.0; 3] }, Material::color(0.8, 0.3, 0.2)));
    w
}

#[test]
fn a_second_run_makes_its_pipelines_ahead() {
    let Ok(first) = Gpu::headless() else { return };
    let folder = std::env::temp_dir().join(format!("velay_kept_run_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let view = View::look_at(Vec3::new(1.0, 2.0, 4.0), Vec3::ZERO, 50.0);
    first.keep_compiled(&folder);
    let mut r = Renderer::new(&first);
    assert_eq!(r.warming(), 0, "the first run knows of nothing");
    let before = r.capture(&first, &scene(), &view, 96, 64).unwrap();
    assert!(r.stats.pipelines_built > 0);
    drop(r);
    let list = folder.join("pipelines.json");
    assert!(list.exists());
    let store = std::fs::read_dir(&folder).unwrap().count() - 1;
    assert_eq!(store > 0, first.device.features().contains(wgpu::Features::PIPELINE_CACHE), "the driver's own");

    // The next run has them in hand, and its picture is the same.
    let second = Gpu::headless().unwrap();
    second.keep_compiled(&folder);
    let mut r = Renderer::new(&second);
    let after = r.capture(&second, &scene(), &view, 96, 64).unwrap();
    assert_eq!(r.stats.pipelines_built, 0, "all of them were made ahead");
    assert_eq!(before.as_raw(), after.as_raw());
    assert_eq!(r.warming(), 0);
    drop(r);

    // So has one on another machine, from the list alone.
    let mut r = Renderer::new(&second);
    assert!(r.warm(&second, &list, None) > 0);
    r.capture(&second, &scene(), &view, 96, 64).unwrap();
    assert_eq!(r.stats.pipelines_built, 0);

    // One that no device can make is left out, and nothing else with it.
    let mut wild: serde_json::Value = serde_json::from_slice(&std::fs::read(&list).unwrap()).unwrap();
    let mut odd = wild["pipelines"][0].clone();
    odd["frame"] = (0x7f_ffff & !17).into();
    wild["pipelines"].as_array_mut().unwrap().insert(0, odd);
    std::fs::write(&list, wild.to_string()).unwrap();
    let mut r = Renderer::new(&second);
    assert!(r.warm(&second, &list, None) > 0);
    r.capture(&second, &scene(), &view, 96, 64).unwrap();
    assert_eq!(r.stats.pipelines_built, 0);

    // A list that is nonsense, or asks for what no device has, costs nothing but itself.
    std::fs::write(&list, "nonsense").unwrap();
    assert_eq!(Renderer::new(&second).warm(&second, &list, None), 0);
    std::fs::remove_dir_all(&folder).unwrap();
}
