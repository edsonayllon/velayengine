//! Pictures too large to hold whole (`picture.cut`): drawn from their squares they are the picture, near and far, and a
//! game goes on while they come.

mod common;

use common::*;
use glam::Vec3;
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
use std::path::PathBuf;
use velay_core::World;
use velay_render::{Renderer, Sheets, View, cut_picture, wgpu};

const W: u32 = 640;
const H: u32 = 360;
const SIZE: u32 = 6000;

/// A project with a picture 6000 texels wide, as it is and cut: soft colours with a grid of fine lines, and a number of
/// dots in every field that says which it is.
fn project() -> PathBuf {
    static MADE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    MADE.get_or_init(|| {
        let dir = out_dir().join("mosaic_project");
        std::fs::create_dir_all(&dir).unwrap();
        let img = RgbaImage::from_fn(SIZE, SIZE, |x, y| {
            let (i, j) = (x / 100, y / 100);
            let (u, v) = (x % 100, y % 100);
            let dot = (u / 12 + v / 12 * 8) % 9 < (i + j) % 7 && u % 12 < 6 && v % 12 < 6;
            if u < 3 || v < 3 {
                Rgba([30, 30, 40, 255])
            } else if dot {
                Rgba([240, 235, 220, 255])
            } else {
                Rgba([(60 + x / 40) as u8, 90, (60 + y / 40) as u8, 255])
            }
        });
        img.save(dir.join("whole.png")).unwrap();
        cut_picture(&Sheets::find(&dir.join("whole.png")).unwrap(), &dir.join("cut.mosaic")).unwrap();
        dir
    })
    .clone()
}

/// The picture on the ground, 60 m each way: a texel a centimetre.
fn world(texture: &str, env: Value) -> World {
    world_of(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": env}},
        {"op": "spawn", "name": "sun", "components": {
            "Light": {"intensity": 3.0}, "Transform": {"rotation": [-50, 30, 0]}}},
        {"op": "spawn", "name": "ground", "components": {
            "MeshRenderer": {"material": {"texture": texture}},
            "MeshGeometry": {
                "positions": [[-30, 0, -30], [30, 0, -30], [30, 0, 30], [-30, 0, 30]], "normals": [],
                "uvs": [[0, 0], [1, 0], [1, 1], [0, 1]], "indices": [0, 2, 1, 0, 3, 2]}}},
    ]))
}

fn apart(a: &RgbaImage, b: &RgbaImage) -> f32 {
    a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| a.abs_diff(*b) as f32).sum::<f32>() / a.as_raw().len() as f32
}

fn views() -> [(View, &'static str); 3] {
    let at = |eye: [f32; 3], to: [f32; 3]| View::look_at(Vec3::from(eye), Vec3::from(to), 55.0);
    [
        (at([3.0, 1.6, 4.0], [4.0, 0.0, 1.0]), "near"),
        (at([0.0, 4.0, 28.0], [0.0, 0.0, 0.0]), "along"),
        (at([0.0, 60.0, 0.1], [0.0, 0.0, 0.0]), "above"),
    ]
}

#[test]
fn a_cut_picture_looks_as_it_does_whole() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(project());
    for (view, name) in views() {
        let mut shot = |texture: &str| {
            let img = r.capture(&gpu, &world(texture, json!({})), &view, W, H).unwrap();
            let kind = texture.split('.').next().unwrap();
            img.save(out_dir().join(format!("mosaic_{name}_{kind}.png"))).unwrap();
            assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
            (img, r.stats)
        };
        let ((whole, _), (cut, stats)) = (shot("whole.png"), shot("cut.mosaic"));
        eprintln!("{name}: {} apart, {} squares", apart(&whole, &cut), stats.mosaic_squares);
        assert_eq!(stats.mosaic_squares_waiting, 0, "a capture waits for none");
        assert!(apart(&whole, &cut) < 2.0, "{name}: {}", apart(&whole, &cut));
    }
}

#[test]
fn a_game_goes_on_while_they_come() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(project());
    let screen = Screen::new(&gpu, W, H);
    let w = world("cut.mosaic", json!({}));
    let mut squares = 0;
    for (view, name) in views() {
        let begun = std::time::Instant::now();
        loop {
            screen.draw(&mut r, &gpu, &w, &view);
            let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            if r.stats.scene_unchanged {
                break;
            }
            assert!(begun.elapsed().as_secs() < 60, "{name} never comes to rest: {:?}", r.stats);
        }
        let live = screen.read(&gpu);
        let held = r.stats.mosaic_squares;
        assert!(held > 0 && held >= squares, "{name} holds {held}, {squares} before it");
        squares = held;
        let whole = Renderer::new(&gpu);
        let mut whole = whole;
        whole.set_asset_root(project());
        let still = whole.capture(&gpu, &w, &view, W, H).unwrap();
        assert!(apart(&live, &still) < 0.1, "{name}: {}", apart(&live, &still));
    }
}

/// One that lacks a part shows what is coarser there, and one that isn't there says so.
#[test]
fn what_is_missing_is_said() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(project());
    let view = views()[0].0;
    r.capture(&gpu, &world("none.mosaic", json!({})), &view, 64, 64).unwrap();
    assert!(r.asset_errors()[0].contains("none.mosaic"), "{:?}", r.asset_errors());
    let dir = project();
    std::fs::copy(dir.join("cut.mosaic"), dir.join("bare.mosaic")).unwrap();
    std::fs::create_dir_all(dir.join("bare.mosaic.parts")).unwrap();
    std::fs::copy(dir.join("cut.mosaic.parts/overview.png"), dir.join("bare.mosaic.parts/overview.png")).unwrap();
    let img = r.capture(&gpu, &world("bare.mosaic", json!({})), &view, W, H).unwrap();
    let whole = r.capture(&gpu, &world("cut.mosaic", json!({})), &view, W, H).unwrap();
    assert!(apart(&img, &whole) < 30.0, "its overview is drawn: {}", apart(&img, &whole));
}
