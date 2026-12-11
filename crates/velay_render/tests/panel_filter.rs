//! A world panel shrunk on screen, as an XR eye buffer shrinks a menu: its thin strokes must
//! neither shimmer nor thin out. The check another engine uses for the same panels: 1-texel
//! stripes seen two to five texels a pixel render as an even grey (the grey's standard deviation
//! at most 0.1), and that grey is the stripes' average as a 2D canvas takes it, on sRGB-encoded
//! values (about 0.5), not the paler linear-light average (about 0.73).

use glam::{Quat, Vec3};
use velay_core::{Camera, Parent, Transform, UiImage, UiWorld, World};
use velay_render::{Gpu, Renderer, View};

/// The stripes' texture height (and UI units: a world panel lays its UI out 720 units tall).
const TEXELS: f32 = 720.0;

/// A 0.4 m square panel of 1-texel black and white stripes, `distance` ahead of a 512-pixel
/// camera `fov` degrees tall, rendered; returns the middle's mean grey and its standard
/// deviation (0..1).
fn stripes(gpu: &Gpu, distance: f32, fov: f32) -> (f32, f32) {
    let mut w = World::new();
    let cam = w.spawn();
    w.insert(cam, Transform::default());
    w.insert(cam, Camera { fov_y_deg: fov, near: 0.01, far: 10.0, ..Default::default() });
    let panel = w.spawn();
    w.insert(
        panel,
        Transform { translation: Vec3::new(0.0, 0.0, -distance), rotation: Quat::IDENTITY, ..Default::default() },
    );
    w.insert(panel, UiWorld { size: [0.4, 0.4], pixels_per_metre: TEXELS / 0.4, visible: true, tint: [1.0; 4] });
    // An exact picture of the stripes (a UI rectangle 1 unit tall is antialiased to half grey).
    let dir = std::env::temp_dir().join(format!("velay_panel_filter_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = TEXELS as u32;
    image::RgbaImage::from_fn(
        n,
        n,
        |_, y| if y % 2 == 0 { image::Rgba([0, 0, 0, 255]) } else { image::Rgba([255; 4]) },
    )
    .save(dir.join("stripes.png"))
    .unwrap();
    let img = w.spawn();
    w.insert(img, UiImage { texture: "stripes.png".into(), size: [TEXELS, TEXELS], ..Default::default() });
    w.insert(img, Parent { entity: panel });
    let mut r = Renderer::new(gpu);
    r.set_asset_root(dir.clone());
    let view = View::for_world(&w);
    let _ = r.capture(gpu, &w, &view, 512, 512).unwrap();
    let img = r.capture(gpu, &w, &view, 512, 512).unwrap();
    let mut out = Vec::new();
    for y in 236..276 {
        for x in 236..276 {
            let p = img.get_pixel(x, y);
            out.push((0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0);
        }
    }
    let n = out.len() as f32;
    let mean = out.iter().sum::<f32>() / n;
    let var = out.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    (mean, var.sqrt())
}

#[test]
fn thin_stripes_far_off_are_an_even_canvas_grey() {
    let Ok(gpu) = Gpu::headless() else { return };
    // Texels a pixel: 2.31 is what a Quest 3's eye buffer does to a panel at one texel a unit,
    // 3.5 at one and a half.
    for minified in [2.0f32, 2.31, 3.0, 3.5, 5.0] {
        let fov = 60.0f32;
        let pixels_per_metre = 256.0 / (fov.to_radians() / 2.0).tan();
        // 0.4 m spans 720 / minified pixels at this distance.
        let distance = 0.4 * pixels_per_metre / (TEXELS / minified);
        let (mean, spread) = stripes(&gpu, distance, fov);
        eprintln!("minified {minified}: grey {mean:.3}, spread {spread:.3}");
        assert!(spread <= 0.1, "stripes minified {minified}:1 shimmer: spread {spread:.3}");
        assert!((mean - 0.5).abs() < 0.08, "stripes minified {minified}:1 average to {mean:.3}, not the canvas's 0.5");
    }
}
