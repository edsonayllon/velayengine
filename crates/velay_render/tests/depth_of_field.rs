//! Depth of field (`Camera.depth_of_field`): the subject is left exactly as drawn, what is
//! behind it goes soft, and a small light back there spreads into a disc.

mod common;

use common::*;
use glam::Vec3;
use serde_json::json;
use velay_core::{DepthOfField, Op, ParticleEmitter, Time, Transform, World, ops::apply_batch};
use velay_render::{Renderer, View};

/// A white ball four metres from the camera, and thirty metres behind it a dark wall with a
/// white stripe down it and a small lamp in front of it.
fn stage(edge_samples: u32) -> World {
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {
            "sky_zenith": [0.2, 0.3, 0.5], "sky_horizon": [0.2, 0.3, 0.5], "ground": [0.1, 0.1, 0.1],
            "ambient_intensity": 1.0, "bloom": 0.0, "edge_samples": edge_samples}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 2.0}, "Transform": {"rotation": [-30, 160, 0]}}},
        {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [0, 0, 0]},
            "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 1.0}, "material": {"base_color": [0.9, 0.9, 0.9, 1]}}}},
        {"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [0, 0, -30]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [80, 40, 0.5]}, "material": {"base_color": [0.02, 0.02, 0.02, 1]}}}},
        {"op": "spawn", "name": "stripe", "components": {"Transform": {"translation": [9, 0, -29.5]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [3, 40, 0.5]}, "material": {"base_color": [0.9, 0.9, 0.9, 1]}}}},
        {"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [-9, 4, -29]},
            "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.25}, "material": {"base_color": [1, 1, 1, 1], "emissive": [40, 30, 12]}}}},
    ]))
    .unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

/// The camera four metres in front of the ball, focused on it (or not at all).
fn lens(blur: f32) -> View {
    let mut v = View::look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, 50.0);
    v.depth_of_field = DepthOfField { blur, distance: 4.0, depth: 1.0, samples: 0 };
    v
}

const W: u32 = 480;
const H: u32 = 320;

/// How many pixels in a box are brighter than `level` in red.
fn bright(img: &image::RgbaImage, [x0, y0, x1, y1]: [u32; 4], level: u8) -> u32 {
    let mut n = 0;
    for y in y0..y1 {
        for x in x0..x1 {
            n += (img.get_pixel(x, y).0[0] > level) as u32;
        }
    }
    n
}

/// The steepest step in red between neighbours along a row.
fn steepest(img: &image::RgbaImage, y: u32, x0: u32, x1: u32) -> i32 {
    (x0..x1).map(|x| (img.get_pixel(x + 1, y).0[0] as i32 - img.get_pixel(x, y).0[0] as i32).abs()).max().unwrap()
}

#[test]
fn the_subject_stays_sharp_and_the_background_goes_soft() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    for samples in [4, 2, 1] {
        let world = stage(samples);
        let sharp = r.capture(&gpu, &world, &lens(0.0), W, H).unwrap();
        let soft = r.capture(&gpu, &world, &lens(0.05), W, H).unwrap();
        sharp.save(out_dir().join(format!("dof_off_{samples}.png"))).unwrap();
        soft.save(out_dir().join(format!("dof_on_{samples}.png"))).unwrap();

        // Where the ball is drawn, the picture is the same to the bit, silhouette and all: the
        // ball covers a disc about 86 pixels in radius round the middle of the frame.
        let mut differing = 0;
        for y in 0..H {
            for x in 0..W {
                let (dx, dy) = (x as f32 + 0.5 - W as f32 * 0.5, y as f32 + 0.5 - H as f32 * 0.5);
                if (dx * dx + dy * dy).sqrt() < 84.0 {
                    differing += (sharp.get_pixel(x, y) != soft.get_pixel(x, y)) as u32;
                }
            }
        }
        assert_eq!(differing, 0, "{samples} samples: the subject changed");

        // The stripe's edge on the far wall is a hard step when sharp and a ramp when soft.
        let (hard, ramp) = (steepest(&sharp, 40, 300, 478), steepest(&soft, 40, 300, 478));
        assert!(hard > 50 && ramp < hard / 3, "{samples} samples: the stripe's edge went from {hard} to {ramp}");

        // The lamp is a few bright pixels when sharp and a disc of them when soft.
        let lamp_box = [100, 60, 220, 160];
        let (point, disc) = (bright(&sharp, lamp_box, 200), bright(&soft, lamp_box, 200));
        assert!(point > 0 && disc > point * 3, "{samples} samples: the lamp covered {point} pixels sharp, {disc} soft");

        // The dark wall right beside the ball stays dark: the ball's white hasn't bled out
        // into the blur behind it.
        let beside = soft.get_pixel(W / 2 - 92, H / 2 + 20).0;
        assert!(beside[0] < 60, "{samples} samples: a halo of the subject, {beside:?}");
    }
}

#[test]
fn a_lens_that_is_off_draws_the_same_picture() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let world = stage(4);
    let plain = r.capture(&gpu, &world, &View::look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, 50.0), W, H).unwrap();
    let off = r.capture(&gpu, &world, &lens(0.0), W, H).unwrap();
    assert_eq!(plain.as_raw(), off.as_raw());
    // And a world's own camera carries its lens into the view.
    let mut world = world;
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 0, 4]},
            "Camera": {"fov_y_deg": 50, "depth_of_field": {"blur": 0.05, "distance": 4, "depth": 1}}}},
    ]))
    .unwrap();
    apply_batch(&mut world, &ops).unwrap();
    let view = View::from_world(&world).unwrap();
    assert_eq!(view.depth_of_field, DepthOfField { blur: 0.05, distance: 4.0, depth: 1.0, samples: 0 });
    let soft = r.capture(&gpu, &world, &view, W, H).unwrap();
    assert_ne!(plain.as_raw(), soft.as_raw());
}

#[test]
fn blur_grows_from_the_far_side_of_the_subject_to_the_horizon() {
    let lens = DepthOfField { blur: 0.04, distance: 10.0, depth: 2.0, samples: 0 };
    assert_eq!(lens.blur_at(3.0), 0.0);
    assert_eq!(lens.blur_at(12.0), 0.0);
    assert!((lens.blur_at(24.0) - 0.02).abs() < 1e-6);
    assert!(lens.blur_at(1e6) > 0.0399);
    assert_eq!(DepthOfField::default().blur_at(1e6), 0.0);
    // Off by default, and then it isn't written out.
    assert_eq!(serde_json::to_value(velay_core::Camera::default()).unwrap().get("depth_of_field"), None);
}

/// A black world holding one spark (a particle that doesn't move) `spark_z` metres in front of
/// a camera framed in the left of the screen (and `spark_x` to its right), and, beside it at the
/// same distance, a small lamp.
fn sparks([spark_x, spark_z]: [f32; 2], lamp: bool, color: [f32; 4], blur: f32) -> (World, View) {
    let mut ops = json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {
            "sky_zenith": [0, 0, 0], "sky_horizon": [0, 0, 0], "ground": [0, 0, 0], "ambient_intensity": 0.0, "bloom": 0.0}}},
        {"op": "spawn", "name": "spark", "components": {"Transform": {"translation": [spark_x, 0, -spark_z]},
            "ParticleEmitter": {"max": 1, "burst": true, "lifetime": 100.0, "lifetime_jitter": 0.0, "shape": "point", "speed": [0, 0],
                "gravity": [0, 0, 0], "size": [0.3, 0.3], "color": color, "color_end": color, "lit": false,
                "blend": "additive", "soft": 0.01, "age": 30.0}}},
        {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 0, 0]},
            "Camera": {"fov_y_deg": 40, "frame": [0, 100, 700, 500],
                "depth_of_field": {"blur": blur, "distance": 4, "depth": 1}}}},
    ]);
    if lamp {
        ops.as_array_mut().unwrap().push(json!(
            {"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [1.5, 0, -spark_z]},
                "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.15}, "material": {"base_color": [1, 1, 1, 1], "emissive": [4, 4, 4]}}}}
        ));
    }
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    let view = View::from_world(&w).unwrap();
    (w, view)
}

/// The widest run of pixels at least half as bright as the brightest, over the rows of a box,
/// and the light in the box: the sum of red, taken back from display values to light.
fn blob(img: &image::RgbaImage, [x0, y0, x1, y1]: [u32; 4]) -> (u32, f32) {
    let red = |x, y| img.get_pixel(x, y).0[0] as u32;
    let peak = (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).map(|(x, y)| red(x, y)).max().unwrap();
    let mut widest = 0;
    let mut sum = 0.0;
    for y in y0..y1 {
        widest = widest.max((x0..x1).filter(|&x| peak > 0 && red(x, y) * 2 >= peak).count() as u32);
        sum += (x0..x1).map(|x| (red(x, y) as f32 / 255.0).powf(2.2)).sum::<f32>();
    }
    (widest, sum)
}

#[test]
fn a_particle_behind_the_subject_spreads_into_a_disc_like_a_lamp_there() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let (w, h) = (640, 400);
    // Thirty metres off, behind a subject that ends at five; as bright as the lamp beside it.
    let mut shot = |blur: f32, name: &str| {
        let (world, view) = sparks([-1.5, 30.0], true, [4.0, 4.0, 4.0, 1.0], blur);
        let img = r.capture(&gpu, &world, &view, w, h).unwrap();
        img.save(out_dir().join(format!("dof_spark_{name}.png"))).unwrap();
        img
    };
    let (soft, sharp) = (shot(0.05, "on"), shot(0.0, "off"));
    // The camera's frame puts the middle of its picture left of the screen's: find the two by
    // where their light is, the spark in the left half of it and the lamp in the right.
    let lit: Vec<u32> = (0..w).filter(|&x| (0..h).any(|y| soft.get_pixel(x, y).0[0] > 8)).collect();
    let (first, last) = (*lit.first().expect("something is lit"), *lit.last().unwrap());
    let mid = (first + last) / 2;
    let (spark_soft, _) = blob(&soft, [0, 0, mid, h]);
    let (lamp_soft, _) = blob(&soft, [mid, 0, w, h]);
    let (spark_sharp, _) = blob(&sharp, [0, 0, mid, h]);
    // Out of focus the spark is a disc several times its own width, about as wide as the lamp's.
    assert!(spark_soft > spark_sharp * 2, "the spark went from {spark_sharp} to {spark_soft} pixels wide");
    let ratio = spark_soft as f32 / lamp_soft as f32;
    assert!((0.7..1.4).contains(&ratio), "the spark's disc is {spark_soft} pixels wide and the lamp's {lamp_soft}");
    // Spread wider it is as much fainter, as the lamp is: the two give out the same light for
    // their size (the spark's soft puff covers a little under half its card, and its card may be
    // a third wider or narrower than the lamp), so their discs hold light of the same order.
    // Without the dimming the spark's disc would be some thirty times brighter than the lamp's.
    let light = blob(&soft, [0, 0, mid, h]).1 / blob(&soft, [mid, 0, w, h]).1;
    assert!((0.15..1.3).contains(&light), "the spark's disc holds {light} times the light of the lamp's");
}

#[test]
fn a_particle_in_front_of_the_blur_is_drawn_as_it_was() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    // Three metres off, where a subject four metres away and one deep is still sharp.
    let (world, view) = sparks([0.2, 3.0], false, [0.5, 0.5, 0.5, 1.0], 0.05);
    let on = r.capture(&gpu, &world, &view, 640, 400).unwrap();
    let (world, view) = sparks([0.2, 3.0], false, [0.5, 0.5, 0.5, 1.0], 0.0);
    let off = r.capture(&gpu, &world, &view, 640, 400).unwrap();
    assert!(on.pixels().any(|p| p.0[0] > 20), "the spark is drawn");
    assert_eq!(on.as_raw(), off.as_raw());
}

/// The far spark with a black wall standing `wall_z` metres from the camera and covering it from
/// just left of its middle leftwards. Returns the light of its disc left and right of its middle.
fn half_hidden(r: &mut Renderer, gpu: &velay_render::Gpu, wall_z: Option<f32>, name: &str) -> (f32, f32) {
    let (w, h) = (640, 400);
    let (mut world, view) = sparks([-1.5, 30.0], false, [4.0, 4.0, 4.0, 1.0], 0.05);
    if let Some(z) = wall_z {
        // The spark is seen 0.05 of its distance left of the camera's axis; the wall's right
        // edge stands a little further left than that, at the wall's own distance.
        let edge = -0.055 * z;
        let ops: Vec<Op> = serde_json::from_value(json!([
            {"op": "spawn", "name": "wall", "components": {"Transform": {"translation": [edge - 5.0, 0, -z]},
                "MeshRenderer": {"mesh": {"shape": "cube", "size": [10, 10, 0.2]}, "material": {"base_color": [0, 0, 0, 1]}}}},
        ]))
        .unwrap();
        apply_batch(&mut world, &ops).unwrap();
    }
    let img = r.capture(gpu, &world, &view, w, h).unwrap();
    img.save(out_dir().join(format!("dof_spark_{name}.png"))).unwrap();
    let middle = view.project(w, h, Vec3::new(-1.5, 0.0, -30.0)).unwrap().x as u32;
    (blob(&img, [0, 0, middle - 3, h]).1, blob(&img, [middle + 1, 0, w, h]).1)
}

#[test]
fn what_is_out_of_focus_dims_a_blurred_particle_and_what_is_in_focus_cuts_it() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let (left, right) = half_hidden(&mut r, &gpu, None, "clear");
    assert!(left > 0.0 && (0.6..1.6).contains(&(left / right)), "clear, the disc is whole: {left} and {right}");
    // A wall twenty metres off is as blurred as the spark nearly is: no edge is cut into the
    // disc, which stays whole and gives less light, by how much of it the wall covers.
    let (soft_left, soft_right) = half_hidden(&mut r, &gpu, Some(20.0), "behind_soft");
    assert!(
        (0.6..1.6).contains(&(soft_left / soft_right)),
        "behind a blurred wall the disc is whole: {soft_left} and {soft_right}"
    );
    assert!(soft_right < right * 0.9 && soft_right > right * 0.2, "and dimmer: {soft_right} of {right}");
    // A wall inside the sharp zone hides exactly what is behind it.
    let (sharp_left, sharp_right) = half_hidden(&mut r, &gpu, Some(4.5), "behind_sharp");
    assert!(
        sharp_left == 0.0 && sharp_right > right * 0.5,
        "a sharp wall cuts the disc: {sharp_left} and {sharp_right} of {right}"
    );
}

/// Each eye of a headset has the lens: its picture is the one that eye has on its own.
#[test]
fn both_eyes_of_a_headset_have_the_lens() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu);
    let world = stage(2);
    let eye = |x: f32, blur: f32| {
        let mut v =
            View::from_tangents(Vec3::new(x, 0.0, 4.0), glam::Quat::IDENTITY, [-0.7, 0.7, 0.47, -0.47], 0.1, 100.0);
        v.depth_of_field = DepthOfField { blur, distance: 4.0, depth: 1.0, samples: 16 };
        v
    };
    let views = |blur| [eye(-0.032, blur), eye(0.032, blur)];
    let [sharp, soft] = [0.0, 0.05].map(|b| {
        let v = views(b);
        r.capture_stereo(&gpu, &world, [&v[0], &v[1]], W, H).unwrap()
    });
    for i in 0..2 {
        assert!(steepest(&soft[i], 40, 300, W - 2) * 3 < steepest(&sharp[i], 40, 300, W - 2), "eye {i} is soft behind");
        let alone = r.capture(&gpu, &world, &views(0.05)[i], W, H).unwrap();
        assert!((steepest(&alone, 40, 300, W - 2) - steepest(&soft[i], 40, 300, W - 2)).abs() < 12, "eye {i}");
    }
}

/// The blur laid in the pass that draws the particles is the blur laid in one of its own, which a
/// frame about to be kept has (the second in a row from the same inputs).
#[test]
fn the_blur_is_the_same_whichever_pass_lays_it() {
    let Some(gpu) = gpu() else { return };
    let mut world = stage(2);
    let e = world.spawn();
    world.insert(e, Transform { translation: Vec3::new(0.0, 0.0, -8.0), ..Default::default() });
    world.insert(e, ParticleEmitter { max: 60, ..Default::default() });
    world.insert_resource(Time { tick: 120, dt: 1.0 / 60.0, elapsed: 2.0 });
    let mut r = Renderer::new(&gpu);
    let mut v = View::look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, 45.0);
    v.depth_of_field = DepthOfField { blur: 0.05, distance: 4.0, depth: 1.0, samples: 16 };
    let frames = [(); 3].map(|_| r.capture(&gpu, &world, &v, W, H).unwrap());
    assert!(frames[0] == frames[1] && frames[1] == frames[2]);
    v.depth_of_field.blur = 0.0;
    assert!(r.capture(&gpu, &world, &v, W, H).unwrap() != frames[0]);
}
