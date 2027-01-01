mod common;

use common::*;
use glam::{Quat, Vec3};
use serde_json::json;
use std::io::Write;
use velay_core::{Op, World, ops::apply_batch};
use velay_render::{Renderer, View};

const SH_C0: f32 = 0.282_094_8;

struct TestSplat {
    pos: Vec3,
    rgb: [f32; 3],
    opacity: f32,
    scale: Vec3,
    rot: Quat,
}

/// A rainbow torus of elongated splats around a filled sphere: ~4k splats.
fn cloud() -> Vec<TestSplat> {
    let mut out = Vec::new();
    let mut seed = 1u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32
    };
    for i in 0..2400 {
        let a = i as f32 / 2400.0 * std::f32::consts::TAU;
        let b = rnd() * std::f32::consts::TAU;
        let (r, tube) = (1.0, 0.18);
        let pos = Vec3::new((r + tube * b.cos()) * a.cos(), tube * b.sin(), (r + tube * b.cos()) * a.sin());
        let hue = a / std::f32::consts::TAU;
        let h = hue * std::f32::consts::TAU;
        let rgb = [0.5 + 0.5 * h.cos(), 0.5 + 0.5 * (h + 2.09).cos(), 0.5 + 0.5 * (h + 4.19).cos()];
        // Stretched along the ring's tangent.
        let rot = Quat::from_rotation_y(-a);
        out.push(TestSplat { pos, rgb, opacity: 0.9, scale: Vec3::new(0.02, 0.03, 0.07), rot });
    }
    for _ in 0..1600 {
        let d = Vec3::new(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize_or(Vec3::Y);
        let pos = d * 0.45 * rnd().cbrt();
        out.push(TestSplat {
            pos,
            rgb: [0.95, 0.85, 0.6],
            opacity: 0.6,
            scale: Vec3::splat(0.05),
            rot: Quat::IDENTITY,
        });
    }
    out
}

fn write_ply(path: &std::path::Path, splats: &[TestSplat]) {
    let mut f = std::fs::File::create(path).unwrap();
    let mut header = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\n", splats.len());
    let mut props = vec!["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    for k in 0..9 {
        props.push(format!("f_rest_{k}"));
    }
    props.extend(["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"].map(String::from));
    for p in &props {
        header += &format!("property float {p}\n");
    }
    header += "end_header\n";
    f.write_all(header.as_bytes()).unwrap();
    for s in splats {
        let logit = (s.opacity / (1.0 - s.opacity)).ln();
        let mut v = vec![s.pos.x, s.pos.y, s.pos.z, 0.0, 0.0, 0.0];
        v.extend(s.rgb.map(|c| (c - 0.5) / SH_C0));
        v.extend([0.0; 9]);
        v.push(logit);
        v.extend(s.scale.to_array().map(f32::ln));
        v.extend([s.rot.w, s.rot.x, s.rot.y, s.rot.z]);
        f.write_all(bytemuck::cast_slice(&v)).unwrap();
    }
}

/// Encodes version 2 `.spz` as Niantic's packer does (positions 24-bit fixed point, colors as
/// scaled SH DC, log scales in 1/16 steps, rotation xyz with w implied).
fn write_spz(path: &std::path::Path, splats: &[TestSplat]) {
    let n = splats.len();
    let frac = 12u8;
    let mut raw = Vec::new();
    for v in [0x5053_474eu32, 2, n as u32] {
        raw.extend(v.to_le_bytes());
    }
    raw.extend([0u8, frac, 0, 0]);
    for s in splats {
        for c in s.pos.to_array() {
            let fixed = (c * (1 << frac) as f32).round() as i32;
            raw.extend(&fixed.to_le_bytes()[..3]);
        }
    }
    raw.extend(splats.iter().map(|s| (s.opacity * 255.0).round() as u8));
    for s in splats {
        raw.extend(s.rgb.map(|c| (((c - 0.5) / SH_C0 * 0.15 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8));
    }
    for s in splats {
        raw.extend(s.scale.to_array().map(|c| ((c.ln() + 10.0) * 16.0).round().clamp(0.0, 255.0) as u8));
    }
    for s in splats {
        let q = if s.rot.w < 0.0 { -s.rot } else { s.rot };
        raw.extend([q.x, q.y, q.z].map(|c| ((c + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8));
    }
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz.write_all(&raw).unwrap();
    std::fs::write(path, gz.finish().unwrap()).unwrap();
}

fn scene(asset: &str) -> World {
    let ops = json!([
        {"op": "spawn", "name": "env", "components": {"Environment": {"sky_zenith": [0.08, 0.09, 0.13], "sky_horizon": [0.25, 0.22, 0.2], "ground": [0.05, 0.04, 0.03]}}},
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 4.0}, "Transform": {"rotation": [-40, 30, 0]}}},
        {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [10, 10]}, "material": {"base_color": [0.2, 0.18, 0.15, 1]}}}},
        {"op": "spawn", "name": "cloud", "components": {"Transform": {"translation": [0, 1.1, 0], "rotation": [20, 0, 0]}, "Splat": {"asset": asset}}},
        // In front of the cloud's right half: must hide the splats behind it.
        {"op": "spawn", "name": "blocker", "components": {"Transform": {"translation": [0.9, 0.6, 1.4]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.6, 1.2, 0.3]}, "material": {"base_color": [0.15, 0.3, 0.7, 1]}}}},
        {"op": "spawn", "name": "camera", "components": {"Transform": {"translation": [0.0, 1.6, 3.6], "rotation": [-8, 0, 0]}, "Camera": {"fov_y_deg": 50}}},
    ]);
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

#[test]
fn ply_and_spz_splats_composite_with_meshes() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("splat_project");
    std::fs::create_dir_all(dir.join("splats")).unwrap();
    let c = cloud();
    write_ply(&dir.join("splats/ring.ply"), &c);
    write_spz(&dir.join("splats/ring.spz"), &c);

    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let mut frames = Vec::new();
    for name in ["ring.ply", "ring.spz"] {
        let w = scene(&format!("splats/{name}"));
        let img = r.capture(&gpu, &w, &View::for_world(&w), 800, 500).unwrap();
        let out = out_dir().join(format!("splats_{}.png", name.replace('.', "_")));
        img.save(&out).unwrap();
        eprintln!("wrote {} {:?}", out.display(), r.stats);
        assert!(r.stats.splats > 3000, "{:?}", r.stats);
        assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
        frames.push(img);
    }
    // The two encodings of the same cloud render nearly alike.
    let (a, b) = (&frames[0], &frames[1]);
    let diff: f64 = a
        .pixels()
        .zip(b.pixels())
        .map(|(x, y)| (0..3).map(|k| (x.0[k] as f64 - y.0[k] as f64).abs()).sum::<f64>())
        .sum::<f64>()
        / (a.width() * a.height()) as f64;
    assert!(diff < 6.0, "ply and spz renders differ by {diff:.2} per pixel");

    // Missing splat files are reported.
    let w = scene("splats/missing.ply");
    r.capture(&gpu, &w, &View::for_world(&w), 160, 100).unwrap();
    assert!(r.asset_errors().iter().any(|e| e.contains("splats/missing.ply")));
}

#[test]
fn true_colours_come_out_as_painted_through_every_tone_curve() {
    let Some(gpu) = gpu() else { return };
    let dir = out_dir().join("splat_tones");
    std::fs::create_dir_all(&dir).unwrap();
    // A wall of opaque splats in three colours.
    let colors = [[0.7, 0.3, 0.2], [0.25, 0.5, 0.35], [0.5, 0.5, 0.5]];
    let wall: Vec<TestSplat> = (0..900)
        .map(|i| TestSplat {
            pos: Vec3::new((i % 30) as f32 * 0.1 - 1.45, (i / 30) as f32 * 0.1 - 1.45, 0.0),
            rgb: colors[i % 30 / 10],
            opacity: 0.999,
            scale: Vec3::splat(0.08),
            rot: Quat::IDENTITY,
        })
        .collect();
    write_ply(&dir.join("wall.ply"), &wall);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(dir);
    let v = View::look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 45.0);
    let mut take = |tone: &str, exposure: f32| {
        let w = world_of(json!([
            {"op": "spawn", "name": "env", "components": {"Environment": {"bloom": 0.0, "fog_density": 0.0, "exposure": exposure, "film": {"tone": tone}}}},
            {"op": "spawn", "name": "wall", "components": {"Splat": {"asset": "wall.ply"}}},
        ]));
        let img = r.capture(&gpu, &w, &v, 240, 240).unwrap();
        [40, 118, 196].map(|x| mean(&img, [x, 100, x + 6, 140]))
    };
    let want = take("neutral", 1.0);
    assert!(want[0][0] > want[0][2] + 50.0, "{want:?}");
    for tone in ["neutral", "aces", "agx", "filmic", "linear"] {
        for exposure in [1.0, 2.5] {
            let got = take(tone, exposure);
            let off = got.iter().flatten().zip(want.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(off < 4.0, "{tone} at {exposure}: {got:?} for {want:?}");
        }
    }
}

/// Splats leave no depth, and still water behind them doesn't cover them.
#[test]
fn a_cloud_before_water_stays_before_it() {
    let Some(gpu) = gpu() else { return };
    let ply = out_dir().join("water_cloud.ply");
    write_ply(&ply, &cloud());
    let mut r = Renderer::new(&gpu);
    let view = View::look_at(Vec3::new(0.0, 4.0, 4.0), Vec3::new(0.0, 0.8, 0.0), 45.0);
    let mut shot = |water: bool, splat: bool, y: f32| {
        let w = world_of(json!([
            {"op": "spawn", "components": {"Environment": {"bloom": 0}}},
            {"op": "spawn", "components": {"Transform": {}, "WaterBody": {"size": [30, 30], "waves": {"height": 0}, "ripples": 0, "visible": water}}},
            {"op": "spawn", "components": {"Transform": {"translation": [0, y, 0]}, "Splat": {"asset": ply.to_str().unwrap(), "opacity": if splat { 1.0 } else { 0.0 }}}},
        ]));
        r.capture(&gpu, &w, &view, 240, 160).unwrap()
    };
    // The middle ball, near enough solid: the same with water behind it as with none.
    let mid = |img: &image::RgbaImage| {
        let p = img.get_pixel(120, 80);
        [p[0] as i32, p[1] as i32, p[2] as i32]
    };
    let (over, dry, bare) = (mid(&shot(true, true, 0.8)), mid(&shot(false, true, 0.8)), mid(&shot(true, false, 0.8)));
    assert!((0..3).all(|c| (over[c] - dry[c]).abs() < 12), "{over:?} over water, {dry:?} over none");
    assert!(over[0] > bare[0] + 60, "{over:?} against the bare water's {bare:?}");
}
