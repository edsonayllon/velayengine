//! What ships with an exported game: the `project/` folder and the app icon.
//!
//! ```text
//! project/
//!   velay.json       project settings (name, tick rate, export section)
//!   world.json       the trunk world the game starts from
//!   assets/...       everything components refer to by project path
//!   manifest.json    {"files": [...]} so platforms without directory listing (web, Android
//!                    APK assets) know what to fetch or extract
//! ```
//!
//! Dev-only state (`.velay/` op history, server address, `dist/`) never ships.

use crate::config::ExportConfig;
use crate::util;
use anyhow::{Context, Result};
use image::{Rgba, RgbaImage};
use std::path::Path;

/// Name of the bundled project folder inside every build.
pub const PROJECT_DIR: &str = "project";
/// File list written into the bundled project.
pub const MANIFEST: &str = "manifest.json";

/// Copies the shippable parts of the project at `root` into `dest` (which becomes the
/// bundle's `project/`) and writes the manifest. Returns the relative file list.
pub fn stage_project(root: &Path, dest: &Path) -> Result<Vec<String>> {
    util::remove(dest)?;
    std::fs::create_dir_all(dest)?;
    let mut files = Vec::new();
    for f in ["velay.json", "world.json"] {
        if root.join(f).exists() {
            std::fs::copy(root.join(f), dest.join(f)).with_context(|| format!("copying {f}"))?;
            files.push(f.to_string());
        }
    }
    if root.join("assets").is_dir() {
        let hidden = |n: &str| n.starts_with('.');
        for f in util::copy_tree(&root.join("assets"), &dest.join("assets"), &hidden)? {
            files.push(format!("assets/{f}"));
        }
        for path in &ExportConfig::load(root)?.leave_out {
            let path = path.trim_end_matches('/');
            let named = |f: &String| f.strip_prefix(path).is_some_and(|r| r.is_empty() || r.starts_with('/'));
            let before = files.len();
            files.retain(|f| !(path.starts_with("assets/") && named(f)));
            anyhow::ensure!(files.len() < before, "export.leave_out names {path:?}, but assets/ has nothing there");
            util::remove(&dest.join(path))?;
        }
    }
    // A content stamp, so players that unpack the project (Android) notice a new build.
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for f in &files {
        std::hash::Hash::hash(f, &mut h);
        std::hash::Hash::hash(&std::fs::read(dest.join(f))?, &mut h);
    }
    let stamp = format!("{:016x}", std::hash::Hasher::finish(&h));
    let manifest = serde_json::json!({ "files": files, "stamp": stamp });
    util::write(&dest.join(MANIFEST), serde_json::to_string_pretty(&manifest)?)?;
    Ok(files)
}

/// The app icon at `size`×`size`: the project's `export.icon` PNG if set, otherwise a
/// generated one (a sunrise over a hill in the Velay colours), so builds never lack an icon.
pub fn icon(root: &Path, cfg: &ExportConfig, size: u32) -> Result<RgbaImage> {
    let base = match &cfg.icon {
        Some(p) => {
            let path = root.join(p);
            image::open(&path).with_context(|| format!("export.icon {} is not a PNG", path.display()))?.to_rgba8()
        }
        None => default_icon(1024),
    };
    Ok(image::imageops::resize(&base, size, size, image::imageops::FilterType::Lanczos3))
}

/// Writes the icon as a PNG.
pub fn write_icon(root: &Path, cfg: &ExportConfig, size: u32, path: &Path) -> Result<()> {
    let img = icon(root, cfg, size)?;
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    img.save(path).with_context(|| format!("writing icon {}", path.display()))
}

/// Writes the icon as a PNG with no alpha channel, for an Xcode asset catalog: App Store Connect
/// turns away an app icon whose file has one, even when every pixel in it is opaque. Whatever
/// the icon's own alpha said is dropped, so a see-through icon shows the colour underneath.
pub fn write_opaque_icon(root: &Path, cfg: &ExportConfig, size: u32, path: &Path) -> Result<()> {
    let img = image::DynamicImage::ImageRgba8(icon(root, cfg, size)?).into_rgb8();
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    img.save(path).with_context(|| format!("writing icon {}", path.display()))
}

/// Writes the icon as a Mac shows one: the picture on a rounded plate that takes 824 of 1024
/// points, clear around it (Apple's Mac icon grid). An iPhone rounds a square icon itself; an
/// older macOS draws the file as it is.
pub fn write_mac_icon(root: &Path, cfg: &ExportConfig, size: u32, path: &Path) -> Result<()> {
    let s = size as f32;
    let (margin, radius) = (s * 100.0 / 1024.0, s * 185.4 / 1024.0);
    let plate = icon(root, cfg, ((s - margin * 2.0).round() as u32).max(1))?;
    let half = s * 0.5 - margin;
    let img = RgbaImage::from_fn(size, size, |x, y| {
        let (px, py) = (x as f32 + 0.5 - s * 0.5, y as f32 + 0.5 - s * 0.5);
        // How far the pixel's middle is outside the plate's edge, for one pixel of smoothing.
        let (qx, qy) = (px.abs() - half + radius, py.abs() - half + radius);
        let out = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - radius;
        let at = |v: f32| ((v + half) as u32).min(plate.width() - 1);
        let mut c = *plate.get_pixel(at(px.max(-half)), at(py.max(-half)));
        c[3] = (c[3] as f32 * (0.5 - out).clamp(0.0, 1.0)).round() as u8;
        c
    });
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    img.save(path).with_context(|| format!("writing icon {}", path.display()))
}

/// A procedural icon: warm sky gradient, sun, and a green hill. Opaque (stores reject alpha).
pub fn default_icon(size: u32) -> RgbaImage {
    let s = size as f32;
    RgbaImage::from_fn(size, size, |x, y| {
        let (u, v) = (x as f32 / s, y as f32 / s);
        let sky_top = [0.20, 0.25, 0.55];
        let sky_bot = [0.98, 0.70, 0.45];
        let mut c = lerp3(sky_top, sky_bot, v);
        let sun = ((u - 0.5).powi(2) + (v - 0.55).powi(2)).sqrt();
        if sun < 0.17 {
            c = [1.0, 0.93, 0.70];
        }
        let hill = 0.72 + 0.10 * ((u - 0.5) * 2.2).powi(2);
        if v > hill {
            c = lerp3([0.30, 0.55, 0.30], [0.16, 0.36, 0.20], (v - hill) / (1.0 - hill));
        }
        Rgba([(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8, 255])
    })
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_only_shippable_files() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("p");
        std::fs::create_dir_all(root.join("assets/sub")).unwrap();
        std::fs::create_dir_all(root.join(".velay")).unwrap();
        std::fs::write(root.join("velay.json"), r#"{"name":"t"}"#).unwrap();
        std::fs::write(root.join("world.json"), "{}").unwrap();
        std::fs::write(root.join("assets/sub/a.ogg"), "x").unwrap();
        std::fs::write(root.join("assets/.DS_Store"), "x").unwrap();
        std::fs::write(root.join(".velay/ops.jsonl"), "x").unwrap();
        let dest = tmp.path().join("out/project");
        let files = stage_project(&root, &dest).unwrap();
        assert_eq!(files, vec!["velay.json", "world.json", "assets/sub/a.ogg"]);
        assert!(dest.join(MANIFEST).exists());
        assert!(!dest.join(".velay").exists());
    }

    #[test]
    fn what_a_game_leaves_out_stays_out() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("p");
        for f in ["art/a.png", "art2/b.png", "c.psd", "d.png"] {
            util::write(&root.join("assets").join(f), "x").unwrap();
        }
        let config = |list: &str| format!(r#"{{"name": "t", "export": {{"leave_out": {list}}}}}"#);
        std::fs::write(root.join("velay.json"), config(r#"["assets/art/", "assets/c.psd"]"#)).unwrap();
        let dest = tmp.path().join("out");
        assert_eq!(stage_project(&root, &dest).unwrap(), ["velay.json", "assets/art2/b.png", "assets/d.png"]);
        assert!(!dest.join("assets/art").exists() && !dest.join("assets/c.psd").exists());
        for wrong in [r#"["assets/gone"]"#, r#"["velay.json"]"#, r#"[""]"#] {
            std::fs::write(root.join("velay.json"), config(wrong)).unwrap();
            let error = stage_project(&root, &dest).unwrap_err().to_string();
            assert!(error.contains("leave_out"), "{error}");
        }
    }

    #[test]
    fn an_app_icon_is_written_without_an_alpha_channel() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("Assets.xcassets/AppIcon.appiconset/icon-1024.png");
        write_opaque_icon(tmp.path(), &ExportConfig::default(), 64, &path).unwrap();
        let img = image::open(&path).unwrap();
        assert_eq!(img.color(), image::ColorType::Rgb8, "the App Store turns away an icon with an alpha channel");
        assert_eq!((img.width(), img.height()), (64, 64));
    }

    #[test]
    fn a_mac_icon_stands_on_a_rounded_plate() {
        let tmp = tempfile::tempdir().unwrap();
        for size in [16, 1024] {
            let path = tmp.path().join(format!("{size}.png"));
            write_mac_icon(tmp.path(), &ExportConfig::default(), size, &path).unwrap();
            let img = image::open(&path).unwrap().to_rgba8();
            assert_eq!((img.width(), img.height()), (size, size));
            assert_eq!((img.get_pixel(0, 0)[3], img.get_pixel(size / 2, size / 2)[3]), (0, 255));
        }
        let big = image::open(tmp.path().join("1024.png")).unwrap().to_rgba8();
        assert_eq!((big.get_pixel(98, 512)[3], big.get_pixel(102, 512)[3]), (0, 255), "the plate's side");
        assert_eq!(big.get_pixel(105, 105)[3], 0, "its corner is round");
    }

    #[test]
    fn default_icon_is_opaque() {
        let img = default_icon(64);
        assert!(img.pixels().all(|p| p[3] == 255));
    }
}
