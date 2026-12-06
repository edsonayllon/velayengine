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
    fn an_app_icon_is_written_without_an_alpha_channel() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("Assets.xcassets/AppIcon.appiconset/icon-1024.png");
        write_opaque_icon(tmp.path(), &ExportConfig::default(), 64, &path).unwrap();
        let img = image::open(&path).unwrap();
        assert_eq!(img.color(), image::ColorType::Rgb8, "the App Store turns away an icon with an alpha channel");
        assert_eq!((img.width(), img.height()), (64, 64));
    }

    #[test]
    fn default_icon_is_opaque() {
        let img = default_icon(64);
        assert!(img.pixels().all(|p| p[3] == 255));
    }
}
