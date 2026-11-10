//! Android: the project ships as APK assets (`assets/project/...`), which aren't files. On
//! first launch of each build they're copied to the app's internal storage so the rest of the
//! player (and audio, which streams from paths) works the same as on desktop.

use super::AndroidApp;
use crate::bundle::{MANIFEST, PROJECT_DIR};
use anyhow::{Context, Result};
use std::ffi::CString;
use std::io::Read;
use std::path::PathBuf;

fn read_asset(app: &AndroidApp, path: &str) -> Result<Vec<u8>> {
    let c = CString::new(path)?;
    let mut asset = app.asset_manager().open(&c).with_context(|| format!("APK asset {path} is missing"))?;
    let mut buf = Vec::new();
    asset.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Copies `assets/project/**` (listed in its manifest) to internal storage; returns the folder.
/// Skips the copy when the manifest is unchanged since the last launch.
pub fn extract_project(app: &AndroidApp) -> Result<PathBuf> {
    let base = app.internal_data_path().context("no internal data path")?;
    let dest = base.join(PROJECT_DIR);
    let manifest = read_asset(app, &format!("{PROJECT_DIR}/{MANIFEST}"))?;
    if std::fs::read(dest.join(MANIFEST)).is_ok_and(|old| old == manifest) {
        return Ok(dest);
    }
    let list: serde_json::Value = serde_json::from_slice(&manifest).context("bad project manifest")?;
    let files = list["files"].as_array().context("manifest has no files")?;
    for f in files.iter().filter_map(|f| f.as_str()) {
        let bytes = read_asset(app, &format!("{PROJECT_DIR}/{f}"))?;
        let out = dest.join(f);
        if let Some(p) = out.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(&out, bytes).with_context(|| format!("writing {}", out.display()))?;
    }
    // The manifest goes last: a crash mid-copy leaves no manifest, so the next launch retries.
    std::fs::write(dest.join(MANIFEST), manifest)?;
    Ok(dest)
}
