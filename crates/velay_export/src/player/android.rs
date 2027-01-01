//! Android: the project ships as APK assets (`assets/project/...`), which aren't files. On
//! first launch of each build they're copied to the app's internal storage so the rest of the
//! player (and audio, which streams from paths) works the same as on desktop. Links the activity
//! was opened with are read here too.

use super::AndroidApp;
use crate::bundle::{MANIFEST, PROJECT_DIR};
use anyhow::{Context, Result};
use std::ffi::CString;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use velay_platform::java;
use web_time::Instant;

fn read_asset(app: &AndroidApp, path: &str) -> Result<Vec<u8>> {
    let c = CString::new(path)?;
    let mut asset = app.asset_manager().open(&c).with_context(|| format!("APK asset {path} is missing"))?;
    let mut buf = Vec::new();
    asset.read_to_end(&mut buf)?;
    Ok(buf)
}

/// The running activity, as [`started`] was given it (a global reference, kept as a number).
static ACTIVITY: AtomicUsize = AtomicUsize::new(0);
/// Whether the game hears of links ([`watch_links`]).
static LINKS: AtomicBool = AtomicBool::new(false);

/// Remembers the activity the game runs in, for the calls that are made on it.
pub fn started(app: &AndroidApp) {
    ACTIVITY.store(app.activity_as_ptr() as usize, Ordering::Release);
}

/// Hands the game every link its activity is opened with from now on (`export.links`), the one it
/// was launched with first.
pub fn watch_links() {
    LINKS.store(true, Ordering::Release);
}

/// Puts the game behind whatever was open before it, as the phone's own Back does at an app's
/// first screen.
pub fn step_aside() {
    let activity = ACTIVITY.load(Ordering::Acquire) as jni_sys::jobject;
    if activity.is_null() {
        return;
    }
    let done = java::with(|j| j.ask(activity, "moveTaskToBack", "(Z)Z", &[jni_sys::jvalue { z: 1 }]));
    if let Err(e) = done {
        log::warn!("the game couldn't step aside: {e}");
    }
}

/// Looks, at most twice a second, whether the activity was opened with a link, and queues it. A
/// link tapped while the game runs arrives as the activity's new intent (`VelayActivity`).
pub fn poll_links() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let activity = ACTIVITY.load(Ordering::Acquire) as jni_sys::jobject;
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if activity.is_null() || !LINKS.load(Ordering::Acquire) || last.is_some_and(|t| t.elapsed().as_millis() < 500) {
        return;
    }
    *last = Some(Instant::now());
    let read = java::with(|j| {
        let intent = j.call(activity, "getIntent", "()Landroid/content/Intent;", &[])?;
        if intent.is_null() {
            return Ok(String::new());
        }
        let link = j.text(j.call(intent, "getDataString", "()Ljava/lang/String;", &[])?);
        if !link.is_empty() {
            // Taken: the same intent is there again after the next look.
            let none = [jni_sys::jvalue { l: std::ptr::null_mut() }];
            j.call(intent, "setData", "(Landroid/net/Uri;)Landroid/content/Intent;", &none)?;
        }
        Ok(link)
    });
    match read {
        Ok(link) => super::links::push(link),
        Err(e) => log::warn!("the link the game was opened with couldn't be read: {e}"),
    }
}

/// Android's own touch for a `haptic` event's style (`VibrationEffect.createPredefined`).
fn effect(style: &str) -> i32 {
    match style {
        "light" | "soft" | "selection" => 2,  // EFFECT_TICK
        "heavy" => 5,                         // EFFECT_HEAVY_CLICK
        "success" | "warning" | "error" => 1, // EFFECT_DOUBLE_CLICK
        _ => 0,                               // EFFECT_CLICK
    }
}

/// Taps the phone for a button's press (with `buttons`, [`velay_core::UiSettings::haptics`]) and
/// for the game's own `haptic {style}` events. A device without a motor does nothing.
pub fn feel(kind: &str, data: &serde_json::Value, buttons: bool) {
    let style = match kind {
        "ui_click" if buttons => "light",
        "haptic" => data["style"].as_str().unwrap_or("medium"),
        _ => return,
    };
    let done = java::with(|j| {
        let name = [jni_sys::jvalue { l: j.string("vibrator")? }];
        let motor = j.call(java::context(), "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;", &name)?;
        let class = j.class("android/os/VibrationEffect")?;
        let id = [jni_sys::jvalue { i: effect(style) }];
        let tap = j.call_static(class, "createPredefined", "(I)Landroid/os/VibrationEffect;", &id)?;
        j.run(motor, "vibrate", "(Landroid/os/VibrationEffect;)V", &[jni_sys::jvalue { l: tap }])
    });
    if let Err(e) = done {
        log::warn!("the phone couldn't vibrate: {e}");
    }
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
