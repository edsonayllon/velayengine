//! The `export` section of `velay.json`, with defaults for every field so a fresh project
//! exports without any configuration.
//!
//! ```json
//! {
//!   "name": "Lanterns",
//!   "export": {
//!     "app_id": "com.example.lanterns",
//!     "display_name": "Lanterns",
//!     "version": "1.2.0",
//!     "build": 7,
//!     "icon": "assets/icon.png",
//!     "orientation": "landscape",
//!     "team_id": "ABCDE12345",
//!     "game": { "path": "../lanterns_game", "package": "lanterns_game", "expr": "lanterns_game::GAME" },
//!     "steam_app_id": 480
//!   }
//! }
//! ```

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Screen orientation an exported mobile/handheld build allows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Orientation {
    /// Landscape left and right (the default: games are usually wide).
    #[default]
    Landscape,
    /// Portrait only.
    Portrait,
    /// Any orientation the device supports.
    Any,
}

/// A game crate with its own Rust systems, built into the export instead of the stock game.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GameCrate {
    /// Path to the game crate, relative to the project folder.
    pub path: String,
    /// Package name in that crate's `Cargo.toml`.
    pub package: String,
    /// Rust expression of type `velay_core::Game`, e.g. `my_game::GAME`.
    pub expr: String,
}

impl GameCrate {
    /// The game crate where hot reload looks for it: `<project>/game`, with a `Cargo.toml` and a
    /// `src/lib.rs` that exports `pub const GAME: velay_core::Game`. A project that plays with
    /// its own code in the studio exports with that code without saying so in `velay.json`.
    pub fn conventional(root: &Path) -> Option<GameCrate> {
        let dir = root.join("game");
        if !dir.join("src/lib.rs").is_file() {
            return None;
        }
        let manifest = std::fs::read_to_string(dir.join("Cargo.toml")).ok()?;
        let mut in_package = false;
        let package = manifest.lines().find_map(|raw| {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.starts_with('[') {
                in_package = line == "[package]";
                return None;
            }
            let (k, v) = line.split_once('=')?;
            (in_package && k.trim() == "name").then(|| v.trim().trim_matches('"').to_string())
        })?;
        let expr = format!("{}::GAME", package.replace('-', "_"));
        Some(GameCrate { path: "game".into(), package, expr })
    }
}

/// Export settings read from `velay.json` (`"export": {...}`). Every field has a default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportConfig {
    /// Reverse-DNS bundle / application id (`CFBundleIdentifier`, Android `package`).
    pub app_id: String,
    /// The name people see under the icon and in the title bar.
    pub display_name: String,
    /// Marketing version, `MAJOR.MINOR.PATCH`.
    pub version: String,
    /// Monotonic build number (`CFBundleVersion`, Android `versionCode`).
    pub build: u32,
    /// Square PNG (1024×1024 is best), relative to the project. A generated icon is used if unset.
    pub icon: Option<String>,
    /// PNG shown in the middle of the launch screen on iPhone and iPad (and in a Mac Catalyst
    /// window) until the game has drawn itself, relative to the project: transparent, three of
    /// its pixels to a point (480 is a good width). The ground behind it is the icon's colour at
    /// its corner. Without it the ground is plain; a wheel turns below if the wait is long.
    pub launch_image: Option<String>,
    /// The icon of the `ios` and `visionos` apps, where it differs from `icon` (a headset's
    /// launcher tile isn't an App Store icon).
    pub apple_icon: Option<String>,
    /// Allowed orientation on phones and tablets.
    pub orientation: Orientation,
    /// Allowed orientation on iPad, where it differs from `orientation`: a game that stands
    /// upright on a phone may have room for a wide layout on a tablet turned on its side. None
    /// is `orientation`. Android takes `orientation` on every device.
    pub tablet_orientation: Option<Orientation>,
    /// The Apple developer team that signs builds for devices (its ten-character Team ID, from
    /// the developer account's Membership page). With it, `ios` and `visionos` builds are
    /// signed automatically and install on a device; without it they are built unsigned and
    /// the team is picked in Xcode.
    pub team_id: Option<String>,
    /// Sync the game's `CloudSave` through iCloud on Apple devices: adds the iCloud key-value
    /// entitlement, so the App ID needs the iCloud capability. Without it the game's `CloudSave`
    /// stays on the device.
    pub cloud_save: bool,
    /// A StoreKit configuration file (`.storekit`), relative to the project: the products the
    /// game sells, so purchases can be tried in the simulator and on a device from Xcode without
    /// an App Store Connect record. It is copied beside the Xcode project and set on its scheme.
    pub storekit: Option<String>,
    /// The `ios` Xcode project also builds a Mac app (Mac Catalyst): the same target, bundle id,
    /// purchases and iCloud save, in a window, for the Mac App Store. Apple silicon only.
    pub mac_catalyst: bool,
    /// The most frames a second the game is drawn at on a phone or tablet: 60, or 120 to use a
    /// 120 Hz screen where the device has one. Above 60 the game is also ticked that often on
    /// such a device (`Time::dt` is the display's frame, not 1/60), so its own code has to take
    /// its time steps from `Time` and not from a constant. A device with a 60 Hz screen runs
    /// exactly as it does at 60.
    pub max_fps: u32,
    /// The clock and battery along the top of an iPhone or iPad: hidden, as most games have it, or
    /// shown in dark or light marks over the game. The strip it takes is in `safe_area`.
    pub status_bar: StatusBar,
    /// Whether a phone or headset build may trace rays (`Environment.ray_tracing`) on a device
    /// that can. Off, such a world draws there as on a device that can't. It costs over 100 MB
    /// of memory while the game runs, used or not. Computers trace whenever a world asks.
    pub ray_tracing: bool,
    /// A game crate to build in place of the stock game (`velay::standard_game`).
    pub game: Option<GameCrate>,
    /// Steam App ID for the `steam` target (480 is Valve's public test app, Spacewar).
    pub steam_app_id: Option<u32>,
    /// Meta Horizon Store app id for the `quest` target: turns on the Meta Platform SDK
    /// (entitlement check and in-app purchases).
    pub meta_app_id: Option<String>,
    /// Minimum OS versions: iOS (`ios`), visionOS (`visionos`), macOS (`macos`), Android API (`android_api`).
    pub min_os: MinOs,
    /// Sign-in (`velay_core::Auth`): `apple` (Sign in with Apple) and `game_center` on Apple
    /// devices (each adds its entitlement, so the App ID needs the capability); `google` on
    /// Android 14+ (needs `google_client_id`); both `apple` (needs `apple_services_id`) and
    /// `google` in a browser.
    pub sign_in: Vec<String>,
    /// The game server's OAuth web client id, for Google sign-in on Android and the web (the ID
    /// token is issued for it, so the server can verify it).
    pub google_client_id: Option<String>,
    /// The Services ID registered with Apple for the game's site, for Sign in with Apple on the
    /// web. The page's own address has to be one of its return URLs.
    pub apple_services_id: Option<String>,
    /// Web addresses that open the game (`https://example.com/join/`), each a prefix: someone who
    /// has the game and taps one gets the game, which hears of it as an `open_link` event. On
    /// Apple devices this adds the Associated Domains entitlement, on Android an app link; the
    /// site has to name the app for either (`apple-app-site-association`, `assetlinks.json`).
    pub links: Vec<String>,
    /// Whether an Android build asks for the network. A game that signs in, sells or takes links
    /// does without this; one that only has a server of its own says so here. (Everywhere else an
    /// app may use the network without asking.)
    pub network: bool,
    /// Sell through Google Play on Android (`Store`): ships Google's Play Billing library.
    pub play_billing: bool,
    /// Keep the screen on while the game is played (phones, computers, browsers): for a game that
    /// is watched, or played with few touches.
    pub keep_awake: bool,
    /// Files and folders under `assets/` that stay out of every export: sources, and art the game
    /// keeps but doesn't show.
    pub leave_out: Vec<String>,
    /// An HTML file, relative to the project, whose text goes into the web page's `<head>` (the
    /// site's own scripts, its preview card).
    pub web_head: Option<String>,
    /// The Android API level an Android or Quest build targets (`targetSdkVersion`). Unset, the
    /// newest platform installed in the SDK. A store build pins it: raising it changes how
    /// Android treats the app, which an update should do on purpose.
    pub android_target_api: Option<u32>,
    /// What a `quest` build's manifest says to Horizon OS and the Horizon Store.
    pub quest: QuestConfig,
}

/// The iOS status bar over the game (`export.status_bar`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusBar {
    #[default]
    Hidden,
    /// Dark marks, for a game with a light ground.
    Dark,
    /// Light marks, for a game with a dark ground.
    Light,
}

/// The Quest manifest's choices (`"export": {"quest": {...}}`). The store reads them: an update
/// that widens `devices` or drops `passthrough_required` changes the game's listing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QuestConfig {
    /// `com.oculus.supportedDevices`: the headsets the build runs on (`quest2`, `questpro`,
    /// `quest3`, `quest3s`).
    pub devices: Vec<String>,
    /// The game needs passthrough (a mixed-reality game): `com.oculus.feature.PASSTHROUGH` is
    /// required, so the store offers it only where passthrough works. Optional otherwise.
    pub passthrough_required: bool,
    /// A mixed-reality game with no boundary (`com.oculus.feature.BOUNDARYLESS_APP`): Horizon OS
    /// doesn't ask the player to draw a guardian first.
    pub boundaryless: bool,
    /// The instant splash Horizon OS shows while the game loads (a PNG, relative to the
    /// project), over passthrough (`com.oculus.ossplash`). None: the system's own.
    pub splash: Option<String>,
    /// The display rate to ask the headset for, in Hz (Quest 3 offers 72, 80, 90 and 120): the
    /// fastest it offers up to this is used. None: 90. Faster is smoother and leaves each
    /// frame less time; measure the game on the slowest headset in `devices` before raising it.
    pub refresh_hz: Option<f32>,
    /// The game reads the headset's passthrough cameras (`Environment::room_blur`): the manifest
    /// asks for `horizonos.permission.HEADSET_CAMERA` (and `android.permission.CAMERA`), which
    /// the player grants the first time the game wants them. Quest 3 and 3S only; the store's
    /// data-use answers must say so.
    pub headset_camera: bool,
}

impl Default for QuestConfig {
    fn default() -> Self {
        QuestConfig {
            devices: ["quest2", "questpro", "quest3", "quest3s"].map(String::from).to_vec(),
            passthrough_required: false,
            boundaryless: false,
            splash: None,
            refresh_hz: None,
            headset_camera: false,
        }
    }
}

/// Minimum OS versions each export targets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MinOs {
    /// Minimum macOS version.
    pub macos: String,
    /// Minimum iOS version.
    pub ios: String,
    /// Minimum visionOS version.
    pub visionos: String,
    /// Minimum Android API level (Quest needs 29+ for its OpenXR loader; 26 covers AAudio).
    pub android_api: u32,
}

impl Default for MinOs {
    fn default() -> Self {
        MinOs { macos: "11.0".into(), ios: "15.0".into(), visionos: "1.0".into(), android_api: 29 }
    }
}

impl Default for ExportConfig {
    fn default() -> Self {
        ExportConfig {
            app_id: "com.velay.game".into(),
            display_name: "Velay Game".into(),
            version: "0.1.0".into(),
            build: 1,
            icon: None,
            launch_image: None,
            apple_icon: None,
            orientation: Orientation::default(),
            tablet_orientation: None,
            team_id: None,
            cloud_save: false,
            storekit: None,
            mac_catalyst: false,
            max_fps: 60,
            keep_awake: false,
            status_bar: StatusBar::default(),
            ray_tracing: false,
            game: None,
            steam_app_id: None,
            meta_app_id: None,
            min_os: MinOs::default(),
            sign_in: Vec::new(),
            google_client_id: None,
            apple_services_id: None,
            links: Vec::new(),
            network: false,
            play_billing: false,
            leave_out: Vec::new(),
            web_head: None,
            android_target_api: None,
            quest: QuestConfig::default(),
        }
    }
}

impl ExportConfig {
    /// Reads `velay.json` in `root`, filling unset fields from the project name.
    pub fn load(root: &Path) -> Result<ExportConfig> {
        let path = root.join("velay.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("{} is not a Velay project (no velay.json)", root.display()))?;
        let mut cfg =
            Self::from_project_json(&text).with_context(|| format!("bad \"export\" section in {}", path.display()))?;
        if cfg.game.is_none() {
            cfg.game = GameCrate::conventional(root);
        }
        Ok(cfg)
    }

    /// Parses the export settings out of a `velay.json` document.
    pub fn from_project_json(text: &str) -> Result<ExportConfig> {
        let v: serde_json::Value = serde_json::from_str(text).context("velay.json is not JSON")?;
        let name = v.get("name").and_then(|n| n.as_str()).unwrap_or("Velay Game").to_string();
        let explicit = v.get("export").cloned().unwrap_or(serde_json::json!({}));
        let mut cfg: ExportConfig = serde_json::from_value(explicit.clone())?;
        if explicit.get("display_name").is_none() {
            cfg.display_name = name.clone();
        }
        if explicit.get("app_id").is_none() {
            cfg.app_id = format!("com.velay.{}", slug(&name).replace('-', ""));
        }
        Ok(cfg)
    }

    /// File-system and package friendly name: `My Game!` → `my-game`.
    pub fn slug(&self) -> String {
        slug(&self.display_name)
    }

    /// The last component of the app id, as a Rust/Java identifier (`com.a.my_game` → `my_game`).
    pub fn short_id(&self) -> String {
        self.app_id.rsplit('.').next().unwrap_or("game").replace('-', "_")
    }
}

/// Lowercase ASCII words joined by `-`; `game` when nothing is left.
pub fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    let out = out.trim_matches('-').to_string();
    if out.is_empty() { "game".into() } else { out }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_game_crate_in_the_hot_reload_place_is_found() {
        let root = std::env::temp_dir().join(format!("velay-conventional-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(super::GameCrate::conventional(&root), None, "no game folder, no game crate");
        std::fs::create_dir_all(root.join("game/src")).unwrap();
        std::fs::write(root.join("game/src/lib.rs"), "").unwrap();
        std::fs::write(
            root.join("game/Cargo.toml"),
            "[package]\nname = \"my-game\" # the crate\n\n[dependencies]\nname = \"1\"\nvelay_core = \"*\"\n",
        )
        .unwrap();
        std::fs::write(root.join("velay.json"), r#"{"name": "T"}"#).unwrap();
        let g = super::ExportConfig::load(&root).unwrap().game.unwrap();
        assert_eq!((g.path.as_str(), g.package.as_str(), g.expr.as_str()), ("game", "my-game", "my_game::GAME"));
        // What velay.json says wins.
        std::fs::write(
            root.join("velay.json"),
            r#"{"name": "T", "export": {"game": {"path": "x", "package": "x", "expr": "x::GAME"}}}"#,
        )
        .unwrap();
        assert_eq!(super::ExportConfig::load(&root).unwrap().game.unwrap().path, "x");
        let _ = std::fs::remove_dir_all(&root);
    }

    use super::*;

    #[test]
    fn defaults_come_from_the_project_name() {
        let c = ExportConfig::from_project_json(r#"{"name":"Lantern Garden!","tick_hz":60}"#).unwrap();
        assert_eq!(c.display_name, "Lantern Garden!");
        assert_eq!(c.app_id, "com.velay.lanterngarden");
        assert_eq!(c.slug(), "lantern-garden");
        assert_eq!(c.orientation, Orientation::Landscape);
        assert_eq!(c.version, "0.1.0");
    }

    #[test]
    fn explicit_values_win() {
        let c = ExportConfig::from_project_json(
            r#"{"name":"x","export":{"app_id":"com.a.b","display_name":"B","orientation":"portrait","build":4}}"#,
        )
        .unwrap();
        assert_eq!((c.app_id.as_str(), c.display_name.as_str(), c.build), ("com.a.b", "B", 4));
        assert_eq!(c.orientation, Orientation::Portrait);
        assert_eq!(c.tablet_orientation, None);
        assert_eq!(c.short_id(), "b");
        let c = ExportConfig::from_project_json(
            r#"{"name":"x","export":{"orientation":"portrait","tablet_orientation":"any"}}"#,
        )
        .unwrap();
        assert_eq!((c.orientation, c.tablet_orientation), (Orientation::Portrait, Some(Orientation::Any)));
    }
}
