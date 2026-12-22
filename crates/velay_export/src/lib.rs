//! Velay export: one project, every platform.
//!
//! `velay export <target>` packages a project's `world.json` and `assets/` with the player
//! runtime ([`player`], the same fixed-step game loop as `velay play`) for one platform:
//!
//! | Target | Output |
//! |---|---|
//! | `macos` | `Name.app` (Metal), ad-hoc signed |
//! | `windows`, `linux` | a folder with the executable and `project/` |
//! | `steam` | a Steam depot layout (desktop build + `steam_appid.txt` + app build scripts) |
//! | `web` | `index.html` + wasm (WebGPU) + `project/` fetched over HTTP |
//! | `ios`, `ios-sim` | generated Xcode project around a Rust staticlib, built with `xcodebuild` |
//! | `visionos`, `visionos-sim` | the same Xcode project for visionOS (windowed, shared space) |
//! | `android`, `quest` | `.apk` (NativeActivity; `quest` adds OpenXR and the Horizon manifest entries) |
//!
//! How a build is put together: a tiny **runner crate** is generated under
//! `<engine>/target/velay-export/<game>/runner` that depends on this crate (feature `player`) and
//! on the game (the stock game or the project's own game crate, see [`config::GameCrate`]). It
//! is built for the target with the engine's `Cargo.lock` and target directory, so dependencies
//! are shared with normal engine builds. The project is copied next to the binary as `project/`
//! and the player finds it there and starts in play mode with no arguments.

pub mod bundle;
pub mod config;
pub mod doctor;
pub mod live;
pub mod proof;
mod runner;
mod targets;
mod util;

#[cfg(feature = "player")]
pub mod player;

pub use config::{ExportConfig, Orientation, QuestConfig, StatusBar};

use anyhow::{Result, bail};
use std::fmt;
use std::path::{Path, PathBuf};

/// A platform `velay export` can package for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// macOS `.app` bundle (Apple silicon).
    MacOs,
    /// Windows x86_64 folder build.
    Windows,
    /// Linux x86_64 folder build.
    Linux,
    /// Browser build: wasm32 + WebGPU.
    Web,
    /// iOS device build (Xcode project + staticlib for `aarch64-apple-ios`).
    Ios,
    /// iOS simulator build (`aarch64-apple-ios-sim`).
    IosSim,
    /// Android phone/tablet APK (`aarch64-linux-android`, Vulkan).
    Android,
    /// Meta Quest APK: Android plus OpenXR.
    Quest,
    /// Apple Vision Pro device build (tier-3 Rust target, nightly + build-std).
    VisionOs,
    /// Apple Vision Pro simulator build.
    VisionOsSim,
    /// Steam depot: a desktop build for the host OS with Steamworks enabled.
    Steam,
}

impl Target {
    /// Every target, in the order `velay export --help` lists them.
    pub const ALL: [Target; 11] = [
        Target::MacOs,
        Target::Windows,
        Target::Linux,
        Target::Web,
        Target::Ios,
        Target::IosSim,
        Target::Android,
        Target::Quest,
        Target::VisionOs,
        Target::VisionOsSim,
        Target::Steam,
    ];

    /// The name used on the command line and for the `dist/<name>` folder.
    pub fn name(self) -> &'static str {
        match self {
            Target::MacOs => "macos",
            Target::Windows => "windows",
            Target::Linux => "linux",
            Target::Web => "web",
            Target::Ios => "ios",
            Target::IosSim => "ios-sim",
            Target::Android => "android",
            Target::Quest => "quest",
            Target::VisionOs => "visionos",
            Target::VisionOsSim => "visionos-sim",
            Target::Steam => "steam",
        }
    }

    /// Parses a command-line target name.
    pub fn parse(s: &str) -> Result<Target> {
        match Target::ALL.iter().find(|t| t.name() == s) {
            Some(t) => Ok(*t),
            None => bail!(
                "unknown export target {s:?}; choose one of: {}",
                Target::ALL.iter().map(|t| t.name()).collect::<Vec<_>>().join(", ")
            ),
        }
    }

    /// The Rust target triple the game code is compiled for.
    pub fn triple(self) -> &'static str {
        match self {
            Target::MacOs => "aarch64-apple-darwin",
            Target::Windows => "x86_64-pc-windows-msvc",
            Target::Linux => "x86_64-unknown-linux-gnu",
            Target::Web => "wasm32-unknown-unknown",
            Target::Ios => "aarch64-apple-ios",
            Target::IosSim => "aarch64-apple-ios-sim",
            Target::Android | Target::Quest => "aarch64-linux-android",
            Target::VisionOs => "aarch64-apple-visionos",
            Target::VisionOsSim => "aarch64-apple-visionos-sim",
            Target::Steam => host_triple(),
        }
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The triple of the machine running the export (Steam builds target it).
pub fn host_triple() -> &'static str {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "aarch64-apple-darwin"
    } else if cfg!(target_os = "macos") {
        "x86_64-apple-darwin"
    } else if cfg!(target_os = "windows") {
        "x86_64-pc-windows-msvc"
    } else {
        "x86_64-unknown-linux-gnu"
    }
}

/// A check against a running dev build: its engine server's address, the target's name and the
/// project folder.
pub type OnRunning = fn(&str, &str, &Path) -> Result<()>;

/// How to run an export.
#[derive(Clone, Debug, Default)]
pub struct ExportOptions {
    /// Optimized build (`cargo --release`); otherwise the fast dev profile.
    pub release: bool,
    /// Output folder; the build lands in `<out>/<target>/`. Default: `<project>/dist`.
    pub out: Option<PathBuf>,
    /// Generate the project files only (runner crate, Xcode project, manifest) without compiling.
    pub generate_only: bool,
    /// iOS and visionOS: build the game's library and stage its files beside the Xcode project,
    /// but leave building the app to Xcode (a CI service that archives the project itself).
    pub lib_only: bool,
    /// `ios` and `visionos`: build the library for the simulator as well as for devices, so the
    /// one Xcode project runs on both.
    pub simulator: bool,
    /// `ios` and `visionos`, with `lib_only`: build the simulator's library and not the device's
    /// (what the Xcode project asks for when it is run on a simulator without one).
    pub simulator_only: bool,
    /// `ios` and `visionos`: the folder the `.xcodeproj` goes in, when not beside its sources (a
    /// repository's top folder, where people and CI services look for it). The export's own folder
    /// has to be inside it, so the project names its files by relative paths.
    pub xcode_in: Option<PathBuf>,
    /// `ios`, with `export.mac_catalyst`: build for the Mac (Catalyst) in place of the device. The
    /// library goes to its own place beside the device's, so one project holds both.
    pub catalyst: bool,
    /// After building, launch the result briefly to check it starts (where the host can run it).
    pub smoke: bool,
    /// Cargo `-j` jobs (other builds may share the machine).
    pub jobs: Option<u32>,
    /// A dev build: the game embeds the engine server (`VELAY_DEV_ADDR`, default port 7878), so
    /// agents query, capture, inspect and tune it live on the device. Not for the web.
    pub dev: bool,
    /// In place of `velay.json`'s (`--app-id`, `--name`, `--version`, `--build`): one project
    /// makes a sideloaded dev build and the store's, or stamps the release's version.
    pub app_id: Option<String>,
    pub display_name: Option<String>,
    pub version: Option<String>,
    pub build: Option<u32>,
    /// Called by a `--dev --smoke` run while the game is up, with its engine server's address,
    /// the target's name and the project folder: the place for checks against the running game.
    pub on_running: Option<OnRunning>,
}

/// What an export produced.
#[derive(Clone, Debug)]
pub struct ExportReport {
    /// The platform.
    pub target: Target,
    /// The main artifact: `.app`, `.apk`, `index.html`, `.xcodeproj`, or a folder.
    pub artifact: PathBuf,
    /// Follow-ups for the person: devices, signing, stores.
    pub notes: Vec<String>,
}

/// Everything a target builder needs.
#[derive(Clone)]
pub(crate) struct Ctx {
    pub project: PathBuf,
    pub cfg: ExportConfig,
    pub target: Target,
    pub opts: ExportOptions,
    /// `<out>/<target>`.
    pub out: PathBuf,
    /// The engine workspace (for the runner's path dependencies, lockfile and target dir).
    pub engine: PathBuf,
    /// Scratch space for generated sources: `<engine>/target/velay-export/<slug>`.
    pub work: PathBuf,
}

/// The engine workspace this tool was built from. `VELAY_ENGINE_DIR` overrides it, for an
/// installed `velay` binary whose source checkout moved.
pub fn engine_dir() -> PathBuf {
    if let Ok(d) = std::env::var("VELAY_ENGINE_DIR") {
        return PathBuf::from(d);
    }
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    here.parent().and_then(Path::parent).map(Path::to_path_buf).unwrap_or_else(|| here.to_path_buf())
}

/// Packages the project at `project` for `target`.
pub fn export(project: &Path, target: Target, opts: ExportOptions) -> Result<ExportReport> {
    let project =
        std::fs::canonicalize(project).map_err(|e| anyhow::anyhow!("project folder {}: {e}", project.display()))?;
    let mut cfg = ExportConfig::load(&project)?;
    if let Some(v) = &opts.app_id {
        cfg.app_id = v.clone();
    }
    if let Some(v) = &opts.display_name {
        cfg.display_name = v.clone();
    }
    if let Some(v) = &opts.version {
        cfg.version = v.clone();
    }
    if let Some(v) = opts.build {
        cfg.build = v;
    }
    if opts.catalyst && !(target == Target::Ios && cfg.mac_catalyst) {
        bail!("--catalyst goes with the ios target, in a project whose velay.json sets export.mac_catalyst");
    }
    if opts.catalyst && opts.smoke {
        // It would run under the shipped app's own id, on the player's own save and iCloud.
        bail!("--smoke can't run a Catalyst build: open the .app it makes, or try ios-sim --smoke");
    }
    let out_root = opts.out.clone().unwrap_or_else(|| project.join("dist"));
    let out_root = if out_root.is_absolute() { out_root } else { std::env::current_dir()?.join(out_root) };
    let out = out_root.join(target.name());
    let engine = engine_dir();
    if !engine.join("crates/velay_export/Cargo.toml").exists() {
        bail!(
            "the Velay engine source is not at {} (needed to compile the game); set VELAY_ENGINE_DIR",
            engine.display()
        );
    }
    let work = engine.join("target/velay-export").join(cfg.slug());
    let ctx = Ctx { project, cfg, target, opts, out, engine, work };
    let report = targets::build(&ctx)?;
    if ctx.opts.smoke {
        // The smoke run launched the build and checked its frame, or `build` would have failed.
        proof::record("export.smoke", proof::smoke_level(target.name()), target.name(), &ctx.cfg.slug());
    }
    Ok(report)
}

/// One-line help for every target, for the CLI.
pub const HELP: &str = "\
velay export <target> [--release] [--dev] [--out DIR] [--generate-only] [--lib-only] [--simulator] [--catalyst] [--smoke]
                      [--app-id ID] [--name NAME] [--version X.Y.Z] [--build N]

TARGETS
  macos          Name.app for Apple silicon (Metal), ad-hoc signed
  windows        x86_64 folder build (needs cargo-xwin, see docs/export.md)
  linux          x86_64 folder build (needs cargo-zigbuild or a Linux host)
  web            index.html + wasm (WebGPU); serve the folder over HTTP
  ios            Xcode project + staticlib for devices (sign in Xcode)
  ios-sim        same, built for the iOS simulator with xcodebuild
  android        APK (needs the Android NDK)
  quest          APK with OpenXR for Meta Quest (needs the Android NDK)
  visionos       Xcode project for Vision Pro (nightly Rust + build-std)
  visionos-sim   same, built for the visionOS simulator
  steam          host desktop build with Steamworks + depot layout

The project's world.json and assets/ ship as `project/` inside the build; the game starts in
play mode. Settings live in velay.json under \"export\" (app_id, display_name, version, build,
icon, orientation, game, steam_app_id); --app-id, --name, --version and --build stand in
for theirs. Output goes to <project>/dist/<target>/.

--simulator (ios, visionos) builds the library for the simulator too, so the one Xcode project
runs on a device and on a simulator. Without it, Xcode builds the missing library when you press Run
(--simulator-only, with --lib-only, is what it asks for).

--xcode-in DIR (ios, visionos) puts the .xcodeproj in DIR, a folder above --out, such as the top of
a repository. Its sources stay in --out.

--catalyst (ios, with export.mac_catalyst) builds the same Xcode project's Mac app.

--dev embeds the engine server in the game (port 7878, or VELAY_DEV_ADDR), so agents query,
capture, inspect and tune the running game on the device with `session: \"device\"`.
Reach a Quest with `adb forward tcp:7878 tcp:7878`. Not for the web.
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_names_round_trip() {
        for t in Target::ALL {
            assert_eq!(Target::parse(t.name()).unwrap(), t);
        }
        assert!(Target::parse("playstation").is_err());
    }

    #[test]
    fn engine_dir_is_the_workspace() {
        assert!(engine_dir().join("Cargo.toml").exists());
        assert!(engine_dir().join("crates/velay_export").exists());
    }
}
