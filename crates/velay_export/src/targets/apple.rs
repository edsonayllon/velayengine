//! Apple platforms: the macOS `.app`, and the Xcode project shared by iOS and visionOS.

use super::xcode::{self, Platform};
use crate::bundle::{self, PROJECT_DIR};
use crate::runner::{self, Build, Kind};
use crate::util::{self, mins, xml_escape};
use crate::{Ctx, ExportReport, Target};
use anyhow::{Context, Result};
use std::path::Path;
use std::process::Command;

/// `dist/macos/<Name>.app`: Info.plist, icon, the runner binary, `Resources/project/`, ad-hoc signed.
pub fn macos(ctx: &Ctx) -> Result<ExportReport> {
    let dir = runner::generate(ctx, &[])?;
    let app = ctx.out.join(format!("{}.app", ctx.cfg.display_name));
    let exe_name = ctx.cfg.slug();
    let contents = app.join("Contents");
    util::remove(&app)?;
    bundle::stage_project(&ctx.project, &contents.join("Resources").join(PROJECT_DIR))?;
    util::write(&contents.join("Info.plist"), macos_plist(ctx, &exe_name))?;
    util::write(&contents.join("PkgInfo"), "APPL????")?;
    icns(ctx, &contents.join("Resources/AppIcon.icns"))?;
    if ctx.opts.generate_only {
        return Ok(ExportReport { target: ctx.target, artifact: app, notes: vec!["generated only".into()] });
    }
    let exe = Build::new(ctx, &dir, Kind::Bin).run(ctx.target)?;
    let dest = contents.join("MacOS").join(&exe_name);
    std::fs::create_dir_all(dest.parent().unwrap())?;
    std::fs::copy(&exe, &dest)?;
    util::run(Command::new("codesign").args(["--force", "--deep", "--sign", "-"]).arg(&app), mins(2))?;
    if ctx.opts.smoke {
        util::run(Command::new(&dest).args(["--smoke", "30"]), mins(3)).context("smoke test of the .app failed")?;
    }
    Ok(ExportReport {
        target: ctx.target,
        artifact: app,
        notes: vec![
            "Ad-hoc signed: runs on this Mac. To distribute, sign with a Developer ID and notarize \
             (`codesign --options runtime --sign \"Developer ID Application: ...\"`, then `xcrun notarytool submit`)."
                .into(),
        ],
    })
}

pub(super) fn macos_plist(ctx: &Ctx, exe: &str) -> String {
    let c = &ctx.cfg;
    plist(&[
        ("CFBundleDevelopmentRegion", s("en")),
        ("CFBundleDisplayName", s(&c.display_name)),
        ("CFBundleExecutable", s(exe)),
        ("CFBundleIconFile", s("AppIcon")),
        ("CFBundleIdentifier", s(&c.app_id)),
        ("CFBundleInfoDictionaryVersion", s("6.0")),
        ("CFBundleName", s(&c.display_name)),
        ("CFBundlePackageType", s("APPL")),
        ("CFBundleShortVersionString", s(&c.version)),
        ("CFBundleVersion", s(&c.build.to_string())),
        ("LSApplicationCategoryType", s("public.app-category.games")),
        ("LSMinimumSystemVersion", s(&c.min_os.macos)),
        ("NSHighResolutionCapable", "<true/>".into()),
        ("NSPrincipalClass", s("NSApplication")),
    ])
}

/// Builds `AppIcon.icns` with `iconutil` from an iconset of the project's icon.
pub(super) fn icns(ctx: &Ctx, dest: &Path) -> Result<()> {
    let set = ctx.work.join("AppIcon.iconset");
    util::remove(&set)?;
    std::fs::create_dir_all(&set)?;
    for size in [16u32, 32, 128, 256, 512] {
        bundle::write_icon(&ctx.project, &ctx.cfg, size, &set.join(format!("icon_{size}x{size}.png")))?;
        bundle::write_icon(&ctx.project, &ctx.cfg, size * 2, &set.join(format!("icon_{size}x{size}@2x.png")))?;
    }
    util::run(Command::new("iconutil").args(["-c", "icns", "-o"]).arg(dest).arg(&set), mins(1))
}

/// A string plist value.
fn s(v: &str) -> String {
    format!("<string>{}</string>", xml_escape(v))
}

/// A plist dictionary document from pre-rendered values.
fn plist(entries: &[(&str, String)]) -> String {
    let mut out = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
         \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n",
    );
    for (k, v) in entries {
        out.push_str(&format!("\t<key>{k}</key>\n\t{v}\n"));
    }
    out.push_str("</dict>\n</plist>\n");
    out
}

/// iOS and visionOS: a generated Xcode project around the runner staticlib, built with
/// `xcodebuild` (the simulator needs no signing; a device build is signed when `export.team_id`
/// is set, and otherwise left unsigned to be signed from Xcode).
pub fn xcode(ctx: &Ctx) -> Result<ExportReport> {
    let (platform, sim) = match ctx.target {
        Target::Ios => (Platform::Ios, false),
        Target::IosSim => (Platform::Ios, true),
        Target::VisionOs => (Platform::VisionOs, false),
        _ => (Platform::VisionOs, true),
    };
    let mut own = ctx.cfg.clone();
    own.icon = own.apple_icon.take().or(own.icon);
    let c = &own;
    let min_os = if platform == Platform::Ios { &c.min_os.ios } else { &c.min_os.visionos };
    let product = xcode::product_name(&c.display_name);
    let from = source_dir(ctx)?;
    let mut spec = xcode::Spec {
        dir: &from,
        platform,
        product: product.clone(),
        display_name: &c.display_name,
        bundle_id: &c.app_id,
        version: &c.version,
        build: c.build,
        min_os,
        orientation: c.orientation,
        tablet_orientation: c.tablet_orientation.unwrap_or(c.orientation),
        team_id: c.team_id.as_deref(),
        sign_in: c.sign_in.clone(),
        links: c.links.clone(),
        cloud_save: c.cloud_save,
        storekit: None,
        max_fps: c.max_fps,
        status_bar: c.status_bar,
        mac_catalyst: c.mac_catalyst && platform == Platform::Ios,
        launch_picture: c.launch_image.is_some(),
    };
    // The project's StoreKit configuration, by its file name beside the host sources.
    let storekit = match &c.storekit {
        Some(rel) => {
            let from = ctx.project.join(rel);
            let name = from
                .file_name()
                .and_then(|n| n.to_str())
                .with_context(|| format!("export.storekit {rel:?} names no file"))?;
            let bytes =
                std::fs::read(&from).with_context(|| format!("reading export.storekit ({})", from.display()))?;
            Some((name.to_string(), bytes))
        }
        None => None,
    };
    spec.storekit = storekit.as_ref().map(|(name, _)| name.as_str());
    let out = &ctx.out;
    let proj = ctx.opts.xcode_in.as_ref().unwrap_or(out).join(format!("{product}.xcodeproj"));
    // The project is written in place, each file only when it differs, so exporting again
    // changes nothing that hasn't changed and the project can be kept in a repository (with
    // `lib/`, `project/` and `build/` ignored: the game's library, its staged files and
    // xcodebuild's own state, which are made again on every machine).
    util::remove(&out.join(PROJECT_DIR))?;
    bundle::stage_project(&ctx.project, &out.join(PROJECT_DIR))?;
    util::write_if_changed(
        &out.join("Host/App.swift"),
        &xcode::with_status_bar(
            xcode::app_swift(
                platform,
                &c.sign_in,
                ctx.opts.dev || c.keep_awake,
                c.max_fps,
                (spec.orientation, spec.tablet_orientation),
            ),
            c.status_bar,
        ),
    )?;
    match xcode::entitlements(&c.sign_in, c.cloud_save, &c.links) {
        Some(e) => util::write_if_changed(&out.join("Host/App.entitlements"), &e)?,
        None => util::remove(&out.join("Host/App.entitlements"))?,
    }
    if spec.mac_catalyst {
        let mac = xcode::mac_entitlements(&c.sign_in, c.cloud_save, &c.links, ctx.opts.dev);
        util::write_if_changed(&out.join("Host/Mac.entitlements"), &mac)?;
    } else {
        util::remove(&out.join("Host/Mac.entitlements"))?;
        for size in xcode::MAC_ICONS {
            util::remove(&out.join(format!("Host/Assets.xcassets/AppIcon.appiconset/mac-{size}.png")))?;
        }
    }
    util::write_if_changed(&out.join("Host/Velay-Bridging-Header.h"), xcode::BRIDGING_HEADER)?;
    util::write_if_changed(&out.join("Host/PrivacyInfo.xcprivacy"), xcode::PRIVACY_MANIFEST)?;
    if let Some((name, bytes)) = &storekit {
        let to = out.join("Host").join(name);
        if std::fs::read(&to).ok().as_deref() != Some(bytes.as_slice()) {
            util::write(&to, bytes)?;
        }
    }
    let assets = out.join("Host/Assets.xcassets");
    for (rel, json) in xcode::asset_catalog(platform) {
        util::write_if_changed(&assets.join(rel), json)?;
    }
    for (rel, size, opaque) in xcode::icon_pngs(platform) {
        if opaque {
            bundle::write_opaque_icon(&ctx.project, c, size, &assets.join(rel))?;
        } else {
            image::RgbaImage::new(size, size).save(assets.join(rel))?;
        }
    }
    if platform == Platform::Ios {
        // The launch screen's ground is the icon's own, at its corner: the icon opens into it.
        let [r, g, b, _] = bundle::icon(&ctx.project, c, 64)?.get_pixel(0, 0).0;
        util::write_if_changed(&assets.join("LaunchGround.colorset/Contents.json"), &xcode::launch_ground([r, g, b]))?;
        let set = assets.join("LaunchPicture.imageset");
        match &c.launch_image {
            Some(rel) => {
                let from = ctx.project.join(rel);
                let bytes = std::fs::read(&from)
                    .with_context(|| format!("reading export.launch_image ({})", from.display()))?;
                util::write_if_changed(&set.join("Contents.json"), xcode::LAUNCH_PICTURE)?;
                let to = set.join("launch.png");
                if std::fs::read(&to).ok().as_deref() != Some(bytes.as_slice()) {
                    util::write(&to, bytes)?;
                }
            }
            None => util::remove(&set)?,
        }
    }
    if spec.mac_catalyst {
        let set = assets.join("AppIcon.appiconset");
        util::write_if_changed(&set.join("Contents.json"), &xcode::icon_set_with_mac())?;
        for size in xcode::MAC_ICONS {
            bundle::write_mac_icon(&ctx.project, c, size, &set.join(format!("mac-{size}.png")))?;
        }
    }
    // A device build is signed here when the project names its team; otherwise it is left
    // unsigned for a team to be picked in Xcode. The simulator needs no signing.
    let signed = !sim && c.team_id.is_some();
    let notes = vec![
        if signed {
            "Signed for your team: install it with `xcrun devicectl device install app --device <name> <the .app>`."
                .to_string()
        } else {
            format!(
                "Open {} in Xcode, pick your team under Signing & Capabilities, and run on a device (or set export.team_id to sign here).",
                proj.display()
            )
        },
        "App Store screenshots must not show purchase UI (see docs/export.md).".into(),
    ];
    util::write_if_changed(&out.join("Host/Info.plist"), &xcode::info_plist(&spec))?;
    util::write_if_changed(&proj.join("project.pbxproj"), &xcode::pbxproj(&spec))?;
    util::write_if_changed(&proj.join(format!("xcshareddata/xcschemes/{product}.xcscheme")), &xcode::scheme(&spec))?;
    // The project reads its linker flags from here. Until the library is built it holds the
    // flags every build needs, so the project opens and reads cleanly.
    let link = out.join("lib/Link.xcconfig");
    if !link.exists() {
        util::write(&link, xcode::link_xcconfig(&from, &default_link_flags()))?;
    }
    // How Xcode makes a library that is missing when Run is pressed.
    if !sim {
        util::write_if_changed(&out.join("lib/build.sh"), &xcode::library_build(&library_command(ctx)?))?;
    }
    if ctx.opts.generate_only {
        return Ok(ExportReport { target: ctx.target, artifact: proj, notes });
    }

    // The Rust side: player + game as a static library.
    let dir = runner::generate(ctx, &[])?;
    let library = |ctx: &Ctx, target: Target| -> Result<Vec<String>> {
        let ctx = &Ctx { target, ..ctx.clone() };
        let mut build = if platform == Platform::VisionOs {
            // visionOS is a tier-3 Rust target: no prebuilt std, so build it with nightly.
            Build::with_toolchain(ctx, &dir, Kind::StaticLib, Some("nightly"), &["-Zbuild-std=std,panic_abort"])
        } else {
            Build::new(ctx, &dir, Kind::StaticLib)
        };
        let env = if platform == Platform::Ios { "IPHONEOS_DEPLOYMENT_TARGET" } else { "XROS_DEPLOYMENT_TARGET" };
        build.cmd.env(env, min_os);
        let (lib, flags) = build.run_staticlib(target)?;
        let simulator = matches!(target, Target::IosSim | Target::VisionOsSim);
        let to = match (simulator, ctx.opts.catalyst) {
            (true, _) => xcode::SIMULATOR_LIB,
            (_, true) => xcode::CATALYST_LIB,
            _ => xcode::DEVICE_LIB,
        };
        util::write(&out.join(to), std::fs::read(&lib)?)?;
        Ok(flags)
    };
    let for_simulator = if platform == Platform::Ios { Target::IosSim } else { Target::VisionOsSim };
    let only_simulator = ctx.opts.simulator_only && ctx.opts.lib_only;
    let flags = library(ctx, if only_simulator { for_simulator } else { ctx.target })?;
    // The same project run from Xcode on a simulator links a library of its own.
    if ctx.opts.simulator && !sim && !only_simulator {
        let ctx = &Ctx { opts: crate::ExportOptions { catalyst: false, ..ctx.opts.clone() }, ..ctx.clone() };
        library(ctx, for_simulator)?;
    }
    util::write_if_changed(&link, &xcode::link_xcconfig(&from, &merge_link_flags(&flags)))?;
    if ctx.opts.lib_only {
        // The library and the game's files are in place; whoever archives the project (Xcode,
        // or a CI service running its own `xcodebuild`) takes it from here.
        return Ok(ExportReport { target: ctx.target, artifact: proj, notes });
    }

    let sdk = match (platform, sim) {
        (Platform::Ios, false) => "iphoneos",
        (Platform::Ios, true) => "iphonesimulator",
        (Platform::VisionOs, false) => "xros",
        (Platform::VisionOs, true) => "xrsimulator",
    };
    let config = if ctx.opts.release { "Release" } else { "Debug" };
    let mut xcodebuild = Command::new("xcodebuild");
    xcodebuild
        .arg("-project")
        .arg(&proj)
        .args(["-configuration", config])
        .arg(format!("SYMROOT={}", out.join("build").display()));
    if ctx.opts.catalyst {
        // Only a scheme's destination names the Mac variant of an iOS target.
        xcodebuild
            .args(["-scheme", &product, "-destination", "generic/platform=macOS,variant=Mac Catalyst"])
            .arg("-derivedDataPath")
            .arg(out.join("build/DerivedData"));
    } else {
        xcodebuild.args(["-target", &product, "-sdk", sdk, "-arch", "arm64"]);
    }
    if signed {
        // Lets Xcode make or refresh the development profile for this bundle id and the
        // devices registered with the team, as its own Run button does.
        xcodebuild.arg("-allowProvisioningUpdates");
    } else {
        xcodebuild.arg("CODE_SIGNING_ALLOWED=NO");
    }
    util::run(xcodebuild.arg("build").current_dir(out), mins(20))?;
    let sdk = if ctx.opts.catalyst { "maccatalyst" } else { sdk };
    let app = out.join("build").join(format!("{config}-{sdk}")).join(format!("{product}.app"));
    anyhow::ensure!(app.exists(), "xcodebuild finished but {} is missing", app.display());
    if ctx.opts.smoke && sim {
        simulator_smoke(ctx, platform, &app)?;
    }
    Ok(ExportReport { target: ctx.target, artifact: app, notes })
}

/// Where the project's sources are, from the folder its `.xcodeproj` is in: `""` beside them, else
/// `"game/ios/"` (`--xcode-in`).
fn source_dir(ctx: &Ctx) -> Result<String> {
    let Some(dir) = &ctx.opts.xcode_in else { return Ok(String::new()) };
    std::fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    std::fs::create_dir_all(&ctx.out).with_context(|| format!("making {}", ctx.out.display()))?;
    let (top, out) = (dir.canonicalize()?, ctx.out.canonicalize()?);
    let below = out.strip_prefix(&top).ok().with_context(|| {
        format!("--xcode-in {} has to be a folder above the export's, {}", dir.display(), ctx.out.display())
    })?;
    let parts: Vec<_> = below.components().map(|c| c.as_os_str().to_string_lossy() + "/").collect();
    Ok(parts.concat())
}

/// This export again, its library only: what `lib/build.sh` runs. Optimized unless this one was
/// asked for otherwise; writing the project alone says nothing of it, and a game built without is
/// too slow to play.
fn library_command(ctx: &Ctx) -> Result<Vec<String>> {
    let text = |p: &Path| p.display().to_string();
    let o = &ctx.opts;
    let root = ctx.out.parent().context("the export's folder has no parent")?;
    let mut words =
        vec![text(&std::env::current_exe()?), "export".into(), ctx.target.name().into(), "--lib-only".into()];
    if o.release || o.generate_only {
        words.push("--release".into());
    }
    if o.dev {
        words.push("--dev".into());
    }
    words.extend(["--project".into(), text(&ctx.project), "--out".into(), text(root)]);
    if let Some(dir) = &o.xcode_in {
        words.extend(["--xcode-in".into(), text(&dir.canonicalize()?)]);
    }
    words.extend(["--app-id".into(), ctx.cfg.app_id.clone(), "--name".into(), ctx.cfg.display_name.clone()]);
    words.extend(["--version".into(), ctx.cfg.version.clone(), "--build".into(), ctx.cfg.build.to_string()]);
    Ok(words)
}

/// Frameworks the player needs on iOS/visionOS (rustc's own list is merged in when known).
fn default_link_flags() -> Vec<String> {
    let mut v = Vec::new();
    for f in ["Metal", "QuartzCore", "UIKit", "Foundation", "CoreGraphics", "AudioToolbox", "CoreAudio", "AVFoundation"]
    {
        v.push("-framework".to_string());
        v.push(f.to_string());
    }
    v.extend(["-lobjc".to_string(), "-liconv".to_string(), "-lc++".to_string()]);
    v
}

/// rustc's `native-static-libs` plus the defaults, deduplicated (frameworks as pairs).
fn merge_link_flags(rustc: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let all: Vec<String> = default_link_flags().into_iter().chain(rustc.iter().cloned()).collect();
    let mut i = 0;
    while i < all.len() {
        if all[i] == "-framework" && i + 1 < all.len() {
            if seen.insert(format!("-framework {}", all[i + 1])) {
                out.push(all[i].clone());
                out.push(all[i + 1].clone());
            }
            i += 2;
        } else {
            // The system libraries the linker adds by itself.
            if !matches!(all[i].as_str(), "-lSystem" | "-lc" | "-lm") && seen.insert(all[i].clone()) {
                out.push(all[i].clone());
            }
            i += 1;
        }
    }
    out
}

/// Boots a simulator, installs and launches the app, screenshots it after a few seconds, then
/// terminates the app and shuts the simulator down again (unless it was already running).
fn simulator_smoke(ctx: &Ctx, platform: Platform, app: &Path) -> Result<()> {
    let list = util::output(Command::new("xcrun").args(["simctl", "list", "devices", "available", "-j"]), mins(1))?;
    let v: serde_json::Value = serde_json::from_str(&list)?;
    let want = if platform == Platform::Ios { "SimRuntime.iOS" } else { "SimRuntime.xrOS" };
    let mut device = None;
    if let Some(map) = v["devices"].as_object() {
        // Newest runtime first.
        for (_, devs) in map.iter().rev().filter(|(r, _)| r.contains(want)) {
            let pick = devs.as_array().into_iter().flatten().find(|d| {
                // A plain single-display iPhone, so `simctl io screenshot` needs no --display.
                let n = d["name"].as_str().unwrap_or("");
                platform == Platform::VisionOs || (n.starts_with("iPhone") && !n.contains("Duo") && !n.contains("Fold"))
            });
            if let Some(d) = pick {
                device = Some((d["udid"].as_str().unwrap_or("").to_string(), d["state"] == "Booted"));
                break;
            }
        }
    }
    let (udid, was_booted) =
        device.with_context(|| format!("no available {want} simulator; add one in Xcode → Settings → Components"))?;
    let simctl = |args: &[&str]| util::run(Command::new("xcrun").arg("simctl").args(args), mins(4));
    if !was_booted {
        simctl(&["boot", &udid])?;
    }
    let result = (|| -> Result<()> {
        util::run(Command::new("xcrun").args(["simctl", "bootstatus", &udid]), mins(5))?;
        simctl(&["install", &udid, &app.to_string_lossy()])?;
        // On visionOS the smoke run also opens the immersive space, with no one to press Enter.
        let immersive = platform == Platform::VisionOs;
        let mut launch = Command::new("xcrun");
        launch.args(["simctl", "launch", &udid, &ctx.cfg.app_id]);
        if immersive {
            launch.env("SIMCTL_CHILD_VELAY_AUTO_IMMERSIVE", "1");
        }
        util::run(&mut launch, mins(4))?;
        std::thread::sleep(std::time::Duration::from_secs(if immersive { 16 } else { 8 }));
        // Still running after 8s means it got past startup without crashing.
        let services =
            util::output(Command::new("xcrun").args(["simctl", "spawn", &udid, "launchctl", "list"]), mins(1))?;
        anyhow::ensure!(
            services.contains(&format!("UIKitApplication:{}", ctx.cfg.app_id)),
            "the app is not running 8s after launch (crashed?); see `xcrun simctl spawn {udid} log show --last 2m`"
        );
        let shot = ctx.out.join("smoke.png");
        simctl(&["io", &udid, "screenshot", &shot.to_string_lossy()])?;
        eprintln!("  simulator screenshot: {}", shot.display());
        let target = ctx.target.name();
        if ctx.opts.dev {
            // The simulator shares this machine's network, so the game's engine server is local.
            let ticks = dev_endpoint_ticks("127.0.0.1:7878").context("the dev build's engine server didn't answer")?;
            anyhow::ensure!(
                ticks.1 > ticks.0,
                "the running game's tick isn't advancing ({} then {})",
                ticks.0,
                ticks.1
            );
            crate::proof::record(
                "dev.endpoint",
                crate::proof::Level::Simulator,
                target,
                &format!("ticks {} to {}", ticks.0, ticks.1),
            );
            if let Some(check) = ctx.opts.on_running {
                check("127.0.0.1:7878", target, &ctx.project).context("a check against the running game failed")?;
            }
        }
        if immersive {
            let log = util::output(
                Command::new("xcrun")
                    .args(["simctl", "spawn", &udid, "log", "show", "--last", "1m", "--style", "compact"])
                    .args([
                        "--predicate",
                        "eventMessage CONTAINS \"velay-immersive\" OR eventMessage CONTAINS \"BUG IN CLIENT:\"",
                    ]),
                mins(2),
            )?;
            let frames = immersive_frames(&log)?;
            crate::proof::record(
                "visionos.immersive",
                crate::proof::Level::Simulator,
                target,
                &format!("{frames} frames drawn"),
            );
        }
        simctl(&["terminate", &udid, &ctx.cfg.app_id])?;
        Ok(())
    })();
    if !was_booted {
        let _ = simctl(&["shutdown", &udid]);
    }
    result
}

/// How many frames the immersive space drew, from the simulator's log of the smoke run. A fault
/// the compositor raised against the app, or no frame at all, is an error.
fn immersive_frames(log: &str) -> Result<u32> {
    // The log tool records its own command line, which holds the text being searched for.
    let ours = |l: &&str| !l.contains("log run noninteractively");
    if let Some(fault) = log.lines().filter(ours).find(|l| l.contains("BUG IN CLIENT:") && !l.contains("KVS")) {
        anyhow::bail!("the compositor stopped the app: {}", fault.split("BUG IN CLIENT:").nth(1).unwrap_or("").trim());
    }
    let frames = log
        .lines()
        .filter_map(|l| l.split("velay-immersive drew frame ").nth(1))
        .filter_map(|rest| rest.split(':').next()?.trim().parse::<u32>().ok())
        .max();
    match frames {
        Some(n) => Ok(n),
        None if log.contains("velay-immersive open: opened") => {
            anyhow::bail!("the immersive space opened but drew no frame")
        }
        None => anyhow::bail!("the immersive space didn't open"),
    }
}

/// The running game's tick, read twice two seconds apart from its embedded engine server.
fn dev_endpoint_ticks(addr: &str) -> Result<(u64, u64)> {
    use std::io::{BufRead, BufReader, Write};
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let stream = loop {
        match std::net::TcpStream::connect(addr) {
            Ok(s) => break s,
            Err(e) if std::time::Instant::now() > deadline => return Err(e).context(format!("no server at {addr}")),
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(500)),
        }
    };
    stream.set_read_timeout(Some(std::time::Duration::from_secs(15)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;
    let mut tick = |id: u32| -> Result<u64> {
        writeln!(writer, "{}", serde_json::json!({"id": id, "method": "engine.status", "params": {}}))?;
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let v: serde_json::Value = serde_json::from_str(&line).context("the server's reply isn't JSON")?;
        v["result"]["sessions"][0]["tick"].as_u64().context("the server reports no device session")
    };
    let first = tick(1)?;
    std::thread::sleep(std::time::Duration::from_secs(2));
    Ok((first, tick(2)?))
}

#[cfg(test)]
mod smoke_tests {
    use super::*;

    #[test]
    fn the_immersive_log_is_read_for_frames_and_faults() {
        let ok = "x velay-immersive open: opened\nx velay-immersive drew frame 1: 1 views\nx velay-immersive drew frame 240: 1 views\n";
        assert_eq!(immersive_frames(ok).unwrap(), 240);
        let fault = "x exited | BUG IN CLIENT: For mixed reality experiences please use cp_drawable_compute_projection API, ran\n";
        assert!(format!("{:#}", immersive_frames(fault).unwrap_err()).contains("cp_drawable_compute_projection"));
        // The key-value store's own note isn't the compositor's.
        let kvs =
            "x [com.apple.kvs:Connection] BUG IN CLIENT OF KVS: no store\nx velay-immersive drew frame 1: 1 views\n";
        assert_eq!(immersive_frames(kvs).unwrap(), 1);
        let own = "x log[1:0] log run noninteractively, args: 'CONTAINS \"BUG IN CLIENT:\"'\nx velay-immersive drew frame 3: 1 views\n";
        assert_eq!(immersive_frames(own).unwrap(), 3);
        assert!(
            format!("{:#}", immersive_frames("x velay-immersive open: opened\n").unwrap_err()).contains("no frame")
        );
        assert!(format!("{:#}", immersive_frames("").unwrap_err()).contains("didn't open"));
    }
}
