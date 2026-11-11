//! `velay doctor`: what this machine can build for and run on, as JSON, so an agent starts a
//! session from facts instead of guesses (plan: move 7). It reports the toolchains it found (in
//! their usual places, not only through environment variables), the attached devices and
//! simulators, and anything blocking a run, such as a headset that's asleep.
//!
//! Every probe is a short, time-limited command; a tool that's missing is reported, never an error.

use crate::targets::android;
use crate::util;
use serde_json::{Value, json};
use std::process::{Command, Stdio};
use std::time::Duration;

/// A probe's output, or none if the tool is missing, fails or takes too long.
fn probe(program: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args).stderr(Stdio::null());
    util::output(&mut cmd, Duration::from_secs(20)).ok()
}

/// An attached Android device, from one line of `adb devices -l`.
#[derive(Clone, Debug, PartialEq)]
pub struct AdbDevice {
    pub serial: String,
    /// `device` when usable; `unauthorized` or `offline` otherwise.
    pub state: String,
    pub model: String,
}

/// Parses `adb devices -l`.
pub fn parse_adb_devices(text: &str) -> Vec<AdbDevice> {
    text.lines()
        .skip_while(|l| !l.starts_with("List of devices"))
        .skip(1)
        .filter_map(|l| {
            let mut parts = l.split_whitespace();
            let (serial, state) = (parts.next()?, parts.next()?);
            let model = parts.find_map(|p| p.strip_prefix("model:")).unwrap_or("").replace('_', " ");
            Some(AdbDevice { serial: serial.into(), state: state.into(), model })
        })
        .collect()
}

/// Why a launch on this device would wait or fail, from its power state and recent system log.
/// Horizon OS holds launches while the headset is off the head or a system dialog (Guardian) is up.
pub fn android_blockers(state: &str, power: &str, log: &str) -> Vec<String> {
    let mut out = Vec::new();
    match state {
        "device" => {}
        "unauthorized" => out.push("not authorized: accept the USB debugging prompt on the device".into()),
        other => out.push(format!("adb reports it as {other}: reconnect it")),
    }
    if power.contains("mWakefulness=Asleep") || power.contains("mWakefulness=Dozing") {
        out.push("asleep: wake it (on a Quest, put it on) before launching".into());
    }
    if let Some(line) = log.lines().rev().find(|l| l.contains("Launch is blocked because")) {
        let why = line.split("Launch is blocked because:").nth(1).unwrap_or("").split('.').next().unwrap_or("").trim();
        out.push(format!("the system held the last launch ({why}): clear the dialog in the headset"));
    }
    out
}

/// A simulator, from `xcrun simctl list devices available --json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Simulator {
    pub name: String,
    pub udid: String,
    /// `iOS 27.2`, `visionOS 27.0`.
    pub runtime: String,
    pub booted: bool,
}

/// Parses `simctl list devices available --json`.
pub fn parse_simulators(text: &str) -> Vec<Simulator> {
    let Ok(v) = serde_json::from_str::<Value>(text) else { return Vec::new() };
    let mut out = Vec::new();
    for (runtime, list) in v["devices"].as_object().into_iter().flatten() {
        // com.apple.CoreSimulator.SimRuntime.xrOS-27-0 -> visionOS 27.0
        let short = runtime.rsplit('.').next().unwrap_or(runtime);
        let (os, version) = short.split_once('-').unwrap_or((short, ""));
        let os = if os == "xrOS" { "visionOS" } else { os };
        let version: Vec<&str> = version.split('-').take_while(|p| p.chars().all(|c| c.is_ascii_digit())).collect();
        for d in list.as_array().into_iter().flatten() {
            out.push(Simulator {
                name: d["name"].as_str().unwrap_or("").into(),
                udid: d["udid"].as_str().unwrap_or("").into(),
                runtime: format!("{os} {}", version.join(".")),
                booted: d["state"] == "Booted",
            });
        }
    }
    out.sort_by(|a, b| (&a.runtime, &a.name, &a.udid).cmp(&(&b.runtime, &b.name, &b.udid)));
    out
}

fn android() -> (Value, Vec<Value>) {
    let sdk = android::sdk_dir();
    let ndk = android::ndk_dir();
    let tools = json!({
        "sdk": sdk.as_ref().map(|p| p.display().to_string()),
        "ndk": ndk.as_ref().map(|p| p.display().to_string()),
        "adb": probe("adb", &["version"]).is_some(),
    });
    let mut devices = Vec::new();
    for d in parse_adb_devices(&probe("adb", &["devices", "-l"]).unwrap_or_default()) {
        let shell = |args: &[&str]| {
            let mut all = vec!["-s", d.serial.as_str(), "shell"];
            all.extend(args);
            probe("adb", &all).unwrap_or_default()
        };
        let usable = d.state == "device";
        let power = if usable { shell(&["dumpsys", "power"]) } else { String::new() };
        let log = if usable {
            probe("adb", &["-s", &d.serial, "logcat", "-d", "-e", "Launch is blocked because"]).unwrap_or_default()
        } else {
            String::new()
        };
        let maker =
            if usable { shell(&["getprop", "ro.product.manufacturer"]).trim().to_string() } else { String::new() };
        devices.push(json!({
            "kind": if maker == "Oculus" { "quest" } else { "android" },
            "name": d.model,
            "serial": d.serial,
            "state": d.state,
            "blockers": android_blockers(&d.state, &power, &log),
        }));
    }
    (tools, devices)
}

fn apple() -> (Value, Vec<Value>) {
    let xcode = probe("xcodebuild", &["-version"]).and_then(|t| t.lines().next().map(String::from));
    let sims =
        parse_simulators(&probe("xcrun", &["simctl", "list", "devices", "available", "--json"]).unwrap_or_default());
    let mut runtimes: Vec<&str> = sims.iter().map(|s| s.runtime.as_str()).collect();
    runtimes.dedup();
    let tools = json!({"xcode": xcode, "simulator_runtimes": runtimes});
    // Booted ones, plus one of each kind that could be booted, so the list stays short.
    let mut devices = Vec::new();
    let mut offered = std::collections::BTreeSet::new();
    for s in &sims {
        let os = s.runtime.split(' ').next().unwrap_or("");
        if s.booted || offered.insert(os.to_string()) {
            devices.push(json!({
                "kind": "simulator", "name": s.name, "udid": s.udid, "runtime": s.runtime, "booted": s.booted,
                "blockers": Vec::<String>::new(),
            }));
        }
    }
    (tools, devices)
}

fn rust() -> Value {
    let targets: Vec<String> = probe("rustup", &["target", "list", "--installed"])
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let nightly_src = probe("rustup", &["component", "list", "--toolchain", "nightly"])
        .is_some_and(|t| t.lines().any(|l| l.starts_with("rust-src") && l.contains("installed")));
    json!({"targets": targets, "nightly_rust_src": nightly_src})
}

/// What each export target still needs on this machine (empty: ready).
fn exports(android_tools: &Value, apple_tools: &Value, rust: &Value) -> Value {
    let has_target = |t: &str| rust["targets"].as_array().is_some_and(|l| l.iter().any(|x| x == t));
    let mut android_needs = Vec::new();
    if android_tools["sdk"].is_null() {
        android_needs.push("the Android SDK (command-line tools)".to_string());
    }
    if android_tools["ndk"].is_null() {
        android_needs.push("the Android NDK (`sdkmanager \"ndk;27.2.12479018\"`)".to_string());
    }
    if !has_target("aarch64-linux-android") {
        android_needs.push("`rustup target add aarch64-linux-android`".to_string());
    }
    let xcode: Vec<String> = if apple_tools["xcode"].is_null() { vec!["Xcode".into()] } else { Vec::new() };
    let mut ios_sim = xcode.clone();
    if !has_target("aarch64-apple-ios-sim") {
        ios_sim.push("`rustup target add aarch64-apple-ios-sim`".into());
    }
    let mut vision = xcode.clone();
    if rust["nightly_rust_src"] != true {
        vision.push("nightly Rust with rust-src (visionOS targets are built with -Zbuild-std)".into());
    }
    json!({"android": android_needs, "quest": android_needs, "ios-sim": ios_sim, "visionos-sim": vision})
}

/// The whole report.
pub fn report() -> Value {
    let (android_tools, mut devices) = android();
    let (apple_tools, sims) = apple();
    devices.extend(sims);
    let rust = rust();
    let needs = exports(&android_tools, &apple_tools, &rust);
    let mut blockers: Vec<String> = devices
        .iter()
        .flat_map(|d| {
            let name = d["name"].as_str().unwrap_or("device").to_string();
            d["blockers"].as_array().into_iter().flatten().filter_map(move |b| Some(format!("{name}: {}", b.as_str()?)))
        })
        .collect();
    let cache = build_cache();
    if let Some(w) = cache["warning"].as_str() {
        blockers.push(w.to_string());
    }
    json!({
        "toolchains": {"android": android_tools, "apple": apple_tools, "rust": rust},
        "devices": devices,
        "exports_need": needs,
        "blockers": blockers,
        "build_cache": cache,
        "proofs": crate::proof::summary(),
    })
}

/// Files in a `deps/` folder worth a note: hot builds link through a folder of just its
/// libraries, so reloads stay fast, but the first build after each change to `deps/` lists it
/// all (360,000 files take about a second), and the cache keeps growing on disk.
const DEPS_FILES_WARN: usize = 50_000;

/// The cargo build cache next to this executable: how many files its `deps/` holds, and a
/// warning when that's enough to slow hot reload down.
pub fn build_cache() -> Value {
    let deps = std::env::current_exe().ok().and_then(|e| {
        let dir = e.parent()?.to_path_buf();
        [dir.join("deps"), dir.clone()].into_iter().find(|d| d.file_name().is_some_and(|n| n == "deps") && d.is_dir())
    });
    let Some(deps) = deps else { return json!({}) };
    let files = std::fs::read_dir(&deps).map(|r| r.count()).unwrap_or(0);
    let mut out = json!({"deps": deps.display().to_string(), "files": files});
    if files > DEPS_FILES_WARN {
        out["warning"] = json!(format!(
            "the build cache's deps/ holds {files} files: the first hot reload after each build lists them all, and \
             the cache keeps growing on disk; `cargo clean` (then one full build) clears it"
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adb_devices_are_parsed_with_their_state() {
        let text = "* daemon started\nList of devices attached\n2G97C5ZH600172         device usb:1-1 product:eureka model:Quest_3 device:eureka transport_id:1\nABC unauthorized usb:2\n\n";
        let d = parse_adb_devices(text);
        assert_eq!(d.len(), 2);
        assert_eq!(
            (d[0].serial.as_str(), d[0].state.as_str(), d[0].model.as_str()),
            ("2G97C5ZH600172", "device", "Quest 3")
        );
        assert_eq!(d[1].state, "unauthorized");
        assert!(parse_adb_devices("").is_empty());
    }

    #[test]
    fn a_sleeping_headset_and_a_held_launch_are_named() {
        assert!(android_blockers("device", "mWakefulness=Awake", "").is_empty());
        let asleep = android_blockers("device", "  mWakefulness=Asleep\n", "");
        assert!(asleep[0].contains("put it on"), "{asleep:?}");
        let log = "11-09 15:43:28.207  3954  4258 W [SEO] SystemUXController: Launch is blocked because: a Reprojected OS dialog is currently showing. Caching launch  for component com.velay.questtest/android.app.NativeActivity";
        let held = android_blockers("device", "mWakefulness=Awake", log);
        assert_eq!(
            held,
            [
                "the system held the last launch (a Reprojected OS dialog is currently showing): clear the dialog in the headset"
            ]
        );
        assert!(android_blockers("unauthorized", "", "")[0].contains("USB debugging"));
    }

    #[test]
    fn simulators_are_parsed_by_runtime() {
        let text = r#"{"devices": {
            "com.apple.CoreSimulator.SimRuntime.xrOS-27-0": [{"name": "Apple Vision Pro", "udid": "CAB1", "state": "Shutdown"}],
            "com.apple.CoreSimulator.SimRuntime.iOS-27-2": [{"name": "iPhone 17", "udid": "6969", "state": "Booted"}]}}"#;
        let s = parse_simulators(text);
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].runtime.as_str(), s[0].booted), ("iOS 27.2", true));
        assert_eq!((s[1].runtime.as_str(), s[1].name.as_str()), ("visionOS 27.0", "Apple Vision Pro"));
        assert!(parse_simulators("not json").is_empty());
    }

    #[test]
    fn exports_say_what_is_missing() {
        let rust = json!({"targets": ["aarch64-linux-android"], "nightly_rust_src": false});
        let n = exports(&json!({"sdk": "/sdk", "ndk": null}), &json!({"xcode": "Xcode 27"}), &rust);
        assert_eq!(n["quest"].as_array().unwrap().len(), 1);
        assert!(n["quest"][0].as_str().unwrap().contains("NDK"));
        assert!(n["ios-sim"][0].as_str().unwrap().contains("aarch64-apple-ios-sim"));
        assert!(n["visionos-sim"][0].as_str().unwrap().contains("nightly"));
    }
}
