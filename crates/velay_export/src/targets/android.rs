//! Android and Meta Quest: an APK around a NativeActivity (no Java/Kotlin code).
//!
//! ```text
//! dist/<android|quest>/
//!   <slug>.apk                    signed with the debug key (or $VELAY_ANDROID_KEYSTORE)
//!   <slug>.aab                    a phone's release: the same as the app bundle Google Play takes
//!   apk/AndroidManifest.xml       generated
//!   apk/assets/project/...        the game (extracted to internal storage on first launch)
//!   apk/lib/arm64-v8a/libvelay_game.so   (+ libopenxr_loader.so for Quest)
//!   symbols/libvelay_game.so      a release's library with its line tables, for the store's crash reports
//! ```
//!
//! Tools: the NDK's clang links the Rust `cdylib`; the SDK's `aapt2`, `zipalign` and
//! `apksigner` package and sign. `quest` adds OpenXR: the `xr` feature (an OpenXR session on
//! the runtime's Vulkan device instead of a window), the VR/immersive intent categories, the
//! OpenXR permissions and runtime-broker queries, and the Khronos loader library.

use super::play;
use crate::bundle::{self, PROJECT_DIR};
use crate::runner::{self, Build, Kind};
use crate::util::{self, mins, xml_escape};
use crate::{Ctx, ExportReport, Orientation, Target};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Builds the APK (or, without an NDK, everything but the native library, and says what to install).
pub fn build(ctx: &Ctx) -> Result<ExportReport> {
    let quest = ctx.target == Target::Quest;
    let stage = ctx.out.join("apk");
    util::remove(&stage)?;
    util::write(&stage.join("AndroidManifest.xml"), manifest(ctx, quest))?;
    bundle::stage_project(&ctx.project, &stage.join("assets").join(PROJECT_DIR))?;
    bundle::write_icon(&ctx.project, &ctx.cfg, 192, &stage.join("res/mipmap-xxxhdpi/ic_launcher.png"))?;
    let dir = runner::generate(ctx, if quest { &["xr"] } else { &[] })?;
    let mut notes = vec![];
    if quest {
        notes.push("Sideload with `adb install -r <apk>` (Quest in developer mode), or upload to the Horizon Store dashboard; store builds need a release keystore (VELAY_ANDROID_KEYSTORE).".into());
    } else {
        notes.push("Install with `adb install -r <apk>`.".into());
        if for_play(ctx) {
            notes.push(
                "Google Play takes the `.aab` beside it, signed with your upload key (VELAY_ANDROID_KEYSTORE).".into(),
            );
        }
    }
    if ctx.opts.generate_only {
        return Ok(ExportReport { target: ctx.target, artifact: stage, notes });
    }

    let sdk = sdk_dir()
        .context("no Android SDK; install the command-line tools and set ANDROID_HOME (see docs/export.md)")?;
    // A library from an earlier export would name the wrong lines for this one.
    let symbols = ctx.out.join("symbols");
    util::remove(&symbols)?;
    // The native library: prebuilt (CI, another machine) or built here with the NDK.
    let lib = match std::env::var_os("VELAY_ANDROID_LIB") {
        Some(p) => PathBuf::from(p),
        None => {
            let ndk = ndk_dir().with_context(|| {
                format!(
                    "no Android NDK, so the game can't be linked for Android. Install it with\n  \
                     {}/cmdline-tools/latest/bin/sdkmanager \"ndk;27.2.12479018\"\n\
                     (or set ANDROID_NDK_HOME), then run this again. The manifest and assets are in {}.",
                    sdk.display(),
                    stage.display()
                )
            })?;
            let mut b = Build::new(ctx, &dir, Kind::CDylib);
            ndk_env(&mut b.cmd, &ndk, ctx.cfg.min_os.android_api)?;
            if ctx.opts.release {
                b.cmd.env("CARGO_PROFILE_RELEASE_DEBUG", "line-tables-only");
            }
            let lib = b.run(ctx.target)?;
            check_cxx_runtime(&ndk, &lib)?;
            if ctx.opts.release { split_symbols(&ndk, &lib, &symbols, &ctx.out)? } else { lib }
        }
    };
    let libdir = stage.join("lib/arm64-v8a");
    std::fs::create_dir_all(&libdir)?;
    std::fs::copy(&lib, libdir.join("libvelay_game.so")).with_context(|| format!("copying {}", lib.display()))?;
    if symbols.is_dir() {
        util::remove(&lib)?;
        notes.push(format!("Debug symbols for the store's crash reports: {}.", symbols.display()));
    }
    if quest {
        let loader = openxr_loader(ctx)?;
        std::fs::copy(&loader, libdir.join("libopenxr_loader.so"))?;
        // The Horizon Store (entitlement, purchases, achievements) through Meta's Platform SDK.
        if ctx.cfg.meta_app_id.is_some() {
            let platform = meta_platform_loader(ctx)?;
            std::fs::copy(&platform, libdir.join("libovrplatformloader.so"))?;
        }
        if let Some(splash) = &ctx.cfg.quest.splash {
            let from = ctx.project.join(splash);
            std::fs::copy(&from, stage.join("assets").join(SPLASH_ASSET))
                .with_context(|| format!("copying the Quest splash {}", from.display()))?;
        }
    }
    let apk = package(ctx, &sdk, &stage)?;
    Ok(ExportReport { target: ctx.target, artifact: apk, notes })
}

/// Where an Android SDK may be: the environment first, then where Android Studio and Homebrew
/// put it.
fn sdk_candidates() -> Vec<PathBuf> {
    let home = std::env::var("HOME").map(PathBuf::from).ok();
    ["ANDROID_HOME", "ANDROID_SDK_ROOT"]
        .iter()
        .filter_map(|v| std::env::var_os(v).map(PathBuf::from))
        .chain(home.iter().flat_map(|h| [h.join("Library/Android/sdk"), h.join("Android/Sdk")]))
        .chain(
            ["/opt/homebrew/share/android-commandlinetools", "/usr/local/share/android-commandlinetools"]
                .map(PathBuf::from),
        )
        .filter(|p| p.join("platforms").is_dir())
        .collect()
}

/// The Android SDK to package with: the first candidate that has build tools.
pub(crate) fn sdk_dir() -> Option<PathBuf> {
    let all = sdk_candidates();
    all.iter().find(|p| p.join("build-tools").is_dir()).or(all.first()).cloned()
}

/// `$ANDROID_NDK_HOME`, `$ANDROID_NDK_ROOT`, or the newest `ndk/<version>` in any SDK found. The
/// NDK is often in a different SDK folder from the one an editor installed.
pub(crate) fn ndk_dir() -> Option<PathBuf> {
    for v in ["ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "NDK_HOME"] {
        if let Some(p) = std::env::var_os(v).map(PathBuf::from).filter(|p| p.join("toolchains").is_dir()) {
            return Some(p);
        }
    }
    let mut found: Vec<PathBuf> = sdk_candidates()
        .iter()
        .filter_map(|sdk| newest_child(&sdk.join("ndk")))
        .filter(|p| p.join("toolchains").is_dir())
        .collect();
    found.sort_by_key(|p| version_key(&p.file_name().unwrap_or_default().to_string_lossy()));
    found.pop()
}

fn newest_child(dir: &Path) -> Option<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    v.sort_by_key(|p| version_key(&p.file_name().unwrap_or_default().to_string_lossy()));
    v.pop()
}

/// `36.1.0` → `[36, 1, 0]`, so versions sort numerically.
fn version_key(s: &str) -> Vec<u64> {
    s.split(|c: char| !c.is_ascii_digit()).filter_map(|p| p.parse().ok()).collect()
}

/// Points cargo and the `cc` crate at the NDK's clang for `aarch64-linux-android<api>`.
fn ndk_env(cmd: &mut Command, ndk: &Path, api: u32) -> Result<()> {
    let prebuilt = newest_child(&ndk.join("toolchains/llvm/prebuilt")).context("NDK has no llvm toolchain")?;
    let bin = prebuilt.join("bin");
    let clang = bin.join(format!("aarch64-linux-android{api}-clang"));
    anyhow::ensure!(clang.exists(), "{} is missing (is API {api} supported by this NDK?)", clang.display());
    cmd.env("CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER", &clang)
        .env("CC_aarch64_linux_android", &clang)
        .env("CXX_aarch64_linux_android", bin.join(format!("aarch64-linux-android{api}-clang++")))
        .env("AR_aarch64_linux_android", bin.join("llvm-ar"))
        .env("ANDROID_NDK_HOME", ndk)
        // C++ code in the dependencies needs the C++ runtime inside the library: Android's own
        // libstdc++ is a stub without exception support, and the game then fails to load on
        // the device ("cannot locate symbol __gxx_personality_v0").
        .env("CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS", ANDROID_RUSTFLAGS);
    Ok(())
}

/// The C++ runtime (see `ndk_env`), and a build ID, which is how a crash report finds the symbols
/// of the library it came from. Newer phones have 16 KB memory pages, and Play takes no library laid
/// out for 4 KB ones only.
const ANDROID_RUSTFLAGS: &str = "-C link-arg=-lc++_static -C link-arg=-lc++abi -C link-arg=-Wl,--build-id=sha1 \
     -C link-arg=-Wl,-z,max-page-size=16384";

/// Keeps a release's library whole in `symbols/`, and returns the copy players download: the same
/// one without its line tables. Function names stay in it, so a trace on the device has them too.
fn split_symbols(ndk: &Path, lib: &Path, symbols: &Path, out: &Path) -> Result<PathBuf> {
    let bin = newest_child(&ndk.join("toolchains/llvm/prebuilt")).context("NDK has no llvm toolchain")?.join("bin");
    std::fs::create_dir_all(symbols)?;
    std::fs::copy(lib, symbols.join("libvelay_game.so")).with_context(|| format!("copying {}", lib.display()))?;
    let stripped = out.join("libvelay_game.stripped.so");
    util::run(Command::new(bin.join("llvm-objcopy")).arg("--strip-debug").arg(lib).arg(&stripped), mins(2))?;
    Ok(stripped)
}

/// Fails if the library needs C++ runtime symbols that nothing it loads provides, which would
/// only show up as a black screen on the device.
fn check_cxx_runtime(ndk: &Path, lib: &Path) -> Result<()> {
    let bin = newest_child(&ndk.join("toolchains/llvm/prebuilt")).context("NDK has no llvm toolchain")?.join("bin");
    let undefined = util::output(Command::new(bin.join("llvm-nm")).args(["-D", "--undefined-only"]).arg(lib), mins(2))?;
    let missing = missing_cxx_symbols(&undefined);
    anyhow::ensure!(
        missing.is_empty(),
        "{} would not load on the device: it needs C++ runtime symbols that aren't linked in ({})",
        lib.display(),
        missing.join(", ")
    );
    Ok(())
}

/// The C++ runtime symbols in `llvm-nm --undefined-only` output (exception handling and RTTI).
fn missing_cxx_symbols(nm: &str) -> Vec<String> {
    nm.lines()
        .filter_map(|l| l.split_whitespace().last())
        // A versioned symbol (`name@LIBC`) is one a system library provides.
        .filter(|s| !s.contains('@'))
        .filter(|s| {
            s.starts_with("__gxx_") || s.starts_with("__cxa_") || s.starts_with("_ZTV") || s.starts_with("_ZSt")
        })
        .map(String::from)
        .take(5)
        .collect()
}

/// The Khronos OpenXR loader for Android this engine builds against, pinned by content.
const LOADER_VERSION: &str = "1.1.65";
const LOADER_AAR_SHA256: &str = "a298c326085b09181c85235fb04d37510939bd30938ed4322c093c09780e8643";

/// The OpenXR loader `.so` for Quest: `$VELAY_OPENXR_LOADER`, `<project>/android/libopenxr_loader.so`,
/// or the pinned Khronos release, downloaded once from Maven Central and checked against its hash.
fn openxr_loader(ctx: &Ctx) -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("VELAY_OPENXR_LOADER")
        .map(PathBuf::from)
        .into_iter()
        .chain([ctx.project.join("android/libopenxr_loader.so")])
        .find(|p| p.exists())
    {
        return Ok(p);
    }
    let cache = ctx.engine.join("target/velay-export/cache").join(format!("openxr-loader-{LOADER_VERSION}"));
    let so = cache.join("jni/arm64-v8a/libopenxr_loader.so");
    if so.exists() {
        return Ok(so);
    }
    let offline = "put libopenxr_loader.so (arm64-v8a) at <project>/android/ or set VELAY_OPENXR_LOADER";
    std::fs::create_dir_all(&cache)?;
    let aar = cache.join("loader.aar");
    let url = format!(
        "https://repo1.maven.org/maven2/org/khronos/openxr/openxr_loader_for_android/{LOADER_VERSION}/openxr_loader_for_android-{LOADER_VERSION}.aar"
    );
    util::run(Command::new("curl").args(["-fsSL", "--max-time", "120", "-o"]).arg(&aar).arg(&url), mins(3))
        .with_context(|| format!("couldn't download the OpenXR loader; to build offline, {offline}"))?;
    let got = sha256(&aar)?;
    if got != LOADER_AAR_SHA256 {
        util::remove(&aar)?;
        anyhow::bail!(
            "the downloaded OpenXR loader doesn't match its pinned hash (got {got}); nothing was used. To supply one yourself, {offline}"
        );
    }
    util::run(
        Command::new("unzip").arg("-qo").arg(&aar).arg("jni/arm64-v8a/libopenxr_loader.so").arg("-d").arg(&cache),
        mins(1),
    )?;
    anyhow::ensure!(so.exists(), "the OpenXR loader archive has no arm64-v8a library");
    Ok(so)
}

/// Meta's Platform SDK for Android this engine binds (its C API), pinned by content.
const PLATFORM_SDK_VERSION: &str = "77.0.1";
const PLATFORM_SDK_AAR_SHA256: &str = "3d64b23d4cdfcc88a38758a7b403c5784eacc208b5ab6296e814e77dfa3fc9d3";
/// Where the Quest splash goes in the APK, as Horizon OS looks for it.
const SPLASH_ASSET: &str = "vr_splash.png";

/// Meta's Platform SDK loader `.so` for a Quest build with `meta_app_id`:
/// `$VELAY_META_PLATFORM_LOADER`, `<project>/android/libovrplatformloader.so`, or the pinned
/// release, downloaded once from Maven Central and checked against its hash.
fn meta_platform_loader(ctx: &Ctx) -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("VELAY_META_PLATFORM_LOADER")
        .map(PathBuf::from)
        .into_iter()
        .chain([ctx.project.join("android/libovrplatformloader.so")])
        .find(|p| p.exists())
    {
        return Ok(p);
    }
    let cache = ctx.engine.join("target/velay-export/cache").join(format!("meta-platform-sdk-{PLATFORM_SDK_VERSION}"));
    let so = cache.join("jni/arm64-v8a/libovrplatformloader.so");
    if so.exists() {
        return Ok(so);
    }
    let offline = "put libovrplatformloader.so (arm64-v8a) at <project>/android/ or set VELAY_META_PLATFORM_LOADER";
    std::fs::create_dir_all(&cache)?;
    let aar = cache.join("platform-sdk.aar");
    let url = format!(
        "https://repo1.maven.org/maven2/com/meta/horizon/platform/ovr/android-platform-sdk/{v}/android-platform-sdk-{v}.aar",
        v = PLATFORM_SDK_VERSION
    );
    util::run(Command::new("curl").args(["-fsSL", "--max-time", "120", "-o"]).arg(&aar).arg(&url), mins(3))
        .with_context(|| format!("couldn't download Meta's Platform SDK; to build offline, {offline}"))?;
    let got = sha256(&aar)?;
    if got != PLATFORM_SDK_AAR_SHA256 {
        util::remove(&aar)?;
        anyhow::bail!(
            "the downloaded Platform SDK doesn't match its pinned hash (got {got}); nothing was used. To supply one yourself, {offline}"
        );
    }
    util::run(
        Command::new("unzip").arg("-qo").arg(&aar).arg("jni/arm64-v8a/libovrplatformloader.so").arg("-d").arg(&cache),
        mins(1),
    )?;
    anyhow::ensure!(so.exists(), "the Platform SDK archive has no arm64-v8a loader");
    Ok(so)
}

/// A file's SHA-256, by the system tool (`shasum` on macOS, `sha256sum` on Linux).
pub(super) fn sha256(file: &Path) -> Result<String> {
    let out = util::output(Command::new("shasum").args(["-a", "256"]).arg(file), mins(1))
        .or_else(|_| util::output(Command::new("sha256sum").arg(file), mins(1)))
        .context("no shasum or sha256sum to check the download with")?;
    Ok(out.split_whitespace().next().unwrap_or("").to_string())
}

/// The Java half of Google sign-in (`dev.velay.VelayAuth`), compiled into the APK when the game
/// turns it on.
pub const VELAY_AUTH_JAVA: &str = include_str!("VelayAuth.java");

/// A phone's activity (`dev.velay.VelayPhone`): the whole screen, the keyboard, the camera's cutout.
pub const VELAY_PHONE_JAVA: &str = include_str!("VelayPhone.java");

/// Whether this export signs in with Google (`export.sign_in` has `google`).
pub(super) fn google_sign_in(ctx: &Ctx) -> bool {
    ctx.target == Target::Android && ctx.cfg.sign_in.iter().any(|p| p == "google")
}

/// The activity of a game that links open (`dev.velay.VelayActivity`), in place of the system's.
pub const VELAY_ACTIVITY_JAVA: &str = include_str!("VelayActivity.java");

/// Google sign-in before Android 14 (`dev.velay.VelaySignIn`).
pub const VELAY_SIGN_IN_JAVA: &str = include_str!("VelaySignIn.java");

/// The Java half of Google Play purchases (`dev.velay.VelayBilling`).
pub const VELAY_BILLING_JAVA: &str = include_str!("VelayBilling.java");

/// The Java this export needs, by class name: none for a game that uses none of it, which is then
/// built without a JDK.
pub fn java_sources(ctx: &Ctx) -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    if google_sign_in(ctx) {
        out.push(("VelayAuth", VELAY_AUTH_JAVA));
    }
    let phone = ctx.target == Target::Android;
    if phone || !ctx.cfg.links.is_empty() {
        out.push(("VelayActivity", VELAY_ACTIVITY_JAVA));
    }
    if phone {
        out.push(("VelayPhone", VELAY_PHONE_JAVA));
    }
    if play::signs_in_old_phones(ctx) {
        out.push(("VelaySignIn", VELAY_SIGN_IN_JAVA));
    }
    if play::sells(ctx) {
        out.push(("VelayBilling", VELAY_BILLING_JAVA));
    }
    out
}

/// Whether this export also makes the app bundle Google Play takes: a phone's release.
fn for_play(ctx: &Ctx) -> bool {
    ctx.target == Target::Android && ctx.opts.release && !ctx.opts.dev
}

/// Compiles `java` (classes of `dev.velay`) and the `R` classes under `generated` against the newest
/// platform's `android.jar` and `jars`, and dexes the lot to `classes.dex` (and `classes2.dex`, ...)
/// in `out`. Needs a JDK (`javac`).
fn dex(ctx: &Ctx, sdk: &Path, out: &Path, java: &[(&str, &str)], generated: &Path, jars: &[PathBuf]) -> Result<()> {
    let tools = newest_child(&sdk.join("build-tools")).context("no Android build-tools")?;
    let platform = newest_child(&sdk.join("platforms")).context("no Android platform")?;
    let android_jar = platform.join("android.jar");
    let work = ctx.work.join("java");
    util::remove(&work)?;
    let mut sources = Vec::new();
    for (name, code) in java {
        let src = work.join(format!("dev/velay/{name}.java"));
        util::write(&src, code)?;
        sources.push(src);
    }
    files_named(generated, "java", &mut sources)?;
    let classes = work.join("classes");
    let classpath = std::env::join_paths(std::iter::once(&android_jar).chain(jars))?;
    std::fs::create_dir_all(&classes)?;
    util::run(
        Command::new("javac")
            .args(["-source", "17", "-target", "17", "-Xlint:-options", "-classpath"])
            .arg(&classpath)
            .arg("-d")
            .arg(&classes)
            .args(&sources),
        mins(2),
    )
    .context("Google sign-in, Google Play purchases and export.links need a JDK (javac) to build their Java half")?;
    // As one file: the `R` classes are hundreds, too many to name on a command line.
    let compiled = work.join("velay.jar");
    util::run(Command::new("zip").args(["-q", "-r", "-0"]).arg(&compiled).arg(".").current_dir(&classes), mins(1))?;
    std::fs::create_dir_all(out)?;
    util::run(
        Command::new(tools.join("d8"))
            .arg(if ctx.opts.release { "--release" } else { "--debug" })
            .arg("--lib")
            .arg(&android_jar)
            .args(["--min-api", &ctx.cfg.min_os.android_api.to_string(), "--output"])
            .arg(out)
            .arg(&compiled)
            .args(jars),
        mins(2),
    )?;
    Ok(())
}

/// Adds every file under `dir` with this extension to `out`, in a fixed order. No `dir`, no files.
fn files_named(dir: &Path, extension: &str, out: &mut Vec<PathBuf>) -> Result<()> {
    let from = out.len();
    let mut open = Vec::new();
    if dir.is_dir() {
        open.push(dir.to_path_buf());
    }
    while let Some(d) = open.pop() {
        for entry in std::fs::read_dir(&d).with_context(|| format!("reading {}", d.display()))? {
            let path = entry?.path();
            if path.is_dir() {
                open.push(path);
            } else if path.extension().is_some_and(|e| e == extension) {
                out.push(path);
            }
        }
    }
    out[from..].sort();
    Ok(())
}

/// The activity's `<intent-filter>` for each of `export.links`: a verified app link, so a tap goes
/// straight to the game once the site's `assetlinks.json` names it.
fn link_filters(links: &[String]) -> String {
    let mut out = String::new();
    for link in links {
        let Some((scheme, rest)) = link.split_once("://") else { continue };
        let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
        out.push_str(&format!(
            r#"            <intent-filter android:autoVerify="true">
                <action android:name="android.intent.action.VIEW" />
                <category android:name="android.intent.category.DEFAULT" />
                <category android:name="android.intent.category.BROWSABLE" />
                <data android:scheme="{scheme}" android:host="{host}" android:pathPrefix="/{path}" />
            </intent-filter>
"#,
            scheme = xml_escape(scheme),
            host = xml_escape(host),
            path = xml_escape(path),
        ));
    }
    out
}

/// Whether the game uses the network: it says so, or something it turned on does.
fn online(ctx: &Ctx, quest: bool) -> bool {
    let c = &ctx.cfg;
    c.network || c.play_billing || !c.links.is_empty() || !c.sign_in.is_empty() || (quest && c.meta_app_id.is_some())
}

/// aapt2 (manifest + icon + assets) → zip in the native libs and dex files → zipalign → apksigner,
/// and for Google Play the same as an app bundle.
fn package(ctx: &Ctx, sdk: &Path, stage: &Path) -> Result<PathBuf> {
    let tools =
        newest_child(&sdk.join("build-tools")).context("no Android build-tools; install them with sdkmanager")?;
    let platform =
        newest_child(&sdk.join("platforms")).context("no Android platform; `sdkmanager \"platforms;android-35\"`")?;
    let android_jar = platform.join("android.jar");
    let work = ctx.work.join("apk");
    util::remove(&work)?;
    std::fs::create_dir_all(&work)?;
    let flat = work.join("res.zip");
    util::run(
        Command::new(tools.join("aapt2")).arg("compile").arg("--dir").arg(stage.join("res")).arg("-o").arg(&flat),
        mins(2),
    )?;
    let libraries = play::libraries(ctx, &tools)?;
    // Where aapt2 writes the `R` classes the libraries' code reads.
    let generated = work.join("generated");
    let unsigned = work.join("unsigned.apk");
    let target_sdk = ctx.cfg.android_target_api.map(u64::from).unwrap_or_else(|| {
        version_key(&platform.file_name().unwrap_or_default().to_string_lossy()).first().copied().unwrap_or(35)
    });
    util::run(
        Command::new(tools.join("aapt2"))
            .arg("link")
            .arg("-o")
            .arg(&unsigned)
            .arg("-I")
            .arg(&android_jar)
            .arg("--manifest")
            .arg(stage.join("AndroidManifest.xml"))
            .args(["--min-sdk-version", &ctx.cfg.min_os.android_api.to_string()])
            .args(["--target-sdk-version", &target_sdk.to_string()])
            .args(["--version-code", &ctx.cfg.build.to_string(), "--version-name", &ctx.cfg.version])
            .args(if libraries.packages.is_empty() {
                Vec::new()
            } else {
                vec![
                    "--extra-packages".into(),
                    libraries.packages.join(":"),
                    "--java".into(),
                    generated.display().to_string(),
                ]
            })
            .arg("-A")
            .arg(stage.join("assets"))
            .arg(&flat)
            .args(&libraries.resources),
        mins(5),
    )?;
    // The Java half of what the game turned on, when there is any.
    let java = java_sources(ctx);
    let code = work.join("dex");
    if !java.is_empty() {
        dex(ctx, sdk, &code, &java, &generated, &libraries.jars)?;
    }
    let aab = if for_play(ctx) { Some(play::bundle(ctx, &tools, &unsigned, &code, stage, &work)?) } else { None };
    // aapt2 doesn't take native libraries; add them uncompressed so they can load in place.
    util::run(Command::new("zip").args(["-q", "-r", "-0"]).arg(&unsigned).arg("lib").current_dir(stage), mins(5))?;
    if code.is_dir() {
        util::run(Command::new("zip").args(["-q", "-r"]).arg(&unsigned).arg(".").current_dir(&code), mins(1))?;
    }
    let aligned = work.join("aligned.apk");
    util::run(
        Command::new(tools.join("zipalign")).args(["-f", "-P", "16", "4"]).arg(&unsigned).arg(&aligned),
        mins(2),
    )?;
    let apk = ctx.out.join(format!("{}.apk", ctx.cfg.slug()));
    // A release key's password goes to apksigner by the variable's name, never on the command
    // line, which the export prints and the process list shows.
    let (keystore, pass, alias) = match std::env::var_os("VELAY_ANDROID_KEYSTORE") {
        Some(k) => {
            anyhow::ensure!(
                std::env::var_os("VELAY_ANDROID_KEYSTORE_PASS").is_some(),
                "set VELAY_ANDROID_KEYSTORE_PASS"
            );
            (
                PathBuf::from(k),
                "env:VELAY_ANDROID_KEYSTORE_PASS".to_string(),
                std::env::var("VELAY_ANDROID_KEY_ALIAS").unwrap_or_else(|_| "release".into()),
            )
        }
        None => (debug_keystore()?, "pass:android".into(), "androiddebugkey".into()),
    };
    util::run(
        Command::new(tools.join("apksigner"))
            .args(["sign", "--ks"])
            .arg(&keystore)
            .args(["--ks-key-alias", &alias, "--ks-pass", &pass, "--out"])
            .arg(&apk)
            .arg(&aligned),
        mins(3),
    )?;
    let signed = ctx.out.join(format!("{}.aab", ctx.cfg.slug()));
    // One from an earlier export isn't this build's.
    util::remove(&signed)?;
    if let Some(aab) = aab {
        // A bundle is signed as a jar is; Play checks it and signs what players download itself.
        let (flag, pass) = match pass.split_once(':') {
            Some(("env", name)) => ("-storepass:env", name),
            _ => ("-storepass", "android"),
        };
        util::run(
            Command::new("jarsigner")
                .args(["-sigalg", "SHA256withRSA", "-digestalg", "SHA-256", "-keystore"])
                .arg(&keystore)
                .args([flag, pass, "-signedjar"])
                .arg(&signed)
                .arg(&aab)
                .arg(&alias),
            mins(3),
        )
        .context("signing the app bundle needs a JDK (jarsigner)")?;
    }
    Ok(apk)
}

/// `~/.android/debug.keystore`, created with the standard debug credentials if missing.
fn debug_keystore() -> Result<PathBuf> {
    let home = std::env::var("HOME").context("no HOME")?;
    let ks = PathBuf::from(home).join(".android/debug.keystore");
    if !ks.exists() {
        std::fs::create_dir_all(ks.parent().unwrap())?;
        util::run(
            Command::new("keytool")
                .args(["-genkeypair", "-keystore"])
                .arg(&ks)
                .args(["-storepass", "android", "-alias", "androiddebugkey", "-keypass", "android"])
                .args(["-keyalg", "RSA", "-keysize", "2048", "-validity", "10000"])
                .args(["-dname", "CN=Android Debug,O=Android,C=US"]),
            mins(1),
        )
        .context("creating the debug keystore needs a JDK (keytool)")?;
    }
    if !ks.exists() {
        bail!("{} is missing", ks.display());
    }
    Ok(ks)
}

/// A dev build serves agents over TCP, and Meta's Platform SDK talks to the store, which Android
/// refuses without this; other store builds don't ask for network access they don't use.
fn dev_permission(dev: bool) -> &'static str {
    if dev { "    <uses-permission android:name=\"android.permission.INTERNET\" />\n" } else { "" }
}

/// A phone taps under a button's press and for the game's `haptic` events.
const VIBRATE: &str = "    <uses-permission android:name=\"android.permission.VIBRATE\" />\n";

/// The manifest: NativeActivity loading `libvelay_game.so`, Vulkan required; Quest adds the
/// OpenXR permissions, runtime-broker queries, head-tracking feature and the VR intent categories,
/// and asks for passthrough, hand tracking and the controllers' models. Horizon OS gives an app none unless its manifest
/// names them: `XR_FB_passthrough` fails to start without the feature, and hands never arrive (no
/// aim pose, no pinch) without the hand-tracking feature and permission. Both are optional, so the
/// app still installs where they are off.
pub fn manifest(ctx: &Ctx, quest: bool) -> String {
    let c = &ctx.cfg;
    let orientation = match (quest, c.orientation) {
        (true, _) => "landscape",
        (_, Orientation::Landscape) => "sensorLandscape",
        (_, Orientation::Portrait) => "sensorPortrait",
        (_, Orientation::Any) => "fullSensor",
    };
    let q = &c.quest;
    let (xr_head, xr_app, xr_intent) = if quest {
        (
            format!(
                r#"    <uses-feature android:name="android.hardware.vr.headtracking" android:required="true" android:version="1" />
    <uses-permission android:name="org.khronos.openxr.permission.OPENXR" />
    <uses-permission android:name="org.khronos.openxr.permission.OPENXR_SYSTEM" />
    <uses-feature android:name="com.oculus.feature.PASSTHROUGH" android:required="{passthrough}" />
{boundaryless}    <uses-feature android:name="oculus.software.handtracking" android:required="false" />
    <uses-feature android:name="com.oculus.feature.RENDER_MODEL" android:required="false" />
    <uses-permission android:name="com.oculus.permission.RENDER_MODEL" />
    <uses-permission android:name="com.oculus.permission.HAND_TRACKING" />
{camera}    <queries>
        <provider android:authorities="org.khronos.openxr.runtime_broker;org.khronos.openxr.system_runtime_broker" />
        <intent>
            <action android:name="org.khronos.openxr.OpenXRRuntimeService" />
        </intent>
    </queries>
"#,
                passthrough = q.passthrough_required,
                // The room blur reads the passthrough cameras.
                camera = if q.headset_camera {
                    "    <uses-permission android:name=\"android.permission.CAMERA\" />\n    <uses-permission android:name=\"horizonos.permission.HEADSET_CAMERA\" />\n"
                } else {
                    ""
                },
                boundaryless = if q.boundaryless {
                    "    <uses-feature android:name=\"com.oculus.feature.BOUNDARYLESS_APP\" android:required=\"true\" />\n"
                } else {
                    ""
                },
            ),
            // Focus-aware: the system menu opens over the game, which keeps drawing
            // (`HostState::unfocused`), instead of the game being suspended.
            format!(
                r#"        <meta-data android:name="com.oculus.supportedDevices" android:value="{devices}" />
        <meta-data android:name="com.oculus.handtracking.version" android:value="V2.0" />
        <meta-data android:name="com.oculus.vr.focusaware" android:value="true" />
{splash}"#,
                devices = xml_escape(&q.devices.join("|")),
                splash = if q.splash.is_some() {
                    r#"        <meta-data android:name="com.oculus.ossplash" android:value="true" />
        <meta-data android:name="com.oculus.ossplash.type" android:value="mono" />
        <meta-data android:name="com.oculus.ossplash.colorspace" android:value="Rec.709" />
        <meta-data android:name="com.oculus.ossplash.background" android:value="passthrough-contextual" />
"#
                } else {
                    ""
                },
            ),
            r#"                <category android:name="com.oculus.intent.category.VR" />
                <category android:name="org.khronos.openxr.intent.category.IMMERSIVE_HMD" />
"#
            .to_string(),
        )
    } else {
        (String::new(), String::new(), String::new())
    };
    let (play_head, play_app) = play::manifest_parts(ctx);
    format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<!-- Generated by `velay export`. -->
<manifest xmlns:android="http://schemas.android.com/apk/res/android"
    package="{id}"
    android:versionCode="{build}"
    android:versionName="{version}"
    android:installLocation="auto">
    <uses-feature android:name="android.hardware.vulkan.version" android:version="0x401000" android:required="true" />
    <uses-feature android:name="android.hardware.vulkan.level" android:version="0" android:required="true" />
{dev_net}{vibrate}{play_head}{xr_head}    <application
        android:label="{name}"
        android:icon="@mipmap/ic_launcher"
        android:hasCode="{has_code}"
        android:extractNativeLibs="false"
        android:allowBackup="true"
        android:appCategory="game"
        android:isGame="true">
{xr_app}{play_app}        <activity
            android:name="{activity}"
            android:exported="true"
            android:launchMode="singleTask"
{recents}            android:screenOrientation="{orientation}"
            android:resizeableActivity="false"
            android:configChanges="colorMode|density|fontScale|keyboard|keyboardHidden|layoutDirection|locale|mcc|mnc|navigation|orientation|screenLayout|screenSize|smallestScreenSize|touchscreen|uiMode"
            android:theme="@android:style/Theme.Black.NoTitleBar.Fullscreen">
            <meta-data android:name="android.app.lib_name" android:value="velay_game" />
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
{xr_intent}            </intent-filter>
{links}        </activity>
    </application>
</manifest>
"#,
        dev_net = dev_permission(ctx.opts.dev || online(ctx, quest)),
        vibrate = if quest { "" } else { VIBRATE },
        // A headset's recent apps would show a 2D thumbnail of an immersive game.
        recents = if quest { "            android:excludeFromRecents=\"true\"\n" } else { "" },
        has_code = !java_sources(ctx).is_empty(),
        activity = match (quest, c.links.is_empty()) {
            (false, _) => "dev.velay.VelayPhone",
            (true, false) => "dev.velay.VelayActivity",
            (true, true) => "android.app.NativeActivity",
        },
        links = link_filters(&c.links),
        id = xml_escape(&c.app_id),
        build = c.build,
        version = xml_escape(&c.version),
        name = xml_escape(&c.display_name),
    )
}

#[cfg(test)]
mod manifest_tests {
    use super::dev_permission;

    #[test]
    fn only_dev_builds_ask_for_the_network() {
        assert!(dev_permission(true).contains("android.permission.INTERNET"));
        assert_eq!(dev_permission(false), "");
    }
}

#[cfg(test)]
mod loader_tests {
    use super::*;

    fn ctx(sign_in: &[&str]) -> Ctx {
        let dir = std::env::temp_dir().join(format!("velay_android_ctx_{}_{}", std::process::id(), sign_in.len()));
        let cfg =
            crate::ExportConfig { sign_in: sign_in.iter().map(|s| s.to_string()).collect(), ..Default::default() };
        Ctx {
            project: dir.clone(),
            cfg,
            target: Target::Android,
            opts: Default::default(),
            out: dir.join("out"),
            engine: crate::engine_dir(),
            work: dir.join("work"),
        }
    }

    #[test]
    fn google_sign_in_turns_on_the_apks_code() {
        let mut quest = ctx(&[]);
        quest.target = Target::Quest;
        assert!(manifest(&quest, true).contains(r#"android:hasCode="false""#));
        assert!(manifest(&ctx(&["google"]), false).contains(r#"android:hasCode="true""#));
    }

    #[test]
    fn links_open_the_game_and_bring_its_own_activity() {
        let plain = manifest(&ctx(&[]), false);
        assert!(plain.contains(r#"android:name="dev.velay.VelayPhone""#) && !plain.contains("BROWSABLE"));
        assert!(!plain.contains("INTERNET"), "a game that asks for nothing gets nothing");
        let mut c = ctx(&[]);
        c.cfg.links = vec!["https://example.com/join/".into()];
        let m = manifest(&c, false);
        assert!(m.contains(r#"hasCode="true""#));
        c.target = Target::Quest;
        assert!(manifest(&c, true).contains(r#"android:name="dev.velay.VelayActivity""#));
        assert!(m.contains(r#"android:scheme="https" android:host="example.com" android:pathPrefix="/join/""#));
        assert!(m.contains(r#"android:autoVerify="true""#) && m.contains("INTERNET"));
    }

    #[test]
    fn a_release_build_asks_for_the_network_when_the_game_uses_it() {
        let mut c = ctx(&[]);
        c.cfg.network = true;
        assert!(manifest(&c, false).contains("android.permission.INTERNET"));
        assert!(manifest(&ctx(&["google"]), false).contains("android.permission.INTERNET"));
    }

    #[test]
    fn a_game_that_sells_through_play_brings_its_billing_library() {
        let mut c = ctx(&[]);
        assert!(!manifest(&c, false).contains("billing"));
        c.cfg.play_billing = true;
        let m = manifest(&c, false);
        for name in ["com.android.vending.BILLING", "ProxyBillingActivityV2", "android.permission.INTERNET"] {
            assert!(m.contains(name), "{name} in the manifest");
        }
        assert!(m.contains(r#"hasCode="true""#) && !m.contains("@BILLING@"));
        c.target = Target::Quest;
        assert!(!manifest(&c, true).contains("com.android.vending"), "a headset has no Google Play");
        assert!(java_sources(&c).is_empty());
    }

    #[test]
    fn a_phone_older_than_android_14_signs_in_through_play_services() {
        let m = manifest(&ctx(&["google"]), false);
        assert!(m.contains("dev.velay.VelaySignIn") && m.contains("com.google.android.gms.version"));
        assert!(!m.contains("billing"), "signing in sells nothing");
    }

    #[test]
    fn a_quest_build_asks_for_passthrough_and_hands() {
        let quest = manifest(&ctx(&[]), true);
        for name in [
            "com.oculus.feature.PASSTHROUGH",
            "oculus.software.handtracking",
            "com.oculus.permission.HAND_TRACKING",
            "com.oculus.handtracking.version",
            "com.oculus.feature.RENDER_MODEL",
            "com.oculus.permission.RENDER_MODEL",
        ] {
            assert!(quest.contains(name), "{name} in the Quest manifest");
        }
        assert!(!manifest(&ctx(&[]), false).contains("com.oculus"), "a phone build names nothing of Meta's");
        assert!(quest.contains(r#"com.oculus.vr.focusaware" android:value="true""#));
        assert!(
            quest.contains(r#"android:excludeFromRecents="true""#) && quest.contains(r#"android:allowBackup="true""#)
        );
        assert!(quest.contains(r#"android:authorities="org.khronos.openxr.runtime_broker;"#));
        assert!(quest.contains(r#"PASSTHROUGH" android:required="false""#), "optional unless the game says");
        assert!(!quest.contains("BOUNDARYLESS") && !quest.contains("ossplash") && !quest.contains("INTERNET"));
    }

    #[test]
    fn a_quest_game_chooses_its_devices_passthrough_splash_and_store() {
        let mut c = ctx(&[]);
        c.cfg.quest = crate::QuestConfig {
            devices: vec!["quest3".into(), "quest3s".into()],
            passthrough_required: true,
            boundaryless: true,
            splash: Some("splash.png".into()),
            refresh_hz: Some(120.0),
            headset_camera: true,
        };
        c.cfg.meta_app_id = Some("123".into());
        let m = manifest(&c, true);
        assert!(m.contains("horizonos.permission.HEADSET_CAMERA"), "a game that reads the cameras asks for them");
        assert!(m.contains(r#"com.oculus.supportedDevices" android:value="quest3|quest3s""#));
        assert!(m.contains(r#"PASSTHROUGH" android:required="true""#));
        assert!(m.contains(r#"BOUNDARYLESS_APP" android:required="true""#));
        assert!(m.contains(r#"com.oculus.ossplash.background" android:value="passthrough-contextual""#));
        assert!(m.contains("android.permission.INTERNET"), "the Platform SDK talks to the store");
    }

    /// The Android SDK, when this machine has one and a JDK.
    fn installed() -> Option<PathBuf> {
        let sdk = sdk_dir();
        if sdk.is_none() || Command::new("javac").arg("-version").output().is_err() {
            eprintln!("no Android SDK or no JDK: skipping");
            return None;
        }
        sdk
    }

    /// The Java half compiles against the real `android.jar` and dexes (when a JDK and the
    /// Android SDK are installed): what needs none of Google's libraries.
    #[test]
    fn the_java_half_compiles_and_dexes() {
        let Some(sdk) = installed() else { return };
        let mut c = ctx(&["google"]);
        c.cfg.min_os.android_api = 34;
        c.cfg.links = vec!["https://example.com/join/".into()];
        assert!(!manifest(&c, false).contains("gms"), "Android 14 signs in without Play services' library");
        let out = c.out.join("dex");
        dex(&c, &sdk, &out, &java_sources(&c), &c.out.join("none"), &[]).unwrap();
        let dex = std::fs::read(out.join("classes.dex")).unwrap();
        assert!(dex.starts_with(b"dex\n"), "a dex file");
        assert!(dex.windows(10).any(|w| w == b"VelayAuth;"), "with dev.velay.VelayAuth in it");
        std::fs::remove_dir_all(&c.project).ok();
    }

    /// A release that signs in and sells through Google, packaged for real around an empty library: an APK
    /// Android's own tools read, and the app bundle. Skips itself without the SDK, a JDK, or the
    /// libraries (which it downloads the first time).
    #[test]
    fn a_game_that_sells_is_packaged_for_play() {
        let Some(sdk) = installed() else { return };
        let mut c = ctx(&["google", "play"]);
        c.cfg.play_billing = true;
        c.opts.release = true;
        let tools = newest_child(&sdk.join("build-tools")).unwrap();
        if let Err(e) = play::libraries(&c, &tools) {
            eprintln!("Google's libraries can't be had ({e:#}): skipping");
            return;
        }
        let stage = c.out.join("apk");
        util::write(&stage.join("AndroidManifest.xml"), manifest(&c, false)).unwrap();
        util::write(&stage.join("assets/project/velay.json"), "{}").unwrap();
        util::write(&stage.join("lib/arm64-v8a/libvelay_game.so"), "").unwrap();
        bundle::write_icon(&c.project, &c.cfg, 192, &stage.join("res/mipmap-xxxhdpi/ic_launcher.png")).unwrap();
        let apk = package(&c, &sdk, &stage).unwrap();
        let names = util::output(Command::new("unzip").arg("-l").arg(&apk), mins(1)).unwrap();
        assert!(names.contains("classes.dex") && names.contains("libvelay_game.so"), "{names}");
        let about =
            util::output(Command::new(tools.join("aapt2")).args(["dump", "badging"]).arg(&apk), mins(1)).unwrap();
        assert!(about.contains("com.android.vending.BILLING"), "{about}");
        let aab = apk.with_extension("aab");
        let names = util::output(Command::new("unzip").arg("-l").arg(&aab), mins(1)).unwrap();
        for name in ["base/manifest/AndroidManifest.xml", "base/dex/classes.dex", "base/resources.pb", "META-INF"] {
            assert!(names.contains(name), "{name} in the bundle: {names}");
        }
        std::fs::remove_dir_all(&c.project).ok();
    }

    #[test]
    fn an_unlinked_cxx_runtime_is_caught() {
        let nm = "                 U __android_log_write@LIBLOG\n                 U __gxx_personality_v0\n                 U __cxa_begin_catch\n                 U __cxa_atexit@LIBC\n                 U malloc@LIBC\n";
        assert_eq!(missing_cxx_symbols(nm), ["__gxx_personality_v0", "__cxa_begin_catch"]);
        assert!(missing_cxx_symbols("                 U malloc@LIBC\n").is_empty());
    }

    #[test]
    fn sha256_reads_a_known_file() {
        let f = std::env::temp_dir().join(format!("velay_sha_{}", std::process::id()));
        std::fs::write(&f, b"abc").unwrap();
        assert_eq!(sha256(&f).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        std::fs::remove_file(&f).unwrap();
    }
}
