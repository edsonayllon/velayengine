//! Game code, built in or hot-reloaded.
//!
//! A project's Rust game crate (`game/` by default) exports `pub const GAME: velay_core::Game`.
//! `code.build` compiles it into a dynamic library and `code.reload` swaps it in while the
//! server keeps running: every world (trunk, branches, play sessions) is carried over through its
//! JSON snapshot into a world set up by the new code, and sessions get fresh schedules but keep
//! their entities, tick and input.
//!
//! **Why rustc and not cargo.** Game code and the engine share Rust types (`World`, components,
//! resources) across the library boundary, and `World` finds typed storages by `TypeId`. A
//! `TypeId` is only equal when both sides were compiled against the *same* build of
//! `velay_core`; a separate `cargo build` of the game resolves its own features and profile and
//! produces a different `velay_core` (checked: the `TypeId`s differ). So the game crate is
//! compiled with `rustc` directly against the exact `velay_core` rlib this server was linked
//! with, found next to the executable in the cargo target's `deps/` folder. After loading, the
//! library reports its view of the ABI and is rejected if it differs from the server's.
//!
//! **Panics.** The library has its own copy of `std`, and a panic can't unwind from one copy into
//! another (the process would abort). A generated shim therefore wraps every entry point
//! (`setup`, `schedule`, `step`) in `catch_unwind` inside the library and returns errors.
//!
//! Libraries are never unloaded: old worlds' component vtables and old closures may still point
//! into them, and the cost is a few MB per reload in a dev session.

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use velay_core::{Game, Schedule, World};

type SetupFn = fn(&mut World) -> Result<(), String>;
type ScheduleFn = fn() -> Result<Schedule, String>;
type StepFn = fn(&mut Schedule, &mut World, u64) -> Result<(), String>;

/// A game loaded from a hot-reload build.
pub(crate) struct HotGame {
    game: Game,
    setup: SetupFn,
    schedule: ScheduleFn,
    step: StepFn,
    /// The build number this library came from.
    pub build: u64,
}

/// The code a world runs: compiled into the server binary, or loaded from a hot-reload build.
pub(crate) enum GameCode {
    Static(Game),
    Hot(HotGame),
}

impl GameCode {
    /// The game's name.
    pub fn name(&self) -> &'static str {
        match self {
            GameCode::Static(g) => g.name,
            GameCode::Hot(h) => h.game.name,
        }
    }

    /// The hot-reload build number, if this is reloaded code.
    pub fn build(&self) -> Option<u64> {
        match self {
            GameCode::Static(_) => None,
            GameCode::Hot(h) => Some(h.build),
        }
    }

    /// Runs the game's setup on a world (registers components, inserts resources).
    pub fn setup(&self, world: &mut World) -> Result<()> {
        match self {
            GameCode::Static(g) => {
                let f = g.setup;
                catch(|| f(world)).context("the game's setup panicked")
            }
            GameCode::Hot(h) => (h.setup)(world).map_err(|e| anyhow!("the game's setup panicked: {e}")),
        }
    }

    /// Builds a fresh schedule of the game's systems.
    pub fn schedule(&self) -> Result<Schedule> {
        match self {
            GameCode::Static(g) => catch(g.schedule).context("building the game's schedule panicked"),
            GameCode::Hot(h) => (h.schedule)().map_err(|e| anyhow!("building the game's schedule panicked: {e}")),
        }
    }

    /// Runs `ticks` fixed steps. A panicking system becomes an error naming the panic.
    pub fn step(&self, schedule: &mut Schedule, world: &mut World, ticks: u64) -> Result<()> {
        match self {
            GameCode::Static(_) => catch(|| schedule.run_ticks(world, ticks)).context("a game system panicked"),
            GameCode::Hot(h) => (h.step)(schedule, world, ticks).map_err(|e| anyhow!("a game system panicked: {e}")),
        }
    }

    /// A copy of `old` set up by this code: entities and components carried over through JSON,
    /// so component types the new code changed are re-parsed (with their serde defaults).
    /// The `Time` and `Input` resources are carried over too; other resources come from setup.
    /// The project's folder ([`velay_core::AssetRoot`]) is there before setup runs, as it is
    /// for a world a host makes: setup and the systems after it load fonts, pictures and data
    /// from it, and a world without it finds none of them.
    pub fn migrate(&self, old: &World) -> Result<World> {
        let snap = old.snapshot();
        let mut w = World::new();
        if let Some(root) = old.resource::<velay_core::AssetRoot>() {
            w.insert_resource(root.clone());
        }
        self.setup(&mut w)?;
        // A world that could be heard still can: the new code's setup can't grant that itself
        // (a library's copy of the sim never sees the host allow sound).
        if let Some(audio) = old.resource::<velay_sim::AudioEnabled>() {
            w.insert_resource(audio.clone());
        }
        w.load_snapshot(&snap).context("the new game code can't read a component in this world")?;
        if let Some(t) = old.resource::<velay_core::Time>() {
            w.insert_resource(*t);
        }
        if let Some(i) = old.resource::<velay_core::Input>() {
            w.insert_resource(i.clone());
        }
        Ok(w)
    }
}

fn catch<R>(f: impl FnOnce() -> R) -> Result<R> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .map_err(|p| anyhow!("{}", crate::engine::panic_message(&*p)))
}

/// Describes the shared-type ABI. A hot library must report exactly this string.
pub(crate) fn abi_string() -> String {
    format!(
        "{:?}/{:?}/{}",
        std::any::TypeId::of::<World>(),
        std::any::TypeId::of::<Schedule>(),
        std::mem::size_of::<World>()
    )
}

/// Build bookkeeping kept by the engine between calls.
#[derive(Default)]
pub(crate) struct HotState {
    builds: u64,
    /// The `velay_core` rlib proven to match this binary.
    core_rlib: Option<PathBuf>,
    /// The newest successful build, loaded and checked but not yet active.
    pub pending: Option<std::sync::Arc<GameCode>>,
    /// Wall time of the last build, in ms.
    pub last_build_ms: Option<f64>,
    /// Wall time of the last reload (build + swap), in ms.
    pub last_reload_ms: Option<f64>,
}

/// One compiler message.
#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Diagnostic {
    level: String,
    file: Option<String>,
    line: Option<u64>,
    column: Option<u64>,
    code: Option<String>,
    message: String,
    rendered: String,
}

/// What `code.build` produced.
pub(crate) enum BuildOutcome {
    Built { code: GameCode, warnings: Vec<Diagnostic>, ms: f64 },
    Failed { errors: Vec<Diagnostic>, warnings: Vec<Diagnostic>, ms: f64 },
}

impl BuildOutcome {
    /// The JSON an agent gets back. Compact: rendered text only for the first few messages.
    pub fn report(&self) -> Value {
        let list = |d: &[Diagnostic]| -> Vec<Value> {
            d.iter()
                .take(20)
                .enumerate()
                .map(|(i, d)| {
                    let mut v = json!({"file": d.file, "line": d.line, "column": d.column, "message": d.message});
                    if let Some(c) = &d.code {
                        v["code"] = json!(c);
                    }
                    if i < 3 {
                        v["rendered"] = json!(truncate(&d.rendered, 1500));
                    }
                    v
                })
                .collect()
        };
        match self {
            BuildOutcome::Built { code, warnings, ms } => json!({
                "ok": true, "build": code.build(), "ms": crate::stats::round3(*ms),
                "warnings": list(warnings), "warning_count": warnings.len(),
            }),
            BuildOutcome::Failed { errors, warnings, ms } => json!({
                "ok": false, "ms": crate::stats::round3(*ms),
                "errors": list(errors), "error_count": errors.len(), "warning_count": warnings.len(),
            }),
        }
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.len() <= n {
        return s.to_string();
    }
    let mut end = n;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

/// The game crate's manifest, as much as a hot build needs.
struct Manifest {
    name: String,
    edition: String,
    deps: Vec<String>,
    /// `[package] version`, "0.0.0" when the manifest has none.
    version: String,
}

/// Reads `[package] name/edition` and `[dependencies]` keys from a Cargo.toml.
fn read_manifest(path: &Path) -> Result<Manifest> {
    let text = std::fs::read_to_string(path).with_context(|| format!("no {}", path.display()))?;
    let mut section = String::new();
    let (mut name, mut edition, mut deps) = (None, "2024".to_string(), Vec::new());
    let mut version = "0.0.0".to_string();
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.starts_with('[') {
            section = line.trim_matches(|c| c == '[' || c == ']').trim().to_string();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        let (k, v) = (k.trim(), v.trim().trim_matches('"'));
        match section.as_str() {
            "package" if k == "name" => name = Some(v.to_string()),
            "package" if k == "edition" => edition = v.to_string(),
            "package" if k == "version" => version = v.to_string(),
            "dependencies" => deps.push(k.split('.').next().unwrap_or(k).trim().to_string()),
            s if s.starts_with("dependencies.") => deps.push(s["dependencies.".len()..].to_string()),
            _ => {}
        }
    }
    deps.dedup();
    let name = name.context("Cargo.toml has no [package] name")?.replace('-', "_");
    Ok(Manifest { name, edition, deps, version })
}

/// The folder holding the rlibs this binary was linked from (`target/<profile>/deps`).
/// A folder of links to just the libraries in `deps` (`.rlib`, `.rmeta`, and proc-macro
/// dylibs), made again when `deps` changes. rustc finds the same candidates there as in
/// `deps` itself, without listing the build's other files (objects, dep-info, test binaries) for
/// every crate it resolves. Unix only (elsewhere hot builds search `deps` directly).
fn library_links(deps: &Path, hot: &Path) -> Result<PathBuf> {
    #[cfg(unix)]
    {
        let stamp = std::fs::metadata(deps)?.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_nanos().to_string();
        let dir = hot.join("libs");
        let stamp_file = hot.join("libs.stamp");
        if dir.is_dir() && std::fs::read_to_string(&stamp_file).is_ok_and(|s| s == stamp) {
            return Ok(dir);
        }
        let fresh = hot.join(format!("libs.{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fresh);
        std::fs::create_dir_all(&fresh)?;
        for e in std::fs::read_dir(deps)?.flatten() {
            let name = e.file_name();
            let n = name.to_string_lossy();
            let lib = n.starts_with("lib")
                && (n.ends_with(".rlib") || n.ends_with(".rmeta") || n.ends_with(std::env::consts::DLL_SUFFIX));
            if lib {
                std::os::unix::fs::symlink(e.path(), fresh.join(&name))?;
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::rename(&fresh, &dir)?;
        std::fs::write(&stamp_file, stamp)?;
        Ok(dir)
    }
    #[cfg(not(unix))]
    {
        let _ = hot;
        Ok(deps.to_path_buf())
    }
}

/// The engine's own build folder (`target`), when this is a development build.
pub fn engine_target_dir() -> Option<PathBuf> {
    Some(deps_dir().ok()?.parent()?.parent()?.to_path_buf())
}

fn deps_dir() -> Result<PathBuf> {
    if let Ok(d) = std::env::var("VELAY_DEPS_DIR") {
        return Ok(PathBuf::from(d));
    }
    deps_dir_for(&std::env::current_exe()?)
}

/// The libraries folder for an engine binary at `exe`: `deps` beside it, or the folder a macOS
/// app made by `velay app` recorded in its `Resources/deps-dir`.
fn deps_dir_for(exe: &Path) -> Result<PathBuf> {
    let dir = exe.parent().context("executable has no folder")?;
    let deps = if dir.file_name().is_some_and(|n| n == "deps") { dir.to_path_buf() } else { dir.join("deps") };
    // A macOS app made by `velay app` records where its build's libraries are.
    let noted = dir.parent().map(|c| c.join("Resources/deps-dir")).and_then(|f| std::fs::read_to_string(f).ok());
    if let Some(noted) = noted.map(|n| PathBuf::from(n.trim())).filter(|d| !deps.is_dir() && d.is_dir()) {
        return Ok(noted);
    }
    if !deps.is_dir() {
        bail!(
            "hot reload needs a development build of the engine: no {} next to {} (run the server from \
             `cargo run` / target/debug, or set VELAY_DEPS_DIR)",
            deps.display(),
            exe.display()
        );
    }
    Ok(deps)
}

/// Finds which of `candidates` this executable was linked from, by symbol names. In Rust's v0
/// mangling every item carries its crate's disambiguator (`Cs<disambiguator>_10velay_core`),
/// which is derived from the crate's identity, so the executable and the rlib it was linked
/// from share it. `None` for stripped or legacy-mangled binaries; the caller then tries
/// candidates in turn.
fn linked_rlib(candidates: &[PathBuf], krate: &str) -> Option<PathBuf> {
    // The running executable never changes, so each crate's answer is found once per process:
    // the scan reads the whole binary (hundreds of MB in a debug test build) and every
    // candidate rlib, and repeating it made each warm reload seconds slower.
    static FOUND: std::sync::Mutex<Option<std::collections::HashMap<String, Option<PathBuf>>>> =
        std::sync::Mutex::new(None);
    let key = format!("{krate}:{}", candidates.len());
    if let Some(hit) = FOUND.lock().ok().and_then(|m| m.as_ref().and_then(|m| m.get(&key).cloned()))
        && hit.as_ref().is_none_or(|p| p.exists())
    {
        return hit;
    }
    let found = scan_linked_rlib(candidates, krate);
    if let Ok(mut m) = FOUND.lock() {
        m.get_or_insert_with(Default::default).insert(key, found.clone());
    }
    found
}

fn scan_linked_rlib(candidates: &[PathBuf], krate: &str) -> Option<PathBuf> {
    let exe = std::fs::read(std::env::current_exe().ok()?).ok()?;
    let tail = format!("_{}{krate}", krate.len());
    let tail = tail.as_bytes();
    let mut counts: std::collections::HashMap<&[u8], usize> = std::collections::HashMap::new();
    let mut i = 0;
    while i + tail.len() <= exe.len() {
        if exe[i] == b'_' && &exe[i..i + tail.len()] == tail {
            let mut start = i;
            while start > 0 && exe[start - 1].is_ascii_alphanumeric() {
                start -= 1;
            }
            let run = &exe[start..i];
            if let Some(cs) = run.windows(2).rposition(|w| w == b"Cs") {
                *counts.entry(&run[cs + 2..]).or_default() += 1;
            }
            i += tail.len();
        } else {
            i += 1;
        }
    }
    let (disambiguator, _) = counts.into_iter().max_by_key(|(_, n)| *n)?;
    let mut needle = b"Cs".to_vec();
    needle.extend_from_slice(disambiguator);
    needle.extend_from_slice(tail);
    candidates.iter().find(|p| std::fs::read(p).is_ok_and(|b| b.windows(needle.len()).any(|w| w == needle))).cloned()
}

/// rlibs named `lib<krate>-*.rlib` in `deps`, best guess first: built no later than the running
/// executable, newest first.
fn rlib_candidates(deps: &Path, krate: &str) -> Vec<PathBuf> {
    let exe_time = std::env::current_exe().ok().and_then(|e| e.metadata().ok()?.modified().ok());
    let prefix = format!("lib{krate}-");
    let mut found: Vec<(bool, std::time::SystemTime, PathBuf)> = std::fs::read_dir(deps)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if !(name.starts_with(&prefix) && name.ends_with(".rlib")) {
                return None;
            }
            let t = e.metadata().ok()?.modified().ok()?;
            let after_exe = exe_time.is_some_and(|x| t > x);
            Some((after_exe, t, e.path()))
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    found.into_iter().map(|f| f.2).collect()
}

/// The rustc to use: `$VELAY_RUSTC`, `$RUSTC`, the one next to `$CARGO`, then `~/.cargo/bin`, then
/// `rustc` on the PATH. It must be the compiler that built the server (rustc says so if not).
fn rustc() -> PathBuf {
    for var in ["VELAY_RUSTC", "RUSTC"] {
        if let Ok(p) = std::env::var(var) {
            return PathBuf::from(p);
        }
    }
    if let Ok(cargo) = std::env::var("CARGO") {
        let p = Path::new(&cargo).with_file_name("rustc");
        if p.exists() {
            return p;
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = Path::new(&home).join(".cargo/bin/rustc");
        if p.exists() {
            return p;
        }
    }
    PathBuf::from("rustc")
}

/// Runs a command, killing it after `limit` so a wedged compiler can't hang the server.
fn run_capped(mut cmd: Command, limit: Duration) -> Result<(bool, String)> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("could not run {:?}", cmd.get_program()))?;
    let mut stderr = child.stderr.take().context("no stderr")?;
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = std::io::Read::read_to_string(&mut stderr, &mut s);
        s
    });
    let t0 = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if t0.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            bail!("{:?} took longer than {}s and was stopped", cmd.get_program(), limit.as_secs());
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    Ok((status.success(), reader.join().unwrap_or_default()))
}

/// Parses rustc's `--error-format=json` output into errors and warnings.
fn parse_diagnostics(stderr: &str, root: &Path) -> (Vec<Diagnostic>, Vec<Diagnostic>) {
    let (mut errors, mut warnings) = (Vec::new(), Vec::new());
    for line in stderr.lines() {
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            if !line.trim().is_empty() {
                errors.push(Diagnostic {
                    level: "error".into(),
                    file: None,
                    line: None,
                    column: None,
                    code: None,
                    message: line.trim().to_string(),
                    rendered: line.to_string(),
                });
            }
            continue;
        };
        let message = v["message"].as_str().unwrap_or("").to_string();
        let level = v["level"].as_str().unwrap_or("").to_string();
        if message.starts_with("aborting due to")
            || message.starts_with("Some errors have detailed")
            || message.starts_with("For more information")
            || message.ends_with("warnings emitted")
            || message.ends_with("warning emitted")
        {
            continue;
        }
        let span = v["spans"].as_array().and_then(|s| s.iter().find(|s| s["is_primary"] == true).or(s.first()));
        let file = span.and_then(|s| s["file_name"].as_str()).map(|f| {
            let p = Path::new(f);
            p.strip_prefix(root).map(|r| r.display().to_string()).unwrap_or_else(|_| f.to_string())
        });
        let d = Diagnostic {
            level: level.clone(),
            file,
            line: span.and_then(|s| s["line_start"].as_u64()),
            column: span.and_then(|s| s["column_start"].as_u64()),
            code: v["code"]["code"].as_str().map(String::from),
            message,
            rendered: v["rendered"].as_str().unwrap_or("").trim_end().to_string(),
        };
        match level.as_str() {
            "error" | "error: internal compiler error" => errors.push(d),
            "warning" => warnings.push(d),
            _ => {}
        }
    }
    (errors, warnings)
}

const SHIM: &str = r#"// Generated by velay code.build: the entry points the server calls, each catching panics
// inside this library (a panic can't unwind into the server's copy of std).
use std::panic::{AssertUnwindSafe, catch_unwind};
use velay_core::{Game, Schedule, World};

fn game() -> Game {
    ::__GAME_CRATE__::GAME
}

fn message(p: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".into()
    }
}

#[unsafe(no_mangle)]
pub fn velay_hot_abi() -> String {
    format!(
        "{:?}/{:?}/{}",
        std::any::TypeId::of::<World>(),
        std::any::TypeId::of::<Schedule>(),
        std::mem::size_of::<World>()
    )
}

#[unsafe(no_mangle)]
pub fn velay_hot_game() -> Game {
    game()
}

#[unsafe(no_mangle)]
pub fn velay_hot_setup(world: &mut World) -> Result<(), String> {
    catch_unwind(AssertUnwindSafe(|| (game().setup)(world))).map_err(message)
}

#[unsafe(no_mangle)]
pub fn velay_hot_schedule() -> Result<Schedule, String> {
    catch_unwind(|| (game().schedule)()).map_err(message)
}

#[unsafe(no_mangle)]
pub fn velay_hot_step(schedule: &mut Schedule, world: &mut World, ticks: u64) -> Result<(), String> {
    catch_unwind(AssertUnwindSafe(|| schedule.run_ticks(world, ticks))).map_err(message)
}
"#;

#[cfg(target_os = "macos")]
const RTLD_FLAGS: c_int = 0x2 | 0x4; // RTLD_NOW | RTLD_LOCAL
#[cfg(not(target_os = "macos"))]
const RTLD_FLAGS: c_int = 0x2; // RTLD_NOW (RTLD_LOCAL is 0 on Linux)

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[cfg(unix)]
fn last_dl_error() -> String {
    // SAFETY: dlerror returns null or a NUL-terminated string owned by the loader.
    unsafe {
        let e = dlerror();
        if e.is_null() { "unknown error".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() }
    }
}

/// Loads a built library and checks it shares this server's ABI. Never unloaded (see module docs).
#[cfg(unix)]
fn load(path: &Path, build: u64) -> Result<HotGame> {
    let c = CString::new(path.as_os_str().as_encoded_bytes())?;
    // SAFETY: loading a library we just compiled from the project's game crate; its symbols are
    // looked up by the exact names and Rust signatures the generated shim defines, and its
    // shared types were compiled from the same velay_core rlib (checked by the ABI string
    // before any other entry point is called).
    unsafe {
        let h = dlopen(c.as_ptr(), RTLD_FLAGS);
        if h.is_null() {
            bail!("could not load {}: {}", path.display(), last_dl_error());
        }
        let sym = |name: &str| -> Result<*mut c_void> {
            let n = CString::new(name)?;
            let p = dlsym(h, n.as_ptr());
            if p.is_null() {
                bail!("{} has no {name}: {}", path.display(), last_dl_error());
            }
            Ok(p)
        };
        let abi: fn() -> String = std::mem::transmute(sym("velay_hot_abi")?);
        let theirs = abi();
        if theirs != abi_string() {
            bail!("ABI mismatch: library {theirs}, server {}", abi_string());
        }
        let game: fn() -> Game = std::mem::transmute(sym("velay_hot_game")?);
        Ok(HotGame {
            game: game(),
            setup: std::mem::transmute::<*mut c_void, SetupFn>(sym("velay_hot_setup")?),
            schedule: std::mem::transmute::<*mut c_void, ScheduleFn>(sym("velay_hot_schedule")?),
            step: std::mem::transmute::<*mut c_void, StepFn>(sym("velay_hot_step")?),
            build,
        })
    }
}

#[cfg(not(unix))]
fn load(_path: &Path, _build: u64) -> Result<HotGame> {
    bail!("game-code hot reload is supported on macOS and Linux; restart the server to pick up changes")
}

/// Compiles the project's game crate into a library and loads it (without activating it).
pub(crate) fn build(project_root: &Path, crate_dir: &Path, state: &mut HotState) -> Result<BuildOutcome> {
    let t0 = Instant::now();
    let lib_rs = crate_dir.join("src/lib.rs");
    if !lib_rs.exists() {
        bail!(
            "no game crate at {} (expected Cargo.toml and src/lib.rs exporting `pub const GAME: velay_core::Game`; \
             set \"game_crate\" in velay.json to use another folder)",
            crate_dir.display()
        );
    }
    let manifest = read_manifest(&crate_dir.join("Cargo.toml"))?;
    let deps = deps_dir()?;
    let hot = project_root.join(".velay/hot");
    state.builds += 1;
    let build = state.builds;
    let out = hot.join(format!("b{}_{build}", std::process::id()));
    std::fs::create_dir_all(&out)?;
    // Older builds' files can go: loaded libraries stay mapped after their files are deleted.
    if let Ok(rd) = std::fs::read_dir(&hot) {
        for e in rd.flatten() {
            let p = e.path();
            if p != out && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('b')) {
                let _ = std::fs::remove_dir_all(p);
            }
        }
    }

    let mut externs: Vec<(String, PathBuf)> = Vec::new();
    for dep in manifest.deps.iter().filter(|d| d.replace('-', "_") != "velay_core") {
        let k = dep.replace('-', "_");
        let candidates = rlib_candidates(&deps, &k);
        let linked = linked_rlib(&candidates, &k);
        let found = linked.or_else(|| candidates.into_iter().next()).with_context(|| {
            format!(
                "the game crate depends on {dep}, but this server wasn't built with it (no lib{k}-*.rlib in {}); \
                 hot-reloaded game crates can use velay_core and crates the engine links",
                deps.display()
            )
        })?;
        externs.push((k, found));
    }
    let core_candidates = match &state.core_rlib {
        Some(p) if p.exists() => vec![p.clone()],
        _ => {
            let mut c = rlib_candidates(&deps, "velay_core");
            if let Some(linked) = linked_rlib(&c, "velay_core") {
                c.retain(|p| *p != linked);
                c.insert(0, linked);
            }
            c
        }
    };
    if core_candidates.is_empty() {
        bail!("no libvelay_core-*.rlib in {}; hot reload needs a development build of the engine", deps.display());
    }

    // rustc lists its `-L dependency=` folder for every crate it resolves; a cache with hundreds
    // of thousands of files made that the slowest part of a reload. Link against a folder of
    // just the libraries in it instead.
    let search = library_links(&deps, &hot).unwrap_or_else(|e| {
        log::debug!("hot reload: no library links ({e:#}); searching {}", deps.display());
        deps.clone()
    });
    let mut last_err = None;
    for (attempt, core) in core_candidates.iter().take(6).enumerate() {
        let common = |cmd: &mut Command| {
            cmd.arg("--error-format=json")
                .args(["-C", "opt-level=1", "-C", "debuginfo=0", "-C", "embed-bitcode=no"])
                // The same `cfg!(debug_assertions)` as the server that loads it, so game code
                // that branches on it (a dev server address, extra checks) behaves the same
                // hot-reloaded as built in.
                .args(["-C", if cfg!(debug_assertions) { "debug-assertions=on" } else { "debug-assertions=off" }])
                .arg("-L")
                .arg(format!("dependency={}", search.display()))
                .arg("--extern")
                .arg(format!("velay_core={}", core.display()));
            for (k, p) in &externs {
                cmd.arg("--extern").arg(format!("{k}={}", p.display()));
            }
        };
        // 1. The game crate itself, as an rlib (incremental, so big game crates rebuild fast).
        let mut cmd = Command::new(rustc());
        // What cargo tells a crate about itself at compile time: game code reads its version
        // (`env!("CARGO_PKG_VERSION")`) and its folder, and without them it doesn't compile.
        let mut parts = manifest.version.split(['.', '-', '+']);
        let mut part = || parts.next().unwrap_or("0").to_string();
        cmd.env("CARGO_PKG_NAME", &manifest.name)
            .env("CARGO_CRATE_NAME", &manifest.name)
            .env("CARGO_PKG_VERSION", &manifest.version)
            .env("CARGO_PKG_VERSION_MAJOR", part())
            .env("CARGO_PKG_VERSION_MINOR", part())
            .env("CARGO_PKG_VERSION_PATCH", part())
            .env("CARGO_MANIFEST_DIR", crate_dir);
        cmd.current_dir(crate_dir)
            .args(["--crate-name", &manifest.name, "--crate-type", "rlib", "--edition", &manifest.edition])
            .arg(&lib_rs)
            .arg("-C")
            .arg(format!("incremental={}", hot.join("incr").display()))
            .args(["-C", "metadata=velay_hot_game"])
            .arg("--out-dir")
            .arg(&out);
        common(&mut cmd);
        let (ok, stderr) = run_capped(cmd, Duration::from_secs(300))?;
        let (errors, warnings) = parse_diagnostics(&stderr, project_root);
        if !ok {
            return Ok(BuildOutcome::Failed { errors, warnings, ms: t0.elapsed().as_secs_f64() * 1000.0 });
        }
        // 2. The shim: a dylib exporting panic-safe entry points.
        let shim = out.join("shim.rs");
        std::fs::write(&shim, SHIM.replace("__GAME_CRATE__", &manifest.name))?;
        // A fresh name per attempt: dlopen returns the already-loaded library for a known path.
        let dylib = out.join(format!("libvelay_game_{build}_{attempt}.{}", std::env::consts::DLL_EXTENSION));
        let mut cmd = Command::new(rustc());
        cmd.args(["--crate-name", &format!("velay_hot_shim_{build}"), "--crate-type", "cdylib", "--edition", "2024"])
            .arg(&shim)
            .arg("--extern")
            .arg(format!("{}={}", manifest.name, out.join(format!("lib{}.rlib", manifest.name)).display()))
            .arg("-L")
            .arg(format!("dependency={}", out.display()))
            .arg("-o")
            .arg(&dylib);
        common(&mut cmd);
        let (ok, stderr) = run_capped(cmd, Duration::from_secs(300))?;
        if !ok {
            let (mut errors, w2) = parse_diagnostics(&stderr, project_root);
            if errors.iter().any(|e| e.message.contains("GAME")) {
                errors.insert(
                    0,
                    Diagnostic {
                        level: "error".into(),
                        file: Some("src/lib.rs".into()),
                        line: None,
                        column: None,
                        code: None,
                        message: "the game crate must export `pub const GAME: velay_core::Game`".into(),
                        rendered: String::new(),
                    },
                );
            }
            let mut warnings = warnings;
            warnings.extend(w2);
            return Ok(BuildOutcome::Failed { errors, warnings, ms: t0.elapsed().as_secs_f64() * 1000.0 });
        }
        match load(&dylib, build) {
            Ok(h) => {
                state.core_rlib = Some(core.clone());
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                state.last_build_ms = Some(ms);
                return Ok(BuildOutcome::Built { code: GameCode::Hot(h), warnings, ms });
            }
            // Another velay_core build in deps/: try the next candidate.
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("no matching velay_core build found")).context(
        "the game library doesn't match this server's build of velay_core; rebuild the server (cargo build) \
         and try again",
    ))
}

#[cfg(test)]
mod deps_tests {
    use super::*;

    /// A reloaded world is set up with the project's folder in place, as a new one is: setup
    /// (and every system after it) reads fonts, pictures and data from there.
    #[test]
    fn a_migrated_world_is_set_up_with_its_project_folder() {
        struct SawRoot(bool);
        fn setup(w: &mut World) {
            let saw = w.resource::<velay_core::AssetRoot>().is_some();
            w.insert_resource(SawRoot(saw));
        }
        let code = GameCode::Static(Game { name: "test", setup, schedule: Schedule::new });
        let mut old = World::new();
        old.insert_resource(velay_core::AssetRoot("/somewhere/project".into()));
        old.insert_resource(velay_sim::AudioEnabled { asset_root: None });
        let new = code.migrate(&old).unwrap();
        assert!(new.resource::<velay_sim::AudioEnabled>().is_some(), "a world that could be heard still can");
        assert!(new.resource::<SawRoot>().is_some_and(|s| s.0), "setup ran without the project's folder");
        assert_eq!(new.resource::<velay_core::AssetRoot>().map(|r| r.0.clone()), Some("/somewhere/project".into()));
    }

    #[test]
    fn an_app_bundle_finds_the_libraries_its_build_recorded() {
        let root = std::env::temp_dir().join(format!("velay-deps-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let macos = root.join("V.app/Contents/MacOS");
        let res = root.join("V.app/Contents/Resources");
        let built = root.join("build/deps");
        for d in [&macos, &res, &built] {
            std::fs::create_dir_all(d).unwrap();
        }
        let exe = macos.join("Velay");
        let err = deps_dir_for(&exe).unwrap_err().to_string();
        assert!(err.contains("development build"), "{err}");
        std::fs::write(res.join("deps-dir"), format!("{}\n", built.display())).unwrap();
        assert_eq!(deps_dir_for(&exe).unwrap(), built);
        // A note pointing at a build that's gone is the same clear error, not a later rustc one.
        std::fs::remove_dir_all(&built).unwrap();
        assert!(deps_dir_for(&exe).is_err());
        // Beside the binary wins, as in a development build.
        std::fs::create_dir_all(macos.join("deps")).unwrap();
        assert_eq!(deps_dir_for(&exe).unwrap(), macos.join("deps"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
