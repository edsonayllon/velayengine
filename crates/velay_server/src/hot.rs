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
//! with, found next to the executable in the cargo target: side by side in `deps/`, or, from
//! cargo 1.100 on, each in its crate's own `build/<crate>/<hash>/out/`. After loading, the
//! library reports its view of the ABI and is rejected if it differs from the server's.
//!
//! **Panics.** The library has its own copy of `std`, and a panic can't unwind from one copy into
//! another (the process would abort). A generated shim therefore wraps every entry point
//! (`setup`, `schedule`, `step`) in `catch_unwind` inside the library and returns errors.
//!
//! Libraries are never unloaded: old worlds' component vtables and old closures may still point
//! into them, and the cost is a few MB per reload in a dev session.
//!
//! **Built once.** A finished library is kept in the project (`.velay/hot/b_<id>/`) with a
//! record of everything it was built from: the compiler flags, each engine library it links (by
//! path, size and time), and every file the compiler read (its sources and whatever they
//! `include_str!`, by size, time and a hash of the contents). A build whose record still holds
//! is loaded as it is, so opening an unchanged game costs a few file checks and a `dlopen`, not
//! a compile. Each library has a path of its own for as long as it exists, because `dlopen`
//! hands back the library already loaded for a path it knows: one path is one build, for good.
//! [`crate::tidy::prune_hot`] keeps the newest few.
//!
//! **The engine rebuilt underneath.** A server left running while the engine is rebuilt can no
//! longer build game code: the libraries in `deps/` are newer builds than the ones its binary
//! was linked from, with the same names and the same type ids, and a game compiled against them
//! would share types with this binary in name only. [`build`] sees that an engine library is
//! newer than the running executable and refuses, saying so, before it compiles or loads
//! anything.

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};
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
    /// The kept build it was loaded from (its folder's id): the same id is the same library.
    id: String,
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

    /// The kept build this code was loaded from, if it is reloaded code. Two codes with the same
    /// id are one library: swapping one for the other changes nothing.
    pub fn kept_id(&self) -> Option<&str> {
        match self {
            GameCode::Static(_) => None,
            GameCode::Hot(h) => Some(&h.id),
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

/// Build bookkeeping kept by the engine between calls. Never held locked while a build runs
/// (a build takes [`HotState::turn`] instead), so `engine.status` and `perf.stats` answer during one.
pub(crate) struct HotState {
    builds: u64,
    /// The `velay_core` rlib proven to match this binary.
    core_rlib: Option<PathBuf>,
    /// The newest successful build, loaded and checked but not yet active.
    pub pending: Option<Arc<GameCode>>,
    /// Wall time of the last build, in ms: a compile, or the checks and the load when a kept
    /// library was reused.
    pub last_build_ms: Option<f64>,
    /// Wall time of the last reload (build + swap), in ms.
    pub last_reload_ms: Option<f64>,
    /// How the last library came to be: `"built"` by the compiler, or `"reused"` from a kept build.
    pub last_code: Option<&'static str>,
    /// A build is under way that takes a while: no library kept for this binary was found, so
    /// its libraries are being looked up and, most likely, the compiler run.
    building: bool,
    /// The engine was found rebuilt since this server started, and what was said about it.
    /// That never mends while the process lives, so later builds are refused without looking.
    engine_changed: Option<String>,
    /// One build at a time.
    turn: Arc<Mutex<()>>,
    /// When this engine started, and how long after that each milestone of opening was reached.
    started: Instant,
    marks: Vec<(String, f64)>,
}

impl Default for HotState {
    fn default() -> Self {
        // The executable is looked at now, while the file is still the one this process runs.
        running_exe();
        HotState {
            builds: 0,
            core_rlib: None,
            pending: None,
            last_build_ms: None,
            last_reload_ms: None,
            last_code: None,
            building: false,
            engine_changed: None,
            turn: Arc::default(),
            started: Instant::now(),
            marks: Vec::new(),
        }
    }
}

impl HotState {
    /// The milestones of opening reached so far, for `perf.stats`: `{"window_ms": .., "live_ms": ..}`.
    pub fn opening(&self) -> Value {
        Value::Object(self.marks.iter().map(|(k, ms)| (format!("{k}_ms"), json!(crate::stats::round3(*ms)))).collect())
    }
}

fn locked(m: &Mutex<HotState>) -> MutexGuard<'_, HotState> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl crate::engine::Engine {
    /// Records that a milestone of opening was reached now, as ms since this engine started;
    /// `perf.stats` reports it under `open` as `<milestone>_ms`. The first time counts. The
    /// studio marks `window` (its first frame drawn) and `live` (the first frame of the game
    /// with its code running).
    pub fn mark(&self, milestone: &str) {
        let mut hot = locked(&self.hot);
        if !hot.marks.iter().any(|(k, _)| k == milestone) {
            let ms = hot.started.elapsed().as_secs_f64() * 1000.0;
            hot.marks.push((milestone.to_string(), ms));
        }
    }

    /// Whether game code is being built right now, which takes a while. Checking and loading
    /// the library kept from last time doesn't count: that is over in a moment.
    pub fn code_building(&self) -> bool {
        locked(&self.hot).building
    }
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
    /// A library, loaded and checked. `reused`: it was a kept build, and nothing was compiled.
    Built { code: GameCode, warnings: Vec<Diagnostic>, ms: f64, reused: bool },
    /// No library. `engine_changed`: nothing was compiled, because the engine was rebuilt after
    /// this server started (the one error says so).
    Failed { errors: Vec<Diagnostic>, warnings: Vec<Diagnostic>, ms: f64, engine_changed: bool },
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
            BuildOutcome::Built { code, warnings, ms, reused } => json!({
                "ok": true, "build": code.build(), "ms": crate::stats::round3(*ms), "reused": reused,
                "warnings": list(warnings), "warning_count": warnings.len(),
            }),
            BuildOutcome::Failed { errors, warnings, ms, engine_changed } => {
                let mut v = json!({
                    "ok": false, "ms": crate::stats::round3(*ms),
                    "errors": list(errors), "error_count": errors.len(), "warning_count": warnings.len(),
                });
                if *engine_changed {
                    v["engine_changed"] = json!(true);
                }
                v
            }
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

/// Whether `libs` is the build folder cargo 1.100 and later make (`target/<profile>/build`),
/// where each crate's libraries sit in `build/<crate>/<hash>/out/` and not side by side in a
/// `deps` folder. [`deps_dir_for`] only hands one back when there is no `deps`.
fn is_nested(libs: &Path) -> bool {
    libs.file_name().is_some_and(|n| n == "build")
}

/// Whether a file name is a library rustc links or loads: an rlib, its metadata, or a
/// proc-macro's dylib.
fn is_library(name: &str) -> bool {
    name.starts_with("lib")
        && (name.ends_with(".rlib") || name.ends_with(".rmeta") || name.ends_with(std::env::consts::DLL_SUFFIX))
}

/// Every library in the engine's build: the files of `deps`, or of each crate's
/// `<crate>/<hash>/out/` in the newer layout ([`is_nested`]).
fn library_files(deps: &Path) -> Vec<PathBuf> {
    let list = |d: &Path| std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).collect::<Vec<_>>();
    let folders: Vec<PathBuf> = if is_nested(deps) {
        list(deps).iter().flat_map(|krate| list(krate)).map(|hash| hash.join("out")).collect()
    } else {
        vec![deps.to_path_buf()]
    };
    let mut files: Vec<PathBuf> = folders
        .iter()
        .flat_map(|f| list(f))
        .filter(|p| p.file_name().is_some_and(|n| is_library(&n.to_string_lossy())))
        .collect();
    files.sort();
    files
}

/// What changes when the engine's build gains or loses a library: when `deps` was last written
/// to, or in the newer layout when each crate's folder was (a rebuilt crate gets a new `<hash>`
/// folder there).
fn libraries_stamp(deps: &Path) -> Result<String> {
    let written = |p: &Path| -> Result<u128> {
        Ok(std::fs::metadata(p)?.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_nanos())
    };
    if !is_nested(deps) {
        return Ok(written(deps)?.to_string());
    }
    let mut crates: Vec<PathBuf> = std::fs::read_dir(deps)?.flatten().map(|e| e.path()).collect();
    crates.sort();
    let mut h = std::hash::DefaultHasher::new();
    for c in &crates {
        use std::hash::Hash;
        (c, written(c).unwrap_or(0)).hash(&mut h);
    }
    Ok(format!("{}-{:x}", crates.len(), std::hash::Hasher::finish(&h)))
}

/// A folder of links to just the libraries of the engine's build (`.rlib`, `.rmeta`, and
/// proc-macro dylibs), made again when the build changes. rustc finds the same candidates there
/// as in `deps` itself, without listing the build's other files (objects, dep-info, test
/// binaries) for every crate it resolves; and in the newer layout ([`is_nested`]), where the
/// libraries are spread over a folder a crate, it is the one folder rustc can search. Unix only
/// (elsewhere hot builds search `deps` directly, which the newer layout doesn't have).
fn library_links(deps: &Path, hot: &Path) -> Result<PathBuf> {
    #[cfg(unix)]
    {
        let stamp = libraries_stamp(deps)?;
        let dir = hot.join("libs");
        let stamp_file = hot.join("libs.stamp");
        if dir.is_dir() && std::fs::read_to_string(&stamp_file).is_ok_and(|s| s == stamp) {
            return Ok(dir);
        }
        let fresh = hot.join(format!("libs.{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fresh);
        std::fs::create_dir_all(&fresh)?;
        for file in library_files(deps) {
            if let Some(name) = file.file_name() {
                std::os::unix::fs::symlink(&file, fresh.join(name))?;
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
        if is_nested(deps) {
            bail!("hot reload can't yet search the build folders of cargo 1.100 and later on this system");
        }
        Ok(deps.to_path_buf())
    }
}

/// The engine's own build folder (`target`), when this is a development build.
pub fn engine_target_dir() -> Option<PathBuf> {
    Some(deps_dir().ok()?.parent()?.parent()?.to_path_buf())
}

/// The folder this binary's libraries are in, when it is a development build: for whoever
/// copies the binary elsewhere and must say where they are (`velay app`).
pub fn engine_libraries_dir() -> Option<PathBuf> {
    deps_dir().ok()
}

/// The folder holding the rlibs this binary was linked from: `target/<profile>/deps`, or
/// `target/<profile>/build` in the newer layout ([`is_nested`]).
fn deps_dir() -> Result<PathBuf> {
    if let Ok(d) = std::env::var("VELAY_DEPS_DIR") {
        return Ok(PathBuf::from(d));
    }
    deps_dir_for(&std::env::current_exe()?)
}

/// The libraries folder for an engine binary at `exe`: `deps` beside it, or the folder a macOS
/// app made by `velay app` recorded in its `Resources/deps-dir`, or (cargo 1.100 and later,
/// which make no `deps`) the `build` folder beside it or around it.
fn deps_dir_for(exe: &Path) -> Result<PathBuf> {
    let dir = exe.parent().context("executable has no folder")?;
    let deps = if dir.file_name().is_some_and(|n| n == "deps") { dir.to_path_buf() } else { dir.join("deps") };
    // A macOS app made by `velay app` records where its build's libraries are.
    let noted = dir.parent().map(|c| c.join("Resources/deps-dir")).and_then(|f| std::fs::read_to_string(f).ok());
    if let Some(noted) = noted.map(|n| PathBuf::from(n.trim())).filter(|d| !deps.is_dir() && d.is_dir()) {
        return Ok(noted);
    }
    // The newer layout: `build/<crate>/<hash>/out/` beside the binary, or around it (a test
    // binary is in its own crate's `out`).
    let has_crates = |build: &Path| {
        let mut crates = std::fs::read_dir(build).into_iter().flatten().flatten();
        crates
            .any(|c| std::fs::read_dir(c.path()).into_iter().flatten().flatten().any(|h| h.path().join("out").is_dir()))
    };
    let around = dir.ancestors().skip(1).find(|a| is_nested(a)).map(Path::to_path_buf);
    if !deps.is_dir()
        && let Some(build) = [Some(dir.join("build")), around].into_iter().flatten().find(|b| has_crates(b))
    {
        return Ok(build);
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

/// The executable this process runs, as it stood when the engine started. Cargo replaces the
/// file on a rebuild while the process keeps running the old one, so it is looked at once,
/// early, and never again.
struct Exe {
    /// Its path, size and time: names this exact binary in a kept build's record.
    key: String,
    modified: Option<SystemTime>,
}

fn running_exe() -> &'static Exe {
    static EXE: std::sync::OnceLock<Exe> = std::sync::OnceLock::new();
    EXE.get_or_init(|| {
        let path = std::env::current_exe().unwrap_or_default();
        let meta = std::fs::metadata(&path).ok();
        let modified = meta.as_ref().and_then(|m| m.modified().ok());
        let key = format!("{} {} {}", path.display(), meta.map_or(0, |m| m.len()), modified.map_or(0, nanos));
        Exe { key, modified }
    })
}

fn nanos(t: SystemTime) -> u64 {
    t.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

/// Finds which of `candidates` this executable was linked from, by symbol names. In Rust's v0
/// mangling every item carries its crate's disambiguator (`Cs<disambiguator>_10velay_core`),
/// which is derived from the crate's identity, so the executable and the rlib it was linked
/// from share it. `None` for stripped or legacy-mangled binaries; the caller then tries
/// candidates in turn. `exe` holds the executable's bytes once they've been read, so a build
/// that asks about ten crates reads it once.
fn linked_rlib(candidates: &[PathBuf], krate: &str, exe: &mut Option<Vec<u8>>) -> Option<PathBuf> {
    // The running executable never changes, so each crate's answer is found once per process:
    // the scan reads the whole binary (hundreds of MB in a debug test build) and every
    // candidate rlib, and repeating it made each warm reload seconds slower.
    static FOUND: Mutex<Option<std::collections::HashMap<String, Option<PathBuf>>>> = Mutex::new(None);
    let folder = candidates.first().and_then(|c| c.parent()).unwrap_or(Path::new(""));
    let key = format!("{}:{krate}:{}", folder.display(), candidates.len());
    if let Some(hit) = FOUND.lock().ok().and_then(|m| m.as_ref().and_then(|m| m.get(&key).cloned()))
        && hit.as_ref().is_none_or(|p| p.exists())
    {
        return hit;
    }
    if exe.is_none() {
        *exe = Some(std::env::current_exe().and_then(std::fs::read).unwrap_or_default());
    }
    let found = scan_linked_rlib(exe.as_deref().unwrap_or_default(), candidates, krate);
    if let Ok(mut m) = FOUND.lock() {
        m.get_or_insert_with(Default::default).insert(key, found.clone());
    }
    found
}

fn scan_linked_rlib(exe: &[u8], candidates: &[PathBuf], krate: &str) -> Option<PathBuf> {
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

/// Every `lib<crate>-<hash>.rlib` in `listed` (the folder of links, or `deps` itself), by crate:
/// each one's path in `deps` and when it was written. One listing serves every crate the game
/// links. `deps` can hold hundreds of thousands of files, and listing it once per crate was
/// most of the time a hot build took.
fn rlibs(listed: &Path, deps: &Path) -> std::collections::HashMap<String, Vec<(SystemTime, PathBuf)>> {
    let mut found: std::collections::HashMap<String, Vec<(SystemTime, PathBuf)>> = Default::default();
    // The folder of links names each library once; without it, the build's own folders do.
    let files: Vec<PathBuf> = if listed == deps {
        library_files(deps)
    } else {
        std::fs::read_dir(listed).into_iter().flatten().flatten().map(|e| e.path()).collect()
    };
    for file in files {
        let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let Some(krate) =
            name.strip_prefix("lib").and_then(|n| n.strip_suffix(".rlib")).and_then(|n| n.rsplit_once('-'))
        else {
            continue;
        };
        // Where the library really is: what its link points at.
        let path = std::fs::read_link(&file).unwrap_or(file);
        if let Ok(t) = std::fs::metadata(&path).and_then(|m| m.modified()) {
            found.entry(krate.0.to_string()).or_default().push((t, path));
        }
    }
    found
}

/// A crate's rlibs, best guess first: built no later than the running executable, newest first.
fn rlib_candidates(found: &std::collections::HashMap<String, Vec<(SystemTime, PathBuf)>>, krate: &str) -> Vec<PathBuf> {
    let exe_time = running_exe().modified;
    let mut found: Vec<(bool, SystemTime, PathBuf)> = found
        .get(krate)
        .into_iter()
        .flatten()
        .map(|(t, p)| (exe_time.is_some_and(|x| *t > x), *t, p.clone()))
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    found.into_iter().map(|f| f.2).collect()
}

/// The engine library among `libs` that was written after `exe` was, if there is one: the
/// engine was rebuilt after this process started (or after its binary was made), and what is
/// in `deps` is no longer what the process is made of. Only the engine's own crates count
/// (`velay*`): they are what changes underneath a running server, and they hold the types a
/// game shares with it.
fn rebuilt_since(libs: &[(String, PathBuf)], exe: Option<SystemTime>) -> Option<&Path> {
    let exe = exe?;
    libs.iter()
        .filter(|(krate, _)| krate.starts_with("velay"))
        .find(|(_, p)| std::fs::metadata(p).and_then(|m| m.modified()).is_ok_and(|t| t > exe))
        .map(|(_, p)| p.as_path())
}

// ----- kept builds -----

/// The record beside a kept library (`.velay/hot/b_<id>/build.json`).
pub(crate) const RECORD: &str = "build.json";

/// An engine library a kept build links, as it stood then.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct Lib {
    name: String,
    path: PathBuf,
    len: u64,
    modified: u64,
}

impl Lib {
    fn of(name: &str, path: &Path) -> Lib {
        let (len, modified) = stamp(path).unwrap_or_default();
        Lib { name: name.to_string(), path: path.to_path_buf(), len, modified }
    }

    fn holds(&self) -> bool {
        stamp(&self.path) == Some((self.len, self.modified))
    }
}

/// A file the compiler read for a kept build, as it stood then.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct Source {
    path: PathBuf,
    len: u64,
    modified: u64,
    hash: String,
}

impl Source {
    fn of(path: PathBuf) -> Option<Source> {
        let (len, modified) = stamp(&path)?;
        let hash = content_hash(&path)?;
        Some(Source { path, len, modified, hash })
    }

    /// Unchanged: the same size and time, or (a checkout, a save that changed nothing) the same
    /// contents.
    fn holds(&self) -> bool {
        match stamp(&self.path) {
            Some((len, modified)) if len == self.len => {
                modified == self.modified || content_hash(&self.path).as_ref() == Some(&self.hash)
            }
            _ => false,
        }
    }
}

/// A file's size and modification time (ns).
fn stamp(path: &Path) -> Option<(u64, u64)> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.len(), nanos(m.modified().ok()?)))
}

/// A hash of a file's contents. Not cryptographic: it only tells a file that changed from one
/// that was saved again unchanged, on this machine.
fn content_hash(path: &Path) -> Option<String> {
    use std::hash::Hasher;
    let mut h = std::hash::DefaultHasher::new();
    h.write(&std::fs::read(path).ok()?);
    Some(format!("{:016x}", h.finish()))
}

/// Everything a kept library was built from. While all of it holds, the library is what a
/// build would produce, and is loaded instead.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct Record {
    /// The compiler flags and everything else [`flags`] covers.
    flags: String,
    /// `velay_core` and every other crate it links, in the order they're given to the compiler.
    libs: Vec<Lib>,
    /// The manifest and every file the compiler read.
    sources: Vec<Source>,
    /// The engine binaries known to be linked from `libs` ([`Exe::key`]): for one of them, the
    /// record holding is enough, with no search for its libraries.
    exes: Vec<String>,
    /// The library's file name, in the record's folder.
    dylib: String,
}

struct Kept {
    dir: PathBuf,
    record: Record,
}

impl Kept {
    fn id(&self) -> String {
        let name = self.dir.file_name().unwrap_or_default().to_string_lossy();
        name.strip_prefix("b_").unwrap_or(&name).to_string()
    }

    fn save(&self) -> Result<()> {
        Ok(std::fs::write(self.dir.join(RECORD), serde_json::to_vec(&self.record)?)?)
    }

    /// Loads the kept library, and notes that this binary used it now (so it stays among the
    /// newest few, and the next open by this binary needs no search).
    fn load(&mut self, build: u64) -> Result<HotGame> {
        let game = load(&self.dir.join(&self.record.dylib), build, &self.id())?;
        let exe = &running_exe().key;
        if !self.record.exes.contains(exe) {
            self.record.exes.push(exe.clone());
        }
        // Best effort: unsaved, it is found again the slower way.
        let _ = self.save();
        Ok(game)
    }
}

/// The finished builds kept in a project's hot folder.
fn kept_builds(hot: &Path) -> Vec<Kept> {
    std::fs::read_dir(hot)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let dir = e.path();
            let record = serde_json::from_slice(&std::fs::read(dir.join(RECORD)).ok()?).ok()?;
            Some(Kept { dir, record })
        })
        .collect()
}

/// What a library depends on besides its sources and the libraries it links: the options the
/// compiler is given, what the manifest tells it, and the shim's text.
fn flags(m: &Manifest) -> String {
    use std::hash::Hasher;
    let mut shim = std::hash::DefaultHasher::new();
    shim.write(SHIM.as_bytes());
    format!(
        "1 {} {} {} [{}] opt-level=1 debug-assertions={} shim={:016x}",
        m.name,
        m.edition,
        m.version,
        m.deps.join(","),
        cfg!(debug_assertions),
        shim.finish()
    )
}

/// The manifest and every file the compiler read, from the dep-info it wrote (`<crate>.d`: the
/// sources and whatever they `include_str!`). Without one, every file under `src/`. `None` if
/// one of them can't be read, or was written after `before` (it changed while the compiler
/// ran, so nobody knows which version went in): such a build is used but not kept.
fn sources(dep_info: &Path, crate_dir: &Path, before: SystemTime) -> Option<Vec<Source>> {
    let mut paths = vec![crate_dir.join("Cargo.toml")];
    let listed = std::fs::read_to_string(dep_info).ok().and_then(|text| {
        let line = text.lines().find(|l| !l.starts_with('#') && l.contains(": "))?;
        let files = line.split_once(": ")?.1.replace("\\ ", "\0");
        Some(files.split_whitespace().map(|f| crate_dir.join(f.replace('\0', " "))).collect::<Vec<_>>())
    });
    match listed {
        Some(files) => paths.extend(files),
        None => {
            fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
                for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                    if e.path().is_dir() { walk(&e.path(), out) } else { out.push(e.path()) }
                }
            }
            walk(&crate_dir.join("src"), &mut paths);
        }
    }
    paths.sort();
    paths.dedup();
    let before = nanos(before);
    paths.into_iter().map(|p| Source::of(p).filter(|s| s.modified < before)).collect()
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
fn load(path: &Path, build: u64, id: &str) -> Result<HotGame> {
    let c = CString::new(path.as_os_str().as_encoded_bytes())?;
    // SAFETY: loading a library this engine compiled from the project's game crate; its symbols are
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
            id: id.to_string(),
        })
    }
}

#[cfg(not(unix))]
fn load(_path: &Path, _build: u64, _id: &str) -> Result<HotGame> {
    bail!("game-code hot reload is supported on macOS and Linux; restart the server to pick up changes")
}

/// Gets the project's game crate as a loaded library (without activating it): a kept build if
/// nothing it was built from has changed, else a fresh compile. One at a time per engine.
/// The project's own game, for a player that runs it in this process (`velay play`): built
/// against this binary, or a kept build reused as the server does, and loaded. `None` when the
/// project has no game crate, so the game compiled into the binary is the one to run. Its code
/// is called directly, without the shims a server's sessions go through: a panic in it ends the
/// process, as it would in a game built on its own.
pub fn load_project_game(project_root: &Path, crate_dir: &Path) -> Result<Option<Game>> {
    if !crate_dir.join("Cargo.toml").exists() {
        return Ok(None);
    }
    let state = Mutex::new(HotState::default());
    match build(project_root, crate_dir, &state)? {
        BuildOutcome::Built { code: GameCode::Hot(h), .. } => Ok(Some(h.game)),
        BuildOutcome::Built { code: GameCode::Static(g), .. } => Ok(Some(g)),
        BuildOutcome::Failed { errors, .. } => {
            let first =
                errors.first().map(|e| if e.rendered.is_empty() { e.message.clone() } else { e.rendered.clone() });
            bail!("the game's code doesn't build ({} errors)\n{}", errors.len(), first.unwrap_or_default())
        }
    }
}

pub(crate) fn build(project_root: &Path, crate_dir: &Path, state: &Mutex<HotState>) -> Result<BuildOutcome> {
    let turn = locked(state).turn.clone();
    let _one = turn.lock().unwrap_or_else(|e| e.into_inner());
    let outcome = build_one(project_root, crate_dir, state);
    let mut s = locked(state);
    s.building = false;
    if let Ok(BuildOutcome::Built { ms, reused, .. }) = &outcome {
        s.last_build_ms = Some(*ms);
        s.last_code = Some(if *reused { "reused" } else { "built" });
    }
    outcome
}

fn build_one(project_root: &Path, crate_dir: &Path, state: &Mutex<HotState>) -> Result<BuildOutcome> {
    let t0 = Instant::now();
    let ms = || t0.elapsed().as_secs_f64() * 1000.0;
    let lib_rs = crate_dir.join("src/lib.rs");
    if !lib_rs.exists() {
        bail!(
            "no game crate at {} (expected Cargo.toml and src/lib.rs exporting `pub const GAME: velay_core::Game`; \
             set \"game_crate\" in velay.json to use another folder)",
            crate_dir.display()
        );
    }
    let manifest = read_manifest(&crate_dir.join("Cargo.toml"))?;
    let hot = project_root.join(".velay/hot");
    std::fs::create_dir_all(&hot)?;
    let build = {
        let mut s = locked(state);
        s.builds += 1;
        s.builds
    };
    let exe = running_exe();
    let reused =
        |code: HotGame| BuildOutcome::Built { code: GameCode::Hot(code), warnings: Vec::new(), ms: ms(), reused: true };

    // Kept builds of this code as it stands. One made for this very binary, whose libraries
    // haven't changed since, is loaded with nothing more to look up.
    let flags = flags(&manifest);
    let mut kept = kept_builds(&hot);
    kept.retain(|k| k.record.flags == flags && k.record.sources.iter().all(Source::holds));
    if let Some(k) = kept.iter_mut().find(|k| k.record.exes.contains(&exe.key) && k.record.libs.iter().all(Lib::holds))
    {
        match k.load(build) {
            Ok(code) => return Ok(reused(code)),
            Err(e) => log::debug!("hot reload: the kept build in {} can't be loaded ({e:#})", k.dir.display()),
        }
    }

    let refused = |message: String| {
        let error = Diagnostic {
            level: "error".into(),
            file: None,
            line: None,
            column: None,
            code: None,
            rendered: message.clone(),
            message,
        };
        BuildOutcome::Failed { errors: vec![error], warnings: Vec::new(), ms: ms(), engine_changed: true }
    };
    if let Some(said) = locked(state).engine_changed.clone() {
        return Ok(refused(said));
    }
    // From here on it's a build: the libraries this binary was linked from are looked up, and
    // unless another binary left a library built against the same ones, the compiler runs.
    locked(state).building = true;
    let deps = deps_dir()?;
    // rustc lists its `-L dependency=` folder for every crate it resolves; a cache with hundreds
    // of thousands of files made that the slowest part of a reload. Link against a folder of
    // just the libraries in it instead.
    let search = library_links(&deps, &hot).unwrap_or_else(|e| {
        log::debug!("hot reload: no library links ({e:#}); searching {}", deps.display());
        deps.clone()
    });
    let found = rlibs(&search, &deps);
    let mut exe_bytes = None;
    let mut externs: Vec<(String, PathBuf)> = Vec::new();
    for dep in manifest.deps.iter().filter(|d| d.replace('-', "_") != "velay_core") {
        let k = dep.replace('-', "_");
        let candidates = rlib_candidates(&found, &k);
        let linked = linked_rlib(&candidates, &k, &mut exe_bytes);
        let found = linked.or_else(|| candidates.into_iter().next()).with_context(|| {
            format!(
                "the game crate depends on {dep}, but this server wasn't built with it (no lib{k}-*.rlib in {}); \
                 hot-reloaded game crates can use velay_core and crates the engine links",
                deps.display()
            )
        })?;
        externs.push((k, found));
    }
    let proven = locked(state).core_rlib.clone();
    let core_candidates = match proven {
        Some(p) if p.exists() => vec![p],
        _ => {
            let mut c = rlib_candidates(&found, "velay_core");
            if let Some(linked) = linked_rlib(&c, "velay_core", &mut exe_bytes) {
                c.retain(|p| *p != linked);
                c.insert(0, linked);
            }
            c
        }
    };
    drop(exe_bytes);
    log::debug!("hot reload: this binary's libraries found in {:.0} ms", ms());
    let Some(first) = core_candidates.first() else {
        bail!("no libvelay_core-*.rlib in {}; hot reload needs a development build of the engine", deps.display());
    };

    // The engine rebuilt since this binary was made: nothing built against what's in `deps`
    // now would match the process. Say so before compiling or loading anything.
    let mut libs = vec![("velay_core".to_string(), first.clone())];
    libs.extend(externs.iter().cloned());
    if let Some(newer) = rebuilt_since(&libs, exe.modified) {
        let message = format!(
            "the engine was rebuilt after this server started ({} is newer than the running binary), so game \
             code can no longer be built to match it here: restart the server (close the studio and open the \
             game again)",
            newer.file_name().unwrap_or_default().to_string_lossy()
        );
        locked(state).engine_changed = Some(message.clone());
        return Ok(refused(message));
    }

    let mut last_err = None;
    for core in core_candidates.iter().take(6) {
        libs[0].1 = core.clone();
        // Only the best guess was checked above; the others must be no newer either.
        if rebuilt_since(&libs[..1], exe.modified).is_some() {
            continue;
        }
        let linked: Vec<Lib> = libs.iter().map(|(k, p)| Lib::of(k, p)).collect();
        // Kept by another binary linked from the same libraries (the stock engine and a test,
        // say): the same library serves this one.
        if let Some(k) = kept.iter_mut().find(|k| k.record.libs == linked) {
            match k.load(build) {
                Ok(code) => {
                    locked(state).core_rlib = Some(core.clone());
                    return Ok(reused(code));
                }
                Err(e) => log::debug!("hot reload: the kept build in {} can't be loaded ({e:#})", k.dir.display()),
            }
        }

        // A folder and a library name no build has had before: `dlopen` returns the library
        // already loaded for a path it knows, so a path is never used for a second build.
        let id = {
            use std::hash::Hasher;
            let mut h = std::hash::DefaultHasher::new();
            h.write_u32(std::process::id());
            h.write_u64(nanos(SystemTime::now()));
            h.write_u64(build);
            format!("{:016x}", h.finish())
        };
        let out = hot.join(format!("b_{id}"));
        std::fs::create_dir_all(&out)?;
        let before = SystemTime::now();
        let common = |cmd: &mut Command| {
            cmd.arg("--error-format=json")
                .args(["-C", "opt-level=1", "-C", "debuginfo=0", "-C", "embed-bitcode=no"])
                // The same `cfg!(debug_assertions)` as the server that loads it, so game code
                // that branches on it (a dev server address, extra checks) behaves the same
                // hot-reloaded as built in.
                .args(["-C", if cfg!(debug_assertions) { "debug-assertions=on" } else { "debug-assertions=off" }])
                .arg("-L")
                .arg(format!("dependency={}", search.display()));
            for (k, p) in &libs {
                cmd.arg("--extern").arg(format!("{k}={}", p.display()));
            }
        };
        // 1. The game crate itself, as an rlib (incremental, so big game crates rebuild fast),
        // with the list of every file the compiler read.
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
            .arg("--emit=dep-info,link")
            .arg("-C")
            .arg(format!("incremental={}", hot.join("incr").display()))
            .args(["-C", "metadata=velay_hot_game"])
            .arg("--out-dir")
            .arg(&out);
        common(&mut cmd);
        let (ok, stderr) = run_capped(cmd, Duration::from_secs(300))?;
        log::debug!("hot reload: game crate compiled by {:.0} ms", ms());
        let (errors, warnings) = parse_diagnostics(&stderr, project_root);
        if !ok {
            let _ = std::fs::remove_dir_all(&out);
            return Ok(BuildOutcome::Failed { errors, warnings, ms: ms(), engine_changed: false });
        }
        // 2. The shim: a dylib exporting panic-safe entry points.
        let shim = out.join("shim.rs");
        std::fs::write(&shim, SHIM.replace("__GAME_CRATE__", &manifest.name))?;
        let rlib = out.join(format!("lib{}.rlib", manifest.name));
        let dylib_name = format!("libvelay_game_{id}.{}", std::env::consts::DLL_EXTENSION);
        let dylib = out.join(&dylib_name);
        let mut cmd = Command::new(rustc());
        cmd.args(["--crate-name", &format!("velay_hot_shim_{id}"), "--crate-type", "cdylib", "--edition", "2024"])
            .arg(&shim)
            .arg("--extern")
            .arg(format!("{}={}", manifest.name, rlib.display()))
            .arg("-L")
            .arg(format!("dependency={}", out.display()))
            .arg("-o")
            .arg(&dylib);
        common(&mut cmd);
        let (ok, stderr) = run_capped(cmd, Duration::from_secs(300))?;
        log::debug!("hot reload: library linked by {:.0} ms", ms());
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
            let _ = std::fs::remove_dir_all(&out);
            return Ok(BuildOutcome::Failed { errors, warnings, ms: ms(), engine_changed: false });
        }
        match load(&dylib, build, &id) {
            Ok(h) => {
                locked(state).core_rlib = Some(core.clone());
                // Keep it, with what it was built from, unless a source changed under the
                // compiler. Only the library stays: the rlib and the shim were steps to it.
                let dep_info = out.join(format!("{}.d", manifest.name));
                if let Some(sources) = sources(&dep_info, crate_dir, before) {
                    let record = Record {
                        flags: flags.clone(),
                        libs: linked,
                        sources,
                        exes: vec![exe.key.clone()],
                        dylib: dylib_name,
                    };
                    if let Err(e) = (Kept { dir: out.clone(), record }).save() {
                        log::debug!("hot reload: build {id} isn't kept ({e:#})");
                    }
                }
                for spent in [&rlib, &shim, &dep_info] {
                    let _ = std::fs::remove_file(spent);
                }
                // Older builds' files can go: loaded libraries stay mapped after their files
                // are deleted.
                crate::tidy::prune_hot(&hot, crate::tidy::KEEP_HOT, Some(&out));
                return Ok(BuildOutcome::Built { code: GameCode::Hot(h), warnings, ms: ms(), reused: false });
            }
            // Another velay_core build in deps/: try the next candidate.
            Err(e) => {
                let _ = std::fs::remove_dir_all(&out);
                last_err = Some(e);
            }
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

    /// Cargo 1.100 and later keep each crate's libraries in `build/<crate>/<hash>/out/` and
    /// make no `deps`: the engine's binary beside that folder, and a test binary inside it,
    /// both find it, and every library in it is found where it really is.
    #[cfg(unix)]
    #[test]
    fn the_newer_cargo_layout_is_found_and_searched() {
        let root = std::env::temp_dir().join(format!("velay-nested-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let profile = root.join("target/debug");
        let core = profile.join("build/velay_core/0123abcd/out");
        let serde = profile.join("build/serde/89ef4567/out");
        let test = profile.join("build/velay_server/aa11bb22/out");
        for d in [&core, &serde, &test, &profile.join("build/velay_core/0123abcd/fingerprint")] {
            std::fs::create_dir_all(d).unwrap();
        }
        for f in ["libvelay_core-0123abcd.rlib", "libvelay_core-0123abcd.rmeta", "velay_core-0123abcd.d"] {
            std::fs::write(core.join(f), b"x").unwrap();
        }
        std::fs::write(serde.join("libserde-89ef4567.rlib"), b"x").unwrap();
        let build = profile.join("build");
        assert_eq!(deps_dir_for(&profile.join("velay")).unwrap(), build);
        assert_eq!(deps_dir_for(&test.join("hot-aa11bb22")).unwrap(), build);

        let names = |files: &[PathBuf]| -> Vec<String> {
            files.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect()
        };
        assert_eq!(
            names(&library_files(&build)),
            ["libserde-89ef4567.rlib", "libvelay_core-0123abcd.rlib", "libvelay_core-0123abcd.rmeta"]
        );
        // One folder of links for rustc to search, and each rlib resolved to its real place.
        let hot = root.join("hot");
        std::fs::create_dir_all(&hot).unwrap();
        let links = library_links(&build, &hot).unwrap();
        assert_eq!(std::fs::read_dir(&links).unwrap().count(), 3);
        for listed in [&links, &build] {
            let found = rlibs(listed, &build);
            assert_eq!(found["velay_core"][0].1, core.join("libvelay_core-0123abcd.rlib"));
            assert_eq!(found["serde"][0].1, serde.join("libserde-89ef4567.rlib"));
        }
        // A rebuilt crate (a new hash folder) makes the links again; nothing new keeps them.
        let before = libraries_stamp(&build).unwrap();
        assert_eq!(libraries_stamp(&build).unwrap(), before);
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::create_dir_all(profile.join("build/serde/ffff0000/out")).unwrap();
        assert_ne!(libraries_stamp(&build).unwrap(), before);
        // With a `deps` folder it is the older layout, whatever else is there.
        std::fs::create_dir_all(profile.join("deps")).unwrap();
        assert_eq!(deps_dir_for(&profile.join("velay")).unwrap(), profile.join("deps"));
        let _ = std::fs::remove_dir_all(&root);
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
