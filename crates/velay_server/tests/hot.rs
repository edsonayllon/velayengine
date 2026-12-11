//! Game-code hot reload: build a project's game crate, swap it in while a session runs, report
//! compiler errors as data, survive a panicking system.

use serde_json::json;
use std::time::Instant;
use velay_core::Game;
use velay_server::{Engine, Project};

const CARGO_TOML: &str = r#"[package]
name = "hot_game"
version = "0.1.0"
edition = "2024"

[lib]
crate-type = ["rlib"]

[dependencies]
velay_core = { path = "__CORE__" }
"#;

/// The game: everything with `Speed` moves by `speed.x * MULT` per tick.
fn game_source(mult: f32, extra_field: bool, body_extra: &str) -> String {
    format!(
        r#"use velay_core::serde::{{Deserialize, Serialize}};
use velay_core::{{Component, Game, Schedule, Transform, World}};

#[derive(Clone, Default, Serialize, Deserialize, velay_core::schemars::JsonSchema)]
#[serde(crate = "velay_core::serde", default)]
#[schemars(crate = "velay_core::schemars")]
pub struct Speed {{
    pub x: f32,
    {field}
}}

impl Component for Speed {{
    const NAME: &'static str = "Speed";
}}

const MULT: f32 = {mult:?};

fn setup(w: &mut World) {{
    w.register::<Speed>();
}}

fn schedule() -> Schedule {{
    let mut s = Schedule::new();
    s.add("move", |w: &mut World| {{
        {body_extra}
        let speeds = w.view::<Speed>();
        let mut tr = w.view_mut::<Transform>();
        for (e, sp) in speeds.iter() {{
            if let Some(t) = tr.get_mut(e) {{
                t.translation.x += sp.x * MULT;
            }}
        }}
    }});
    s
}}

pub const GAME: Game = Game {{ name: "hot_game", setup, schedule }};
"#,
        field = if extra_field { "pub y: f32," } else { "" },
    )
}

fn x_of(e: &Engine, session: &str) -> f64 {
    let r =
        e.call("world.query", json!({"session": session, "entities": ["mover"], "components": ["Transform"]})).unwrap();
    r["entities"][0]["components"]["Transform"]["translation"][0].as_f64().unwrap()
}

/// One test compiles at a time: each times its builds, and two compilers at once on a busy
/// machine make those times mean nothing.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn build_reload_keep_session_report_errors() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("velay_hot_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let project = Project::create(&dir, "hot").unwrap();
    let core = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../velay_core");
    std::fs::create_dir_all(dir.join("game/src")).unwrap();
    std::fs::write(dir.join("game/Cargo.toml"), CARGO_TOML.replace("__CORE__", &core.display().to_string())).unwrap();
    let lib = dir.join("game/src/lib.rs");
    std::fs::write(&lib, game_source(1.0, false, "")).unwrap();

    let e = Engine::new(Game::empty(), Some(project)).unwrap();
    e.call(
        "world.apply_ops",
        json!({"ops": [
            {"op": "spawn", "name": "mover", "components": {"Transform": {}, "Speed": {"x": 1.0}}}
        ]}),
    )
    .unwrap();

    // First build: compiles the game crate cold.
    let t0 = Instant::now();
    let r = e.call("code.reload", json!({})).unwrap();
    assert_eq!(r["ok"], true, "{r:#}");
    let cold = t0.elapsed();
    assert_eq!(e.game_name(), "hot_game");
    let schema = e.call("world.schema", json!({"component": "Speed"})).unwrap();
    assert!(schema["components"][0]["schema"].is_object(), "Speed is now a typed component");

    e.call("sim.reset", json!({"session": "play"})).unwrap();
    e.call("sim.step", json!({"session": "play", "ticks": 10})).unwrap();
    assert_eq!(x_of(&e, "play"), 10.0);

    // Edit -> reloaded: the session keeps its world and tick; only the code changes.
    std::fs::write(&lib, game_source(2.0, true, "")).unwrap();
    let t0 = Instant::now();
    let r = e.call("code.reload", json!({})).unwrap();
    let warm = t0.elapsed();
    assert_eq!(r["ok"], true, "{r:#}");
    assert_eq!(r["migrated"]["sessions"], 1);
    let s = e.call("sim.step", json!({"session": "play", "ticks": 10})).unwrap();
    assert_eq!(s["tick"], 20, "the session kept its tick");
    assert_eq!(x_of(&e, "play"), 30.0, "10 ticks of old code + 10 ticks of new code");
    let schema = e.call("world.schema", json!({"component": "Speed"})).unwrap();
    assert!(schema["components"][0]["schema"]["properties"]["y"].is_object(), "new field visible: {schema}");

    // A compile error comes back as data, and the running code is untouched.
    std::fs::write(&lib, game_source(3.0, true, "let oops: u32 = \"not a number\";")).unwrap();
    let r = e.call("code.build", json!({})).unwrap();
    assert_eq!(r["ok"], false);
    let err = &r["errors"][0];
    assert_eq!(err["file"], "game/src/lib.rs", "{r:#}");
    assert_eq!(err["line"], 25, "{r:#}");
    assert!(err["message"].as_str().unwrap().contains("mismatched types"), "{r:#}");
    let r = e.call("code.reload", json!({})).unwrap();
    assert_eq!(r["ok"], false);
    e.call("sim.step", json!({"session": "play", "ticks": 1})).unwrap();
    assert_eq!(x_of(&e, "play"), 32.0);

    // A panicking system is an error from sim.step, not a dead server. (The game quiets its own
    // panic hook first, so the expected panic doesn't read as a failure in the test log.)
    let body = "if w.find(\"mover\").is_some() { std::panic::set_hook(Box::new(|_| {})); panic!(\"game bug\"); }";
    std::fs::write(&lib, game_source(1.0, true, body)).unwrap();
    assert_eq!(e.call("code.reload", json!({})).unwrap()["ok"], true);
    let err = e.call("sim.step", json!({"session": "play", "ticks": 1})).unwrap_err();
    assert!(format!("{err:#}").contains("game bug"), "{err:#}");
    e.call("engine.status", json!({})).unwrap();

    let st = e.call("perf.stats", json!({})).unwrap();
    eprintln!(
        "hot reload: cold build+reload {:.0} ms, edit->reloaded {:.0} ms (build {} ms)",
        cold.as_secs_f64() * 1000.0,
        warm.as_secs_f64() * 1000.0,
        st["last_build_ms"]
    );
    assert!(warm.as_secs_f64() < 5.0, "reload took {warm:?}");
}

/// A project in a folder of its own with the little game crate in `game/`. Returns the project's
/// folder and the crate's `src/lib.rs`.
fn hot_project(name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("velay_hot_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    Project::create(&dir, name).unwrap();
    let core = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../velay_core");
    std::fs::create_dir_all(dir.join("game/src")).unwrap();
    std::fs::write(dir.join("game/Cargo.toml"), CARGO_TOML.replace("__CORE__", &core.display().to_string())).unwrap();
    let lib = dir.join("game/src/lib.rs");
    (dir, lib)
}

/// The finished builds kept in a project (`.velay/hot/b_*` with a record).
fn kept(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir.join(".velay/hot"))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().join("build.json").is_file())
        .count()
}

/// A game is compiled once. Opening it again, or asking for a reload when nothing it was built
/// from has changed, loads the kept library; a change to its source compiles it again; going
/// back to the earlier source finds the earlier library.
#[test]
fn an_unchanged_game_is_built_once_and_a_changed_one_again() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, lib) = hot_project("kept");
    std::fs::write(&lib, game_source(1.0, false, "")).unwrap();
    let open = || Engine::new(Game::empty(), Some(Project::open(&dir).unwrap())).unwrap();
    let moved = |e: &Engine| {
        e.call("sim.reset", json!({"session": "play"})).unwrap();
        e.call("sim.step", json!({"session": "play", "ticks": 10})).unwrap();
        x_of(e, "play")
    };

    let first = open();
    first
        .call(
            "world.apply_ops",
            json!({"ops": [{"op": "spawn", "name": "mover", "components": {"Transform": {}, "Speed": {"x": 1.0}}}]}),
        )
        .unwrap();
    first.flush().unwrap();
    let r = first.call("code.reload", json!({})).unwrap();
    assert_eq!((&r["ok"], &r["reused"]), (&json!(true), &json!(false)), "{r:#}");
    assert_eq!(first.call("perf.stats", json!({})).unwrap()["last_code"], "built");
    assert_eq!(kept(&dir), 1);
    assert_eq!(moved(&first), 10.0);
    // Asked again with nothing changed: the library that is running stays, and so does every
    // session (nothing is migrated).
    let r = first.call("code.reload", json!({})).unwrap();
    assert_eq!((&r["ok"], &r["unchanged"]), (&json!(true), &json!(true)), "{r:#}");
    first.call("sim.step", json!({"session": "play", "ticks": 10})).unwrap();
    assert_eq!(x_of(&first, "play"), 20.0, "the session carried on");

    // The project opened again (another engine): nothing is compiled, and the game is the same.
    let again = open();
    let t0 = Instant::now();
    let r = again.call("code.reload", json!({})).unwrap();
    let reuse = t0.elapsed();
    assert_eq!((&r["ok"], &r["reused"]), (&json!(true), &json!(true)), "{r:#}");
    assert_eq!(again.game_name(), "hot_game");
    assert_eq!(moved(&again), 10.0);
    let st = again.call("perf.stats", json!({})).unwrap();
    assert_eq!(st["last_code"], "reused");
    eprintln!(
        "hot reload: kept library loaded in {:.0} ms (build {} ms)",
        reuse.as_secs_f64() * 1000.0,
        st["last_build_ms"]
    );
    assert!(reuse.as_secs_f64() < 1.0, "loading a kept library took {reuse:?}");
    assert_eq!(kept(&dir), 1);

    // Saved again without a change (a checkout, an editor's save): still the same build.
    std::fs::write(&lib, game_source(1.0, false, "")).unwrap();
    assert_eq!(open().call("code.reload", json!({})).unwrap()["reused"], true);

    // A change to the source is compiled, and the new code runs.
    std::fs::write(&lib, game_source(2.0, false, "")).unwrap();
    let changed = open();
    let r = changed.call("code.reload", json!({})).unwrap();
    assert_eq!((&r["ok"], &r["reused"]), (&json!(true), &json!(false)), "{r:#}");
    assert_eq!(moved(&changed), 20.0);
    assert_eq!(kept(&dir), 2);

    // Back to the source as it was: its library is still there.
    std::fs::write(&lib, game_source(1.0, false, "")).unwrap();
    let back = open();
    let r = back.call("code.reload", json!({})).unwrap();
    assert_eq!((&r["ok"], &r["reused"]), (&json!(true), &json!(true)), "{r:#}");
    assert_eq!(moved(&back), 10.0);

    // A build that fails keeps nothing, and the folder never holds more than a few libraries.
    for mult in [3.0, 4.0] {
        std::fs::write(&lib, game_source(mult, false, "")).unwrap();
        assert_eq!(open().call("code.reload", json!({})).unwrap()["ok"], true);
    }
    std::fs::write(&lib, game_source(6.0, false, "let oops: u32 = \"not a number\";")).unwrap();
    assert_eq!(open().call("code.reload", json!({})).unwrap()["ok"], false);
    assert_eq!(kept(&dir), velay_server::tidy::KEEP_HOT);
    let folders = std::fs::read_dir(dir.join(".velay/hot"))
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("b_"));
    assert_eq!(folders.count(), velay_server::tidy::KEEP_HOT, "nothing unfinished is left behind");
    let _ = std::fs::remove_dir_all(&dir);
}
