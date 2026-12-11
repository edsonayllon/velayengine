//! A server left running while the engine is rebuilt refuses to build game code, and says why.
//! In a file (a process) of its own: it points the engine at a libraries folder of its making.

use serde_json::json;
use velay_core::Game;
use velay_server::{Engine, Project};

#[test]
fn a_server_older_than_the_engine_refuses_to_build_game_code() {
    let dir = std::env::temp_dir().join(format!("velay_hot_changed_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // The engine's libraries as a rebuild leaves them: the same names, written after this
    // binary was.
    let deps = dir.join("deps");
    std::fs::create_dir_all(&deps).unwrap();
    std::fs::write(deps.join("libvelay_core-0123456789abcdef.rlib"), b"a newer build").unwrap();
    // SAFETY: the only test in this process, before anything reads the environment.
    unsafe { std::env::set_var("VELAY_DEPS_DIR", &deps) };

    let root = dir.join("project");
    Project::create(&root, "changed").unwrap();
    std::fs::create_dir_all(root.join("game/src")).unwrap();
    std::fs::write(
        root.join("game/Cargo.toml"),
        "[package]\nname = \"hot_game\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nvelay_core = \"*\"\n",
    )
    .unwrap();
    std::fs::write(
        root.join("game/src/lib.rs"),
        "use velay_core::{Game, Schedule};\npub const GAME: Game = Game { name: \"hot_game\", setup: |_| {}, schedule: Schedule::new };\n",
    )
    .unwrap();

    let e = Engine::new(Game::empty(), Some(Project::open(&root).unwrap())).unwrap();
    for method in ["code.build", "code.reload"] {
        let r = e.call(method, json!({})).unwrap();
        assert_eq!((&r["ok"], &r["engine_changed"]), (&json!(false), &json!(true)), "{method}: {r:#}");
        let said = r["errors"][0]["message"].as_str().unwrap();
        assert!(said.contains("the engine was rebuilt") && said.contains("restart the server"), "{said}");
        assert!(said.contains("libvelay_core-0123456789abcdef.rlib"), "it names what changed: {said}");
    }
    // Nothing was compiled or loaded, and the server carries on with the code it had.
    let built = std::fs::read_dir(root.join(".velay/hot"))
        .unwrap()
        .flatten()
        .any(|f| f.file_name().to_string_lossy().starts_with("b_"));
    assert!(!built, "refused before compiling");
    assert_eq!(e.game_name(), Game::empty().name);
    assert_eq!(e.call("perf.stats", json!({})).unwrap()["last_code"], json!(null));
    e.call("engine.status", json!({})).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
