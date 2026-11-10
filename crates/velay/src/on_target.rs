//! Checks run against a game while it runs on a simulator or device, through the engine server a
//! dev build embeds (plan rule 6: "a check that only works on the host doesn't count"). Each
//! check that passes is recorded as a proof at the target's level.
//!
//! `velay export <target> --dev --smoke` calls [`suite`] while the game is up.

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;
use velay_export::proof::{self, Level};
use velay_server::{Client, Engine, Project};

/// The level a pass on `target` proves.
fn level(target: &str) -> Level {
    if target.ends_with("-sim") { Level::Simulator } else { Level::Device }
}

/// Runs every check against the game at `addr` (built from `project` for `target`). The first
/// failure stops the run with what went wrong; earlier passes stay recorded.
pub fn suite(addr: &str, target: &str, project: &Path) -> Result<()> {
    let mut game = Client::connect(addr)?;
    // Leftovers of a run that was cut short would be restored from the game's save.
    clean(&mut game);
    let result = checks(&mut game, target);
    // Leave the game as it was found, pass or fail.
    clean(&mut game);
    result?;
    replay(&mut game, target, project)
}

/// The entities the checks add.
const PROBES: [&str; 6] = ["proof_card", "proof_menu", "proof_tiny", "proof_label", "proof_cube", "proof_sun"];

/// Removes the checks' entities, whichever of them exist.
fn clean(game: &mut Client) {
    for name in PROBES {
        let _ = live(game, json!([{"op": "despawn", "entity": name}]));
    }
}

/// The checks against the running game's world and renderer.
fn checks(game: &mut Client, target: &str) -> Result<()> {
    let lv = level(target);

    // Live ops: a change made from here is in the running game's world.
    live(game, json!([
        {"op": "spawn", "name": "proof_sun", "components": {"Light": {"intensity": 4.0}, "Transform": {"rotation": [-50, 30, 0]}}},
        {"op": "spawn", "name": "proof_cube", "components": {
            "Transform": {"translation": [0, 0, -2]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.6, 0.6, 0.6]}, "material": {"base_color": [0.9, 0.3, 0.2, 1]}}}},
    ]))
    .context("applying ops to the running game")?;
    live(
        game,
        json!([{"op": "patch", "entity": "proof_cube", "component": "Transform", "value": {"translation": [0, 0.25, -2]}}]),
    )?;
    // A live op lands on the game's next tick and shows once that tick is published.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let q = game.call("world.query", json!({"session": "device", "entities": ["proof_cube"]}))?;
        if q["entities"][0]["components"]["Transform"]["translation"][1].as_f64() == Some(0.25) {
            break;
        }
        ensure!(std::time::Instant::now() < deadline, "a value tuned live isn't in the running game after 5 s: {q:#}");
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    proof::record("ops.on_target", lv, target, "spawned and tuned an entity in the running game");

    // The ID buffer and view.inspect, rendered by the target's own GPU.
    let seen = game
        .call(
            "view.inspect",
            json!({"session": "device", "entities": ["proof_cube"], "width": 320, "height": 180, "ui": false}),
        )
        .context("view.inspect on the target (it renders with the target's GPU)")?;
    ensure!(
        seen["entities"][0]["state"] == "on_screen",
        "the cube in front of the camera isn't seen on screen: {seen:#}"
    );
    proof::record("inspect.on_target", lv, target, "the ID buffer finds an entity on the target's GPU");

    // A menu standing in the world (`UiWorld`): drawn on its quad and found by the ID buffer.
    live(
        game,
        json!([
            {"op": "spawn", "name": "proof_menu", "components": {
                "Transform": {"translation": [0.9, 0.25, -2]}, "UiWorld": {"size": [0.8, 0.45], "pixels_per_metre": 400}}},
            {"op": "spawn", "name": "proof_card", "components": {
                "Parent": {"entity": "proof_menu"}, "UiPanel": {"size": [0, 0], "color": [0.85, 0.12, 0.1, 1]}}},
        ]),
    )?;
    std::thread::sleep(std::time::Duration::from_millis(500));
    let menu = game.call(
        "view.inspect",
        json!({"session": "device", "entities": ["proof_menu"], "width": 320, "height": 180, "ui": false}),
    )?;
    let m = &menu["entities"][0];
    ensure!(
        // The game's camera frames the scene itself, so the panel may run past an edge.
        matches!(m["state"].as_str(), Some("on_screen" | "partly_off_screen")) && m["pixels"].as_u64().unwrap_or(0) > 0,
        "a world-space panel in front of the camera isn't drawn on the target: {menu:#}"
    );
    proof::record(
        "panel.on_target",
        lv,
        target,
        &format!("a world-space panel covers {} pixels of a 320x180 view", m["pixels"]),
    );

    // The layout checks, on the target's real screen size and fonts.
    live(
        game,
        json!([
            {"op": "spawn", "name": "proof_label", "components": {
                "UiPanel": {"anchor": "top_left", "offset": [40, 40], "size": [260, 60], "color": [0.1, 0.1, 0.14, 1]},
                "UiText": {"text": "On target", "font_size": 22, "color": [1, 1, 1, 1]}}},
            {"op": "spawn", "name": "proof_tiny", "components": {
                "UiPanel": {"anchor": "top_left", "offset": [40, 120], "size": [260, 30], "color": [0.1, 0.1, 0.14, 1]},
                "UiText": {"text": "too small to read", "font_size": 4, "color": [1, 1, 1, 1]}}},
        ]),
    )?;
    std::thread::sleep(std::time::Duration::from_millis(500));
    let ui = game.call(
        "view.inspect",
        json!({"session": "device", "entities": ["proof_label", "proof_tiny"], "width": 640, "height": 360}),
    )?;
    let issue = |who: &str| {
        ui["issues"].as_array().into_iter().flatten().any(|i| i["kind"] == "small_glyphs" && i["name"] == who)
    };
    ensure!(issue("proof_tiny"), "glyphs too small to read weren't flagged on the target: {:#}", ui["issues"]);
    ensure!(!issue("proof_label"), "a readable label was flagged on the target: {:#}", ui["issues"]);
    proof::record("layout.on_target", lv, target, "the layout checks flag a seeded fault and pass a good label");

    Ok(())
}

/// The whole session, recorded on the target, replays on this machine to the same state.
fn replay(game: &mut Client, target: &str, project: &Path) -> Result<()> {
    let lv = level(target);
    std::thread::sleep(std::time::Duration::from_millis(500));
    let rec = game.call("device.recording", json!({})).context("reading the session's recording")?;
    let config = Project::open(project)?;
    if config.config.game_crate.is_some() || project.join("game").is_dir() {
        // Its own game code isn't in this binary, so the session can't be replayed from here.
        return Ok(());
    }
    let host = Engine::new(crate::standard_game(), Some(config))?;
    let replay =
        host.call("playtest.run", rec["replay"]["params"].clone()).context("replaying the session on this machine")?;
    ensure!(
        replay["start_hash"] == rec["start"]["hash"],
        "the replay doesn't start from the world the target started from ({} here, {} there)",
        replay["start_hash"],
        rec["start"]["hash"]
    );
    ensure!(
        replay["final"]["hash"] == rec["end"]["hash"],
        "the session recorded on the target doesn't replay to the same state here (tick {} there, {} here)",
        rec["end"]["tick"],
        replay["final"]["tick"]
    );
    proof::record("replay.on_target", lv, target, &format!("{} ticks replay to the same hash", rec["end"]["tick"]));
    Ok(())
}

/// Applies ops to the running game's world.
fn live(game: &mut Client, ops: Value) -> Result<Value> {
    game.call("world.apply_ops", json!({"session": "device", "ops": ops}))
}
