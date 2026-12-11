//! `velay agent-hook`: tells open studios that an agent working outside them is busy, so the
//! person's sphere shows it thinking for a whole turn, not only while its engine calls come in.
//!
//! Claude Code runs it from its hooks (`velay agent-hook --install`, run in a project, adds them
//! to that project's settings and never to the user's, so other repositories don't run it): a prompt sent
//! (`UserPromptSubmit`) or a tool about to run (`PreToolUse`) is `working`; the turn ending
//! (`Stop`) is `idle`. Claude Code passes the event as JSON on stdin; `velay agent-hook working`
//! and `velay agent-hook idle` work from anything else.
//!
//! With a tool about to run, the hook also says what the agent is doing in a few plain words
//! (`doing`: "Changing the game's code: garden", "Looking at the game"), worked out from the
//! tool and what it was given ([`doing_for`]). The studio shows it under the sphere, so someone
//! watching the game change knows what is being changed.
//!
//! The protocol is one engine call, `ui.agent {state, doing?}`, to every studio that's open
//! (`doing` only to the studio of the world the agent is working in): each
//! records itself in `<velay home>/studios/<pid>.json` (`{root, addr}`) while it runs. A hook
//! never fails the agent: it does what it can in a moment and exits 0.

use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// Where open studios record themselves.
pub fn studios_dir() -> PathBuf {
    velay_platform::velay_home().join("studios")
}

/// An open studio's record, removed when the studio closes.
pub struct Registration(PathBuf);

impl Registration {
    /// Records this process's studio for `root`, served at `addr`.
    pub fn new(root: &Path, addr: &str) -> Registration {
        let path = studios_dir().join(format!("{}.json", std::process::id()));
        let _ = std::fs::create_dir_all(studios_dir());
        let _ = std::fs::write(&path, json!({"root": root, "addr": addr}).to_string());
        Registration(path)
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The state a Claude Code hook event means, if any.
pub fn state_for(event: &str) -> Option<&'static str> {
    match event {
        "UserPromptSubmit" | "PreToolUse" | "PostToolUse" | "SubagentStart" => Some("working"),
        "Stop" | "SessionEnd" => Some("idle"),
        "working" => Some("working"),
        "idle" => Some("idle"),
        _ => None,
    }
}

/// Runs the hook: `arg` is `working`/`idle`, or empty to read Claude Code's event from stdin.
pub fn run(arg: Option<&str>) -> Result<()> {
    let (event, doing, places) = match arg {
        Some(a) => (a.to_string(), None, Vec::new()),
        None => {
            let text = std::io::read_to_string(std::io::stdin()).unwrap_or_default();
            let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
            // Where the agent is: its working folder, and the file it is about to touch.
            let places = [&v["cwd"], &v["tool_input"]["file_path"]]
                .iter()
                .filter_map(|p| p.as_str())
                .map(PathBuf::from)
                .collect();
            (v["hook_event_name"].as_str().unwrap_or("").to_string(), doing_for(&v), places)
        }
    };
    let Some(state) = state_for(&event) else { return Ok(()) };
    for (root, addr) in live_studios() {
        // Every studio hears that an agent is at work; only the studio of the world it is
        // working in is told what on, or another world's studio would narrate this one's changes.
        let mut call = json!({"state": state});
        if let Some(d) = doing.as_ref().filter(|_| places.iter().any(|p| p.starts_with(&root))) {
            call["doing"] = Value::String(d.clone());
        }
        // Each studio gets a moment; one that doesn't answer is skipped.
        if let Ok(mut c) = velay_server::Client::connect(&addr) {
            let _ = c.call("ui.agent", call);
        }
    }
    Ok(())
}

/// What a Claude Code hook event says the agent is doing, in words for the person watching:
/// the part of the game a file belongs to, what an engine tool does, or the agent's own
/// description of a command. `None` for events that say nothing new (the last line stays).
pub fn doing_for(event: &Value) -> Option<String> {
    match event["hook_event_name"].as_str()? {
        "UserPromptSubmit" => return Some("Reading what you asked for".into()),
        "PreToolUse" => {}
        _ => return None,
    }
    let tool = event["tool_name"].as_str()?;
    let input = &event["tool_input"];
    let path = input["file_path"].as_str().or_else(|| input["notebook_path"].as_str());
    let said = match tool {
        "Edit" | "Write" | "NotebookEdit" => match path.map(part_of_game) {
            Some(part) => format!("Changing {part}"),
            None => "Changing a file".into(),
        },
        "Read" => match path.map(part_of_game) {
            Some(part) => format!("Reading {part}"),
            None => "Reading a file".into(),
        },
        "Grep" | "Glob" => "Searching the project".into(),
        // The agent describes each command for the person as it runs it.
        "Bash" => match input["description"].as_str().map(str::trim).filter(|d| !d.is_empty()) {
            Some(d) => d.to_string(),
            None => "Running a command".into(),
        },
        "Agent" | "Task" => match input["description"].as_str().map(str::trim).filter(|d| !d.is_empty()) {
            Some(d) => format!("Handing off: {d}"),
            None => "Handing part of the work off".into(),
        },
        "WebSearch" | "WebFetch" => "Looking something up".into(),
        // Engine tools arrive as `mcp__<server>__<namespace>_<verb>`.
        t => engine_tool(t.rsplit("__").next().unwrap_or(t))?.to_string(),
    };
    Some(said)
}

/// Whether a `doing` line is news worth saying aloud. Changes to the game, commands and engine
/// work are; the agent reading and searching between them is shown but not spoken, or the
/// voice would never stop.
pub fn worth_saying(doing: &str) -> bool {
    !["Reading ", "Searching ", "Looking something up", "Running a command"]
        .iter()
        .any(|quiet| doing.starts_with(quiet))
}

/// What an engine tool does, for the person (`world_apply_ops`: "Changing the world").
fn engine_tool(name: &str) -> Option<&'static str> {
    let (namespace, verb) = name.split_once('_').unwrap_or((name, ""));
    Some(match (namespace, verb) {
        ("world", "apply_ops" | "undo" | "merge") => "Changing the world",
        ("world", _) => "Reading the world",
        ("view", "compare") => "Comparing the game with how it should look",
        ("view", _) => "Looking at the game",
        ("sim", _) | ("playtest", _) => "Playing the game to test it",
        ("code", _) => "Building the game's code",
        ("forge", "texture") => "Painting a texture",
        ("forge", "humanoid" | "rig") => "Making a character",
        ("forge", "generate" | "job_status") => "Generating an asset",
        ("forge", "preview" | "list" | "defs" | "portrait_check") => "Looking over the assets",
        ("forge", _) => "Making a model",
        ("physics", _) => "Checking the physics",
        ("history", _) => "Going through the history",
        ("assets", _) => "Checking an asset",
        _ => return None,
    })
}

/// The part of a game a file is, from where it sits in the project: `game/src/garden.rs` is
/// "the game's code: garden", `assets/sfx/chisel.wav` is "a sound: chisel".
fn part_of_game(path: &str) -> String {
    let p = Path::new(path);
    let name = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").replace(['_', '-'], " ");
    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let under = |dir: &str| path.contains(&format!("/{dir}/")) || path.starts_with(&format!("{dir}/"));
    let kind = match ext.as_str() {
        "rs" if under("tests") => "the game's tests",
        "rs" | "wgsl" => "the game's code",
        "wav" | "ogg" | "mp3" | "flac" => "a sound",
        "png" | "jpg" | "jpeg" | "webp" => "a picture",
        "glb" | "gltf" | "ply" => "a model",
        "ttf" | "otf" => "a font",
        "md" => "the notes",
        "json" if name == "world" => return "the world".into(),
        "json" if under("playtests") => "a playtest",
        "json" | "toml" => "the settings",
        _ => "a file",
    };
    // A crate's `lib`, `mod` and `main` are plumbing, not a part anyone would name.
    if name.is_empty() || (kind == "the game's code" && matches!(name.as_str(), "lib" | "mod" | "main")) {
        kind.into()
    } else {
        format!("{kind}: {name}")
    }
}

/// The world folder and address of each studio that is open (records of closed ones are cleared).
fn live_studios() -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(studios_dir()).into_iter().flatten().flatten() {
        let rec: Value =
            std::fs::read_to_string(e.path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
        let alive = rec["addr"].as_str().filter(|a| std::net::TcpStream::connect(a).is_ok());
        match alive {
            Some(a) => out.push((PathBuf::from(rec["root"].as_str().unwrap_or("")), a.to_string())),
            None => {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    out
}

/// Where a project's hooks go: `.claude/settings.local.json` in the folder Claude Code is opened
/// in, which is the repository holding the project, or the project folder when it isn't in one.
/// It is the local file because the command is this machine's path to `velay`.
pub fn settings_path(project: &Path) -> PathBuf {
    let top = project.ancestors().find(|d| d.join(".git").exists()).unwrap_or(project);
    top.join(".claude/settings.local.json")
}

/// Adds the hooks to the project's own Claude Code settings ([`settings_path`]), keeping what's
/// there; running it again changes nothing. `exe` is the `velay` to run.
///
/// They never go in the user's settings (`~/.claude/settings.json`): hooks there run in every
/// repository the person opens, and a project that has nothing to do with Velay would wait on
/// this one at every prompt.
pub fn install(exe: &Path, project: &Path) -> Result<PathBuf> {
    let path = settings_path(project);
    let mut settings: Value = match std::fs::read_to_string(&path) {
        Ok(t) => serde_json::from_str(&t).with_context(|| format!("{} isn't JSON; not touching it", path.display()))?,
        Err(_) => json!({}),
    };
    let command = format!("{} agent-hook", shell_quote(&exe.display().to_string()));
    for event in ["UserPromptSubmit", "PreToolUse", "Stop"] {
        let list = settings["hooks"][event].as_array().cloned().unwrap_or_default();
        let present = list.iter().any(|m| {
            m["hooks"]
                .as_array()
                .is_some_and(|h| h.iter().any(|x| x["command"].as_str().is_some_and(|c| c.ends_with("agent-hook"))))
        });
        if present {
            continue;
        }
        let mut list = list;
        list.push(json!({"hooks": [{"type": "command", "command": command, "timeout": 5}]}));
        settings["hooks"][event] = Value::Array(list);
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&path, serde_json::to_string_pretty(&settings)? + "\n")?;
    Ok(path)
}

/// Whether the user's own Claude Code settings still carry the hook (from an engine that
/// installed it there). It should be taken out by hand: those settings are the person's.
pub fn in_user_settings() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("HOME")?).join(".claude/settings.json");
    std::fs::read_to_string(&path).ok().filter(|t| t.contains("agent-hook")).map(|_| path)
}

fn shell_quote(s: &str) -> String {
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "/._-".contains(c)) {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_events_map_to_states() {
        assert_eq!(state_for("UserPromptSubmit"), Some("working"));
        assert_eq!(state_for("PreToolUse"), Some("working"));
        assert_eq!(state_for("Stop"), Some("idle"));
        assert_eq!(state_for("Notification"), None);
    }

    #[test]
    fn hooks_install_into_the_project_and_once() {
        let dir = std::env::temp_dir().join(format!("velay-hook-{}", std::process::id()));
        let project = dir.join("repo/project");
        std::fs::create_dir_all(&project).unwrap();
        // Without a repository the project folder holds the settings; inside one, the repository does.
        assert_eq!(settings_path(&project), project.join(".claude/settings.local.json"));
        std::fs::create_dir_all(dir.join("repo/.git")).unwrap();
        let path = dir.join("repo/.claude/settings.local.json");
        assert_eq!(settings_path(&project), path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, r#"{"permissions": {"allow": ["Bash(ls)"]}}"#).unwrap();
        assert_eq!(install(Path::new("/opt/velay"), &project).unwrap(), path);
        let first = std::fs::read_to_string(&path).unwrap();
        install(Path::new("/opt/velay"), &project).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first);
        let v: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(v["permissions"]["allow"][0], "Bash(ls)");
        for event in ["UserPromptSubmit", "PreToolUse", "Stop"] {
            assert_eq!(v["hooks"][event][0]["hooks"][0]["command"], "/opt/velay agent-hook");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_tool_about_to_run_says_what_part_of_the_game_it_touches() {
        let pre =
            |tool: &str, input: Value| json!({"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": input});
        let doing = |v: Value| doing_for(&v).unwrap();
        assert_eq!(
            doing(pre("Edit", json!({"file_path": "/p/game/src/garden.rs"}))),
            "Changing the game's code: garden"
        );
        assert_eq!(doing(pre("Edit", json!({"file_path": "/p/game/src/lib.rs"}))), "Changing the game's code");
        assert_eq!(
            doing(pre("Write", json!({"file_path": "/p/assets/sfx/chisel_ring.wav"}))),
            "Changing a sound: chisel ring"
        );
        assert_eq!(doing(pre("Read", json!({"file_path": "/p/world.json"}))), "Reading the world");
        assert_eq!(
            doing(pre("Bash", json!({"command": "cargo test", "description": "Run the puzzle solver's tests"}))),
            "Run the puzzle solver's tests"
        );
        assert_eq!(doing(pre("mcp__velay__world_apply_ops", json!({}))), "Changing the world");
        assert_eq!(doing(pre("mcp__velay__view_capture", json!({}))), "Looking at the game");
        assert_eq!(doing(pre("mcp__velay__forge_model", json!({}))), "Making a model");
        // A tool that isn't the engine's and isn't known says nothing: the last line stays.
        assert_eq!(doing_for(&pre("mcp__other__thing", json!({}))), None);
        assert_eq!(doing_for(&json!({"hook_event_name": "Stop"})), None);
        assert_eq!(doing(json!({"hook_event_name": "UserPromptSubmit"})), "Reading what you asked for");
        // Changes are said aloud; reading and searching are only shown.
        assert!(worth_saying("Changing the game's code: garden"));
        assert!(worth_saying("Run the puzzle solver's tests"));
        assert!(!worth_saying("Reading the game's code: garden"));
        assert!(!worth_saying("Searching the project"));
    }
}
