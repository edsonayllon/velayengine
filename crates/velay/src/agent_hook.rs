//! `velay agent-hook`: tells open studios that an agent working outside them is busy, so the
//! person's sphere shows it thinking for a whole turn, not only while its engine calls come in.
//!
//! Claude Code runs it from its hooks (`velay agent-hook --install` adds them): a prompt sent
//! (`UserPromptSubmit`) or a tool about to run (`PreToolUse`) is `working`; the turn ending
//! (`Stop`) is `idle`. Claude Code passes the event as JSON on stdin; `velay agent-hook working`
//! and `velay agent-hook idle` work from anything else.
//!
//! The protocol is one engine call, `ui.agent {state}`, to every studio that's open: each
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
    let event = match arg {
        Some(a) => a.to_string(),
        None => {
            let text = std::io::read_to_string(std::io::stdin()).unwrap_or_default();
            let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
            v["hook_event_name"].as_str().unwrap_or("").to_string()
        }
    };
    let Some(state) = state_for(&event) else { return Ok(()) };
    for addr in live_studios() {
        // Each studio gets a moment; one that doesn't answer is skipped.
        if let Ok(mut c) = velay_server::Client::connect(&addr) {
            let _ = c.call("ui.agent", json!({"state": state}));
        }
    }
    Ok(())
}

/// The addresses of studios that are open (records of closed ones are cleared).
fn live_studios() -> Vec<String> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(studios_dir()).into_iter().flatten().flatten() {
        let rec: Value = std::fs::read_to_string(e.path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
        let alive = rec["addr"].as_str().filter(|a| std::net::TcpStream::connect(a).is_ok());
        match alive {
            Some(a) => out.push(a.to_string()),
            None => {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    out
}

/// Adds the hooks to Claude Code's user settings (`~/.claude/settings.json`), keeping what's
/// there; running it again changes nothing. `exe` is the `velay` to run.
pub fn install(exe: &Path) -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("no HOME")?;
    let path = PathBuf::from(home).join(".claude/settings.json");
    let mut settings: Value = match std::fs::read_to_string(&path) {
        Ok(t) => serde_json::from_str(&t).with_context(|| format!("{} isn't JSON; not touching it", path.display()))?,
        Err(_) => json!({}),
    };
    let command = format!("{} agent-hook", shell_quote(&exe.display().to_string()));
    for event in ["UserPromptSubmit", "PreToolUse", "Stop"] {
        let list = settings["hooks"][event].as_array().cloned().unwrap_or_default();
        let present = list.iter().any(|m| {
            m["hooks"].as_array().is_some_and(|h| h.iter().any(|x| x["command"].as_str().is_some_and(|c| c.ends_with("agent-hook"))))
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

fn shell_quote(s: &str) -> String {
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "/._-".contains(c)) { s.to_string() } else { format!("'{}'", s.replace('\'', "'\\''")) }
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
}
