//! A Velay project on disk.
//!
//! ```text
//! my_game/
//!   velay.json        project settings
//!   world.json        the trunk world, rewritten shortly after commits (debounced)
//!   assets/           meshes, textures, audio (project paths in components point here)
//!   game/             optional Rust game crate, hot-reloaded by `code.build` / `code.reload`
//!   tests/golden/     golden images for `view.compare`
//!   .velay/ops.jsonl  the full op history, appended on every commit
//!   .velay/steps.jsonl  steps (requests) over ranges of the op history, appended by history.step
//!   .velay/server.json  address of the running dev server
//! ```
//!
//! `world.json` records the op sequence number it is current up to (`head`). On load, ops in
//! `ops.jsonl` from `head` on are replayed, so a crash between a commit and the next world write
//! loses nothing.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use velay_core::oplog::LogEntry;
use velay_core::{OpLog, Step, World, WorldSnapshot};

/// `velay.json`: project settings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectConfig {
    pub name: String,
    #[serde(default = "default_hz")]
    pub tick_hz: f32,
    /// Folder of the Rust game crate, relative to the project root (default `game`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_crate: Option<String>,
}

fn default_hz() -> f32 {
    60.0
}

/// A project folder and its settings.
#[derive(Clone, Debug)]
pub struct Project {
    pub root: PathBuf,
    pub config: ProjectConfig,
}

/// Where the project's running dev server listens (`.velay/server.json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ServerInfo {
    pub addr: String,
    pub pid: u32,
}

impl Project {
    /// Creates a new project folder with an empty world.
    pub fn create(root: &Path, name: &str) -> Result<Project> {
        fs::create_dir_all(root.join("assets"))?;
        fs::create_dir_all(root.join(".velay"))?;
        let config = ProjectConfig { name: name.to_string(), tick_hz: 60.0, game_crate: None };
        fs::write(root.join("velay.json"), serde_json::to_string_pretty(&config)?)?;
        let p = Project { root: root.to_path_buf(), config };
        p.write_world_at(&World::new().snapshot(), 1)?;
        fs::write(root.join(".gitignore"), ".velay/server.json\n.velay/server.log\n.velay/hot/\n")?;
        Ok(p)
    }

    /// Opens an existing project folder.
    pub fn open(root: &Path) -> Result<Project> {
        let cfg = fs::read_to_string(root.join("velay.json"))
            .with_context(|| format!("{} is not a Velay project (no velay.json)", root.display()))?;
        fs::create_dir_all(root.join(".velay"))?;
        Ok(Project { root: root.to_path_buf(), config: serde_json::from_str(&cfg)? })
    }

    /// Finds the project containing `start` by walking up to a folder with `velay.json`.
    pub fn find(start: &Path) -> Option<PathBuf> {
        let mut d = Some(start);
        while let Some(dir) = d {
            if dir.join("velay.json").exists() {
                return Some(dir.to_path_buf());
            }
            d = dir.parent();
        }
        None
    }

    /// `world.json`, the saved trunk world.
    pub fn world_path(&self) -> PathBuf {
        self.root.join("world.json")
    }

    /// `.velay/ops.jsonl`, the op history.
    pub fn ops_path(&self) -> PathBuf {
        self.root.join(".velay/ops.jsonl")
    }

    /// `.velay/server.json`, the running server's address.
    pub fn server_info_path(&self) -> PathBuf {
        self.root.join(".velay/server.json")
    }

    /// The game crate folder (`velay.json` `game_crate`, default `game/`).
    pub fn game_crate_dir(&self) -> PathBuf {
        self.root.join(self.config.game_crate.as_deref().unwrap_or("game"))
    }

    /// Loads the trunk: the saved world, plus any ops committed after it was written, and the
    /// op sequence number to continue from.
    pub fn load(&self, mut world: World) -> Result<OpLog> {
        let mut head: Option<u64> = None;
        if let Ok(text) = fs::read_to_string(self.world_path()) {
            let mut v: serde_json::Value = serde_json::from_str(&text).context("world.json is not valid JSON")?;
            if let Some(obj) = v.as_object_mut() {
                head = obj.remove("head").and_then(|h| h.as_u64());
            }
            let snap: WorldSnapshot = serde_json::from_value(v).context("world.json is not a valid world")?;
            world.load_snapshot(&snap)?;
        }
        let mut next_seq = head.unwrap_or(1);
        if let Ok(text) = fs::read_to_string(self.ops_path()) {
            for line in text.lines() {
                let Ok(entry) = serde_json::from_str::<LogEntry>(line) else { continue };
                // Without a recorded head (older projects), world.json is assumed current.
                if let Some(h) = head
                    && entry.seq >= h
                    && let Err(e) = entry.op.apply(&mut world)
                {
                    log::warn!("replaying op {} from ops.jsonl failed: {e}", entry.seq);
                }
                next_seq = next_seq.max(entry.seq + 1);
            }
        }
        let mut log = OpLog::resume(world, next_seq);
        log.steps = self.load_steps();
        Ok(log)
    }

    /// `.velay/steps.jsonl`, the trunk's steps (one JSON object per line, appended by
    /// `history.step`). Projects without it simply have no steps yet.
    pub fn steps_path(&self) -> PathBuf {
        self.root.join(".velay/steps.jsonl")
    }

    /// The trunk's recorded steps, oldest first (unreadable lines are skipped with a warning).
    pub fn load_steps(&self) -> Vec<Step> {
        let Ok(text) = fs::read_to_string(self.steps_path()) else { return Vec::new() };
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| match serde_json::from_str::<Step>(l) {
                Ok(s) => Some(s),
                Err(e) => {
                    log::warn!("skipping a step in steps.jsonl: {e}");
                    None
                }
            })
            .collect()
    }

    /// Appends one step to `.velay/steps.jsonl`.
    pub fn append_step(&self, step: &Step) -> Result<()> {
        let mut f = fs::OpenOptions::new().create(true).append(true).open(self.steps_path())?;
        writeln!(f, "{}", serde_json::to_string(step)?)?;
        Ok(())
    }

    /// Every op entry in `.velay/ops.jsonl` with `from <= seq < to`, sorted by seq. Rewinding to
    /// a step older than the server's in-memory log reads its inverses from here.
    pub fn read_ops(&self, from: u64, to: u64) -> Result<Vec<LogEntry>> {
        let text = match fs::read_to_string(self.ops_path()) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e).with_context(|| format!("could not read {}", self.ops_path().display())),
        };
        let mut out: Vec<LogEntry> = text
            .lines()
            .filter_map(|l| serde_json::from_str::<LogEntry>(l).ok())
            .filter(|e| e.seq >= from && e.seq < to)
            .collect();
        out.sort_by_key(|e| e.seq);
        out.dedup_by_key(|e| e.seq);
        Ok(out)
    }

    /// Writes `world.json` (atomically, through a temp file).
    pub fn write_world(&self, snap: &WorldSnapshot) -> Result<()> {
        self.write_world_text(serde_json::to_string_pretty(snap)?)
    }

    /// Writes `world.json`, recording that it holds every op with a sequence number below `head`.
    pub fn write_world_at(&self, snap: &WorldSnapshot, head: u64) -> Result<()> {
        let mut v = serde_json::to_value(snap)?;
        if let Some(obj) = v.as_object_mut() {
            obj.insert("head".into(), head.into());
        }
        self.write_world_text(serde_json::to_string_pretty(&v)?)
    }

    fn write_world_text(&self, text: String) -> Result<()> {
        // Unique per write: the background writer and an explicit flush may write at once.
        static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = self.root.join(format!(".velay/world.json.{}.{n}.tmp", std::process::id()));
        fs::write(&tmp, text)?;
        fs::rename(tmp, self.world_path())?;
        Ok(())
    }

    /// Appends log entries to `.velay/ops.jsonl`. (The server keeps its own handle open; this
    /// is for tools.)
    pub fn append_ops(&self, entries: &[LogEntry]) -> Result<()> {
        let mut f = fs::OpenOptions::new().create(true).append(true).open(self.ops_path())?;
        for e in entries {
            writeln!(f, "{}", serde_json::to_string(e)?)?;
        }
        Ok(())
    }

    /// The running server's address, if one has registered.
    pub fn read_server_info(&self) -> Option<ServerInfo> {
        serde_json::from_str(&fs::read_to_string(self.server_info_path()).ok()?).ok()
    }

    /// Registers the running server's address.
    pub fn write_server_info(&self, info: &ServerInfo) -> Result<()> {
        fs::write(self.server_info_path(), serde_json::to_string(info)?)?;
        Ok(())
    }
}
