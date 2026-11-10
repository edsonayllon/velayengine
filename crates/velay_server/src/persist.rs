//! Keeps the project on disk in step with the trunk without slowing commits down.
//!
//! Every commit appends its entries to `.velay/ops.jsonl` through a handle that stays open (a
//! single write per commit). Rewriting `world.json` costs as much as the whole world, so a
//! background thread does it at most a few times a second, off the trunk lock: it clones the
//! world under a brief read lock and serializes the clone.

use crate::project::Project;
use anyhow::{Context, Result};
use std::fs::File;
use std::io::Write;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use velay_core::OpLog;
use velay_core::oplog::LogEntry;

/// The smallest gap between two `world.json` writes.
const WORLD_WRITE_INTERVAL: Duration = Duration::from_millis(300);

#[derive(Default)]
struct FlushState {
    dirty: bool,
    stop: bool,
}

type Signal = Arc<(Mutex<FlushState>, Condvar)>;

/// Appends ops and schedules world writes for one project.
pub(crate) struct Persister {
    project: Project,
    ops: Mutex<File>,
    signal: Signal,
    trunk: Arc<RwLock<OpLog>>,
    thread: Option<JoinHandle<()>>,
}

impl Persister {
    /// Opens the op log for appending and starts the world writer thread.
    pub fn start(project: Project, trunk: Arc<RwLock<OpLog>>) -> Result<Persister> {
        let ops = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(project.ops_path())
            .with_context(|| format!("could not open {}", project.ops_path().display()))?;
        let signal: Signal = Arc::default();
        let thread = {
            let (project, signal, trunk) = (project.clone(), signal.clone(), trunk.clone());
            std::thread::Builder::new()
                .name("velay-persist".into())
                .spawn(move || writer_loop(project, signal, trunk))?
        };
        Ok(Persister { project, ops: Mutex::new(ops), signal, trunk, thread: Some(thread) })
    }

    /// Appends committed entries to `ops.jsonl` and marks `world.json` stale. Call it while still
    /// holding the trunk write lock, so the file's order matches sequence numbers.
    pub fn append(&self, entries: &[LogEntry]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut buf = String::new();
        for e in entries {
            buf.push_str(&serde_json::to_string(e)?);
            buf.push('\n');
        }
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).write_all(buf.as_bytes())?;
        self.mark_dirty();
        Ok(())
    }

    /// Asks the writer thread to rewrite `world.json` soon (for changes that don't add ops,
    /// such as a game-code reload migrating the trunk).
    pub fn mark_dirty(&self) {
        let (m, cv) = &*self.signal;
        m.lock().unwrap_or_else(|e| e.into_inner()).dirty = true;
        cv.notify_one();
    }

    /// Writes `world.json` now.
    pub fn flush(&self) -> Result<()> {
        write_world(&self.project, &self.trunk)
    }
}

impl Drop for Persister {
    fn drop(&mut self) {
        {
            let (m, cv) = &*self.signal;
            m.lock().unwrap_or_else(|e| e.into_inner()).stop = true;
            cv.notify_one();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn write_world(project: &Project, trunk: &RwLock<OpLog>) -> Result<()> {
    let (world, head) = {
        let t = trunk.read().unwrap_or_else(|e| e.into_inner());
        (t.world.clone(), t.head())
    };
    project.write_world_at(&world.snapshot(), head)
}

fn writer_loop(project: Project, signal: Signal, trunk: Arc<RwLock<OpLog>>) {
    let (m, cv) = &*signal;
    let mut last = Instant::now() - WORLD_WRITE_INTERVAL;
    loop {
        let stop = {
            let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
            while !s.dirty && !s.stop {
                s = cv.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            s.stop
        };
        if !stop {
            // Debounce: let a burst of commits finish before paying for a full write.
            let wait = WORLD_WRITE_INTERVAL.saturating_sub(last.elapsed());
            if !wait.is_zero() {
                let s = m.lock().unwrap_or_else(|e| e.into_inner());
                let _ = cv.wait_timeout_while(s, wait, |s| !s.stop);
            }
        }
        let (dirty, stop) = {
            let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
            let d = s.dirty;
            s.dirty = false;
            (d, s.stop)
        };
        if dirty {
            if let Err(e) = write_world(&project, &trunk) {
                log::warn!("could not write world.json: {e:#}");
            }
            last = Instant::now();
        }
        if stop {
            return;
        }
    }
}
