//! Steps: the person-facing history of a world.
//!
//! A [`LogEntry`] is one op. A [`Step`] groups the ops one request caused ("make the tower
//! taller", or work the agent did on its own) under one line of summary, with the world hash
//! right after it, the code it ran with and what it cost. Steps are what a history panel lists
//! and what `history.goto` and `world.bisect` move between.
//!
//! Moving between steps is real, not a picture: every log entry stores its inverse, so the world
//! at any earlier log head is the current world with the inverses of every later entry applied
//! newest first ([`seek`]). Going forward again applies the resolved ops ([`seek`] does both).

use crate::entity::EntityId;
use crate::oplog::LogEntry;
use crate::ops::{Op, OpError};
use crate::world::World;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One step: the ops a single request produced, and how the world looked after them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Step {
    /// 1, 2, 3, … per log.
    pub id: u64,
    /// The first and last op sequence numbers in the step; `None` when the step has no ops (a
    /// code-only change, say).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last: Option<u64>,
    /// The log head right after the step: the world it describes is every op with `seq < head`.
    pub head: u64,
    /// What caused it: the person's words, or "on its own".
    pub request: String,
    /// One line saying what changed.
    pub summary: String,
    pub author: String,
    /// `World::hash()` right after the step. Going back to the step reproduces it.
    pub hash: String,
    /// A capture of the world after the step (an image hash or file name), if one was taken.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capture_hash: Option<String>,
    /// The game code the world ran with, so a rewind can't silently pair a world with other code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<CodeSnapshot>,
    /// What the step cost (credits path), free text such as "12 credits".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<String>,
    /// When it was recorded, stamped by the server (outside the simulation).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub at: String,
}

/// Which game code a step ran with.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CodeSnapshot {
    /// `git rev-parse HEAD` of the project, when it is a git repository.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub git: Option<String>,
    /// The game crate had uncommitted changes, so `git` alone doesn't pin the code.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub dirty: bool,
    /// The hot-reload build number, when reloaded code is running.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build: Option<u64>,
}

impl CodeSnapshot {
    /// Whether nothing is known about the code.
    pub fn is_empty(&self) -> bool {
        self.git.is_none() && self.build.is_none() && !self.dirty
    }
}

/// Moves `world` from log head `from` to log head `to` (the world after every op with
/// `seq < head`). Backward applies the inverses of the entries in `[to, from)`, newest first;
/// forward applies the resolved ops in `[from, to)`. `entries` must be sorted by `seq` and hold
/// every seq in the range, or nothing changes and an error names the gap.
///
/// The ops are applied as they were recorded, without approval checks: this rebuilds a past
/// world, it doesn't change the history.
pub fn seek(world: &mut World, entries: &[LogEntry], from: u64, to: u64) -> Result<(), SeekError> {
    let (lo, hi) = if to <= from { (to, from) } else { (from, to) };
    let start = entries.partition_point(|e| e.seq < lo);
    let end = entries.partition_point(|e| e.seq < hi);
    let range = &entries[start..end];
    if range.len() as u64 != hi - lo || range.first().is_some_and(|e| e.seq != lo) {
        return Err(SeekError::Missing { from: lo, to: hi, have: range.len() });
    }
    if to < from {
        for e in range.iter().rev() {
            for inv in &e.inverse {
                inv.apply(world).map_err(|source| SeekError::Apply { seq: e.seq, source })?;
            }
        }
    } else {
        for e in range {
            e.op.apply(world).map_err(|source| SeekError::Apply { seq: e.seq, source })?;
        }
    }
    Ok(())
}

/// Why [`seek`] couldn't rebuild a world.
#[derive(Debug, thiserror::Error)]
pub enum SeekError {
    #[error(
        "ops {from}..{to} are not all in the log (found {have} of {}); history before the log on disk can't be rebuilt",
        to - from
    )]
    Missing { from: u64, to: u64, have: usize },
    #[error("replaying op {seq} failed")]
    Apply {
        seq: u64,
        #[source]
        source: OpError,
    },
}

/// The ops that turn `from` into `to`, entity by entity: despawns, then name clears, spawns,
/// component sets and removals, and the final names (that order keeps unique names valid at
/// every op). Applying them to `from` gives a world with `to`'s hash.
pub fn diff_ops(from: &World, to: &World) -> Vec<Op> {
    let mut despawns = Vec::new();
    let mut clears = Vec::new();
    let mut spawns = Vec::new();
    let mut changes = Vec::new();
    let mut names = Vec::new();
    for e in from.entities() {
        if !to.contains(e) {
            despawns.push(Op::Despawn { entity: e.into() });
        }
    }
    for e in to.entities() {
        let want_name = to.name(e).map(String::from);
        if !from.contains(e) {
            spawns.push(Op::Spawn { id: Some(e), name: want_name, components: to.components_json(e) });
            continue;
        }
        if from.name(e) != want_name.as_deref() {
            if from.name(e).is_some() {
                clears.push(Op::Rename { entity: e.into(), name: None });
            }
            if want_name.is_some() {
                names.push(Op::Rename { entity: e.into(), name: want_name });
            }
        }
        changes.extend(component_diff(e, &from.components_json(e), &to.components_json(e)));
    }
    let mut ops = despawns;
    ops.extend(clears);
    ops.extend(spawns);
    ops.extend(changes);
    ops.extend(names);
    ops
}

fn component_diff(
    e: EntityId,
    from: &BTreeMap<String, serde_json::Value>,
    to: &BTreeMap<String, serde_json::Value>,
) -> Vec<Op> {
    let mut ops = Vec::new();
    for (c, v) in to {
        if from.get(c) != Some(v) {
            ops.push(Op::Set { entity: e.into(), component: c.clone(), value: v.clone() });
        }
    }
    for c in from.keys() {
        if !to.contains_key(c) {
            ops.push(Op::Remove { entity: e.into(), component: c.clone() });
        }
    }
    ops
}
