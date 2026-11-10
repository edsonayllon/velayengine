//! The op log, branches and merging.
//!
//! Following the agent-scale source control lessons: commits are as cheap as the change, there
//! is no global lock, and merges never block. A merge applies every op that doesn't collide with
//! work that landed on the trunk since the fork, and reports the collisions for an agent to
//! resolve afterwards.

use crate::approve::{Override, apply_guarded};
use crate::entity::{EntityId, EntityRef};
use crate::history::Step;
use crate::ops::{Op, OpError, OpOutcome};
use crate::world::World;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One committed op: its sequence number, who made it, the op with names resolved to ids, and
/// the ops that undo it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LogEntry {
    pub seq: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub author: String,
    pub op: Op,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inverse: Vec<Op>,
    /// Set when this op broke approved values under an override: the reason and what it broke.
    #[serde(default, rename = "override", skip_serializing_if = "Option::is_none")]
    pub overrode: Option<Override>,
}

/// A world plus the history of ops that changed it, and the steps (requests) grouping them.
#[derive(Clone)]
pub struct OpLog {
    pub world: World,
    pub entries: Vec<LogEntry>,
    /// Steps over ranges of this log, oldest first (see [`crate::history`]).
    pub steps: Vec<Step>,
    next_seq: u64,
}

impl OpLog {
    pub fn new(world: World) -> Self {
        OpLog { world, entries: Vec::new(), steps: Vec::new(), next_seq: 1 }
    }

    /// Continues a log whose earlier entries live elsewhere (on disk), numbering from `next_seq`.
    pub fn resume(world: World, next_seq: u64) -> Self {
        OpLog { world, entries: Vec::new(), steps: Vec::new(), next_seq: next_seq.max(1) }
    }

    /// The sequence number the next committed op will get.
    pub fn head(&self) -> u64 {
        self.next_seq
    }

    /// Applies ops atomically and appends them to the log. A batch that would break an approved
    /// value is refused whole ([`OpError::Locked`]); [`OpLog::commit_with`] can override.
    pub fn commit(&mut self, author: &str, ops: &[Op]) -> Result<Vec<OpOutcome>, OpError> {
        self.commit_with(author, ops, None)
    }

    /// [`OpLog::commit`], optionally overriding approved values. With `override_reason`, the
    /// batch lands even if it breaks locks, and every op that broke one records the reason and
    /// the locks in its log entry (`override` in `world.log`).
    pub fn commit_with(
        &mut self,
        author: &str,
        ops: &[Op],
        override_reason: Option<&str>,
    ) -> Result<Vec<OpOutcome>, OpError> {
        let done = apply_guarded(&mut self.world, ops, override_reason.is_some())?;
        let mut outcomes = Vec::with_capacity(done.len());
        for (o, broke) in done {
            let overrode = (!broke.is_empty()).then(|| Override {
                reason: override_reason.unwrap_or_default().to_string(),
                broke: broke.iter().map(ToString::to_string).collect(),
            });
            self.entries.push(LogEntry {
                seq: self.next_seq,
                author: author.to_string(),
                op: o.resolved.clone(),
                inverse: o.inverse.clone(),
                overrode,
            });
            self.next_seq += 1;
            outcomes.push(o);
        }
        Ok(outcomes)
    }

    /// Entries with `seq >= since`.
    pub fn since(&self, since: u64) -> &[LogEntry] {
        let start = self.entries.partition_point(|e| e.seq < since);
        &self.entries[start..]
    }

    /// Undoes the last `n` ops by committing their inverses (so undo is itself in the history).
    pub fn undo(&mut self, author: &str, n: usize) -> Result<usize, OpError> {
        self.undo_with(author, n, None)
    }

    /// [`OpLog::undo`], optionally overriding approved values (undo can't silently break a lock
    /// either).
    pub fn undo_with(&mut self, author: &str, n: usize, override_reason: Option<&str>) -> Result<usize, OpError> {
        let inverses: Vec<Op> = self.entries.iter().rev().take(n).flat_map(|e| e.inverse.clone()).collect();
        let count = n.min(self.entries.len());
        self.commit_with(author, &inverses, override_reason)?;
        Ok(count)
    }

    pub fn fork(&self, name: &str) -> Branch {
        Branch { name: name.to_string(), base: self.next_seq, log: OpLog::new(self.world.clone()) }
    }

    /// Merges a branch into this log. Ops that touch something the trunk also changed since the
    /// fork are skipped and returned as conflicts; everything else lands. Ops that would break an
    /// approved value on this log are conflicts too, never silent overwrites.
    pub fn merge(&mut self, branch: &Branch, author: &str) -> MergeReport {
        self.merge_with(branch, author, None)
    }

    /// [`OpLog::merge`], optionally overriding approved values for the branch's ops.
    pub fn merge_with(&mut self, branch: &Branch, author: &str, override_reason: Option<&str>) -> MergeReport {
        let mut theirs: FxHashSet<(EntityId, Option<String>)> = FxHashSet::default();
        let mut their_whole: FxHashSet<EntityId> = FxHashSet::default();
        for e in self.since(branch.base) {
            for (id, c) in e.op.touches() {
                if c.is_none() {
                    their_whole.insert(id);
                }
                theirs.insert((id, c));
            }
        }
        let their_entities: FxHashSet<EntityId> = theirs.iter().map(|(e, _)| *e).collect();

        let mut remap: FxHashMap<EntityId, EntityId> = FxHashMap::default();
        let mut report = MergeReport::default();
        for entry in &branch.log.entries {
            let mut op = remap_op(&entry.op, &remap);
            // A spawn whose id the trunk already used gets a fresh id; later ops follow it.
            if let Op::Spawn { id: Some(id), .. } = &mut op
                && self.world.contains(*id)
            {
                let fresh = self.world.next_id();
                remap.insert(*id, fresh);
                *id = fresh;
            }
            let collides = op.touches().iter().any(|(e, c)| {
                their_whole.contains(e)
                    || match c {
                        None => their_entities.contains(e),
                        Some(_) => theirs.contains(&(*e, c.clone())),
                    }
            });
            if collides {
                report.conflicts.push(MergeConflict {
                    op: op.clone(),
                    reason: "the trunk changed the same entity/component after this branch forked".into(),
                });
                continue;
            }
            match self.commit_with(author, std::slice::from_ref(&op), override_reason) {
                Ok(_) => report.applied += 1,
                Err(err) => report.conflicts.push(MergeConflict { op, reason: err.root().to_string() }),
            }
        }
        report
    }
}

/// A fork of a world that an agent edits in isolation.
#[derive(Clone)]
pub struct Branch {
    pub name: String,
    /// The trunk's head when this branch forked.
    pub base: u64,
    pub log: OpLog,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MergeReport {
    pub applied: usize,
    pub conflicts: Vec<MergeConflict>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MergeConflict {
    pub op: Op,
    pub reason: String,
}

fn remap_op(op: &Op, remap: &FxHashMap<EntityId, EntityId>) -> Op {
    if remap.is_empty() {
        return op.clone();
    }
    let r = |e: &EntityRef| match e {
        EntityRef::Id(id) => EntityRef::Id(*remap.get(id).unwrap_or(id)),
        other => other.clone(),
    };
    let fix_value = |c: &str, v: &Value| {
        let mut v = v.clone();
        if c == "Parent"
            && let Some(id) = v.get("entity").and_then(Value::as_u64)
            && let Some(new) = remap.get(&EntityId(id))
        {
            v["entity"] = Value::from(new.0);
        }
        v
    };
    match op {
        Op::Spawn { id, name, components } => Op::Spawn {
            id: id.map(|i| *remap.get(&i).unwrap_or(&i)),
            name: name.clone(),
            components: components.iter().map(|(c, v)| (c.clone(), fix_value(c, v))).collect(),
        },
        Op::Despawn { entity } => Op::Despawn { entity: r(entity) },
        Op::Set { entity, component, value } => {
            Op::Set { entity: r(entity), component: component.clone(), value: fix_value(component, value) }
        }
        Op::Patch { entity, component, value } => {
            Op::Patch { entity: r(entity), component: component.clone(), value: fix_value(component, value) }
        }
        Op::Remove { entity, component } => Op::Remove { entity: r(entity), component: component.clone() },
        Op::Rename { entity, name } => Op::Rename { entity: r(entity), name: name.clone() },
    }
}
