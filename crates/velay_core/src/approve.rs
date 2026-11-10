//! Approved values: values a person confirmed (on the device, by eye, by ear) that later work
//! must not silently undo.
//!
//! An entity's [`Approved`] component lists locks. Each names a component and a JSON pointer
//! inside it (`""` is the whole component; component `"@name"` locks the entity's name), and who
//! approved it, when, on what evidence and why. Locks are enforced where ops are committed
//! ([`crate::OpLog::commit`]), not by agents remembering them:
//!
//! - an op that changes a locked value (set, patch or remove of that component, or rename for a
//!   `"@name"` lock) is refused, and so is despawning the entity;
//! - removing or editing an existing lock (including removing the `Approved` component) is
//!   refused too, otherwise locks would be trivially bypassed. Adding new locks is always allowed:
//!   locking more can't undo anyone's approval;
//! - a batch committed with an override (a non-empty reason) goes through, and each op that broke
//!   a lock records the reason and the locks it broke in its log entry ([`Override`]).
//!
//! The check compares each locked value just before and just after the op, so an op that touches
//! a locked component but leaves the locked value as it was (patching another field, setting the
//! same number) is fine.

use crate::component::Component;
use crate::entity::{EntityId, EntityRef};
use crate::ops::{Op, OpError, OpOutcome};
use crate::world::World;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

/// Locked values on this entity. See the module docs for what a lock prevents.
///
/// ```json
/// {"Approved": {"locks": [{"component": "Beam", "path": "/gain", "by": "owner",
///   "at": "2026-11-08T14:02:00Z", "evidence": "owner confirmed on Quest 3",
///   "reason": "1.76 is as loud as it gets without clipping on the headset"}]}}
/// ```
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Approved {
    pub locks: Vec<ApprovedLock>,
}

impl Component for Approved {
    const NAME: &'static str = "Approved";
}

/// One locked value.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ApprovedLock {
    /// The component holding the value, or `"@name"` for the entity's name.
    pub component: String,
    /// JSON pointer inside the component (`/gain`, `/translation/1`); `""` locks all of it.
    pub path: String,
    /// Who approved it (the server fills in the op's author when left empty).
    pub by: String,
    /// When, as given by the caller (the server stamps its clock when left empty). Worlds never
    /// read the wall clock themselves.
    pub at: String,
    /// What the approval rests on: a capture hash, "owner confirmed on Quest 3", a playtest name.
    pub evidence: String,
    /// Why this value: what the next agent needs to know before touching it. Required.
    pub reason: String,
}

/// What an override recorded on a log entry: the reason given and the locks the op broke.
/// The entry's `author` is who overrode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Override {
    pub reason: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub broke: Vec<String>,
}

/// An op that would break a lock.
#[derive(Clone, Debug)]
pub struct LockViolation {
    pub entity: EntityId,
    pub entity_name: Option<String>,
    pub lock: ApprovedLock,
    /// What the op would do to the value, e.g. "would change it from 1.76 to 2.0".
    pub change: String,
}

impl fmt::Display for LockViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let l = &self.lock;
        match &self.entity_name {
            Some(n) => write!(f, "entity {n:?} (id {})", self.entity)?,
            None => write!(f, "entity {}", self.entity)?,
        }
        let path = if l.path.is_empty() { "(the whole component)" } else { &l.path };
        write!(f, ": {} {path} was approved by {}", l.component, or_unknown(&l.by))?;
        write!(f, " at {}", or_unknown(&l.at))?;
        write!(f, " because {:?}", l.reason)?;
        if !l.evidence.is_empty() {
            write!(f, " (evidence: {})", l.evidence)?;
        }
        write!(f, "; this op {}", self.change)
    }
}

fn or_unknown(s: &str) -> &str {
    if s.is_empty() { "(unknown)" } else { s }
}

/// The error text for a refused batch: every violation, then how to override.
pub fn describe_violations(v: &[LockViolation]) -> String {
    let list: Vec<String> = v.iter().map(ToString::to_string).collect();
    format!(
        "{}. Approved values change only with an override: pass override: {{reason: \"why it must change\"}} \
         (world_apply_ops, world_merge, world_undo and history_goto take it; the reason is recorded in world_log), \
         or ask whoever approved it first",
        list.join("; ")
    )
}

/// The entity an op changes, if it already exists (spawns create new entities, which carry no
/// locks yet).
fn target(world: &World, op: &Op) -> Option<EntityId> {
    let r: &EntityRef = match op {
        Op::Spawn { .. } => return None,
        Op::Despawn { entity }
        | Op::Set { entity, .. }
        | Op::Patch { entity, .. }
        | Op::Remove { entity, .. }
        | Op::Rename { entity, .. } => entity,
    };
    world.resolve(r).ok()
}

/// The value a lock guards, as it is now (`None` when absent).
pub fn locked_value(world: &World, e: EntityId, lock: &ApprovedLock) -> Option<Value> {
    if !world.contains(e) {
        return None;
    }
    if lock.component == "@name" {
        return world.name(e).map(Value::from);
    }
    let c = world.get_json(e, &lock.component)?;
    if lock.path.is_empty() { Some(c) } else { c.pointer(&lock.path).cloned() }
}

/// The locks on an entity and the values they guard right now.
fn guarded(world: &World, e: EntityId) -> Option<(Vec<ApprovedLock>, Vec<Option<Value>>)> {
    let a = world.get::<Approved>(e)?;
    if a.locks.is_empty() {
        return None;
    }
    let values = a.locks.iter().map(|l| locked_value(world, e, l)).collect();
    Some((a.locks, values))
}

fn short(v: &Option<Value>) -> String {
    match v {
        None => "(absent)".into(),
        Some(v) => {
            let s = v.to_string();
            if s.chars().count() > 80 { format!("{}…", s.chars().take(80).collect::<String>()) } else { s }
        }
    }
}

/// The locks an applied op broke, comparing the guarded values from before it with the world now.
fn broken(world: &World, e: EntityId, locks: &[ApprovedLock], before: &[Option<Value>]) -> Vec<LockViolation> {
    let entity_name = world.name(e).map(String::from);
    let violation = |lock: &ApprovedLock, change: String| LockViolation {
        entity: e,
        entity_name: entity_name.clone(),
        lock: lock.clone(),
        change,
    };
    if !world.contains(e) {
        return locks
            .iter()
            .map(|l| violation(l, "despawns the entity, deleting the approved value and its approval".into()))
            .collect();
    }
    let mut out = Vec::new();
    for (lock, was) in locks.iter().zip(before) {
        let now = locked_value(world, e, lock);
        if now != *was {
            let change = match &now {
                None => format!("would remove it (it is {})", short(was)),
                Some(_) => format!("would change it from {} to {}", short(was), short(&now)),
            };
            out.push(violation(lock, change));
        }
    }
    let after = world.get::<Approved>(e).map(|a| a.locks).unwrap_or_default();
    for lock in locks {
        if !after.contains(lock) && !out.iter().any(|v| v.lock == *lock) {
            out.push(violation(lock, "would remove or edit this approval itself (component Approved)".into()));
        }
    }
    out
}

/// Strict checks on an `Approved` component an op just wrote.
fn validate(world: &World, e: EntityId) -> Result<(), String> {
    let Some(a) = world.get::<Approved>(e) else { return Ok(()) };
    for (i, l) in a.locks.iter().enumerate() {
        if l.component.is_empty() {
            return Err(format!(
                "Approved lock {i} on entity {e} has no component (the component it locks, or \"@name\")"
            ));
        }
        if !l.path.is_empty() && !l.path.starts_with('/') {
            return Err(format!(
                "Approved lock {i} on entity {e}: path {:?} must be a JSON pointer like \"/gain\" (or \"\" for the whole component)",
                l.path
            ));
        }
        if l.component == "@name" && !l.path.is_empty() {
            return Err(format!("Approved lock {i} on entity {e}: an \"@name\" lock takes path \"\""));
        }
        if l.reason.trim().is_empty() {
            return Err(format!(
                "Approved lock {i} on entity {e} ({} {}) has no reason; say why this value, for the next agent",
                l.component, l.path
            ));
        }
    }
    Ok(())
}

fn writes_approved(op: &Op) -> bool {
    match op {
        Op::Spawn { components, .. } => components.contains_key(Approved::NAME),
        Op::Set { component, .. } | Op::Patch { component, .. } => component == Approved::NAME,
        _ => false,
    }
}

/// Applies ops as one transaction, enforcing approved values. With `overriding`, broken locks
/// don't stop the batch; each outcome comes back with the locks its op broke so the log can
/// record the override. Without it, the first op that breaks a lock rolls the whole batch back
/// and fails with [`OpError::Locked`].
pub fn apply_guarded(
    world: &mut World,
    ops: &[Op],
    overriding: bool,
) -> Result<Vec<(OpOutcome, Vec<LockViolation>)>, OpError> {
    let mut done: Vec<(OpOutcome, Vec<LockViolation>)> = Vec::with_capacity(ops.len());
    let rollback = |world: &mut World, done: &[(OpOutcome, Vec<LockViolation>)]| {
        for (o, _) in done.iter().rev() {
            for inv in &o.inverse {
                let _ = inv.apply(world);
            }
        }
    };
    for (index, op) in ops.iter().enumerate() {
        let before = target(world, op).and_then(|e| guarded(world, e).map(|g| (e, g)));
        let result = op.apply(world).and_then(|o| {
            let broke = match &before {
                Some((e, (locks, values))) => broken(world, *e, locks, values),
                None => Vec::new(),
            };
            let invalid = if writes_approved(op) {
                let e = o.spawned.or_else(|| target(world, &o.resolved));
                e.map(|e| validate(world, e)).transpose().err()
            } else {
                None
            };
            let refusal = match invalid {
                Some(msg) => Some(OpError::BadApproval(msg)),
                None if !broke.is_empty() && !overriding => Some(OpError::Locked(broke.clone())),
                None => None,
            };
            match refusal {
                Some(err) => {
                    for inv in &o.inverse {
                        let _ = inv.apply(world);
                    }
                    Err(err)
                }
                None => Ok((o, broke)),
            }
        });
        match result {
            Ok(x) => done.push(x),
            Err(source) => {
                rollback(world, &done);
                return Err(OpError::InBatch { index, source: Box::new(source) });
            }
        }
    }
    Ok(done)
}
