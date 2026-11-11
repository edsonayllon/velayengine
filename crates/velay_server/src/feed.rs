//! Live world feeds for viewers.
//!
//! A subscriber first gets the whole world (`snapshot`), then only what changed (`delta`):
//! entities that were added or changed, with all their components, and ids that were removed.
//! For the trunk and branches the changed set comes straight from the op log (the entities the
//! new ops touched), so a delta costs as much as the change. Play sessions change through
//! systems rather than ops, so their deltas come from comparing per-entity fingerprints.

use anyhow::{Context, Result};
use rustc_hash::FxHashMap;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use velay_core::world::SnapshotEntity;
use velay_core::{EntityId, OpLog, World, WorldSnapshot};

/// One message of a world feed, as a client sees it.
#[derive(Clone, Debug)]
pub enum Update {
    /// The whole world. Sent first, and whenever a delta can't describe the change.
    Snapshot { version: u64, world: WorldSnapshot },
    /// Entities added or changed (each with all its components) and entities removed.
    Delta { version: u64, changed: BTreeMap<EntityId, SnapshotEntity>, removed: Vec<EntityId> },
}

impl Update {
    /// Parses a feed message; `None` for anything that isn't a world update.
    pub fn from_json(mut v: Value) -> Option<Update> {
        let version = v.get("version")?.as_u64()?;
        match v.get("event")?.as_str()? {
            "snapshot" => {
                Some(Update::Snapshot { version, world: serde_json::from_value(v.get_mut("world")?.take()).ok()? })
            }
            "delta" => Some(Update::Delta {
                version,
                changed: serde_json::from_value(v.get_mut("changed")?.take()).ok()?,
                removed: serde_json::from_value(v.get_mut("removed")?.take()).ok()?,
            }),
            _ => None,
        }
    }

    /// The source world's version after this update.
    pub fn version(&self) -> u64 {
        match self {
            Update::Snapshot { version, .. } | Update::Delta { version, .. } => *version,
        }
    }

    /// True for a full snapshot (which makes every earlier queued update unnecessary).
    pub fn is_snapshot(&self) -> bool {
        matches!(self, Update::Snapshot { .. })
    }

    /// Applies this update to a mirror of the source world.
    pub fn apply(&self, world: &mut World) -> Result<()> {
        match self {
            Update::Snapshot { world: snap, .. } => world.load_snapshot(snap)?,
            Update::Delta { changed, removed, .. } => {
                for e in removed {
                    world.despawn(*e);
                }
                // Clear changed entities first, so a name moving between two of them can't clash.
                for e in changed.keys() {
                    world.despawn(*e);
                }
                for (&e, ent) in changed {
                    world.spawn_with_id(e)?;
                    world.set_name(e, ent.name.clone())?;
                    for (c, v) in &ent.components {
                        world.set_json(e, c, v.clone()).with_context(|| format!("delta for entity {e}"))?;
                    }
                }
                world.bump_version();
            }
        }
        Ok(())
    }
}

/// What a feed's subscriber already has.
#[derive(Default)]
pub(crate) struct FeedState {
    /// Identity of the source (engine epoch and branch/session generation) last sent from.
    pub source: Option<(u64, u64)>,
    /// Source world version last sent.
    pub version: u64,
    /// Op log head last sent (trunk and branches).
    pub seq: u64,
    /// Per-entity fingerprints last sent (sessions).
    pub prints: FxHashMap<EntityId, u64>,
    /// For a `focus` feed: the target it was following, so a move starts with a snapshot.
    pub followed: String,
}

fn snapshot_msg(target: &str, version: u64, world: &World) -> Value {
    json!({"event": "snapshot", "target": target, "version": version, "world": world.snapshot()})
}

fn entity(world: &World, e: EntityId) -> SnapshotEntity {
    SnapshotEntity { name: world.name(e).map(String::from), components: world.components_json(e) }
}

/// The next message for a trunk or branch feed, or `None` if the subscriber is current.
/// Call it under the log's read lock; it only copies the entities that changed.
pub(crate) fn log_update(target: &str, source: (u64, u64), log: &OpLog, st: &mut FeedState) -> Option<Value> {
    let version = log.world.version();
    if st.source == Some(source) && st.version == version {
        return None;
    }
    let entries = log.since(st.seq);
    let full = st.source != Some(source) || entries.is_empty() || entries.len() > log.world.entity_count().max(256);
    let msg = if full {
        snapshot_msg(target, version, &log.world)
    } else {
        let mut touched: Vec<EntityId> = entries.iter().flat_map(|e| e.op.touches()).map(|(e, _)| e).collect();
        touched.sort_unstable();
        touched.dedup();
        let mut changed = BTreeMap::new();
        let mut removed = Vec::new();
        for e in touched {
            if log.world.contains(e) {
                changed.insert(e, entity(&log.world, e));
            } else {
                removed.push(e);
            }
        }
        json!({"event": "delta", "target": target, "version": version, "seq": log.head(), "changed": changed, "removed": removed})
    };
    st.source = Some(source);
    st.version = version;
    st.seq = log.head();
    Some(msg)
}

/// The next message for a session feed, from a clone of the session's world taken under its
/// lock. Compares per-entity fingerprints with what the subscriber has.
pub(crate) fn session_update(target: &str, source: (u64, u64), world: &World, st: &mut FeedState) -> Value {
    let version = world.version();
    let first = st.source.is_none();
    let mut prints = FxHashMap::default();
    let mut changed = BTreeMap::new();
    for e in world.entities() {
        let ent = entity(world, e);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        ent.name.hash(&mut h);
        serde_json::to_string(&ent.components).unwrap_or_default().hash(&mut h);
        let p = h.finish();
        if st.prints.get(&e) != Some(&p) {
            changed.insert(e, ent);
        }
        prints.insert(e, p);
    }
    let mut removed: Vec<EntityId> = st.prints.keys().filter(|e| !prints.contains_key(e)).copied().collect();
    removed.sort_unstable();
    st.prints = prints;
    st.source = Some(source);
    st.version = version;
    if first {
        snapshot_msg(target, version, world)
    } else {
        json!({"event": "delta", "target": target, "version": version, "changed": changed, "removed": removed})
    }
}
