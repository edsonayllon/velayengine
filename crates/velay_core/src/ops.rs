//! Ops: the only way agents change a world.
//!
//! Every op is typed, serializable and reversible. Applying an op returns its resolved form
//! (names turned into ids, spawn ids assigned) for the op log, and its inverse for undo and for
//! rolling back a batch that fails partway.

use crate::entity::{EntityId, EntityRef};
use crate::world::{World, WorldError};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    /// Creates an entity. `id` is normally left out and assigned by the world.
    Spawn {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<EntityId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default)]
        components: BTreeMap<String, Value>,
    },
    /// Deletes an entity and all its components.
    Despawn { entity: EntityRef },
    /// Adds or replaces a whole component.
    Set { entity: EntityRef, component: String, value: Value },
    /// Merges fields into a component (JSON merge patch); creates it from defaults if missing.
    Patch { entity: EntityRef, component: String, value: Value },
    /// Removes one component.
    Remove { entity: EntityRef, component: String },
    /// Renames an entity (`null` clears the name).
    Rename { entity: EntityRef, name: Option<String> },
}

#[derive(Debug, thiserror::Error)]
pub enum OpError {
    #[error(transparent)]
    World(#[from] WorldError),
    #[error("op {index} failed")]
    InBatch {
        index: usize,
        #[source]
        source: Box<OpError>,
    },
    /// The op would break approved values (see [`crate::approve`]).
    #[error("{}", crate::approve::describe_violations(.0))]
    Locked(Vec<crate::approve::LockViolation>),
    /// The op wrote an `Approved` component that doesn't hold up (no reason, a bad path).
    #[error("{0}")]
    BadApproval(String),
}

impl OpError {
    /// The error behind any batch wrapping, for reports that show one op at a time.
    pub fn root(&self) -> &OpError {
        match self {
            OpError::InBatch { source, .. } => source.root(),
            other => other,
        }
    }
}

/// What applying an op did.
#[derive(Clone, Debug)]
pub struct OpOutcome {
    /// The op with names resolved to ids, ready for the log.
    pub resolved: Op,
    /// Ops that undo this one, in order.
    pub inverse: Vec<Op>,
    pub spawned: Option<EntityId>,
}

impl Op {
    /// The `(entity, component)` pairs this op writes, for conflict detection. A `None`
    /// component means the whole entity.
    pub fn touches(&self) -> Vec<(EntityId, Option<String>)> {
        let id = |r: &EntityRef| match r {
            EntityRef::Id(id) => Some(*id),
            EntityRef::Name(_) => None,
        };
        match self {
            Op::Spawn { id: Some(e), .. } => vec![(*e, None)],
            Op::Spawn { .. } => vec![],
            Op::Despawn { entity } => id(entity).map(|e| vec![(e, None)]).unwrap_or_default(),
            Op::Set { entity, component, .. }
            | Op::Patch { entity, component, .. }
            | Op::Remove { entity, component } => {
                id(entity).map(|e| vec![(e, Some(component.clone()))]).unwrap_or_default()
            }
            Op::Rename { entity, .. } => id(entity).map(|e| vec![(e, Some("@name".into()))]).unwrap_or_default(),
        }
    }

    pub fn apply(&self, world: &mut World) -> Result<OpOutcome, OpError> {
        let out = match self {
            Op::Spawn { id, name, components } => {
                let e = match id {
                    Some(id) => world.spawn_with_id(*id)?,
                    None => world.spawn(),
                };
                let result = (|| -> Result<(), WorldError> {
                    world.set_name(e, name.clone())?;
                    for (c, v) in components {
                        let v = resolve_refs(world, c, v.clone())?;
                        world.set_json(e, c, v)?;
                    }
                    Ok(())
                })();
                if let Err(err) = result {
                    world.despawn(e);
                    return Err(err.into());
                }
                OpOutcome {
                    resolved: Op::Spawn { id: Some(e), name: name.clone(), components: world.components_json(e) },
                    inverse: vec![Op::Despawn { entity: e.into() }],
                    spawned: Some(e),
                }
            }
            Op::Despawn { entity } => {
                let e = world.resolve(entity)?;
                let restore = Op::Spawn {
                    id: Some(e),
                    name: world.name(e).map(String::from),
                    components: world.components_json(e),
                };
                world.despawn(e);
                OpOutcome { resolved: Op::Despawn { entity: e.into() }, inverse: vec![restore], spawned: None }
            }
            Op::Set { entity, component, value } => {
                let e = world.resolve(entity)?;
                let prev = world.get_json(e, component);
                let value = resolve_refs(world, component, value.clone())?;
                world.set_json(e, component, value)?;
                let now = world.get_json(e, component).unwrap_or(Value::Null);
                OpOutcome {
                    resolved: Op::Set { entity: e.into(), component: component.clone(), value: now },
                    inverse: vec![restore_op(e, component, prev)],
                    spawned: None,
                }
            }
            Op::Patch { entity, component, value } => {
                let e = world.resolve(entity)?;
                let prev = world.get_json(e, component);
                let mut merged = prev.clone().unwrap_or_else(|| Value::Object(Default::default()));
                merge_patch(&mut merged, value);
                let merged = resolve_refs(world, component, merged)?;
                world.set_json(e, component, merged)?;
                let now = world.get_json(e, component).unwrap_or(Value::Null);
                OpOutcome {
                    resolved: Op::Set { entity: e.into(), component: component.clone(), value: now },
                    inverse: vec![restore_op(e, component, prev)],
                    spawned: None,
                }
            }
            Op::Remove { entity, component } => {
                let e = world.resolve(entity)?;
                let prev = world.get_json(e, component);
                world.remove_json(e, component);
                OpOutcome {
                    resolved: Op::Remove { entity: e.into(), component: component.clone() },
                    inverse: prev
                        .map(|v| vec![Op::Set { entity: e.into(), component: component.clone(), value: v }])
                        .unwrap_or_default(),
                    spawned: None,
                }
            }
            Op::Rename { entity, name } => {
                let e = world.resolve(entity)?;
                let old = world.name(e).map(String::from);
                world.set_name(e, name.clone())?;
                OpOutcome {
                    resolved: Op::Rename { entity: e.into(), name: name.clone() },
                    inverse: vec![Op::Rename { entity: e.into(), name: old }],
                    spawned: None,
                }
            }
        };
        world.bump_version();
        Ok(out)
    }
}

/// Applies ops as one transaction: all of them, or (on the first error) none of them.
pub fn apply_batch(world: &mut World, ops: &[Op]) -> Result<Vec<OpOutcome>, OpError> {
    let mut done: Vec<OpOutcome> = Vec::with_capacity(ops.len());
    for (index, op) in ops.iter().enumerate() {
        match op.apply(world) {
            Ok(o) => done.push(o),
            Err(source) => {
                for o in done.iter().rev() {
                    for inv in &o.inverse {
                        let _ = inv.apply(world);
                    }
                }
                return Err(OpError::InBatch { index, source: Box::new(source) });
            }
        }
    }
    Ok(done)
}

fn restore_op(e: EntityId, component: &str, prev: Option<Value>) -> Op {
    match prev {
        Some(v) => Op::Set { entity: e.into(), component: component.to_string(), value: v },
        None => Op::Remove { entity: e.into(), component: component.to_string() },
    }
}

/// Lets agents write `{"Parent": {"entity": "hero"}}` with a name instead of an id.
fn resolve_refs(world: &World, component: &str, mut v: Value) -> Result<Value, WorldError> {
    if component == "Parent"
        && let Some(Value::String(name)) = v.get("entity")
    {
        let id = world.resolve(&EntityRef::Name(name.clone()))?;
        v["entity"] = Value::from(id.0);
    }
    Ok(v)
}

/// RFC 7386 JSON merge patch.
pub fn merge_patch(target: &mut Value, patch: &Value) {
    match patch {
        Value::Object(p) => {
            if !target.is_object() {
                *target = Value::Object(Default::default());
            }
            let t = target.as_object_mut().unwrap();
            for (k, v) in p {
                if v.is_null() {
                    t.remove(k);
                } else {
                    merge_patch(t.entry(k.clone()).or_insert(Value::Null), v);
                }
            }
        }
        other => *target = other.clone(),
    }
}
