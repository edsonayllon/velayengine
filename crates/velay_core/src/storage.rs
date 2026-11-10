use crate::component::Component;
use crate::entity::EntityId;
use rustc_hash::FxHashMap;
use std::any::Any;

/// Dense component storage. Components sit contiguously in `dense` for fast iteration;
/// `sparse` maps an entity to its slot. Removal is swap-remove, so iteration order depends
/// only on the sequence of inserts and removes, which keeps simulation deterministic.
#[derive(Clone)]
pub struct SparseSet<T> {
    dense: Vec<T>,
    entities: Vec<EntityId>,
    sparse: FxHashMap<EntityId, u32>,
}

impl<T> Default for SparseSet<T> {
    fn default() -> Self {
        SparseSet { dense: Vec::new(), entities: Vec::new(), sparse: FxHashMap::default() }
    }
}

impl<T> SparseSet<T> {
    pub fn len(&self) -> usize {
        self.dense.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dense.is_empty()
    }

    pub fn contains(&self, e: EntityId) -> bool {
        self.sparse.contains_key(&e)
    }

    pub fn get(&self, e: EntityId) -> Option<&T> {
        self.sparse.get(&e).map(|&i| &self.dense[i as usize])
    }

    pub fn get_mut(&mut self, e: EntityId) -> Option<&mut T> {
        self.sparse.get(&e).map(|&i| &mut self.dense[i as usize])
    }

    /// Inserts or replaces, returning the previous value.
    pub fn insert(&mut self, e: EntityId, value: T) -> Option<T> {
        if let Some(&i) = self.sparse.get(&e) {
            return Some(std::mem::replace(&mut self.dense[i as usize], value));
        }
        self.sparse.insert(e, self.dense.len() as u32);
        self.dense.push(value);
        self.entities.push(e);
        None
    }

    pub fn remove(&mut self, e: EntityId) -> Option<T> {
        let i = self.sparse.remove(&e)? as usize;
        let last = self.dense.len() - 1;
        if i != last {
            let moved = self.entities[last];
            self.sparse.insert(moved, i as u32);
        }
        self.entities.swap_remove(i);
        Some(self.dense.swap_remove(i))
    }

    /// Entities in storage order.
    pub fn entities(&self) -> &[EntityId] {
        &self.entities
    }

    pub fn values(&self) -> &[T] {
        &self.dense
    }

    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.dense
    }

    pub fn iter(&self) -> impl Iterator<Item = (EntityId, &T)> {
        self.entities.iter().copied().zip(self.dense.iter())
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (EntityId, &mut T)> {
        self.entities.iter().copied().zip(self.dense.iter_mut())
    }
}

/// The type-erased face of a [`SparseSet`], used where the component type is only known by name.
#[allow(clippy::len_without_is_empty)]
pub trait AnyStorage: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn clone_box(&self) -> Box<dyn AnyStorage>;
    fn contains(&self, e: EntityId) -> bool;
    fn remove(&mut self, e: EntityId) -> bool;
    fn len(&self) -> usize;
    fn entities(&self) -> &[EntityId];
    fn get_json(&self, e: EntityId) -> Option<serde_json::Value>;
    fn insert_json(&mut self, e: EntityId, value: serde_json::Value) -> Result<(), serde_json::Error>;
}

impl<T: Component> AnyStorage for SparseSet<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn AnyStorage> {
        Box::new(self.clone())
    }

    fn contains(&self, e: EntityId) -> bool {
        SparseSet::contains(self, e)
    }

    fn remove(&mut self, e: EntityId) -> bool {
        SparseSet::remove(self, e).is_some()
    }

    fn len(&self) -> usize {
        SparseSet::len(self)
    }

    fn entities(&self) -> &[EntityId] {
        SparseSet::entities(self)
    }

    fn get_json(&self, e: EntityId) -> Option<serde_json::Value> {
        self.get(e).map(|v| serde_json::to_value(v).expect("component serializes"))
    }

    fn insert_json(&mut self, e: EntityId, value: serde_json::Value) -> Result<(), serde_json::Error> {
        let v: T = serde_json::from_value(value)?;
        self.insert(e, v);
        Ok(())
    }
}
