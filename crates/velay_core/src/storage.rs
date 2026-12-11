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
    /// See [`SparseSet::stamp`].
    stamp: u64,
    /// The stamp each slot of `dense` took when it was last written (see
    /// [`SparseSet::stamp_of`]).
    stamps: Vec<u64>,
    /// The stamp of the last write that may have reached every slot (`values_mut`,
    /// `iter_mut`).
    bulk: u64,
}

impl<T> Default for SparseSet<T> {
    fn default() -> Self {
        SparseSet {
            dense: Vec::new(),
            entities: Vec::new(),
            sparse: FxHashMap::default(),
            stamp: 0,
            stamps: Vec::new(),
            bulk: 0,
        }
    }
}

/// The next stamp any storage takes when it is written. One counter for the whole process, so
/// a stamp names one state of one storage: two storages (in different worlds, or a world and
/// its clone) share a stamp only while one is an untouched copy of the other.
static NEXT_STAMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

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

    /// A number that changes whenever the storage may have: every insert, remove and mutable
    /// access takes a new one (0 for a storage never written). Equal stamps mean equal
    /// contents, so whoever derives something costly from a storage (a laid-out UI) can keep it
    /// until the stamp moves. It is not part of the world's data: never saved, never hashed.
    pub fn stamp(&self) -> u64 {
        self.stamp
    }

    /// As [`SparseSet::stamp`], for one entity's component: it changes whenever that component
    /// may have (0 when the entity has none). Equal stamps mean an equal component, so whoever
    /// derives something from a few entities (one world-space panel's layout) can keep it while
    /// other entities' components change.
    pub fn stamp_of(&self, e: EntityId) -> u64 {
        self.sparse.get(&e).map_or(0, |&i| self.stamps[i as usize].max(self.bulk))
    }

    fn touch(&mut self) {
        self.stamp = NEXT_STAMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn get_mut(&mut self, e: EntityId) -> Option<&mut T> {
        self.touch();
        let &i = self.sparse.get(&e)?;
        self.stamps[i as usize] = self.stamp;
        Some(&mut self.dense[i as usize])
    }

    /// Inserts or replaces, returning the previous value.
    pub fn insert(&mut self, e: EntityId, value: T) -> Option<T> {
        self.touch();
        if let Some(&i) = self.sparse.get(&e) {
            self.stamps[i as usize] = self.stamp;
            return Some(std::mem::replace(&mut self.dense[i as usize], value));
        }
        self.sparse.insert(e, self.dense.len() as u32);
        self.dense.push(value);
        self.entities.push(e);
        self.stamps.push(self.stamp);
        None
    }

    pub fn remove(&mut self, e: EntityId) -> Option<T> {
        let i = self.sparse.remove(&e)? as usize;
        self.touch();
        let last = self.dense.len() - 1;
        if i != last {
            let moved = self.entities[last];
            self.sparse.insert(moved, i as u32);
        }
        self.entities.swap_remove(i);
        self.stamps.swap_remove(i);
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
        self.touch();
        self.bulk = self.stamp;
        &mut self.dense
    }

    pub fn iter(&self) -> impl Iterator<Item = (EntityId, &T)> {
        self.entities.iter().copied().zip(self.dense.iter())
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (EntityId, &mut T)> {
        self.touch();
        self.bulk = self.stamp;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entity_stamp_moves_only_when_its_component_may_have() {
        let (a, b) = (EntityId(1), EntityId(2));
        let mut s = SparseSet::<u32>::default();
        assert_eq!(s.stamp_of(a), 0, "absent");
        s.insert(a, 1);
        s.insert(b, 2);
        let (sa, sb) = (s.stamp_of(a), s.stamp_of(b));
        assert!(sa != 0 && sb != 0 && sa != sb);
        *s.get_mut(b).unwrap() = 3;
        assert_eq!(s.stamp_of(a), sa, "writing b leaves a's stamp");
        assert_ne!(s.stamp_of(b), sb);
        let sb = s.stamp_of(b);
        // Removing a moves b into a's slot: b keeps its own stamp, and a has none.
        s.remove(a);
        assert_eq!((s.stamp_of(a), s.stamp_of(b)), (0, sb));
        s.insert(a, 1);
        assert!(s.stamp_of(a) > sb, "back again is a change");
        // A write that may reach every slot moves every stamp.
        let before = [s.stamp_of(a), s.stamp_of(b)];
        for (_, v) in s.iter_mut() {
            *v += 0;
        }
        assert!(s.stamp_of(a) > before[0] && s.stamp_of(b) > before[1]);
    }
}
