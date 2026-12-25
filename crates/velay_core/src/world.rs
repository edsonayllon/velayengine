use crate::component::{Component, ComponentInfo};
use crate::entity::{EntityId, EntityRef};
use crate::storage::{AnyStorage, SparseSet};
use atomic_refcell::{AtomicRef, AtomicRefCell, AtomicRefMut};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::any::{Any, TypeId};
use std::collections::BTreeMap;

/// Copies one resource (see [`World::insert_shared_resource`] and [`World::keep_on_rollback`]).
type CopyResource = fn(&(dyn Any + Send + Sync)) -> Box<dyn Any + Send + Sync>;

fn copy<R: Any + Send + Sync + Clone>(r: &(dyn Any + Send + Sync)) -> Box<dyn Any + Send + Sync> {
    Box::new(r.downcast_ref::<R>().expect("the resource's own type").clone())
}

#[derive(Clone, Debug, Default)]
struct EntityMeta {
    name: Option<String>,
}

/// All entities and components of one game world.
///
/// Typed systems read and write components through [`World::view`] and [`World::view_mut`];
/// several storages can be borrowed at once (borrows are checked at runtime). Agents change
/// worlds through ops (see [`crate::Op`]), which use the name-based, JSON side of the API.
pub struct World {
    entities: BTreeMap<EntityId, EntityMeta>,
    names: FxHashMap<String, EntityId>,
    next_id: u64,
    infos: Vec<ComponentInfo>,
    storages: Vec<AtomicRefCell<Box<dyn AnyStorage>>>,
    by_type: FxHashMap<TypeId, usize>,
    by_name: FxHashMap<&'static str, usize>,
    dynamic: BTreeMap<String, BTreeMap<EntityId, Value>>,
    resources: FxHashMap<TypeId, Box<dyn Any + Send + Sync>>,
    /// Resources that `Clone` copies, with the function that copies each one.
    shared: FxHashMap<TypeId, CopyResource>,
    /// Resources a saved state carries as well ([`World::keep_on_rollback`]).
    kept: FxHashMap<TypeId, CopyResource>,
    version: u64,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for World {
    /// Copies entities, components, the registry and shared resources
    /// ([`World::insert_shared_resource`]); other resources are runtime state and are not copied.
    fn clone(&self) -> Self {
        World {
            entities: self.entities.clone(),
            names: self.names.clone(),
            next_id: self.next_id,
            infos: self.infos.clone(),
            storages: self.storages.iter().map(|s| AtomicRefCell::new(s.borrow().clone_box())).collect(),
            by_type: self.by_type.clone(),
            by_name: self.by_name.clone(),
            dynamic: self.dynamic.clone(),
            resources: self
                .shared
                .iter()
                .filter_map(|(t, copy)| self.resources.get(t).map(|r| (*t, copy(r.as_ref()))))
                .collect(),
            shared: self.shared.clone(),
            kept: self.kept.clone(),
            version: self.version,
        }
    }
}

/// A world serialized as plain JSON: what gets saved to disk and sent to viewers.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct WorldSnapshot {
    pub next_id: u64,
    pub entities: BTreeMap<EntityId, SnapshotEntity>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SnapshotEntity {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default)]
    pub components: BTreeMap<String, Value>,
}

#[derive(Debug, thiserror::Error)]
pub enum WorldError {
    #[error("no entity {0}")]
    NoEntity(EntityRef),
    #[error("the name {0:?} is already used by entity {1}")]
    NameTaken(String, EntityId),
    #[error("entity id {0} is already in use")]
    IdTaken(EntityId),
    #[error("component {component} on entity {entity}")]
    BadComponent { entity: EntityId, component: String, source: serde_json::Error },
}

impl World {
    /// A world with the built-in components registered.
    pub fn new() -> Self {
        let mut w = World {
            entities: BTreeMap::new(),
            names: FxHashMap::default(),
            next_id: 1,
            infos: Vec::new(),
            storages: Vec::new(),
            by_type: FxHashMap::default(),
            by_name: FxHashMap::default(),
            dynamic: BTreeMap::new(),
            resources: FxHashMap::default(),
            shared: FxHashMap::default(),
            kept: FxHashMap::default(),
            version: 0,
        };
        crate::builtin::register_builtins(&mut w);
        w
    }

    /// Registers a typed component. Any dynamic (JSON) data already stored under its name is
    /// converted, so a game can start with dynamic data and promote it to Rust later.
    pub fn register<T: Component>(&mut self) {
        if self.by_type.contains_key(&TypeId::of::<T>()) {
            return;
        }
        let info = ComponentInfo::of::<T>();
        let idx = self.storages.len();
        let mut storage = (info.new_storage)();
        if let Some(existing) = self.dynamic.remove(T::NAME) {
            for (e, v) in existing {
                if let Err(err) = storage.insert_json(e, v.clone()) {
                    log_warn(&format!("dropping {}: {err}", T::NAME));
                }
            }
        }
        self.storages.push(AtomicRefCell::new(storage));
        self.by_type.insert(TypeId::of::<T>(), idx);
        self.by_name.insert(T::NAME, idx);
        self.infos.push(info);
    }

    pub fn component_infos(&self) -> &[ComponentInfo] {
        &self.infos
    }

    pub fn is_registered(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// Bumped by every op and every simulation step. Viewers use it to see that something changed.
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn bump_version(&mut self) {
        self.version += 1;
    }

    // ----- entities -----

    pub fn spawn(&mut self) -> EntityId {
        let id = EntityId(self.next_id);
        self.next_id += 1;
        self.entities.insert(id, EntityMeta::default());
        id
    }

    /// Spawns with a given id (used when replaying op logs and merging branches).
    pub fn spawn_with_id(&mut self, id: EntityId) -> Result<EntityId, WorldError> {
        if self.entities.contains_key(&id) {
            return Err(WorldError::IdTaken(id));
        }
        self.entities.insert(id, EntityMeta::default());
        self.next_id = self.next_id.max(id.0 + 1);
        Ok(id)
    }

    pub fn next_id(&self) -> EntityId {
        EntityId(self.next_id)
    }

    pub fn despawn(&mut self, e: EntityId) -> bool {
        let Some(meta) = self.entities.remove(&e) else { return false };
        if let Some(n) = meta.name {
            self.names.remove(&n);
        }
        for s in &self.storages {
            s.borrow_mut().remove(e);
        }
        for m in self.dynamic.values_mut() {
            m.remove(&e);
        }
        true
    }

    pub fn contains(&self, e: EntityId) -> bool {
        self.entities.contains_key(&e)
    }

    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// All entities in id order.
    pub fn entities(&self) -> impl Iterator<Item = EntityId> + '_ {
        self.entities.keys().copied()
    }

    pub fn set_name(&mut self, e: EntityId, name: Option<String>) -> Result<(), WorldError> {
        if let Some(n) = &name
            && let Some(&other) = self.names.get(n)
            && other != e
        {
            return Err(WorldError::NameTaken(n.clone(), other));
        }
        let meta = self.entities.get_mut(&e).ok_or(WorldError::NoEntity(e.into()))?;
        if let Some(old) = meta.name.take() {
            self.names.remove(&old);
        }
        if let Some(n) = &name {
            self.names.insert(n.clone(), e);
        }
        meta.name = name;
        Ok(())
    }

    pub fn name(&self, e: EntityId) -> Option<&str> {
        self.entities.get(&e)?.name.as_deref()
    }

    pub fn find(&self, name: &str) -> Option<EntityId> {
        self.names.get(name).copied()
    }

    pub fn resolve(&self, r: &EntityRef) -> Result<EntityId, WorldError> {
        match r {
            EntityRef::Id(id) if self.contains(*id) => Ok(*id),
            EntityRef::Name(n) => self.find(n).ok_or_else(|| WorldError::NoEntity(r.clone())),
            _ => Err(WorldError::NoEntity(r.clone())),
        }
    }

    // ----- typed component access -----

    fn index_of<T: Component>(&self) -> usize {
        *self.by_type.get(&TypeId::of::<T>()).unwrap_or_else(|| panic!("component {} is not registered", T::NAME))
    }

    /// Shared access to every `T`. Panics if `T` is not registered or is mutably borrowed.
    pub fn view<T: Component>(&self) -> AtomicRef<'_, SparseSet<T>> {
        let s = self.storages[self.index_of::<T>()].borrow();
        AtomicRef::map(s, |b| b.as_any().downcast_ref::<SparseSet<T>>().unwrap())
    }

    /// Mutable access to every `T`, usable alongside views of other components.
    pub fn view_mut<T: Component>(&self) -> AtomicRefMut<'_, SparseSet<T>> {
        let s = self.storages[self.index_of::<T>()].borrow_mut();
        AtomicRefMut::map(s, |b| b.as_any_mut().downcast_mut::<SparseSet<T>>().unwrap())
    }

    pub fn get<T: Component>(&self, e: EntityId) -> Option<T> {
        self.view::<T>().get(e).cloned()
    }

    pub fn has<T: Component>(&self, e: EntityId) -> bool {
        self.view::<T>().contains(e)
    }

    pub fn insert<T: Component>(&mut self, e: EntityId, value: T) {
        debug_assert!(self.contains(e), "insert on dead entity {e:?}");
        self.view_mut::<T>().insert(e, value);
    }

    pub fn remove<T: Component>(&mut self, e: EntityId) -> Option<T> {
        self.view_mut::<T>().remove(e)
    }

    // ----- name-based (JSON) component access, used by ops -----

    pub fn get_json(&self, e: EntityId, component: &str) -> Option<Value> {
        match self.by_name.get(component) {
            Some(&i) => self.storages[i].borrow().get_json(e),
            None => self.dynamic.get(component)?.get(&e).cloned(),
        }
    }

    pub fn set_json(&mut self, e: EntityId, component: &str, value: Value) -> Result<(), WorldError> {
        if !self.contains(e) {
            return Err(WorldError::NoEntity(e.into()));
        }
        match self.by_name.get(component) {
            Some(&i) => self.storages[i]
                .borrow_mut()
                .insert_json(e, value)
                .map_err(|source| WorldError::BadComponent { entity: e, component: component.to_string(), source }),
            None => {
                self.dynamic.entry(component.to_string()).or_default().insert(e, value);
                Ok(())
            }
        }
    }

    pub fn remove_json(&mut self, e: EntityId, component: &str) -> bool {
        match self.by_name.get(component) {
            Some(&i) => self.storages[i].borrow_mut().remove(e),
            None => self.dynamic.get_mut(component).and_then(|m| m.remove(&e)).is_some(),
        }
    }

    /// Every component on an entity, by name, sorted.
    pub fn components_json(&self, e: EntityId) -> BTreeMap<String, Value> {
        let mut out = BTreeMap::new();
        for (info, s) in self.infos.iter().zip(&self.storages) {
            if let Some(v) = s.borrow().get_json(e) {
                out.insert(info.name.to_string(), v);
            }
        }
        for (name, m) in &self.dynamic {
            if let Some(v) = m.get(&e) {
                out.insert(name.clone(), v.clone());
            }
        }
        out
    }

    /// Entities that have every listed component (typed or dynamic), in id order.
    pub fn with_components(&self, names: &[&str]) -> Vec<EntityId> {
        self.entities()
            .filter(|&e| {
                names.iter().all(|n| match self.by_name.get(n) {
                    Some(&i) => self.storages[i].borrow().contains(e),
                    None => self.dynamic.get(*n).is_some_and(|m| m.contains_key(&e)),
                })
            })
            .collect()
    }

    /// Names of dynamic (unregistered) components currently in use.
    pub fn dynamic_component_names(&self) -> Vec<String> {
        self.dynamic.iter().filter(|(_, m)| !m.is_empty()).map(|(n, _)| n.clone()).collect()
    }

    // ----- resources (runtime singletons such as Time or Input; not saved) -----

    pub fn insert_resource<R: Any + Send + Sync>(&mut self, r: R) {
        self.resources.insert(TypeId::of::<R>(), Box::new(r));
    }

    /// Inserts a resource that clones of this world keep (immutable game data, usually behind an
    /// `Arc`, so a copy is cheap). Other resources are runtime state and are rebuilt per world.
    pub fn insert_shared_resource<R: Any + Send + Sync + Clone>(&mut self, r: R) {
        self.shared.insert(TypeId::of::<R>(), copy::<R>);
        self.resources.insert(TypeId::of::<R>(), Box::new(r));
    }

    pub fn resource<R: Any + Send + Sync>(&self) -> Option<&R> {
        self.resources.get(&TypeId::of::<R>())?.downcast_ref()
    }

    pub fn resource_mut<R: Any + Send + Sync>(&mut self) -> Option<&mut R> {
        self.resources.get_mut(&TypeId::of::<R>())?.downcast_mut()
    }

    pub fn resource_or_default<R: Any + Send + Sync + Default>(&mut self) -> &mut R {
        self.resources.entry(TypeId::of::<R>()).or_insert_with(|| Box::new(R::default())).downcast_mut().unwrap()
    }

    pub fn take_resource<R: Any + Send + Sync>(&mut self) -> Option<R> {
        self.shared.remove(&TypeId::of::<R>());
        self.resources.remove(&TypeId::of::<R>())?.downcast().ok().map(|b| *b)
    }

    // ----- saved states (rollback) -----

    /// Says that resource `R` is part of the simulation: what a later tick does depends on it, so
    /// [`World::save_state`] copies it and [`World::restore_state`] puts it back. Call it in
    /// `Game::setup` for every resource a game's systems carry from one tick to the next.
    /// Components are always saved. A resource that only keeps what can be worked out again (a
    /// cache, a sound device) needs no saving.
    pub fn keep_on_rollback<R: Any + Send + Sync + Clone>(&mut self) {
        self.kept.insert(TypeId::of::<R>(), copy::<R>);
    }

    /// A copy of everything the next tick depends on, to go back to with
    /// [`World::restore_state`]: entities, components and the resources named by
    /// [`World::keep_on_rollback`]. Unlike [`World::clone`], which starts a fresh world with the
    /// same contents, a restored one carries on exactly where it was.
    pub fn save_state(&self) -> World {
        let mut state = self.clone();
        for (t, copy) in &self.kept {
            if let Some(r) = self.resources.get(t) {
                state.resources.insert(*t, copy(r.as_ref()));
            }
        }
        state
    }

    /// Goes back to a state from [`World::save_state`] of this world. Resources that aren't kept
    /// stay as they are now. The version still moves on, so viewers see the change.
    pub fn restore_state(&mut self, state: &World) {
        let mut to = state.save_state();
        let mut resources = std::mem::take(&mut self.resources);
        resources.retain(|t, _| !to.kept.contains_key(t));
        resources.extend(std::mem::take(&mut to.resources));
        to.resources = resources;
        to.version = to.version.max(self.version) + 1;
        *self = to;
    }

    // ----- snapshots and hashing -----

    pub fn snapshot(&self) -> WorldSnapshot {
        let entities = self
            .entities
            .iter()
            .map(|(&e, meta)| (e, SnapshotEntity { name: meta.name.clone(), components: self.components_json(e) }))
            .collect();
        WorldSnapshot { next_id: self.next_id, entities }
    }

    /// Replaces this world's contents with a snapshot. The registry and resources are kept.
    pub fn load_snapshot(&mut self, snap: &WorldSnapshot) -> Result<(), WorldError> {
        for e in self.entities.keys().copied().collect::<Vec<_>>() {
            self.despawn(e);
        }
        self.dynamic.clear();
        for (&e, ent) in &snap.entities {
            self.spawn_with_id(e)?;
            self.set_name(e, ent.name.clone())?;
            for (c, v) in &ent.components {
                self.set_json(e, c, v.clone())?;
            }
        }
        self.next_id = self.next_id.max(snap.next_id);
        self.bump_version();
        Ok(())
    }

    /// [`World::load_snapshot`], and the next entity spawned gets the id it would have had in the
    /// world the snapshot was taken of. For worlds that must go on alike on several machines;
    /// elsewhere, ids of this world's past stay unused.
    pub fn load_exactly(&mut self, snap: &WorldSnapshot) -> Result<(), WorldError> {
        self.load_snapshot(snap)?;
        let highest = self.entities.keys().next_back().map_or(0, |e| e.0);
        self.next_id = snap.next_id.max(highest + 1);
        Ok(())
    }

    /// A content hash of every entity, name and component. Two worlds with the same hash hold the
    /// same data; determinism tests compare hashes across runs and machines.
    pub fn hash(&self) -> String {
        let mut h = blake3::Hasher::new();
        for (&e, meta) in &self.entities {
            h.update(&e.0.to_le_bytes());
            h.update(meta.name.as_deref().unwrap_or("").as_bytes());
            for (name, v) in self.components_json(e) {
                h.update(name.as_bytes());
                h.update(canonical_json(&v).as_bytes());
            }
        }
        h.finalize().to_hex()[..16].to_string()
    }
}

/// JSON with sorted object keys and floats rounded to 6 significant decimals, so tiny float noise
/// from different platforms doesn't change the hash of data that is otherwise the same.
fn canonical_json(v: &Value) -> String {
    fn walk(v: &Value, out: &mut String) {
        match v {
            Value::Object(m) => {
                out.push('{');
                let mut keys: Vec<_> = m.keys().collect();
                keys.sort();
                for (i, k) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k).unwrap());
                    out.push(':');
                    walk(&m[k], out);
                }
                out.push('}');
            }
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    walk(x, out);
                }
                out.push(']');
            }
            Value::Number(n) if n.is_f64() => {
                let f = n.as_f64().unwrap();
                let r = if f == 0.0 { 0.0 } else { f };
                out.push_str(&format!("{r:.6}"));
            }
            other => out.push_str(&other.to_string()),
        }
    }
    let mut s = String::new();
    walk(v, &mut s);
    s
}

fn log_warn(msg: &str) {
    stderr_line(format_args!("[velay_core] warning: {msg}"));
}

/// Writes a line to stderr, or drops it if stderr can't be written to. A running game says things
/// this way and never with `eprintln!`, which panics when it can't write: a phone run from a cable
/// loses its stderr when the cable is pulled, and the next line logged ended the game.
pub fn stderr_line(line: std::fmt::Arguments) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{line}");
}
