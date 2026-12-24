//! What is worked out from components and kept until they change: the ground of a terrain, a road,
//! where scattered things stand. The renderer, physics and picking all ask for the same one, so it
//! is worked out once. It is only ever a function of its key, so keeping it changes no result.

use crate::entity::EntityId;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Several worlds may hold an entity of one id (a branch, a play session): each has its own.
const EACH: usize = 3;
/// At most this many entities are remembered.
const MOST: usize = 4096;

/// Something kept, as a part of another's key: the same only if it is the very same one.
#[derive(Clone, Debug)]
pub struct Same<T>(pub Arc<T>);

impl<T> PartialEq for Same<T> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

type Made<K, V> = Vec<(K, Arc<V>)>;

pub(crate) struct Kept<K, V>(Mutex<BTreeMap<EntityId, Made<K, V>>>);

impl<K: PartialEq, V> Kept<K, V> {
    pub const fn new() -> Self {
        Kept(Mutex::new(BTreeMap::new()))
    }

    /// What `make` makes of `key` for entity `e`, made now if it isn't kept.
    pub fn get(&self, e: EntityId, key: K, make: impl FnOnce(&K) -> V) -> Arc<V> {
        let lock = || self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(own) = lock().get_mut(&e)
            && let Some(i) = own.iter().position(|(k, _)| *k == key)
        {
            // The one last asked for stays longest.
            let found = own.remove(i);
            own.push(found);
            return own[own.len() - 1].1.clone();
        }
        let made = Arc::new(make(&key));
        let mut all = lock();
        if all.len() >= MOST && !all.contains_key(&e) {
            all.clear();
        }
        let own = all.entry(e).or_default();
        if own.len() >= EACH {
            own.remove(0);
        }
        own.push((key, made.clone()));
        made
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thing_is_made_once_until_its_key_changes() {
        static K: Kept<u32, u32> = Kept::new();
        let made = std::cell::Cell::new(0);
        let get = |key| {
            *K.get(EntityId(1), key, |k| {
                made.set(made.get() + 1);
                k * 2
            })
        };
        assert_eq!((get(1), get(1), get(2), get(1)), (2, 2, 4, 2));
        assert_eq!(made.get(), 2);
        get(3);
        get(4);
        assert_eq!((get(1), made.get()), (2, 4), "the one used last is kept");
    }
}
