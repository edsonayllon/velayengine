//! What is worked out from components and kept until they change: the ground of a terrain, a road,
//! where scattered things stand. The renderer, physics and picking all ask for the same one, so it
//! is worked out once. It is only ever a function of its key, so keeping it changes no result.

use crate::entity::EntityId;
use crate::world::World;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Several worlds may hold an entity of one id (a branch, a play session): each has its own.
const EACH: usize = 3;
/// How many times others are asked for before what is kept for an entity that is gone is let go. (It
/// may only be gone from the world that asks: another, stepped in turn with it, may still have it.)
const FORGET: u64 = 4096;

/// Something kept, as a part of another's key: the same only if it is the very same one.
#[derive(Clone, Debug)]
pub struct Same<T>(pub Arc<T>);

impl<T> PartialEq for Same<T> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

struct Own<K, V> {
    made: Vec<(K, Arc<V>)>,
    /// The count of askings when it was last asked for.
    asked: u64,
}

struct All<K, V> {
    of: BTreeMap<EntityId, Own<K, V>>,
    asked: u64,
}

pub(crate) struct Kept<K, V>(Mutex<All<K, V>>);

impl<K: PartialEq, V> Kept<K, V> {
    pub const fn new() -> Self {
        Kept(Mutex::new(All { of: BTreeMap::new(), asked: 0 }))
    }

    /// What `make` makes of `key` for entity `e` of `world`, made now if it isn't kept.
    pub fn get(&self, world: &World, e: EntityId, key: K, make: impl FnOnce(&K) -> V) -> Arc<V> {
        self.look(world, e, key, false, make)
    }

    /// As [`Kept::get`], for what is the same whoever it is made for: one made for another entity
    /// will do, such as the one that stood here when this level was last in the world.
    pub fn get_alike(&self, world: &World, e: EntityId, key: K, make: impl FnOnce(&K) -> V) -> Arc<V> {
        self.look(world, e, key, true, make)
    }

    fn look(&self, world: &World, e: EntityId, key: K, alike: bool, make: impl FnOnce(&K) -> V) -> Arc<V> {
        let lock = || self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut found = None;
        {
            let mut all = lock();
            all.asked += 1;
            let now = all.asked;
            if let Some(own) = all.of.get_mut(&e) {
                own.asked = now;
                if let Some(i) = own.made.iter().position(|(k, _)| *k == key) {
                    // The one last asked for stays longest.
                    let found = own.made.remove(i);
                    own.made.push(found);
                    return own.made[own.made.len() - 1].1.clone();
                }
            }
            if alike {
                found = all.of.values().flat_map(|o| &o.made).find(|(k, _)| *k == key).map(|(_, v)| v.clone());
            }
        }
        let made = found.unwrap_or_else(|| Arc::new(make(&key)));
        let mut all = lock();
        let now = all.asked;
        if !all.of.contains_key(&e) {
            all.of.retain(|k, own| world.contains(*k) || own.asked + FORGET > now);
        }
        let own = all.of.entry(e).or_insert_with(|| Own { made: Vec::new(), asked: now });
        if own.made.len() >= EACH {
            own.made.remove(0);
        }
        own.made.push((key, made.clone()));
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
            *K.get(&World::new(), EntityId(1), key, |k| {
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

    #[test]
    fn what_is_gone_is_let_go_but_serves_its_like_until_then() {
        static K: Kept<u32, u32> = Kept::new();
        let mut w = World::new();
        let stays = w.spawn();
        K.get(&w, stays, 0, |_| 0);
        for visit in 1..500 {
            let e = w.spawn();
            let made = std::cell::Cell::new(false);
            for _ in 0..100 {
                K.get_alike(&w, e, 7, |_| {
                    made.set(true);
                    7
                });
            }
            assert_eq!(made.get(), visit == 1);
            w.despawn(e);
        }
        let held = K.0.lock().unwrap().of.len();
        assert!(held < 50, "{held} are held");
        K.get(&w, stays, 0, |_| panic!("it is still there"));
    }
}
