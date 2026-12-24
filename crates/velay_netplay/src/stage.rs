//! Setting a world up for a match, sending it, and showing it to one of its players.

use crate::wire::MAX_SEATS;
use serde::{Deserialize, Serialize};
use velay_core::{Camera, EntityId, Parent, Time, UiImage, UiPanel, UiText, World, WorldSnapshot};
use velay_sim::{AudioListener, FollowCamera, PlayerSlot, Pointers};

/// Components that belong to a player and their machine, never to a match: their saves, their
/// sign-in, their purchases, their own buttons and the game's web connections, with whatever secrets
/// those hold. They are neither sent nor accepted.
const PRIVATE: &[&str] = &["LocalSave", "CloudSave", "Auth", "Store", "Net", "Controls"];

/// The most a match's world may take once unpacked.
const MOST: usize = 256 << 20;

/// Everything a guest needs to start the match where the host does.
#[derive(Serialize, Deserialize)]
pub struct Start {
    pub world: WorldSnapshot,
    pub players: u8,
    /// Players who left before this start (it isn't the first).
    pub gone: Vec<bool>,
    pub tick: u64,
    pub elapsed: f64,
    pub hz: f32,
}

impl Start {
    pub fn pack(&self) -> Vec<u8> {
        let json = serde_json::to_vec(self).expect("a world is JSON");
        miniz_oxide::deflate::compress_to_vec(&json, 6)
    }

    pub fn unpack(bytes: &[u8]) -> Result<Start, String> {
        let json = miniz_oxide::inflate::decompress_to_vec_with_limit(bytes, MOST).map_err(|e| e.to_string())?;
        let start: Start = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
        // Clocks and ids are counted on from here, so they need room to.
        let counts = start.tick.max(start.world.next_id) < 1 << 60 && start.elapsed.is_finite();
        let seats = (2..=MAX_SEATS).contains(&(start.players as usize)) && start.gone.len() == start.players as usize;
        if !counts || !seats || !(1.0..=1000.0).contains(&start.hz) {
            return Err("the match it describes makes no sense".into());
        }
        Ok(start)
    }

    /// What `world` holds, ready to send.
    pub fn of(world: &World, gone: &[bool], hz: f32) -> Start {
        let mut snap = world.snapshot();
        for e in snap.entities.values_mut() {
            e.components.retain(|name, _| !PRIVATE.contains(&name.as_str()));
        }
        let t = world.resource::<Time>().copied().unwrap_or_default();
        Start { world: snap, players: gone.len() as u8, gone: gone.to_vec(), tick: t.tick, elapsed: t.elapsed, hz }
    }

    /// Makes `world` the start of the match. Host and guests all do this, from the same bytes: a
    /// world that has been running and one just loaded differ in what they have worked out so far.
    /// `fresh` is the game's world before its first tick.
    pub fn load(&self, world: &mut World, fresh: &World) -> Result<(), String> {
        let mut snap = self.world.clone();
        for e in snap.entities.values_mut() {
            e.components.retain(|name, _| !PRIVATE.contains(&name.as_str()));
        }
        // Read it all before touching the running world, so a bad one changes nothing.
        let mut to = fresh.save_state();
        to.load_exactly(&snap).map_err(|e| e.to_string())?;
        to.insert_resource(Time { tick: self.tick, dt: 1.0 / self.hz, elapsed: self.elapsed });
        world.restore_state(&to);
        // A finger still down in the menu isn't part of the match.
        world.insert_resource(Pointers::default());
        Ok(())
    }
}

/// Fits a world to `players`: whoever has no player is taken out, and every player gets a camera.
/// A game made for one player needs no more than a `PlayerSlot` on each character.
pub fn seat_players(world: &mut World, players: u8) {
    let spare: Vec<EntityId> =
        world.view::<PlayerSlot>().iter().filter(|(_, s)| s.index >= players).map(|(e, _)| e).collect();
    let mut out = spare;
    while let Some(e) = out.pop() {
        out.extend(world.view::<Parent>().iter().filter(|(_, p)| p.entity == e).map(|(c, _)| c));
        world.despawn(e);
    }

    let cameras = player_cameras(world);
    let Some(&(_, pattern)) = cameras.first() else { return };
    // Each player hears from their own camera, which is where sound is heard without a listener.
    for (_, cam) in &cameras {
        world.remove::<AudioListener>(*cam);
    }
    for player in 0..players {
        if cameras.iter().any(|(p, _)| *p == player) {
            continue;
        }
        let own = world.view::<PlayerSlot>().iter().filter(|(_, s)| s.index == player).map(|(e, _)| e).min();
        let Some(own) = own else { continue };
        let target = world.name(own).map_or_else(|| own.to_string(), String::from);
        let cam = world.spawn();
        for (name, value) in world.components_json(pattern) {
            if let Err(e) = world.set_json(cam, &name, value) {
                log::warn!("netplay: player {player}'s camera is missing its {name}: {e}");
            }
        }
        if let Some(fc) = world.view_mut::<FollowCamera>().get_mut(cam) {
            *fc = FollowCamera {
                target,
                yaw_deg: None,
                look_pitch_deg: 0.0,
                held_at: None,
                seen_at: None,
                lead: [0.0; 3],
                ..fc.clone()
            };
        }
        // Without a place of its own it starts behind its player.
        world.remove::<velay_core::Transform>(cam);
    }
}

/// The camera that follows each player, in the order of the cameras' ids.
fn player_cameras(world: &World) -> Vec<(u8, EntityId)> {
    let slots = world.view::<PlayerSlot>();
    let follows = world.view::<FollowCamera>();
    let cams = world.view::<Camera>();
    let mut out: Vec<(EntityId, u8)> = follows
        .iter()
        .filter(|(e, _)| cams.contains(*e))
        .filter_map(|(e, f)| {
            let target = world.find(&f.target).or_else(|| f.target.parse().ok().map(EntityId))?;
            Some((e, slots.get(target)?.index))
        })
        .collect();
    out.sort_unstable();
    out.into_iter().map(|(e, p)| (p, e)).collect()
}

/// What one player's machine shows differently from the others': their own camera, and their own
/// part of the UI (panels, text and pictures with a `PlayerSlot`). It is put on after a tick and
/// taken off before the next, so the world everyone simulates never holds it.
#[derive(Default)]
pub struct Eyes {
    cameras: Vec<(EntityId, bool)>,
    hidden: Vec<EntityId>,
}

impl Eyes {
    pub fn put_on(&mut self, world: &mut World, player: u8) {
        self.take_off(world);
        let mine = player_cameras(world).into_iter().find(|(p, _)| *p == player).map(|(_, e)| e);
        if let Some(mine) = mine {
            let mut cams = world.view_mut::<Camera>();
            for (e, c) in cams.iter_mut() {
                self.cameras.push((e, c.active));
                c.active = e == mine;
            }
        }
        let others: Vec<EntityId> =
            world.view::<PlayerSlot>().iter().filter(|(_, s)| s.index != player).map(|(e, _)| e).collect();
        for e in others {
            if show_ui(world, e, false) {
                self.hidden.push(e);
            }
        }
    }

    pub fn take_off(&mut self, world: &mut World) {
        {
            let mut cams = world.view_mut::<Camera>();
            for (e, active) in self.cameras.drain(..) {
                if let Some(c) = cams.get_mut(e) {
                    c.active = active;
                }
            }
        }
        for e in self.hidden.drain(..) {
            show_ui(world, e, true);
        }
    }
}

/// Shows or hides a piece of UI with all it holds. Returns whether that changed anything.
fn show_ui(world: &World, e: EntityId, on: bool) -> bool {
    macro_rules! set {
        ($t:ty) => {
            let shown = world.view::<$t>().get(e).map(|x| x.visible);
            if let Some(was) = shown {
                if was != on
                    && let Some(x) = world.view_mut::<$t>().get_mut(e)
                {
                    x.visible = on;
                }
                return was != on;
            }
        };
    }
    // As the layout reads them: a panel first, then a picture, then text.
    set!(UiPanel);
    set!(UiImage);
    set!(UiText);
    false
}
