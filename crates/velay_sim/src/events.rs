//! Gameplay events: what happened during a tick, in a form play sessions can report back to an
//! agent ("player entered trigger 'gate' at tick 312").
//!
//! Events live in the [`Events`] resource, not in components, so they never affect
//! `World::hash()` and are not saved with the world. Systems push; whoever runs the session
//! (the server's `sim.step`, a playtest, a test) calls [`drain_events`] to collect them.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use velay_core::{EntityId, Time, World};

/// One thing that happened in the simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Event {
    /// The tick it happened on (`Time::tick`).
    pub tick: u64,
    /// What happened, e.g. `"trigger_enter"`, `"timer"`, `"expired"`.
    pub kind: String,
    /// The entity the event is about (the trigger, the timer's owner, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity: Option<EntityId>,
    /// That entity's name at the time, so reports read well without another query.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Event-specific details, e.g. `{"other": "player"}` for a trigger.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub data: Value,
}

/// Per-world event buffer. Events older than `keep_ticks` are dropped at the start of each tick,
/// so an undrained session can't grow without bound.
#[derive(Clone, Debug)]
pub struct Events {
    pub events: VecDeque<Event>,
    /// How many ticks of history to keep (default 600, ten seconds at 60 Hz).
    pub keep_ticks: u64,
}

impl Default for Events {
    fn default() -> Self {
        Events { events: VecDeque::new(), keep_ticks: 600 }
    }
}

impl Events {
    /// Events at or after `tick`, oldest first, without removing them.
    pub fn since(&self, tick: u64) -> impl Iterator<Item = &Event> {
        self.events.iter().filter(move |e| e.tick >= tick)
    }

    /// Events of one kind that happened on exactly `tick`.
    pub fn on_tick<'a>(&'a self, tick: u64, kind: &'a str) -> impl Iterator<Item = &'a Event> {
        self.events.iter().rev().take_while(move |e| e.tick >= tick).filter(move |e| e.tick == tick && e.kind == kind)
    }
}

impl Events {
    /// The events a listener that runs once a tick has not heard yet: everything after `last`, the
    /// tick it ran in before, and what was added to that tick after the first `seen` of it (by
    /// systems that run later). Returns them, and how many of `now`'s events it has then heard.
    pub fn unheard(&self, last: u64, seen: usize, now: u64) -> (Vec<&Event>, usize) {
        let mut on_last = 0;
        let fresh = self
            .since(last)
            .filter(|e| {
                if e.tick == last {
                    on_last += 1;
                    on_last > seen
                } else {
                    true
                }
            })
            .collect::<Vec<_>>();
        let heard_now = self.since(now).filter(|e| e.tick == now).count();
        (fresh, heard_now)
    }
}

/// Appends an event stamped with the current tick and the entity's name.
pub fn emit(world: &mut World, kind: impl Into<String>, entity: Option<EntityId>, data: Value) {
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
    let name = entity.and_then(|e| world.name(e)).map(String::from);
    world.resource_or_default::<Events>().events.push_back(Event { tick, kind: kind.into(), entity, name, data });
}

/// Appends an event from outside the simulation, between ticks (a store's reply, a code
/// reload): stamped with the tick about to run, since `Schedule::step` advances `Time::tick`
/// before its systems, so systems reading `Events::on_tick` see it on that tick. [`emit`] here
/// would stamp the tick that already ran, and every `on_tick` reader would miss it.
pub fn emit_next(world: &mut World, kind: impl Into<String>, entity: Option<EntityId>, data: Value) {
    let tick = world.resource::<Time>().map(|t| t.tick + 1).unwrap_or(1);
    let name = entity.and_then(|e| world.name(e)).map(String::from);
    world.resource_or_default::<Events>().events.push_back(Event { tick, kind: kind.into(), entity, name, data });
}

/// Removes and returns every buffered event, oldest first.
pub fn drain_events(world: &mut World) -> Vec<Event> {
    match world.resource_mut::<Events>() {
        Some(ev) => ev.events.drain(..).collect(),
        None => Vec::new(),
    }
}

/// System: drops events older than `keep_ticks`. Runs first in the tick.
pub fn prune_events(world: &mut World) {
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
    let ev = world.resource_or_default::<Events>();
    let horizon = tick.saturating_sub(ev.keep_ticks);
    while ev.events.front().is_some_and(|e| e.tick < horizon) {
        ev.events.pop_front();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_event_from_between_ticks_is_heard_on_the_next_tick() {
        let mut w = World::new();
        let mut s = velay_core::Schedule::new();
        s.add("listen", |w: &mut World| {
            let tick = w.resource::<Time>().map(|t| t.tick).unwrap_or(0);
            let heard = w.resource::<Events>().is_some_and(|e| e.on_tick(tick, "reply").next().is_some());
            if heard {
                emit(w, "heard", None, Value::Null);
            }
        });
        s.step(&mut w);
        emit_next(&mut w, "reply", None, Value::Null);
        s.step(&mut w);
        assert!(w.resource::<Events>().unwrap().since(0).any(|e| e.kind == "heard"));
    }
}
