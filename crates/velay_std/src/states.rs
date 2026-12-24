//! Which animation plays when ([`AnimationStates`]): states, and the conditions that lead from one
//! to another. The game sets numbers and sends events; the graph picks the clips.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use velay_core::{Component, EntityId, Time, World};
use velay_forge::{Animator, PoseCarry};

/// A state machine over an `Animator`'s clips. It takes the choice of clips over from the ground
/// speed: `{"AnimationStates": {"state": "idle", "states": {"idle": {"clip": "idle"}, "run": {"clip":
/// "run"}, "hit": {"clip": "hit", "then": "idle"}}, "transitions": [{"from": "idle", "to": "run",
/// "when": [{"param": "speed", "above": 0.2}]}, {"to": "hit", "event": "damaged"}]}}`.
///
/// Every state change emits an `animation_state` event ({from, to}) and keeps the figure's
/// momentum, so an attack can be cut short at any moment without a jump.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AnimationStates {
    /// The state it is in. Setting it goes there at once. (Until a name that isn't in `states` is
    /// put right, `error` says so and the state before goes on.)
    pub state: String,
    /// The states, by name.
    pub states: BTreeMap<String, AnimationState>,
    /// What leads from one to another. The first in the list whose conditions hold is taken.
    pub transitions: Vec<Transition>,
    /// Numbers the game sets for the conditions. The engine fills in `speed` (over the ground,
    /// m/s), `grounded` (1 or 0) and `rising` (m/s, upward) itself.
    pub params: BTreeMap<String, f32>,
    /// Seconds in this state. Kept by the engine.
    pub elapsed: f32,
    /// The state whose clip is playing. Kept by the engine.
    pub playing: String,
    /// The tick up to which events have been heard, and how many of that tick's. Kept by the engine.
    #[serde(skip_serializing_if = "is_new")]
    pub heard: (u64, usize),
    /// What is wrong with the graph, if something is (no such state).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn is_new(v: &(u64, usize)) -> bool {
    *v == (0, 0)
}

impl Component for AnimationStates {
    const NAME: &'static str = "AnimationStates";
}

/// One state of an [`AnimationStates`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AnimationState {
    /// The clip it plays.
    pub clip: String,
    /// Playback rate.
    pub speed: f32,
    /// Whether the clip starts again when it ends. Unset, as the clip itself says; one from another
    /// tool plays once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub looping: Option<bool>,
    /// The state that follows when the clip has ended.
    pub then: String,
    /// Seconds to come into this state, where the transition doesn't say.
    pub blend: f32,
}

impl Default for AnimationState {
    fn default() -> Self {
        AnimationState { clip: String::new(), speed: 1.0, looping: None, then: String::new(), blend: 0.2 }
    }
}

/// A way from one state of an [`AnimationStates`] to another.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Transition {
    /// The state it leads from; empty is any other than `to`. From a state to itself starts it
    /// again (on an `event`, or `after` a time).
    pub from: String,
    /// The state it leads to.
    pub to: String,
    /// All of these must hold.
    pub when: Vec<Condition>,
    /// An event on this entity that must have happened this tick (e.g. `damaged`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub event: String,
    /// Not before this many seconds in the state: how soon an attack may be cancelled.
    pub after: f32,
    /// Not after this many: how late a combo may go on. 0 is no limit.
    pub before: f32,
    /// Seconds to blend; without it the state's own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend: Option<f32>,
}

/// One condition of a [`Transition`], on a number in `params`. A number nobody set is 0.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Condition {
    pub param: String,
    /// Holds while the number is greater than this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub above: Option<f32>,
    /// Holds while the number is less than this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub below: Option<f32>,
}

impl Condition {
    fn holds(&self, params: &BTreeMap<String, f32>) -> bool {
        let v = params.get(&self.param).copied().unwrap_or(0.0);
        self.above.is_none_or(|a| v > a) && self.below.is_none_or(|b| v < b)
    }
}

impl AnimationStates {
    /// The state to go to now and in how many seconds, if there is one.
    fn next(&self, heard: &dyn Fn(&str) -> bool, clip_ended: bool) -> Option<(String, Option<f32>)> {
        let way = self.transitions.iter().find(|t| {
            (t.from == self.playing || (t.from.is_empty() && t.to != self.playing))
                // One that asks for nothing would leave the state as soon as it is entered, and one
                // that starts its own state again on a number would never let it go on.
                && ((!t.when.is_empty() && t.to != self.playing) || !t.event.is_empty() || t.after > 0.0)
                && self.elapsed >= t.after
                && (t.before <= 0.0 || self.elapsed <= t.before)
                && t.when.iter().all(|c| c.holds(&self.params))
                && (t.event.is_empty() || heard(&t.event))
        });
        if let Some(t) = way {
            return Some((t.to.clone(), t.blend));
        }
        let then = &self.states.get(&self.playing)?.then;
        (clip_ended && !then.is_empty()).then(|| (then.clone(), None))
    }
}

/// System: moves every [`AnimationStates`] on and has its `Animator` play the state it is in.
/// `speeds` are the figures' speeds over the ground.
pub(crate) fn play_states(world: &mut World, speeds: &BTreeMap<EntityId, f32>) {
    // (Held still by a hit stop, it hears afterwards what happened meanwhile.)
    if world.view::<AnimationStates>().is_empty() || velay_core::held_still(world) {
        return;
    }
    let (dt, tick) = world.resource::<Time>().map_or((1.0 / 60.0, 0), |t| (t.dt, t.tick));
    let mut ids = world.view::<AnimationStates>().entities().to_vec();
    ids.sort_unstable();
    for e in ids {
        let mut s = world.get::<AnimationStates>(e).expect("listed");
        let Some(mut a) = world.get::<Animator>(e) else { continue };
        if let Some(v) = speeds.get(&e) {
            s.params.insert("speed".into(), *v);
        }
        if let Some(c) = world.get::<velay_sim::CharacterState>(e) {
            s.params.insert("grounded".into(), if c.grounded { 1.0 } else { 0.0 });
            s.params.insert("rising".into(), c.velocity[1]);
        }
        s.error = None;
        s.elapsed += dt;
        let (fresh, seen) = match world.resource::<velay_sim::Events>() {
            Some(ev) => ev.unheard(s.heard.0, s.heard.1, tick),
            None => (Vec::new(), 0),
        };
        s.heard = (tick, seen);
        let known = |s: &AnimationStates| s.states.contains_key(&s.state);
        // Sent by the game, or led on by the graph.
        let mut go = (s.playing != s.state && known(&s)).then_some(None);
        if go.is_none() && !s.playing.is_empty() {
            let heard = |kind: &str| fresh.iter().any(|x| x.kind == kind && x.entity == Some(e));
            if let Some((to, blend)) = s.next(&heard, a.finished) {
                s.state = to;
                go = known(&s).then_some(blend);
            }
        }
        if !known(&s) && !s.states.is_empty() {
            let all: Vec<_> = s.states.keys().collect();
            s.error = Some(format!("no state {:?} to be in; there are {all:?}", s.state));
        }
        if let Some(blend) = go {
            let new = &s.states[&s.state];
            // The first state starts as it is; there is nothing to come from.
            let over = if s.playing.is_empty() { 0.0 } else { blend.unwrap_or(new.blend).max(0.0) };
            (a.clip, a.time, a.finished) = (new.clip.clone(), 0.0, false);
            (a.blend_to, a.mix, a.mix_weight) = (None, None, 0.0);
            let from = std::mem::replace(&mut s.playing, s.state.clone());
            s.elapsed = 0.0;
            if over > 0.0 {
                world.insert(e, PoseCarry { over, ..Default::default() });
            }
            let data = serde_json::json!({"from": from, "to": s.state});
            velay_sim::emit(world, "animation_state", Some(e), data);
        }
        if let Some(now) = s.states.get(&s.playing) {
            (a.speed, a.looping) = (now.speed, now.looping);
        }
        world.insert(e, a);
        world.insert(e, s);
    }
}
