//! Several players in one world: which entity is whose, and what each of them is pressing.
//!
//! A game for one player reads the `Input` resource. In a game for several, each player's entity
//! carries a [`PlayerSlot`] and the host of the game (netplay, or a split screen) gives every
//! player's input in [`PlayerInputs`]. `CharacterController` and `FollowCamera` read the input of
//! the player they belong to; a game's own systems ask [`player_input`].

pub use crate::character::camera_yaw;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use velay_core::{Component, EntityId, Input, World};

/// Says which player this entity belongs to. Put it on each player's character, and on whatever
/// else one player alone controls. Entities without one answer to the shared `Input`, which is
/// player 0 when nobody else plays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct PlayerSlot {
    /// The player's number, from 0. In a network match 0 is the host.
    pub index: u8,
}
impl Component for PlayerSlot {
    const NAME: &'static str = "PlayerSlot";
}

/// What each player is pressing this tick, by player number, while several play. A resource, given
/// before each tick by whoever runs the game.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerInputs {
    pub inputs: Vec<Input>,
    /// Which players are still in the game. One who has left presses nothing.
    pub present: Vec<bool>,
}

/// Player `index`'s input this tick. When nobody has given [`PlayerInputs`] one person is playing:
/// they are player 0, and the others press nothing.
pub fn player_input(world: &World, index: u8) -> Cow<'_, Input> {
    let found = match world.resource::<PlayerInputs>() {
        Some(p) => p.inputs.get(index as usize),
        None if index == 0 => world.resource::<Input>(),
        None => None,
    };
    found.map_or_else(|| Cow::Owned(Input::default()), Cow::Borrowed)
}

/// The input that moves `e`: its player's, or `shared` when it is nobody's in particular.
pub(crate) fn input_of<'a>(world: &'a World, e: EntityId, shared: &'a Input) -> Cow<'a, Input> {
    match world.view::<PlayerSlot>().get(e) {
        Some(slot) => player_input(world, slot.index),
        None => Cow::Borrowed(shared),
    }
}

/// Registers [`PlayerSlot`], and says which of the sim's resources a rollback has to put back.
pub(crate) fn setup(world: &mut World) {
    world.register::<PlayerSlot>();
    world.keep_on_rollback::<velay_core::Time>();
    world.keep_on_rollback::<crate::Events>();
    world.keep_on_rollback::<crate::PhysicsState>();
}
