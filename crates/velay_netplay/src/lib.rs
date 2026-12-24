//! Multiplayer: a match between players on different machines, with input prediction and rollback.
//!
//! Every machine runs the same deterministic simulation and the players send each other only what
//! they press. A tick never waits for the network: input that hasn't arrived is guessed, and when
//! the guess was wrong the world goes back and runs again with the real one ([`Rollback`]). So a
//! player's own moves answer at once, everyone sees the same game, and a match costs a few
//! kilobytes a second however much is going on in it.
//!
//! - Give each player's character a `PlayerSlot {index}`. The character controller and the follow
//!   camera then answer to that player; a game's own systems ask `velay_sim::player_input`.
//! - Start a match with the `netplay_host` and `netplay_join` events ([`Netplay`] lists them), or
//!   `velay play --host` and `velay play --join ADDRESS`.
//! - Try it without a second machine with `velay netplay`: it plays a match between pretend players
//!   over a pretend network ([`trial`]) and names whatever the machines disagree on.
//!
//! What a game has to keep to: its systems change the world only through components, or through
//! resources named with `World::keep_on_rollback`, and draw nothing from the clock, the disk, the
//! order of a hash map or a random number that isn't part of the world. Nobody's machine is trusted
//! with the result, but each knows all there is to know: a rollback game can't hide anything from
//! a player who looks into its memory.

mod link;
mod pressed;
mod rollback;
mod session;
mod stage;
pub mod trial;
mod wire;

pub use link::{Link, PretendLink, PretendNet, UdpLink, Weather};
pub use pressed::Pressed;
pub use rollback::{Rollback, RollbackStats};
pub use session::{Netplay, PORT, Rules, Status};
pub use stage::seat_players;
