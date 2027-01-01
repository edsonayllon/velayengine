//! What makes a [`ParticleEmitter`] more than a puff of dust: pictures that play, colours along a life, air that
//! swirls, pulls and whirls, a floor to bounce on, bursts out of bursts. And [`Trail`], the ribbon a thing leaves
//! behind it.

use crate::{Component, EntityId, ParticleEmitter, World};
use serde::{Deserialize, Serialize};

/// A picture on each of an emitter's particles, instead of a soft puff ([`ParticleEmitter::picture`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct ParticlePicture {
    /// Image file, relative to the project. Its colour is multiplied by the particle's, and its alpha cuts it out.
    pub texture: String,
    /// Frames across the picture: more than one of `across` and `down` makes it a sheet that plays, left to right
    /// and then down.
    pub across: u32,
    /// Frames down the picture.
    pub down: u32,
    /// Frames a second, over and over. 0 plays the sheet once over each particle's life.
    pub frames_per_second: f32,
    /// Each particle starts at a frame of its own. With `frames_per_second` 0 it keeps that one: a sheet of different
    /// leaves.
    pub any_frame: bool,
}

impl Default for ParticlePicture {
    fn default() -> Self {
        ParticlePicture { texture: String::new(), across: 1, down: 1, frames_per_second: 0.0, any_frame: false }
    }
}

/// How a particle is at one moment of its life ([`ParticleEmitter::over_life`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LifeKey {
    /// When: 0 at its birth, 1 at its end.
    pub at: f32,
    /// Its width in metres then.
    pub size: f32,
    /// Its colour (linear RGB, above 1 to glow) and opacity then.
    pub color: [f32; 4],
}

impl Default for LifeKey {
    fn default() -> Self {
        LifeKey { at: 0.0, size: 0.3, color: [1.0; 4] }
    }
}

/// Eddies in the air that carry particles about ([`ParticleEmitter::swirl`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Swirl {
    /// How fast the air goes round in them, metres per second.
    pub speed: f32,
    /// How wide an eddy is, metres. Small ones make particles jitter, large ones make them wander together.
    pub size: f32,
    /// How quickly the eddies change, in turns of their pattern every few seconds. 0 leaves them standing.
    pub change: f32,
}

impl Default for Swirl {
    fn default() -> Self {
        Swirl { speed: 0.8, size: 1.0, change: 0.3 }
    }
}

/// A place that draws particles in, pushes them off or sends them round it ([`ParticleEmitter::pulls`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Pull {
    /// Where, in the emitter's space.
    pub at: [f32; 3],
    /// How hard it draws them in, metres per second squared. Below 0 it pushes them away.
    pub strength: f32,
    /// How fast the air goes round it, metres per second, about the emitter's Y axis: a whirlwind, a drain.
    pub whirl: f32,
    /// Metres out to which it reaches, weaker towards the edge. 0 reaches everywhere alike.
    pub reach: f32,
}

impl Default for Pull {
    fn default() -> Self {
        Pull { at: [0.0; 3], strength: 4.0, whirl: 0.0, reach: 0.0 }
    }
}

/// A level floor that particles land on ([`ParticleEmitter::floor`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct ParticleFloor {
    /// World height a particle's middle stops at: the floor's own height plus about half the particle's size.
    pub height: f32,
    /// How much of its speed it keeps as it comes back up, 0 (stays down) to 1.
    pub bounce: f32,
    /// How much of its speed along the floor each landing takes, 0 (ice) to 1 (stops dead).
    pub grip: f32,
}

impl Default for ParticleFloor {
    fn default() -> Self {
        ParticleFloor { height: 0.0, bounce: 0.35, grip: 0.4 }
    }
}

/// Particles that burst into more of them on the way ([`ParticleEmitter::split`]): a firework, a spark that
/// shatters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Split {
    /// When: the share of a life gone by, 0 to 1.
    pub at: f32,
    /// How many each becomes. All of them count towards the emitter's `max`: 512 that split into 64 are 8 shells.
    pub into: u32,
    /// How fast they fly apart, between these two, metres per second.
    pub speed: [f32; 2],
    /// How much of the speed it had each keeps, 0 to 1.
    pub keep: f32,
    /// How wide each is, as a share of what it would be unsplit.
    pub size: f32,
}

impl Default for Split {
    fn default() -> Self {
        Split { at: 0.4, into: 32, speed: [2.0, 4.0], keep: 0.3, size: 0.6 }
    }
}

/// The ribbon a thing leaves in the air as it goes: the streak of a blade, a rocket's or a skater's track, a wisp
/// behind a wing. Put it on what moves, or on an empty entity held by it. The engine keeps where it has been, in
/// `points`, while the game runs; nothing is there before.
///
/// By itself it is `width` wide and always faces the camera. With `edge` it is the sheet swept by the line from the
/// entity to there: for a sword held along its Y axis, an entity at the guard and `"edge": [0, 0.9, 0]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Trail {
    /// Metres across, where it leaves the entity, and where it ends.
    pub width: [f32; 2],
    /// Seconds each bit of it lasts.
    pub seconds: f32,
    /// Colour (linear RGB, above 1 to glow) and opacity at the entity.
    pub color: [f32; 4],
    /// Colour and opacity at its far end.
    pub color_end: [f32; 4],
    /// The other end of the line that sweeps it, in the entity's space. All zeros: a ribbon that faces the camera.
    pub edge: [f32; 3],
    /// Adds its light to what is behind it, as a glow does, instead of covering it.
    pub glows: bool,
    /// Lit by the sun and the sky (smoke, dust) instead of giving its colour out itself.
    pub lit: bool,
    /// Leaving more of it. Off, what is there still fades away.
    pub on: bool,
    pub visible: bool,
    /// Where it has been, oldest first: the entity's place, the `edge`'s place, and seconds since. The engine keeps it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub points: Vec<[f32; 7]>,
}

impl Trail {
    /// The most points it keeps.
    pub const MOST: usize = 256;
}

impl Default for Trail {
    fn default() -> Self {
        Trail {
            width: [0.12, 0.0],
            seconds: 0.4,
            color: [1.0, 1.0, 1.0, 0.7],
            color_end: [1.0, 1.0, 1.0, 0.0],
            edge: [0.0; 3],
            glows: false,
            lit: false,
            on: true,
            visible: true,
            points: Vec::new(),
        }
    }
}

impl Component for Trail {
    const NAME: &'static str = "Trail";
}

/// Whether entity `e` is an emitter whose particles are copies of its own mesh ([`ParticleEmitter::solid`]), which is
/// then not drawn where the entity is.
pub fn throws_solids(world: &World, e: EntityId) -> bool {
    world.view::<ParticleEmitter>().get(e).is_some_and(|p| p.solid)
}
