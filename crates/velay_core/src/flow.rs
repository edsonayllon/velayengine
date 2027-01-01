//! Smoke and fire ([`Smoke`]) and water that pours and splashes ([`Liquid`]): what the simulation works out
//! cell by cell and drop by drop. The simulation moves them; here is what they are asked for with and what
//! is kept of them.

use crate::mesh::MeshData;
use crate::{Component, World};
use base64::Engine as _;
use glam::Vec3;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::sync::Arc;

/// Numbers the simulation keeps from tick to tick, saved as text (base64, little-endian).
#[derive(Clone, Debug, PartialEq)]
pub struct Packed<T>(pub Arc<Vec<T>>);

impl<T> Default for Packed<T> {
    fn default() -> Self {
        Packed(Arc::new(Vec::new()))
    }
}

/// A number that can be [`Packed`].
pub trait Pack: Copy {
    /// Its bytes, little-endian, added to `out`.
    fn put(self, out: &mut Vec<u8>);
    /// All of them back. What is left over at the end is dropped.
    fn all(bytes: &[u8]) -> Vec<Self>;
}

impl Pack for u16 {
    fn put(self, out: &mut Vec<u8>) {
        out.extend(self.to_le_bytes());
    }
    fn all(bytes: &[u8]) -> Vec<Self> {
        bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect()
    }
}

impl Pack for f32 {
    fn put(self, out: &mut Vec<u8>) {
        out.extend(self.to_le_bytes());
    }
    fn all(bytes: &[u8]) -> Vec<Self> {
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }
}

impl<T: Pack> Serialize for Packed<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(self.0.len() * std::mem::size_of::<T>());
        self.0.iter().for_each(|v| v.put(&mut bytes));
        s.serialize_str(&base64::engine::general_purpose::STANDARD_NO_PAD.encode(bytes))
    }
}

impl<'de, T: Pack> Deserialize<'de> for Packed<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        let bytes = base64::engine::general_purpose::STANDARD_NO_PAD.decode(text).map_err(serde::de::Error::custom)?;
        Ok(Packed(Arc::new(T::all(&bytes))))
    }
}

/// A place that smoke and heat come out of, in the space of its [`Smoke`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct SmokeSource {
    /// Its middle, metres from the entity (which stands in the middle of the floor of its box).
    pub at: [f32; 3],
    /// Metres. Less than a cell (`detail`) counts as one.
    pub radius: f32,
    /// How thick the smoke is where it comes out, 0 to 1.
    pub smoke: f32,
    /// How hot it is there, 0 to 1. Heat makes it rise, and burn where the smoke has `fire`.
    pub heat: f32,
    /// How fast it is blown out, in metres a second: a jet of steam, a flame thrower.
    pub push: [f32; 3],
    /// How much it flickers, 0 to 1: a fire's flames lick and break off.
    pub flicker: f32,
}

impl Default for SmokeSource {
    fn default() -> Self {
        SmokeSource { at: [0.0, 0.15, 0.0], radius: 0.2, smoke: 1.0, heat: 1.0, push: [0.0; 3], flicker: 0.5 }
    }
}

/// Smoke and fire that move as gas does: they rise with their heat, curl, blow with the wind, part round
/// colliders and pile up under a roof, and things that move through them drag them along. Worked out in a
/// box of cells that stands on the entity and turns with it. It is lit by the sun (in the shadows of
/// things, and in its own) and the sky, and with `fire` gives off light of its own.
///
/// A camp fire: `{"fire": 1}`, with a warm, flickering point `Light` beside it, as it lights nothing round it
/// itself. Steam: `{"color": [1, 1, 1], "thickness": 2, "fades": 1.2}`. It costs by its cells
/// (`size` / `detail`): the default some 6000, a millisecond or two a tick. Have few of them; for a
/// chimney far off, a `ParticleEmitter` does. (With one in the world, the sun's shadows come from shadow maps also
/// where `Environment.ray_tracing` would trace them.)
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Smoke {
    /// The box it can be in, in metres. The entity is in the middle of its floor. What gets to a side is gone.
    pub size: [f32; 3],
    /// How large a cell is, in metres. Halving it costs eight times as much. (Made larger where there would be
    /// more than 48 000 cells.)
    pub detail: f32,
    /// Where it comes from. Empty: one source over the middle of the floor.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SmokeSource>,
    /// Whether the sources give any now. What is in the air stays and fades.
    pub on: bool,
    /// How strongly heat lifts it.
    pub rise: f32,
    /// How much it curls, 0 to 1.
    pub swirl: f32,
    /// How much of its heat is gone in a second: 1 loses about two thirds.
    pub cools: f32,
    /// How much of the smoke is gone in a second, likewise.
    pub fades: f32,
    /// How much of `Environment.wind` it feels: at 1, a third of a metre a second for each `strength`.
    pub wind: f32,
    pub color: [f32; 3],
    /// How much a metre of the thickest smoke hides: at 3 about a twentieth of what is behind comes through.
    pub thickness: f32,
    /// How brightly what is hot burns. 0: no fire.
    pub fire: f32,
    /// The colour of the flames, which are paler where they are hotter.
    pub fire_color: [f32; 3],
    pub visible: bool,
}

impl Component for Smoke {
    const NAME: &'static str = "Smoke";
}

impl Default for Smoke {
    fn default() -> Self {
        Smoke {
            size: [2.0, 3.0, 2.0],
            detail: 0.125,
            sources: Vec::new(),
            on: true,
            rise: 1.0,
            swirl: 0.5,
            cools: 1.0,
            fades: 0.35,
            wind: 1.0,
            color: [0.35, 0.34, 0.33],
            thickness: 10.0,
            fire: 0.0,
            fire_color: [1.0, 0.2, 0.025],
            visible: true,
        }
    }
}

impl Smoke {
    /// The most cells one is worked out in.
    pub const MOST: u32 = 48_000;

    /// How many cells it has each way, at least four.
    pub fn cells(&self) -> [u32; 3] {
        let size = self.size.map(|s| if s.is_finite() { s.clamp(0.01, 1000.0) } else { 1.0 });
        let mut cell = if self.detail.is_finite() { self.detail.max(1e-3) } else { 0.125 };
        loop {
            // (No more in a row than any GPU has room for in a picture.)
            let n = size.map(|s| ((s / cell).round() as u32).clamp(4, 512));
            if n.iter().map(|n| *n as u64).product::<u64>() <= Self::MOST as u64 {
                return n;
            }
            cell *= 1.05;
        }
    }
}

/// What is in each cell of a [`Smoke`]'s box now. Kept by the simulation; take it away to clear the air.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct SmokeState {
    pub cells: [u32; 3],
    /// For each cell, x first, then y, then z: smoke, heat (65535 is 1) and its speed along the box's three
    /// sides (32768 is none, a step of 1 is a millimetre a second).
    #[schemars(with = "String")]
    pub air: Packed<u16>,
    /// Where the box stood with it.
    pub placed: [f32; 3],
    /// Ticks since it began, which its flicker goes by.
    pub ticks: u32,
}

impl Component for SmokeState {
    const NAME: &'static str = "SmokeState";
}

impl SmokeState {
    /// Numbers a cell.
    pub const WIDE: usize = 5;

    /// Whether there is as much in it as its cells need.
    pub fn is_whole(&self) -> bool {
        // (It may have been written by hand: no row longer than `Smoke::cells` makes them.)
        if self.cells.iter().any(|n| *n == 0 || *n > 512) {
            return false;
        }
        let n = self.cells.iter().map(|n| *n as usize).product::<usize>();
        n <= Smoke::MOST as usize && self.air.0.len() == n * Self::WIDE
    }
}

/// A place that a [`Liquid`] pours from, in its space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Pour {
    /// Metres from the entity (which stands in the middle of the floor of its box), scaled with it.
    pub at: [f32; 3],
    /// How wide the stream is, in metres.
    pub radius: f32,
    /// How fast it comes out, in metres a second.
    pub push: [f32; 3],
}

impl Default for Pour {
    fn default() -> Self {
        Pour { at: [0.0, 1.0, 0.0], radius: 0.08, push: [0.0, -1.0, 0.0] }
    }
}

/// Water (or honey, or lava) that pours, splashes, sloshes and settles, drop by drop, and runs round and into
/// colliders. The entity draws it as one smooth surface with its `MeshRenderer`'s material; for water:
/// `{"base_color": [0.8, 0.93, 1, 1], "roughness": 0.02, "surface": {"glass": {"clear": 1, "bend": 1.33}}}`.
///
/// It is kept in a box that stands on the entity and moves with it: a tank that is tipped or shaken sloshes.
/// For a glass, a basin, a burst pipe or a small pool; a lake or the sea is a `WaterBody`. It pushes
/// nothing: things don't float in it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Liquid {
    /// The box it can be in, in metres.
    pub size: [f32; 3],
    /// How high the box is filled to begin with, as a share of its height.
    pub fill: f32,
    /// How far apart its drops are, in metres: the smallest splash there can be. Halving it takes eight times
    /// as many. (Made larger where the box, as far as it is filled, or to the top where something pours into it,
    /// would take more than `most` of them.)
    pub detail: f32,
    /// The most drops there may be, up to 6000. Each thousand costs some three milliseconds
    /// a tick while any of it moves, and nothing at rest.
    pub most: u32,
    /// What pours into it, until there are `most`; then the oldest are poured anew.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pours: Vec<Pour>,
    /// Whether they pour now.
    pub on: bool,
    /// Whether the sides of the box hold it. Off, what gets past them is gone.
    pub walls: bool,
    /// 0 water, 0.5 oil, 1 honey.
    pub thick: f32,
    /// Multiplies gravity for it.
    pub gravity_scale: f32,
}

impl Component for Liquid {
    const NAME: &'static str = "Liquid";
}

impl Default for Liquid {
    fn default() -> Self {
        Liquid {
            size: [1.0, 1.0, 1.0],
            fill: 0.4,
            detail: 0.08,
            most: 3000,
            pours: Vec::new(),
            on: true,
            walls: true,
            thick: 0.0,
            gravity_scale: 1.0,
        }
    }
}

impl Liquid {
    /// The most drops one may have.
    pub const MOST: u32 = 6000;

    /// How far apart its drops are at rest, and how many there may be.
    pub fn drops(&self) -> (f32, usize) {
        let most = self.most.clamp(1, Self::MOST);
        let size = self.size.map(|s| if s.is_finite() { s.clamp(0.01, 1000.0) } else { 1.0 });
        // (What is poured into may come to be full.)
        let full = !self.pours.is_empty() && self.walls;
        let fill = if full {
            1.0
        } else if self.fill.is_finite() {
            self.fill.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut apart = if self.detail.is_finite() { self.detail.max(1e-3) } else { 0.08 };
        // (No drop is wider than the box.)
        let least = size.iter().copied().fold(f32::MAX, f32::min);
        apart = apart.min(least);
        let whole = size[0] * size[1] * size[2] * fill;
        while whole / (apart * apart * apart) > most as f32 {
            apart *= 1.02;
        }
        (apart, most as usize)
    }
}

impl Liquid {
    /// The box as far as it is filled to begin with: what is drawn of it before anything has moved.
    pub fn laid_out(&self) -> MeshData {
        let [x, y, z] = self.size.map(|s| if s.is_finite() { s.clamp(0.01, 1000.0) } else { 1.0 });
        let high = if self.fill.is_finite() { y * self.fill.clamp(0.0, 1.0) } else { 0.0 };
        if high <= 0.0 {
            return MeshData::default();
        }
        let mut m = crate::mesh::cube(Vec3::new(x, high, z));
        m.positions.iter_mut().for_each(|p| p[1] += high * 0.5);
        m
    }
}

/// Where each drop of a [`Liquid`] is and how it moves, in the world. Kept by the simulation; take it away
/// to have it begin anew.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LiquidState {
    /// x, y and z of each.
    #[schemars(with = "String")]
    pub at: Packed<f32>,
    #[schemars(with = "String")]
    pub going: Packed<f32>,
    /// Where the box stood with them: a place, a rotation as `[x, y, z, w]` and a scale.
    pub placed: [f32; 3],
    pub turned: [f32; 4],
    pub scaled: [f32; 3],
    /// How far apart they were when they were made.
    pub apart: f32,
    /// How much of a drop each source has yet to pour, and which drop is the next to be poured anew.
    pub owed: Vec<f32>,
    pub next: u32,
}

impl Component for LiquidState {
    const NAME: &'static str = "LiquidState";
}

pub(crate) fn register(w: &mut World) {
    w.register::<Smoke>();
    w.register::<SmokeState>();
    w.register::<Liquid>();
    w.register::<LiquidState>();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_kept_comes_back_as_it_was() {
        let s = SmokeState {
            cells: [1, 1, 2],
            air: Packed(Arc::new((0..10).map(|i| i * 6553).collect())),
            ..Default::default()
        };
        assert!(s.is_whole());
        assert!(!SmokeState { cells: [u32::MAX; 3], ..s.clone() }.is_whole());
        let back: SmokeState = serde_json::from_value(serde_json::to_value(&s).unwrap()).unwrap();
        assert_eq!(s, back);
        let l = LiquidState { at: Packed(Arc::new(vec![0.1, -2.5, f32::MIN_POSITIVE])), ..Default::default() };
        let back: LiquidState = serde_json::from_value(serde_json::to_value(&l).unwrap()).unwrap();
        assert_eq!(l, back);
        assert!(serde_json::from_value::<LiquidState>(serde_json::json!({"at": "no such text!"})).is_err());
    }

    #[test]
    fn there_are_never_too_many() {
        let big = Smoke { size: [50.0, 80.0, 50.0], detail: 0.01, ..Default::default() };
        let n = big.cells();
        assert!(n.iter().product::<u32>() <= Smoke::MOST && n[1] > n[0], "{n:?}");
        let odd = Smoke { size: [f32::NAN, 0.0, f32::INFINITY], detail: 0.0, ..Default::default() };
        assert!(odd.cells().iter().product::<u32>() <= Smoke::MOST);
        let pool = Liquid { size: [4.0, 1.0, 4.0], fill: 1.0, detail: 0.01, ..Default::default() };
        let (apart, most) = pool.drops();
        assert!(16.0 / apart.powi(3) <= most as f32);
    }
}
