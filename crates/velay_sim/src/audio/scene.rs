//! The components that set a scene for the ears: rooms that ring ([`AudioSpace`]), the mix
//! ([`AudioMix`]), music that follows the game ([`MusicScore`]) and sounds scattered around the
//! listener ([`Ambience`]), with the sums behind them.

use super::synth::Synth;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use velay_core::Component;

/// A place with an echo of its own. While the listener is inside, spatial sounds ring in it: a
/// short, bright echo for a tiled room, a long, dull one for a cave. The box is centred on the
/// entity and turns with it; where boxes meet or overlap, their echoes blend.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AudioSpace {
    /// Size of the box in meters. `[0, 0, 0]` is everywhere no other space reaches.
    pub size: [f32; 3],
    /// How far outside the box, in meters, the echo is still fading out.
    pub fade: f32,
    /// How long a sound rings on, in seconds (until it is 60 dB down): a furnished room 0.4, a
    /// hall 1.5, a cathedral 5.
    pub seconds: f32,
    /// How quickly the echo loses its brightness, 0 (tiles, stone) to 1 (carpet, curtains, snow).
    pub damping: f32,
    /// How much of the echo is heard, 0 to 1.
    pub wet: f32,
    /// A recording of a real place's echo (an impulse response: a clap or a balloon popped there),
    /// as a sound file in the project. Sounds then ring in that place, and `seconds` and `damping`
    /// aren't used. At most 8 seconds of it are.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub impulse: String,
}
impl Component for AudioSpace {
    const NAME: &'static str = "AudioSpace";
}

impl Default for AudioSpace {
    fn default() -> Self {
        AudioSpace { size: [0.0; 3], fade: 1.0, seconds: 1.2, damping: 0.3, wet: 0.3, impulse: String::new() }
    }
}

impl AudioSpace {
    pub(crate) fn everywhere(&self) -> bool {
        self.size.iter().all(|s| *s <= 0.0)
    }

    /// How much of this space is around `p`, a point given from its middle, in meters.
    pub(crate) fn around(&self, p: Vec3) -> f32 {
        if self.everywhere() {
            return 1.0;
        }
        let out = (p.abs() - Vec3::from_array(self.size) * 0.5).max(Vec3::ZERO).length();
        if out <= 0.0 { 1.0 } else { 1.0 - ease(out / self.fade.max(1e-3)) }
    }
}

/// The echo where the listener is, blended from the spaces around it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Echoing {
    pub wet: f32,
    pub seconds: f32,
    pub damping: f32,
    /// The recording that rings the most, if any does.
    pub impulse: String,
    /// How much of the echo is that recording's, 0 to 1.
    pub recorded: f32,
}

/// A smooth rise from 0 at 0 to 1 at 1.
fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Blends `spaces`, each with how much of it is around the listener. Only one recording rings at a
/// time; the one that does already, `ringing`, stays until another is clearly stronger, so standing
/// in a doorway doesn't switch them back and forth.
pub(crate) fn blend<'a>(spaces: impl Iterator<Item = (&'a AudioSpace, f32)> + Clone, ringing: &str) -> Echoing {
    let inside: f32 = spaces.clone().filter(|(s, _)| !s.everywhere()).map(|(_, w)| w).sum();
    // The space that is everywhere fills what the boxes leave.
    let weight = move |s: &AudioSpace, w: f32| {
        if s.everywhere() { (1.0 - inside).max(0.0) } else { w / inside.max(1.0) }
    };
    let mut out = Echoing::default();
    let (mut made, mut total, mut most, mut stand_in) = (0.0, 0.0, 0.0, 0.0);
    let mut open = false;
    for (s, w) in spaces {
        if s.everywhere() && std::mem::replace(&mut open, true) {
            continue; // one place can't be everywhere twice
        }
        let share = weight(s, w) * s.wet.clamp(0.0, 1.0);
        if share <= 0.0 {
            continue;
        }
        total += share;
        stand_in += share * s.seconds.clamp(0.05, 30.0);
        if s.impulse.is_empty() {
            made += share;
            out.seconds += share * s.seconds.clamp(0.05, 30.0);
            out.damping += share * s.damping.clamp(0.0, 1.0);
        } else {
            let pull = if s.impulse == ringing { share * 1.3 } else { share };
            if pull > most {
                (most, out.impulse) = (pull, s.impulse.clone());
            }
        }
    }
    if made > 0.0 {
        out.seconds /= made;
        out.damping /= made;
    } else if total > 0.0 {
        out.seconds = stand_in / total;
    }
    if total > 0.0 {
        out.wet = total;
        out.recorded = (total - made) / total;
    }
    out
}

/// The feedback with which kira's reverb rings for `seconds`: its eight loops are 31 ms long on
/// average, and each turn round one must lose its part of the 60 dB.
pub(crate) fn feedback(seconds: f32) -> f64 {
    10f64.powf(-3.0 * 0.031 / seconds.max(0.05) as f64).min(0.985)
}

/// How loud each group of sounds is. Put one in the world; a source joins a group by its `bus`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AudioMix {
    /// Volume of everything, 1 = as it is, 0 = silent.
    pub volume: f32,
    /// The groups, by the name sources give in `bus` (e.g. `music`, `voice`, `effects`).
    pub buses: BTreeMap<String, AudioBus>,
}
impl Component for AudioMix {
    const NAME: &'static str = "AudioMix";
}

impl Default for AudioMix {
    fn default() -> Self {
        AudioMix { volume: 1.0, buses: BTreeMap::new() }
    }
}

/// One group of sounds in an [`AudioMix`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AudioBus {
    /// Volume of the group, 1 = as it is, 0 = silent.
    pub volume: f32,
    /// Make way for this other group: while anything on it plays, this one sinks to `duck_to`.
    /// Music with `duck_for: "voice"` lets people be heard.
    pub duck_for: String,
    /// What is left of this group while it makes way, 0 to 1.
    pub duck_to: f32,
    /// How long it takes to sink and to come back, in seconds.
    pub duck_seconds: f32,
}

impl Default for AudioBus {
    fn default() -> Self {
        AudioBus { volume: 1.0, duck_for: String::new(), duck_to: 0.3, duck_seconds: 0.4 }
    }
}

/// Music in layers that start together and stay in time while the game brings them in and out:
/// strings always, drums when danger is near, brass in the fight. Set `intensity` as the game
/// goes. The files should be equally long loops. Giving it other files starts it again from the
/// top, the old ones fading out.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct MusicScore {
    /// The recordings that make up the piece, all played at once.
    pub layers: Vec<MusicLayer>,
    /// How much is going on, 0 to 1: which layers are heard.
    pub intensity: f32,
    /// Seconds a layer takes to come in or go out, and the whole piece to end.
    pub fade: f32,
    /// Volume of the piece.
    pub volume: f32,
    /// Set false to fade the piece out; true again starts it from the top.
    pub playing: bool,
    /// The group in `AudioMix` it belongs to.
    pub bus: String,
    /// Read the files from disk as they play (see `AudioSource`): right for music, which is long.
    pub stream: bool,
}
impl Component for MusicScore {
    const NAME: &'static str = "MusicScore";
}

impl Default for MusicScore {
    fn default() -> Self {
        MusicScore {
            layers: Vec::new(),
            intensity: 0.0,
            fade: 2.0,
            volume: 1.0,
            playing: true,
            bus: "music".into(),
            stream: true,
        }
    }
}

/// One recording in a [`MusicScore`], and the intensities at which it is heard.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct MusicLayer {
    /// Sound file, relative to the project root.
    pub asset: String,
    /// A made sound instead of a file, used when `asset` is empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub synth: Option<Synth>,
    /// Volume when it is heard in full.
    pub volume: f32,
    /// The intensity from which it is heard; 0 = always, from below.
    pub from: f32,
    /// The intensity up to which it is heard; 1 = always, above.
    pub to: f32,
}

impl Default for MusicLayer {
    fn default() -> Self {
        MusicLayer { asset: String::new(), synth: None, volume: 1.0, from: 0.0, to: 1.0 }
    }
}

impl MusicLayer {
    /// How loud this layer should be at `intensity`: it comes in over the tenth below `from` and
    /// goes over the tenth above `to`.
    pub(crate) fn level(&self, intensity: f32) -> f32 {
        const EDGE: f32 = 0.1;
        let x = intensity.clamp(0.0, 1.0);
        let up = if self.from <= 0.0 { 1.0 } else { ((x - self.from) / EDGE + 1.0).clamp(0.0, 1.0) };
        let down = if self.to >= 1.0 { 1.0 } else { ((self.to - x) / EDGE + 1.0).clamp(0.0, 1.0) };
        up.min(down) * self.volume.max(0.0)
    }
}

/// Sounds that come now and then from somewhere around the listener: birds, drips, distant
/// thunder, creaking timber. For a steady bed (wind, a crowd) use a looping `AudioSource` as well.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Ambience {
    /// Sound files to pick from, relative to the project root. The same one never comes twice in
    /// a row while there is another.
    pub sounds: Vec<String>,
    /// Made sounds to pick from as well.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub synths: Vec<Synth>,
    /// Shortest and longest wait between two of them, in seconds.
    pub every: [f32; 2],
    /// Nearest and farthest they come from, in meters.
    pub distance: [f32; 2],
    /// Lowest and highest they come from, in meters above the listener.
    pub height: [f32; 2],
    /// Volume.
    pub volume: f32,
    /// How much the pitch differs from one to the next: 0.1 is up to 10% either way.
    pub vary: f32,
    /// The box, centred on this entity, in which they are heard, in meters. `[0, 0, 0]` is
    /// everywhere.
    pub size: [f32; 3],
    /// The group in `AudioMix` they belong to.
    pub bus: String,
}
impl Component for Ambience {
    const NAME: &'static str = "Ambience";
}

impl Default for Ambience {
    fn default() -> Self {
        Ambience {
            sounds: Vec::new(),
            synths: Vec::new(),
            every: [4.0, 12.0],
            distance: [6.0, 20.0],
            height: [0.0, 5.0],
            volume: 0.6,
            vary: 0.08,
            size: [0.0; 3],
            bus: String::new(),
        }
    }
}

/// How fast a sound plays when it comes nearer or goes away at `speed` meters a second (positive
/// is away): the Doppler effect, `strength` times as strong as it is.
pub(crate) fn doppler(speed: f32, strength: f32) -> f32 {
    let away = (speed * strength).clamp(-super::effects::SOUND * 0.5, super::effects::SOUND);
    super::effects::SOUND / (super::effects::SOUND + away)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn room(size: f32, seconds: f32) -> AudioSpace {
        AudioSpace { size: [size; 3], seconds, ..Default::default() }
    }

    #[test]
    fn a_space_fades_out_past_its_walls() {
        let r = AudioSpace { fade: 2.0, ..room(4.0, 1.0) };
        assert_eq!(r.around(Vec3::ZERO), 1.0);
        assert_eq!(r.around(Vec3::new(1.9, -1.9, 0.0)), 1.0);
        assert!((r.around(Vec3::new(3.0, 0.0, 0.0)) - 0.5).abs() < 1e-5);
        assert_eq!(r.around(Vec3::new(4.5, 0.0, 0.0)), 0.0);
    }

    #[test]
    fn spaces_blend_and_the_open_fills_what_they_leave() {
        let (open, cave) = (AudioSpace { wet: 0.1, seconds: 0.5, ..Default::default() }, room(4.0, 4.0));
        let out = blend([(&open, 1.0), (&cave, 0.0)].into_iter(), "");
        assert_eq!((out.wet, out.seconds), (0.1, 0.5));
        let within = blend([(&open, 1.0), (&cave, 1.0)].into_iter(), "");
        assert_eq!((within.wet, within.seconds), (0.3, 4.0));
        let door = blend([(&open, 1.0), (&cave, 0.5)].into_iter(), "");
        assert!(door.wet > 0.1 && door.wet < 0.3 && door.seconds > 0.5 && door.seconds < 4.0);
        assert_eq!(blend([].into_iter(), "").wet, 0.0);
    }

    #[test]
    fn a_recorded_echo_shares_with_a_made_one() {
        let hall = AudioSpace { impulse: "assets/hall.wav".into(), ..room(4.0, 1.0) };
        let cave = room(4.0, 3.0);
        let b = blend([(&hall, 1.0), (&cave, 1.0)].into_iter(), "");
        assert_eq!((b.impulse.as_str(), b.recorded), ("assets/hall.wav", 0.5));
        assert_eq!(b.seconds, 3.0);
        // The one that rings stays until another is clearly stronger.
        let yard = AudioSpace { impulse: "assets/yard.wav".into(), ..room(4.0, 1.0) };
        let door = |yards: f32, ringing: &str| {
            blend([(&hall, 0.5), (&yard, yards)].into_iter(), ringing).impulse.contains("yard")
        };
        assert!(!door(0.55, "assets/hall.wav") && door(0.55, "assets/yard.wav") && door(0.8, "assets/hall.wav"));
    }

    #[test]
    fn a_longer_echo_feeds_back_more_and_never_forever() {
        assert!(feedback(0.4) < feedback(1.5));
        assert!(feedback(1e9) < 1.0);
    }

    #[test]
    fn a_layer_is_heard_between_its_intensities() {
        let l = MusicLayer { from: 0.4, to: 0.7, volume: 0.5, ..Default::default() };
        assert_eq!([0.0, 0.4, 0.6, 0.7, 1.0].map(|x| l.level(x)), [0.0, 0.5, 0.5, 0.5, 0.0]);
        assert!(l.level(0.35) > 0.0 && l.level(0.35) < 0.5);
        assert_eq!(MusicLayer::default().level(0.0), 1.0);
        assert_eq!(MusicLayer::default().level(1.0), 1.0);
    }

    #[test]
    fn a_passing_sound_drops_in_pitch() {
        assert!(doppler(-30.0, 1.0) > 1.08 && doppler(30.0, 1.0) < 0.93);
        assert_eq!(doppler(0.0, 1.0), 1.0);
        assert!(doppler(-1e9, 1.0) <= 2.0);
    }
}
