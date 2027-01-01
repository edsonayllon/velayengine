//! Sounds made from numbers ([`Synth`]): a coin, a laser, a door's thud, a wind that never repeats
//! audibly. A game can be heard before anyone has recorded anything, and an agent can write a
//! sound the way it writes a shape.

use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Samples a second of every made sound.
pub(crate) const RATE: u32 = 48_000;
/// The longest sound that is made, in seconds.
const LONGEST: f32 = 30.0;
/// How loud a made sound is at volume 1: a wave at full scale is far louder than a recording,
/// whose peaks alone reach it.
const LEVEL: f32 = 0.4;

/// The shape of a [`Synth`]'s tone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Wave {
    /// Round and pure: bells, beeps, thuds when it falls.
    #[default]
    Sine,
    /// Soft and hollow: flutes, old handheld games.
    Triangle,
    /// Hard and buzzing: arcade games.
    Square,
    /// Bright and rough: engines, strings.
    Saw,
}

/// A sound made from numbers instead of read from a file: set it on an `AudioSource` whose `asset`
/// is empty. A falling `hz` is a laser or a thud, a rising one a jump, `notes` a coin or a chime,
/// `noise` with a low `lowpass` wind, surf or a footstep. When the source loops, the loop has no
/// seam: pitches are nudged to whole turns, and `attack` and `release` don't apply.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Synth {
    /// The tone's shape: `sine`, `triangle`, `square` or `saw`.
    pub wave: Wave,
    /// The tone's pitch in hertz (440 is the A above middle C).
    pub hz: f32,
    /// The pitch it slides to by its end; 0 stays at `hz`.
    pub to_hz: f32,
    /// How long it lasts, in seconds (at most 30).
    pub seconds: f32,
    /// Seconds to rise from silence.
    pub attack: f32,
    /// Seconds to die away, counted back from the end.
    pub release: f32,
    /// How much of it is noise instead of the tone, 0 to 1.
    pub noise: f32,
    /// Takes the brightness off: hertz above which it fades; 0 leaves it as it is.
    pub lowpass: f32,
    /// What `lowpass` slides to by the end; 0 stays.
    pub to_lowpass: f32,
    /// Takes the weight off: hertz below which it fades; 0 leaves it as it is.
    pub highpass: f32,
    /// Notes played one after another across its length, in semitones above `hz`: `[0, 7]` is a
    /// coin, `[0, 4, 7, 12]` a chime. Empty is one note.
    pub notes: Vec<f32>,
    /// How far the pitch wavers, in semitones.
    pub vibrato: f32,
    /// How often it wavers, in turns a second.
    pub vibrato_hz: f32,
    /// How far the loudness swells and sinks, 0 to 1: gusts, waves, a helicopter.
    pub swell: f32,
    /// How often it swells, in turns a second.
    pub swell_hz: f32,
    /// A different number is a different noise.
    pub seed: u32,
}

impl Default for Synth {
    fn default() -> Self {
        Synth {
            wave: Wave::Sine,
            hz: 440.0,
            to_hz: 0.0,
            seconds: 0.3,
            attack: 0.005,
            release: 0.25,
            noise: 0.0,
            lowpass: 0.0,
            to_lowpass: 0.0,
            highpass: 0.0,
            notes: Vec::new(),
            vibrato: 0.0,
            vibrato_hz: 6.0,
            swell: 0.0,
            swell_hz: 0.2,
            seed: 0,
        }
    }
}

/// A number from -1 to 1 for each `i`, the same every time.
fn noise(i: u64, seed: u32) -> f32 {
    super::random(i, seed as u64) * 2.0 - 1.0
}

/// Rounds the corner a square or a saw turns at `t` = 0 (PolyBLEP): sampled as it is, the corner
/// folds the tones above hearing back down as a whine that isn't in the note.
fn corner(t: f32, step: f32) -> f32 {
    if t < step {
        let x = t / step;
        x + x - x * x - 1.0
    } else if t > 1.0 - step {
        let x = (t - 1.0) / step;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

/// The tone at `t` of its turn (0 to 1), moving `step` of a turn each sample.
fn tone(wave: Wave, t: f32, step: f32) -> f32 {
    match wave {
        Wave::Sine => (t * TAU).sin(),
        Wave::Triangle => 1.0 - 4.0 * ((t + 0.25).fract() - 0.5).abs(),
        Wave::Square => {
            let up = if t < 0.5 { 1.0 } else { -1.0 };
            up + corner(t, step) - corner((t + 0.5).fract(), step)
        }
        Wave::Saw => 2.0 * t - 1.0 - corner(t, step),
    }
}

/// How far a one-pole filter moves towards its input each sample, for a cutoff in hertz. Never past
/// it, so the filter is steady at any cutoff and any rate.
pub(crate) fn follow(cutoff: f32, rate: f32) -> f32 {
    1.0 - (-TAU * cutoff.max(1.0) / rate).exp()
}

fn finite(v: f32, or: f32) -> f32 {
    if v.is_finite() { v } else { or }
}

impl Synth {
    /// The samples of this sound, [`RATE`] a second. `looping` makes the end run into the start.
    pub(crate) fn samples(&self, looping: bool) -> Vec<f32> {
        let rate = RATE as f32;
        let seconds = finite(self.seconds, 0.3).clamp(0.01, LONGEST);
        let n = (seconds * rate) as usize;
        let whole = |hz: f32| if looping { (hz * seconds).round().max(1.0) / seconds } else { hz };
        let (vibrato_hz, swell_hz) =
            (whole(finite(self.vibrato_hz, 0.0).max(0.0)), whole(finite(self.swell_hz, 0.0).max(0.0)));
        let hz = finite(self.hz, 440.0).clamp(1.0, 16_000.0);
        let to_hz = if self.to_hz > 0.0 && !looping { self.to_hz.clamp(1.0, 16_000.0) } else { hz };
        let bright = if self.lowpass > 0.0 { self.lowpass.min(rate) } else { 0.0 };
        let to_bright =
            if self.to_lowpass > 0.0 && !looping && bright > 0.0 { self.to_lowpass.min(rate) } else { bright };
        let mix = finite(self.noise, 0.0).clamp(0.0, 1.0);
        let swell = finite(self.swell, 0.0).clamp(0.0, 1.0);
        let vibrato = finite(self.vibrato, 0.0).clamp(-24.0, 24.0);
        let (attack, release) = (finite(self.attack, 0.0).max(0.001), finite(self.release, 0.0).max(0.002));

        let mut out = vec![0.0f32; n];
        let (mut turn, mut low, mut low2, mut under) = (0.0f64, 0.0f32, 0.0f32, 0.0f32);
        // The pitch at each moment, in turns a sample. Pitch is heard in ratios, so it slides by them.
        let step_at = |i: usize| {
            let along = i as f32 / n as f32;
            let note = if self.notes.is_empty() {
                0.0
            } else {
                finite(self.notes[(along * self.notes.len() as f32) as usize % self.notes.len()], 0.0)
            };
            let waver = vibrato * (TAU * vibrato_hz * i as f32 / rate).sin();
            hz * (to_hz / hz).powf(along) * 2f32.powf((note + waver) / 12.0) / rate
        };
        // A loop's tone makes whole turns from its start to its start, whatever notes it plays: all
        // of it is tuned by the little that takes (under half a turn in the whole length).
        let tune = if looping && mix < 1.0 {
            let turns: f64 = (0..n).map(|i| step_at(i).min(0.45) as f64).sum();
            (turns.round().max(1.0) / turns) as f32
        } else {
            1.0
        };
        // A loop goes round twice and keeps the second time: by then the filters have forgotten
        // that there was a beginning, and the end meets the start.
        for lap in 0..if looping { 2 } else { 1 } {
            turn = if looping { 0.0 } else { turn };
            for (i, o) in out.iter_mut().enumerate() {
                let t = i as f32 / rate;
                let along = i as f32 / n as f32;
                let step = step_at(i).min(0.45) * tune;
                let mut v = 0.0;
                if mix < 1.0 {
                    v += (1.0 - mix) * tone(self.wave, turn as f32, step);
                }
                if mix > 0.0 {
                    v += mix * noise(i as u64, self.seed);
                }
                turn = (turn + step as f64).fract();
                if bright > 0.0 {
                    let k = follow(bright * (to_bright / bright).powf(along), rate);
                    low += (v - low) * k;
                    low2 += (low - low2) * k;
                    v = low2;
                }
                if self.highpass > 0.0 {
                    under += (v - under) * follow(self.highpass.min(rate), rate);
                    v -= under;
                }
                v *= 1.0 - swell * (0.5 + 0.5 * (TAU * swell_hz * t).cos());
                if !looping {
                    let left = seconds - t;
                    v *= (t / attack).min(1.0) * (left / release).clamp(0.0, 1.0).powi(2);
                }
                if lap == 0 && looping {
                    continue;
                }
                *o = v;
            }
        }
        // Filtering takes most of a noise away; what is left is brought back to the loudness the
        // same sound would have unfiltered, so a low wind isn't a whisper.
        let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let gain = if peak > 1e-6 { LEVEL / peak } else { 0.0 };
        for v in &mut out {
            *v *= gain;
        }
        out
    }
}

/// The step a foot makes on `ground` when the game has no recording of one.
pub(crate) fn step(ground: &str) -> Synth {
    let noise = |seconds: f32, lowpass: f32, highpass: f32| Synth {
        noise: 1.0,
        seconds,
        release: seconds,
        lowpass,
        highpass,
        ..Synth::default()
    };
    match ground {
        "wood" => Synth { hz: 150.0, to_hz: 90.0, noise: 0.35, ..noise(0.12, 900.0, 60.0) },
        "metal" => Synth { wave: Wave::Triangle, hz: 620.0, noise: 0.45, ..noise(0.22, 5000.0, 250.0) },
        "grass" => Synth { attack: 0.03, ..noise(0.16, 3500.0, 900.0) },
        "gravel" => Synth { attack: 0.01, swell: 0.8, swell_hz: 34.0, ..noise(0.2, 6000.0, 700.0) },
        "sand" => Synth { attack: 0.04, ..noise(0.2, 1800.0, 400.0) },
        "snow" => Synth { attack: 0.03, swell: 0.6, swell_hz: 45.0, ..noise(0.22, 1400.0, 300.0) },
        "water" => Synth { attack: 0.02, to_lowpass: 500.0, ..noise(0.32, 2600.0, 200.0) },
        "carpet" => noise(0.1, 350.0, 40.0),
        _ => Synth { hz: 110.0, to_hz: 60.0, noise: 0.7, ..noise(0.1, 1200.0, 50.0) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How strongly `hz` sounds in `s`.
    fn strength(s: &[f32], hz: f32) -> f32 {
        let (mut a, mut b) = (0.0f64, 0.0f64);
        for (i, v) in s.iter().enumerate() {
            let t = (i as f64) * hz as f64 * std::f64::consts::TAU / RATE as f64;
            a += *v as f64 * t.cos();
            b += *v as f64 * t.sin();
        }
        ((a * a + b * b).sqrt() * 2.0 / s.len() as f64) as f32
    }

    #[test]
    fn a_tone_has_the_pitch_it_was_given() {
        for wave in [Wave::Sine, Wave::Triangle, Wave::Square, Wave::Saw] {
            let s = Synth { wave, hz: 500.0, seconds: 0.5, ..Default::default() }.samples(true);
            assert!(strength(&s, 500.0) > 10.0 * strength(&s, 730.0), "{wave:?}");
            assert!(s.iter().all(|v| v.abs() <= LEVEL + 1e-4));
        }
    }

    #[test]
    fn a_loop_has_no_seam() {
        for s in [
            Synth { hz: 333.3, seconds: 0.5, ..Default::default() },
            Synth { hz: 440.0, seconds: 1.0, notes: vec![0.0, 4.0, 7.0, 12.0], ..Default::default() },
            Synth { hz: 440.0, seconds: 1.0, vibrato: 0.5, ..Default::default() },
            Synth { noise: 1.0, lowpass: 400.0, seconds: 0.5, swell: 0.5, swell_hz: 1.3, ..Default::default() },
        ] {
            let v = s.samples(true);
            let biggest = v.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
            let seam = (v[0] - v[v.len() - 1]).abs();
            assert!(seam <= biggest * 1.05, "seam {seam}, biggest step inside {biggest}");
        }
    }

    #[test]
    fn a_sound_starts_and_ends_in_silence() {
        let v = Synth { noise: 0.5, ..Default::default() }.samples(false);
        assert!(v[0].abs() < 1e-3 && v[v.len() - 1].abs() < 1e-3);
        assert!(v.iter().any(|v| v.abs() > 0.2));
    }

    #[test]
    fn numbers_that_make_no_sense_still_make_a_finite_sound() {
        let odd = Synth {
            hz: f32::NAN,
            seconds: f32::INFINITY,
            notes: vec![f32::INFINITY, 900.0],
            vibrato: f32::NAN,
            lowpass: 1e30,
            highpass: 1e30,
            ..Default::default()
        };
        assert!(odd.samples(false).iter().all(|v| v.is_finite()));
        assert!(Synth { seconds: -4.0, ..Default::default() }.samples(true).len() > 100);
    }

    #[test]
    fn every_ground_has_a_step_of_its_own() {
        let all: Vec<_> = ["", "wood", "metal", "grass", "gravel", "sand", "snow", "water", "carpet"]
            .iter()
            .map(|g| step(g).samples(false))
            .collect();
        for (i, a) in all.iter().enumerate() {
            assert!(a.iter().any(|v| v.abs() > 0.1));
            assert!(all.iter().skip(i + 1).all(|b| a != b));
        }
    }
}
