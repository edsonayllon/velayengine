//! Sound recorded from every side at once (first-order ambisonics): a forest, a crowd, a street. It
//! stays where it is in the world as the head turns in it.

use super::effects::{Dial, Ear, Shell, round_the_head};
use glam::{Mat3, Quat, Vec3};
use kira::info::Info;
use kira::sound::{PlaybackState, Sound, SoundData};
use kira::{Decibels, Frame, Tween};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// A recording from every side, ready to play: for each moment how loud it is, and that again
/// along right, up and back.
pub(crate) struct Bed {
    rate: u32,
    frames: Vec<[f32; 4]>,
}

impl Bed {
    /// Reads a WAV file with the channels W, Y, Z, X (AmbiX). Those of higher orders after them are
    /// left out.
    pub fn read(bytes: &[u8]) -> Result<Bed, String> {
        let word = |b: &[u8], at: usize| b.get(at..at + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
        let long = |b: &[u8], at: usize| b.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if bytes.get(..4) != Some(b"RIFF") || bytes.get(8..12) != Some(b"WAVE") {
            return Err("an `ambisonic` sound is a WAV file, and this isn't one".into());
        }
        let (mut at, mut form) = (12, None);
        while let (Some(name), Some(len)) = (bytes.get(at..at + 4), long(bytes, at + 4)) {
            let from = at + 8;
            let to = from.saturating_add(len as usize).min(bytes.len());
            let part = &bytes[from..to];
            if name == b"fmt " {
                let (Some(mut kind), Some(channels), Some(rate), Some(bits)) =
                    (word(part, 0), word(part, 2), long(part, 4), word(part, 14))
                else {
                    return Err("its header is cut short".into());
                };
                if kind == 0xfffe {
                    kind = word(part, 24).unwrap_or(0);
                }
                form = Some((kind, channels as usize, rate, bits));
            } else if name == b"data" {
                let Some((kind, channels, rate, bits)) = form else { return Err("it has no header".into()) };
                if channels < 4 {
                    return Err(format!(
                        "an `ambisonic` sound has 4 channels (W, Y, Z, X) or more, and this has {channels}"
                    ));
                }
                let size = bits as usize / 8;
                let value: fn(&[u8]) -> f32 = match (kind, bits) {
                    (1, 16) => |b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32_768.0,
                    (1, 24) => |b| i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 / 2_147_483_648.0,
                    (1, 32) => |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
                    (3, 32) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    _ => return Err(format!("WAV format {kind} with {bits} bits is not one that is read")),
                };
                let frames: Vec<[f32; 4]> = part
                    .chunks_exact(size * channels)
                    .map(|f| {
                        let c = |i: usize| Some(value(&f[i * size..])).filter(|v| v.is_finite()).unwrap_or(0.0);
                        // AmbiX looks along x with y to its left; the engine along -z with x to its right.
                        [c(0), -c(1), c(2), -c(3)]
                    })
                    .collect();
                if frames.is_empty() || rate == 0 {
                    return Err("there is nothing in it".into());
                }
                return Ok(Bed { rate, frames });
            }
            // Parts are padded to an even length.
            at = to + (len as usize & 1);
        }
        Err("there is no sound in it".into())
    }

    /// The moment at `at`, in samples, with the one after the last being the first again if it loops.
    fn at(&self, at: f64, looping: bool) -> (f32, Vec3) {
        let (i, part) = (at as usize, at.fract() as f32);
        let get = |i: usize| {
            let i = if looping { i % self.frames.len() } else { i };
            self.frames.get(i).copied().unwrap_or([0.0; 4])
        };
        let (a, b) = (get(i), get(i + 1));
        let v: [f32; 4] = std::array::from_fn(|c| a[c] + (b[c] - a[c]) * part);
        (v[0], Vec3::new(v[1], v[2], v[3]))
    }
}

/// What the game's thread tells a bed that plays.
#[derive(Default)]
struct Dials {
    volume: Dial,
    rate: Dial,
    /// From the head's own directions to the recording's.
    turn: [Dial; 4],
    /// 0 plays, 1 is held, 2 stops; and the seconds that takes.
    want: AtomicU8,
    fade: Dial,
    stopped: AtomicU8,
}

/// A bed about to play.
pub(crate) struct Around {
    pub bed: Arc<Bed>,
    pub looping: bool,
    pub headphones: bool,
    pub volume: Decibels,
    pub rate: f64,
    /// From the head's own directions to the recording's.
    pub turn: Quat,
}

/// Holds a bed that plays, with the calls kira's own handles have.
pub(crate) struct AroundHandle(Arc<Dials>);

impl AroundHandle {
    fn want(&self, what: u8, tween: Tween) {
        self.0.fade.set(tween.duration.as_secs_f32());
        // Once told to stop, it does.
        if self.0.want.load(Ordering::Relaxed) != 2 {
            self.0.want.store(what, Ordering::Relaxed);
        }
    }

    pub fn stop(&mut self, tween: Tween) {
        self.want(2, tween);
    }

    pub fn pause(&mut self, tween: Tween) {
        self.want(1, tween);
    }

    pub fn resume(&mut self, tween: Tween) {
        self.want(0, tween);
    }

    pub fn set_volume(&mut self, volume: Decibels, _: Tween) {
        self.0.volume.set(volume.as_amplitude());
    }

    pub fn set_playback_rate(&mut self, rate: f64, _: Tween) {
        self.0.rate.set(rate as f32);
    }

    /// Turns the head in it.
    pub fn face(&mut self, turn: Quat) {
        for (d, v) in self.0.turn.iter().zip(turn.to_array()) {
            d.set(v);
        }
    }

    pub fn state(&self) -> PlaybackState {
        if self.0.stopped.load(Ordering::Relaxed) == 1 { PlaybackState::Stopped } else { PlaybackState::Playing }
    }
}

impl SoundData for Around {
    type Error = ();
    type Handle = AroundHandle;

    fn into_sound(self) -> Result<(Box<dyn Sound>, AroundHandle), ()> {
        let mut handle = AroundHandle(Arc::default());
        handle.set_volume(self.volume, Tween::default());
        handle.set_playback_rate(self.rate, Tween::default());
        handle.face(self.turn);
        // Eight loudspeakers at the corners of a cube around the head, each heard by both ears.
        let corners = (0..8).filter(|_| self.headphones).map(|i| {
            let side = |bit: usize| if i & bit == 0 { -1.0 } else { 1.0 };
            Corner {
                from: Vec3::new(side(1), side(2), side(4)).normalize(),
                shell: Shell::new(),
                ears: [Ear::new(), Ear::new()],
            }
        });
        let sound = Playing {
            dials: handle.0.clone(),
            bed: self.bed,
            looping: self.looping,
            corners: corners.collect(),
            at: 0.0,
            volume: self.volume.as_amplitude(),
            shown: 1.0,
            turn: Mat3::from_quat(self.turn.inverse()),
        };
        Ok((Box::new(sound), handle))
    }
}

struct Corner {
    from: Vec3,
    shell: Shell,
    ears: [Ear; 2],
}

struct Playing {
    dials: Arc<Dials>,
    bed: Arc<Bed>,
    looping: bool,
    /// Empty over loudspeakers.
    corners: Vec<Corner>,
    at: f64,
    volume: f32,
    /// How far it is faded in, 0 to 1.
    shown: f32,
    /// From the recording's directions to the head's.
    turn: Mat3,
}

/// How much of what comes from straight ahead each of two loudspeakers plays, and where they listen.
const SIDEWAYS: f32 = 0.82;

impl Sound for Playing {
    fn process(&mut self, out: &mut [Frame], dt: f64, _: &Info) {
        let want = self.dials.want.load(Ordering::Relaxed);
        let to = if want == 0 { 1.0 } else { 0.0 };
        let step = dt as f32 / self.dials.fade.get().max(1e-3);
        let (volume, speed) = (self.dials.volume.get(), self.dials.rate.get() as f64);
        let rate = (1.0 / dt) as f32;
        // Followed over a few hundredths of a second, so neither a turn nor a volume clicks.
        let ease = super::synth::follow(8.0, rate);
        let [x, y, z, w] = [0, 1, 2, 3].map(|i| self.dials.turn[i].get());
        let turn = Mat3::from_quat(Quat::from_xyzw(x, y, z, w).normalize().inverse());
        let over = 1.0 - (1.0 - ease).powi(out.len() as i32);
        let (from, to_turn) = (self.turn, self.turn + (turn - self.turn) * over);
        let len = out.len() as f32;
        for (i, o) in out.iter_mut().enumerate() {
            self.shown += (to - self.shown).clamp(-step, step);
            self.volume += (volume - self.volume) * ease;
            if self.shown <= 0.0 && want != 0 {
                *o = Frame::ZERO;
                continue;
            }
            let (all, along) = self.bed.at(self.at, self.looping);
            self.at += self.bed.rate as f64 * speed * dt;
            if self.looping {
                self.at %= self.bed.frames.len() as f64;
            }
            let gain = self.shown * self.volume;
            let way = (from + (to_turn - from) * ((i + 1) as f32 / len)) * along * gain;
            let all = all * gain;
            *o = Frame::ZERO;
            if self.corners.is_empty() {
                let front = way.z * -(1.0 - SIDEWAYS * SIDEWAYS).sqrt();
                let ear = |side: f32| 0.5 * all + 0.5 * (way.x * side * SIDEWAYS + front);
                *o = Frame::new(ear(-1.0), ear(1.0));
            }
            for c in &mut self.corners {
                // As much to the side it comes from as keeps the loudspeakers opposite quiet.
                let v = (all + 3f32.sqrt() * way.dot(c.from)) * 0.25;
                let v = c.shell.hear(v, c.from, rate);
                let behind = c.from.z.max(0.0);
                let [l, r] = [-1.0, 1.0].map(|side| round_the_head(c.from, side));
                o.left += c.ears[0].hear(v, l.0 * rate, l.1, behind, rate);
                o.right += c.ears[1].hear(v, r.0 * rate, r.1, behind, rate);
            }
        }
        self.turn = to_turn;
        if (want == 2 && self.shown <= 0.0) || (!self.looping && self.at >= self.bed.frames.len() as f64) {
            self.dials.stopped.store(1, Ordering::Relaxed);
        }
    }

    fn finished(&self) -> bool {
        self.dials.stopped.load(Ordering::Relaxed) == 1
    }
}
