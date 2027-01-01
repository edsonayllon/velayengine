//! What happens to a sound on its way to the ears, done on the sound device's thread: a wall
//! that muffles it and a head that shadows it ([`Way`]), and the room it rings in ([`Room`]).
//! Nothing here allocates or waits while it runs: the game's thread leaves numbers in atomics.

use super::synth::follow;
use glam::Vec3;
use kira::Frame;
use kira::effect::reverb::ReverbBuilder;
use kira::effect::{Effect, EffectBuilder};
use kira::info::Info;
use std::f32::consts::{PI, TAU};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// A number the game's thread sets and the sound thread reads.
#[derive(Default)]
pub(crate) struct Dial(AtomicU32);

impl Dial {
    pub fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }

    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

/// Silences what is no sound at all. A recording of fractions can hold infinities, and one of them
/// would go round in a filter, or in the room's echo, for as long as the game runs.
fn sane(frames: &mut [Frame]) {
    for f in frames {
        if !(f.left.is_finite() && f.right.is_finite()) {
            *f = Frame::ZERO;
        }
    }
}

/// How much quieter a sound is behind a wall that blocks it whole, in decibels.
pub(crate) const WALL_DB: f32 = 13.0;
/// What is left of its brightness there, in hertz.
const WALL_HZ: f32 = 450.0;

/// What lies between one sound and the ears.
#[derive(Default)]
pub(crate) struct WayDials {
    /// 0 is a clear way, 1 a wall.
    pub muffle: Dial,
    /// Where the sound is, seen from the head: right, up, back (a unit vector).
    pub right: Dial,
    pub up: Dial,
    pub back: Dial,
}

/// The effect on one sound's track. With `head`, the two ears hear it as they would around a head
/// (the track must then not pan it as well).
pub(crate) struct Way {
    dials: Arc<WayDials>,
    head: bool,
    rate: f32,
    started: bool,
    muffle: f32,
    dir: Vec3,
    low: [Frame; 2],
    shell: Shell,
    ears: [Ear; 2],
}

/// The spherical head model of Brown and Duda, "A structural model for binaural sound synthesis"
/// (1998): each ear hears a sound later the further round the head it is, and duller in the
/// head's shadow.
pub(crate) struct Ear {
    past: [f32; Self::PAST],
    at: usize,
    x: f32,
    y: f32,
    soft: f32,
}

/// Radius of the head, in metres.
const HEAD: f32 = 0.0875;
/// Speed of sound, in metres a second.
pub(crate) const SOUND: f32 = 343.0;

impl Ear {
    /// Enough for the longest way round the head at 384 000 samples a second.
    const PAST: usize = 512;

    pub fn new() -> Ear {
        Ear { past: [0.0; Self::PAST], at: 0, x: 0.0, y: 0.0, soft: 0.0 }
    }

    /// One sample, `delay` samples late, in the shadow `alpha` (0.1 deep in it, 2 facing it), with
    /// the brightness a sound from behind loses to the ear's own shell (`behind`, 0 to 1).
    pub fn hear(&mut self, v: f32, delay: f32, alpha: f32, behind: f32, rate: f32) -> f32 {
        self.at = (self.at + 1) % Self::PAST;
        self.past[self.at] = v;
        let delay = delay.clamp(0.0, (Self::PAST - 2) as f32);
        let (whole, part) = (delay as usize, delay.fract());
        let back = |n: usize| self.past[(self.at + Self::PAST - n) % Self::PAST];
        let x = back(whole) * (1.0 - part) + back(whole + 1) * part;
        let (k, beta) = (2.0 * rate, 2.0 * SOUND / HEAD);
        let y = ((alpha * k + beta) * x + (beta - alpha * k) * self.x - (beta - k) * self.y) / (k + beta);
        (self.x, self.y) = (x, y);
        self.soft += (y - self.soft) * follow(4500.0, rate);
        y + (self.soft - y) * behind * 0.7
    }
}

/// The folds of the outer ear: what comes off them, a few hundred-thousandths of a second late, takes some
/// pitches away, and which ones says how high a sound is and whether it is in front or behind. The five
/// echoes are those Brown and Duda measured, in the same paper.
pub(crate) struct Shell {
    past: [f32; Self::PAST],
    at: usize,
}

impl Shell {
    /// Enough for the latest echo (18 samples at 44 100 a second) at 384 000.
    const PAST: usize = 192;
    /// For each echo: how strong it is, how far it moves with the height of the sound, how quickly, and how
    /// late it is anyway (in samples at 44 100 a second).
    const ECHOES: [[f32; 4]; 5] = [
        [0.5, 1.0, 1.0, 2.0],
        [-1.0, 5.0, 0.5, 4.0],
        [0.5, 5.0, 0.5, 7.0],
        [-0.25, 5.0, 0.5, 11.0],
        [0.25, 5.0, 0.5, 13.0],
    ];

    pub fn new() -> Shell {
        Shell { past: [0.0; Self::PAST], at: 0 }
    }

    /// One sample of a sound from `dir` (right, up, back).
    pub fn hear(&mut self, v: f32, dir: Vec3, rate: f32) -> f32 {
        self.at = (self.at + 1) % Self::PAST;
        self.past[self.at] = v;
        // From straight ahead (0) up over the head (a quarter turn) to behind; under it, below 0.
        let height = if dir.y.abs() + dir.z.abs() < 1e-4 { 0.0 } else { dir.y.atan2(-dir.z) };
        // Straight down is as far from ahead as from behind: past it a sound is behind and low.
        let height = if height < -PI / 2.0 { height + TAU } else { height };
        // They measured what is in front. Carried on as it is, an echo from behind would meet the sound itself
        // and silence it, so there it moves less.
        let height = height.min(PI / 2.0 + (height - PI / 2.0) * 0.3);
        // Half the angle from the middle plane of the head.
        let side = ((1.0 + (1.0 - dir.x * dir.x).max(0.0).sqrt()) * 0.5).sqrt();
        let mut out = v;
        for [strong, moves, quick, late] in Self::ECHOES {
            let delay = moves * side * (quick * (PI / 2.0 - height)).sin() + late;
            let delay = (delay * rate / 44_100.0).clamp(0.0, (Self::PAST - 2) as f32);
            let (whole, part) = (delay as usize, delay.fract());
            let back = |n: usize| self.past[(self.at + Self::PAST - n) % Self::PAST];
            out += strong * (back(whole) * (1.0 - part) + back(whole + 1) * part);
        }
        // As loud, over all pitches, as it came.
        out * 0.62
    }
}

/// How late, in seconds, and in how deep a shadow an ear on side `side` (-1 left, 1 right) hears
/// a sound from `dir` (right, up, back).
pub(crate) fn round_the_head(dir: Vec3, side: f32) -> (f32, f32) {
    // Ears sit a little behind the middle of the head, which is part of how front differs from back.
    let ear = Vec3::new(side * 0.985, 0.0, 0.174);
    let angle = dir.dot(ear).clamp(-1.0, 1.0).acos();
    let late = if angle < PI / 2.0 { -angle.cos() } else { angle - PI / 2.0 };
    let shadow = 1.05 + 0.95 * (angle / 150f32.to_radians() * PI).cos();
    ((late + 1.0) * HEAD / SOUND, shadow)
}

impl Way {
    pub fn new(dials: Arc<WayDials>, head: bool) -> Way {
        Way {
            dials,
            head,
            rate: 48_000.0,
            started: false,
            muffle: 0.0,
            dir: Vec3::NEG_Z,
            low: [Frame::ZERO; 2],
            shell: Shell::new(),
            ears: [Ear::new(), Ear::new()],
        }
    }

    fn run(&mut self, frames: &mut [Frame]) {
        sane(frames);
        let want = Vec3::new(self.dials.right.get(), self.dials.up.get(), self.dials.back.get());
        let muffle = self.dials.muffle.get();
        if !self.started {
            // The first moment is heard from where it is, not from where the last sound was.
            (self.started, self.muffle, self.dir) = (true, muffle, want);
        }
        // The dials turn once a tick; followed over a few hundredths of a second they don't click.
        let ease = follow(8.0, self.rate);
        for f in frames {
            self.muffle += (muffle - self.muffle) * ease;
            self.dir += (want - self.dir) * ease;
            if self.muffle > 1e-4 {
                let cutoff = 20_000.0 * (WALL_HZ / 20_000f32).powf(self.muffle);
                let k = follow(cutoff, self.rate);
                self.low[0] += (*f - self.low[0]) * k;
                self.low[1] += (self.low[0] - self.low[1]) * k;
                let gain = 10f32.powf(-WALL_DB / 20.0 * self.muffle);
                // A filter wide open still takes a little off the top, so it is mixed in.
                *f += (self.low[1] - *f) * (self.muffle * 8.0).min(1.0);
                *f *= gain;
            } else {
                self.low = [*f; 2];
            }
            if self.head {
                let v = (f.left + f.right) * 0.5;
                let dir = self.dir.normalize_or(Vec3::NEG_Z);
                let behind = dir.z.max(0.0);
                let v = self.shell.hear(v, dir, self.rate);
                let [left, right] = [-1.0, 1.0].map(|side| round_the_head(dir, side));
                f.left = self.ears[0].hear(v, left.0 * self.rate, left.1, behind, self.rate);
                f.right = self.ears[1].hear(v, right.0 * self.rate, right.1, behind, self.rate);
            }
        }
    }
}

impl Effect for Way {
    fn init(&mut self, sample_rate: u32, _: usize) {
        self.rate = sample_rate as f32;
    }

    fn on_change_sample_rate(&mut self, sample_rate: u32) {
        self.rate = sample_rate as f32;
    }

    fn process(&mut self, input: &mut [Frame], _: f64, _: &Info) {
        self.run(input);
    }
}

// ----- rooms -----

/// Samples in one piece of an echo; the echo is this late (about a hundredth of a second).
const PIECE: usize = 512;
/// The longest recorded echo used, in seconds.
const LONGEST_ECHO: f32 = 8.0;

type Complex = [f32; 2];

fn times(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// A fast Fourier transform of `2 * PIECE` numbers, in place. Backwards, the caller divides by
/// the length.
struct Fourier {
    turns: Vec<Complex>,
    swaps: Vec<usize>,
}

impl Fourier {
    const N: usize = PIECE * 2;

    fn new() -> Fourier {
        let bits = Self::N.trailing_zeros();
        Fourier {
            turns: (0..Self::N / 2)
                .map(|i| {
                    let a = -TAU * i as f32 / Self::N as f32;
                    [a.cos(), a.sin()]
                })
                .collect(),
            swaps: (0..Self::N).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect(),
        }
    }

    fn run(&self, v: &mut [Complex], back: bool) {
        for (i, &j) in self.swaps.iter().enumerate() {
            if i < j {
                v.swap(i, j);
            }
        }
        let mut half = 1;
        while half < Self::N {
            let stride = Self::N / 2 / half;
            for start in (0..Self::N).step_by(half * 2) {
                for k in 0..half {
                    let mut w = self.turns[k * stride];
                    if back {
                        w[1] = -w[1];
                    }
                    let (a, b) = (v[start + k], times(v[start + k + half], w));
                    v[start + k] = [a[0] + b[0], a[1] + b[1]];
                    v[start + k + half] = [a[0] - b[0], a[1] - b[1]];
                }
            }
            half *= 2;
        }
    }
}

/// The echo of a place, ready to ring in: its pieces, transformed.
pub(crate) struct Recorded {
    fourier: Fourier,
    pieces: Vec<Vec<Complex>>,
}

/// Rings a sound in a recorded place: every moment of it sets off the whole recorded echo
/// (convolution, in pieces, each in the frequency domain). The sound goes in as one channel and
/// the echo's two channels travel together as one complex number, so it costs one transform each
/// way.
pub(crate) struct Echo {
    of: Arc<Recorded>,
    /// The latest pieces of the sound, transformed, newest at `newest`.
    heard: Vec<Vec<Complex>>,
    newest: usize,
    /// The last two pieces of the sound as it came.
    coming: Vec<f32>,
    going: Vec<Complex>,
    work: Vec<Complex>,
    at: usize,
}

impl Recorded {
    /// Makes ready the echo recorded in `frames` at `from` samples a second for a device that
    /// plays `rate`. `None` when there is nothing in it.
    pub fn new(frames: &[Frame], from: u32, rate: u32) -> Option<Recorded> {
        let ratio = from as f64 / rate.max(1) as f64;
        let n = ((frames.len() as f64 / ratio) as usize).min((LONGEST_ECHO * rate as f32) as usize);
        let mut taps: Vec<Complex> = (0..n)
            .map(|i| {
                let at = i as f64 * ratio;
                let (a, part) = (at as usize, at.fract() as f32);
                let get = |i: usize| frames.get(i).copied().unwrap_or(Frame::ZERO);
                let f = get(a) * (1.0 - part) + get(a + 1) * part;
                [f.left, f.right]
            })
            .collect();
        // Recordings differ widely in loudness; each is made to pass as much sound as it takes.
        let power: f32 = taps.iter().map(|t| (t[0] * t[0] + t[1] * t[1]) * 0.5).sum();
        if !power.is_finite() || power <= 1e-12 {
            return None;
        }
        for t in &mut taps {
            *t = t.map(|v| v / power.sqrt());
        }
        let fourier = Fourier::new();
        let pieces = taps
            .chunks(PIECE)
            .map(|c| {
                let mut v = c.to_vec();
                v.resize(Fourier::N, [0.0; 2]);
                fourier.run(&mut v, false);
                v
            })
            .collect();
        Some(Recorded { fourier, pieces })
    }
}

impl Echo {
    pub fn new(of: Arc<Recorded>) -> Echo {
        Echo {
            heard: vec![vec![[0.0; 2]; Fourier::N]; of.pieces.len()],
            of,
            newest: 0,
            coming: vec![0.0; Fourier::N],
            going: vec![[0.0; 2]; PIECE],
            work: vec![[0.0; 2]; Fourier::N],
            at: 0,
        }
    }

    fn next(&mut self, v: f32) -> Frame {
        let out = self.going[self.at];
        self.coming[PIECE + self.at] = v;
        self.at += 1;
        if self.at == PIECE {
            self.at = 0;
            self.turn_over();
        }
        Frame::new(out[0], out[1])
    }

    fn turn_over(&mut self) {
        self.newest = (self.newest + 1) % self.heard.len();
        let h = &mut self.heard[self.newest];
        for (h, v) in h.iter_mut().zip(&self.coming) {
            *h = [*v, 0.0];
        }
        self.of.fourier.run(h, false);
        self.coming.copy_within(PIECE.., 0);
        self.work.fill([0.0; 2]);
        for (i, e) in self.of.pieces.iter().enumerate() {
            let h = &self.heard[(self.newest + self.heard.len() - i) % self.heard.len()];
            for ((w, h), e) in self.work.iter_mut().zip(h).zip(e) {
                let p = times(*h, *e);
                w[0] += p[0];
                w[1] += p[1];
            }
        }
        self.of.fourier.run(&mut self.work, true);
        for (g, w) in self.going.iter_mut().zip(&self.work[PIECE..]) {
            *g = w.map(|v| v / Fourier::N as f32);
        }
    }
}

/// Where the game's thread and the sound thread hand each other a [`Room`]'s recorded echo.
#[derive(Default)]
pub(crate) struct RoomDials {
    /// 0 rings in the made room, 1 in the recorded one.
    pub recorded: Dial,
    /// The device's samples a second, once it is known.
    pub rate: AtomicU32,
    /// An echo to take up (`true`), or one that is done with (`false`), so it is freed on the
    /// game's thread.
    pub swap: Mutex<(bool, Option<Box<Echo>>)>,
}

/// The room every spatial sound sends a share of itself to: a made reverb, or a recorded echo.
/// While nothing comes in and the last of it has died away it does nothing at all.
pub(crate) struct Room {
    dials: Arc<RoomDials>,
    made: Box<dyn Effect>,
    echo: Option<Box<Echo>>,
    /// The echo before, dying away, and how much of it is left.
    leaving: Option<Box<Echo>>,
    left: f32,
    recorded: f32,
    rate: f32,
    dry: Vec<Frame>,
    /// Seconds since anything was heard, in or out.
    quiet: f32,
}

/// Quieter than anyone hears (-100 dB).
const NOTHING: f32 = 1e-5;

impl Room {
    pub fn new(dials: Arc<RoomDials>, made: ReverbBuilder) -> (Room, kira::effect::reverb::ReverbHandle) {
        let (made, handle) = made.build();
        let room = Room {
            dials,
            made,
            echo: None,
            leaving: None,
            left: 0.0,
            recorded: 0.0,
            rate: 48_000.0,
            dry: Vec::new(),
            quiet: f32::MAX,
        };
        (room, handle)
    }
}

impl Effect for Room {
    fn init(&mut self, sample_rate: u32, internal_buffer_size: usize) {
        self.rate = sample_rate as f32;
        self.dials.rate.store(sample_rate, Ordering::Relaxed);
        self.dry = vec![Frame::ZERO; internal_buffer_size];
        self.made.init(sample_rate, internal_buffer_size);
    }

    fn on_change_sample_rate(&mut self, sample_rate: u32) {
        self.rate = sample_rate as f32;
        self.dials.rate.store(sample_rate, Ordering::Relaxed);
        self.made.on_change_sample_rate(sample_rate);
    }

    fn on_start_processing(&mut self) {
        self.made.on_start_processing();
        if let Ok(mut s) = self.dials.swap.try_lock() {
            if s.0 && self.leaving.is_none() {
                self.leaving = self.echo.take();
                self.left = 1.0;
                self.echo = s.1.take();
                s.0 = false;
            } else if !s.0 && s.1.is_none() && self.left <= 0.0 {
                s.1 = self.leaving.take();
            }
        }
    }

    fn process(&mut self, input: &mut [Frame], dt: f64, info: &Info) {
        sane(input);
        let loud = |f: &[Frame]| f.iter().any(|f| f.left.abs() > NOTHING || f.right.abs() > NOTHING);
        if loud(input) {
            self.quiet = 0.0;
        } else if self.quiet > LONGEST_ECHO + 1.0 {
            input.fill(Frame::ZERO);
            self.left = 0.0;
            return;
        }
        self.dry[..input.len()].copy_from_slice(input);
        self.made.process(input, dt, info);
        let want = if self.echo.is_some() { self.dials.recorded.get() } else { 0.0 };
        let ease = follow(3.0, self.rate);
        for (f, dry) in input.iter_mut().zip(&self.dry) {
            self.recorded += (want - self.recorded) * ease;
            let mut ring = self.echo.as_mut().map(|e| e.next((dry.left + dry.right) * 0.5)).unwrap_or(Frame::ZERO);
            if self.left > 0.0
                && let Some(old) = &mut self.leaving
            {
                // Nothing new rings in the old place; what already does dies away over half a second.
                ring += old.next(0.0) * self.left;
                self.left -= 2.0 / self.rate;
            }
            *f = *f * (1.0 - self.recorded) + ring * self.recorded;
        }
        // Counted only while nothing comes out either: a cave rings longer than the wait. (A
        // recorded echo can fall silent and speak again, which is why there is a wait.)
        self.quiet = if loud(input) { 0.0 } else { self.quiet + (dt * input.len() as f64) as f32 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_echo_is_what_multiplying_it_out_gives() {
        // An echo of three knocks, the last one several pieces late.
        let mut ir = vec![Frame::ZERO; 2000];
        ir[0] = Frame::new(0.6, 0.0);
        ir[700] = Frame::new(0.0, 0.5);
        ir[1999] = Frame::new(-0.3, 0.2);
        let mut echo = Echo::new(Arc::new(Recorded::new(&ir, 48_000, 48_000).unwrap()));
        let sound: Vec<f32> = (0..6000).map(|i| crate::audio::random(i, 1) - 0.5).collect();
        let heard: Vec<Frame> = sound.iter().map(|v| echo.next(*v)).collect();
        let power: f32 = ir.iter().map(|f| (f.left * f.left + f.right * f.right) * 0.5).sum();
        for i in [0usize, 511, 512, 700, 1999, 2500, 5000] {
            let at = |ago: usize| if i >= ago { sound[i - ago] } else { 0.0 };
            let left = (0.6 * at(0) - 0.3 * at(1999)) / power.sqrt();
            let right = (0.5 * at(700) + 0.2 * at(1999)) / power.sqrt();
            if let Some(h) = heard.get(i + PIECE) {
                assert!((h.left - left).abs() < 1e-3 && (h.right - right).abs() < 1e-3, "{i}: {h:?} {left} {right}");
            }
        }
    }

    #[test]
    fn a_recording_of_nothing_is_no_echo() {
        assert!(Recorded::new(&[Frame::ZERO; 100], 48_000, 48_000).is_none());
        assert!(Recorded::new(&[], 48_000, 48_000).is_none());
    }

    #[test]
    fn a_broken_recording_doesnt_ring_on() {
        let mut way = Way::new(Arc::new(WayDials::default()), true);
        let mut f = vec![Frame::from_mono(f32::INFINITY), Frame::from_mono(f32::NAN), Frame::from_mono(0.5)];
        way.run(&mut f);
        f.extend([Frame::from_mono(0.5); 100]);
        way.run(&mut f);
        assert!(f.iter().all(|f| f.left.is_finite() && f.right.is_finite()));
        assert!(f.iter().any(|f| f.left != 0.0), "and what comes after it is heard");
    }

    #[test]
    fn a_head_delays_and_dulls_the_far_ear() {
        let dials = Arc::new(WayDials::default());
        dials.right.set(1.0);
        let mut way = Way::new(dials, true);
        let mut f = vec![Frame::ZERO; 400];
        f[10] = Frame::new(1.0, 1.0);
        way.run(&mut f);
        let first = |get: fn(&Frame) -> f32| f.iter().position(|f| get(f).abs() > 0.02).unwrap();
        let late = first(|f| f.left) as f32 - first(|f| f.right) as f32;
        // About 0.65 ms for a sound straight to the side: 31 samples.
        assert!((25.0..40.0).contains(&late), "{late}");
        let peak = |get: fn(&Frame) -> f32| f.iter().map(|f| get(f).abs()).fold(0.0, f32::max);
        assert!(peak(|f| f.right) > 2.0 * peak(|f| f.left));
    }

    #[test]
    fn a_shell_says_how_high_a_sound_is() {
        let hiss: Vec<f32> = (0..9600).map(|i| crate::audio::random(i, 1) - 0.5).collect();
        let power = |v: &[f32]| v.iter().map(|v| v * v).sum::<f32>();
        // How much of one pitch is left.
        let pitch = |v: &[f32], hz: f32| {
            let turn =
                |f: fn(f32) -> f32| v.iter().enumerate().map(|(i, v)| v * f(TAU * hz * i as f32 / 48_000.0)).sum();
            f32::hypot(turn(f32::sin), turn(f32::cos))
        };
        let from = |degrees: f32, v: &[f32]| {
            let (mut s, a) = (Shell::new(), degrees.to_radians());
            v.iter().map(|v| s.hear(*v, Vec3::new(0.0, a.sin(), -a.cos()), 48_000.0)).collect::<Vec<_>>()
        };
        let mut heard = Vec::new();
        for degrees in [-40.0, 0.0, 40.0, 90.0, 180.0] {
            let all = power(&from(degrees, &hiss)) / power(&hiss);
            assert!((0.6..1.6).contains(&all), "{degrees}: {all}");
            let of = |hz: f32| {
                let tone: Vec<f32> = (0..4800).map(|i| (TAU * hz * i as f32 / 48_000.0).sin()).collect();
                pitch(&from(degrees, &tone), hz) / pitch(&tone, hz)
            };
            heard.push((1..=12).map(|k| of(k as f32 * 1000.0)).collect::<Vec<f32>>());
        }
        for (i, a) in heard.iter().enumerate() {
            for b in &heard[..i] {
                let apart = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(apart > 0.25, "{apart}: {a:?} {b:?}");
            }
        }
    }

    #[test]
    fn a_clear_way_changes_nothing_and_a_wall_takes_the_brightness() {
        let hiss: Vec<Frame> = (0..4800).map(|i| Frame::from_mono(crate::audio::random(i, 1) - 0.5)).collect();
        let dials = Arc::new(WayDials::default());
        let mut clear = hiss.clone();
        Way::new(dials.clone(), false).run(&mut clear);
        assert_eq!(clear, hiss);
        dials.muffle.set(1.0);
        let mut walled = hiss.clone();
        Way::new(dials, false).run(&mut walled);
        let rough = |f: &[Frame]| f.windows(2).map(|w| (w[1].left - w[0].left).abs()).sum::<f32>();
        assert!(rough(&walled) < rough(&hiss) * 0.01, "{} {}", rough(&walled), rough(&hiss));
    }
}
