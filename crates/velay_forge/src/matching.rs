//! Motion matching ([`MotionMatch`]): the moment of the recorded movement that goes on best from how the figure stands
//! and leads where it is going, looked for again and again.

use crate::animator::{Animator, RigData};
use crate::clip::{Clip, LocalPose};
use crate::layered::PoseCarry;
use crate::limbs::{find, turned};
use glam::{Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use velay_core::mesh::Skeleton;
use velay_core::{Component, exact};

fn is_still(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}
fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

/// Picks what the entity's `Animator` plays from recorded movement, moment by moment: ten times a second it looks through
/// every frame of its clips for the one whose feet and hips go on best from the pose now and whose next half second
/// goes where the figure is going, and passes over to it without a jump. Starts, stops, turns and changes of pace come out
/// of the recordings, with no graph to draw. The more it has to choose from the better it is: a few minutes of walking,
/// running, stopping and turning, strafes and steps back. With only one walk and one run, leave it out: the standard game
/// blends those two by itself.
///
/// The standard game tells it how the entity moves and turns (a `CharacterController`, `Waypoints`, anything), or give
/// `go`. While `Animator.clip` is one it doesn't choose from and that ends by itself (a wave, a fall), it waits for the
/// end. To take over from it for good, switch it off and name another clip at once: a recording that travels would
/// otherwise carry the figure away from its entity. A walk or a run from another tool goes round and round here if it
/// ends as it began, whether or not its file says so.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct MotionMatch {
    pub enabled: bool,
    /// The clips to choose from. Empty: every one of the rig's that loops.
    pub clips: Vec<String>,
    /// Where the figure means to go, in the world, metres per second: what the stick says, before the body has got up to
    /// it. Unset, as the entity moves now.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub go: Option<[f32; 3]>,
    /// How much the way ahead counts against how smoothly the pose goes on: above 1 it answers sooner, below 1 it moves
    /// more evenly.
    pub lead: f32,
    /// Seconds between two looks.
    pub every: f32,
    /// Seconds in which what was left of the pose before dies away after a change.
    pub blend_time: f32,
    /// How much faster or slower than recorded a clip may play so that its feet keep up with the ground, as a share.
    pub stretch: f32,
    /// How the entity goes, in the world, metres per second, and how fast it turns to its left, in degrees per second. The
    /// standard game keeps them.
    #[serde(skip_serializing_if = "is_still")]
    pub going: [f32; 3],
    #[serde(skip_serializing_if = "is_zero")]
    pub turning: f32,
    /// Which way it faced last, in degrees. The standard game keeps it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub faced: Option<f32>,
    /// Seconds until the next look, and what the last one was for. Kept by the engine.
    #[serde(skip_serializing_if = "is_zero")]
    pub wait: f32,
    #[serde(skip_serializing_if = "is_still")]
    pub asked: [f32; 3],
    /// The clip it chose. Kept by the engine.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub chose: String,
    /// Why it isn't choosing, if something is wrong (no such clip, a rig without feet).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Component for MotionMatch {
    const NAME: &'static str = "MotionMatch";
}

impl Default for MotionMatch {
    fn default() -> Self {
        MotionMatch {
            enabled: true,
            clips: Vec::new(),
            go: None,
            lead: 1.0,
            every: 0.1,
            blend_time: 0.25,
            stretch: 0.2,
            going: [0.0; 3],
            turning: 0.0,
            faced: None,
            wait: 0.0,
            asked: [0.0; 3],
            chose: String::new(),
            error: None,
        }
    }
}

/// Frames a second the clips are looked at in.
const RATE: f32 = 30.0;
/// The longest all of a figure's clips may be together, in seconds.
const LONGEST: f32 = 1800.0;
/// How far ahead the way is compared, in seconds.
const AHEAD: [f32; 3] = [0.2, 0.4, 0.6];
/// Numbers to a frame: both feet, how they go, how the body goes, then the way ahead and the way faced there.
const WIDE: usize = 6 + 6 + 2 + AHEAD.len() * 4;
/// Of those, where each kind begins. Each is measured by its own spread.
const KINDS: [usize; 6] = [0, 6, 12, 14, 14 + AHEAD.len() * 2, WIDE];

/// The movement of some clips laid out to look through.
pub(crate) struct Moves {
    clips: Vec<Laid>,
    /// Which clip each frame is of, which of its frames, and whether it may be passed over to.
    frames: Vec<(u32, u32, bool)>,
    /// [`WIDE`] numbers for each.
    felt: Vec<f32>,
    /// One over the spread of each number's kind, or 0 where all are alike.
    scale: [f32; WIDE],
}

/// One clip: where the body goes in it and which way it faces, at even steps.
struct Laid {
    name: String,
    step: f32,
    loops: bool,
    /// The first of its frames in [`Moves::frames`].
    first: usize,
    /// The body's place over the ground as its clip has it, evened out, without what the clip's own `speed` adds.
    path: Vec<Vec2>,
    /// The way it faces, evened out.
    faces: Vec<Vec2>,
    /// How far the body goes each time round, in the clip.
    lap: Vec2,
    speed: f32,
}

const FORWARD: Vec2 = Vec2::new(0.0, -1.0);

/// `v` as one facing `f` sees it (x its right, y its back).
fn seen(f: Vec2, v: Vec2) -> Vec2 {
    // Its back is -f, its right is f turned a quarter: for (0, -1) that is (1, 0).
    Vec2::new(v.dot(Vec2::new(-f.y, f.x)), -v.dot(f))
}

/// The turn about the upright that brings `f` to straight ahead.
fn back_turn(f: Vec2) -> Quat {
    Quat::from_rotation_y(-exact::atan2(-f.x, -f.y))
}

/// Whether `clip` is one round of something, though its file doesn't say so: as it ends each bone stands as it did when it
/// began, and in between not all did.
fn ends_as_it_began(clip: &Clip, skel: &Skeleton) -> bool {
    if !(0.3..=4.0).contains(&clip.duration) {
        return false;
    }
    let [a, b, half] = [0.0, 1.0 - 1e-6, 0.5].map(|t| clip.sample(skel, clip.duration * t));
    let far = |x: &LocalPose, y: &LocalPose| {
        x.rotations.iter().zip(&y.rotations).map(|(x, y)| 1.0 - x.dot(*y).abs().min(1.0)).fold(0.0, f32::max)
    };
    // (Within about seven degrees, and moved by more than twelve.)
    far(&a, &b) < 0.002 && far(&a, &half) > 0.006
}

impl Laid {
    /// The two frames about `t` and how far it is on to the second.
    fn about(&self, t: f32) -> (usize, usize, f32) {
        let n = self.path.len();
        // (Within what a frame can be told apart by: a time written by hand may be anything.)
        let at = (t / self.step).clamp(0.0, 1e7);
        let i = at.floor() as usize;
        if self.loops { (i % n, (i + 1) % n, at.fract()) } else { (i.min(n - 1), (i + 1).min(n - 1), at.fract()) }
    }

    /// Where the body is `on` frames from frame `i`, going round as often as it takes; as the ground sees it.
    fn place(&self, i: usize, on: usize) -> Vec2 {
        let (n, k) = (self.path.len(), i + on);
        let (at, laps) = if self.loops { (k % n, k / n) } else { (k.min(n - 1), 0) };
        let marched = if self.loops { k } else { k.min(n - 1) } as f32 * self.step * self.speed;
        self.path[at] + self.lap * laps as f32 + FORWARD * marched
    }

    fn face(&self, i: usize, on: usize) -> Vec2 {
        let n = self.faces.len();
        self.faces[if self.loops { (i + on) % n } else { (i + on).min(n - 1) }]
    }
}

impl Moves {
    /// Lays out `names` of `rig`'s clips, or every one that loops.
    pub fn new(rig: &RigData, names: &[String]) -> Result<Moves, String> {
        let skel = &rig.skeleton;
        let feet = ["foot_l", "foot_r"].map(|n| find(skel, n));
        let [Some(left), Some(right)] = feet else {
            return Err("motion matching goes by the bones foot_l and foot_r, which this rig hasn't both".into());
        };
        let of: Vec<&Clip> = if names.is_empty() {
            rig.clips.iter().filter(|c| c.looping).collect()
        } else {
            names.iter().map(|n| rig.named(n)).collect::<Result<_, _>>()?
        };
        let of: Vec<&Clip> = of.into_iter().filter(|c| c.duration > 0.0).collect();
        if of.is_empty() {
            return Err("no clip here loops: name the ones to choose from in `clips`".into());
        }
        let long: f32 = of.iter().map(|c| c.duration).sum();
        if long > LONGEST {
            return Err(format!(
                "these clips are {long:.0} s long together; at most {LONGEST:.0} s can be looked through"
            ));
        }
        // (Some rigs have a bone on the ground above the hips: the hips are what both legs hang from.)
        let above = |b: usize| {
            std::iter::successors(Some(b), |b| skel.bones[*b].parent.map(|p| p as usize)).collect::<Vec<_>>()
        };
        let other = above(right);
        let hips = above(left).into_iter().skip(1).find(|b| other.contains(b)).unwrap_or(0);
        let rest = turned(&LocalPose::rest(skel).model_matrices(skel)[hips]);
        let mut out = Moves { clips: Vec::new(), frames: Vec::new(), felt: Vec::new(), scale: [1.0; WIDE] };
        for (which, c) in of.iter().enumerate() {
            let last = c.duration * (1.0 - 1e-6);
            let loops = c.looping || ends_as_it_began(c, skel);
            let n = ((c.duration * RATE).ceil() as usize).max(2);
            let step = c.duration / if loops { n } else { n - 1 } as f32;
            // The hips, then both feet, in each frame.
            let at = |t: f32| {
                let m = c.sample(skel, t.min(last)).model_matrices(skel);
                [hips, left, right].map(|b| m[b])
            };
            let poses: Vec<[Mat4; 3]> = (0..n).map(|i| at(i as f32 * step)).collect();
            let ground = |m: &[Mat4; 3]| Vec2::new(m[0].w_axis.x, m[0].w_axis.z);
            let raw: Vec<Vec2> = poses.iter().map(ground).collect();
            // How the hips are turned about the upright alone: bent over or lying down they still face one way. On
            // their head they face none, and it stays the last.
            let mut last_faced = FORWARD;
            let faced: Vec<Vec2> = (poses.iter())
                .map(|m| {
                    let q = turned(&m[0]) * rest.inverse();
                    if q.y * q.y + q.w * q.w > 0.05 {
                        let f = Quat::from_xyzw(0.0, q.y, 0.0, q.w).normalize() * Vec3::NEG_Z;
                        last_faced = Vec2::new(f.x, f.z).normalize_or(last_faced);
                    }
                    last_faced
                })
                .collect();
            let start = raw[0];
            let lap = if loops { ground(&at(last)) - start } else { Vec2::ZERO };
            // What goes round and round goes evenly, and faces one way: its own, unless it is made for another. (Its
            // sway stays in it, or its feet would slide.) A recording goes where its body went, without the sway.
            let (path, faces) = if loops {
                let mean = faced.iter().sum::<Vec2>().normalize_or(FORWARD);
                let mean = if mean.dot(FORWARD) > 0.7 { FORWARD } else { mean };
                let lap = if lap.length() < 0.05 { Vec2::ZERO } else { lap };
                (
                    (0..n).map(|i| start * (lap != Vec2::ZERO) as u8 as f32 + lap * (i as f32 / n as f32)).collect(),
                    vec![mean; n],
                )
            } else {
                let w = (0.4 / step) as usize;
                let even = |v: &[Vec2], i: usize| {
                    // (As many on either side, so that the ends stay where they are.)
                    let w = w.min(i).min(n - 1 - i);
                    v[i - w..=i + w].iter().sum::<Vec2>() / (2 * w + 1) as f32
                };
                (
                    (0..n).map(|i| even(&raw, i)).collect(),
                    (0..n).map(|i| even(&faced, i).normalize_or(faced[i])).collect(),
                )
            };
            let laid = Laid {
                name: c.name.clone(),
                step,
                loops,
                first: out.frames.len(),
                path,
                faces,
                lap: if lap.length() < 0.05 { Vec2::ZERO } else { lap },
                speed: c.speed,
            };
            let stands: Vec<[Vec3; 2]> = (poses.iter().enumerate())
                .map(|(i, m)| {
                    [m[1], m[2]].map(|m| {
                        let at = m.w_axis.truncate();
                        let flat = seen(laid.faces[i], Vec2::new(at.x, at.z) - laid.path[i]);
                        Vec3::new(flat.x, at.y, flat.y)
                    })
                })
                .collect();
            let far = (AHEAD[AHEAD.len() - 1] / step).ceil() as usize;
            for i in 0..n {
                let next = if loops { (i + 1) % n } else { (i + 1).min(n - 1) };
                for p in stands[i] {
                    out.felt.extend(p.to_array());
                }
                for (to, from) in stands[next].iter().zip(stands[i]) {
                    out.felt.extend(((*to - from) / step).to_array());
                }
                let (here, face) = (laid.place(i, 0), laid.face(i, 0));
                out.felt.extend((seen(face, laid.place(i, 1) - here) / step).to_array());
                let on = AHEAD.map(|t| (t / step).round() as usize);
                on.iter().for_each(|on| out.felt.extend(seen(face, laid.place(i, *on) - here).to_array()));
                on.iter().for_each(|on| out.felt.extend(seen(face, laid.face(i, *on)).to_array()));
                // (Too near its end there is no telling where it leads.)
                out.frames.push((which as u32, i as u32, loops || i + far < n));
            }
            out.clips.push(laid);
        }
        if !out.frames.iter().any(|f| f.2) {
            return Err(format!("every one of these clips is shorter than {} s", AHEAD[AHEAD.len() - 1]));
        }
        // Metres, metres a second and ways faced are told apart by how much each differs among these clips.
        for k in KINDS.windows(2) {
            let (mut sum, mut square, mut many) = ([0.0f64; WIDE], [0.0f64; WIDE], 0.0);
            for f in out.felt.chunks(WIDE) {
                for i in k[0]..k[1] {
                    sum[i] += f[i] as f64;
                    square[i] += (f[i] * f[i]) as f64;
                }
                many += 1.0;
            }
            let of = |i: usize| (square[i] / many - (sum[i] / many).powi(2)).max(0.0);
            let spread = ((k[0]..k[1]).map(of).sum::<f64>() / (k[1] - k[0]) as f64).sqrt() as f32;
            // (What is the same in all of them can tell none from another.)
            out.scale[k[0]..k[1]].fill(if spread > 0.02 { 1.0 / spread.max(0.05) } else { 0.0 });
        }
        Ok(out)
    }

    /// The clip called `name`, if it is one of them.
    fn clip(&self, name: &str) -> Option<&Laid> {
        self.clips.iter().find(|c| c.name == name)
    }

    fn felt(&self, i: usize) -> &[f32] {
        &self.felt[i * WIDE..(i + 1) * WIDE]
    }

    /// How badly frame `i` suits what is asked for, or something above `best` if it is worse than that.
    fn misfit(&self, i: usize, asked: &[f32; WIDE], weight: &[f32; WIDE], best: f32) -> f32 {
        let f = self.felt(i);
        let mut sum = 0.0;
        for k in KINDS.windows(2) {
            for j in k[0]..k[1] {
                let d = (f[j] - asked[j]) * weight[j];
                sum += d * d;
            }
            if sum > best {
                break;
            }
        }
        sum
    }
}

impl MotionMatch {
    /// Chooses what `a` plays next, before its time goes on by `dt`. `own` is which way the entity stands in the world.
    /// True where it passes over to another moment, which the pose must be carried over to.
    pub(crate) fn choose(&mut self, moves: &Moves, rig: &RigData, a: &mut Animator, own: Quat, dt: f32) -> bool {
        let playing = moves.clip(&a.clip);
        // A clip of the game's own is let be until its end, if it has one.
        let gesture = playing.is_none()
            && a.clip != self.chose
            && rig.clip(&a.clip).is_some_and(|c| !c.loops(a.looping) && a.time < c.duration);
        if a.blend_to.is_some() || gesture || !a.playing {
            return false;
        }
        // (Whatever gait the standard game had mixed in goes, and is seen out like any other change.)
        let mixed = a.mix.take().is_some() && std::mem::take(&mut a.mix_weight) > 0.0;
        let tidy = |v: [f32; 3]| {
            let v = Vec3::from_array(v);
            if v.is_finite() { v.clamp_length_max(50.0) } else { Vec3::ZERO }
        };
        let going = tidy(self.going);
        let want = self.go.map_or(going, tidy);
        let now = playing.map(|c| (c, c.first + c.about(a.time).0));
        let ends = playing.is_some_and(|c| !c.loops && a.time + AHEAD[1] > c.step * (c.path.len() - 1) as f32);
        self.wait -= dt;
        let turned = (want - Vec3::from_array(self.asked)).length() > 0.5;
        if now.is_some() && self.wait > 0.0 && !turned && !(ends && self.wait > 0.05) {
            self.pace(moves, now.map(|n| n.1), going, a);
            return mixed;
        }
        (self.wait, self.asked) = (self.every.max(dt), want.to_array());

        // What is asked for: to go on from here, along the way it will take.
        let mut asked = [0.0; WIDE];
        let mut weight = moves.scale;
        // (Each kind counts as one, however many numbers it is told in.)
        for k in KINDS.windows(2) {
            let lead = if k[0] >= KINDS[3] { self.lead.max(0.0) * 1.5 } else { 1.0 };
            weight[k[0]..k[1]].iter_mut().for_each(|w| *w *= lead / ((k[1] - k[0]) as f32).sqrt());
        }
        match now {
            Some((_, i)) => asked[..KINDS[2]].copy_from_slice(&moves.felt(i)[..KINDS[2]]),
            None => weight[..KINDS[2]].fill(0.0),
        }
        let back = own.inverse();
        let measured = going;
        let [going, want] = [going, want].map(|v| {
            let v = back * v;
            Vec2::new(v.x, v.z)
        });
        asked[KINDS[2]..KINDS[3]].copy_from_slice(&going.to_array());
        let turn = if self.turning.is_finite() { self.turning.clamp(-720.0, 720.0).to_radians() } else { 0.0 };
        for (k, t) in AHEAD.iter().enumerate() {
            // It gets up to the speed it means to have within a third of a second or so.
            let quick: f32 = 6.0;
            let at = want * *t + (going - want) * ((1.0 - exact::exp(-quick * t)) / quick);
            asked[KINDS[3] + k * 2..][..2].copy_from_slice(&at.to_array());
            let (s, c) = (exact::sin(turn * t), exact::cos(turn * t));
            asked[KINDS[4] + k * 2..][..2].copy_from_slice(&[-s, -c]);
        }

        let as_is = match now {
            Some((_, i)) if !ends => moves.misfit(i, &asked, &weight, f32::MAX),
            _ => f32::MAX,
        };
        let (mut best, mut least) = (None, f32::MAX);
        for (i, (_, _, may)) in moves.frames.iter().enumerate() {
            if *may {
                let m = moves.misfit(i, &asked, &weight, least);
                if m < least {
                    (best, least) = (Some(i), m);
                }
            }
        }
        // Something has to be won by it, and more than a step along the same clip.
        let better = least < as_is * 0.8 - 0.01;
        let chosen = best.filter(|_| better).map(|i| (i, moves.frames[i]));
        let moved = chosen.is_some_and(|(_, (c, f, _))| {
            let to = &moves.clips[c as usize];
            let at = f as f32 * to.step;
            let same = a.clip == to.name && {
                let len = to.step * to.path.len() as f32;
                let d = (at - a.time).rem_euclid(len);
                d.min(len - d) < 0.15
            };
            if !same {
                (a.clip, a.time, a.finished) = (to.name.clone(), at, false);
                self.chose.clone_from(&to.name);
            }
            !same
        });
        let now = moves.clip(&a.clip).map(|c| c.first + c.about(a.time).0);
        self.pace(moves, now, measured, a);
        moved || mixed
    }

    /// Plays frame `now` a little faster or slower, so that its feet keep up with the ground, which passes at `going`.
    fn pace(&self, moves: &Moves, now: Option<usize>, going: Vec3, a: &mut Animator) {
        let Some(now) = now else { return };
        let own = Vec2::new(moves.felt(now)[KINDS[2]], moves.felt(now)[KINDS[2] + 1]).length();
        let goes = going.with_y(0.0).length();
        let most = self.stretch.clamp(0.0, 0.9);
        a.speed = if own > 0.3 && goes > 0.3 { (goes / own).clamp(1.0 - most, 1.0 + most) } else { 1.0 };
    }
}

impl Moves {
    /// Whether clip `name` goes round, if it is one of these.
    pub fn loops(&self, name: &str) -> Option<bool> {
        self.clip(name).map(|c| c.loops)
    }

    /// How far clip `name` takes the body from `from` to `to`, as it faces itself, if it is one of these.
    pub fn travel(&self, name: &str, from: f32, to: f32) -> Option<Vec3> {
        let c = self.clip(name)?;
        let at = |t: f32| {
            let long = c.step * if c.loops { c.path.len() } else { c.path.len() - 1 } as f32;
            let (i, j, f) = c.about(if c.loops { t.rem_euclid(long) } else { t.min(long) });
            let on = if c.loops && j < i { c.lap } else { Vec2::ZERO };
            let laps = if c.loops { (t / long).floor() } else { 0.0 };
            let marched = FORWARD * c.speed * if c.loops { t } else { t.clamp(0.0, long) };
            (c.path[i].lerp(c.path[j] + on, f) + c.lap * laps + marched, c.faces[i].lerp(c.faces[j], f))
        };
        let ((a, _), (b, face)) = (at(from), at(to));
        let went = seen(face.normalize_or(FORWARD), b - a);
        Some(Vec3::new(went.x, 0.0, went.y))
    }

    /// Takes out of `pose`, which clip `name` has at `t`, where the clip has gone and the way it has turned: the entity does
    /// those. Nothing where it isn't one of these.
    pub fn stand_still(&self, name: &str, t: f32, pose: &mut LocalPose, root: usize) {
        let Some(c) = self.clip(name) else { return };
        let (i, j, f) = c.about(t);
        // (From the last frame of a round to the first of the next is on, not back.)
        let on = if c.loops && j < i { c.lap } else { Vec2::ZERO };
        let path = c.path[i].lerp(c.path[j] + on, f);
        let turn = back_turn(c.faces[i].lerp(c.faces[j], f).normalize_or(FORWARD));
        pose.translations[root] = turn * (pose.translations[root] - Vec3::new(path.x, 0.0, path.y));
        pose.rotations[root] = (turn * pose.rotations[root]).normalize();
    }
}

/// Lays out clips once for all the figures that share them.
#[derive(Default)]
pub(crate) struct MovesKept(Vec<Sheet>);

struct Sheet {
    /// Ticks since a figure asked for it.
    unasked: u32,
    rig: Arc<RigData>,
    names: Vec<String>,
    moves: Result<Arc<Moves>, String>,
}

impl MovesKept {
    pub fn of(&mut self, rig: &Arc<RigData>, names: &[String]) -> Result<Arc<Moves>, String> {
        if let Some(k) = self.0.iter_mut().find(|k| Arc::ptr_eq(&k.rig, rig) && k.names == names) {
            k.unasked = 0;
            return k.moves.clone();
        }
        let moves = Moves::new(rig, names).map(Arc::new);
        self.0.push(Sheet { unasked: 0, rig: rig.clone(), names: names.to_vec(), moves: moves.clone() });
        moves
    }

    /// Call every tick: lets go of what nothing has asked for in a while.
    pub fn sweep(&mut self) {
        self.0.iter_mut().for_each(|k| k.unasked += 1);
        self.0.retain(|k| k.unasked < 600);
    }
}

/// The carry that takes a figure over to what was chosen.
pub(crate) fn carried(m: &MotionMatch) -> PoseCarry {
    PoseCarry { over: m.blend_time.max(1e-3), ..Default::default() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animator::standard_rig;
    use crate::layered::root_bone;

    /// The standard rig with a walk backwards, and a recording that walks, turns left in an arc and stops.
    fn rig() -> Arc<RigData> {
        let std = standard_rig();
        let walk = std.clip("walk").unwrap();
        let mut back = walk.clone();
        (back.name, back.speed) = ("back".into(), -walk.speed);
        for t in &mut back.tracks {
            t.rotations.reverse();
            t.translations.reverse();
            t.times = t.times.iter().rev().map(|x| walk.duration - x).collect();
        }
        // Walked on the spot in the clip, so carried along by hand here.
        let skel = &std.skeleton;
        let n = 180;
        let mut arc = Clip { name: "arc".into(), duration: n as f32 / 30.0, ..Default::default() };
        let mut tracks: Vec<crate::clip::Track> =
            (skel.bones.iter()).map(|b| crate::clip::Track { bone: b.name.clone(), ..Default::default() }).collect();
        let (mut at, mut yaw) = (Vec3::ZERO, 0.0f32);
        for i in 0..=n {
            let t = i as f32 / 30.0;
            let p = walk.sample(skel, walk.moment(t, true));
            let turn = Quat::from_rotation_y(yaw);
            for (b, tr) in tracks.iter_mut().enumerate() {
                let root = b == root_bone(skel);
                tr.times.push(t);
                tr.rotations.push(if root { turn * p.rotations[b] } else { p.rotations[b] });
                tr.translations.push(if root { at + turn * p.translations[b] } else { p.translations[b] });
            }
            at += turn * Vec3::NEG_Z * walk.speed / 30.0;
            yaw += (90.0f32 / 30.0).to_radians() * (t > 2.0) as u8 as f32;
        }
        arc.tracks = tracks;
        let mut clips = std.clips.clone();
        clips.extend([back, arc]);
        Arc::new(RigData { skeleton: std.skeleton.clone(), clips, morph_targets: Vec::new() })
    }

    fn play(m: &mut MotionMatch, moves: &Moves, rig: &RigData, a: &mut Animator, secs: f32) -> usize {
        let mut passed = 0;
        for _ in 0..(secs * 60.0) as usize {
            passed += m.choose(moves, rig, a, Quat::IDENTITY, 1.0 / 60.0) as usize;
            a.time += a.speed / 60.0;
        }
        passed
    }

    #[test]
    fn it_plays_what_goes_the_same_way() {
        let rig = rig();
        let moves = Moves::new(&rig, &[]).unwrap();
        let (mut m, mut a) = (MotionMatch::default(), Animator::default());
        assert!(play(&mut m, &moves, &rig, &mut a, 1.0) <= 1);
        assert_eq!(a.clip, "idle");
        for (go, clip) in [(-1.25, "walk"), (-3.2, "run"), (1.25, "back"), (0.0, "idle")] {
            m.going = [0.0, 0.0, go];
            let passed = play(&mut m, &moves, &rig, &mut a, 2.0);
            assert_eq!(a.clip, clip, "at {go}");
            assert!((1..=4).contains(&passed), "{passed} changes for one of pace");
        }
        // Turned about, the same way through the world is a walk backwards.
        m.going = [0.0, 0.0, -1.25];
        for _ in 0..30 {
            m.choose(&moves, &rig, &mut a, Quat::from_rotation_y(std::f32::consts::PI), 1.0 / 60.0);
        }
        assert_eq!(a.clip, "back");
        // A gesture is let be until it is over.
        (a.clip, a.time) = ("point".into(), 0.0);
        assert!(!m.choose(&moves, &rig, &mut a, Quat::IDENTITY, 0.1) && a.clip == "point");
        // (Though it follows another that has just ended.)
        a.finished = true;
        assert!(!m.choose(&moves, &rig, &mut a, Quat::IDENTITY, 0.1) && a.clip == "point");
        a.time = 60.0;
        assert!(m.choose(&moves, &rig, &mut a, Quat::IDENTITY, 0.1) && a.clip == "walk");
        // What goes round for ever isn't one, nor is what it chose from another list.
        let few = Moves::new(&rig, &["run".to_string()]).unwrap();
        for clip in ["idle", "walk"] {
            let mut a = Animator { clip: clip.into(), ..Default::default() };
            assert!(m.choose(&few, &rig, &mut a, Quat::IDENTITY, 0.1) && a.clip == "run");
        }
        m.chose = "point".into();
        (a.clip, a.time) = ("point".into(), 0.0);
        assert!(m.choose(&few, &rig, &mut a, Quat::IDENTITY, 0.1));
    }

    #[test]
    fn a_change_of_pace_keeps_the_feet_in_step() {
        let rig = rig();
        let names = ["walk".to_string(), "run".to_string()];
        let moves = Moves::new(&rig, &names).unwrap();
        let walk = rig.clip("walk").unwrap().duration;
        let gap = |a: usize, b: usize| {
            let (a, b) = (moves.felt(a), moves.felt(b));
            (0..6).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
        };
        let (mut kept, mut any) = (0.0, 0.0);
        for k in 0..8 {
            let mut m =
                MotionMatch { going: [0.0, 0.0, -1.25], go: Some([0.0, 0.0, -3.2]), lead: 2.0, ..Default::default() };
            let mut a = Animator { clip: "walk".into(), time: walk * k as f32 / 8.0, ..Default::default() };
            let from = moves.clips[0].about(a.time).0;
            assert!(m.choose(&moves, &rig, &mut a, Quat::IDENTITY, 1.0 / 60.0) && a.clip == "run");
            let run = &moves.clips[1];
            kept += gap(from, run.first + run.about(a.time).0);
            any += (0..run.path.len()).map(|i| gap(from, run.first + i)).sum::<f32>() / run.path.len() as f32;
        }
        assert!(kept < any * 0.7, "{kept} of {any}");
    }

    #[test]
    fn a_recording_is_followed_round_its_bends() {
        let rig = rig();
        let moves = Moves::new(&rig, &["arc".to_string(), "idle".to_string()]).unwrap();
        // Turning left it takes the bend, going straight the start of it.
        for (turning, late) in [(90.0, true), (0.0, false)] {
            let mut m = MotionMatch { going: [0.0, 0.0, -1.25], turning, ..Default::default() };
            let mut a = Animator::default();
            m.choose(&moves, &rig, &mut a, Quat::IDENTITY, 1.0 / 60.0);
            assert_eq!(a.clip, "arc");
            assert_eq!(a.time > 1.7, late, "{turning}: {}", a.time);
            // It never runs off its end.
            for _ in 0..1200 {
                m.choose(&moves, &rig, &mut a, Quat::IDENTITY, 1.0 / 60.0);
                a.time += a.speed / 60.0;
                assert!(a.time < 6.0);
            }
        }
        // Wherever in it, the figure stands over its entity and faces ahead, and what it travels is ahead too.
        let (clip, skel) = (rig.clip("arc").unwrap(), &rig.skeleton);
        let root = root_bone(skel);
        for t in [0.5, 3.0, 4.5] {
            let mut p = clip.sample(skel, t);
            moves.stand_still("arc", t, &mut p, root);
            assert!(p.translations[root].with_y(0.0).length() < 0.1, "{:?}", p.translations[root]);
            assert!((p.rotations[root] * Vec3::NEG_Z).z < -0.93, "{:?}", p.rotations[root] * Vec3::NEG_Z);
            let went = moves.travel("arc", t, t + 0.1).unwrap() * 10.0;
            assert!((went - Vec3::NEG_Z * 1.25).length() < 0.3, "{went}");
        }
    }

    #[test]
    fn what_can_not_be_says_why() {
        let rig = standard_rig();
        let mut long = RigData { skeleton: rig.skeleton.clone(), clips: rig.clips.clone(), morph_targets: Vec::new() };
        long.clips[0].duration = 1e30;
        let name = long.clips[0].name.clone();
        assert!(Moves::new(&long, &[name]).err().unwrap().contains("long together"));
        assert!(Moves::new(&rig, &["fly".to_string()]).err().unwrap().contains("fly"));
        let bare = RigData { skeleton: Default::default(), clips: rig.clips.clone(), morph_targets: Vec::new() };
        assert!(Moves::new(&bare, &[]).err().unwrap().contains("foot_l"));
    }

    #[test]
    fn a_time_written_by_hand_does_no_harm() {
        let rig = rig();
        let moves = Moves::new(&rig, &[]).unwrap();
        for time in [f32::MAX, f32::INFINITY, -1e30] {
            let (mut m, mut a) = (MotionMatch::default(), Animator { time, clip: "walk".into(), ..Default::default() });
            (m.going, m.turning, m.wait) = ([1e39f64 as f32; 3], f32::INFINITY, 1.0);
            m.choose(&moves, &rig, &mut a, Quat::IDENTITY, 1.0 / 60.0);
            m.choose(&moves, &rig, &mut a, Quat::IDENTITY, 2.0);
            assert!(a.speed.is_finite() && a.time.is_finite(), "{} {}", a.speed, a.time);
        }
    }

    #[test]
    fn it_sets_off_while_it_turns() {
        // Not one of its clips turns, so turning tells it nothing.
        let rig = standard_rig();
        let moves = Moves::new(&rig, &[]).unwrap();
        let (mut m, mut a) = (MotionMatch::default(), Animator::default());
        (m.going, m.turning) = ([0.0, 0.0, -1.25], 90.0);
        play(&mut m, &moves, &rig, &mut a, 0.5);
        assert_eq!(a.clip, "walk");
    }

    #[test]
    fn a_walk_from_another_tool_goes_round() {
        // Its file says nothing of going round, and its travel is on a bone below one on the ground.
        let std = standard_rig();
        let mut skel = std.skeleton.clone();
        let ground = velay_core::mesh::Bone {
            name: "ground".into(),
            parent: None,
            rest: Default::default(),
            inverse_bind: Mat4::IDENTITY.to_cols_array(),
        };
        for b in &mut skel.bones {
            b.parent = Some(b.parent.map_or(0, |p| p + 1));
        }
        skel.bones.insert(0, ground);
        let mut walk = std.clip("walk").unwrap().clone();
        let hips = std.skeleton.bones[0].name.clone();
        let long = walk.duration;
        for t in walk.tracks.iter_mut().filter(|t| t.bone == hips) {
            for (at, p) in t.times.iter().zip(&mut t.translations) {
                p.z -= 1.25 * at;
            }
        }
        (walk.looping, walk.speed) = (false, 0.0);
        let rig = RigData { skeleton: skel, clips: vec![walk], morph_targets: Vec::new() };
        let moves = Moves::new(&rig, &["walk".to_string()]).unwrap();
        assert!(moves.clips[0].loops);
        let (mut m, mut a) = (MotionMatch { going: [0.0, 0.0, -1.25], ..Default::default() }, Animator::default());
        assert!(m.choose(&moves, &rig, &mut a, Quat::IDENTITY, 1.0 / 60.0));
        assert_eq!((a.clip.as_str(), moves.loops("walk")), ("walk", Some(true)));
        assert_eq!(play(&mut m, &moves, &rig, &mut a, 5.0), 0, "round and round, without a jump");
        assert!((a.speed - 1.0).abs() < 0.05, "{}", a.speed);
        for t in [0.1, long * 0.7, long * 0.99] {
            let mut p = rig.clips[0].sample(&rig.skeleton, t);
            moves.stand_still("walk", t, &mut p, 0);
            let hips = p.model_matrices(&rig.skeleton)[1].w_axis.truncate();
            assert!(hips.with_y(0.0).length() < 0.12, "{t}: {hips}");
            let went = moves.travel("walk", t, t + 0.2).unwrap() * 5.0;
            assert!((went - Vec3::NEG_Z * 1.25).length() < 0.05, "{t}: {went}");
        }
    }
}
