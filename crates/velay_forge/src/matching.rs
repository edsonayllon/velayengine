//! Motion matching ([`MotionMatch`]): the moment of the recorded movement that goes on best from how the figure stands
//! and leads where it is going, looked for again and again.

use crate::animator::{Animator, RigData};
use crate::clip::{Clip, LocalPose};
use crate::layered::{PoseCarry, root_bone};
use crate::limbs::find;
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use velay_core::Component;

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
/// `go`. While `Animator.clip` is one it doesn't choose from (a wave, a fall), it waits for that to end.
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
            error: None,
        }
    }
}

/// Frames a second the clips are looked at in.
const RATE: f32 = 30.0;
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
    /// One over the spread of each number's kind.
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
    Quat::from_rotation_y(-(-f.x).atan2(-f.y))
}

impl Laid {
    /// The two frames about `t` and how far it is on to the second.
    fn about(&self, t: f32) -> (usize, usize, f32) {
        let n = self.path.len();
        let at = (t / self.step).max(0.0);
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
        let root = root_bone(skel);
        let rest = skel.bones[root].rest.rotation;
        let mut out = Moves { clips: Vec::new(), frames: Vec::new(), felt: Vec::new(), scale: [1.0; WIDE] };
        for (which, c) in of.iter().enumerate() {
            let n = ((c.duration * RATE).ceil() as usize).max(2);
            let step = c.duration / if c.looping { n } else { n - 1 } as f32;
            let last = c.duration * (1.0 - 1e-6);
            let poses: Vec<LocalPose> = (0..n).map(|i| c.sample(skel, (i as f32 * step).min(last))).collect();
            let ground = |p: &LocalPose| Vec2::new(p.translations[root].x, p.translations[root].z);
            let raw: Vec<Vec2> = poses.iter().map(ground).collect();
            let faced: Vec<Vec2> = (poses.iter())
                .map(|p| {
                    let f = p.rotations[root] * rest.inverse() * Vec3::NEG_Z;
                    Vec2::new(f.x, f.z).normalize_or(FORWARD)
                })
                .collect();
            let start = raw[0];
            let lap = if c.looping { ground(&c.sample(skel, last)) - start } else { Vec2::ZERO };
            // What goes round and round goes evenly, and faces one way: its own, unless it is made for another. (Its
            // sway stays in it, or its feet would slide.) A recording goes where its body went, without the sway.
            let (path, faces) = if c.looping {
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
                loops: c.looping,
                first: out.frames.len(),
                path,
                faces,
                lap: if lap.length() < 0.05 { Vec2::ZERO } else { lap },
                speed: c.speed,
            };
            let stands: Vec<[Vec3; 2]> = (poses.iter().enumerate())
                .map(|(i, p)| {
                    let m = p.model_matrices(skel);
                    [left, right].map(|b| {
                        let at = m[b].w_axis.truncate();
                        let flat = seen(laid.faces[i], Vec2::new(at.x, at.z) - laid.path[i]);
                        Vec3::new(flat.x, at.y, flat.y)
                    })
                })
                .collect();
            let far = (AHEAD[AHEAD.len() - 1] / step).ceil() as usize;
            for i in 0..n {
                let next = if c.looping { (i + 1) % n } else { (i + 1).min(n - 1) };
                for p in stands[i] {
                    out.felt.extend(p.to_array());
                }
                for k in 0..2 {
                    out.felt.extend(((stands[next][k] - stands[i][k]) / step).to_array());
                }
                let (here, face) = (laid.place(i, 0), laid.face(i, 0));
                out.felt.extend((seen(face, laid.place(i, 1) - here) / step).to_array());
                let on = AHEAD.map(|t| (t / step).round() as usize);
                on.iter().for_each(|on| out.felt.extend(seen(face, laid.place(i, *on) - here).to_array()));
                on.iter().for_each(|on| out.felt.extend(seen(face, laid.face(i, *on)).to_array()));
                // (Too near its end there is no telling where it leads.)
                out.frames.push((which as u32, i as u32, c.looping || i + far < n));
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
            out.scale[k[0]..k[1]].fill(1.0 / spread.max(0.05));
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
    pub(crate) fn choose(&mut self, moves: &Moves, a: &mut Animator, own: Quat, dt: f32) -> bool {
        let playing = moves.clip(&a.clip);
        if a.blend_to.is_some()
            || (playing.is_none() && !a.finished && !a.clip.is_empty() && a.error.is_none())
            || !a.playing
        {
            return false;
        }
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
            self.pace(moves, now.map(|n| n.1), want, a);
            return false;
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
        let [going, want] = [going, want].map(|v| {
            let v = back * v;
            Vec2::new(v.x, v.z)
        });
        asked[KINDS[2]..KINDS[3]].copy_from_slice(&going.to_array());
        let turn = if self.turning.is_finite() { self.turning.clamp(-720.0, 720.0).to_radians() } else { 0.0 };
        for (k, t) in AHEAD.iter().enumerate() {
            // It gets up to the speed it means to have within a third of a second or so.
            let quick = 6.0;
            let at = want * *t + (going - want) * ((1.0 - (-quick * t).exp()) / quick);
            asked[KINDS[3] + k * 2..][..2].copy_from_slice(&at.to_array());
            let (s, c) = (turn * t).sin_cos();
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
                (a.mix, a.mix_weight, a.looping) = (None, 0.0, None);
            }
            !same
        });
        let now = moves.clip(&a.clip).map(|c| c.first + c.about(a.time).0);
        self.pace(moves, now, Vec3::new(want.x, 0.0, want.y), a);
        moved
    }

    /// Plays frame `now` a little faster or slower, so that its feet keep up with `want` metres a second.
    fn pace(&self, moves: &Moves, now: Option<usize>, want: Vec3, a: &mut Animator) {
        let Some(now) = now else { return };
        let own = Vec2::new(moves.felt(now)[KINDS[2]], moves.felt(now)[KINDS[2] + 1]).length();
        let want = want.with_y(0.0).length();
        let most = self.stretch.clamp(0.0, 0.9);
        a.speed = if own > 0.3 && want > 0.3 { (want / own).clamp(1.0 - most, 1.0 + most) } else { 1.0 };
    }
}

impl Moves {
    /// Takes out of `pose`, which clip `name` has at `t`, where the clip has gone and the way it has turned: the entity does
    /// those. Gives the turn, for what else is told in the clip's space.
    pub fn stand_still(&self, name: &str, t: f32, pose: &mut LocalPose, root: usize) -> Quat {
        let Some(c) = self.clip(name) else { return Quat::IDENTITY };
        let (i, j, f) = c.about(t);
        // (From the last frame of a round to the first of the next is on, not back.)
        let on = if c.loops && j < i { c.lap } else { Vec2::ZERO };
        let path = c.path[i].lerp(c.path[j] + on, f);
        let turn = back_turn(c.faces[i].lerp(c.faces[j], f).normalize_or(FORWARD));
        pose.translations[root] = turn * (pose.translations[root] - Vec3::new(path.x, 0.0, path.y));
        pose.rotations[root] = (turn * pose.rotations[root]).normalize();
        turn
    }
}

/// Lays out clips once for all the figures that share them.
#[derive(Default)]
pub(crate) struct MovesKept(Vec<Sheet>);

struct Sheet {
    rig: Arc<RigData>,
    names: Vec<String>,
    moves: Result<Arc<Moves>, String>,
}

impl MovesKept {
    pub fn of(&mut self, rig: &Arc<RigData>, names: &[String]) -> Result<Arc<Moves>, String> {
        if let Some(k) = self.0.iter().find(|k| Arc::ptr_eq(&k.rig, rig) && k.names == names) {
            return k.moves.clone();
        }
        let moves = Moves::new(rig, names).map(Arc::new);
        if self.0.len() >= 16 {
            self.0.remove(0);
        }
        self.0.push(Sheet { rig: rig.clone(), names: names.to_vec(), moves: moves.clone() });
        moves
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
    use crate::layered::travel;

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

    fn play(m: &mut MotionMatch, moves: &Moves, a: &mut Animator, secs: f32) -> usize {
        let mut passed = 0;
        for _ in 0..(secs * 60.0) as usize {
            passed += m.choose(moves, a, Quat::IDENTITY, 1.0 / 60.0) as usize;
            a.time += a.speed / 60.0;
        }
        passed
    }

    #[test]
    fn it_plays_what_goes_the_same_way() {
        let rig = rig();
        let moves = Moves::new(&rig, &[]).unwrap();
        let (mut m, mut a) = (MotionMatch::default(), Animator::default());
        assert!(play(&mut m, &moves, &mut a, 1.0) <= 1);
        assert_eq!(a.clip, "idle");
        for (go, clip) in [(-1.25, "walk"), (-3.2, "run"), (1.25, "back"), (0.0, "idle")] {
            m.going = [0.0, 0.0, go];
            let passed = play(&mut m, &moves, &mut a, 2.0);
            assert_eq!(a.clip, clip, "at {go}");
            assert!((1..=4).contains(&passed), "{passed} changes for one of pace");
        }
        // Turned about, the same way through the world is a walk backwards.
        m.going = [0.0, 0.0, -1.25];
        for _ in 0..30 {
            m.choose(&moves, &mut a, Quat::from_rotation_y(std::f32::consts::PI), 1.0 / 60.0);
        }
        assert_eq!(a.clip, "back");
        // A gesture is let be until it is over.
        (a.clip, a.time) = ("point".into(), 0.0);
        assert!(!m.choose(&moves, &mut a, Quat::IDENTITY, 0.1) && a.clip == "point");
        a.finished = true;
        assert!(m.choose(&moves, &mut a, Quat::IDENTITY, 0.1) && a.clip == "walk");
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
            assert!(m.choose(&moves, &mut a, Quat::IDENTITY, 1.0 / 60.0) && a.clip == "run");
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
            m.choose(&moves, &mut a, Quat::IDENTITY, 1.0 / 60.0);
            assert_eq!(a.clip, "arc");
            assert_eq!(a.time > 1.7, late, "{turning}: {}", a.time);
            // It never runs off its end.
            for _ in 0..1200 {
                m.choose(&moves, &mut a, Quat::IDENTITY, 1.0 / 60.0);
                a.time += a.speed / 60.0;
                assert!(a.time < 6.0);
            }
        }
        // Wherever in it, the figure stands over its entity and faces ahead, and what it travels is ahead too.
        let (clip, skel) = (rig.clip("arc").unwrap(), &rig.skeleton);
        let root = root_bone(skel);
        for t in [0.5, 3.0, 4.5] {
            let mut p = clip.sample(skel, t);
            let turn = moves.stand_still("arc", t, &mut p, root);
            assert!(p.translations[root].with_y(0.0).length() < 0.1, "{:?}", p.translations[root]);
            assert!((p.rotations[root] * Vec3::NEG_Z).z < -0.93, "{:?}", p.rotations[root] * Vec3::NEG_Z);
            let went = turn * travel(clip, skel, t, t + 0.1, false) * 10.0;
            assert!((went - Vec3::NEG_Z * 1.25).length() < 0.3, "{went}");
        }
    }

    #[test]
    fn what_can_not_be_says_why() {
        let rig = standard_rig();
        assert!(Moves::new(&rig, &["fly".to_string()]).err().unwrap().contains("fly"));
        let bare = RigData { skeleton: Default::default(), clips: rig.clips.clone(), morph_targets: Vec::new() };
        assert!(Moves::new(&bare, &[]).err().unwrap().contains("foot_l"));
    }
}
