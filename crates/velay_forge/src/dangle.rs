//! Bones that physics moves: tails, ears and braids that trail behind ([`BoneSprings`]), and a
//! whole figure gone limp ([`Ragdoll`]).

use crate::clip::LocalPose;
use crate::limbs::{Contact, arc, find, turn_bone, turned};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use velay_core::Component;
use velay_core::mesh::Skeleton;

/// Chains of bones that swing after the body: a tail, ears, a braid, a coat's hem. Each bone from
/// `from` to the end of its chain lags behind what carries it and springs back to the clip's pose.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct BoneSprings {
    pub chains: Vec<SpringChain>,
    /// Where the end of each swinging bone is and was a tick ago, in the world. Kept by the engine.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tips: Vec<[f32; 6]>,
    /// Why a chain isn't swinging, if something is wrong (no such bone).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Component for BoneSprings {
    const NAME: &'static str = "BoneSprings";
}

/// One chain of [`BoneSprings`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct SpringChain {
    /// The first bone that swings; every bone below it does too.
    pub from: String,
    /// How hard it springs back to the pose, in turns a second: 1 is a heavy tail, 4 a stiff ear.
    pub stiffness: f32,
    /// How soon it comes to rest, 0 (swings on and on) to 1 (creeps back without a swing).
    pub damping: f32,
    /// How much it hangs: 1 is as heavy as it is, 0 weightless.
    pub gravity: f32,
    /// Keeps it out of solid things as if it were this thick, in meters; 0 lets it through.
    pub radius: f32,
}

impl Default for SpringChain {
    fn default() -> Self {
        SpringChain { from: String::new(), stiffness: 2.0, damping: 0.35, gravity: 0.3, radius: 0.0 }
    }
}

/// Earth's pull, in m/s².
const PULL: f32 = 9.81;

/// Where bone `i` ends, in its own space: at its first child, or, at the end of a chain, as far on
/// as it is long itself.
fn end_of(skel: &Skeleton, i: usize) -> Vec3 {
    let child = skel.bones.iter().find(|b| b.parent == Some(i as u16)).map(|b| b.rest.translation);
    child.filter(|t| t.length() > 1e-4).unwrap_or_else(|| {
        let own = skel.bones[i].rest.translation;
        let on = skel.bones[i].rest.rotation.inverse() * own;
        if on.length() > 1e-4 { on } else { Vec3::Y * 0.1 }
    })
}

impl BoneSprings {
    /// The chain each bone swings in, if it is in one.
    pub(crate) fn chain_of(&self, skel: &Skeleton) -> Vec<Option<usize>> {
        let mut out = vec![None; skel.bones.len()];
        for (c, chain) in self.chains.iter().enumerate() {
            if let Some(i) = find(skel, &chain.from) {
                out[i] = Some(c);
            }
        }
        for i in 0..out.len() {
            if out[i].is_none() {
                out[i] = skel.bones[i].parent.and_then(|p| out[p as usize]);
            }
        }
        out
    }

    /// Swings the chains of `pose`. `own` places the figure in the world, and `push` keeps a ball
    /// out of what is solid.
    pub(crate) fn swing(
        &mut self,
        pose: &mut LocalPose,
        skel: &Skeleton,
        own: Mat4,
        push: impl Fn(Vec3, Vec3, f32) -> Option<Contact>,
        dt: f32,
    ) {
        self.error = None;
        if let Some(chain) = self.chains.iter().find(|c| find(skel, &c.from).is_none()) {
            self.error = Some(format!("this rig has no bone {:?} to swing", chain.from));
        }
        let chain_of = self.chain_of(skel);
        let bones: Vec<_> = (0..skel.bones.len()).filter_map(|i| Some((i, chain_of[i]?))).collect();
        let fresh = self.tips.len() != bones.len();
        self.tips.resize(bones.len(), [0.0; 6]);
        let mut model = pose.model_matrices(skel);
        for ((i, c), tip) in bones.into_iter().zip(&mut self.tips) {
            let chain = &self.chains[c];
            let end = end_of(skel, i);
            let base = own.transform_point3(model[i].w_axis.truncate());
            let rest = own.transform_point3(model[i].transform_point3(end));
            let long = base.distance(rest);
            let (now, was) = (Vec3::from_slice(&tip[..3]), Vec3::from_slice(&tip[3..]));
            // New, or carried off in one tick (a teleport): it starts at rest.
            if fresh || !now.is_finite() || now.distance(rest) > long * 4.0 + 1.0 || long < 1e-5 {
                *tip = [rest.x, rest.y, rest.z, rest.x, rest.y, rest.z];
                continue;
            }
            // A spring of the given frequency, damped by a share of what stops it dead. Stepped
            // implicitly, so no stiffness makes it fly apart.
            let w = chain.stiffness.clamp(0.0, 30.0) * std::f32::consts::TAU;
            let damp = 2.0 * chain.damping.clamp(0.0, 1.0) * w + 0.2;
            let speed = (now - was) / dt.max(1e-6);
            let pull = (rest - now) * w * w - Vec3::Y * PULL * chain.gravity;
            let speed = (speed + pull * dt) / (1.0 + damp * dt + w * w * dt * dt);
            let mut to = base + (now + speed * dt - base).normalize_or((rest - base) / long) * long;
            if chain.radius > 0.0
                && let Some((clear, _)) = push(base, to, chain.radius)
            {
                to = base + (clear - base).normalize_or((rest - base) / long) * long;
            }
            *tip = [to.x, to.y, to.z, now.x, now.y, now.z];
            let back = own.inverse();
            let turn = arc(back.transform_vector3(rest - base), back.transform_vector3(to - base));
            turn_bone(pose, skel, &mut model, i, turn);
        }
    }
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

/// Lets a figure go limp: it falls where it is, with the speed it had, and lies over whatever is
/// solid. Set `limp` when it is knocked out, with a `push` for the blow; set it back and the figure
/// returns to its clip over `recover` seconds. The entity itself stays where it is: to get up in
/// place, move it under `hips` first. For the standard skeleton and others like it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Ragdoll {
    pub limp: bool,
    /// Speed given to the figure as it goes limp, in m/s, the most at `push_at`.
    pub push: [f32; 3],
    /// The bone the push hits. Empty pushes all of it alike.
    pub push_at: String,
    /// How strongly its muscles hold it to its clip while it is `limp`: 0 not at all (knocked out),
    /// 0.15 it sinks to the ground, 0.4 it gives way and staggers, 0.8 it takes a blow and swings
    /// back. Leave `limp` on with 0.4 or more and the figure goes on moving by its clips, but its body
    /// gives where it is hit and at what is solid; every `push` lands as it is set, and is then set
    /// back to 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub hold: f32,
    /// How thick its limbs are, in meters.
    pub thickness: f32,
    /// Seconds to come back to the clip.
    pub recover: f32,
    /// Where the hips are, in the world. Kept by the engine.
    pub hips: [f32; 3],
    /// How limp it is now, 0 to 1. Kept by the engine.
    pub shown: f32,
    /// It has begun to fall. Kept by the engine.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub falling: bool,
    /// Where each joint is and was a tick ago, in the world. Kept by the engine.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub joints: Vec<[f32; 6]>,
    /// Where the clip had each joint a tick ago, while muscles hold it. Kept by the engine.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<[f32; 3]>,
}

impl Component for Ragdoll {
    const NAME: &'static str = "Ragdoll";
}

impl Default for Ragdoll {
    fn default() -> Self {
        Ragdoll {
            limp: false,
            push: [0.0; 3],
            push_at: String::new(),
            hold: 0.0,
            thickness: 0.07,
            recover: 0.6,
            hips: [0.0; 3],
            shown: 0.0,
            falling: false,
            joints: Vec::new(),
            held: Vec::new(),
        }
    }
}

/// How many times a tick the joints are pulled together: enough that a falling figure doesn't
/// stretch to be seen.
const ROUNDS: usize = 12;
/// A tick is cut in this many, so a fast fall doesn't pass through a floor.
const PARTS: usize = 3;

/// The lengths that hold a figure together, measured in its rest pose.
struct Frame {
    /// Two joints and their distance: bones, and the braces that keep hips and chest stiff.
    rods: Vec<(usize, usize, f32)>,
    /// Two joints and the least they come together: what keeps a limb from folding into itself.
    stops: Vec<(usize, usize, f32)>,
    /// Joint, the ones above and below it, and whether it bends forward (a knee) or back (an
    /// elbow).
    hinges: Vec<(usize, usize, usize, f32)>,
    /// Where the bones without children end, by bone, after the joints themselves.
    ends: Vec<usize>,
}

fn frame(skel: &Skeleton) -> Frame {
    let model = LocalPose::rest(skel).model_matrices(skel);
    let ends: Vec<usize> =
        (0..skel.bones.len()).filter(|i| skel.bones.iter().all(|b| b.parent != Some(*i as u16))).collect();
    let mut at: Vec<Vec3> = model.iter().map(|m| m.w_axis.truncate()).collect();
    at.extend(ends.iter().map(|e| model[*e].transform_point3(end_of(skel, *e))));
    let mut below = vec![Vec::new(); skel.bones.len()];
    for (i, b) in skel.bones.iter().enumerate() {
        if let Some(p) = b.parent {
            below[p as usize].push(i);
        }
    }
    for (k, e) in ends.iter().enumerate() {
        below[*e].push(skel.bones.len() + k);
    }
    let (mut rods, mut stops, mut hinges) = (Vec::new(), Vec::new(), Vec::new());
    let mut rod = |a: usize, b: usize| rods.push((a, b, at[a].distance(at[b])));
    for (i, kids) in below.iter().enumerate() {
        for (k, a) in kids.iter().enumerate() {
            rod(i, *a);
            for b in &kids[k + 1..] {
                rod(*a, *b);
            }
        }
    }
    // The trunk bends a little; arms hang from it by more than one point.
    for (a, b) in [("hips", "chest"), ("chest", "head")] {
        if let (Some(a), Some(b)) = (find(skel, a), find(skel, b)) {
            stops.push((a, b, at[a].distance(at[b]) * 0.85));
        }
    }
    for side in ["l", "r"] {
        for (mid, fold, way) in [
            ("shin", 0.3, 1.0),
            ("lower_arm", 0.3, -1.0),
            ("foot", 0.75, 0.0),
            ("upper_arm", 0.6, 0.0),
            ("thigh", 0.75, 0.0),
        ] {
            let Some(m) = find(skel, &format!("{mid}_{side}")) else { continue };
            let (Some(a), Some(c)) = (skel.bones[m].parent.map(|p| p as usize), below[m].first().copied()) else {
                continue;
            };
            stops.push((a, c, (at[a].distance(at[m]) + at[m].distance(at[c])) * fold));
            if way != 0.0 {
                hinges.push((m, a, c, way));
            }
        }
        // Legs don't cross through each other, nor arms through the trunk.
        for (a, b, least) in [("shin_l", "shin_r", 0.12f32), ("foot_l", "foot_r", 0.12)] {
            if side == "l"
                && let (Some(a), Some(b)) = (find(skel, a), find(skel, b))
            {
                stops.push((a, b, least.min(at[a].distance(at[b]))));
            }
        }
    }
    Frame { rods, stops, hinges, ends }
}

impl Ragdoll {
    /// Whether there is anything to do: limp, or not yet back in the clip.
    fn rests(&self) -> bool {
        !self.limp && self.shown <= 0.0
    }

    /// Lets `pose` fall, or follows it so that the fall starts with the speed it has.
    pub(crate) fn fall(
        &mut self,
        pose: &mut LocalPose,
        skel: &Skeleton,
        own: Mat4,
        last: impl Fn() -> Option<LocalPose>,
        push: impl Fn(Vec3, Vec3, f32) -> Option<Contact>,
        dt: f32,
    ) {
        let model = pose.model_matrices(skel);
        let f = frame(skel);
        let places = |model: &[Mat4]| -> Vec<Vec3> {
            let joints = model.iter().map(|m| m.w_axis.truncate());
            let ends = f.ends.iter().map(|e| model[*e].transform_point3(end_of(skel, *e)));
            joints.chain(ends).map(|p| own.transform_point3(p)).collect()
        };
        let clip = places(&model);
        let pair = |a: Vec3, b: Vec3| [a.x, a.y, a.z, b.x, b.y, b.z];
        if self.joints.len() != clip.len() {
            self.joints = clip.iter().map(|p| pair(*p, *p)).collect();
        }
        if self.rests() {
            for (j, p) in self.joints.iter_mut().zip(&clip) {
                let was = Vec3::from_slice(&j[..3]);
                // A teleport is no speed to fall with.
                *j = pair(*p, if was.distance(*p) > 1.0 { *p } else { was });
            }
            self.hips = clip[0].to_array();
            return;
        }
        let first = self.limp && !self.falling;
        self.falling = self.limp;
        if first
            && self.shown > 0.0
            && let Some(shown) = last().filter(|l| l.rotations.len() == skel.bones.len())
        {
            // Knocked down again while getting up: it falls from where it had got to.
            self.joints = places(&shown.model_matrices(skel)).iter().map(|p| pair(*p, *p)).collect();
        }
        if self.limp {
            self.shown = 1.0;
        } else {
            self.shown = (self.shown - dt / self.recover.max(1e-3)).max(0.0);
        }
        let mut now: Vec<Vec3> = self.joints.iter().map(|j| Vec3::from_slice(&j[..3])).collect();
        let mut was: Vec<Vec3> = self.joints.iter().map(|j| Vec3::from_slice(&j[3..])).collect();
        let hold_on = if self.limp { self.hold.clamp(0.0, 1.0) } else { 0.0 };
        let mut before = clip.clone();
        if hold_on > 0.0 && self.held.len() == clip.len() {
            before = self.held.iter().map(|p| Vec3::from_array(*p)).collect();
            // Put somewhere else, it is there at once, as it was.
            let jump = clip[0] - before[0];
            if jump.length() > 1.0 {
                [&mut before, &mut now, &mut was].into_iter().flatten().for_each(|p| *p += jump);
            }
        }
        self.held = if hold_on > 0.0 { clip.iter().map(Vec3::to_array).collect() } else { Vec::new() };
        if first || hold_on > 0.0 {
            let blow = Vec3::from_array(self.push);
            let hit = find(skel, &self.push_at).map(|i| now[i]);
            for (n, w) in now.iter().zip(&mut was) {
                let share = hit.map_or(1.0, |h| 1.0 / (1.0 + (n.distance(h) / 0.35).powi(2)));
                *w -= blow * share * dt;
            }
            if hold_on > 0.0 {
                self.push = [0.0; 3];
            }
        }
        let size = own.transform_vector3(Vec3::Y).length();
        let (thick, step) = (self.thickness.max(0.01) * size, dt / PARTS as f32);
        for w in was.iter_mut().zip(&now) {
            // The last tick's movement, as it is in one part of a tick.
            *w.0 = *w.1 - (*w.1 - *w.0) / PARTS as f32;
        }
        // Half its strength bears its weight; what is over holds its shape.
        let weight = PULL * (1.0 - 2.0 * hold_on).max(0.0);
        for part in 0..PARTS {
            // Where each joint is known to be on the right side of what is solid: where it was, or,
            // as it begins to fall, at the hips, for a foot may stand in the ground.
            let clear: Vec<Vec3> = if first && part == 0 { vec![now[0]; now.len()] } else { now.clone() };
            for (n, w) in now.iter_mut().zip(&mut was) {
                let v = (*n - *w) * (1.0 - 0.4 * step);
                *w = *n;
                *n += v - Vec3::Y * weight * step * step;
            }
            if hold_on > 0.0 {
                // Muscles: springs to where the clip has each joint, damped so that they don't ring.
                // It is their speed against the clip's that is damped, or a figure that runs would
                // hang back.
                let along = (part + 1) as f32 / PARTS as f32;
                let pull = 0.02 * hold_on.powi(4);
                let calm = pull.sqrt();
                for (((n, w), c), b) in now.iter_mut().zip(&mut was).zip(&clip).zip(&before) {
                    *w += (*n - *w - (*c - *b) / PARTS as f32) * calm;
                    *n += (b.lerp(*c, along) - *n) * pull;
                }
            }
            let had = energy(&now, &was, weight * step * step);
            for _ in 0..ROUNDS / PARTS {
                hold(&f, &mut now, size, skel);
            }
            for ((n, w), from) in now.iter_mut().zip(&mut was).zip(&clear) {
                if let Some((clear, faces)) = push(*from, *n, thick) {
                    let v = *n - *w;
                    let into = v.dot(faces).min(0.0);
                    // It doesn't bounce, and what lies on the ground drags.
                    let slide = v - faces * v.dot(faces);
                    *n = clear;
                    *w = clear - (slide * 0.7 + faces * (v.dot(faces) - into));
                }
            }
            // What holds a figure together hands movement on and makes none. A knee wedged between a wall
            // and a floor would otherwise be pulled straight and pushed back tick by tick, until what
            // lay still leaps up.
            let (moves, height) = energy(&now, &was, weight * step * step);
            let left = (had.0 + had.1 - height).max(0.0);
            if moves > left {
                let slower = (left / moves).sqrt();
                for (n, w) in now.iter().zip(&mut was) {
                    *w = *n - (*n - *w) * slower;
                }
            }
        }
        for ((j, n), w) in self.joints.iter_mut().zip(&now).zip(&was) {
            // Back to a whole tick's movement.
            *j = pair(*n, *n - (*n - *w) * PARTS as f32);
        }
        self.hips = now[0].to_array();
        let back = own.inverse();
        let limp = lie(skel, &f, &now.iter().map(|p| back.transform_point3(*p)).collect::<Vec<_>>());
        let w = self.shown * self.shown * (3.0 - 2.0 * self.shown);
        *pose = pose.blend(&limp, w);
        if self.shown <= 0.0 {
            self.joints.clear();
        }
    }
}

/// What the joints' movement and their height are worth, in one measure: what falls loses of the one
/// what it gains of the other. `fall` is how far one step of falling takes a joint.
fn energy(now: &[Vec3], was: &[Vec3], fall: f32) -> (f32, f32) {
    let moves = now.iter().zip(was).map(|(n, w)| n.distance_squared(*w) * 0.5).sum();
    (moves, now.iter().map(|n| n.y * fall).sum())
}

/// Pulls the joints once toward the lengths and angles that hold them together.
fn hold(f: &Frame, at: &mut [Vec3], size: f32, skel: &Skeleton) {
    for (list, rigid) in [(&f.rods, true), (&f.stops, false)] {
        for &(a, b, long) in list {
            let (d, long) = (at[b] - at[a], long * size);
            let far = d.length();
            if far < 1e-6 || (!rigid && far >= long) {
                continue;
            }
            let fix = d * (0.5 * (far - long) / far);
            at[a] += fix;
            at[b] -= fix;
        }
    }
    // Knees bend forward and elbows back, as the trunk faces.
    let side = |n: &str| Some((at[find(skel, &format!("{n}_l"))?], at[find(skel, &format!("{n}_r"))?]));
    let front = |n: &str| {
        let (l, r) = side(n)?;
        let (hips, chest) = (at[find(skel, "hips")?], at[find(skel, "chest")?]);
        (chest - hips).cross(r - l).try_normalize()
    };
    let (legs, arms) = (front("thigh"), front("shoulder"));
    for &(m, a, c, way) in &f.hinges {
        let Some(ahead) = (if way > 0.0 { legs } else { arms }) else { continue };
        let wrong = (at[m] - (at[a] + at[c]) * 0.5).dot(ahead * way);
        if wrong < 0.0 {
            let fix = ahead * way * wrong * 0.25;
            at[m] -= fix * 2.0;
            at[a] += fix;
            at[c] += fix;
        }
    }
}

/// The pose whose joints are `at`, in the figure's space.
fn lie(skel: &Skeleton, f: &Frame, at: &[Vec3]) -> LocalPose {
    let mut pose = LocalPose::rest(skel);
    let root = crate::layered::root_bone(skel);
    pose.translations[root] = at[root];
    let mut model = pose.model_matrices(skel);
    for i in 0..skel.bones.len() {
        let kids: Vec<(Vec3, Vec3)> = skel
            .bones
            .iter()
            .enumerate()
            .filter(|(_, b)| b.parent == Some(i as u16))
            .map(|(k, b)| (b.rest.translation, at[k]))
            .chain(
                f.ends
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| **e == i)
                    .map(|(k, e)| (end_of(skel, *e), at[skel.bones.len() + k])),
            )
            .collect();
        let here = model[i].w_axis.truncate();
        // First along the bone, then round it, by the child farthest to the side.
        let turn = arc(turned(&model[i]) * kids[0].0, kids[0].1 - here);
        turn_bone(&mut pose, skel, &mut model, i, turn);
        let along = (kids[0].1 - here).normalize_or(Vec3::Y);
        let flat = |v: Vec3| v - along * v.dot(along);
        let r = turned(&model[i]);
        if let Some((rest, goal)) =
            kids[1..].iter().max_by(|a, b| flat(r * a.0).length().total_cmp(&flat(r * b.0).length()))
        {
            let (from, to) = (flat(r * *rest), flat(*goal - here));
            if from.length() > 1e-3 && to.length() > 1e-3 {
                let angle = velay_core::exact::atan2(from.cross(to).dot(along), from.dot(to));
                turn_bone(&mut pose, skel, &mut model, i, Quat::from_axis_angle(along, angle));
            }
        }
    }
    pose
}
