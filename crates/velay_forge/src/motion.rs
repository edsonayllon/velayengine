//! Procedural motion on the standard skeleton, authored from biomechanics rather than keyed by
//! hand.
//!
//! Locomotion is built foot-first: each foot's ground contact is pinned to the ground while it
//! is in stance (heel rocker → foot flat → forefoot rocker), so in a clip played in place the
//! contact point slides backward at exactly the walking speed and, once the game moves the
//! entity at `Clip::speed`, it doesn't slide at all. Swing feet follow a Hermite path that
//! matches stance velocity at lift-off and touch-down. The pelvis height is whatever the legs
//! can reach (the inverted-pendulum bob falls out of that), the pelvis rotates and lists with
//! the stride, the chest counter-rotates, arms swing against the legs, and the head stays level.
//! Legs are solved with two-bone IK with the knee aimed forward.

use crate::clip::{Clip, LocalPose, Track};
use crate::humanoid::{A_POSE_DEG, BONES, Rig, bone};
use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};
use velay_core::mesh::Skeleton;

/// Motion settings for generated clips.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MotionParams {
    /// Walk ground speed, m/s.
    pub walk_speed: f32,
    /// Run ground speed, m/s.
    pub run_speed: f32,
    /// Keys per second.
    pub fps: f32,
    /// Arm swing multiplier (1 = natural).
    pub arm_swing: f32,
    /// Which clips to make (empty = all of `CLIPS`).
    pub clips: Vec<String>,
}

impl Default for MotionParams {
    fn default() -> Self {
        MotionParams { walk_speed: 1.25, run_speed: 3.2, fps: 30.0, arm_swing: 1.0, clips: vec![] }
    }
}

/// The standard clip names.
pub const CLIPS: [&str; 14] = [
    "idle",
    "walk",
    "run",
    "turn_left",
    "turn_right",
    "point",
    "kneel",
    "raise_arms",
    "lie_down",
    "lying",
    "wake_up",
    "sit",
    "look_around",
    "talk",
];

/// What one frame wants: rotations for the trunk and arms, and foot targets for the legs.
#[derive(Clone, Debug)]
struct Frame {
    /// Offset of the hips bone from its rest position (model space).
    hips_offset: Vec3,
    pelvis: Quat,
    spine: Quat,
    chest: Quat,
    /// Desired head orientation in the world (the neck and head make it up).
    head_world: Quat,
    shoulder: [Quat; 2],
    upper_arm: [Quat; 2],
    lower_arm: [Quat; 2],
    hand: [Quat; 2],
    /// Ankle targets in model space, and world rotations of foot and toes.
    ankle: [Vec3; 2],
    foot: [Quat; 2],
    toes: [Quat; 2],
}

const SIDES: [&str; 2] = ["l", "r"];
/// +1 for the right side (+X), -1 for the left.
fn sx(side: usize) -> f32 {
    if side == 1 { 1.0 } else { -1.0 }
}

fn rx(deg: f32) -> Quat {
    Quat::from_rotation_x(deg.to_radians())
}
fn ry(deg: f32) -> Quat {
    Quat::from_rotation_y(deg.to_radians())
}
fn rz(deg: f32) -> Quat {
    Quat::from_rotation_z(deg.to_radians())
}
fn ypr(yaw: f32, pitch: f32, roll: f32) -> Quat {
    Quat::from_euler(EulerRot::YXZ, yaw.to_radians(), pitch.to_radians(), roll.to_radians())
}

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hermite(p0: f32, m0: f32, p1: f32, m1: f32, t: f32) -> f32 {
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * p0 + (t3 - 2.0 * t2 + t) * m0 + (-2.0 * t3 + 3.0 * t2) * p1 + (t3 - t2) * m1
}

/// Rest arm direction for a side.
fn arm_rest_dir(side: usize) -> Vec3 {
    let a = A_POSE_DEG.to_radians();
    Vec3::new(sx(side) * a.sin(), -a.cos(), 0.0)
}

/// Upper and lower arm local rotations for an arm hanging `out_deg` from vertical, swung
/// `swing_deg` forward (+) or back (-), with the elbow bent `elbow_deg` toward the front.
fn hang_arm(side: usize, out_deg: f32, swing_deg: f32, elbow_deg: f32) -> (Quat, Quat) {
    let o = out_deg.to_radians();
    let dir = rx(swing_deg) * Vec3::new(sx(side) * o.sin(), -o.cos(), 0.0);
    aim_arm(side, dir, elbow_deg)
}

/// Upper and lower arm rotations that point the upper arm along `dir` (chest frame).
fn aim_arm(side: usize, dir: Vec3, elbow_deg: f32) -> (Quat, Quat) {
    let d0 = arm_rest_dir(side);
    let upper = Quat::from_rotation_arc(d0, dir.normalize());
    let hinge = d0.cross(Vec3::NEG_Z).normalize();
    (upper, Quat::from_axis_angle(hinge, elbow_deg.to_radians()))
}

/// A rotation whose frame maps `x0, y0` (rest) onto `x1, y1` (target); `y` is exact, `x` is
/// orthogonalised against it. Used to give IK bones a definite twist.
fn frame_rotation(x0: Vec3, y0: Vec3, x1: Vec3, y1: Vec3) -> Quat {
    let basis = |x: Vec3, y: Vec3| {
        let y = y.normalize();
        let x = (x - y * x.dot(y)).normalize_or(y.any_orthonormal_vector());
        glam::Mat3::from_cols(x, y, x.cross(y))
    };
    Quat::from_mat3(&(basis(x1, y1) * basis(x0, y0).transpose())).normalize()
}

struct Solver {
    rest: Vec<Vec3>,
}

impl Solver {
    fn new(rig: &Rig) -> Self {
        Solver { rest: rig.joints.clone() }
    }

    fn leg_len(&self, side: usize) -> (f32, f32) {
        let s = SIDES[side];
        let (h, k, a) = (
            self.rest[bone(&format!("thigh_{s}"))],
            self.rest[bone(&format!("shin_{s}"))],
            self.rest[bone(&format!("foot_{s}"))],
        );
        ((k - h).length(), (a - k).length())
    }

    /// The highest the hips can be with both ankles reached (`slack` < 1 keeps knees soft).
    fn max_hips_y(&self, f: &Frame, slack: f32) -> f32 {
        self.max_hips_y_legs(f, slack, [true, true])
    }

    /// Like [`Solver::max_hips_y`] but only the legs flagged in `legs` constrain the hips: a
    /// swinging foot may be out of reach (its knee just straightens toward it).
    fn max_hips_y_legs(&self, f: &Frame, slack: f32, legs: [bool; 2]) -> f32 {
        let hips0 = self.rest[0];
        let mut best = f32::INFINITY;
        for (side, name) in SIDES.iter().enumerate() {
            if !legs[side] {
                continue;
            }
            let (l1, l2) = self.leg_len(side);
            let reach = (l1 + l2) * slack;
            let o = f.pelvis * (self.rest[bone(&format!("thigh_{name}"))] - hips0);
            let hips_xz = Vec3::new(hips0.x + f.hips_offset.x, 0.0, hips0.z + f.hips_offset.z);
            let joint_xz = hips_xz + Vec3::new(o.x, 0.0, o.z);
            let a = f.ankle[side];
            let dxz = Vec3::new(a.x - joint_xz.x, 0.0, a.z - joint_xz.z).length();
            let dy = (reach * reach - dxz * dxz).max(0.0).sqrt();
            best = best.min(a.y + dy - o.y);
        }
        best
    }

    /// Turns a frame into local bone rotations and the hips translation.
    fn solve(&self, f: &Frame) -> LocalPose {
        let n = BONES.len();
        let mut rot = vec![Quat::IDENTITY; n];
        let mut tr: Vec<Vec3> = (0..n)
            .map(|i| match BONES[i].1 {
                Some(p) => self.rest[i] - self.rest[p],
                None => self.rest[i],
            })
            .collect();
        let hips_pos = self.rest[0] + f.hips_offset;
        tr[0] = hips_pos;
        rot[0] = f.pelvis;
        rot[bone("spine")] = f.spine;
        rot[bone("chest")] = f.chest;
        // Neck and head share the correction from the chest's orientation to the wanted head.
        let chest_world = f.pelvis * f.spine * f.chest;
        let fix = chest_world.inverse() * f.head_world;
        let neck = Quat::IDENTITY.slerp(fix, 0.45);
        rot[bone("neck")] = neck;
        rot[bone("head")] = neck.inverse() * fix;
        for (side, s) in SIDES.iter().enumerate() {
            rot[bone(&format!("shoulder_{s}"))] = f.shoulder[side];
            rot[bone(&format!("upper_arm_{s}"))] = f.upper_arm[side];
            rot[bone(&format!("lower_arm_{s}"))] = f.lower_arm[side];
            rot[bone(&format!("hand_{s}"))] = f.hand[side];

            // Two-bone leg IK.
            let (ti, si, fi, oi) = (
                bone(&format!("thigh_{s}")),
                bone(&format!("shin_{s}")),
                bone(&format!("foot_{s}")),
                bone(&format!("toes_{s}")),
            );
            let (h0, k0, a0) = (self.rest[ti], self.rest[si], self.rest[fi]);
            let (l1, l2) = ((k0 - h0).length(), (a0 - k0).length());
            let hip = hips_pos + f.pelvis * (h0 - self.rest[0]);
            let target = f.ankle[side];
            let d = target - hip;
            let dist = d.length().clamp(1e-4, (l1 + l2) * 0.9999);
            let dir = d.normalize_or(Vec3::NEG_Y);
            // The knee points along the pelvis' forward, toed out a touch.
            let fwd = f.pelvis * (Vec3::NEG_Z + Vec3::X * 0.06 * sx(side));
            let pole = (fwd - dir * fwd.dot(dir)).normalize_or(Vec3::NEG_Z);
            let a = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist);
            let h = (l1 * l1 - a * a).max(0.0).sqrt();
            let knee = hip + dir * a + pole * h;
            let ankle = hip + dir * dist;
            let side_axis = f.pelvis * Vec3::X;
            let thigh_w = frame_rotation(Vec3::X, k0 - h0, side_axis, knee - hip);
            let shin_w = frame_rotation(Vec3::X, a0 - k0, thigh_w * Vec3::X, ankle - knee);
            rot[ti] = f.pelvis.inverse() * thigh_w;
            rot[si] = thigh_w.inverse() * shin_w;
            rot[fi] = shin_w.inverse() * f.foot[side];
            rot[oi] = f.foot[side].inverse() * f.toes[side];
        }
        LocalPose { rotations: rot, translations: tr }
    }
}

/// A neutral standing frame: feet under the hips, arms relaxed at the sides.
fn stand(r: &Rig) -> Frame {
    let mut f = Frame {
        hips_offset: Vec3::ZERO,
        pelvis: Quat::IDENTITY,
        spine: Quat::IDENTITY,
        chest: Quat::IDENTITY,
        head_world: Quat::IDENTITY,
        shoulder: [Quat::IDENTITY; 2],
        upper_arm: [Quat::IDENTITY; 2],
        lower_arm: [Quat::IDENTITY; 2],
        hand: [Quat::IDENTITY; 2],
        ankle: [r.j("foot_l"), r.j("foot_r")],
        foot: [Quat::IDENTITY; 2],
        toes: [Quat::IDENTITY; 2],
    };
    for side in 0..2 {
        let (u, l) = hang_arm(side, 9.0, 3.0, 12.0);
        f.upper_arm[side] = u;
        f.lower_arm[side] = l;
        // Hands turn slightly toward the thighs and curl a little.
        f.hand[side] = rz(-4.0 * sx(side));
    }
    f
}

/// Builds a clip by sampling a frame function at `fps` (the last key repeats the first for
/// loops so the seam is exact).
fn bake(
    name: &str,
    duration: f32,
    looping: bool,
    speed: f32,
    fps: f32,
    solver: &Solver,
    frame: impl Fn(f32) -> Frame,
) -> Clip {
    let n = ((duration * fps).round() as usize).max(2);
    let mut tracks: Vec<Track> =
        BONES.iter().map(|(b, _)| Track { bone: b.to_string(), ..Default::default() }).collect();
    for k in 0..=n {
        let t = duration * k as f32 / n as f32;
        // Sample the closing key at phase 0 for loops, so float drift can't open a seam.
        let pose = solver.solve(&frame(if looping && k == n { 0.0 } else { t }));
        for (i, tr) in tracks.iter_mut().enumerate() {
            tr.times.push(t);
            let mut q = pose.rotations[i];
            // Keep consecutive keys in the same hemisphere so interpolation takes the short way.
            if let Some(prev) = tr.rotations.last()
                && prev.dot(q) < 0.0
            {
                q = -q;
            }
            tr.rotations.push(q);
            if i == 0 {
                tr.translations.push(pose.translations[0]);
            }
        }
    }
    Clip { name: name.to_string(), duration, looping, speed, tracks }
}

/// Gait description for walk and run.
struct Gait {
    speed: f32,
    /// Full cycle duration.
    period: f32,
    /// Fraction of the cycle a foot is on the ground.
    stance: f32,
    heel_strike_deg: f32,
    toe_off_deg: f32,
    swing_lift: f32,
    run: bool,
    /// Phase of stance at which the flat foot's ankle passes under its rest position. Earlier
    /// than mid-stance balances the reach of the leading and trailing legs at double support.
    center: f32,
    arm_swing: f32,
}

/// Ankle position and foot/toe world rotations for one foot at cycle phase `ph` (0 = heel
/// strike). Returns whether the foot is in stance.
fn foot_at(r: &Rig, g: &Gait, side: usize, ph: f32) -> (Vec3, Quat, Quat, bool) {
    let s = SIDES[side];
    let a0 = r.j(&format!("foot_{s}"));
    let ball0 = r.j(&format!("toes_{s}"));
    let heel0 = Vec3::new(a0.x, 0.0, a0.z + 0.045 * r.s);
    let ph = ph.rem_euclid(1.0);
    let v = g.speed * g.period; // ground travel per unit phase
    let b = g.stance;
    // Ground anchor: where the flat foot's ankle would be; moves backward with the ground.
    let ground_z = |p: f32| a0.z + v * (p - g.center);
    let heel_rock = 0.1 * b;
    let fore_rock = 0.62 * b;
    let stance_pose = |p: f32| -> (Vec3, f32) {
        let gz = ground_z(p);
        if p < heel_rock {
            // Rolling over the heel: the heel's ground contact is the pivot.
            let ang = g.heel_strike_deg * (1.0 - smooth(0.0, heel_rock, p));
            let pivot = Vec3::new(a0.x, heel0.y, gz + (heel0.z - a0.z));
            (pivot + rx(ang) * (a0 - heel0), ang)
        } else if p < fore_rock {
            (Vec3::new(a0.x, a0.y, gz), 0.0)
        } else {
            // Rolling over the ball of the foot toward toe-off.
            let ang = -g.toe_off_deg * smooth(fore_rock, b, p).powf(1.3);
            let pivot = Vec3::new(ball0.x, ball0.y, gz + (ball0.z - a0.z));
            (pivot + rx(ang) * (a0 - ball0), ang)
        }
    };
    if ph < b {
        let (ankle, ang) = stance_pose(ph);
        // Toes stay flat on the ground while the heel rises.
        (ankle, rx(ang), Quat::IDENTITY, true)
    } else {
        let u = (ph - b) / (1.0 - b);
        let (p0, a_to) = stance_pose(b);
        // The next heel strike: phase 0 of the following cycle.
        let (p1, a_hs) = stance_pose(0.0);
        // Match stance velocity (+v per phase, backward) at both ends.
        let m = v * (1.0 - b);
        // A runner's foot leaves the ground fast and folds up behind (heel toward the
        // buttock) before the knee drives forward; a walker's barely clears the ground.
        let (m0, pw, tilt) = if g.run { (m * 0.25, 0.5, 0.55) } else { (m, 1.2, 0.35) };
        let z = hermite(p0.z, m0, p1.z, m, u);
        let lift = g.swing_lift * r.s * (PI * u).sin().powf(pw) * (1.0 - tilt * u);
        let y = p0.y + (p1.y - p0.y) * u + lift;
        let ang = a_to + (a_hs - a_to) * smooth(0.05, 0.85, u);
        let toes = rx(ang + 8.0 * (PI * u).sin());
        (Vec3::new(a0.x, y, z), rx(ang), toes, false)
    }
}

fn gait_frame(r: &Rig, solver: &Solver, g: &Gait, t: f32) -> Frame {
    let ph_r = (t / g.period).rem_euclid(1.0);
    let ph_l = (ph_r + 0.5).rem_euclid(1.0);
    let mut f = stand(r);
    let (al, fl, tl, _) = foot_at(r, g, 0, ph_l);
    let (ar, fr, tr, _) = foot_at(r, g, 1, ph_r);
    f.ankle = [al, ar];
    f.foot = [fl, fr];
    f.toes = [tl, tr];
    let c = |p: f32| (TAU * p).cos();
    let b = g.stance;
    // Pelvis: yaw brings the swinging leg's hip forward, list drops the swing side,
    // and the weight sways over the stance foot.
    let yaw = if g.run { 7.0 } else { 5.0 } * c(ph_r);
    let roll = if g.run { 2.5 } else { 3.5 } * c(ph_r - 0.12 * b - 0.25);
    // A runner leans from the ankles a little more than a walker, but stays tall.
    let lean = if g.run { -6.5 } else { -4.5 };
    f.pelvis = ypr(yaw, lean * 0.4, roll);
    f.hips_offset.x = (if g.run { 0.008 } else { 0.022 }) * r.s * c(ph_r - b * 0.5);
    // Trunk: counter-rotate the chest against the pelvis, keep the shoulders level.
    f.spine = ypr(-yaw * 0.9, lean * 0.4, -roll * 0.7);
    f.chest = ypr(-yaw * 0.9, lean * 0.3, -roll * 0.35);
    // Head looks where the body goes, with a whisper of nod.
    f.head_world = rx(if g.run { 1.0 } else { 0.5 } * (TAU * 2.0 * ph_r).sin());

    // Hips height: as high as the legs reach (the pendulum bob), softened.
    let height = |tt: f32| -> f32 {
        let pr = (tt / g.period).rem_euclid(1.0);
        let mut ff = f.clone();
        let (al, _, _, sl) = foot_at(r, g, 0, (pr + 0.5).rem_euclid(1.0));
        let (ar, _, _, sr) = foot_at(r, g, 1, pr);
        ff.ankle = [al, ar];
        ff.pelvis = ypr(yaw, lean * 0.4, roll);
        solver.max_hips_y_legs(&ff, if g.run { 0.99 } else { 0.992 }, [sl, sr]) - r.joints[0].y
    };
    let y = if g.run {
        // Spring-mass running: lowest at mid-stance, highest in flight.
        let base = height(t);
        let bob = -0.02 * r.s * c(2.0 * (ph_r - b * 0.5));
        (bob - 0.006 * r.s).min(base)
    } else {
        // Low-pass the reach limit over a short window, then never exceed it.
        let w = g.period * 0.06;
        let avg = (-3..=3).map(|k| height(t + w * k as f32 / 3.0)).sum::<f32>() / 7.0;
        // Never fully straight: a standing body keeps a little give in the knees.
        (avg - 0.004 * r.s).min(height(t) - 0.002 * r.s).min(-0.012 * r.s)
    };
    f.hips_offset.y = y;

    // Arms swing against the legs, the forward swing bending the elbow more.
    for side in 0..2 {
        let ph = if side == 1 { ph_r } else { ph_l };
        let sw = -(if g.run { 24.0 } else { 17.0 }) * g.arm_swing * c(ph - 0.04);
        let elbow = if g.run { 82.0 + sw * 0.3 } else { 14.0 + (sw.max(0.0)) * 0.6 };
        let (u, l) = hang_arm(side, if g.run { 14.0 } else { 9.0 }, sw + 3.0, elbow);
        f.upper_arm[side] = u;
        f.lower_arm[side] = l;
        f.shoulder[side] = ry(-sw * 0.08 * sx(side));
    }
    f
}

fn idle_frame(r: &Rig, solver: &Solver, t: f32) -> Frame {
    // Contrapposto, posed the way a painter would hold it (art-direction §8): weight over the
    // right leg, right hip high, the free left foot forward and out with its knee eased, the
    // shoulders tilting against the hips (the serpentine line through the spine), the head turned
    // and inclined, the free-side arm eased forward. Breathing and a slow sway keep it alive.
    let mut f = stand(r);
    let breathe = (TAU * t / 4.0).sin();
    let sway = (TAU * t / 4.0 + 0.7).sin();
    f.ankle[1] = r.j("foot_r") + Vec3::new(-0.012, 0.0, 0.0) * r.s;
    f.ankle[0] = r.j("foot_l") + Vec3::new(-0.055, 0.0, -0.12) * r.s;
    f.foot[0] = ry(14.0);
    f.foot[1] = ry(-8.0);
    f.pelvis = ypr(-7.0, -2.0, 7.5 + 0.5 * sway);
    f.hips_offset.x = (0.052 + 0.005 * sway) * r.s;
    f.spine = ypr(3.0, 1.5, -6.5);
    f.chest = ypr(5.0, 0.8 * breathe, -6.5 - 0.3 * sway);
    f.head_world = ypr(-12.0, -5.0, 6.0);
    f.hips_offset.y = solver.max_hips_y(&f, 0.993) - r.joints[0].y;
    let (u, l) = hang_arm(0, 10.0, 14.0, 26.0);
    f.upper_arm[0] = u;
    f.lower_arm[0] = l;
    let (u, l) = hang_arm(1, 12.0, -5.0, 10.0);
    f.upper_arm[1] = u;
    f.lower_arm[1] = l;
    f.shoulder[0] = rz(-3.0 - 0.4 * breathe);
    f.shoulder[1] = rz(2.5 + 0.4 * breathe);
    f
}

fn turn_frame(r: &Rig, solver: &Solver, t: f32, dir: f32) -> Frame {
    let mut f = stand(r);
    let yaw_body = 90.0 * dir * smooth(0.1, 1.0, t);
    // The inside foot steps first, then the outside foot.
    let (first, second) = if dir > 0.0 { (0, 1) } else { (1, 0) };
    for (side, (t0, t1)) in [(first, (0.05, 0.55)), (second, (0.45, 0.95))] {
        let u = smooth(t0, t1, t);
        let yaw = 90.0 * dir * u;
        let a0 = r.j(&format!("foot_{}", SIDES[side]));
        let lift = 0.07 * r.s * (PI * ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)).sin();
        f.ankle[side] = ry(yaw) * a0 + Vec3::Y * lift;
        f.foot[side] = ry(yaw);
        f.toes[side] = ry(yaw);
    }
    f.pelvis = ry(yaw_body);
    f.spine = ry(8.0 * dir * (PI * t.clamp(0.0, 1.0)).sin());
    f.head_world = ry(90.0 * dir * smooth(0.0, 0.8, t));
    f.hips_offset.y = solver.max_hips_y(&f, 0.99) - r.joints[0].y;
    f
}

/// Blends two frames (rotations slerp, positions lerp).
fn mix(a: &Frame, b: &Frame, w: f32) -> Frame {
    let q = |x: Quat, y: Quat| {
        let y = if x.dot(y) < 0.0 { -y } else { y };
        x.slerp(y, w).normalize()
    };
    let q2 = |x: [Quat; 2], y: [Quat; 2]| [q(x[0], y[0]), q(x[1], y[1])];
    Frame {
        hips_offset: a.hips_offset.lerp(b.hips_offset, w),
        pelvis: q(a.pelvis, b.pelvis),
        spine: q(a.spine, b.spine),
        chest: q(a.chest, b.chest),
        head_world: q(a.head_world, b.head_world),
        shoulder: q2(a.shoulder, b.shoulder),
        upper_arm: q2(a.upper_arm, b.upper_arm),
        lower_arm: q2(a.lower_arm, b.lower_arm),
        hand: q2(a.hand, b.hand),
        ankle: [a.ankle[0].lerp(b.ankle[0], w), a.ankle[1].lerp(b.ankle[1], w)],
        foot: q2(a.foot, b.foot),
        toes: q2(a.toes, b.toes),
    }
}

fn point_frame(r: &Rig, solver: &Solver, t: f32) -> Frame {
    let base = idle_frame(r, solver, t);
    let mut g = base.clone();
    let (u, l) = aim_arm(1, Vec3::new(0.32, 0.12, -1.0), 6.0);
    g.upper_arm[1] = u;
    g.lower_arm[1] = l;
    g.hand[1] = rz(8.0);
    g.shoulder[1] = rz(6.0) * ry(-6.0);
    g.chest = ypr(-8.0, -2.0, -2.0);
    g.head_world = ypr(-14.0, 2.0, 0.0);
    let w = smooth(0.0, 0.6, t) * (1.0 - smooth(1.8, 2.4, t));
    mix(&base, &g, w)
}

fn raise_arms_frame(r: &Rig, solver: &Solver, t: f32) -> Frame {
    let mut base = stand(r);
    base.hips_offset.y = solver.max_hips_y(&base, 0.993) - r.joints[0].y;
    let mut g = base.clone();
    for side in 0..2 {
        let (u, l) = aim_arm(side, Vec3::new(0.48 * sx(side), 0.84, -0.22), 14.0);
        g.upper_arm[side] = u;
        g.lower_arm[side] = l;
        g.shoulder[side] = rz(14.0 * sx(side));
        g.hand[side] = rz(10.0 * sx(side));
    }
    g.chest = rx(6.0);
    g.spine = rx(3.0);
    g.head_world = rx(20.0);
    let w = smooth(0.0, 1.3, t);
    mix(&base, &g, w)
}

fn kneel_frame(r: &Rig, solver: &Solver, t: f32) -> Frame {
    let s = r.s;
    let mut a = stand(r);
    a.hips_offset.y = solver.max_hips_y(&a, 0.993) - r.joints[0].y;
    // Kneeling on the right knee: left foot planted ahead, right shin along the ground with
    // the toes tucked under.
    let mut k = stand(r);
    let (l1, l2) = solver.leg_len(1);
    let knee_r = Vec3::new(r.j("shin_r").x, 0.05 * s, 0.1 * s);
    k.ankle[1] = knee_r + Vec3::new(0.0, 0.035 * s, l2 * 0.995);
    k.foot[1] = rx(-62.0);
    k.toes[1] = Quat::IDENTITY;
    k.ankle[0] = r.j("foot_l") + Vec3::new(0.0, 0.0, -0.36 * s);
    k.hips_offset = Vec3::new(0.0, knee_r.y + l1 * 0.985 - r.j("thigh_r").y, knee_r.z - r.j("thigh_r").z + 0.02 * s);
    k.pelvis = rx(-6.0);
    k.spine = rx(-6.0);
    k.chest = rx(-4.0);
    k.head_world = rx(-22.0);
    for side in 0..2 {
        let (u, l) = hang_arm(side, 8.0, 22.0, 28.0);
        k.upper_arm[side] = u;
        k.lower_arm[side] = l;
    }
    // Step the left foot forward first (lifted), then sink.
    let w_step = smooth(0.0, 0.7, t);
    let w_sink = smooth(0.35, 1.6, t);
    let mut f = mix(&a, &k, w_sink);
    f.ankle[0] = a.ankle[0].lerp(k.ankle[0], w_step) + Vec3::Y * 0.06 * s * (PI * w_step).sin();
    let reach = solver.max_hips_y(&f, 0.995) - r.joints[0].y;
    f.hips_offset.y = f.hips_offset.y.min(reach);
    f
}

/// Lying on the back, the body along the ground (head toward +Z, feet toward -Z), knees soft,
/// arms by the sides, breathing.
fn lying_frame(r: &Rig, t: f32) -> Frame {
    let s = r.s;
    let breathe = (TAU * t / 4.5).sin();
    let mut f = stand(r);
    let hips = Vec3::new(0.0, 0.105 * s, 0.0);
    f.hips_offset = hips - r.joints[0];
    f.pelvis = rx(90.0) * rz(1.5);
    f.spine = rx(-3.0);
    f.chest = rx(-2.0 + 1.2 * breathe);
    f.head_world = rx(78.0) * ry(-8.0);
    let leg = (r.j("shin_r") - r.j("thigh_r")).length() + (r.j("foot_r") - r.j("shin_r")).length();
    for (side, name) in SIDES.iter().enumerate() {
        let x = r.j(&format!("foot_{name}")).x * 1.15;
        // Legs out along the ground, the knees just off it; feet fall outward.
        f.ankle[side] = Vec3::new(x, 0.075 * s, hips.z - 0.055 * s - leg * 0.97);
        f.foot[side] = rx(62.0) * ry(-14.0 * sx(side));
        f.toes[side] = rx(62.0) * ry(-14.0 * sx(side));
        let (u, l) = hang_arm(side, 14.0, -4.0, 14.0);
        f.upper_arm[side] = u;
        f.lower_arm[side] = l;
        f.hand[side] = rz(-10.0 * sx(side));
    }
    f
}

/// Sitting on the ground, knees drawn up, forearms resting on them.
fn sit_frame(r: &Rig) -> Frame {
    let s = r.s;
    let mut f = stand(r);
    let hips = Vec3::new(0.0, 0.12 * s, 0.05 * s);
    f.hips_offset = hips - r.joints[0];
    f.pelvis = rx(28.0);
    f.spine = rx(-20.0);
    f.chest = rx(-14.0);
    f.head_world = rx(-4.0);
    for (side, name) in SIDES.iter().enumerate() {
        let x = r.j(&format!("foot_{name}")).x * 1.3;
        f.ankle[side] = Vec3::new(x, 0.085 * s, hips.z - 0.5 * s);
        f.foot[side] = ry(-6.0 * sx(side));
        let (u, l) = aim_arm(side, Vec3::new(0.12 * sx(side), -0.55, -1.0), 55.0);
        f.upper_arm[side] = u;
        f.lower_arm[side] = l;
        f.hand[side] = rz(-6.0 * sx(side)) * rx(-10.0);
    }
    f
}

/// Kneeling on the right knee (the end of `kneel`).
fn kneeling(r: &Rig, solver: &Solver) -> Frame {
    kneel_frame(r, solver, 2.0)
}

/// Standing, as `idle` begins.
fn standing(r: &Rig, solver: &Solver) -> Frame {
    idle_frame(r, solver, 0.0)
}

/// Blends through key frames at the given times (smoothstep between neighbours).
fn through(keys: &[(f32, Frame)], t: f32) -> Frame {
    if t <= keys[0].0 {
        return keys[0].1.clone();
    }
    for w in keys.windows(2) {
        if t <= w[1].0 {
            let u = smooth(w[0].0, w[1].0, t);
            return mix(&w[0].1, &w[1].1, u);
        }
    }
    keys[keys.len() - 1].1.clone()
}

/// Rising from lying on the back: sit up, draw the legs in, come up onto one knee, stand.
fn wake_up_frame(r: &Rig, solver: &Solver, t: f32) -> Frame {
    let keys = [
        (0.0, lying_frame(r, 0.0)),
        (0.4, lying_frame(r, 0.0)),
        (1.7, sit_frame(r)),
        (2.4, sit_frame(r)),
        (3.6, kneeling(r, solver)),
        (4.0, kneeling(r, solver)),
        (5.2, standing(r, solver)),
    ];
    through(&keys, t)
}

/// Lying down from standing: kneel, sit, lie back.
fn lie_down_frame(r: &Rig, solver: &Solver, t: f32) -> Frame {
    let keys = [
        (0.0, standing(r, solver)),
        (1.2, kneeling(r, solver)),
        (1.5, kneeling(r, solver)),
        (2.7, sit_frame(r)),
        (3.0, sit_frame(r)),
        (4.4, lying_frame(r, 0.0)),
    ];
    through(&keys, t)
}

/// Standing to sitting on the ground (by way of a knee), then resting there.
fn sit_down_frame(r: &Rig, solver: &Solver, t: f32) -> Frame {
    let keys = [(0.0, standing(r, solver)), (1.1, kneeling(r, solver)), (2.4, sit_frame(r))];
    let mut f = through(&keys, t);
    let breathe = (TAU * (t - 2.4).max(0.0) / 4.0).sin();
    f.chest *= rx(0.8 * breathe);
    f
}

/// Looking around from the idle stance: left, a pause, right, back to the front.
fn look_around_frame(r: &Rig, solver: &Solver, t: f32) -> Frame {
    let mut f = idle_frame(r, solver, t);
    let yaw = 55.0 * (smooth(0.3, 1.3, t) - smooth(2.2, 3.6, t) * 2.0 + smooth(4.6, 5.6, t));
    let pitch =
        6.0 * (smooth(0.3, 1.3, t) - smooth(4.6, 5.6, t)) - 4.0 * smooth(2.2, 3.6, t) * (1.0 - smooth(4.6, 5.6, t));
    // The chest helps a little with large turns.
    f.head_world = ry(yaw) * rx(pitch) * f.head_world;
    f.chest *= ry(yaw * 0.25);
    f
}

/// Talking with the hands: the right hand opens forward on the stresses, the left answers, the
/// head nods with the phrases. Loops.
fn talk_frame(r: &Rig, solver: &Solver, t: f32, period: f32) -> Frame {
    let mut f = idle_frame(r, solver, t);
    let ph = t / period;
    let beat = |o: f32| (0.5 - 0.5 * (TAU * (ph * 2.0 + o)).cos()).powf(1.5);
    let rh = beat(0.0);
    let lh = beat(0.37) * 0.6;
    let (u, l) = aim_arm(1, Vec3::new(0.62 + 0.1 * rh, -0.72, -0.3 - 0.2 * rh), 45.0 + 25.0 * rh);
    f.upper_arm[1] = u;
    f.lower_arm[1] = l;
    // Palm turning up and out as the hand opens.
    f.hand[1] = ry(-35.0 * rh) * rz(18.0 * rh);
    let (u, l) = aim_arm(0, Vec3::new(-0.3, -0.85, -0.3 - 0.25 * lh), 25.0 + 25.0 * lh);
    f.upper_arm[0] = u;
    f.lower_arm[0] = l;
    f.hand[0] = ry(25.0 * lh) * rz(-10.0 * lh);
    f.head_world = rx(-3.0 + 4.0 * beat(0.1)) * ry(6.0 * (TAU * ph).sin()) * f.head_world;
    f.chest *= ry(-4.0 * rh + 3.0 * lh);
    f
}

/// Generates the standard clips for a body.
pub fn standard_clips(r: &Rig, _skel: &Skeleton, p: &MotionParams) -> Vec<Clip> {
    let solver = Solver::new(r);
    let fps = p.fps.clamp(10.0, 120.0);
    let want = |n: &str| p.clips.is_empty() || p.clips.iter().any(|c| c == n);
    let leg = {
        let (a, b) = solver.leg_len(1);
        a + b
    };
    let mut out = Vec::new();
    if want("idle") {
        out.push(bake("idle", 4.0, true, 0.0, fps, &solver, |t| idle_frame(r, &solver, t)));
    }
    if want("walk") {
        let v = p.walk_speed.clamp(0.3, 2.5);
        // Steps per second: ~1.8 at 1.25 m/s for a 0.85 m leg; longer legs step slower.
        let cadence = 1.8 * (v / 1.25).powf(0.4) * (0.845 * r.s / leg).sqrt();
        let g = Gait {
            speed: v,
            period: 2.0 / cadence,
            stance: 0.62,
            heel_strike_deg: 15.0,
            toe_off_deg: 50.0,
            swing_lift: 0.09,
            run: false,
            center: 0.25,
            arm_swing: p.arm_swing,
        };
        out.push(bake("walk", g.period, true, v, fps.max(30.0), &solver, |t| gait_frame(r, &solver, &g, t)));
    }
    if want("run") {
        let v = p.run_speed.clamp(1.8, 8.0);
        let cadence = 2.7 * (v / 3.2).powf(0.3);
        let g = Gait {
            speed: v,
            period: 2.0 / cadence,
            stance: 0.3,
            heel_strike_deg: 6.0,
            toe_off_deg: 40.0,
            swing_lift: 0.24,
            run: true,
            center: 0.12,
            arm_swing: p.arm_swing,
        };
        out.push(bake("run", g.period, true, v, fps.max(30.0), &solver, |t| gait_frame(r, &solver, &g, t)));
    }
    if want("turn_left") {
        out.push(bake("turn_left", 1.1, false, 0.0, fps, &solver, |t| turn_frame(r, &solver, t, 1.0)));
    }
    if want("turn_right") {
        out.push(bake("turn_right", 1.1, false, 0.0, fps, &solver, |t| turn_frame(r, &solver, t, -1.0)));
    }
    if want("point") {
        out.push(bake("point", 2.4, false, 0.0, fps, &solver, |t| point_frame(r, &solver, t)));
    }
    if want("kneel") {
        out.push(bake("kneel", 2.0, false, 0.0, fps, &solver, |t| kneel_frame(r, &solver, t)));
    }
    if want("raise_arms") {
        out.push(bake("raise_arms", 2.5, false, 0.0, fps, &solver, |t| raise_arms_frame(r, &solver, t)));
    }
    if want("lie_down") {
        out.push(bake("lie_down", 4.4, false, 0.0, fps, &solver, |t| lie_down_frame(r, &solver, t)));
    }
    if want("lying") {
        out.push(bake("lying", 4.5, true, 0.0, fps, &solver, |t| lying_frame(r, t)));
    }
    if want("wake_up") {
        out.push(bake("wake_up", 5.2, false, 0.0, fps, &solver, |t| wake_up_frame(r, &solver, t)));
    }
    if want("sit") {
        out.push(bake("sit", 6.4, false, 0.0, fps, &solver, |t| sit_down_frame(r, &solver, t)));
    }
    if want("look_around") {
        out.push(bake("look_around", 6.0, false, 0.0, fps, &solver, |t| look_around_frame(r, &solver, t)));
    }
    if want("talk") {
        // Two phrases per loop, matched to idle's 4 s breath so it loops seamlessly.
        out.push(bake("talk", 4.0, true, 0.0, fps, &solver, |t| talk_frame(r, &solver, t, 4.0)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::humanoid::HumanoidParams;
    use serde_json::json;

    fn rig() -> Rig {
        let p: HumanoidParams = serde_json::from_value(json!({"name": "t"})).unwrap();
        Rig::new(&p)
    }

    fn fk(r: &Rig, clip: &Clip, t: f32) -> Vec<Vec3> {
        let skel = r.skeleton();
        clip.sample(&skel, t).model_matrices(&skel).iter().map(|m| m.w_axis.truncate()).collect()
    }

    #[test]
    fn walk_loops_seamlessly() {
        let r = rig();
        let clips = standard_clips(
            &r,
            &r.skeleton(),
            &MotionParams {
                clips: vec!["walk".into(), "run".into(), "idle".into(), "lying".into(), "talk".into()],
                ..Default::default()
            },
        );
        for c in &clips {
            assert!(c.looping);
            for tr in &c.tracks {
                let (a, b) = (tr.rotations[0], *tr.rotations.last().unwrap());
                assert!(a.dot(b).abs() > 0.99999, "{} {} seam", c.name, tr.bone);
            }
            // Just before and just after the seam, every joint is within a frame's motion.
            let before = fk(&r, c, c.duration - 1e-3);
            let after = fk(&r, c, 1e-3);
            for (i, (p, q)) in before.iter().zip(&after).enumerate() {
                assert!(p.distance(*q) < 0.01, "{} joint {} jumps {}", c.name, BONES[i].0, p.distance(*q));
            }
        }
    }

    #[test]
    fn feet_do_not_slide_in_stance() {
        let r = rig();
        let p = MotionParams::default();
        let clips = standard_clips(&r, &r.skeleton(), &MotionParams { clips: vec!["walk".into()], ..p.clone() });
        let walk = &clips[0];
        assert!((walk.speed - p.walk_speed).abs() < 1e-6);
        let g_period = walk.duration;
        let dt = 1.0 / 240.0;
        let foot = bone("foot_r");
        let ball = bone("toes_r");
        let mut worst: f32 = 0.0;
        let mut checked = 0;
        // Right foot is flat from 10% to 62% of stance (stance = 62% of the cycle).
        let mut t = 0.08 * g_period;
        while t < 0.36 * g_period {
            let a = fk(&r, walk, t);
            let b = fk(&r, walk, t + dt);
            // The game moves the body forward (-Z) at clip speed; add that to get ground motion.
            let world = |x: Vec3, tt: f32| x + Vec3::NEG_Z * walk.speed * tt;
            for j in [foot, ball] {
                let v = (world(b[j], t + dt) - world(a[j], t)) / dt;
                worst = worst.max(v.length());
            }
            checked += 1;
            t += dt;
        }
        assert!(checked > 50);
        assert!(worst < 0.12, "stance foot slides at {worst:.3} m/s (walk {} m/s)", walk.speed);
    }

    #[test]
    fn gait_feet_touch_the_ground() {
        let r = rig();
        let clips =
            standard_clips(&r, &r.skeleton(), &MotionParams { clips: vec!["walk".into()], ..Default::default() });
        let walk = &clips[0];
        let a0 = r.j("foot_r");
        // At mid-stance the ankle is at its rest height (foot flat on the ground).
        let mid = fk(&r, walk, 0.31 * walk.duration);
        assert!((mid[bone("foot_r")].y - a0.y).abs() < 0.01, "{}", mid[bone("foot_r")].y);
        // Mid-swing, the foot is clear of the ground.
        let swing = fk(&r, walk, 0.8 * walk.duration);
        assert!(swing[bone("foot_r")].y > a0.y + 0.03);
    }

    #[test]
    fn gestures_reach_their_poses() {
        let r = rig();
        let clips = standard_clips(&r, &r.skeleton(), &MotionParams::default());
        assert_eq!(clips.len(), CLIPS.len());
        let by = |n: &str| clips.iter().find(|c| c.name == n).unwrap();
        let up = fk(&r, by("raise_arms"), 2.5);
        assert!(up[bone("hand_r")].y > up[bone("head")].y, "hands above the head");
        let kneel = fk(&r, by("kneel"), 2.0);
        assert!(kneel[bone("shin_r")].y < 0.12, "right knee near the ground: {}", kneel[bone("shin_r")].y);
        let point = fk(&r, by("point"), 1.2);
        assert!(point[bone("hand_r")].z < point[bone("upper_arm_r")].z - 0.4, "arm points forward");
        // Lying: the head is down at the ground; waking ends standing tall; sitting is low.
        let head_rest = r.j("head").y;
        let lying = fk(&r, by("lying"), 1.0);
        assert!(lying[bone("head")].y < 0.25 && lying[bone("hips")].y < 0.2, "lying head {}", lying[bone("head")].y);
        let woke = fk(&r, by("wake_up"), by("wake_up").duration);
        assert!(woke[bone("head")].y > head_rest - 0.05, "wake_up ends standing: {}", woke[bone("head")].y);
        let start = fk(&r, by("wake_up"), 0.0);
        assert!(start[bone("head")].y < 0.25, "wake_up starts lying");
        let down = fk(&r, by("lie_down"), by("lie_down").duration);
        assert!(down[bone("head")].y < 0.25);
        let sat = fk(&r, by("sit"), by("sit").duration);
        assert!(sat[bone("hips")].y < 0.2 && sat[bone("head")].y > 0.6, "sitting up on the ground");
        let look = fk(&r, by("look_around"), 1.5);
        let ahead = fk(&r, by("look_around"), 0.0);
        let nose = |p: &[Vec3]| p[bone("head")] - p[bone("neck")];
        assert!(look[bone("head")].distance(ahead[bone("head")]) < 0.05 && nose(&look).x.abs() < 0.2);
        let talk = fk(&r, by("talk"), 1.0);
        assert!(talk[bone("hand_r")].y > fk(&r, by("idle"), 1.0)[bone("hand_r")].y + 0.15, "talking hand rises");
        let turn = by("turn_left");
        let end = turn.sample(&r.skeleton(), turn.duration);
        let fwd = end.rotations[0] * Vec3::NEG_Z;
        assert!(fwd.x < -0.95, "turn_left ends facing -X (the figure's left): {fwd}");
    }
}
