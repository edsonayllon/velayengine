//! Going along a path: `FollowSpline` carries its entity along another's `Spline` or `Road`.

use crate::behaviours::PathMode;
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use velay_core::spline::line_of;
use velay_core::{Component, EntityId, Parent, Time, Transform, World, place_of};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_false(v: &bool) -> bool {
    !*v
}

/// Carries this entity along a `Spline` at an even pace: a train on its rails, a car on a road, a
/// camera on a dolly track. Set `speed` to 0 and move `at` yourself (with a `Tween`-like script or
/// a slider) to place it by hand.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct FollowSpline {
    /// The name of the entity whose `Spline` it goes along; its `Road`'s surface, if it has one.
    pub spline: String,
    /// Metres a second. Below 0 it goes backwards.
    pub speed: f32,
    /// How many metres along it is.
    pub at: f32,
    /// What it does at the end of an open path. (A closed one it goes round and round, unless
    /// this is `once`.)
    pub mode: PathMode,
    /// Turn to where the path leads, uphill and down too.
    pub face: bool,
    /// How far it leans into bends, in degrees for each degree a metre the path turns.
    #[serde(skip_serializing_if = "is_zero")]
    pub bank: f32,
    /// Metres it keeps to the right of the path, or the left below 0: its lane.
    #[serde(skip_serializing_if = "is_zero")]
    pub beside: f32,
    /// Metres above the path.
    #[serde(skip_serializing_if = "is_zero")]
    pub lift: f32,
    /// On its way back along a `pingpong` path. Kept by the simulation.
    #[serde(skip_serializing_if = "is_false")]
    pub back: bool,
    /// A `once` path is at its end. Kept by the simulation, which also sends `path_finished`.
    #[serde(skip_serializing_if = "is_false")]
    pub finished: bool,
}

impl Default for FollowSpline {
    fn default() -> Self {
        FollowSpline {
            spline: String::new(),
            speed: 3.0,
            at: 0.0,
            mode: PathMode::Loop,
            face: true,
            bank: 0.0,
            beside: 0.0,
            lift: 0.0,
            back: false,
            finished: false,
        }
    }
}

impl Component for FollowSpline {
    const NAME: &'static str = "FollowSpline";
}

/// System: moves everything with a [`FollowSpline`] along.
pub fn follow_splines(world: &mut World) {
    let mut all: Vec<EntityId> = world.view::<FollowSpline>().entities().to_vec();
    if all.is_empty() {
        return;
    }
    all.sort_unstable();
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    for e in all {
        let Some(mut f) = world.get::<FollowSpline>(e) else { continue };
        let Some(path) = world.find(&f.spline).filter(|p| *p != e) else { continue };
        let Some(line) = line_of(world, path) else { continue };
        let was = f.clone();
        let long = line.length();
        let step = if f.finished { 0.0 } else { f.speed * dt };
        let to = f.at + if f.back { -step } else { step };
        let past = to < 0.0 || to > long;
        f.at = match f.mode {
            PathMode::Once => to.clamp(0.0, long),
            _ if line.closed => to.rem_euclid(long.max(1e-6)),
            PathMode::Loop => to.rem_euclid(long.max(1e-6)),
            PathMode::Pingpong if past => {
                f.back = !f.back;
                (if to < 0.0 { -to } else { 2.0 * long - to }).clamp(0.0, long)
            }
            PathMode::Pingpong => to,
        };
        let ended = step != 0.0 && f.mode == PathMode::Once && !f.finished && past;
        f.finished |= ended;
        let Some((p, d)) = line.at(f.at) else { continue };
        let place = place_of(world, path);
        let into = match world.get::<Parent>(e) {
            Some(up) => place_of(world, up.entity).inverse() * place,
            None => place,
        };
        let up = Vec3::Y;
        // Backwards along it, it still looks where it goes.
        let ahead = if (f.speed < 0.0) != f.back { -d } else { d };
        let right = ahead.cross(up).normalize_or(Vec3::X);
        let at = p + right * f.beside + right.cross(ahead) * f.lift;
        let mut t = world.get::<Transform>(e).unwrap_or_default();
        t.translation = into.transform_point3(at);
        if f.face {
            let turned = Quat::from_mat3(&Mat3::from_cols(right, right.cross(ahead), -ahead));
            let mut lean = 0.0;
            if f.bank != 0.0
                && let (Some((_, a)), Some((_, b))) = (line.at(f.at - 1.0), line.at(f.at + 1.0))
            {
                let turn =
                    a.with_y(0.0).normalize_or_zero().cross(b.with_y(0.0).normalize_or_zero()).y.clamp(-1.0, 1.0);
                let turn = if ahead == d { turn } else { -turn };
                lean = (velay_core::exact::atan2(turn, (1.0 - turn * turn).sqrt()) * 0.5 * f.bank).clamp(-1.0, 1.0);
            }
            let (_, frame, _) = into.to_scale_rotation_translation();
            t.rotation = (frame * turned * Quat::from_rotation_z(lean)).normalize();
        }
        world.insert(e, t);
        if ended {
            crate::events::emit(world, "path_finished", Some(e), serde_json::json!({"spline": f.spline}));
        }
        if f != was {
            world.insert(e, f);
        }
    }
}
