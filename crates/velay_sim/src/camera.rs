//! Third-person follow camera.

use crate::physics::PhysicsState;
use crate::util::{find, set_world_tr, smooth_factor, sorted, world_pose};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use velay_core::{Component, Input, Parent, Time, Transform, World, exact, look_rotation};

/// A third-person camera that orbits behind a target. Put it on the entity with the `Camera`.
///
/// It stays `distance` meters from a pivot `height` meters above the target, looking down at
/// `pitch_deg`. The `look_x`/`look_y` input axes orbit it; otherwise it eases back behind the
/// target as the target moves away from it. With `collide`, walls between the target and the
/// camera pull it in instead of hiding the target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct FollowCamera {
    /// Name of the entity to follow.
    pub target: String,
    /// Distance from the pivot in meters.
    pub distance: f32,
    /// Pivot height above the target's origin in meters (about the shoulders for a character).
    pub height: f32,
    /// Look-down angle in degrees (0 = level, 90 = straight down).
    pub pitch_deg: f32,
    /// How quickly the camera catches up (higher = tighter, 0 = rigid).
    pub smoothing: f32,
    /// Pull in when geometry is between the target and the camera.
    pub collide: bool,
    /// Orbit speed at full `look_x`/`look_y` deflection, degrees per second.
    pub orbit_speed_deg: f32,
    /// Ease back behind the target while it moves away from the camera.
    pub auto_behind: bool,
    /// Leads the view the way the target is moving, by this many seconds of its movement (0 off;
    /// 0.2 to 0.5 shows a runner what is coming).
    #[serde(skip_serializing_if = "is_zero")]
    pub look_ahead: f32,
    /// How far the target may move before the camera follows, in metres: along the ground, then
    /// up and down. `[0, 1.5]` holds the view level through small jumps; `[0.5, 0]` stops it
    /// twitching with every step.
    #[serde(skip_serializing_if = "is_still")]
    pub dead_zone: [f32; 2],
    /// Where the camera thinks the target is, inside the dead zone (written by the sim).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held_at: Option<[f32; 3]>,
    /// Where the target was last tick, while looking ahead (written by the sim).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seen_at: Option<[f32; 3]>,
    /// How far the view leads now, in metres (written by the sim).
    #[serde(skip_serializing_if = "is_nowhere")]
    pub lead: [f32; 3],
    /// Current orbit yaw in degrees (written by the sim; unset = start behind the target).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yaw_deg: Option<f32>,
    /// Pitch added by `look_y` input (written by the sim).
    pub look_pitch_deg: f32,
}
fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_still(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
}
fn is_nowhere(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}

impl Component for FollowCamera {
    const NAME: &'static str = "FollowCamera";
}

impl Default for FollowCamera {
    fn default() -> Self {
        FollowCamera {
            target: String::new(),
            distance: 5.0,
            height: 1.5,
            pitch_deg: 15.0,
            smoothing: 10.0,
            collide: true,
            orbit_speed_deg: 120.0,
            auto_behind: true,
            look_ahead: 0.0,
            dead_zone: [0.0; 2],
            held_at: None,
            seen_at: None,
            lead: [0.0; 3],
            yaw_deg: None,
            look_pitch_deg: 0.0,
        }
    }
}

/// Yaw (radians) of the direction `rotation` faces, measured like `Quat::from_rotation_y`.
fn facing_yaw(rotation: glam::Quat) -> f32 {
    let f = rotation * Vec3::NEG_Z;
    exact::atan2(-f.x, -f.z)
}

/// Shortest signed angle from `a` to `b`, radians.
fn angle_diff(a: f32, b: f32) -> f32 {
    let d = (b - a).rem_euclid(std::f32::consts::TAU);
    if d > std::f32::consts::PI { d - std::f32::consts::TAU } else { d }
}

/// The point the camera watches for a target at `at`: inside the dead zone it stays where it was,
/// and it leads the way the target moves.
fn watched(fc: &mut FollowCamera, at: Vec3, dt: f32) -> Vec3 {
    let mut p = at;
    let [across, up] = fc.dead_zone.map(|d| d.max(0.0));
    if across > 0.0 || up > 0.0 {
        let off = fc.held_at.map_or(Vec3::ZERO, |h| Vec3::from_array(h) - at);
        let ground = Vec3::new(off.x, 0.0, off.z).clamp_length_max(across);
        p = at + ground + Vec3::Y * off.y.clamp(-up, up);
        fc.held_at = Some(p.to_array());
    } else {
        fc.held_at = None;
    }
    if fc.look_ahead > 0.0 && dt > 0.0 {
        let step = fc.seen_at.map_or(Vec3::ZERO, |s| at - Vec3::from_array(s));
        // A leap no one could run is the target being put somewhere else: nothing to lead.
        let speed = if step.length() / dt > 60.0 { Vec3::ZERO } else { step / dt };
        let lead = Vec3::from_array(fc.lead);
        fc.lead = lead.lerp(Vec3::new(speed.x, 0.0, speed.z) * fc.look_ahead, smooth_factor(3.0, dt)).to_array();
        fc.seen_at = Some(at.to_array());
    } else {
        (fc.lead, fc.seen_at) = ([0.0; 3], None);
    }
    p + Vec3::from_array(fc.lead)
}

/// System: places every `FollowCamera`. Runs after physics and the character controller.
pub fn follow_cameras(world: &mut World) {
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
    let input = world.resource::<Input>().cloned().unwrap_or_default();
    let ids = sorted(&world.view::<FollowCamera>());
    for e in ids {
        let mut fc = world.get::<FollowCamera>(e).unwrap();
        let Some(target) = find(world, &fc.target) else { continue };
        // Each player turns the camera that follows them.
        let own = crate::players::input_of(world, target, &input);
        let (look_x, look_y) = (own.axis("look_x"), own.axis("look_y"));
        let parents = world.view::<Parent>();
        let mut transforms = world.view_mut::<Transform>();
        let tp = world_pose(&transforms, &parents, target);
        let target_yaw = facing_yaw(tp.rotation);
        let mut yaw = fc.yaw_deg.map(f32::to_radians).unwrap_or(target_yaw);

        if look_x != 0.0 || look_y != 0.0 {
            yaw -= look_x * fc.orbit_speed_deg.to_radians() * dt;
            fc.look_pitch_deg = (fc.look_pitch_deg + look_y * fc.orbit_speed_deg * dt).clamp(-80.0, 80.0);
        } else if fc.auto_behind {
            // Weight by how much the target faces away from the camera: walking away recentres,
            // strafing sideways doesn't, so camera-relative movement never spirals.
            let away = exact::cos(-angle_diff(yaw, target_yaw).abs()).max(0.0);
            yaw += angle_diff(yaw, target_yaw) * smooth_factor(3.0, dt) * away;
        }
        yaw = angle_diff(0.0, yaw);
        fc.yaw_deg = Some(yaw.to_degrees());

        let pitch = (fc.pitch_deg + fc.look_pitch_deg).clamp(-80.0, 85.0).to_radians();
        let over = tp.translation + Vec3::Y * fc.height;
        let mut pivot = watched(&mut fc, tp.translation, dt) + Vec3::Y * fc.height;
        // What it watches may lead the target, or trail it, but never through a wall.
        if fc.collide
            && let Some(ps) = world.resource::<PhysicsState>()
            && let Some((_, hit)) = ps.ray_cast(over, pivot - over, over.distance(pivot) + 0.2, Some(target))
        {
            pivot = over + (pivot - over).normalize_or_zero() * (hit - 0.2).max(0.0);
        }
        let dir =
            Vec3::new(exact::sin(yaw) * exact::cos(pitch), exact::sin(pitch), exact::cos(yaw) * exact::cos(pitch));
        let mut dist = fc.distance.max(0.1);
        if fc.collide
            && let Some(ps) = world.resource::<PhysicsState>()
            && let Some((_, hit)) = ps.ray_cast(pivot, dir, dist, Some(target))
        {
            dist = (hit - 0.2).max(0.2);
        }
        let goal = pivot + dir * dist;

        let cur = world_pose(&transforms, &parents, e);
        let first = !transforms.contains(e);
        let mut p = if first { goal } else { cur.translation.lerp(goal, smooth_factor(fc.smoothing, dt)) };
        // Never let smoothing drag the camera behind a wall: clamp to the collided distance.
        let off = p - pivot;
        if off.length() > dist {
            p = pivot + off.normalize_or_zero() * dist;
        }
        let rot = look_rotation(pivot - p, Vec3::Y);
        if first {
            transforms.insert(e, Transform { translation: p, rotation: rot, ..Default::default() });
        } else {
            set_world_tr(&mut transforms, &parents, e, p, rot);
        }
        drop((parents, transforms));
        world.insert(e, fc);
    }
}
