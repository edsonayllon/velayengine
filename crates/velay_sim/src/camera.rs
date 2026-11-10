//! Third-person follow camera.

use crate::physics::PhysicsState;
use crate::util::{find, set_world_tr, smooth_factor, sorted, world_pose};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use velay_core::{Component, Input, Parent, Time, Transform, World, look_rotation};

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
    /// Current orbit yaw in degrees (written by the sim; unset = start behind the target).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yaw_deg: Option<f32>,
    /// Pitch added by `look_y` input (written by the sim).
    pub look_pitch_deg: f32,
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
            yaw_deg: None,
            look_pitch_deg: 0.0,
        }
    }
}

/// Yaw (radians) of the direction `rotation` faces, measured like `Quat::from_rotation_y`.
fn facing_yaw(rotation: glam::Quat) -> f32 {
    let f = rotation * Vec3::NEG_Z;
    (-f.x).atan2(-f.z)
}

/// Shortest signed angle from `a` to `b`, radians.
fn angle_diff(a: f32, b: f32) -> f32 {
    let d = (b - a).rem_euclid(std::f32::consts::TAU);
    if d > std::f32::consts::PI { d - std::f32::consts::TAU } else { d }
}

/// System: places every `FollowCamera`. Runs after physics and the character controller.
pub fn follow_cameras(world: &mut World) {
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
    let input = world.resource::<Input>().cloned().unwrap_or_default();
    let (look_x, look_y) = (input.axis("look_x"), input.axis("look_y"));
    let ids = sorted(&world.view::<FollowCamera>());
    for e in ids {
        let mut fc = world.get::<FollowCamera>(e).unwrap();
        let Some(target) = find(world, &fc.target) else { continue };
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
            let away = (-angle_diff(yaw, target_yaw).abs()).cos().max(0.0);
            yaw += angle_diff(yaw, target_yaw) * smooth_factor(3.0, dt) * away;
        }
        yaw = angle_diff(0.0, yaw);
        fc.yaw_deg = Some(yaw.to_degrees());

        let pitch = (fc.pitch_deg + fc.look_pitch_deg).clamp(-80.0, 85.0).to_radians();
        let pivot = tp.translation + Vec3::Y * fc.height;
        let dir = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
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
