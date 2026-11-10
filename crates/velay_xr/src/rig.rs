//! Turning tracked poses into renderer [`View`]s.

use glam::{Quat, Vec3};
use velay_render::View;

/// A tracked pose in the XR reference space (metres; OpenXR's right-handed, +Y up, −Z forward,
/// which is also Velay's convention).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// Position.
    pub position: Vec3,
    /// Orientation.
    pub orientation: Quat,
}

/// An eye's field of view as OpenXR reports it: four half-angles in radians (left and down
/// negative). Usually asymmetric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fov {
    /// Left edge angle (negative).
    pub left: f32,
    /// Right edge angle.
    pub right: f32,
    /// Top edge angle.
    pub up: f32,
    /// Bottom edge angle (negative).
    pub down: f32,
}

impl Fov {
    /// The vertical field of view in degrees.
    ///
    /// The renderer takes a symmetric vertical FOV plus the target's aspect ratio, so an
    /// asymmetric eye frustum is approximated by its total extent. Exact per-eye projection
    /// needs an off-axis projection in `View` (requested from the renderer owner).
    pub fn vertical_deg(&self) -> f32 {
        (self.up - self.down).to_degrees()
    }
}

/// The world-space origin of the tracking space: where the player stands and which way the
/// play space faces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rig {
    /// World position of the tracking origin.
    pub origin: Vec3,
    /// Rotation about +Y applied to the tracking space.
    pub yaw: f32,
}

impl Rig {
    /// A rig at the given view (normally the world's active camera), keeping only its yaw so
    /// the horizon stays level whatever the camera's pitch.
    pub fn from_view(v: &View) -> Rig {
        let fwd = v.rotation * Vec3::NEG_Z;
        let yaw = (-fwd.x).atan2(-fwd.z);
        Rig { origin: v.eye, yaw }
    }

    /// The renderer view for one eye at `pose` (tracking space) with field of view `fov`.
    /// A pose in the headset's tracking space (a hand's aim, the head) placed in the world.
    pub fn to_world(&self, pose: Pose) -> Pose {
        let r = Quat::from_rotation_y(self.yaw);
        Pose { position: self.origin + r * pose.position, orientation: r * pose.orientation }
    }

    pub fn eye_view(&self, pose: Pose, fov: Fov, near: f32, far: f32) -> View {
        let r = Quat::from_rotation_y(self.yaw);
        // The eye's exact asymmetric frustum (OpenXR gives angles; the view takes tangents).
        let t = [fov.left.tan(), fov.right.tan(), fov.up.tan(), fov.down.tan()];
        View::from_tangents(self.origin + r * pose.position, r * pose.orientation, t, near, far)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rig_keeps_yaw_and_drops_pitch() {
        let cam = View::look_at(Vec3::new(0.0, 5.0, 10.0), Vec3::ZERO, 50.0);
        let rig = Rig::from_view(&cam);
        assert!(rig.yaw.abs() < 1e-5, "looking down -Z has zero yaw, got {}", rig.yaw);
        let head = Pose { position: Vec3::new(0.0, 0.0, 0.0), orientation: Quat::IDENTITY };
        let fov = Fov { left: -0.8, right: 0.7, up: 0.75, down: -0.85 };
        let v = rig.eye_view(head, fov, 0.05, 500.0);
        assert_eq!(v.eye, cam.eye);
        let fwd = v.rotation * Vec3::NEG_Z;
        assert!(fwd.y.abs() < 1e-5, "eye view stays level");
        // An exact off-axis frustum: the vertical extent of the tangents, shifted to centre it.
        let half = (0.75f32.tan() - (-0.85f32).tan()) / 2.0;
        assert!((v.fov_y_deg - (2.0 * half.atan()).to_degrees()).abs() < 1e-3);
        assert!(v.shift[1] > 0.0, "more frustum below than above: the picture shifts up");
    }

    #[test]
    fn head_offset_rotates_with_the_rig() {
        let rig = Rig { origin: Vec3::new(1.0, 1.0, 1.0), yaw: std::f32::consts::FRAC_PI_2 };
        let head = Pose { position: Vec3::new(0.0, 0.0, -1.0), orientation: Quat::IDENTITY };
        let v = rig.eye_view(head, Fov { left: -1.0, right: 1.0, up: 1.0, down: -1.0 }, 0.1, 100.0);
        // Facing -Z rotated 90° about +Y faces -X.
        assert!((v.eye - Vec3::new(0.0, 1.0, 1.0)).length() < 1e-5, "{:?}", v.eye);
    }
}
