//! Controllers → [`Input`]: the same axes and actions keyboard and touch produce, so game
//! logic is device-agnostic.
//!
//! | Controller (Touch layout) | Input |
//! |---|---|
//! | left thumbstick | `move_x`, `move_y` |
//! | right A | `jump` |
//! | right trigger | `interact` |
//! | left grip | `run` |
//! | right B / left menu | `confirm` |
//! | each hand's aim pose + trigger (or hand-tracking pinch) | an `xr_aim` pointer (ids 10 left, 11 right) |
//! | the headset | `Input::head` |

use crate::rig::{Pose, Rig};
use glam::{Vec2, Vec3};
use velay_core::{HeadPose, Input, Pointer, PointerKind, PointerPhase, PointerRay};

/// The bindings, as OpenXR paths for the Oculus Touch interaction profile.
pub const TOUCH_PROFILE: &str = "/interaction_profiles/oculus/touch_controller";
/// Left thumbstick (vector2f).
pub const MOVE: &str = "/user/hand/left/input/thumbstick";
/// Right A button.
pub const JUMP: &str = "/user/hand/right/input/a/click";
/// Right trigger.
pub const INTERACT: &str = "/user/hand/right/input/trigger/value";
/// Left grip.
pub const RUN: &str = "/user/hand/left/input/squeeze/value";
/// Right B button.
pub const CONFIRM: &str = "/user/hand/right/input/b/click";
/// The generic profile hand tracking exposes on Quest: aim pose plus pinch as `select`.
pub const SIMPLE_PROFILE: &str = "/interaction_profiles/khr/simple_controller";
/// Each hand's aim pose (the ray a pointer casts).
pub const AIM: [&str; 2] = ["/user/hand/left/input/aim/pose", "/user/hand/right/input/aim/pose"];
/// Each hand's select on Touch: the trigger.
pub const SELECT_TOUCH: [&str; 2] = ["/user/hand/left/input/trigger/value", "/user/hand/right/input/trigger/value"];
/// Each hand's select on the simple profile: a pinch with hand tracking.
pub const SELECT_SIMPLE: [&str; 2] = ["/user/hand/left/input/select/click", "/user/hand/right/input/select/click"];
/// Pointer ids for the left and right hand.
pub const HAND_POINTER: [u32; 2] = [10, 11];

/// Controller state read this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Controllers {
    /// Left thumbstick, x right and y forward, each −1..1.
    pub stick: Vec2,
    /// Jump button held.
    pub jump: bool,
    /// Interact (trigger) held.
    pub interact: bool,
    /// Run (grip) held.
    pub run: bool,
    /// Confirm held.
    pub confirm: bool,
    /// Each hand's aim pose in tracking space, when tracked.
    pub aim: [Option<Pose>; 2],
    /// Each hand's select (trigger or pinch) held.
    pub select: [bool; 2],
    /// The head pose in tracking space, when tracked.
    pub head: Option<Pose>,
}

/// Small stick drift below this is ignored.
pub const DEADZONE: f32 = 0.15;

impl Controllers {
    /// The game input for this state.
    pub fn input(&self) -> Input {
        let mut input = Input::default();
        let s = if self.stick.length() < DEADZONE { Vec2::ZERO } else { self.stick.clamp_length_max(1.0) };
        input.axes.insert("move_x".into(), s.x);
        input.axes.insert("move_y".into(), s.y);
        for (held, action) in
            [(self.jump, "jump"), (self.interact, "interact"), (self.run, "run"), (self.confirm, "confirm")]
        {
            if held {
                input.held.insert(action.into());
            }
        }
        input
    }

    /// The game input with each tracked hand as an aim pointer and the head pose, placed in the
    /// world by `rig`. `was_selected` is last frame's `select`, for the down/up edges.
    pub fn input_with(&self, rig: &Rig, was_selected: [bool; 2]) -> Input {
        let mut input = self.input();
        for hand in 0..2 {
            let Some(aim) = self.aim[hand] else { continue };
            let w = rig.to_world(aim);
            let phase = match (was_selected[hand], self.select[hand]) {
                (false, true) => PointerPhase::Down,
                (true, true) => PointerPhase::Held,
                (true, false) => PointerPhase::Up,
                (false, false) => PointerPhase::Hover,
            };
            let dir = w.orientation * Vec3::NEG_Z;
            input.pointers.push(Pointer {
                id: HAND_POINTER[hand],
                kind: PointerKind::XrAim,
                phase,
                ray: Some(PointerRay { origin: w.position.to_array(), dir: dir.to_array() }),
                ..Default::default()
            });
        }
        if let Some(h) = self.head {
            let w = rig.to_world(h);
            input.head = Some(HeadPose { position: w.position.to_array(), rotation: w.orientation.to_array() });
        }
        input
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stick_and_buttons_map_to_actions() {
        let c = Controllers { stick: Vec2::new(0.6, 0.9), jump: true, ..Default::default() };
        let i = c.input();
        assert!(i.axis("move_y") > 0.8 && i.axis("move_x") > 0.5);
        assert!((Vec2::new(i.axis("move_x"), i.axis("move_y")).length() - 1.0).abs() < 1e-5);
        assert!(i.held("jump") && !i.held("run"));
    }

    #[test]
    fn hands_become_aim_pointers_in_world_space() {
        let rig = Rig { origin: Vec3::new(0.0, 0.0, 5.0), yaw: std::f32::consts::FRAC_PI_2 };
        let aim = Pose { position: Vec3::new(0.2, 1.2, -0.3), orientation: glam::Quat::IDENTITY };
        let c = Controllers { aim: [None, Some(aim)], select: [false, true], head: Some(aim), ..Default::default() };
        let i = c.input_with(&rig, [false, false]);
        assert_eq!(i.pointers.len(), 1, "an untracked hand has no pointer");
        let p = &i.pointers[0];
        assert_eq!((p.id, p.kind, p.phase), (11, PointerKind::XrAim, PointerPhase::Down));
        let r = p.ray.unwrap();
        // Yaw 90 degrees turns the hand's -Z (forward) to world -X.
        assert!((Vec3::from(r.dir) - Vec3::NEG_X).length() < 1e-5, "{:?}", r.dir);
        assert!(
            (Vec3::from(r.origin) - (rig.origin + glam::Quat::from_rotation_y(rig.yaw) * aim.position)).length() < 1e-5
        );
        assert!(i.head.is_some());
        assert_eq!(c.input_with(&rig, [false, true]).pointers[0].phase, PointerPhase::Held);
        let released = Controllers { select: [false, false], ..c };
        assert_eq!(released.input_with(&rig, [false, true]).pointers[0].phase, PointerPhase::Up);
    }

    #[test]
    fn deadzone_hides_drift() {
        let i = Controllers { stick: Vec2::new(0.05, -0.08), ..Default::default() }.input();
        assert_eq!((i.axis("move_x"), i.axis("move_y")), (0.0, 0.0));
    }
}
