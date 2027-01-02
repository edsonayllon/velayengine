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
//! | each hand whole: aim and grip poses, trigger, grip, A/X, B/Y, menu, stick | `Input::xr_hands` |
//! | each hand's thumbstick | its aim pointer's `scroll`: a list under the beam scrolls, as under a wheel |
//! | the headset | `Input::head` |
//!
//! Haptics go the other way: a `rumble` host request with a `hand` buzzes that controller.

use crate::rig::{Pose, Rig};
use glam::{Vec2, Vec3};
use velay_core::{HeadPose, Input, Pointer, PointerKind, PointerPhase, PointerRay, XrHand, XrPose};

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
/// Each hand's grip pose (where it is held).
pub const GRIP: [&str; 2] = ["/user/hand/left/input/grip/pose", "/user/hand/right/input/grip/pose"];
/// Each hand's squeeze on Touch.
pub const SQUEEZE: [&str; 2] = ["/user/hand/left/input/squeeze/value", "/user/hand/right/input/squeeze/value"];
/// X and A, Y and B on Touch.
pub const PRIMARY: [&str; 2] = ["/user/hand/left/input/x/click", "/user/hand/right/input/a/click"];
pub const SECONDARY: [&str; 2] = ["/user/hand/left/input/y/click", "/user/hand/right/input/b/click"];
/// The menu button: on Touch only the left controller has one; the simple profile (bare hands)
/// has one on each hand.
pub const MENU_TOUCH: &str = "/user/hand/left/input/menu/click";
pub const MENU_SIMPLE: [&str; 2] = ["/user/hand/left/input/menu/click", "/user/hand/right/input/menu/click"];
/// Each thumbstick, and pressing it in.
pub const STICK: [&str; 2] = ["/user/hand/left/input/thumbstick", "/user/hand/right/input/thumbstick"];
pub const STICK_CLICK: [&str; 2] =
    ["/user/hand/left/input/thumbstick/click", "/user/hand/right/input/thumbstick/click"];
/// Each controller's motor.
pub const HAPTIC: [&str; 2] = ["/user/hand/left/output/haptic", "/user/hand/right/output/haptic"];

/// One hand's own state this frame, beyond its aim and select.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HandState {
    /// The runtime reports the simple profile for it: a bare hand.
    pub bare: bool,
    /// The grip pose in tracking space, when tracked.
    pub grip: Option<Pose>,
    /// The trigger or pinch, and the squeeze, 0..1.
    pub select: f32,
    pub squeeze: f32,
    pub primary: bool,
    pub secondary: bool,
    pub menu: bool,
    pub stick: Vec2,
    pub stick_click: bool,
    /// The runtime's model of this controller has loaded (`XrHand::MODEL_ASSETS`).
    pub model: bool,
    /// A bare hand's joints in tracking space (pose and radius), when tracked.
    pub joints: Option<[(Pose, f32); 26]>,
}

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
    /// Each hand's own state (left, right).
    pub hands: [HandState; 2],
    /// How long this frame is on the display (seconds): a stick's scroll is its speed times this.
    pub frame_seconds: f32,
}

/// Small stick drift below this is ignored.
pub const DEADZONE: f32 = 0.15;
/// A thumbstick scrolls what its beam is on at this many UI units a second at full tilt, whatever
/// the panel's pixels a unit (a wheel notch is 40 pixels), past [`SCROLL_DEAD`]. 600 (Godot's) was slow
/// on a headset: a long settings list took several seconds.
pub const STICK_SCROLL: f32 = 1500.0;
pub const SCROLL_DEAD: f32 = 0.12;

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
            let stick = self.hands[hand].stick;
            // Pulled down, a list goes on down: a stick's y is up, a scroll's (as a wheel's) down.
            let scroll = if stick.length() > SCROLL_DEAD {
                Vec2::new(stick.x, -stick.y) * STICK_SCROLL * self.frame_seconds
            } else {
                Vec2::ZERO
            };
            input.pointers.push(Pointer {
                id: HAND_POINTER[hand],
                kind: PointerKind::XrAim,
                phase,
                ray: Some(PointerRay { origin: w.position.to_array(), dir: dir.to_array() }),
                scroll: scroll.to_array(),
                ..Default::default()
            });
        }
        if let Some(h) = self.head {
            let w = rig.to_world(h);
            input.head = Some(HeadPose { position: w.position.to_array(), rotation: w.orientation.to_array() });
        }
        let world = |p: Option<Pose>| {
            p.map(|p| {
                let w = rig.to_world(p);
                XrPose { position: w.position.to_array(), rotation: w.orientation.to_array() }
            })
        };
        for (side, h) in self.hands.iter().enumerate() {
            let (aim, grip) = (world(self.aim[side]), world(h.grip));
            // A hand the runtime doesn't track at all isn't listed.
            if aim.is_none() && grip.is_none() {
                continue;
            }
            input.xr_hands.push(XrHand {
                side: side as u8,
                bare: h.bare,
                aim,
                grip,
                select: h.select,
                // Bare hands have no grip button: theirs is how far the fingers curl.
                squeeze: if h.bare { h.joints.as_ref().map_or(0.0, grab_strength) } else { h.squeeze },
                primary: h.primary,
                secondary: h.secondary,
                menu: h.menu,
                stick: h.stick.to_array(),
                stick_click: h.stick_click,
                model: h.model,
                joints: h.joints.map(|js| {
                    js.map(|(p, radius)| {
                        let w = rig.to_world(p);
                        velay_core::XrJoint {
                            position: w.position.to_array(),
                            rotation: w.orientation.to_array(),
                            radius,
                        }
                    })
                }),
            });
        }
        input
    }
}

/// The middle, ring and little fingertips' mean distance from the palm, over the wrist-to-middle-knuckle
/// length, for an open hand (strength 0) and a fist (1). A relaxed open hand is about 1.35, a loose
/// grab about 0.8 and a fist about 0.4 (measured for the Godot build's Quest export).
const GRAB_OPEN: f32 = 1.2;
const GRAB_FIST: f32 = 0.6;

/// How closed a bare hand is, 0 (open) to 1 (a fist), from its joints (OpenXR's order): a grab
/// or a fist curls the middle, ring and little fingers, which a pinch (the thumb and index) leaves
/// out, so it can serve as the hand's grip. The index must curl too: a hand pointing (the index
/// out, the others curled, as for poking a panel or Meta's keyboard) isn't gripping.
pub fn grab_strength(joints: &[(Pose, f32); 26]) -> f32 {
    const PALM: usize = 0;
    const WRIST: usize = 1;
    const INDEX_TIP: usize = 10;
    const MIDDLE_PROXIMAL: usize = 12;
    const TIPS: [usize; 3] = [15, 20, 25];
    let at = |j: usize| joints[j].0.position;
    let size = at(WRIST).distance(at(MIDDLE_PROXIMAL));
    if size < 0.01 {
        return 0.0;
    }
    let strength = |ratio: f32| ((ratio - GRAB_OPEN) / (GRAB_FIST - GRAB_OPEN)).clamp(0.0, 1.0);
    let others = TIPS.iter().map(|&t| at(t).distance(at(PALM))).sum::<f32>() / TIPS.len() as f32 / size;
    let index = at(INDEX_TIP).distance(at(PALM)) / size;
    strength(others).min(strength(index))
}

/// Takes the hands, pointers and buttons out of `input` while the session has no input focus
/// (the system menu is over the game), and says so; the head stays, so the game keeps drawing
/// where it was.
// Used by the session loop, which only builds where OpenXR runs.
#[cfg_attr(not(any(target_os = "android", target_os = "linux", target_os = "windows")), allow(dead_code))]
pub(crate) fn withhold(input: &mut velay_core::Input) {
    input.held.clear();
    input.axes.clear();
    input.pointers.clear();
    input.xr_hands.clear();
    input.host.unfocused = true;
}

/// The last tick a leaving session gives the game: the last input without its hands, with
/// `backgrounded` set so the game saves.
// Used by the session loop, which only builds where OpenXR runs.
#[cfg_attr(not(any(target_os = "android", target_os = "linux", target_os = "windows")), allow(dead_code))]
pub(crate) fn leaving(last: &velay_core::Input) -> velay_core::Input {
    let mut input = last.clone();
    withhold(&mut input);
    input.host.backgrounded = true;
    input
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
    fn each_tracked_hand_is_listed_whole_in_world_space() {
        let rig = Rig { origin: Vec3::new(0.0, 0.0, 5.0), yaw: std::f32::consts::FRAC_PI_2 };
        let grip = Pose { position: Vec3::new(0.1, 1.0, -0.2), orientation: glam::Quat::IDENTITY };
        let right = HandState {
            grip: Some(grip),
            squeeze: 0.8,
            primary: true,
            stick: Vec2::new(0.0, 1.0),
            ..Default::default()
        };
        let c = Controllers { aim: [None, Some(grip)], hands: [HandState::default(), right], ..Default::default() };
        let i = c.input_with(&rig, [false, false]);
        assert_eq!(i.xr_hands.len(), 1, "an untracked hand isn't listed");
        let h = i.xr_hands[0];
        assert_eq!((h.side, h.bare, h.squeeze, h.primary, h.stick), (1, false, 0.8, true, [0.0, 1.0]));
        let g = Vec3::from(h.grip.expect("the grip pose").position);
        assert!((g - rig.to_world(grip).position).length() < 1e-5);
        assert!(Controllers::default().input_with(&rig, [false, false]).xr_hands.is_empty());
    }

    #[test]
    fn a_thumbstick_scrolls_under_its_beam() {
        let rig = Rig { origin: Vec3::ZERO, yaw: 0.0 };
        let aim = Pose { position: Vec3::new(0.2, 1.2, -0.3), orientation: glam::Quat::IDENTITY };
        let pulled = HandState { stick: Vec2::new(0.0, -1.0), ..Default::default() };
        let c = Controllers {
            aim: [None, Some(aim)],
            hands: [HandState::default(), pulled],
            frame_seconds: 0.01,
            ..Default::default()
        };
        assert_eq!(c.input_with(&rig, [false, false]).pointers[0].scroll, [0.0, STICK_SCROLL * 0.01]);
        let drift = HandState { stick: Vec2::new(0.1, 0.0), ..Default::default() };
        let c = Controllers { hands: [HandState::default(), drift], ..c };
        assert_eq!(c.input_with(&rig, [false, false]).pointers[0].scroll, [0.0, 0.0]);
    }

    #[test]
    fn deadzone_hides_drift() {
        let i = Controllers { stick: Vec2::new(0.05, -0.08), ..Default::default() }.input();
        assert_eq!((i.axis("move_x"), i.axis("move_y")), (0.0, 0.0));
    }

    fn busy() -> velay_core::Input {
        let mut input = velay_core::Input::default();
        input.held.insert("jump".into());
        input.axes.insert("move_x".into(), 0.5);
        input.pointers.push(velay_core::Pointer::default());
        input.xr_hands.push(velay_core::XrHand::default());
        input.head = Some(velay_core::HeadPose { position: [0.0, 1.6, 0.0], rotation: [0.0, 0.0, 0.0, 1.0] });
        input
    }

    #[test]
    fn an_unfocused_session_withholds_the_hands_but_keeps_the_head() {
        let mut input = busy();
        withhold(&mut input);
        assert!(input.held.is_empty() && input.axes.is_empty() && input.pointers.is_empty());
        assert!(input.xr_hands.is_empty());
        assert!(input.host.unfocused && !input.host.backgrounded);
        assert!(input.head.is_some());
    }

    #[test]
    fn a_leaving_session_ticks_once_more_backgrounded() {
        let input = leaving(&busy());
        assert!(input.host.backgrounded && input.host.unfocused);
        assert!(input.pointers.is_empty() && input.head.is_some());
    }

    #[test]
    fn a_fist_grips_and_an_open_hand_doesnt() {
        let p =
            |x: f32, y: f32, z: f32| (Pose { position: Vec3::new(x, y, z), orientation: glam::Quat::IDENTITY }, 0.01);
        // Wrist at the origin, the middle knuckle 8 cm ahead, the palm halfway.
        let mut hand = [p(0.0, 0.0, 0.0); 26];
        hand[0] = p(0.0, 0.0, -0.04);
        hand[12] = p(0.0, 0.0, -0.08);
        // Open: fingertips 11 cm past the palm (ratio about 1.4).
        for t in [15, 20, 25] {
            hand[t] = p(0.0, 0.0, -0.15);
        }
        assert_eq!(grab_strength(&hand), 0.0);
        // A fist: fingertips curled back to 3 cm from the palm (ratio about 0.4).
        for t in [15, 20, 25] {
            hand[t] = p(0.0, -0.03, -0.04);
        }
        hand[10] = p(0.0, -0.03, -0.04);
        assert_eq!(grab_strength(&hand), 1.0);
        // Pointing: the same curled fingers with the index out is no grip.
        hand[10] = p(0.0, 0.0, -0.16);
        assert_eq!(grab_strength(&hand), 0.0);
    }
}
