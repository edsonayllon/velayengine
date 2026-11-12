//! Looking around: a free camera for previews of a game being built, turned by touch or mouse.
//!
//! A shipped game keeps its own camera; this is for the person watching an agent build, who
//! wants to see the back of the thing. The host turns it on (the web preview page sets
//! `window.velayLook`), and while it is on, touches and the mouse turn the camera and never
//! reach the game. One finger (or a drag) orbits, two fingers pan and pinch, the wheel zooms.

use glam::{EulerRot, Quat, Vec3};
use std::collections::BTreeMap;
use velay_core::World;
use velay_render::View;

/// Radians turned per pixel dragged (the same feel as the desktop window's free camera).
const TURN: f32 = 0.006;
/// World units panned per pixel dragged, per unit of distance to the target.
const PAN: f32 = 0.0015;

/// An orbit camera around a point, started from the view the game would have shown.
#[derive(Clone, Debug)]
pub struct Look {
    target: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
    /// The view it started from: field of view, clip planes and framing carry over.
    base: View,
}

impl Look {
    /// Starts from the world's own view (`View::for_world`), orbiting what that view looks at:
    /// the point on its line of sight nearest the middle of everything drawable.
    pub fn for_world(world: &World) -> Look {
        let base = View::for_world(world);
        let forward = base.rotation * Vec3::NEG_Z;
        let distance = (View::center_of(world) - base.eye).dot(forward).max(0.5);
        let (yaw, pitch, _) = base.rotation.to_euler(EulerRot::YXZ);
        Look { target: base.eye + forward * distance, yaw, pitch, distance, base }
    }

    /// Turns around the target by a drag of `dx`, `dy` pixels.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * TURN;
        // Short of straight up or down, where yaw would spin the picture.
        self.pitch = (self.pitch - dy * TURN).clamp(-1.55, 1.55);
    }

    /// Slides the target across the screen by `dx`, `dy` pixels: the world follows the fingers.
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let s = self.distance * PAN;
        self.target += self.rotation() * Vec3::new(-dx * s, dy * s, 0.0);
    }

    /// Moves toward the target (`factor` above 1) or away from it (below 1).
    pub fn zoom(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0.0 {
            self.distance = (self.distance / factor).clamp(0.2, 5000.0);
        }
    }

    fn rotation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }

    /// Where the frame is seen from now.
    pub fn view(&self) -> View {
        let rotation = self.rotation();
        View { eye: self.target + rotation * Vec3::new(0.0, 0.0, self.distance), rotation, ..self.base }
    }
}

/// Turns touches into camera moves: one finger orbits; two pan with their midpoint and zoom
/// with the distance between them.
#[derive(Default, Debug)]
pub struct Fingers {
    down: BTreeMap<u64, (f32, f32)>,
}

impl Fingers {
    /// A finger went down or moved to `x`, `y` (pixels). `scale` is pixels per point, so a
    /// drag turns the camera as far on a dense screen as on a plain one.
    pub fn moved(&mut self, look: &mut Look, id: u64, x: f32, y: f32, scale: f32) {
        let scale = scale.max(0.1);
        let before = self.pair();
        let Some(old) = self.down.insert(id, (x, y)) else { return };
        match (before, self.pair()) {
            (Some((mid0, gap0)), Some((mid1, gap1))) => {
                look.pan((mid1.0 - mid0.0) / scale, (mid1.1 - mid0.1) / scale);
                if gap0 > 1.0 {
                    look.zoom(gap1 / gap0);
                }
            }
            _ if self.down.len() == 1 => look.orbit((x - old.0) / scale, (y - old.1) / scale),
            _ => {}
        }
    }

    /// A finger lifted or its touch was cancelled.
    pub fn lifted(&mut self, id: u64) {
        self.down.remove(&id);
    }

    /// Forgets every finger (looking was turned off mid-gesture).
    pub fn clear(&mut self) {
        self.down.clear();
    }

    /// The midpoint of the first two fingers and the distance between them.
    fn pair(&self) -> Option<((f32, f32), f32)> {
        let mut it = self.down.values();
        let (a, b) = (it.next()?, it.next()?);
        Some((((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5), ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look() -> Look {
        Look::for_world(&World::new())
    }

    #[test]
    fn starts_on_the_view_the_game_shows() {
        let w = World::new();
        let (l, v) = (Look::for_world(&w).view(), View::for_world(&w));
        assert!((l.eye - v.eye).length() < 1e-4, "{:?} vs {:?}", l.eye, v.eye);
        assert!(l.rotation.angle_between(v.rotation) < 1e-4);
        assert_eq!(l.fov_y_deg, v.fov_y_deg);
    }

    #[test]
    fn orbiting_keeps_the_distance_and_the_target() {
        let mut l = look();
        let (target, d) = (l.target, l.distance);
        l.orbit(300.0, -80.0);
        let v = l.view();
        assert!(((v.eye - target).length() - d).abs() < 1e-4);
        // Still looking at the target.
        assert!((v.rotation * Vec3::NEG_Z).dot((target - v.eye).normalize()) > 0.9999);
        // Dragging far up or down stops short of the pole.
        l.orbit(0.0, 1e6);
        assert!(l.pitch.abs() <= 1.55);
    }

    #[test]
    fn one_finger_orbits_and_two_pan_and_zoom() {
        let (mut l, mut f) = (look(), Fingers::default());
        let start = l.clone();
        f.moved(&mut l, 1, 100.0, 100.0, 1.0);
        assert_eq!(l.yaw, start.yaw, "a finger going down moves nothing");
        f.moved(&mut l, 1, 150.0, 100.0, 1.0);
        assert!((l.yaw - (start.yaw - 50.0 * TURN)).abs() < 1e-6);
        assert_eq!(l.target, start.target);

        let turned = l.clone();
        f.moved(&mut l, 2, 250.0, 100.0, 1.0);
        // The second finger spreads from 100 px apart to 200: twice as close, no turn.
        f.moved(&mut l, 2, 350.0, 100.0, 1.0);
        assert!((l.distance - turned.distance / 2.0).abs() < 1e-4, "{} vs {}", l.distance, turned.distance);
        assert_eq!(l.yaw, turned.yaw);
        assert!((l.target - turned.target).length() > 0.0, "the midpoint moved, so the target slid");

        f.lifted(2);
        let after = l.clone();
        f.moved(&mut l, 1, 150.0, 130.0, 1.0);
        assert!(l.pitch < after.pitch, "back to one finger: it orbits again");
    }

    #[test]
    fn a_dense_screen_turns_as_far_as_a_plain_one() {
        let (mut a, mut b) = (look(), look());
        let (mut fa, mut fb) = (Fingers::default(), Fingers::default());
        fa.moved(&mut a, 1, 0.0, 0.0, 1.0);
        fa.moved(&mut a, 1, 40.0, 0.0, 1.0);
        fb.moved(&mut b, 1, 0.0, 0.0, 3.0);
        fb.moved(&mut b, 1, 120.0, 0.0, 3.0);
        assert!((a.yaw - b.yaw).abs() < 1e-6);
    }
}
