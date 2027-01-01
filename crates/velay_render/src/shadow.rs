//! Cascaded shadow maps for the sun: split the view frustum by distance, fit each slice with a
//! sphere (so its size doesn't change as the camera turns) and snap it to whole shadow texels
//! (so edges don't shimmer as the camera moves).

use crate::View;
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};

pub(crate) const CASCADES: usize = 4;
pub(crate) const SHADOW_SIZE: u32 = 2048;
/// Shadows never reach farther than this (meters); beyond it the sun lights everything.
const MAX_SHADOW_DISTANCE: f32 = 250.0;
/// Blend between logarithmic (1) and uniform (0) split spacing.
const SPLIT_LAMBDA: f32 = 0.8;
/// The grid the farther cascades stand on, as a share of their radius (see `fit_cover`).
const FAR_STEP: f32 = 0.125;

/// One cascade: its light-space matrix and the data culling needs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Cascade {
    pub view_proj: Mat4,
    /// View depth where this cascade ends.
    pub split: f32,
    /// World-space size of one shadow texel.
    pub texel: f32,
    /// Light-space center (x, y), half-size and the far depth, for caster culling.
    pub center: Vec3,
    pub radius: f32,
}

/// The cascades for one frame plus the light rotation they share.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Cascades {
    pub light_rot: Mat3,
    pub list: [Cascade; CASCADES],
    pub count: usize,
}

impl Cascades {
    /// Whether a caster sphere (world center, radius) can throw a shadow into cascade `i`.
    /// Casters between the light and the cascade count, so there's no near test.
    #[inline]
    pub fn casts_into(&self, i: usize, center: Vec3, r: f32) -> bool {
        let c = &self.list[i];
        let p = self.light_rot * center;
        let reach = c.radius + r;
        (p.x - c.center.x).abs() <= reach && (p.y - c.center.y).abs() <= reach && -p.z - r <= c.center.z + c.radius
    }
}

/// The volume cascades must cover: a frustum around `rotation`'s axis at `eye`, padded sideways.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cover {
    pub eye: Vec3,
    pub rotation: Quat,
    pub near: f32,
    pub far: f32,
    /// The largest tangents off the axis, each way.
    pub tan_x: f32,
    pub tan_y: f32,
    /// Half the view's width and height at every depth, for an orthographic view (whose
    /// tangents are zero); zero for a perspective one.
    pub half: [f32; 2],
    /// Extra radius, for eyes either side of `eye`.
    pub pad: f32,
}

impl Cover {
    /// One view. A lens shift pushes one edge further off the axis, so the tangents include it.
    pub fn of(view: &View, aspect: f32) -> Cover {
        if view.is_ortho() {
            let (height, shift) = velay_core::ortho_lens(view.ortho_height, view.shift, view.frame, aspect);
            return Cover {
                eye: view.eye,
                rotation: view.rotation,
                near: view.near,
                far: view.far,
                tan_x: 0.0,
                tan_y: 0.0,
                half: [height * 0.5 * aspect * (1.0 + shift[0].abs()), height * 0.5 * (1.0 + shift[1].abs())],
                pad: 0.0,
            };
        }
        let tan_y = (view.fov_y_deg.to_radians() * 0.5).tan();
        Cover {
            eye: view.eye,
            rotation: view.rotation,
            near: view.near,
            far: view.far,
            tan_x: tan_y * aspect * (1.0 + view.shift[0].abs()),
            tan_y: tan_y * (1.0 + view.shift[1].abs()),
            half: [0.0; 2],
            pad: 0.0,
        }
    }

    /// Both eyes, seen from the point between them. `None` if the eyes aren't parallel: the
    /// shader picks a cascade by depth along each eye's own axis, which only agrees with one
    /// shared fit when the axes match.
    pub fn both(a: &View, b: &View, aspect: f32) -> Option<Cover> {
        if a.rotation.dot(b.rotation).abs() < 0.99995 {
            return None; // more than about 1 degree of cant
        }
        let (ca, cb) = (Cover::of(a, aspect), Cover::of(b, aspect));
        Some(Cover {
            eye: (a.eye + b.eye) * 0.5,
            rotation: a.rotation,
            near: ca.near.min(cb.near),
            far: ca.far.max(cb.far),
            tan_x: ca.tan_x.max(cb.tan_x),
            tan_y: ca.tan_y.max(cb.tan_y),
            half: [ca.half[0].max(cb.half[0]), ca.half[1].max(cb.half[1])],
            pad: (a.eye - b.eye).length() * 0.5,
        })
    }
}

/// Fits cascades to `view` for a sun shining along `dir`, with the scene (casters and
/// receivers) inside `lo..hi`.
pub(crate) fn fit(view: &View, aspect: f32, dir: Vec3, lo: Vec3, hi: Vec3) -> Cascades {
    fit_cover(&Cover::of(view, aspect), dir, lo, hi)
}

/// Fits cascades to `view`'s [`Cover`].
pub(crate) fn fit_cover(view: &Cover, dir: Vec3, lo: Vec3, hi: Vec3) -> Cascades {
    let fwd = view.rotation * Vec3::NEG_Z;
    // Shadows only need to reach the farthest thing in the scene; quantized so a moving object
    // doesn't resize (and so re-snap) every cascade.
    let mut farthest: f32 = 0.0;
    for i in 0..8 {
        let c = Vec3::new(
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        );
        farthest = farthest.max((c - view.eye).dot(fwd));
    }
    let near = view.near.max(0.01);
    let far = farthest.min(view.far).min(MAX_SHADOW_DISTANCE).max(near * 4.0 + 1.0);
    let far = 2f32.powf((far.log2() * 4.0).ceil() / 4.0);
    // The nearest scene point sets where the log spacing starts, so a camera floating above a
    // small scene doesn't spend its sharpest cascade on empty air.
    let gap = (view.eye.clamp(lo, hi) - view.eye).length();
    let split_near = near.max(gap.min(far * 0.25)).max(0.5);

    // How far the view's corner is off its axis at depth `d`, squared.
    let off2 = |d: f32| {
        let (x, y) = (view.tan_x * d + view.half[0], view.tan_y * d + view.half[1]);
        x * x + y * y
    };

    let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let light_view = glam::camera::rh::view::look_at_mat4(Vec3::ZERO, dir, up);
    let light_rot = Mat3::from_mat4(light_view);
    // The scene's depth extent along the light, so every caster lands inside the depth range.
    let mut zmin = f32::INFINITY;
    let mut zmax = f32::NEG_INFINITY;
    for i in 0..8 {
        let c = Vec3::new(
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        );
        let d = -(light_rot * c).z;
        zmin = zmin.min(d);
        zmax = zmax.max(d);
    }

    let mut out = Cascades { light_rot, count: CASCADES, ..Default::default() };
    let mut start = near;
    for (i, slot) in out.list.iter_mut().enumerate().take(CASCADES) {
        let t = (i + 1) as f32 / CASCADES as f32;
        let log = split_near * (far / split_near).powf(t);
        let uni = split_near + (far - split_near) * t;
        let end = if i + 1 == CASCADES { far } else { SPLIT_LAMBDA * log + (1.0 - SPLIT_LAMBDA) * uni };
        // Bounding sphere of the frustum slice [start, end]: centered on the view axis, so its
        // radius depends only on the slice, never on where the camera looks.
        let mid = (start + end) * 0.5;
        let r_at = |d: f32| ((d - mid) * (d - mid) + off2(d)).sqrt();
        let radius = r_at(start).max(r_at(end)) + view.pad;
        let radius = (radius * 16.0).ceil() / 16.0;
        let center_ws = view.eye + fwd * mid;
        let c = light_rot * center_ws;
        // The nearest cascade follows the view to the texel. The farther ones stand on a grid an
        // eighth of their size (widened by one step to keep covering their slice), so a view
        // that turns or moves leaves them where they are for most frames, and a map that holds
        // still isn't drawn again (`Renderer::shadow_drawn`): four maps a frame became about one
        // while the view turns. They are an eighth coarser, where the shadows are far off.
        let (radius, step) = if i == 0 {
            (radius, radius * 2.0 / SHADOW_SIZE as f32)
        } else {
            let wide = radius * (1.0 + FAR_STEP);
            let texel = wide * 2.0 / SHADOW_SIZE as f32;
            (wide, ((radius * FAR_STEP) / texel).round().max(1.0) * texel)
        };
        let texel = radius * 2.0 / SHADOW_SIZE as f32;
        let cx = (c.x / step).floor() * step;
        let cy = (c.y / step).floor() * step;
        let cd = if i == 0 { -c.z } else { (-c.z / step).floor() * step };
        // Depth: from the nearest caster in the scene to the far side of this slice.
        let d_near = zmin.min(cd - radius) - 1.0;
        let d_far = (cd + radius).min(zmax).max(d_near + 1.0) + 1.0;
        let proj = glam::camera::rh::proj::directx::orthographic(
            cx - radius,
            cx + radius,
            cy - radius,
            cy + radius,
            d_near,
            d_far,
        );
        *slot = Cascade { view_proj: proj * light_view, split: end, texel, center: Vec3::new(cx, cy, cd), radius };
        start = end;
    }
    out
}

/// Shadow maps for point and spot lights in one frame: six for a point light, one for a spot.
pub(crate) const LAMP_FACES: usize = 24;
/// Those and the two the weather looks straight down with ([`overhead`]). Matches `LAMP_LAYERS` in
/// scene.wgsl.
pub(crate) const LAMP_LAYERS: usize = LAMP_FACES + 2;
pub(crate) const LAMP_SIZE: u32 = 512;

/// One shadow map of a point or spot light: where it looks from, and what it can see.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LampFace {
    pub view_proj: Mat4,
    planes: [Vec4; 6],
    pos: Vec3,
    range: f32,
    /// The light's entity (`ids::entity_bits`): its own mesh doesn't block it.
    owner: u32,
}

/// Whether, and how, an instance stands in a lamp's light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LampCaster {
    No,
    Yes,
    /// It glows or is unlit: a lamp inside it shines through (a globe, a flame, a shade lit up).
    Glows,
}

impl LampFace {
    /// Whether an instance (bounding sphere `c`, `r`; entity `owner`) shades what this map sees.
    pub fn sees(&self, caster: LampCaster, c: Vec3, r: f32, owner: u32) -> bool {
        if caster == LampCaster::No || owner == self.owner {
            return false;
        }
        let d = self.pos.distance(c);
        if d > self.range + r || (caster == LampCaster::Glows && d < r) {
            return false;
        }
        sphere_in_frustum(&self.planes, c, r)
    }
}

/// The shadow maps of a lamp at `pos`: six around a point light (`spot` None: +X -X +Y -Y +Z -Z,
/// each a little wider than its quarter turn so the filter never reads past an edge), or one
/// down a spot's cone (its direction and half-angle in radians). Also the width of a texel a
/// metre away.
pub(crate) fn lamp_faces(pos: Vec3, range: f32, spot: Option<(Vec3, f32)>, owner: u32) -> (Vec<LampFace>, f32) {
    let near = (range * 0.005).clamp(0.01, 0.05);
    let (dirs, tan) = match spot {
        // Past 80 degrees one map can't hold the cone; what lies beyond it goes unshadowed.
        Some((dir, half)) => (vec![dir], half.clamp(0.02, 1.4).tan() * 1.02),
        None => (vec![Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z], 1.02),
    };
    let proj = glam::camera::rh::proj::directx::perspective(2.0 * tan.atan(), 1.0, near, range.max(near * 2.0));
    let faces = dirs
        .into_iter()
        .map(|dir| {
            let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
            let view_proj = proj * glam::camera::rh::view::look_at_mat4(pos, pos + dir, up);
            LampFace { view_proj, planes: frustum_planes(view_proj), pos, range, owner }
        })
        .collect();
    (faces, 2.0 * tan / LAMP_SIZE as f32)
}

/// The map that looks straight down on what is round `eye`, for what the sky lets fall: `half` metres to
/// each side and as far up and down. It steps along with the eye a good many texels at a time, so it is
/// seldom drawn again.
pub(crate) fn overhead(eye: Vec3, half: f32) -> LampFace {
    let step = half / 8.0;
    let at = (eye / step).round() * step;
    let top = at + Vec3::Y * half;
    let view_proj = glam::camera::rh::proj::directx::orthographic(-half, half, -half, half, 0.0, half * 2.0)
        * glam::camera::rh::view::look_at_mat4(top, at, Vec3::NEG_Z);
    // (No entity has this id: everything in it gives shelter.)
    LampFace { view_proj, planes: frustum_planes(view_proj), pos: top, range: half * 4.0, owner: u32::MAX }
}

/// Frustum planes (inward-facing, normalized) from a view-projection with 0..1 depth.
pub(crate) fn frustum_planes(vp: Mat4) -> [Vec4; 6] {
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);
    let mut p = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
    for q in &mut p {
        *q /= q.truncate().length();
    }
    p
}

#[inline]
pub(crate) fn sphere_in_frustum(planes: &[Vec4; 6], c: Vec3, r: f32) -> bool {
    planes.iter().all(|p| p.truncate().dot(c) + p.w >= -r)
}

#[cfg(test)]
mod steady_tests {
    use super::*;

    /// A camera circling a statue, as the player turns the block: the farther cascades keep
    /// their place for most frames (so their maps aren't drawn again), and every slice of the
    /// view stays inside its cascade throughout.
    #[test]
    fn far_cascades_hold_still_while_the_view_turns() {
        let sun = Vec3::new(-0.4, -0.8, -0.3).normalize();
        let (lo, hi) = (Vec3::new(-60.0, -2.0, -60.0), Vec3::new(60.0, 12.0, 60.0));
        let mut last: Option<Cascades> = None;
        let mut redrawn = [0usize; CASCADES];
        let frames = 240;
        for f in 0..frames {
            // 45 degrees a second at 120 frames a second, 24 m out and 6.5 m up.
            let a = (f as f32 * 45.0 / 120.0).to_radians();
            let eye = Vec3::new(24.0 * a.sin(), 6.5, 24.0 * a.cos());
            let v = View::look_at(eye, Vec3::new(0.0, 1.0, 0.0), 21.0);
            let c = fit(&v, 0.46, sun, lo, hi);
            if let Some(p) = &last {
                for (i, n) in redrawn.iter_mut().enumerate().take(c.count) {
                    if p.list[i].view_proj != c.list[i].view_proj {
                        *n += 1;
                    }
                }
            }
            // Every corner of every slice lies inside its cascade.
            let (ty, tx) = ((21.0f32.to_radians() * 0.5).tan(), (21.0f32.to_radians() * 0.5).tan() * 0.46);
            let mut start = v.near;
            for cascade in &c.list[..c.count] {
                for depth in [start, cascade.split] {
                    for (x, y) in [(-tx, ty), (tx, ty), (-tx, -ty), (tx, -ty)] {
                        let p = c.light_rot * (v.eye + v.rotation * Vec3::new(x * depth, y * depth, -depth));
                        let reach = cascade.radius + cascade.texel;
                        assert!((p.x - cascade.center.x).abs() <= reach && (p.y - cascade.center.y).abs() <= reach);
                    }
                }
                start = cascade.split;
            }
            last = Some(c);
        }
        assert_eq!(redrawn[0], frames - 1, "the nearest follows the view");
        for (i, n) in redrawn.iter().enumerate().skip(1) {
            assert!(*n < (frames - 1) / 4, "cascade {i} moved in {n} of {} frames", frames - 1);
        }
    }
}

#[cfg(test)]
mod stereo_tests {
    use super::*;

    const LEFT: [f32; 4] = [-1.3, 0.9, 1.0, -1.2];
    const RIGHT: [f32; 4] = [-0.9, 1.3, 1.0, -1.2];
    const SCENE: (Vec3, Vec3) = (Vec3::new(-30.0, 0.0, -60.0), Vec3::new(30.0, 6.0, 2.0));

    fn sun() -> Vec3 {
        Vec3::new(-0.4, -0.8, -0.3).normalize()
    }

    fn eye(x: f32, t: [f32; 4]) -> View {
        View::from_tangents(Vec3::new(x, 1.7, 0.0), Quat::IDENTITY, t, 0.05, 200.0)
    }

    /// Every corner of `v`'s frustum, in every slice, lands inside that slice's cascade.
    fn assert_covered(c: &Cascades, v: &View, [l, r, u, d]: [f32; 4]) {
        let mut start = v.near;
        for cascade in &c.list[..c.count] {
            for depth in [start, cascade.split] {
                for (x, y) in [(l, u), (r, u), (l, d), (r, d)] {
                    let p = c.light_rot * (v.eye + Vec3::new(x * depth, y * depth, -depth));
                    let reach = cascade.radius + cascade.texel;
                    assert!(
                        (p.x - cascade.center.x).abs() <= reach && (p.y - cascade.center.y).abs() <= reach,
                        "corner ({x}, {y}) at depth {depth} is outside the cascade ending at {}",
                        cascade.split
                    );
                }
            }
            start = cascade.split;
        }
    }

    /// An orthographic view is a box, as wide at its near plane as at its far one: every
    /// corner of every slice lands inside that slice's cascade.
    #[test]
    fn an_orthographic_view_is_fully_inside_its_cascades() {
        let mut v = View::look_at(Vec3::new(0.0, 20.0, 30.0), Vec3::new(0.0, 0.0, -10.0), 50.0);
        v.ortho_height = 24.0;
        v.far = 200.0;
        let aspect = 16.0 / 9.0;
        let c = fit(&v, aspect, sun(), SCENE.0, SCENE.1);
        let (hw, hh) = (12.0 * aspect, 12.0);
        let mut start = v.near;
        for cascade in &c.list[..c.count] {
            for depth in [start, cascade.split] {
                for (x, y) in [(-hw, hh), (hw, hh), (-hw, -hh), (hw, -hh)] {
                    let p = c.light_rot * (v.eye + v.rotation * Vec3::new(x, y, -depth));
                    let reach = cascade.radius + cascade.texel;
                    assert!(
                        (p.x - cascade.center.x).abs() <= reach && (p.y - cascade.center.y).abs() <= reach,
                        "corner ({x}, {y}) at depth {depth} is outside the cascade ending at {}",
                        cascade.split
                    );
                }
            }
            start = cascade.split;
        }
    }

    #[test]
    fn an_asymmetric_eye_is_fully_inside_its_cascades() {
        let v = eye(0.0, LEFT);
        assert_covered(&fit(&v, 1.0, sun(), SCENE.0, SCENE.1), &v, LEFT);
    }

    #[test]
    fn one_shared_fit_covers_both_eyes() {
        let (a, b) = (eye(-0.032, LEFT), eye(0.032, RIGHT));
        let cover = Cover::both(&a, &b, 1.0).expect("parallel eyes share");
        let c = fit_cover(&cover, sun(), SCENE.0, SCENE.1);
        assert_covered(&c, &a, LEFT);
        assert_covered(&c, &b, RIGHT);
    }

    #[test]
    fn canted_eyes_do_not_share() {
        let a = eye(-0.032, LEFT);
        let mut b = eye(0.032, RIGHT);
        b.rotation = Quat::from_rotation_y(5f32.to_radians());
        assert!(Cover::both(&a, &b, 1.0).is_none());
    }
}
