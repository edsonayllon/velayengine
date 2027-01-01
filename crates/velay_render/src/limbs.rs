//! The soft shade figures throw on what is near them (`Environment::figure_shade`): each bone's part of the body is
//! taken for a capsule, and a point of any surface has as much less light from all round as the capsules near it
//! cover of what it faces. The shader works it out where it lights the surface (`limb_shade` in scene.wgsl), from
//! a table laid after the frame's joints.

use crate::assets::ModelPart;
use glam::{Mat3, Mat4, Vec3};
use velay_core::FigureShade;

/// Figures that throw such shade in one frame: the nearest.
const MOST_FIGURES: usize = 16;
/// Capsules of one of them: the largest.
const MOST_LIMBS: usize = 24;

/// What one bone moves, as the line it lies along and how thick it is about it, in the mesh's own space.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limb {
    pub bone: usize,
    pub ends: [Vec3; 2],
    pub radius: f32,
}

/// The capsules of a skinned model, largest first.
pub(crate) fn of_model(parts: &[ModelPart], bones: usize) -> Vec<Limb> {
    let mut held: Vec<Vec<Vec3>> = vec![Vec::new(); bones];
    for part in parts {
        let m = &part.mesh;
        for (i, j) in m.joints.iter().enumerate() {
            let Some(most) = (0..4).max_by(|a, b| m.weights[i][*a].total_cmp(&m.weights[i][*b])) else { continue };
            let p = Vec3::from_array(m.positions[i]);
            if m.weights[i][most] > 0.0 && p.is_finite() {
                held.get_mut(j[most] as usize).into_iter().for_each(|h| h.push(p));
            }
        }
    }
    let mut limbs: Vec<Limb> = held.iter().enumerate().filter_map(|(bone, h)| around(bone, h)).collect();
    let size = |l: &Limb| l.radius * l.radius * (l.radius + l.ends[0].distance(l.ends[1]));
    limbs.sort_by(|a, b| size(b).total_cmp(&size(a)).then(a.bone.cmp(&b.bone)));
    limbs.truncate(MOST_LIMBS);
    limbs
}

/// The capsule that fits `points` best: along the line they spread furthest on.
fn around(bone: usize, points: &[Vec3]) -> Option<Limb> {
    if points.len() < 3 {
        return None;
    }
    let (lo, hi) = points.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let middle = (lo + hi) * 0.5;
    let spread = points.iter().fold(Mat3::ZERO, |m, p| {
        let d = *p - middle;
        m + Mat3::from_cols(d * d.x, d * d.y, d * d.z)
    });
    // (The way it stretches most, found by going that way again and again.)
    let size = hi - lo;
    let mut along = if size.max_element() == size.y { Vec3::Y } else { size.normalize_or(Vec3::Y) };
    for _ in 0..24 {
        along = (spread * along).normalize_or(along);
    }
    let (mut from, mut to, mut off) = (f32::MAX, f32::MIN, 0.0);
    for p in points {
        let d = *p - middle;
        let t = d.dot(along);
        (from, to) = (from.min(t), to.max(t));
        off += (d - along * t).length();
    }
    let radius = (off / points.len() as f32).min((to - from) * 0.5);
    let ends = [from + radius, to - radius].map(|t| middle + along * t);
    (radius > 1e-4 && radius.is_finite()).then_some(Limb { bone, ends, radius })
}

/// A figure that stands in the world this frame.
pub(crate) struct Figure {
    /// Where its matrices begin in the frame's joints, by which the shader knows it.
    pub joints: usize,
    /// Each limb's ends and radius.
    pub limbs: Vec<([Vec3; 2], f32)>,
}

impl Figure {
    /// One whose bones are at `posed`, as it stands at `place`.
    pub fn new(joints: usize, limbs: &[Limb], posed: &[[f32; 16]], place: Mat4) -> Figure {
        let limbs = limbs
            .iter()
            .filter_map(|l| {
                let m = place * Mat4::from_cols_array(posed.get(l.bone)?);
                let scale = m.determinant().abs().cbrt();
                let ends = l.ends.map(|p| m.transform_point3(p));
                let whole = ends.iter().all(|p| p.is_finite()) && (1e-5..1e5).contains(&(scale * l.radius));
                whole.then_some((ends, l.radius * scale))
            })
            .collect();
        Figure { joints, limbs }
    }

    /// A ball all of it is in.
    fn ball(&self) -> (Vec3, f32) {
        let (lo, hi) = self
            .limbs
            .iter()
            .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), ([a, b], r)| (lo.min(a.min(*b) - *r), hi.max(a.max(*b) + *r)));
        ((lo + hi) * 0.5, lo.distance(hi) * 0.5)
    }
}

/// Lays the table of `figures` after `joints`, those nearest `eye` first: where it is, 0 where there is none.
///
/// The first matrix: how many figures, how strong, how far it reaches. Then one for each figure: the ball it is in,
/// the first matrix of its limbs, how many limbs, and its place in the joints. Then the limbs, two to a matrix.
pub(crate) fn lay(joints: &mut Vec<[f32; 16]>, figures: &mut Vec<Figure>, shade: &FigureShade, eye: Vec3) -> usize {
    let tidy = |v: f32, most: f32| if v.is_finite() { v.clamp(0.0, most) } else { 0.0 };
    let (strength, reach) = (tidy(shade.strength, 1.0), tidy(shade.reach, 100.0));
    figures.retain(|f| !f.limbs.is_empty());
    if figures.is_empty() || strength <= 0.0 || reach <= 0.0 {
        return 0;
    }
    let mut near: Vec<(f32, &Figure, (Vec3, f32))> = figures
        .iter()
        .map(|f| {
            let ball = f.ball();
            (ball.0.distance(eye) - ball.1, f, ball)
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.joints.cmp(&b.1.joints)));
    near.truncate(MOST_FIGURES);
    let table = joints.len();
    let mut head = [0.0; 16];
    head[..3].copy_from_slice(&[near.len() as f32, strength, reach]);
    joints.push(head);
    let mut first = near.len() + 1;
    for (_, f, (c, r)) in &near {
        let mut row = [0.0; 16];
        row[..7].copy_from_slice(&[c.x, c.y, c.z, *r, first as f32, f.limbs.len() as f32, f.joints as f32]);
        joints.push(row);
        first += f.limbs.len().div_ceil(2);
    }
    for (_, f, _) in &near {
        for two in f.limbs.chunks(2) {
            let mut row = [0.0; 16];
            for (k, ([a, b], r)) in two.iter().enumerate() {
                row[k * 8..][..8].copy_from_slice(&[a.x, a.y, a.z, *r, b.x, b.y, b.z, 0.0]);
            }
            joints.push(row);
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limb_lies_along_what_its_bone_holds() {
        let way = Vec3::new(1.0, 2.0, -0.5).normalize();
        let (x, y) = way.any_orthonormal_pair();
        let points: Vec<Vec3> = (0..200)
            .map(|i| {
                let (t, a) = (i as f32 / 199.0 - 0.5, i as f32 * 2.4);
                Vec3::new(3.0, 1.0, 0.0) + way * t + (x * a.cos() + y * a.sin()) * 0.1
            })
            .collect();
        let l = around(0, &points).unwrap();
        assert!((l.radius - 0.1).abs() < 0.01, "{l:?}");
        let axis = (l.ends[1] - l.ends[0]).normalize();
        assert!(axis.dot(way).abs() > 0.999, "{l:?}");
        assert!((l.ends[0].distance(l.ends[1]) - 0.8).abs() < 0.03, "{l:?}");
        assert!(around(0, &points[..2]).is_none() && around(0, &[Vec3::ONE; 9]).is_none());
    }

    #[test]
    fn the_nearest_figures_are_laid_and_no_number_breaks_it() {
        let limb = Limb { bone: 0, ends: [Vec3::ZERO, Vec3::Y], radius: 0.2 };
        let at = |x: f32| {
            Figure::new(
                x as usize + 1,
                &[limb; 3],
                &[Mat4::IDENTITY.to_cols_array()],
                Mat4::from_translation(Vec3::X * x),
            )
        };
        let mut joints = vec![[0.0; 16]; 5];
        let mut figures: Vec<Figure> = (0..40).rev().map(|i| at(i as f32)).collect();
        figures.push(Figure::new(99, &[limb], &[[f32::NAN; 16]], Mat4::IDENTITY));
        assert_eq!(lay(&mut joints, &mut figures, &FigureShade::default(), Vec3::ZERO), 5);
        assert_eq!(joints.len(), 5 + 1 + MOST_FIGURES * 3);
        assert_eq!((joints[5][0], joints[6][6], joints[7][6]), (16.0, 1.0, 2.0));
        let none = FigureShade { strength: f32::NAN, ..Default::default() };
        assert_eq!(lay(&mut joints, &mut figures, &none, Vec3::ZERO), 0);
    }
}
