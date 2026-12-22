//! The humanoid's head: a sculpted skull and face, eyes, the painted skin of the face, and the
//! face's blend shapes.
//!
//! Everything is laid out around the cranium centre `C` in a head frame whose unit is the meter
//! of a 1.78 m reference figure (scaled by `Rig::head_scale`): head top at C+0.1, the eye line
//! at C-0.03 (the classical half-way eyes), the nose base a quarter-head lower at C-0.08, the
//! mouth a third of the way from nose to chin at C-0.1, the chin at C-0.147. +X is the face's
//! right (features are modelled on +X and mirrored), -Z is forward.
//!
//! The face is meshed on a finer grid than the body (`HEAD_VOXEL_FRACTION`), UV-mapped by a
//! cylinder around the head's vertical axis, and painted by ray-marching that same cylinder
//! onto the sculpt: every texel knows the 3D point it lands on, so cheeks, lids, lips, brows and
//! the beard shadow are painted where the forms are, and crevices darken by the field's own
//! ambient occlusion.

use crate::humanoid::{Rig, cap, ell, mirror_x, sph, sub, uni};
use crate::noise::fbm3;
use crate::sdf::{Compiled, Node};
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;
use velay_core::mesh::MeshData;

/// The head is meshed with voxels this fraction of the body's.
pub const HEAD_VOXEL_FRACTION: f32 = 0.42;
/// Eyeball radius in head units.
pub const EYE_R: f32 = 0.0118;
/// Eye centre (right eye; the left mirrors X) in head units, relative to `C`.
pub const EYE: Vec3 = Vec3::new(0.0315, -0.0295, -0.0705);
/// The neck cut between the finely meshed head and the body, below `C`.
pub const CUT: f32 = -0.165;
/// Top of the face texture's span above `C`.
const TOP: f32 = 0.115;
/// The mouth line's height.
const MOUTH_Y: f32 = -0.1003;
/// The bottom of the chin, before the lower face's scaling.
const CHIN_Y: f32 = -0.147;
/// The lowest the chin's bottom may reach, a little above `CUT`.
const CHIN_FLOOR: f32 = -0.158;
/// How far out (on the sculpt) the outline's stretch reaches; the ears beyond only shift.
const OUTER_X: f32 = 0.082;

/// The face's bone structure and features, each a signed amount from -1 to 1 where 0 is the
/// sculpt for the figure's sex and age. Set by hand (`forge.humanoid` `face`) or fitted to a
/// portrait's landmarks (`fit_shape`). Each field's doc says what ±1 does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct FaceShape {
    /// Eyes to mouth: ±12% (a long or short midface).
    pub face_length: f32,
    /// Mouth to the bottom of the chin: ±25%.
    pub chin: f32,
    /// The face's outline across the cheekbones: about ±20% of its width.
    pub cheekbones: f32,
    /// Gaunt (-1) to full (+1): the outline level with the bottom of the nose, about ±20%.
    pub cheeks: f32,
    /// The outline at the angles of the jaw: about ±25%.
    pub jaw: f32,
    /// Nose width across the nostril wings: ±20%.
    pub nose_width: f32,
    /// Eye line to the bottom of the nose: ±15%.
    pub nose_length: f32,
    /// Corner to corner: ±15%.
    pub mouth_width: f32,
    /// Thin (-1) to full (+1) lips: ±35% thickness.
    pub lips: f32,
    /// The lids' opening: ±12% wide, ±25% tall.
    pub eyes: f32,
}

impl FaceShape {
    /// Field names, in the order the fit visits them.
    pub const NAMES: [&'static str; 10] = [
        "face_length",
        "chin",
        "nose_length",
        "nose_width",
        "mouth_width",
        "lips",
        "eyes",
        "cheekbones",
        "cheeks",
        "jaw",
    ];
    /// A field by name.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut f32> {
        Some(match name {
            "face_length" => &mut self.face_length,
            "chin" => &mut self.chin,
            "cheekbones" => &mut self.cheekbones,
            "cheeks" => &mut self.cheeks,
            "jaw" => &mut self.jaw,
            "nose_width" => &mut self.nose_width,
            "nose_length" => &mut self.nose_length,
            "mouth_width" => &mut self.mouth_width,
            "lips" => &mut self.lips,
            "eyes" => &mut self.eyes,
            _ => return None,
        })
    }
    /// Every field clamped to -1..1 (NaN to 0).
    pub fn clamped(mut self) -> FaceShape {
        for n in Self::NAMES {
            let v = self.get_mut(n).unwrap();
            *v = if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        }
        self
    }
    // The multipliers the sculpt uses. At 0 each is exactly 1, so a default shape leaves the
    // sculpt bit for bit as it was.
    fn face_len_k(&self) -> f32 {
        1.0 + 0.12 * self.face_length
    }
    fn chin_k(&self) -> f32 {
        1.0 + 0.25 * self.chin
    }
    /// How much the outer face (outside the eyes, nose and mouth) is stretched across, at the
    /// cheekbones, the cheeks and the jaw.
    fn outline_k(&self) -> [f32; 3] {
        [self.cheekbones, self.cheeks, self.jaw].map(|v| 1.0 + 0.6 * v)
    }
    fn nose_w(&self) -> f32 {
        1.0 + 0.2 * self.nose_width
    }
    fn nose_l(&self) -> f32 {
        1.0 + 0.15 * self.nose_length
    }
    fn mouth_w(&self) -> f32 {
        1.0 + 0.15 * self.mouth_width
    }
    fn lip_k(&self) -> f32 {
        1.0 + 0.35 * self.lips
    }
    fn eye_w(&self) -> f32 {
        1.0 + 0.12 * self.eyes
    }
    fn eye_h(&self) -> f32 {
        1.0 + 0.25 * self.eyes
    }
}

/// Head-space helpers: the cranium centre, scale and the body's sex/age blend.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub c: Vec3,
    pub hs: f32,
    pub fem: f32,
    /// 0 at 30 years, 1 at 80.
    pub old: f32,
    /// Vertical scale of the face below the eyes (a woman's lower face is shorter).
    pub lower: f32,
    /// The face's bone structure and features.
    pub shape: FaceShape,
}

impl Head {
    pub fn new(r: &Rig) -> Head {
        Head {
            c: r.head_center,
            hs: r.head_scale,
            fem: r.fem,
            old: ((r.age - 30.0) / 50.0).clamp(0.0, 1.0),
            lower: 1.0 - 0.1 * r.fem,
            shape: r.face,
        }
    }
    /// A head-unit landmark height after the lower face's scaling (identity above the eyes):
    /// eyes to mouth by `lower` and `face_length`, mouth to chin by `chin` on top of that.
    pub fn fy(&self, y: f32) -> f32 {
        if y < -0.03 {
            let l = self.lower * self.shape.face_len_k();
            // The chin's bottom (-0.147) stays clear of the neck cut where the head mesh ends.
            let room = (CHIN_FLOOR + 0.03 - (CHIN_Y + 0.03) * l) / ((CHIN_Y - MOUTH_Y) * l);
            let c = self.shape.chin_k().min(1.0 + room);
            -0.03 + (y + 0.03) * l + (y - MOUTH_Y).min(0.0) * l * (c - 1.0)
        } else {
            y
        }
    }
    /// How far the shape moves a landmark height compared with the plain sculpt (0 when the
    /// shape is default), for thresholds written against unshaped heights.
    pub fn dy(&self, y: f32) -> f32 {
        self.fy(y) - Head { shape: FaceShape::default(), ..*self }.fy(y)
    }
    /// The nose's overall size for sex and age.
    fn nose_k(&self) -> f32 {
        (1.0 - 0.2 * self.fem) * (1.0 + 0.08 * self.old)
    }
    /// A nose landmark height after `nose_length` (scaled from the top of the bridge).
    fn ny(&self, y: f32) -> f32 {
        y + (y + 0.028) * (self.shape.nose_l() - 1.0)
    }
    /// This head before the outline's stretch (`cheekbones`, `cheeks` and `jaw` at 0). Hair and
    /// beards are grown on it and then stretched with the head (`outlined`), so they keep lying
    /// on it.
    pub fn sculpt(&self) -> Head {
        Head { shape: FaceShape { cheekbones: 0.0, cheeks: 0.0, jaw: 0.0, ..self.shape }, ..*self }
    }
    /// Whether `cheekbones`, `cheeks` or `jaw` reshape the outline.
    pub fn warps(&self) -> bool {
        self.shape.cheekbones != 0.0 || self.shape.cheeks != 0.0 || self.shape.jaw != 0.0
    }
    /// The outline's stretch at head-local height `y`: the cheekbone, cheek and jaw values at
    /// their heights, eased between, fading out toward the temples and the neck cut.
    fn outline_s(&self, y: f32) -> f32 {
        let [b, c, j] = self.shape.outline_k();
        let (yb, yc, yj) = (self.fy(SculptMarks::CHEEKBONE_Y), self.fy(self.ny(-0.0805)), self.fy(SculptMarks::JAW_Y));
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        if y >= yb {
            lerp(1.0, b, smooth(-0.012, yb, y))
        } else if y >= yc {
            lerp(b, c, smooth(yb, yc, y))
        } else if y >= yj {
            lerp(c, j, smooth(yc, yj, y))
        } else {
            lerp(j, 1.0, smooth(self.fy(-0.14), CUT, y))
        }
    }
    /// The inner face the outline's stretch leaves alone (eyes, nose, mouth): its half-width
    /// at height `y`.
    fn inner_x(&self, y: f32) -> f32 {
        0.044 + (0.026 - 0.044) * smooth(self.fy(SculptMarks::CHEEKBONE_Y), self.fy(-0.098), y)
    }
    /// A head-local point on the shaped head to where it was on the sculpt before `cheekbones`,
    /// `cheeks` and `jaw` stretched the outer face across: inside `inner_x` nothing moves, out
    /// to `OUTER_X` (on the sculpt) the face stretches, beyond it (the ears) it only shifts.
    pub fn to_sculpt(&self, q: Vec3) -> Vec3 {
        if !self.warps() {
            return q;
        }
        let s = self.outline_s(q.y);
        let x0 = self.inner_x(q.y);
        let a = q.x.abs();
        let r = if a <= x0 {
            a
        } else if a <= x0 + (OUTER_X - x0) * s {
            x0 + (a - x0) / s
        } else {
            a + (OUTER_X - x0) * (1.0 - s)
        };
        Vec3::new(r.copysign(q.x), q.y, q.z)
    }
    /// A head-unit landmark to model space.
    pub fn p(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.c + Vec3::new(x, self.fy(y), z) * self.hs
    }
    pub fn pv(&self, v: Vec3) -> Vec3 {
        self.p(v.x, v.y, v.z)
    }
    pub fn k(&self, x: f32) -> f32 {
        x * self.hs
    }
    pub fn e(&self, x: f32, y: f32, z: f32) -> Vec3 {
        Vec3::new(x, y, z) * self.hs
    }
    /// A model-space point in head units.
    pub fn local(&self, p: Vec3) -> Vec3 {
        (p - self.c) / self.hs
    }
    /// The eye centres in model space (left, right).
    pub fn eyes(&self) -> [Vec3; 2] {
        [self.pv(EYE * Vec3::new(-1.0, 1.0, 1.0)), self.pv(EYE)]
    }
    fn lip_fullness(&self) -> f32 {
        (1.0 + 0.22 * self.fem) * (1.0 - 0.25 * self.old) * self.shape.lip_k()
    }
    /// The lid opening: centre offset from the eye centre, half-width, half-height, and the
    /// canthal tilt (outer corner up) in degrees.
    fn opening(&self) -> (Vec3, f32, f32, f32) {
        let eo = 1.0 + 0.05 * self.fem - 0.12 * self.old;
        (
            Vec3::new(0.0005, -0.0008, -0.0125),
            0.0148 * (1.0 + 0.03 * self.fem) * self.shape.eye_w(),
            0.0039 * eo * self.shape.eye_h(),
            5.0 + 2.0 * self.fem,
        )
    }
}

/// The lips as one solid, for painting (and the morphs' lip region).
fn lips(h: &Head) -> Node {
    let lf = h.lip_fullness();
    let lw = (1.0 + 0.07 * h.fem) * h.shape.mouth_w();
    // Set back from the muzzle so the mouth sits in the face rather than on it. Fuller lips
    // (`lips`) are set back further by their growth, so they fill out rather than push forward.
    let back = 0.0042 * (h.shape.lip_k() - 1.0).max(0.0);
    let lp = |x: f32, y: f32, z: f32| h.p(x, y, z + 0.0044 - 0.0016 * h.fem + back);
    uni(
        h.k(0.0025),
        vec![
            // Upper lip: a bow from the centre to the corners, a tubercle in the middle.
            mirror_x(uni(
                h.k(0.002),
                vec![
                    cap(
                        lp(0.0, -0.0962, -0.1046),
                        lp(0.0115 * lw, -0.0968, -0.1022),
                        h.k(0.0040 * lf),
                        h.k(0.0037 * lf),
                    ),
                    cap(
                        lp(0.0115 * lw, -0.0968, -0.1022),
                        lp(0.0228 * lw, -0.0998, -0.0935),
                        h.k(0.0037 * lf),
                        h.k(0.0018),
                    ),
                ],
            )),
            ell(lp(0.0, -0.0975, -0.1048), h.e(0.006, 0.0034, 0.0036 * lf), [0.0; 3]),
            // Lower lip: fuller, catching the light.
            ell(lp(0.0, -0.1047, -0.1008), h.e(0.0158 * lw, 0.0058 * lf, 0.0062 * lf), [0.0; 3]),
            mirror_x(cap(
                lp(0.009, -0.1043, -0.1003),
                lp(0.0222 * lw, -0.1008, -0.0932),
                h.k(0.0046 * lf),
                h.k(0.0018),
            )),
        ],
    )
}

/// The sculpted head (skin only; eyes and hair are separate meshes).
pub fn head_node(h: &Head) -> Node {
    let f = h.fem;
    let o = h.old;
    let p = |x: f32, y: f32, z: f32| h.p(x, y, z);
    let k = |x: f32| h.k(x);
    let e = |x: f32, y: f32, z: f32| h.e(x, y, z);
    // Ears: a disc with the bowl of the concha carved out of its outer face, and the lobe.
    let ear = sub(
        k(0.002),
        vec![
            uni(
                k(0.004),
                vec![
                    ell(
                        p(0.0715, -0.036, 0.012),
                        e(0.0075, 0.0305, 0.0185) * (1.0 - 0.08 * f + 0.08 * o),
                        [-12.0, 18.0, 0.0],
                    ),
                    sph(p(0.0725, -0.0615 - 0.004 * o, 0.008), k(0.0062)),
                ],
            ),
            ell(p(0.0775, -0.039, 0.0125), e(0.0042, 0.0125, 0.0085), [-12.0, 18.0, 0.0]),
        ],
    );
    outlined(h, uni(k(0.0035), vec![sculpt(h), mirror_x(ear)]))
}

/// The head without its ears: what a frontal portrait's face contour is measured against.
pub fn face_node(h: &Head) -> Node {
    outlined(h, sculpt(h))
}

/// `node` (built on `h.sculpt()`) with the outer face stretched across by `cheekbones`, `cheeks`
/// and `jaw` (see `Head::to_sculpt`); unchanged when they are 0.
pub fn outlined(h: &Head, node: Node) -> Node {
    if !h.warps() {
        return node;
    }
    let inner = std::sync::Arc::new(Compiled::new(&node, Default::default()).expect("head compiles"));
    let hc = *h;
    // Distances stay true to scale (the face painter's occlusion reads them); where the stretch
    // narrows the face they over-estimate by up to 1 / the narrowest stretch (with a margin for
    // how it eases with height), which the field declares so marchers step safely.
    let narrowest = hc.shape.outline_k().into_iter().fold(1.0f32, f32::min);
    let lipschitz = inner.sdf.lipschitz() / (narrowest * 0.9);
    // Widening moves surfaces out by at most (OUTER_X - inner) × 0.6 across.
    let (lo, hi) = inner.sdf.bounds();
    let pad = Vec3::new(0.03, 0.0, 0.0) * h.hs;
    let field = crate::sdf::Field::new(lo - pad, hi + pad, lipschitz, move |p| {
        inner.sdf.dist(hc.c + hc.to_sculpt(hc.local(p)) * hc.hs)
    });
    Node { kind: crate::sdf::Kind::Field(field), material: None }
}

/// The sculpted face before the outline's stretch.
fn sculpt(h: &Head) -> Node {
    let f = h.fem;
    let o = h.old;
    let sh = h.shape;
    let jw = 1.0 - 0.11 * f;
    let brow = 1.0 - 0.72 * f;
    let n = h.nose_k();
    let nw = sh.nose_w();
    let nv = Vec3::new(nw, 1.0, 1.0);
    let ny = |y: f32| h.ny(y);
    let mw = sh.mouth_w();
    let p = |x: f32, y: f32, z: f32| h.p(x, y, z);
    let k = |x: f32| h.k(x);
    let e = |x: f32, y: f32, z: f32| h.e(x, y, z);

    // Bone and fat masses, blended broadly so the planes stay soft.
    let side = uni(
        k(0.012),
        vec![
            // The mandible: ramus under the ear to the angle of the jaw, then the body to the chin.
            cap(p(0.05 * jw, -0.05, 0.004), p(0.046 * jw, -0.1 + 0.004 * f, -0.006), k(0.0085), k(0.0082)),
            cap(p(0.046 * jw, -0.1 + 0.004 * f, -0.006), p(0.017, -0.134, -0.073), k(0.0082), k(0.009 - 0.002 * f)),
            // Cheekbone and its arch back toward the ear.
            ell(p(0.045, -0.046 + 0.003 * f, -0.06), e(0.015, 0.0095, 0.016), [0.0, -35.0, 0.0]),
            cap(p(0.055, -0.044, -0.045), p(0.062, -0.04, -0.004), k(0.007), k(0.0055)),
            // The masseter: fills the side of the face between cheekbone, jaw and ear.
            ell(p(0.046 * jw, -0.072, -0.024), e(0.016, 0.03, 0.03), [0.0; 3]),
        ],
    );
    let mut masses = vec![
        // Cranium and forehead.
        ell(p(0.0, 0.012, 0.012), e(0.0735, 0.087, 0.097), [0.0; 3]),
        ell(p(0.0, 0.012, -0.03), e(0.0655, 0.078, 0.0635 + 0.002 * f), [0.0; 3]),
        // The face mask: one broad convex form for cheeks and maxilla (fuller on a woman,
        // slacker with age), so the front of the face reads as one plane turning into the sides.
        ell(p(0.0, -0.062 - 0.004 * o, -0.05), e(0.056 * (1.0 - 0.02 * f), 0.046, 0.041 + 0.004 * f), [0.0; 3]),
        // The jaw's fill and the chin.
        ell(p(0.0, -0.1 - 0.004 * o, -0.045), e(0.048 * jw, 0.032, 0.048), [0.0; 3]),
        ell(p(0.0, -0.13, -0.081), e(0.021 * (1.0 - 0.18 * f), 0.017 * sh.chin_k(), 0.016), [0.0; 3]),
        mirror_x(side),
    ];
    if f < 0.6 {
        // A man's squarer chin: two pads either side of the midline.
        masses.push(mirror_x(sph(p(0.0095, -0.1335, -0.0805), k(0.011 * (1.0 - f)))));
    }
    let base = uni(k(0.015 + 0.008 * f), masses);

    // Brow ridge, glabella and the nose's bony sides. The ridge sinks into the temple at its outer
    // end and blends broadly, so it reads as bone under skin rather than a bar laid on it.
    let brows = uni(
        k(0.012),
        vec![
            base,
            mirror_x(cap(
                p(0.006, -0.0125, -0.0885),
                p(0.045, -0.0095, -0.0735),
                k(0.0048 * brow + 0.002),
                k(0.0026 * brow + 0.0015),
            )),
            sph(p(0.0, -0.016, -0.0895), k(0.0048 * brow + 0.0025)),
            ell(p(0.0, ny(-0.05), -0.093), e(0.0095 * n * nw, 0.02, 0.0095), [0.0; 3]),
        ],
    );
    // Orbits carved under the brow.
    let socket = mirror_x(ell(p(0.032, -0.0265, -0.0875), e(0.0185, 0.0118, 0.0105), [0.0; 3]));
    let carved = sub(k(0.009), vec![brows, socket]);

    // Nose: bridge, tip, wings and the base between the nostrils.
    let nose = uni(
        k(0.0075),
        vec![
            carved,
            cap(
                p(0.0, -0.028, -0.0905),
                p(0.0, ny(-0.066 + 0.0025 * f), -0.1115 + 0.005 * f),
                k(0.0056 * n * nw),
                k(0.0074 * n * nw),
            ),
            ell(p(0.0, ny(-0.0725 + 0.0025 * f), -0.1115 + 0.005 * f), e(0.0094, 0.0088, 0.0088) * n * nv, [0.0; 3]),
            mirror_x(ell(
                p(0.0104 * n * nw, ny(-0.0752 + 0.0015 * f), -0.0985),
                e(0.0058, 0.0058, 0.0084) * n * nv,
                [0.0; 3],
            )),
            ell(p(0.0, ny(-0.0805), -0.1025), e(0.0055, 0.0042, 0.0075) * n * nv, [0.0; 3]),
            // Fill under the bridge so the nose is solid between its wings.
            ell(p(0.0, ny(-0.068), -0.1), e(0.0065, 0.01, 0.008) * n * nv, [0.0; 3]),
        ],
    );
    // The skin between nose and mouth, the philtrum's two ridges, then the lips.
    let muzzle =
        uni(k(0.008), vec![nose, ell(p(0.0, -0.092, -0.0895), e(0.023, 0.0115, 0.0125 - 0.0016 * f), [0.0; 3])]);
    let philtrum = uni(
        k(0.0022),
        vec![muzzle, mirror_x(cap(p(0.0042, -0.0838, -0.1017), p(0.0052, -0.0935, -0.1027), k(0.0017), k(0.0019)))],
    );
    let mouth = uni(k(0.0045), vec![philtrum, lips(h)]);

    // Carves: the mouth line and its corners, the fold under the lower lip, the nostrils, and
    // (with age) the nasolabial fold.
    let mut carves = vec![
        mouth,
        ell(p(0.0, MOUTH_Y, -0.1032), e(0.0205 * mw, 0.0008, 0.0042), [0.0; 3]),
        mirror_x(sph(p(0.0233 * mw, MOUTH_Y, -0.0897), k(0.0017))),
        ell(p(0.0, -0.1158, -0.0992), e(0.0155 * mw, 0.005, 0.003), [0.0; 3]),
        mirror_x(ell(p(0.0072 * n * nw, ny(-0.082), -0.1015), e(0.0037, 0.0021, 0.005) * n * nv, [0.0; 3])),
    ];
    if o > 0.05 {
        carves.push(mirror_x(cap(
            p(0.021, -0.079, -0.094),
            p(0.03, -0.106, -0.086),
            k(0.0012 + 0.0016 * o),
            k(0.001 + 0.001 * o),
        )));
    }
    let carved = sub(k(0.0015), carves);

    // Lids: a ball just larger than the eye with an almond cut through it, and the fold of
    // skin above the upper lid.
    let (oc, ow, oh, tilt) = h.opening();
    let ec = EYE;
    let lid =
        sub(k(0.0012), vec![sph(h.pv(ec), k(EYE_R + 0.0023)), ell(h.pv(ec + oc), e(ow, oh, 0.0125), [0.0, 0.0, tilt])]);
    let fold = ell(
        h.pv(ec + Vec3::new(0.001, 0.0080 - 0.0012 * o, -0.0078)),
        e(0.0146 * sh.eye_w(), (0.0020 + 0.001 * o) * (1.0 - 0.4 * f), 0.0050),
        [0.0, 0.0, -4.0],
    );
    uni(k(0.0028), vec![carved, mirror_x(uni(k(0.0045), vec![lid, fold]))])
}

/// Where a beard grows: the lower face below a line from the sideburns to the moustache, plus
/// the moustache, minus the lips.
pub fn beard_region(h: &Head) -> Node {
    let n = Vec3::new(0.0, 26.6f32.to_radians().cos(), -26.6f32.to_radians().sin());
    let bc = Vec3::new(0.0, -0.03, 0.0) - n * 0.25;
    let grow = uni(
        h.k(0.01),
        vec![
            crate::humanoid::inter(
                0.0,
                vec![
                    ell(h.p(0.0, -0.09, -0.02), h.e(0.092, 0.08, 0.1), [0.0; 3]),
                    crate::humanoid::boxn(h.p(bc.x, bc.y, bc.z), h.e(0.5, 0.5, 0.5), [-26.6, 0.0, 0.0]),
                    // In front of the ears only: a beard doesn't wrap round the nape.
                    crate::humanoid::boxn(h.p(0.0, 0.0, -0.492), h.e(1.0, 1.0, 1.0), [0.0; 3]),
                ],
            ),
            ell(h.p(0.0, -0.0885, -0.1), h.e(0.03, 0.0085, 0.02), [0.0; 3]),
        ],
    );
    sub(h.k(0.003), vec![grow, ell(h.p(0.0, -0.1005, -0.103), h.e(0.0235, 0.0095, 0.02), [0.0; 3])])
}

/// How far a beard's edge wanders at head-local `q` (head units): it grows in clumps, so its
/// border is broken up rather than the clean line of a mask. The beard's mesh and the stubble
/// painted under it share it, so they agree on where the hair stops.
pub fn beard_ragged(q: Vec3) -> f32 {
    let q = Vec3::new(q.x.abs(), q.y, q.z);
    0.0045 * fbm3(q * Vec3::new(150.0, 70.0, 150.0), 3, 91)
}

// ----- Eyes -----

/// Both eyeballs as one mesh with a front-projected UV (the iris is painted at the UV centre),
/// gazing slightly down and converging, which reads as attention rather than a stare.
pub fn eyes_mesh(h: &Head) -> MeshData {
    let mut out = MeshData::default();
    for (i, c) in h.eyes().into_iter().enumerate() {
        let sx = if i == 0 { -1.0 } else { 1.0 };
        let r = EYE_R * h.hs;
        let look = Vec3::new(-0.04 * sx, -0.015, -1.0).normalize();
        let rot = Quat::from_rotation_arc(Vec3::NEG_Z, look);
        let mut m = velay_core::mesh::uv_sphere(r, 32, 20);
        m.uvs = m
            .positions
            .iter()
            .map(|q| {
                let q = Vec3::from_array(*q) / r;
                // The front hemisphere projects straight onto the disc; the back is sclera.
                if q.z < 0.0 { [0.5 + q.x * 0.5, 0.5 - q.y * 0.5] } else { [0.5 + q.x.signum() * 0.49, 0.5] }
            })
            .collect();
        for (p, n) in m.positions.iter_mut().zip(m.normals.iter_mut()) {
            // The cornea bulges a little in front of the iris.
            let mut q = Vec3::from_array(*p);
            let front = (-q.z / r).max(0.0);
            q *= 1.0 + 0.06 * front.powi(6);
            *p = (c + rot * q).to_array();
            *n = (rot * Vec3::from_array(*n)).to_array();
        }
        out.append(&m);
    }
    out
}

/// The eye texture: warm sclera, an iris of `color` with radial fibres and a dark limbal ring,
/// and the pupil. Linear RGB, `n`×`n`.
pub fn paint_eye(color: Vec3, n: u32) -> Vec<Vec3> {
    let n = n as usize;
    let mut px = vec![Vec3::ZERO; n * n];
    let sclera = Vec3::new(0.5, 0.44, 0.37);
    for y in 0..n {
        for x in 0..n {
            let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / n as f32 * 2.0 - Vec2::ONE;
            let r = d.length();
            let a = d.y.atan2(d.x);
            // Sclera: warmer and pinker toward the corners.
            let mut c = sclera.lerp(Vec3::new(0.55, 0.36, 0.3), smooth(0.55, 1.0, r) * 0.6);
            let iris_r = 0.46;
            if r < iris_r + 0.03 {
                let fib = 0.75 + 0.25 * (fbm2(Vec2::new(a * 6.0, r * 3.0), 3) * 0.5 + 0.5);
                let ring = smooth(iris_r * 0.7, iris_r, r);
                let mut iris = color * fib * (1.15 - 0.5 * ring);
                // A warm collarette around the pupil.
                iris = iris.lerp(color * 1.8 + Vec3::new(0.04, 0.02, 0.0), (1.0 - smooth(0.2, 0.3, r)) * 0.5);
                let pupil = 1.0 - smooth(0.16, 0.19, r);
                iris = iris.lerp(Vec3::splat(0.012), pupil);
                c = c.lerp(iris, 1.0 - smooth(iris_r - 0.015, iris_r + 0.02, r));
            }
            px[y * n + x] = c.min(Vec3::splat(0.9));
        }
    }
    px
}

fn fbm2(p: Vec2, oct: u32) -> f32 {
    fbm3(Vec3::new(p.x, p.y, 0.37), oct, 7)
}

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn gauss(d2: f32, sigma: f32) -> f32 {
    (-d2 / (2.0 * sigma * sigma)).exp()
}

// ----- Face UVs and paint -----

/// The face texture's size (width is twice the height: the cylinder is twice as wide as tall).
pub fn face_tex_size(detail: &str) -> (u32, u32) {
    match detail {
        "low" => (512, 256),
        _ => (1024, 512),
    }
}

/// Cylindrical UV of a model-space point on the head: `u` around the vertical axis (0.5 at the
/// front, the seam at the back of the head), `v` up from the neck cut.
pub fn face_uv(h: &Head, p: Vec3) -> [f32; 2] {
    let q = h.local(p);
    let theta = q.x.atan2(-q.z);
    [0.5 + theta / TAU, ((TOP - q.y) / (TOP - CUT)).clamp(0.0, 1.0)]
}

/// What the face painter needs to know about the character.
pub struct FacePaint<'a> {
    pub head: Head,
    /// The skin's field (the whole body; only the head is marched).
    pub skin: &'a Compiled,
    pub tone: Vec3,
    pub hair: Vec3,
    /// `none`, `short` or `full`.
    pub beard: &'a str,
    /// Paint the scalp under the hair (a soft hairline instead of a cut edge).
    pub scalp: bool,
    /// The base skin texture (tiling, linear RGB) the face is painted over, and its size.
    pub base: &'a [Vec3],
    pub base_size: u32,
    /// A painted portrait laid over the front of the face, if any.
    pub portrait: Option<&'a Portrait>,
}

/// A painted, frontal portrait laid over the face texture (the hero face tier): its drawing
/// (brows, lids, lip line, brushwork) and some of its colour, aligned to the sculpt by the eyes
/// and mouth. The painting's own light and shadow are divided out first (its large-scale value,
/// a blur at about the eye spacing), so the engine's light models the face and the portrait's
/// chiaroscuro doesn't double it. Its overall cast (warm light, varnish) is divided out too: only
/// how its colours differ from its own skin (lips, flush, brows) carries over, so the face keeps
/// the figure's skin tone and matches the body. Only the front of the face receives it, fading
/// out toward the ears, hairline and under the chin, where the procedural paint carries on.
pub struct Portrait {
    w: u32,
    h: u32,
    px: Vec<Vec3>,
    /// The painting's own light: the portrait blurred to a few pixels across the face.
    low: Vec<Vec3>,
    low_w: u32,
    low_h: u32,
    /// Head-local (x, y) to image pixels: `u = m0 x + m1 y + m2`, `v = m3 x + m4 y + m5`.
    m: [f32; 6],
    strength: f32,
    color: f32,
    /// The painting's own skin colour (see `skin_median`), divided out of its hue.
    skin: Vec3,
}

impl Portrait {
    /// `rgb` is linear, row-major `w × h`. `eyes` are the eye centres as image fractions (x right,
    /// y down), the viewer's left eye first; `mouth` is the centre of the lip line. `strength`
    /// (0..1) is how much of the drawing comes through, `color` (0..1) how much of its hue.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        h: &Head,
        rgb: Vec<Vec3>,
        w: u32,
        hgt: u32,
        eyes: [[f32; 2]; 2],
        mouth: [f32; 2],
        strength: f32,
        color: f32,
    ) -> anyhow::Result<Portrait> {
        anyhow::ensure!(w >= 16 && hgt >= 16 && rgb.len() == (w * hgt) as usize, "portrait is too small");
        let px = |f: [f32; 2]| [f[0] * w as f32, f[1] * hgt as f32];
        let (el, er, mo) = (px(eyes[0]), px(eyes[1]), px(mouth));
        anyhow::ensure!(
            er[0] - el[0] > 4.0 && mo[1] > el[1].max(er[1]),
            "portrait landmarks: the viewer's left eye comes first, and the mouth sits below the eyes"
        );
        // Facing the figure, its right eye (+X) is on the viewer's left.
        let (ex, ey, my) = (EYE.x, h.fy(EYE.y), h.fy(MOUTH_Y));
        let src = [[ex, ey], [-ex, ey], [0.0, my]];
        let m = affine(src, [el, er, mo]).ok_or_else(|| anyhow::anyhow!("portrait landmarks are collinear"))?;
        // Blur to about three pixels across the eyes: features go, the painting's light stays.
        let eye_px = ((er[0] - el[0]).powi(2) + (er[1] - el[1]).powi(2)).sqrt();
        let f = (3.0 / eye_px).min(1.0);
        let (low_w, low_h) = (((w as f32 * f) as u32).max(2), ((hgt as f32 * f) as u32).max(2));
        let low = box_down(&rgb, w, hgt, low_w, low_h);
        let at = |x: f32, y: f32| Vec2::new(m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]);
        let skin = skin_median(&rgb, w, hgt, &skin_patches(h).map(|q| at(q.x, q.y)), eye_px * 0.1)
            .unwrap_or(Vec3::splat(0.2))
            .max(Vec3::splat(1e-3));
        Ok(Portrait {
            w,
            h: hgt,
            px: rgb,
            low,
            low_w,
            low_h,
            m,
            strength: strength.clamp(0.0, 1.0),
            color: color.clamp(0.0, 1.0),
            skin,
        })
    }

    /// Where a head-local point (signed x, y) lands in the image, in pixels.
    pub fn to_image(&self, x: f32, y: f32) -> [f32; 2] {
        [self.m[0] * x + self.m[1] * y + self.m[2], self.m[3] * x + self.m[4] * y + self.m[5]]
    }

    /// The outline of the face region the portrait paints (head-local x, y), for overlays.
    pub fn region_outline(h: &Head, steps: usize) -> Vec<[f32; 2]> {
        let cy = (h.fy(EYE.y) + h.fy(MOUTH_Y)) * 0.5;
        let rx = 0.062;
        (0..steps)
            .map(|i| {
                let a = i as f32 / steps as f32 * TAU;
                [rx * a.cos(), cy + 0.095 * a.sin()]
            })
            .collect()
    }

    /// The painted colour at head-local `q` (signed x) given what the procedural painter made.
    fn apply(&self, h: &Head, q: Vec3, painted: Vec3) -> Vec3 {
        let flat = Vec2::new(q.x, q.z).length().max(1e-5);
        let front = smooth(0.45, 0.85, -q.z / flat);
        let (ey, my) = (h.fy(EYE.y), h.fy(MOUTH_Y));
        let cy = (ey + my) * 0.5;
        let e = (q.x / 0.062).powi(2) + ((q.y - cy) / 0.095).powi(2);
        let weight = front * (1.0 - smooth(0.55, 1.0, e));
        if weight <= 0.0 {
            return painted;
        }
        let u = self.m[0] * q.x + self.m[1] * q.y + self.m[2];
        let v = self.m[3] * q.x + self.m[4] * q.y + self.m[5];
        let (Some(p), Some(l)) = (
            bilinear(&self.px, self.w, self.h, u, v),
            bilinear(
                &self.low,
                self.low_w,
                self.low_h,
                u / self.w as f32 * self.low_w as f32,
                v / self.h as f32 * self.low_h as f32,
            ),
        ) else {
            return painted;
        };
        let lum = |c: Vec3| c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        // The drawing without the painting's light, carried onto our paint.
        let ratio = ((lum(p) + 0.01) / (lum(l) + 0.01)).powf(self.strength).clamp(0.25, 2.5);
        let drawn = painted * ratio;
        // How its colour departs from its own skin, at our value and on our skin.
        let rel = p / self.skin;
        let hue = drawn * rel / lum(rel).max(1e-3);
        painted.lerp(drawn.lerp(hue, self.color), weight)
    }
}

// ----- Fitting the shape to a portrait -----

/// A portrait's landmarks in image pixels (x right, y down), the viewer's left first in every
/// pair. Only `eyes` and `mouth` are required; each other set fits the controls it measures.
#[derive(Clone, Debug, Default)]
pub struct Landmarks {
    pub eyes: [Vec2; 2],
    pub mouth: Vec2,
    /// The face's edge at its widest across the cheekbones.
    pub cheekbones: Option<[Vec2; 2]>,
    /// The face's edge level with the bottom of the nose.
    pub cheeks: Option<[Vec2; 2]>,
    /// The angles of the jaw.
    pub jaw: Option<[Vec2; 2]>,
    /// The bottom of the chin.
    pub chin: Option<Vec2>,
    /// The outer edges of the nostril wings.
    pub nose: Option<[Vec2; 2]>,
    pub mouth_corners: Option<[Vec2; 2]>,
    /// The top edge of the upper lip and the bottom edge of the lower lip, at the centre.
    pub lips: Option<[Vec2; 2]>,
    /// Outer and inner corner of the viewer's left eye, then inner and outer of the right.
    pub eye_corners: Option<[Vec2; 4]>,
}

/// Image pixels to head units by a similarity set by the eyes alone (their midpoint, spacing
/// and the eye line's angle). Unlike the portrait's affine it doesn't stretch the face to fit
/// the mouth, so the painting's proportions survive into head space and can be measured.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    mid: Vec2,
    u: Vec2,
    /// Head units per pixel.
    scale: f32,
    eye_y: f32,
}

impl Frame {
    pub fn new(h: &Head, eyes: [Vec2; 2]) -> Frame {
        let d = eyes[1] - eyes[0];
        let l = d.length().max(1e-3);
        Frame { mid: (eyes[0] + eyes[1]) * 0.5, u: d / l, scale: 2.0 * EYE.x / l, eye_y: h.fy(EYE.y) }
    }
    fn perp(&self) -> Vec2 {
        Vec2::new(-self.u.y, self.u.x)
    }
    /// An image point in head-local (x, y); the viewer's left is the figure's right, +X.
    pub fn to_head(&self, p: Vec2) -> Vec2 {
        let q = p - self.mid;
        Vec2::new(-q.dot(self.u) * self.scale, self.eye_y - q.dot(self.perp()) * self.scale)
    }
    /// A head-local (x, y) in image pixels.
    pub fn to_image(&self, q: Vec2) -> Vec2 {
        self.mid + self.u * (-q.x / self.scale) + self.perp() * ((self.eye_y - q.y) / self.scale)
    }
}

/// Frontal measurements of a sculpted face, in head units.
pub struct Probe {
    h: Head,
    face: Compiled,
}

impl Probe {
    pub fn new(h: &Head) -> anyhow::Result<Probe> {
        Ok(Probe { h: *h, face: Compiled::new(&face_node(h), Default::default())? })
    }
    /// A safe step toward the surface from head-local `q`, in head units.
    fn d(&self, q: Vec3) -> f32 {
        self.face.sdf.dist(self.h.c + q * self.h.hs) / self.h.hs / self.face.sdf.lipschitz()
    }
    /// Half the width of the face's frontal silhouette at head-local height `y` (ears aside).
    pub fn half_width(&self, y: f32) -> Option<f32> {
        let mut best: Option<f32> = None;
        for i in 0..=28 {
            let z = -0.11 + i as f32 * 0.005;
            let mut x = 0.12;
            while x > 0.0 {
                let d = self.d(Vec3::new(x, y, z));
                if d < 1e-5 {
                    best = Some(best.map_or(x, |b: f32| b.max(x)));
                    break;
                }
                x -= d.max(2e-4);
            }
        }
        best
    }
    /// The head-local height of the bottom of the chin.
    pub fn chin(&self) -> Option<f32> {
        let mut best: Option<f32> = None;
        for i in 0..=18 {
            let z = -0.11 + i as f32 * 0.004;
            let mut y = -0.22;
            while y < -0.06 {
                let d = self.d(Vec3::new(0.0, y, z));
                if d < 1e-5 {
                    best = Some(best.map_or(y, |b: f32| b.min(y)));
                    break;
                }
                y += d.max(2e-4);
            }
        }
        best
    }
}

/// The sculpt's value of one fitted measurement, in head units. `at` is the height a silhouette
/// is measured at.
fn measure(h: &Head, name: &str, at: f32) -> anyhow::Result<f32> {
    let sh = h.shape;
    Ok(match name {
        "face_length" => h.fy(MOUTH_Y),
        "chin" => Probe::new(h)?.chin().unwrap_or(h.fy(-0.147)),
        "cheekbones" | "cheeks" | "jaw" => Probe::new(h)?.half_width(at).unwrap_or(0.0),
        "nose_width" => (0.0118 + 0.0066) * h.nose_k() * sh.nose_w(),
        "nose_length" => h.fy(h.ny(-0.0755 + 0.0015 * h.fem)),
        "mouth_width" => 0.0233 * sh.mouth_w(),
        "lips" => {
            let lf = h.lip_fullness();
            (h.fy(-0.0962) + 0.004 * lf) - (h.fy(-0.1047) - 0.0058 * lf)
        }
        "eyes" => 2.0 * h.opening().1,
        _ => anyhow::bail!("no measurement for {name:?}"),
    })
}

/// Where the sculpt's landmarks are (head-local x, y; the figure's right, +X, first, which is the
/// viewer's left), for drawing the sculpt over the portrait and for tests.
pub struct SculptMarks {
    pub cheekbones: [Vec2; 2],
    pub cheeks: [Vec2; 2],
    pub jaw: [Vec2; 2],
    pub chin: Vec2,
    pub nose: [Vec2; 2],
    pub mouth_corners: [Vec2; 2],
    pub lips: [Vec2; 2],
    pub eye_corners: [Vec2; 4],
    /// The frontal silhouette from the brow to the chin, right side then left, as one loop.
    pub outline: Vec<Vec2>,
}

impl SculptMarks {
    pub fn new(h: &Head) -> anyhow::Result<SculptMarks> {
        let probe = Probe::new(h)?;
        let pair = |x: f32, y: f32| [Vec2::new(x, y), Vec2::new(-x, y)];
        let side = |y: f32| pair(probe.half_width(y).unwrap_or(0.0), y);
        let my = h.fy(MOUTH_Y);
        let chin = probe.chin().unwrap_or(h.fy(-0.147));
        let lf = h.lip_fullness();
        let ow = h.opening().1;
        let ec = EYE.x + h.opening().0.x;
        let mut right = Vec::new();
        let top = 0.0;
        for i in 0..=40 {
            let y = top + (chin + 0.002 - top) * i as f32 / 40.0;
            if let Some(x) = probe.half_width(y) {
                right.push(Vec2::new(x, y));
            }
        }
        let mut outline = right.clone();
        outline.push(Vec2::new(0.0, chin));
        outline.extend(right.iter().rev().map(|p| Vec2::new(-p.x, p.y)));
        Ok(SculptMarks {
            cheekbones: side(h.fy(Self::CHEEKBONE_Y)),
            cheeks: side(h.fy(h.ny(-0.0805))),
            jaw: side(h.fy(Self::JAW_Y)),
            chin: Vec2::new(0.0, chin),
            nose: pair(measure(h, "nose_width", 0.0)?, measure(h, "nose_length", 0.0)?),
            mouth_corners: pair(0.0233 * h.shape.mouth_w(), my),
            lips: [Vec2::new(0.0, h.fy(-0.0962) + 0.004 * lf), Vec2::new(0.0, h.fy(-0.1047) - 0.0058 * lf)],
            eye_corners: [
                Vec2::new(ec + ow, EYE.y),
                Vec2::new(ec - ow, EYE.y),
                Vec2::new(-(ec - ow), EYE.y),
                Vec2::new(-(ec + ow), EYE.y),
            ],
            outline,
        })
    }
    /// Where the cheekbones are widest on the sculpt.
    pub const CHEEKBONE_Y: f32 = -0.042;
    /// The angle of the jaw, before the lower face's scaling: a little below the mouth, where
    /// a frontal face's outline turns in toward the chin.
    pub const JAW_Y: f32 = -0.112;
}

/// Fits the face's shape to a portrait's landmarks. `start` is the shape to begin from (values
/// set by hand); controls named in `fixed` keep their value. Returns the shape and notes for
/// controls the portrait wants beyond -1..1.
pub fn fit_shape(
    head: &Head,
    lm: &Landmarks,
    start: FaceShape,
    fixed: &[String],
) -> anyhow::Result<(FaceShape, Vec<String>)> {
    let fr = Frame::new(head, lm.eyes);
    let hd = |p: Vec2| fr.to_head(p);
    let half = |pair: [Vec2; 2]| {
        let (a, b) = (hd(pair[0]), hd(pair[1]));
        ((a.x - b.x) * 0.5, (a.y + b.y) * 0.5)
    };
    // (control, target, height a silhouette is measured at)
    let mut targets: Vec<(&str, f32, f32)> = vec![("face_length", hd(lm.mouth).y, 0.0)];
    if let Some(c) = lm.chin {
        targets.push(("chin", hd(c).y, 0.0));
    }
    if let Some(n) = lm.nose {
        let (w, y) = half(n);
        targets.push(("nose_width", w, 0.0));
        targets.push(("nose_length", y, 0.0));
    }
    if let Some(m) = lm.mouth_corners {
        targets.push(("mouth_width", half(m).0, 0.0));
    }
    if let Some([t, b]) = lm.lips {
        targets.push(("lips", hd(t).y - hd(b).y, 0.0));
    }
    if let Some(c) = lm.eye_corners {
        let w = (hd(c[0]).distance(hd(c[1])) + hd(c[2]).distance(hd(c[3]))) * 0.5;
        targets.push(("eyes", w, 0.0));
    }
    for (name, pair) in [("cheekbones", lm.cheekbones), ("cheeks", lm.cheeks), ("jaw", lm.jaw)] {
        if let Some(p) = pair {
            let (w, y) = half(p);
            targets.push((name, w, y));
        }
    }
    targets.retain(|t| !fixed.iter().any(|f| f == t.0));
    targets.sort_by_key(|t| FaceShape::NAMES.iter().position(|n| *n == t.0));

    // Gauss-Seidel: each control in turn takes a secant step toward its own measurement; a few
    // sweeps settle the coupling through the blends (face length moves the jaw's height, the
    // jaw fills the cheeks). Fixed sweeps and steps, so the result is deterministic.
    let mut h = Head { shape: start.clamped(), ..*head };
    let mut wants = std::collections::BTreeMap::new();
    for _ in 0..4 {
        for &(name, target, at) in &targets {
            let v = *h.shape.get_mut(name).unwrap();
            let m0 = measure(&h, name, at)?;
            let step = if v > 0.75 { -0.2 } else { 0.2 };
            let mut probe = h;
            *probe.shape.get_mut(name).unwrap() = v + step;
            let m1 = measure(&probe, name, at)?;
            let slope = (m1 - m0) / step;
            if slope.abs() < 1e-6 {
                continue;
            }
            let want = v + (target - m0) / slope;
            wants.insert(name, want);
            *h.shape.get_mut(name).unwrap() = want.clamp(-1.0, 1.0);
        }
    }
    let notes = wants
        .iter()
        .filter(|(_, w)| w.abs() > 1.05)
        .map(|(n, w)| {
            format!(
                "the portrait's {} is beyond the sculpt's range (fit {w:.2}); it stays at {}; check those points",
                n.replace('_', " "),
                if *w > 0.0 { 1 } else { -1 }
            )
        })
        .collect();
    Ok((h.shape, notes))
}

/// Where a portrait's skin is sampled (head-local x, y): both cheeks and the forehead.
pub fn skin_patches(h: &Head) -> [Vec2; 3] {
    [Vec2::new(0.034, h.fy(-0.058)), Vec2::new(-0.034, h.fy(-0.058)), Vec2::new(0.0, 0.025)]
}

/// The skin colour of an image (linear RGB, row-major `w`): the median by luminance of discs of
/// radius `r` pixels at `centres`, then the median of those. Robust to a highlight, a shadow or
/// a stray lock of hair in one patch.
pub fn skin_median(px: &[Vec3], w: u32, h: u32, centres: &[Vec2], r: f32) -> Option<Vec3> {
    let lum = |c: &Vec3| c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let r = r.max(1.0);
    let ri = r.ceil() as i32;
    let mut patches: Vec<Vec3> = Vec::new();
    for c in centres {
        let mut v: Vec<Vec3> = Vec::new();
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                let (x, y) = (c.x as i32 + dx, c.y as i32 + dy);
                if (dx * dx + dy * dy) as f32 <= r * r && x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    v.push(px[(y as u32 * w + x as u32) as usize]);
                }
            }
        }
        if !v.is_empty() {
            v.sort_by(|a, b| lum(a).total_cmp(&lum(b)));
            patches.push(v[v.len() / 2]);
        }
    }
    patches.sort_by(|a, b| lum(a).total_cmp(&lum(b)));
    patches.get(patches.len() / 2).copied()
}

/// The affine map taking three source points to three targets, or `None` if they are collinear.
fn affine(src: [[f32; 2]; 3], dst: [[f32; 2]; 3]) -> Option<[f32; 6]> {
    let [[x1, y1], [x2, y2], [x3, y3]] = src;
    let det = x1 * (y2 - y3) - y1 * (x2 - x3) + (x2 * y3 - x3 * y2);
    if det.abs() < 1e-9 {
        return None;
    }
    // Solve [x y 1] · (a, b, c) = target for each output coordinate (Cramer's rule).
    let solve = |t1: f32, t2: f32, t3: f32| {
        let a = (t1 * (y2 - y3) - y1 * (t2 - t3) + (t2 * y3 - t3 * y2)) / det;
        let b = (x1 * (t2 - t3) - t1 * (x2 - x3) + (x2 * t3 - x3 * t2)) / det;
        let c = (x1 * (y2 * t3 - y3 * t2) - y1 * (x2 * t3 - x3 * t2) + t1 * (x2 * y3 - x3 * y2)) / det;
        (a, b, c)
    };
    let (a, b, c) = solve(dst[0][0], dst[1][0], dst[2][0]);
    let (d, e, f) = solve(dst[0][1], dst[1][1], dst[2][1]);
    Some([a, b, c, d, e, f])
}

/// Box-filtered downsample (every source pixel lands in exactly one target cell).
fn box_down(px: &[Vec3], w: u32, h: u32, tw: u32, th: u32) -> Vec<Vec3> {
    let mut sum = vec![Vec3::ZERO; (tw * th) as usize];
    let mut n = vec![0u32; (tw * th) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * th / h) * tw + x * tw / w) as usize;
            sum[i] += px[(y * w + x) as usize];
            n[i] += 1;
        }
    }
    sum.iter().zip(&n).map(|(s, &k)| *s / k.max(1) as f32).collect()
}

/// Bilinear sample at pixel coordinates (centres at +0.5), or `None` outside the image.
fn bilinear(px: &[Vec3], w: u32, h: u32, u: f32, v: f32) -> Option<Vec3> {
    if u < 0.0 || v < 0.0 || u >= w as f32 || v >= h as f32 {
        return None;
    }
    let (x, y) = ((u - 0.5).max(0.0), (v - 0.5).max(0.0));
    let (x0, y0) = ((x as u32).min(w - 1), (y as u32).min(h - 1));
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at = |x: u32, y: u32| px[(y * w + x) as usize];
    let top = at(x0, y0).lerp(at(x1, y0), fx);
    let bot = at(x0, y1).lerp(at(x1, y1), fx);
    Some(top.lerp(bot, fy))
}

/// Paints the face texture: the tiling skin underpainting, then light and shadow modelled by
/// ambient occlusion, warm cheeks, nose and ears, darker lids and lash lines, lip colour, the
/// mouth line, brows in hair strokes and, on a man, the beard's shadow.
pub fn paint_face(fp: &FacePaint, w: u32, hgt: u32) -> Vec<Vec3> {
    use rayon::prelude::*;
    let h = fp.head;
    let lips_c = Compiled::new(&lips(&h), Default::default()).expect("lips compile");
    let beard_c = Compiled::new(&beard_region(&h), Default::default()).expect("beard compile");
    let sdf = |p: Vec3| fp.skin.sdf.dist(p);
    // A stretched outline over-estimates distances; the march then steps by the safe fraction.
    let lip = if h.warps() { fp.skin.sdf.lipschitz().max(1.0) } else { 1.0 };
    let (oc, ow, oh, tilt) = h.opening();
    let male = 1.0 - h.fem;
    let beard_amt = match fp.beard {
        "short" => 0.7,
        "full" => 0.9,
        _ => 0.28 * male,
    };
    let lip_col = fp.tone * Vec3::new(0.9, 0.58 - 0.04 * h.fem, 0.6 - 0.02 * h.fem) * (0.94 + 0.06 * h.fem);
    let brow_col = (fp.hair * 0.9 + fp.tone * 0.12).min(Vec3::splat(0.4));
    let rows: Vec<Vec<Vec3>> = (0..hgt)
        .into_par_iter()
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize);
            for x in 0..w {
                let uv = Vec2::new((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / hgt as f32);
                // The underpainting, tiled at the body's texel size (one tile ≈ 0.5 m).
                let bs = fp.base_size as f32;
                let bx = ((uv.x * bs) as i64).rem_euclid(fp.base_size as i64) as usize;
                let by = ((uv.y * (TOP - CUT) / 0.5 * bs) as i64).rem_euclid(fp.base_size as i64) as usize;
                let base = fp.base[by * fp.base_size as usize + bx];
                // March in from outside along this texel's ray to the outermost skin.
                let theta = (uv.x - 0.5) * TAU;
                let ly = TOP - uv.y * (TOP - CUT);
                let axis = h.p(0.0, ly, 0.0);
                let dir = Vec3::new(theta.sin(), 0.0, -theta.cos());
                let mut r = 0.16 * h.hs;
                let mut hit = false;
                for _ in 0..96 {
                    let d = sdf(axis + dir * r);
                    if d < 2e-5 {
                        hit = true;
                        break;
                    }
                    r -= (d / lip).max(1e-4);
                    if r < 0.0 {
                        break;
                    }
                }
                if !hit {
                    row.push(base);
                    continue;
                }
                let pw = axis + dir * r.max(0.0);
                let q = h.local(pw);
                // Features are painted where they sit on the sculpt, before the outline's stretch.
                let qs = h.to_sculpt(q);
                let qa = Vec3::new(qs.x.abs(), qs.y, qs.z);
                let painted = paint_point(
                    fp,
                    &h,
                    pw,
                    qa,
                    base,
                    &sdf,
                    &lips_c,
                    &beard_c,
                    (oc, ow, oh, tilt),
                    beard_amt,
                    lip_col,
                    brow_col,
                );
                row.push(match fp.portrait {
                    Some(pt) => pt.apply(&h, q, painted),
                    None => painted,
                });
            }
            row
        })
        .collect();
    rows.into_iter().flatten().collect()
}

#[allow(clippy::too_many_arguments)]
fn paint_point(
    fp: &FacePaint,
    h: &Head,
    pw: Vec3,
    qa: Vec3,
    base: Vec3,
    sdf: &impl Fn(Vec3) -> f32,
    lips_c: &Compiled,
    beard_c: &Compiled,
    (oc, ow, oh, tilt): (Vec3, f32, f32, f32),
    beard_amt: f32,
    lip_col: Vec3,
    brow_col: Vec3,
) -> Vec3 {
    let hs = h.hs;
    let eps = 4e-4 * hs;
    let nrm = Vec3::new(
        sdf(pw + Vec3::X * eps) - sdf(pw - Vec3::X * eps),
        sdf(pw + Vec3::Y * eps) - sdf(pw - Vec3::Y * eps),
        sdf(pw + Vec3::Z * eps) - sdf(pw - Vec3::Z * eps),
    )
    .normalize_or(Vec3::Z);
    // Ambient occlusion from the field: how much the surface is hemmed in nearby.
    let mut occ = 0.0;
    for i in 1..=5 {
        let dd = 0.0028 * hs * i as f32;
        occ += (dd - sdf(pw + nrm * dd)).max(0.0) / dd * 0.5f32.powi(i);
    }
    let ao = (1.0 - occ * 1.4).clamp(0.35, 1.0);
    // Skin tone variation: the skin's own colour leads, the brushwork rides on it.
    let mut c = fp.tone.lerp(base, 0.8);
    let warm = Vec3::new(1.12, 0.86, 0.82);
    let d2 = |a: Vec3| (qa - a).length_squared();
    // Cheeks, nose and ears flush; the forehead is a touch paler and yellower. A portrait
    // brings its own flush, so ours is halved under one rather than doubled.
    let flush = if fp.portrait.is_some() { 0.5 } else { 1.0 };
    let blush = (gauss(d2(Vec3::new(0.043, -0.06, -0.074)), 0.016) * (0.38 + 0.12 * h.fem)
        + gauss(d2(Vec3::new(0.0, -0.074, -0.112)), 0.01) * 0.45
        + gauss(d2(Vec3::new(0.074, -0.04, 0.012)), 0.016) * 0.45)
        * flush;
    c *= Vec3::ONE.lerp(warm, blush.min(1.0));
    c *= Vec3::ONE.lerp(Vec3::new(1.05, 1.04, 0.98), gauss(d2(Vec3::new(0.0, 0.035, -0.09)), 0.03) * 0.6);
    // Lids and the orbit: the upper lid darker and cooler, the tear trough a little shadowed.
    let le = qa - (EYE + oc);
    let rot = Quat::from_rotation_z(-tilt.to_radians());
    let lq = rot * le;
    let ell_e = ((lq.x / ow).powi(2) + (lq.y / oh).powi(2)).sqrt();
    let near_eye = (qa - EYE).length() < 0.022 && qa.z < EYE.z;
    if near_eye {
        if lq.y > 0.0 {
            let lid = 1.0 - smooth(1.0, 2.6, ell_e);
            c *= Vec3::ONE.lerp(Vec3::new(0.8, 0.68, 0.68), lid * 0.8);
            // The lash line: a dark, slightly soft edge at the opening.
            let lash = (1.0 - smooth(1.0, 1.32, ell_e)) * smooth(0.6, 1.0, ell_e);
            c = c.lerp(fp.hair * 0.6, lash * 0.92);
        } else {
            let under = 1.0 - smooth(1.0, 2.2, ell_e);
            c *= Vec3::ONE.lerp(Vec3::new(0.9, 0.84, 0.86), under * 0.45);
            let lash = (1.0 - smooth(1.0, 1.18, ell_e)) * smooth(0.7, 1.0, ell_e);
            c = c.lerp(fp.hair * 0.8 + fp.tone * 0.2, lash * 0.45);
        }
        if ell_e < 1.0 {
            c *= 0.7; // inside the lids, in the eye's shadow (also the lid's edge when it closes)
        }
    }
    // Lips: their own colour with a soft border; the upper lip, facing down, a shade darker.
    let dl = lips_c.sdf.dist(pw);
    let lip = 1.0 - smooth(-0.0004 * hs, 0.0012 * hs, dl);
    if lip > 0.0 {
        let lc = if qa.y > h.fy(MOUTH_Y) { lip_col * 0.86 } else { lip_col * 1.04 };
        c = c.lerp(lc, lip * 0.9);
    }
    // The mouth line and its corners.
    let mw = h.shape.mouth_w();
    let ml = ((qa.y - h.fy(MOUTH_Y)).abs() / 0.0011).min(1.0 + (qa.x / (0.0235 * mw) - 1.0).max(0.0) * 6.0);
    if qa.x < 0.026 * mw && qa.z < -0.085 {
        c = c.lerp(fp.tone * Vec3::new(0.3, 0.12, 0.1), (1.0 - smooth(0.4, 1.0, ml)) * 0.85);
    }
    // Brows in hair-coloured strokes running up and out.
    let fem = h.fem;
    let brow_pts = [
        Vec3::new(0.011, -0.0115 + 0.002 * fem, -0.0915),
        Vec3::new(0.031, -0.0072 + 0.003 * fem, -0.0885),
        Vec3::new(0.051, -0.0118 + 0.001 * fem, -0.0775),
    ];
    let (s, t) = polyline(qa, &brow_pts);
    let half = (0.0047 - 0.0022 * s) * (1.0 - 0.42 * fem);
    if t < half * 1.4 {
        let streak = 0.55
            + 0.45 * (fbm3(Vec3::new(s * 26.0, t / half * 1.5, 0.3) * Vec3::new(1.0, 1.0, 1.0), 2, 31) * 0.5 + 0.5);
        let m = (1.0 - smooth(half * 0.55, half * 1.3, t)) * streak * (1.0 - smooth(0.85, 1.05, s) * 0.6);
        c = c.lerp(brow_col, m.clamp(0.0, 0.95));
    }
    // A man's beard shadow (and the base of a short beard).
    if beard_amt > 0.0 {
        let db = beard_c.sdf.dist(pw) / hs + beard_ragged(qa);
        // Down to the jaw's underside, never onto the throat.
        let under = h.dy(-0.145);
        // It thins over a centimetre past the hair, so the beard grows out of the skin.
        let mb = (1.0 - smooth(-0.004, 0.0075, db)) * smooth(-0.152 + under, -0.138 + under, qa.y);
        if mb > 0.0 {
            let stub = 0.75 + 0.25 * fbm3(qa * 900.0, 2, 77);
            let shadow = c * Vec3::new(0.62, 0.6, 0.64) * 0.6 + fp.hair * 0.4;
            c = c.lerp(shadow, mb * beard_amt * stub);
        }
    }
    // The scalp under the hair takes the hair's colour, so the hairline is soft and fine
    // rather than the cut edge of a cap.
    if fp.scalp {
        let sc = crate::hair::scalp(qa, h.fem, h.old);
        if sc > 0.0 {
            let strands = 0.7 + 0.3 * fbm3(Vec3::new(qa.x * 900.0, qa.y * 120.0, qa.z * 900.0), 2, 19);
            c = c.lerp(fp.hair * 0.85 + c * 0.12, (sc * strands).clamp(0.0, 0.95));
        }
    }
    // Fine mottling so the skin never reads as plastic.
    let mott = fbm3(pw * (420.0 / hs), 3, 5) * 0.035;
    c *= 1.0 + mott;
    let c = c * Vec3::splat(ao).lerp(Vec3::ONE, 0.15) * Vec3::new(1.0, 0.97, 0.95).lerp(Vec3::ONE, ao);
    // Toward the neck cut the face fades into the body's own skin texture, so the seam between
    // the two meshes doesn't show.
    c.lerp(base, smooth((-0.135 + h.dy(-0.135)).max(-0.15), -0.16, qa.y)).min(Vec3::splat(0.92))
}

/// Closest point on a polyline: (fraction along it 0..1, distance from it).
fn polyline(p: Vec3, pts: &[Vec3]) -> (f32, f32) {
    let total: f32 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
    let (mut best, mut best_s, mut acc) = (f32::INFINITY, 0.0, 0.0);
    for w in pts.windows(2) {
        let ab = w[1] - w[0];
        let l = ab.length();
        let u = ((p - w[0]).dot(ab) / (l * l)).clamp(0.0, 1.0);
        let d = (p - (w[0] + ab * u)).length();
        if d < best {
            best = d;
            best_s = (acc + u * l) / total;
        }
        acc += l;
    }
    (best_s, best)
}

// ----- Blend shapes -----

/// The face's blend shapes, in the order they are written to the GLB.
pub const MORPHS: [&str; 7] = ["blink", "smile", "wonder", "sorrow", "speak_a", "speak_o", "look_down"];

/// Displacement of a model-space point `p` (bind pose) for one blend shape at full weight.
/// Shapes are fields over the head, so skin, beard and brows (painted on the skin) all move
/// together wherever they are.
pub fn morph_delta(h: &Head, name: &str, p: Vec3) -> Vec3 {
    let q = h.local(p);
    let sx = if q.x < 0.0 { -1.0 } else { 1.0 };
    let qa = Vec3::new(q.x.abs(), q.y, q.z);
    let mirror = |v: Vec3| Vec3::new(v.x * sx, v.y, v.z) * h.hs;
    let (oc, ow, oh, tilt) = h.opening();
    // Lids: rotate about the eye's horizontal axis, strongest at the opening.
    let lid = |upper_deg: f32, lower_deg: f32| -> Vec3 {
        let l = qa - EYE;
        if l.length() > 0.021 || l.z > 0.004 {
            return Vec3::ZERO;
        }
        let lq = Quat::from_rotation_z(-tilt.to_radians()) * (qa - (EYE + oc));
        let ee = ((lq.x / ow).powi(2) + (lq.y / oh).powi(2)).sqrt();
        let w = (1.0 - smooth(0.9, 2.3, ee)) * (1.0 - smooth(0.016, 0.021, l.length()));
        let deg = if lq.y > 0.0 { upper_deg } else { lower_deg };
        if w <= 0.0 || deg == 0.0 {
            return Vec3::ZERO;
        }
        let rotated = Quat::from_rotation_x((deg * w).to_radians()) * l;
        mirror(rotated - l)
    };
    // The jaw: rotate the lower face about the hinge under the ears.
    let jaw = |deg: f32| -> Vec3 {
        let hinge = Vec3::new(0.0, -0.045, 0.004);
        // Below a line from the mouth corner back to the hinge, fading down the neck.
        let my = h.fy(MOUTH_Y);
        let line = my + (qa.z + 0.092) / (0.004 + 0.092) * (-0.045 - my);
        let w = (1.0 - smooth(-0.0012, 0.0012, qa.y - line))
            * (1.0 - smooth(-0.15, -0.175, qa.y))
            * (1.0 - smooth(0.0, 0.03, qa.z));
        let l = qa - hinge;
        let rotated = Quat::from_rotation_x(-(deg * w).to_radians()) * l;
        mirror(rotated - l)
    };
    let g = |c: Vec3, s: f32| gauss((qa - c).length_squared(), s);
    let my = h.fy(MOUTH_Y);
    let mw = h.shape.mouth_w();
    let corner = Vec3::new(0.0233 * mw, my, -0.0897);
    let lipzone = g(Vec3::new(0.0, my, -0.1), 0.012) * (1.0 - smooth(0.024 * mw, 0.032 * mw, qa.x));
    match name {
        "blink" => lid(-40.0, 9.0),
        "look_down" => lid(-14.0, -4.0),
        "smile" => {
            let gc = g(corner, 0.011);
            let cheek = g(Vec3::new(0.036, -0.066, -0.074), 0.015);
            mirror(Vec3::new(0.0042, 0.0046, 0.0028) * gc + Vec3::new(0.0006, 0.0028, -0.0012) * cheek)
                + mirror(Vec3::new(qa.x * 0.08, 0.0, 0.0) * lipzone)
                + lid(-6.0, 10.0)
        }
        "wonder" => {
            let brow = g(Vec3::new(0.03, -0.01, -0.087), 0.016) * smooth(EYE.y + 0.004, EYE.y + 0.012, qa.y);
            mirror(Vec3::new(0.0, 0.0042, 0.0) * brow) + lid(9.0, -3.0) + jaw(6.0)
        }
        "sorrow" => {
            let inner = g(Vec3::new(0.012, -0.012, -0.092), 0.009) * smooth(EYE.y + 0.003, EYE.y + 0.01, qa.y);
            let outer = g(Vec3::new(0.05, -0.012, -0.078), 0.009) * smooth(EYE.y + 0.003, EYE.y + 0.01, qa.y);
            let gc = g(corner, 0.009);
            let chin = g(Vec3::new(0.0, -0.125, -0.09), 0.012);
            mirror(Vec3::new(-0.0018, 0.0042, -0.0004) * inner + Vec3::new(0.0, -0.0016, 0.0) * outer)
                + mirror(Vec3::new(-0.0008, -0.0032, 0.001) * gc + Vec3::new(0.0, 0.0018, -0.0012) * chin)
                + lid(-8.0, 3.0)
        }
        "speak_a" => {
            jaw(9.0) + mirror(Vec3::new(0.0, 0.0012, -0.0004) * lipzone * smooth(my - 0.001, my + 0.003, qa.y))
        }
        "speak_o" => {
            let pucker = lipzone * 1.3;
            jaw(5.0) + mirror(Vec3::new(-qa.x * 0.28, 0.0, -0.0042) * pucker.min(1.0))
        }
        _ => Vec3::ZERO,
    }
}

/// All blend shapes for a mesh, as position deltas per vertex (empty lists for shapes that
/// don't touch it, so untouched parts cost nothing in the file).
pub fn morphs_for(h: &Head, m: &MeshData) -> Vec<Vec<[f32; 3]>> {
    MORPHS
        .iter()
        .map(|name| {
            let d: Vec<[f32; 3]> =
                m.positions.iter().map(|p| morph_delta(h, name, Vec3::from_array(*p)).to_array()).collect();
            if d.iter().all(|v| v.iter().all(|x| x.abs() < 1e-7)) { Vec::new() } else { d }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head() -> Head {
        let p: crate::humanoid::HumanoidParams = serde_json::from_value(serde_json::json!({"name": "t"})).unwrap();
        Head::new(&Rig::new(&p))
    }

    #[test]
    fn affine_maps_the_landmarks() {
        let src = [[0.03, -0.03], [-0.03, -0.03], [0.0, -0.1]];
        let dst = [[40.0, 50.0], [60.0, 50.0], [50.0, 80.0]];
        let m = affine(src, dst).unwrap();
        for (s, d) in src.iter().zip(&dst) {
            let u = m[0] * s[0] + m[1] * s[1] + m[2];
            let v = m[3] * s[0] + m[4] * s[1] + m[5];
            assert!((u - d[0]).abs() < 1e-3 && (v - d[1]).abs() < 1e-3, "{s:?} -> ({u}, {v}), want {d:?}");
        }
        assert!(affine([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dst).is_none(), "collinear landmarks are refused");
    }

    #[test]
    fn fit_recovers_a_known_shape() {
        for (sex, truth) in [
            (
                0.0,
                FaceShape {
                    face_length: 0.4,
                    chin: -0.3,
                    cheekbones: 0.5,
                    cheeks: 0.6,
                    jaw: -0.4,
                    nose_width: 0.3,
                    nose_length: -0.5,
                    mouth_width: 0.4,
                    lips: 0.7,
                    eyes: -0.3,
                },
            ),
            (1.0, FaceShape { cheekbones: -0.3, cheeks: 0.8, jaw: 0.7, lips: -0.4, eyes: 0.5, ..Default::default() }),
        ] {
            let p: crate::humanoid::HumanoidParams =
                serde_json::from_value(serde_json::json!({"name": "t", "sex": sex})).unwrap();
            let plain = Head::new(&Rig::new(&p));
            let shaped = Head { shape: truth, ..plain };
            // The shaped sculpt's landmarks, photographed: eyes 200 px apart, the head tilted 2°.
            let a = 2f32.to_radians();
            let u = Vec2::new(a.cos(), a.sin());
            let el = Vec2::new(300.0, 400.0);
            let fr = Frame::new(&shaped, [el, el + u * 200.0]);
            let m = SculptMarks::new(&shaped).unwrap();
            let im = |q: Vec2| fr.to_image(q);
            let pair = |p: [Vec2; 2]| Some(p.map(im));
            let lm = Landmarks {
                eyes: [el, el + u * 200.0],
                mouth: im(Vec2::new(0.0, shaped.fy(MOUTH_Y))),
                cheekbones: pair(m.cheekbones),
                cheeks: pair(m.cheeks),
                jaw: pair(m.jaw),
                chin: Some(im(m.chin)),
                nose: pair(m.nose),
                mouth_corners: pair(m.mouth_corners),
                lips: pair(m.lips),
                eye_corners: Some(m.eye_corners.map(im)),
            };
            let (fit, notes) = fit_shape(&plain, &lm, FaceShape::default(), &[]).unwrap();
            assert!(notes.is_empty(), "{notes:?}");
            let (mut a, mut b) = (fit, truth);
            for n in FaceShape::NAMES {
                let (x, y) = (*a.get_mut(n).unwrap(), *b.get_mut(n).unwrap());
                assert!((x - y).abs() < 0.1, "sex {sex}: {n} fit {x:.3}, truth {y:.3}\n{fit:?}");
            }
            // A fixed control keeps its value, and an impossible jaw clamps with a note.
            let mut wide = lm.clone();
            wide.jaw = Some([im(Vec2::new(0.09, m.jaw[0].y)), im(Vec2::new(-0.09, m.jaw[0].y))]);
            let start = FaceShape { lips: 0.25, ..Default::default() };
            let (fit, notes) = fit_shape(&plain, &wide, start, &["lips".into()]).unwrap();
            assert_eq!(fit.lips, 0.25);
            assert_eq!(fit.jaw, 1.0);
            assert!(notes.iter().any(|n| n.contains("jaw")), "{notes:?}");
        }
    }

    #[test]
    fn shape_moves_the_sculpt() {
        let plain = head();
        let wide = Head { shape: FaceShape { jaw: 1.0, cheekbones: 1.0, ..Default::default() }, ..plain };
        let (a, b) = (Probe::new(&plain).unwrap(), Probe::new(&wide).unwrap());
        let jy = plain.fy(SculptMarks::JAW_Y);
        assert!(b.half_width(jy).unwrap() > a.half_width(jy).unwrap() + 0.006);
        let long = Head { shape: FaceShape { face_length: 1.0, chin: 1.0, ..Default::default() }, ..plain };
        assert!(Probe::new(&long).unwrap().chin().unwrap() < a.chin().unwrap() - 0.01);
        assert!(long.fy(CHIN_Y) > CUT, "the longest chin stays above the neck cut");
    }

    #[test]
    fn portrait_draws_on_the_front_only() {
        // A flat mid-grey painting with dark eyes at the landmarks.
        let (w, hgt) = (128u32, 160u32);
        let (eyes, mouth) = ([[0.38, 0.42], [0.62, 0.42]], [0.5, 0.7]);
        let rgb: Vec<Vec3> = (0..w * hgt)
            .map(|i| {
                let (x, y) = ((i % w) as f32 / w as f32, (i / w) as f32 / hgt as f32);
                let near = eyes.iter().any(|e| (x - e[0]).hypot((y - e[1]) * hgt as f32 / w as f32) < 0.03);
                if near { Vec3::splat(0.03) } else { Vec3::splat(0.3) }
            })
            .collect();
        let h = head();
        let pt = Portrait::new(&h, rgb, w, hgt, eyes, mouth, 1.0, 0.0).unwrap();
        let skin = Vec3::new(0.5, 0.3, 0.2);
        // The figure's right eye (+X) is the viewer's left.
        let eye = Vec3::new(EYE.x, h.fy(EYE.y), -0.09);
        let cheek = Vec3::new(0.035, h.fy(-0.065), -0.085);
        let side = Vec3::new(0.08, h.fy(-0.03), 0.0);
        let at = |q: Vec3| pt.apply(&h, q, skin);
        assert!(at(eye).x < skin.x * 0.6, "the painted eye darkens the eye: {:?}", at(eye));
        assert!((at(cheek) - skin).length() < 0.06, "flat paint leaves the cheek near its tone: {:?}", at(cheek));
        assert_eq!(at(side), skin, "the side of the head keeps the procedural paint");
        // A warm painting's cast doesn't carry over at full colour: the face keeps its own tone.
        let warm =
            Portrait::new(&h, vec![Vec3::new(0.6, 0.25, 0.08); (w * hgt) as usize], w, hgt, eyes, mouth, 1.0, 1.0)
                .unwrap();
        let c = warm.apply(&h, cheek, skin);
        assert!((c - skin).length() < 0.02, "the cast is divided out: {c:?}");
        // Bad landmarks are refused with a reason.
        let err = Portrait::new(&h, vec![Vec3::ZERO; 256], 16, 16, [eyes[1], eyes[0]], mouth, 1.0, 0.0);
        assert!(err.is_err());
    }
}
