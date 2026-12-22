//! `forge.humanoid`: a parametric, rigged, clothed human figure.
//!
//! The body is sculpted as a signed distance field — anatomical masses (ribcage, pectorals,
//! deltoids, quadriceps, calves) smooth-unioned so they read as one living surface — then
//! meshed, decimated and skinned to a standard skeleton. The head (`face`) is meshed on a finer
//! grid with a painted face texture and blend shapes; hair and beards (`hair`) are sculpted
//! volumes of locks. Garments are offset shells of the same field, so nothing is hollow and the
//! rig is right by construction.
//!
//! Conventions (shared with `motion` and the animator):
//! - Y up, the figure faces -Z, its right side is +X. Meters.
//! - The bind pose has every bone unrotated, so every bone's local axes are the model axes. A +X
//!   rotation swings a hanging limb forward and tips an upright bone backward. Clip rotations are
//!   absolute local rotations in those axes.
//! - The mesh is bound in an A-pose: arms 40° out from the sides, palms facing the thighs. The
//!   file's rest pose (what an unanimated renderer shows) is `rest_pose`, idle by default.

use crate::glb::{Asset, compute_inverse_binds};
use crate::mesher::{box_uvs, compact, decimate, mesh_sdf};
use crate::model::AssetBuilder;
use crate::sdf::{Compiled, Field, Kind, MaterialSpec, Node};
use anyhow::{Context, Result, bail};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use velay_core::Transform;
use velay_core::mesh::{Bone, MeshData, Skeleton};

/// Arm angle from the body's side in the rest pose.
pub const A_POSE_DEG: f32 = 40.0;

/// The standard skeleton's bone names, parents first. Left is -X.
pub const BONES: [(&str, Option<usize>); 21] = [
    ("hips", None),
    ("spine", Some(0)),
    ("chest", Some(1)),
    ("neck", Some(2)),
    ("head", Some(3)),
    ("shoulder_l", Some(2)),
    ("upper_arm_l", Some(5)),
    ("lower_arm_l", Some(6)),
    ("hand_l", Some(7)),
    ("shoulder_r", Some(2)),
    ("upper_arm_r", Some(9)),
    ("lower_arm_r", Some(10)),
    ("hand_r", Some(11)),
    ("thigh_l", Some(0)),
    ("shin_l", Some(13)),
    ("foot_l", Some(14)),
    ("toes_l", Some(15)),
    ("thigh_r", Some(0)),
    ("shin_r", Some(17)),
    ("foot_r", Some(18)),
    ("toes_r", Some(19)),
];

/// Index of a standard bone by name.
pub fn bone(name: &str) -> usize {
    BONES.iter().position(|(n, _)| *n == name).unwrap_or_else(|| panic!("no standard bone {name}"))
}

fn d_height() -> f32 {
    1.78
}
fn d_half() -> f32 {
    0.5
}
fn d_age() -> f32 {
    30.0
}
fn d_one() -> f32 {
    1.0
}
fn d_budget() -> u32 {
    24000
}
fn d_detail() -> String {
    "medium".into()
}
fn d_true() -> bool {
    true
}

/// Hair and beard.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HairSpec {
    /// `none`, `short`, `curly` (packed spiral locks), `wavy` (to the jaw), `long` (past the
    /// shoulders, parted in the middle).
    pub style: String,
    /// `none`, `short`, `full`.
    pub beard: String,
    /// Linear RGB; defaults to a warm near-black brown (greying with age).
    pub color: Option<[f32; 3]>,
}

impl Default for HairSpec {
    fn default() -> Self {
        HairSpec { style: "short".into(), beard: "none".into(), color: None }
    }
}

/// One clothing layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Garment {
    /// `robe` (shoulders to ankles, sleeves), `tunic` (to the knee, short sleeves),
    /// `loincloth`, `cloak` (from the shoulders down the back).
    pub kind: String,
    /// Linear RGB.
    #[serde(default)]
    pub color: Option<[f32; 3]>,
    /// Hem height as a fraction of body height (robe default 0.06, tunic 0.32, cloak 0.12).
    #[serde(default)]
    pub hem: Option<f32>,
    /// Sleeve length 0..1 of the arm (robe default 0.75, tunic 0.25, 0 = sleeveless).
    #[serde(default)]
    pub sleeves: Option<f32>,
    /// Add a belt (robe/tunic; default true).
    #[serde(default)]
    pub belt: Option<bool>,
    /// Texture preset for the cloth (`wool`, `linen`, ...); defaults from the color.
    #[serde(default)]
    pub texture: Option<String>,
}

/// `forge.humanoid` params.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanoidParams {
    pub name: String,
    /// Standing height in meters.
    #[serde(default = "d_height")]
    pub height: f32,
    /// 0 = male, 1 = female (in between blends the proportions). Also accepts "male"/"female".
    #[serde(default, deserialize_with = "de_sex")]
    pub sex: f32,
    /// 0 = slender, 0.5 = athletic, 1 = heavy.
    #[serde(default = "d_half")]
    pub build: f32,
    /// Muscle definition 0..1.
    #[serde(default = "d_half")]
    pub muscle: f32,
    /// Years. Above ~50 the hair greys and the figure thins.
    #[serde(default = "d_age")]
    pub age: f32,
    /// Head size multiplier (1 = about 7.7 heads tall).
    #[serde(default = "d_one")]
    pub head_size: f32,
    /// Skin tone: a preset (`red_earth`, `olive`, `umber`, `deep`, `fair`) or linear RGB.
    #[serde(default)]
    pub skin: Option<Value>,
    #[serde(default)]
    pub hair: HairSpec,
    #[serde(default)]
    pub clothing: Vec<Garment>,
    /// `low` (fast, ~8 mm voxels), `medium` (~5 mm), `high` (~3.5 mm).
    #[serde(default = "d_detail")]
    pub detail: String,
    #[serde(default = "d_budget")]
    pub triangle_budget: u32,
    /// Painterly textures on skin, hair and cloth.
    #[serde(default = "d_true")]
    pub textures: bool,
    /// Motion settings for the generated clips.
    #[serde(default)]
    pub motion: crate::motion::MotionParams,
    /// Iris colour, linear RGB (default a warm dark brown).
    #[serde(default)]
    pub eyes: Option<[f32; 3]>,
    /// The pose the file rests in when nothing animates it: `idle` (default; the first frame
    /// of the idle clip, arms down) or `a_pose` (the bind pose the mesh is sculpted in).
    #[serde(default = "d_idle")]
    pub rest_pose: String,
    /// A painted, frontal portrait laid over the face (the hero face tier). Needs a project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub portrait: Option<PortraitSpec>,
    /// Face shape (`crate::face::FaceShape` fields, each -1..1, 0 = the sculpt for this sex and
    /// age). With a portrait's shape landmarks the fit sets the rest; values given here win.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face: Option<Value>,
}

fn d_idle() -> String {
    "idle".into()
}

/// `portrait`: a painted head (any project PNG or JPEG, frontal, eyes level: a commission, a scan
/// or any image model's output) whose drawing and colour are
/// laid over the sculpted face. Its own light is divided out; the engine's light models the face.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortraitSpec {
    /// Project path of the PNG.
    pub image: String,
    /// Eye centres as image fractions (x right, y down), the viewer's left eye first.
    pub eyes: [[f32; 2]; 2],
    /// The centre of the lip line, as an image fraction.
    pub mouth: [f32; 2],
    /// How much of the painting's drawing comes through, 0..1.
    #[serde(default = "d_portrait_strength")]
    pub strength: f32,
    /// How much of its colour, 0..1 (0 keeps the skin tone and takes only the drawing).
    #[serde(default = "d_half")]
    pub color: f32,
    /// Shape landmarks, all optional image fractions with the viewer's left first. Given any of
    /// them, the face's shape is fitted to the portrait (`face_length` from the mouth, the rest
    /// from their own points); `face` values set by hand win.
    /// The face's edge at its widest across the cheekbones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cheekbones: Option<[[f32; 2]; 2]>,
    /// The face's edge level with the bottom of the nose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cheeks: Option<[[f32; 2]; 2]>,
    /// The angles of the jaw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jaw: Option<[[f32; 2]; 2]>,
    /// The bottom of the chin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chin: Option<[f32; 2]>,
    /// The outer edges of the nostril wings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nose: Option<[[f32; 2]; 2]>,
    /// The corners of the mouth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mouth_corners: Option<[[f32; 2]; 2]>,
    /// The top edge of the upper lip and the bottom edge of the lower lip, at the centre.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lips: Option<[[f32; 2]; 2]>,
    /// The viewer's left eye's outer then inner corner, then the right eye's inner then outer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eye_corners: Option<[[f32; 2]; 4]>,
}

impl PortraitSpec {
    /// Whether any shape landmark is given (and so the shape is fitted).
    pub fn fits_shape(&self) -> bool {
        self.cheekbones.is_some()
            || self.cheeks.is_some()
            || self.jaw.is_some()
            || self.chin.is_some()
            || self.nose.is_some()
            || self.mouth_corners.is_some()
            || self.lips.is_some()
            || self.eye_corners.is_some()
    }
    /// The landmarks in pixels of a `w × h` image.
    pub fn landmarks(&self, w: u32, h: u32) -> crate::face::Landmarks {
        use glam::Vec2;
        let px = |f: [f32; 2]| Vec2::new(f[0] * w as f32, f[1] * h as f32);
        let pair = |p: Option<[[f32; 2]; 2]>| p.map(|p| p.map(px));
        crate::face::Landmarks {
            eyes: self.eyes.map(px),
            mouth: px(self.mouth),
            cheekbones: pair(self.cheekbones),
            cheeks: pair(self.cheeks),
            jaw: pair(self.jaw),
            chin: self.chin.map(px),
            nose: pair(self.nose),
            mouth_corners: pair(self.mouth_corners),
            lips: pair(self.lips),
            eye_corners: self.eye_corners.map(|c| c.map(px)),
        }
    }
}

/// The face's shape for a figure: the `face` values set by hand, and with a portrait's shape
/// landmarks, the fit for every control not set by hand. Returns the shape and the fit's notes.
pub fn resolve_face(
    p: &HumanoidParams,
    head: &crate::face::Head,
    project_root: Option<&Path>,
) -> Result<(crate::face::FaceShape, Vec<String>)> {
    let (given, fixed) = match &p.face {
        None => (crate::face::FaceShape::default(), Vec::new()),
        Some(v) => {
            let keys = v
                .as_object()
                .context("face must be an object of shape values, e.g. {\"jaw\": 0.3, \"lips\": 0.5}")?
                .keys()
                .cloned()
                .collect();
            let s: crate::face::FaceShape = serde_json::from_value(v.clone()).context("face (each value -1..1)")?;
            (s.clamped(), keys)
        }
    };
    let Some(spec) = p.portrait.as_ref().filter(|s| s.fits_shape()) else {
        return Ok((given, Vec::new()));
    };
    let root = project_root.context("portrait needs a project (its image is a project path)")?;
    let (w, h) = image::image_dimensions(root.join(&spec.image))
        .with_context(|| format!("no readable portrait image at {:?} in the project", spec.image))?;
    crate::face::fit_shape(&crate::face::Head { shape: given, ..*head }, &spec.landmarks(w, h), given, &fixed)
}

fn d_portrait_strength() -> f32 {
    0.85
}

/// `forge.portrait_check`: draws the landmarks and the face region a portrait would paint onto
/// the image, so an agent or person can see whether the eyes and mouth are placed right before
/// forging. Works for any project image: a commission, a scan, or any image model's output.
pub fn portrait_check(params: &Value, project_root: Option<&Path>) -> Result<Value> {
    use base64::Engine as _;
    let spec: PortraitSpec = serde_json::from_value(params.clone())
        .context("portrait_check needs {image, eyes: [[x, y], [x, y]], mouth: [x, y]} (image fractions)")?;
    let mut hp = json!({"name": "portrait_check", "portrait": params});
    for k in ["sex", "age", "face"] {
        if let Some(v) = params.get(k) {
            hp[k] = v.clone();
        }
    }
    let hp: HumanoidParams = serde_json::from_value(hp)?;
    let mut rig = Rig::new(&hp);
    let (shape, fit_notes) = resolve_face(&hp, &crate::face::Head::new(&rig), project_root)?;
    rig.face = shape;
    let head = crate::face::Head::new(&rig);
    let root = project_root.context("portrait_check needs a project (the image is a project path)")?;
    let bytes = std::fs::read(root.join(&spec.image))
        .with_context(|| format!("no image at {:?} in the project", spec.image))?;
    let mut img = image::load_from_memory(&bytes)
        .with_context(|| format!("{:?} is not a readable image", spec.image))?
        .to_rgba8();
    let pt = load_portrait(&spec, &head, project_root)?;
    let (w, h) = img.dimensions();
    let mut notes: Vec<String> = Vec::new();
    let [el, er] = spec.eyes.map(|e| [e[0] * w as f32, e[1] * h as f32]);
    let tilt = (er[1] - el[1]).atan2(er[0] - el[0]).to_degrees();
    if tilt.abs() > 3.0 {
        notes.push(format!("the eye line tilts {tilt:.1} degrees; rotate the image level or check the eye points"));
    }
    let span = (er[0] - el[0]).hypot(er[1] - el[1]) / w as f32;
    if span < 0.1 {
        notes.push(format!(
            "the eyes span only {:.0}% of the width; crop closer to the face for more detail",
            span * 100.0
        ));
    }
    let outline = crate::face::Portrait::region_outline(&head, 180);
    let outside = outline
        .iter()
        .map(|q| pt.to_image(q[0], q[1]))
        .filter(|p| p[0] < 0.0 || p[1] < 0.0 || p[0] >= w as f32 || p[1] >= h as f32)
        .count();
    if outside > 0 {
        notes.push("the painted face region runs off the image; give the portrait more margin around the face".into());
    }
    // Draw: the region outline (amber dots), the eye line, crosshairs on the landmarks.
    let thick = (w.max(h) / 400).max(1) as i32;
    let dot = |img: &mut image::RgbaImage, x: f32, y: f32, c: [u8; 4]| {
        for dy in -thick..=thick {
            for dx in -thick..=thick {
                let (px, py) = (x as i32 + dx, y as i32 + dy);
                if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                    img.put_pixel(px as u32, py as u32, image::Rgba(c));
                }
            }
        }
    };
    for q in &outline {
        let p = pt.to_image(q[0], q[1]);
        dot(&mut img, p[0], p[1], [255, 180, 60, 255]);
    }
    let cross = (w.max(h) as f32) * 0.02;
    let mo = [spec.mouth[0] * w as f32, spec.mouth[1] * h as f32];
    for (p, c) in [(el, [80, 255, 120, 255]), (er, [80, 255, 120, 255]), (mo, [255, 90, 200, 255])] {
        for i in -20..=20 {
            let t = i as f32 / 20.0 * cross;
            dot(&mut img, p[0] + t, p[1], c);
            dot(&mut img, p[0], p[1] + t, c);
        }
    }
    for i in 0..=60 {
        let t = i as f32 / 60.0;
        dot(&mut img, el[0] + (er[0] - el[0]) * t, el[1] + (er[1] - el[1]) * t, [80, 255, 120, 160]);
    }
    // The sculpt as it will be forged, in the portrait's own proportions (the eyes-only frame):
    // its frontal outline and its landmarks in cyan, against the portrait's shape points in
    // yellow. Where they part, the fit couldn't follow (or a point is misplaced).
    let lm = spec.landmarks(w, h);
    let frame = crate::face::Frame::new(&head, lm.eyes);
    let marks = crate::face::SculptMarks::new(&head)?;
    for q in &marks.outline {
        let p = frame.to_image(*q);
        dot(&mut img, p.x, p.y, [60, 220, 255, 255]);
    }
    let small = cross * 0.5;
    let mark = |img: &mut image::RgbaImage, p: glam::Vec2, c: [u8; 4]| {
        for i in -10..=10 {
            let t = i as f32 / 10.0 * small;
            dot(img, p.x + t, p.y + t, c);
            dot(img, p.x + t, p.y - t, c);
        }
    };
    let ours: Vec<glam::Vec2> = [
        &marks.cheekbones[..],
        &marks.cheeks,
        &marks.jaw,
        &[marks.chin],
        &marks.nose,
        &marks.mouth_corners,
        &marks.lips,
        &marks.eye_corners,
    ]
    .concat();
    for q in ours {
        mark(&mut img, frame.to_image(q), [60, 220, 255, 255]);
    }
    let theirs: Vec<glam::Vec2> = [
        lm.cheekbones.map(|p| p.to_vec()),
        lm.cheeks.map(|p| p.to_vec()),
        lm.jaw.map(|p| p.to_vec()),
        lm.chin.map(|p| vec![p]),
        lm.nose.map(|p| p.to_vec()),
        lm.mouth_corners.map(|p| p.to_vec()),
        lm.lips.map(|p| p.to_vec()),
        lm.eye_corners.map(|p| p.to_vec()),
    ]
    .into_iter()
    .flatten()
    .flatten()
    .collect();
    for p in theirs {
        mark(&mut img, p, [255, 230, 60, 255]);
    }
    let skin_tone = sample_skin(&img_lin(&spec, project_root)?, w, h, &frame, &head);
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png)?;
    let round = |x: f32| (x * 1000.0).round() / 1000.0;
    let mut face = serde_json::to_value(shape)?;
    for v in face.as_object_mut().unwrap().values_mut() {
        *v = json!(round(v.as_f64().unwrap_or(0.0) as f32));
    }
    Ok(json!({
        "image": spec.image,
        "ok": notes.is_empty() && fit_notes.is_empty(),
        "notes": notes,
        "face": face,
        "fit_notes": fit_notes,
        "skin_sample": skin_tone.map(|c| c.to_array().map(round)),
        "eye_tilt_deg": (tilt * 10.0).round() / 10.0,
        "eye_span": (span * 1000.0).round() / 1000.0,
        "legend": "green crosses: eyes (the viewer's left first) and the eye line; pink cross: mouth; amber dots: the face region the portrait paints; yellow x: the portrait's shape points; cyan: the sculpt as it will be forged (its outline and the same points)",
        "images": [{"png_base64": base64::engine::general_purpose::STANDARD.encode(png.get_ref()), "width": w, "height": h}],
    }))
}

/// The portrait's skin colour (`face::skin_median`) brought to the `olive` preset's lit
/// lightness. It includes the painting's light and varnish, so it is a reference for `skin`,
/// not a measurement of it.
fn sample_skin(px: &[Vec3], w: u32, h: u32, frame: &crate::face::Frame, head: &crate::face::Head) -> Option<Vec3> {
    let lum = |c: Vec3| c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let r = (frame.to_image(glam::Vec2::new(0.006, 0.0)) - frame.to_image(glam::Vec2::ZERO)).length();
    let centres = crate::face::skin_patches(head).map(|q| frame.to_image(q));
    let c = crate::face::skin_median(px, w, h, &centres, r)?;
    let olive = Vec3::from_array(SKIN_TONES.iter().find(|(n, _)| *n == "olive").unwrap().1);
    Some((c * lum(olive) / lum(c).max(1e-4)).min(Vec3::splat(0.9)))
}

/// A project image as linear RGB pixels.
fn img_lin(spec: &PortraitSpec, project_root: Option<&Path>) -> Result<Vec<Vec3>> {
    Ok(read_linear(spec, project_root)?.0)
}

/// Reads a portrait from the project as linear RGB: (pixels, width, height).
fn read_linear(spec: &PortraitSpec, project_root: Option<&Path>) -> Result<(Vec<Vec3>, u32, u32)> {
    let root = project_root.context("portrait needs a project (its image is a project path)")?;
    let bytes = std::fs::read(root.join(&spec.image))
        .with_context(|| format!("no portrait image at {:?} in the project", spec.image))?;
    let img =
        image::load_from_memory(&bytes).with_context(|| format!("{:?} is not a readable image", spec.image))?.to_rgb8();
    let lin = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let px = img.pixels().map(|p| Vec3::new(lin(p[0]), lin(p[1]), lin(p[2]))).collect();
    Ok((px, img.width(), img.height()))
}

/// Loads a portrait from the project and aligns it to the head.
fn load_portrait(
    spec: &PortraitSpec,
    head: &crate::face::Head,
    project_root: Option<&Path>,
) -> Result<crate::face::Portrait> {
    let (px, w, h) = read_linear(spec, project_root)?;
    crate::face::Portrait::new(head, px, w, h, spec.eyes, spec.mouth, spec.strength, spec.color)
        .with_context(|| format!("portrait {:?}", spec.image))
}

fn de_sex<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum S {
        N(f32),
        S(String),
    }
    match S::deserialize(d)? {
        S::N(x) => Ok(x.clamp(0.0, 1.0)),
        S::S(s) => match s.as_str() {
            "male" | "m" | "man" => Ok(0.0),
            "female" | "f" | "woman" => Ok(1.0),
            other => Err(serde::de::Error::custom(format!("sex must be \"male\", \"female\" or 0..1, got {other:?}"))),
        },
    }
}

/// Skin tone presets, linear RGB (mid-value, lit).
pub const SKIN_TONES: &[(&str, [f32; 3])] = &[
    ("red_earth", [0.52, 0.25, 0.14]),
    ("olive", [0.5, 0.33, 0.2]),
    ("umber", [0.33, 0.17, 0.09]),
    ("deep", [0.2, 0.1, 0.055]),
    ("fair", [0.68, 0.45, 0.34]),
];

/// Joint positions in model space for a given body, plus the dimensions the sculpt uses.
#[derive(Clone, Debug)]
pub struct Rig {
    /// Uniform scale from the 1.78 m reference body.
    pub s: f32,
    pub fem: f32,
    pub build: f32,
    pub muscle: f32,
    pub age: f32,
    pub head_scale: f32,
    /// Head joint (skull base) and the cranium centre the face is built around.
    pub head_center: Vec3,
    pub joints: Vec<Vec3>,
    /// Bone tails (end of each bone's influence segment).
    pub tails: Vec<Vec3>,
    /// Typical flesh radius per bone, for weighting.
    pub radii: Vec<f32>,
    /// Unit direction of the rest arm (right side; left mirrors X).
    pub arm_dir: Vec3,
    /// The face's shape. `Rig::new` leaves it default; `build` sets it from `face` and the
    /// portrait's fit before anything is sculpted.
    pub face: crate::face::FaceShape,
}

impl Rig {
    pub fn new(p: &HumanoidParams) -> Rig {
        let s = (p.height / 1.78).clamp(0.3, 3.0);
        let f = p.sex.clamp(0.0, 1.0);
        let build = p.build.clamp(0.0, 1.0);
        let lerp = |a: f32, b: f32| a + (b - a) * f;
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z) * s;
        let shoulder_x = lerp(0.188, 0.166) * (0.94 + 0.12 * build);
        let hip_x = lerp(0.086, 0.094) * (0.95 + 0.1 * build);
        let a = A_POSE_DEG.to_radians();
        let arm_dir = Vec3::new(a.sin(), -a.cos(), 0.0);
        let upper_arm = 0.295 * s * lerp(1.0, 0.96);
        let fore_arm = 0.25 * s * lerp(1.0, 0.95);
        let hand = 0.185 * s * lerp(1.0, 0.92);

        let mut j = vec![Vec3::ZERO; BONES.len()];
        let mut t = vec![Vec3::ZERO; BONES.len()];
        j[bone("hips")] = v(0.0, 0.985, 0.01);
        j[bone("spine")] = v(0.0, 1.10, 0.02);
        j[bone("chest")] = v(0.0, 1.27, 0.015);
        j[bone("neck")] = v(0.0, 1.49, 0.03);
        j[bone("head")] = v(0.0, 1.605, 0.025);
        t[bone("hips")] = j[bone("spine")];
        t[bone("spine")] = j[bone("chest")];
        t[bone("chest")] = j[bone("neck")];
        t[bone("neck")] = j[bone("head")];
        t[bone("head")] = v(0.0, 1.74, 0.0);
        for (side, sx) in [("l", -1.0f32), ("r", 1.0)] {
            let m = Vec3::new(sx, 1.0, 1.0);
            let sh = v(0.035, 1.452, 0.0) * m;
            let ua = Vec3::new(shoulder_x * s, 1.448 * s, 0.012 * s) * m;
            let dir = arm_dir * m;
            let el = ua + dir * upper_arm;
            let wr = el + dir * fore_arm;
            j[bone(&format!("shoulder_{side}"))] = sh;
            t[bone(&format!("shoulder_{side}"))] = ua;
            j[bone(&format!("upper_arm_{side}"))] = ua;
            t[bone(&format!("upper_arm_{side}"))] = el;
            j[bone(&format!("lower_arm_{side}"))] = el;
            t[bone(&format!("lower_arm_{side}"))] = wr;
            j[bone(&format!("hand_{side}"))] = wr;
            t[bone(&format!("hand_{side}"))] = wr + dir * hand * 0.75;
            let hip = Vec3::new(hip_x * s, 0.93 * s, 0.005 * s) * m;
            let knee = Vec3::new((hip_x + 0.004) * s, 0.5 * s, -0.004 * s) * m;
            let ankle = Vec3::new((hip_x + 0.008) * s, 0.085 * s, 0.02 * s) * m;
            let ball = Vec3::new((hip_x + 0.012) * s, 0.022 * s, -0.118 * s * lerp(1.0, 0.92)) * m;
            let tip = Vec3::new((hip_x + 0.015) * s, 0.018 * s, -0.185 * s * lerp(1.0, 0.92)) * m;
            j[bone(&format!("thigh_{side}"))] = hip;
            t[bone(&format!("thigh_{side}"))] = knee;
            j[bone(&format!("shin_{side}"))] = knee;
            t[bone(&format!("shin_{side}"))] = ankle;
            j[bone(&format!("foot_{side}"))] = ankle;
            t[bone(&format!("foot_{side}"))] = ball;
            j[bone(&format!("toes_{side}"))] = ball;
            t[bone(&format!("toes_{side}"))] = tip;
        }
        let bw = 0.9 + 0.25 * build;
        let r = |name: &'static str, x: f32| (name, x * s * bw);
        let table = [
            r("hips", 0.13),
            r("spine", 0.12),
            r("chest", 0.13),
            r("neck", 0.055),
            r("head", 0.09),
            r("shoulder", 0.06),
            r("upper_arm", 0.048),
            r("lower_arm", 0.038),
            r("hand", 0.03),
            r("thigh", 0.075),
            r("shin", 0.05),
            r("foot", 0.035),
            r("toes", 0.025),
        ];
        let radii = BONES
            .iter()
            .map(|(n, _)| {
                let base = n.trim_end_matches("_l").trim_end_matches("_r");
                table.iter().find(|(k, _)| *k == base).map(|(_, x)| *x).unwrap()
            })
            .collect();
        let head_scale = p.head_size.clamp(0.7, 1.4) * s * lerp(1.0, 0.95);
        let head_center = j[bone("head")] + Vec3::new(0.0, 0.08, -0.012) * head_scale;
        Rig {
            s,
            fem: f,
            build,
            muscle: p.muscle.clamp(0.0, 1.0),
            age: p.age.clamp(1.0, 120.0),
            head_scale,
            head_center,
            joints: j,
            tails: t,
            radii,
            arm_dir,
            face: Default::default(),
        }
    }

    pub fn j(&self, name: &str) -> Vec3 {
        self.joints[bone(name)]
    }

    /// The standard skeleton for this body (rest rotations identity, inverse binds filled).
    pub fn skeleton(&self) -> Skeleton {
        let mut bones: Vec<Bone> = BONES
            .iter()
            .enumerate()
            .map(|(i, (name, parent))| {
                let local = match parent {
                    Some(p) => self.joints[i] - self.joints[*p],
                    None => self.joints[i],
                };
                Bone {
                    name: name.to_string(),
                    parent: parent.map(|p| p as u16),
                    rest: Transform { translation: local, ..Default::default() },
                    inverse_bind: [0.0; 16],
                }
            })
            .collect();
        let mut skel = Skeleton { bones: std::mem::take(&mut bones) };
        compute_inverse_binds(&mut skel);
        skel
    }
}

// ----- SDF construction helpers -----

pub(crate) fn node(kind: Kind) -> Node {
    Node { kind, material: None }
}

pub(crate) fn at(c: Vec3, rot: [f32; 3], child: Node) -> Node {
    node(Kind::Transform { child: Box::new(child), translate: c.to_array(), rotate: rot, scale: 1.0 })
}

pub(crate) fn sph(c: Vec3, r: f32) -> Node {
    at(c, [0.0; 3], node(Kind::Sphere { radius: r.max(1e-4) }))
}

pub(crate) fn ell(c: Vec3, radii: Vec3, rot: [f32; 3]) -> Node {
    at(c, rot, node(Kind::Ellipsoid { radii: radii.max(Vec3::splat(1e-4)).to_array() }))
}

pub(crate) fn cap(a: Vec3, b: Vec3, ra: f32, rb: f32) -> Node {
    node(Kind::Capsule { a: a.to_array(), b: b.to_array(), radius: ra.max(1e-4), radius_b: Some(rb.max(1e-4)) })
}

pub(crate) fn uni(k: f32, children: Vec<Node>) -> Node {
    node(Kind::Union { children, k })
}

pub(crate) fn sub(k: f32, children: Vec<Node>) -> Node {
    node(Kind::Subtract { children, k })
}

pub(crate) fn inter(k: f32, children: Vec<Node>) -> Node {
    node(Kind::Intersect { children, k })
}

pub(crate) fn mirror_x(child: Node) -> Node {
    node(Kind::Mirror { child: Box::new(child), axis: "x".into() })
}

pub(crate) fn with_mat(mut n: Node, m: &MaterialSpec) -> Node {
    n.material = Some(m.clone());
    n
}

pub(crate) fn boxn(c: Vec3, size: Vec3, rot: [f32; 3]) -> Node {
    at(c, rot, node(Kind::Box { size: size.to_array() }))
}

pub(crate) fn round(child: Node, r: f32) -> Node {
    node(Kind::Round { child: Box::new(child), radius: r })
}

/// The skin's field for a rig (body and head, A-pose), for tools and tests.
pub fn skin_field(r: &Rig) -> Result<Compiled> {
    Compiled::new(&body_node(r, &MaterialSpec::default()), MaterialSpec::default())
}

/// The whole body and head (skin), rest A-pose.
fn body_node(r: &Rig, skin: &MaterialSpec) -> Node {
    let s = r.s;
    let f = r.fem;
    let bw = 0.88 + 0.28 * r.build;
    let mu = r.muscle * (1.0 - 0.6 * f);
    let lerp = |a: f32, b: f32| a + (b - a) * f;
    let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z) * s;
    let k = |x: f32| x * s;

    // ---- Torso ----
    let waist = lerp(1.0, 0.82) * bw;
    let chest_w = lerp(1.0, 0.86) * bw;
    let hip_w = lerp(1.0, 1.15) * bw;
    let mut torso = vec![
        // Ribcage, abdomen, pelvis.
        ell(v(0.0, 1.32, 0.01), Vec3::new(0.148 * chest_w, 0.17, 0.118 * bw) * s, [8.0, 0.0, 0.0]),
        ell(v(0.0, 1.15, 0.006), Vec3::new(0.12 * waist, 0.12, 0.082 * bw) * s, [0.0; 3]),
        ell(v(0.0, 0.985, 0.012), Vec3::new(0.138 * hip_w, 0.1, 0.098 * bw) * s, [0.0; 3]),
        // Back: lats and the spine's channel.
        ell(v(0.0, 1.3, 0.045), Vec3::new(0.162 * chest_w, 0.15, 0.08) * s, [12.0, 0.0, 0.0]),
        // Neck, with the trapezius sloping to the shoulders.
        cap(v(0.0, 1.43, 0.02), v(0.0, 1.62, 0.035), k(lerp(0.057, 0.047) * bw), k(lerp(0.05, 0.042) * bw)),
    ];
    let mut torso_side = vec![
        cap(v(0.03, 1.508, 0.03), v(0.155 * chest_w, 1.458, 0.02), k(0.042 * bw), k(0.036 * bw)),
        // Deltoid capping the shoulder: centred down the arm and slim enough that it stays a
        // slope from the neck, not a pad, once the arm hangs.
        ell(
            Vec3::new(r.j("upper_arm_r").x, r.j("upper_arm_r").y, r.j("upper_arm_r").z) + r.arm_dir * 0.04 * s,
            Vec3::new(0.05, 0.07, 0.053) * s * bw * (0.92 + 0.15 * mu),
            [0.0, 0.0, A_POSE_DEG * 0.6],
        ),
        // Glute.
        ell(v(0.068 * hip_w, 0.93, 0.06), Vec3::new(0.08 * hip_w, 0.095, 0.068 * bw) * s, [0.0; 3]),
        // Oblique / flank.
        ell(v(0.095 * waist, 1.08, 0.0), Vec3::new(0.05, 0.1, 0.07) * s * bw, [0.0, 0.0, -8.0]),
    ];
    // Pectorals or breasts.
    // Pectorals are broad, flat plates running from the sternum up to the armpit, joined to
    // the ribcage with a small blend so their lower edge stays defined instead of swelling.
    let mut chest_detail = vec![];
    let pec = Vec3::new(0.08, 0.05, 0.022 + 0.008 * mu) * s * bw * (1.0 - f);
    if pec.z > 0.004 * s {
        chest_detail.push(ell(v(0.066, 1.385, -0.063), pec, [0.0, -18.0, -22.0]));
    }
    if f > 0.05 {
        torso_side.push(sph(v(0.083, 1.31, -0.075), 0.056 * s * f.sqrt() * bw));
    }
    // Belly for heavier and older bodies.
    let belly = (r.build - 0.6).max(0.0) * 0.08 + ((r.age - 45.0) / 40.0).clamp(0.0, 1.0) * 0.02;
    if belly > 0.002 {
        torso.push(ell(v(0.0, 1.08, -0.05), Vec3::new(0.11, 0.09, 0.05 + belly) * s, [0.0; 3]));
    }

    // ---- Arm (right; mirrored) ----
    let ua = r.j("upper_arm_r");
    let el = r.j("lower_arm_r");
    let wr = r.j("hand_r");
    let d = r.arm_dir;
    let fwd = Vec3::NEG_Z;
    let out = d.cross(fwd).normalize(); // perpendicular to the arm in the XY plane (biceps side is -Z)
    let arm_rot = [0.0, 0.0, A_POSE_DEG];
    let aw = bw * lerp(1.0, 0.86);
    let arm = uni(
        k(0.03),
        vec![
            cap(ua, el, k(0.05 * aw), k(0.037 * aw)),
            // Biceps (front) and triceps (back).
            ell(
                ua + d * 0.15 * s + fwd * 0.014 * s,
                Vec3::new(0.034, 0.08, 0.034) * s * aw * (0.9 + 0.2 * mu),
                arm_rot,
            ),
            ell(ua + d * 0.12 * s - fwd * 0.016 * s, Vec3::new(0.032, 0.09, 0.032) * s * aw, arm_rot),
            // Forearm: full near the elbow, slim at the wrist.
            cap(el, wr, k(0.039 * aw), k(0.025 * aw)),
            ell(el + d * 0.06 * s + out * 0.004 * s, Vec3::new(0.038, 0.075, 0.034) * s * aw, arm_rot),
        ],
    );
    let hand = hand_node(r, wr, d);

    // ---- Leg (right; mirrored) ----
    let hip = r.j("thigh_r");
    let knee = r.j("shin_r");
    let ankle = r.j("foot_r");
    let ball = r.j("toes_r");
    let tip = r.tails[bone("toes_r")];
    let lw = bw * lerp(1.0, 1.04);
    let fw = lerp(1.0, 0.9);
    let leg = uni(
        k(0.035),
        vec![
            // Thigh from the hip, quadriceps in front, adductors inside.
            cap(hip + v(0.012, 0.03, 0.0), knee, k(0.088 * lw), k(0.05 * lw)),
            ell(
                hip.lerp(knee, 0.45) + v(0.008, 0.0, -0.035),
                Vec3::new(0.06, 0.16, 0.05) * s * lw * (0.92 + 0.15 * mu),
                [4.0, 0.0, 0.0],
            ),
            ell(hip.lerp(knee, 0.3) + v(-0.03, 0.0, 0.0), Vec3::new(0.05, 0.13, 0.06) * s * lw, [0.0, 0.0, 6.0]),
            // Knee.
            ell(knee + v(0.0, 0.01, -0.012), Vec3::new(0.046, 0.05, 0.044) * s * lw, [0.0; 3]),
            // Shin and calf.
            cap(knee, ankle + v(0.0, 0.02, 0.0), k(0.047 * lw), k(0.028 * lw)),
            ell(
                knee.lerp(ankle, 0.3) + v(0.004, 0.0, 0.028),
                Vec3::new(0.047, 0.11, 0.045) * s * lw * (0.92 + 0.15 * mu),
                [-6.0, 0.0, 0.0],
            ),
            // Ankle bones.
            ell(ankle + v(0.004, 0.0, 0.0), Vec3::new(0.034, 0.03, 0.032) * s * fw, [0.0; 3]),
        ],
    );
    let foot = uni(
        k(0.018),
        vec![
            // Heel, arch and the ball of the foot, then the toes.
            ell(ankle + v(0.0, -0.045, 0.035), Vec3::new(0.03, 0.035, 0.038) * s * fw, [0.0; 3]),
            cap(ankle + v(0.0, -0.035, 0.0), ball + v(0.0, 0.002, 0.0), k(0.034 * fw), k(0.028 * fw)),
            ell(ball + v(-0.005, 0.0, 0.0), Vec3::new(0.044, 0.02, 0.028) * s * fw, [0.0, -8.0, 0.0]),
            ell(
                ball.lerp(tip, 0.6) + v(-0.006, -0.003, 0.0),
                Vec3::new(0.042, 0.016, 0.03) * s * fw,
                [0.0, -10.0, 0.0],
            ),
        ],
    );

    let limbs = uni(k(0.02), vec![uni(k(0.02), torso_side), arm, hand, uni(k(0.012), vec![leg, foot])]);
    let mut trunk = uni(k(0.05), torso);
    if !chest_detail.is_empty() {
        trunk = uni(k(0.04), vec![trunk, mirror_x(uni(k(0.01), chest_detail))]);
    }
    let body = uni(k(0.035), vec![trunk, mirror_x(limbs)]);
    let with_head = uni(k(0.02), vec![body, crate::face::head_node(&crate::face::Head::new(r))]);
    // Flat soles: nothing below the ground.
    let grounded = sub(0.0, vec![with_head, boxn(v(0.0, -0.5, 0.0), Vec3::new(4.0, 1.0, 4.0) * s, [0.0; 3])]);
    with_mat(grounded, skin)
}

/// A hand at the wrist, pointing along `d` (palm facing the thigh, thumb forward).
fn hand_node(r: &Rig, wr: Vec3, d: Vec3) -> Node {
    let s = r.s * (1.0 - 0.08 * r.fem);
    let k = |x: f32| x * s;
    let fwd = Vec3::NEG_Z;
    let palm_n = d.cross(fwd).normalize(); // palm normal (toward the body is -palm_n for the right hand)
    let rot = [0.0, 0.0, A_POSE_DEG];
    let palm_c = wr + d * 0.05 * s;
    let mut parts = vec![
        ell(palm_c, Vec3::new(0.018, 0.05, 0.042) * s, rot),
        ell(wr + d * 0.012 * s, Vec3::new(0.02, 0.022, 0.03) * s, rot),
    ];
    // Four fingers, gently curled toward the palm, slightly fanned.
    for (i, (z, len)) in [(-0.028f32, 0.078f32), (-0.009, 0.088), (0.01, 0.083), (0.027, 0.068)].iter().enumerate() {
        let base = wr + d * 0.098 * s + fwd * (-*z) * s;
        let mid = base + d * len * 0.55 * s - palm_n * 0.008 * s;
        let end = mid + (d * 0.85 - palm_n * 0.5).normalize() * len * 0.45 * s;
        let rr = 0.0098 - i as f32 * 0.0006;
        parts.push(cap(base, mid, k(rr), k(rr * 0.92)));
        parts.push(cap(mid, end, k(rr * 0.92), k(rr * 0.8)));
    }
    // Thumb from the heel of the palm, forward and down.
    let tb = wr + d * 0.03 * s + fwd * 0.024 * s - palm_n * 0.008 * s;
    let tm = tb + (d * 0.55 + fwd * 0.6 - palm_n * 0.3).normalize() * 0.045 * s;
    let te = tm + (d * 0.8 + fwd * 0.3 - palm_n * 0.4).normalize() * 0.035 * s;
    parts.push(cap(tb, tm, k(0.0135), k(0.011)));
    parts.push(cap(tm, te, k(0.011), k(0.0085)));
    uni(k(0.008), parts)
}

/// Gravity drapery (art-direction §6, "drapery is a character system"): pipe folds that hang
/// from a gathered line at `top` and open and deepen toward `bottom`, the way heavy cloth falls
/// in Zurbarán. Space is warped around the vertical axis through `center` (its x and z), so the
/// whole cloth moves in and out, thin flaps included, rather than thickening and thinning.
/// Deterministic in `seed`.
fn drape(solid: Node, center: Vec3, top: f32, bottom: f32, count: f32, depth: f32, seed: u32) -> Result<Node> {
    let c = Compiled::new(&solid, MaterialSpec::default())?;
    let (lo, hi) = c.sdf.bounds();
    let pad = Vec3::splat(depth * 1.5);
    let ph = seed as f32 * 1.7;
    let span = (top - bottom).max(1e-3);
    // The warp's steepness: depth times the fold frequency around the narrowest cloth (~0.12 m).
    let lipschitz = 1.0 + depth * count / 0.12 * 1.6;
    let field = Field::new(lo - pad, hi + pad, lipschitz, move |p| {
        let q = Vec3::new(p.x - center.x, 0.0, p.z - center.z);
        let r = q.length();
        let drop = ((top - p.y) / span).clamp(0.0, 1.0);
        if drop <= 0.0 || r < 1e-4 {
            return c.sdf.dist(p);
        }
        let theta = q.z.atan2(q.x);
        // Irregular spacing: the phase wanders slowly around the garment and down its length.
        let phi = count * theta + 0.9 * (3.0 * theta + ph).sin() + 0.7 * (2.3 * drop + ph * 0.5).sin();
        // Rounded ridges and narrow valleys, opening downward.
        let ridge = (0.5 + 0.5 * phi.cos()).powf(1.6) * 2.0 - 1.0;
        let push = depth * drop.powf(0.8) * ridge;
        c.sdf.dist(p - q / r * push)
    });
    Ok(node(Kind::Field(field)))
}

/// A garment as a solid (for hiding the body underneath) and as the meshed cloth shell.
struct GarmentShape {
    solid: Node,
    cloth: Node,
    belt: Option<Node>,
    kind: String,
}

fn garment(r: &Rig, g: &Garment, body: &Node) -> Result<GarmentShape> {
    let s = r.s;
    let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z) * s;
    let k = |x: f32| x * s;
    let ease = 0.012 * s;
    let h = 1.78 * s;
    let bw = 0.88 + 0.28 * r.build;
    let hip_w = (1.0 + 0.12 * r.fem) * bw;
    // The body puffed out by `ease`, the base of every fitted garment.
    let fitted = |extra: f32| round(body.clone(), ease + extra);
    // Region helpers: a band between heights, and sleeves along each arm.
    let band = |y0: f32, y1: f32| {
        boxn(Vec3::new(0.0, (y0 + y1) * 0.5, 0.0), Vec3::new(2.0 * s, (y1 - y0).max(0.001), 2.0 * s), [0.0; 3])
    };
    // The same band but only as wide as the trunk, so A-pose arms and hands stay out of it.
    let trunk_band = |y0: f32, y1: f32| {
        boxn(Vec3::new(0.0, (y0 + y1) * 0.5, 0.0), Vec3::new(0.42 * s * bw, (y1 - y0).max(0.001), 0.6 * s), [0.0; 3])
    };
    let sleeves = |frac: f32| {
        let ua = r.j("upper_arm_r");
        let len = (r.j("hand_r") - ua).length() * frac.clamp(0.0, 1.0);
        mirror_x(cap(ua - r.arm_dir * 0.02 * s, ua + r.arm_dir * len, k(0.09), k(0.07)))
    };
    let kind = g.kind.as_str();
    let (solid, belt) = match kind {
        "robe" | "tunic" => {
            let robe = kind == "robe";
            let hem = g.hem.unwrap_or(if robe { 0.06 } else { 0.33 }) * h;
            let sl = g.sleeves.unwrap_or(if robe { 0.72 } else { 0.25 });
            let neck_y = 1.47 * s;
            // Upper body: fitted from the hips to the neckline, plus sleeves.
            let mut upper_region = vec![trunk_band(0.9 * s, neck_y)];
            if sl > 0.01 {
                upper_region.push(sleeves(sl));
            }
            let mut upper = inter(k(0.008), vec![fitted(0.004), uni(0.0, upper_region)]);
            if sl <= 0.01 {
                // Sleeveless: cut the armholes, or the bodice keeps a stiff cap over each shoulder.
                let ua = r.j("upper_arm_r");
                let hole = cap(ua - v(0.012, 0.0, 0.0), ua + r.arm_dir * 0.3 * s, k(0.078), k(0.085));
                upper = sub(k(0.012), vec![upper, mirror_x(hole)]);
            }
            // Skirt: a cone from the waist that encloses both legs, falling to the hem.
            let waist_y = 1.02 * s;
            let flare = if robe { 0.25 } else { 0.2 } * hip_w;
            // The hem is turned under a little: a sharp edge would share its shading normals with
            // the underside, and the cloth above it would shade as if it faced the ground.
            let skirt = inter(
                k(0.014),
                vec![
                    cap(v(0.0, waist_y, 0.01), Vec3::new(0.0, hem, 0.02 * s), k(0.16 * hip_w), flare * s),
                    band(hem, waist_y + 0.1 * s),
                ],
            );
            let solid = uni(k(0.06), vec![upper, skirt]);
            let belt = (g.belt.unwrap_or(true)).then(|| {
                let y = 1.06 * s;
                let rr = 0.128 * (0.86 + 0.14 * (1.0 - r.fem)) * bw * s + ease + 0.024 * s;
                at(v(0.0, y, 0.0), [0.0; 3], node(Kind::Torus { radius: rr, tube: 0.011 * s }))
            });
            // Drapery: pipe folds gathered at the waist that open and deepen toward the hem.
            let (count, depth) = if robe { (9.0, 0.036) } else { (8.0, 0.024) };
            let solid = drape(solid, v(0.0, 0.0, 0.01), waist_y, hem, count, depth * s, 21)?;
            (solid, belt)
        }
        "loincloth" => {
            let wrap = inter(k(0.006), vec![fitted(0.002), trunk_band(0.82 * s, 1.03 * s)]);
            let flap = round(boxn(v(0.0, 0.83, -0.105), Vec3::new(0.15, 0.3, 0.004) * s, [-6.0, 0.0, 0.0]), k(0.006));
            let back = round(boxn(v(0.0, 0.85, 0.125), Vec3::new(0.16, 0.26, 0.004) * s, [8.0, 0.0, 0.0]), k(0.006));
            // Small folds gathered at the waistband, falling through the flaps.
            let cloth = uni(k(0.012), vec![wrap, flap, back]);
            (drape(cloth, v(0.0, 0.0, 0.0), 1.03 * s, 0.62 * s, 13.0, 0.011 * s, 23)?, None)
        }
        "cloak" => {
            let hem = g.hem.unwrap_or(0.12) * h;
            let shoulders = inter(
                k(0.01),
                vec![
                    fitted(0.012),
                    trunk_band(1.36 * s, 1.5 * s),
                    boxn(v(0.0, 1.4, 0.32), Vec3::new(2.0, 1.0, 0.6) * s, [0.0; 3]),
                ],
            );
            // Hangs from the shoulders down the back, clear of the body.
            let drape = inter(
                0.0,
                vec![
                    cap(v(0.0, 1.45, 0.03), Vec3::new(0.0, hem, 0.12 * s), k(0.2 * bw), k(0.36)),
                    boxn(v(0.0, 0.8, 0.22), Vec3::new(2.0, 2.0, 0.46) * s, [0.0; 3]),
                ],
            );
            let solid = uni(k(0.05), vec![shoulders, inter(0.0, vec![drape, band(hem, 1.5 * s)])]);
            (
                node(Kind::Noise {
                    child: Box::new(solid),
                    amplitude: 0.006 * s,
                    frequency: 7.0 / s,
                    octaves: 2,
                    seed: 22,
                }),
                None,
            )
        }
        other => bail!("unknown garment kind {other:?}; use robe, tunic, loincloth or cloak"),
    };
    // The cloth is the solid's outer surface. A hollow shell would show its thickness at the
    // hems, but decimation folds a thin wall into itself; the closed collar and cuffs read as
    // turned cloth instead, and the hem's underside is never seen from a standing camera.
    let cloth = solid.clone();
    Ok(GarmentShape { solid, cloth, belt, kind: kind.to_string() })
}

/// Skin weights from distances to bone segments, normalised by each bone's flesh radius.
/// Opposite-side limbs never influence a vertex, which stops thighs pulling each other and
/// hands pulling hips. Weights are then smoothed over the mesh so joints bend in a gradient.
pub fn skin_weights(r: &Rig, mesh: &MeshData, allow: impl Fn(Vec3, usize) -> bool) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let n = mesh.positions.len();
    let mut raw: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);
    let mut allowed: Vec<u32> = Vec::with_capacity(n);
    for p in &mesh.positions {
        let p = Vec3::from_array(*p);
        let mut ws: Vec<(usize, f32)> = Vec::new();
        let mut mask = 0u32;
        for (b, (name, _)) in BONES.iter().enumerate() {
            let side = if name.ends_with("_l") {
                -1.0
            } else if name.ends_with("_r") {
                1.0
            } else {
                0.0
            };
            if side != 0.0 && p.x * side < -0.012 * r.s {
                continue;
            }
            if !allow(p, b) {
                continue;
            }
            mask |= 1 << b;
            let (a, t) = (r.joints[b], r.tails[b]);
            let ab = t - a;
            let u = ((p - a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
            let d = (p - (a + ab * u)).length() / r.radii[b];
            ws.push((b, 1.0 / d.max(0.05).powi(5)));
        }
        raw.push(ws);
        allowed.push(mask);
    }
    // Smooth over the mesh: average each vertex with its neighbours a few times.
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for t in mesh.indices.as_chunks::<3>().0 {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        }
    }
    let mut dense: Vec<[f32; BONES.len()]> = raw
        .iter()
        .map(|ws| {
            let mut d = [0.0f32; BONES.len()];
            let total: f32 = ws.iter().map(|w| w.1).sum::<f32>().max(1e-12);
            for &(b, w) in ws {
                d[b] = w / total;
            }
            d
        })
        .collect();
    for _ in 0..3 {
        let prev = dense.clone();
        for i in 0..n {
            if adj[i].is_empty() {
                continue;
            }
            let mut acc = prev[i];
            for &j in &adj[i] {
                for b in 0..BONES.len() {
                    acc[b] += prev[j as usize][b];
                }
            }
            let cnt = (adj[i].len() + 1) as f32;
            for x in acc.iter_mut() {
                *x /= cnt;
            }
            dense[i] = acc;
        }
    }
    let mut joints = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for (mut d, mask) in dense.into_iter().zip(allowed) {
        // Smoothing may carry a weight across the midline; the side rule still holds.
        for (b, x) in d.iter_mut().enumerate() {
            if mask & (1 << b) == 0 {
                *x = 0.0;
            }
        }
        let mut idx: Vec<usize> = (0..BONES.len()).collect();
        idx.sort_by(|&a, &b| d[b].partial_cmp(&d[a]).unwrap_or(std::cmp::Ordering::Equal));
        let top = &idx[..4];
        let sum: f32 = top.iter().map(|&b| d[b]).sum::<f32>().max(1e-12);
        joints.push([top[0] as u16, top[1] as u16, top[2] as u16, top[3] as u16]);
        let mut w = [d[top[0]] / sum, d[top[1]] / sum, d[top[2]] / sum, d[top[3]] / sum];
        // Drop negligible influences; they only cost precision.
        for x in w.iter_mut() {
            if *x < 0.01 {
                *x = 0.0;
            }
        }
        let s2: f32 = w.iter().sum();
        weights.push(w.map(|x| x / s2));
    }
    (joints, weights)
}

fn voxel_for(detail: &str, s: f32) -> Result<f32> {
    Ok(match detail {
        "low" => 0.008,
        "medium" => 0.0052,
        "high" => 0.0036,
        other => bail!("detail must be low, medium or high, got {other:?}"),
    } * s)
}

fn skin_tone(v: &Option<Value>) -> Result<Vec3> {
    match v {
        None => Ok(Vec3::from_array(SKIN_TONES[0].1)),
        Some(Value::String(name)) => {
            SKIN_TONES.iter().find(|(n, _)| n == name).map(|(_, c)| Vec3::from_array(*c)).with_context(|| {
                format!(
                    "unknown skin tone {name:?}; use {} or [r,g,b]",
                    SKIN_TONES.iter().map(|t| t.0).collect::<Vec<_>>().join(", ")
                )
            })
        }
        Some(v) => {
            let c: [f32; 3] = serde_json::from_value(v.clone()).context("skin must be a preset name or [r,g,b]")?;
            Ok(Vec3::from_array(c))
        }
    }
}

/// A painterly texture spec built around one color.
fn paint_for(color: Vec3, strokes: f32, angle: f32, scale: u32, seed: u32) -> Value {
    let pal: Vec<[f32; 3]> =
        [0.5f32, 0.78, 1.0, 1.14].iter().map(|m| (color * *m).min(Vec3::splat(0.9)).to_array()).collect();
    json!({"size": 512, "palette": pal, "scale": scale, "contrast": 0.5,
           "strokes": {"angle": angle, "angle_jitter": 18, "length": 0.14, "width": 0.02, "strength": strokes, "density": 1.2},
           "grime": 0.2, "seed": seed})
}

/// Meshes one SDF piece, decimates it to `budget`, and returns geometry with material ids.
fn mesh_piece(
    n: &Node,
    default: &MaterialSpec,
    voxel: f32,
    budget: usize,
) -> Result<(MeshData, Vec<u16>, Vec<MaterialSpec>)> {
    mesh_piece_with(n, default, voxel, budget, None)
}

/// Like [`mesh_piece`], optionally giving a share of the budget to the hands, which carry the
/// most detail per area (the head is meshed on its own, finer grid).
fn mesh_piece_with(
    n: &Node,
    default: &MaterialSpec,
    voxel: f32,
    budget: usize,
    detail: Option<&Rig>,
) -> Result<(MeshData, Vec<u16>, Vec<MaterialSpec>)> {
    let c = Compiled::new(n, default.clone())?;
    let (lo, hi) = c.sdf.bounds();
    let m = mesh_sdf(&c, lo, hi, voxel);
    let ids: Vec<u16> = m.surfs.iter().map(|s| s.id).collect();
    let (mesh, kept) = match detail {
        Some(r) => {
            let (hl, hr) = (r.j("hand_l"), r.j("hand_r"));
            let hand_r = 0.13 * r.s;
            crate::mesher::decimate_regions(
                &m.mesh,
                |p| if p.distance(hl) < hand_r || p.distance(hr) < hand_r { 0 } else { 1 },
                &[budget * 17 / 100, budget * 83 / 100],
            )
        }
        None => decimate(&m.mesh, budget),
    };
    let ids = kept.iter().map(|&k| ids[k as usize]).collect();
    Ok((mesh, ids, c.materials))
}

/// A half-space as an SDF: everything above (`up`) or below the plane `y`.
fn half(y: f32, up: bool, s: f32) -> Node {
    let c = if up { y + 2.0 * s } else { y - 2.0 * s };
    boxn(Vec3::new(0.0, c, 0.0), Vec3::new(8.0, 4.0, 8.0) * s, [0.0; 3])
}

/// Removes the flat cap a half-space cut leaves at height `y` (triangles lying in the plane).
fn drop_cap(m: &MeshData, y: f32, voxel: f32) -> MeshData {
    drop_cap_kept(m, y, voxel).0
}

fn drop_cap_kept(m: &MeshData, y: f32, voxel: f32) -> (MeshData, Vec<u32>) {
    let keep: Vec<u32> = m
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|t| {
            let p = |i: u32| Vec3::from_array(m.positions[i as usize]);
            let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).normalize_or_zero();
            !(n.y.abs() > 0.85 && t.iter().all(|&i| (m.positions[i as usize][1] - y).abs() < voxel * 0.75))
        })
        .flatten()
        .copied()
        .collect();
    compact(m, &keep)
}

fn rigid(m: &mut MeshData, bone_index: u16) {
    m.joints = vec![[bone_index, 0, 0, 0]; m.positions.len()];
    m.weights = vec![[1.0, 0.0, 0.0, 0.0]; m.positions.len()];
}

/// Builds the full character asset.
pub fn build(p: &HumanoidParams, project_root: Option<&Path>) -> Result<Asset> {
    use crate::face::{self, Head};
    use crate::hair;
    use std::sync::Arc;
    let mut r = Rig::new(p);
    let (shape, face_notes) = resolve_face(p, &Head::new(&r), project_root)?;
    r.face = shape;
    let head = Head::new(&r);
    let voxel = voxel_for(&p.detail, r.s)?;
    let tone = skin_tone(&p.skin)?;
    let rest_pose = p.rest_pose.as_str();
    if !["idle", "a_pose"].contains(&rest_pose) {
        bail!("rest_pose must be \"idle\" or \"a_pose\", got {rest_pose:?}");
    }
    let skin_tex = paint_for(tone, 0.22, 70.0, 6, 1);
    let skin = MaterialSpec {
        color: tone.to_array().to_vec(),
        roughness: 0.62,
        name: Some("skin".into()),
        texture: p.textures.then(|| skin_tex.clone()),
        subsurface: 1.0,
        ..Default::default()
    };
    let grey = ((r.age - 45.0) / 35.0).clamp(0.0, 0.85);
    let hair_c = Vec3::from_array(p.hair.color.unwrap_or([0.045, 0.028, 0.017])).lerp(Vec3::new(0.42, 0.4, 0.37), grey);
    let hair_m = MaterialSpec {
        color: hair_c.to_array().to_vec(),
        roughness: 0.72,
        name: Some("hair".into()),
        texture: p.textures.then(|| hair::hair_texture(hair_c, 2)),
        ..Default::default()
    };

    let budget = p.triangle_budget.clamp(2000, 300_000) as usize;
    let body = body_node(&r, &skin);
    let body_c = Arc::new(Compiled::new(&body, skin.clone())?);
    let garments: Vec<GarmentShape> = p.clothing.iter().map(|g| garment(&r, g, &body)).collect::<Result<_>>()?;

    let mut b = AssetBuilder::new(&p.name, project_root);
    let skel = r.skeleton();
    let morphs = |m: &MeshData| face::morphs_for(&head, m);

    // The head, meshed on a finer grid than the body and cut at the neck where the jaw's shadow
    // hides the change of resolution. Its UVs wrap around it for the painted face.
    let cut_y = head.c.y + face::CUT * head.hs;
    // The pieces overlap by a few millimetres and lose their caps, so no seam can open.
    let head_piece = inter(0.0, vec![body.clone(), half(cut_y - 0.004 * r.s, true, r.s)]);
    let (hm, _, _) = mesh_piece(&head_piece, &skin, voxel * face::HEAD_VOXEL_FRACTION, budget * 24 / 100)?;
    let mut hm = drop_cap(&hm, cut_y - 0.004 * r.s, voxel);
    let (j, w) = skin_weights(&r, &hm, |_, _| true);
    hm.joints = j;
    hm.weights = w;
    let hm = hair::with_seam_uvs(&hm, 1.0, |q| face::face_uv(&head, q));
    let face_mat = MaterialSpec { name: Some("face".into()), ..skin.clone() };
    let fi = if p.textures {
        let tp: crate::texture::TextureParams = serde_json::from_value(skin_tex.clone())?;
        let (bs, base) = crate::texture::paint(&tp)?;
        let (tw, th) = face::face_tex_size(&p.detail);
        let portrait = p.portrait.as_ref().map(|s| load_portrait(s, &head, project_root)).transpose()?;
        let fp = face::FacePaint {
            head,
            skin: &body_c,
            tone,
            hair: hair_c,
            beard: p.hair.beard.as_str(),
            scalp: !["none", "bald"].contains(&p.hair.style.as_str()),
            base: &base,
            base_size: bs,
            portrait: portrait.as_ref(),
        };
        let px = face::paint_face(&fp, tw, th);
        b.material_png(&face_mat, crate::texture::encode_png(tw, th, &px)?)?
    } else {
        b.material(&MaterialSpec { texture: None, ..face_mat })?
    };
    let head_morphs = morphs(&hm);
    b.push_morphed("head", hm, fi, head_morphs);

    // The body below the neck, with the skin that clothing fully covers removed.
    let body_piece = inter(0.0, vec![body.clone(), half(cut_y, false, r.s)]);
    let body_budget = if garments.is_empty() { budget * 44 / 100 } else { budget * 30 / 100 };
    let (mut bmesh, mut bids, bmats) = mesh_piece_with(&body_piece, &skin, voxel, body_budget, Some(&r))?;
    let (bm, kept) = drop_cap_kept(&bmesh, cut_y, voxel);
    bids = kept.iter().map(|&k| bids[k as usize]).collect();
    bmesh = bm;
    if !garments.is_empty() {
        let solids: Vec<Compiled> =
            garments.iter().map(|g| Compiled::new(&g.solid, MaterialSpec::default())).collect::<Result<_>>()?;
        let hidden = |q: [f32; 3]| solids.iter().any(|c| c.sdf.dist(Vec3::from_array(q)) < -0.009 * r.s);
        let keep: Vec<u32> = bmesh
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|t| !t.iter().all(|&i| hidden(bmesh.positions[i as usize])))
            .flatten()
            .copied()
            .collect();
        let (m, kept) = compact(&bmesh, &keep);
        bids = kept.iter().map(|&k| bids[k as usize]).collect();
        bmesh = m;
    }
    let (j, w) = skin_weights(&r, &bmesh, |_, _| true);
    bmesh.joints = j;
    bmesh.weights = w;
    split_push(&mut b, "body", &bmesh, &bids, &bmats, 2.0)?;

    // Eyes ride the head bone rigidly.
    let head_bone = bone("head") as u16;
    let mut eyes = face::eyes_mesh(&head);
    rigid(&mut eyes, head_bone);
    let iris = Vec3::from_array(p.eyes.unwrap_or([0.075, 0.04, 0.018]));
    let eye_mat =
        MaterialSpec { color: vec![0.6, 0.55, 0.47], roughness: 0.12, name: Some("eyes".into()), ..Default::default() };
    let ei = if p.textures {
        b.material_png(&eye_mat, crate::texture::encode_png(128, 128, &face::paint_eye(iris, 128))?)?
    } else {
        b.material(&eye_mat)?
    };
    b.push("eyes", eyes, ei);

    // Hair and beard: sculpted volumes, UV-mapped around the crown so strands fall from it.
    // Hair is grown on the sculpt before the outline's stretch and stretched with the head, so
    // strands that fell against a wider face still lie on a narrower one. A beard is a shell on
    // the skin as it is, jaw and neck together (the stretch would lift it off the neck).
    let hair_voxel = voxel * 0.55;
    let (grow_head, grow_body) = if head.warps() {
        let mut flat = r.clone();
        flat.face = head.sculpt().shape;
        (Head::new(&flat), Arc::new(Compiled::new(&body_node(&flat, &skin), skin.clone())?))
    } else {
        (head, body_c.clone())
    };
    let stretched = |n: Option<Node>| n.map(|n| face::outlined(&head, n));
    let pieces = [
        (
            "hair",
            stretched(hair::hair_node(&grow_head, &p.hair, grow_body.clone())?),
            budget * if ["long", "curly"].contains(&p.hair.style.as_str()) { 26 } else { 20 } / 100,
        ),
        ("beard", hair::beard_node(&head, &p.hair, body_c.clone())?, budget * 6 / 100),
    ];
    for (name, n, part_budget) in pieces {
        let Some(n) = n else { continue };
        let (mut m, _, _) = mesh_piece(&n, &hair_m, hair_voxel, part_budget)?;
        if m.indices.is_empty() {
            continue;
        }
        let (j, w) = skin_weights(&r, &m, |_, b| ["head", "neck", "chest"].contains(&BONES[b].0));
        m.joints = j;
        m.weights = w;
        let nu = hair::crown_period(&head, 12.0);
        let m = hair::with_seam_uvs(&m, nu, |q| hair::crown_uv(&head, q, 12.0));
        let mi = b.material(&hair_m)?;
        let mm = if name == "beard" { morphs(&m) } else { Vec::new() };
        b.push_morphed(name, m, mi, mm);
    }

    // Garments: skirts follow the thighs and hips, never the shins, so hems swing as cloth.
    let cloth_budget = budget * 16 / 100 / garments.len().max(1);
    let hip_y = r.j("thigh_r").y;
    for (gi, (g, spec)) in garments.iter().zip(&p.clothing).enumerate() {
        let col = Vec3::from_array(spec.color.unwrap_or(match g.kind.as_str() {
            "cloak" => [0.2, 0.09, 0.05],
            "loincloth" => [0.36, 0.27, 0.17],
            _ => [0.55, 0.48, 0.37],
        }));
        let texture = p.textures.then(|| match &spec.texture {
            Some(preset) => {
                let mut t = json!({"preset": preset, "size": 512});
                // The preset's brushwork in the garment's own colour: its palette is scaled so
                // the light middle tone lands on the colour asked for.
                if let (Some(c), Some((_, pal))) =
                    (spec.color, crate::texture::PRESETS.iter().find(|(n, _)| n == preset))
                {
                    let mid = pal[pal.len() * 2 / 3];
                    let scaled: Vec<[f32; 3]> = pal
                        .iter()
                        .map(|q| std::array::from_fn(|i| (q[i] * c[i] / mid[i].max(1e-3)).clamp(0.0, 0.9)))
                        .collect();
                    t["palette"] = json!(scaled);
                }
                t
            }
            None => paint_for(col, 0.6, 85.0, 5, 10 + gi as u32),
        });
        let cm = MaterialSpec {
            color: col.to_array().to_vec(),
            roughness: 0.9,
            name: Some(format!("{}_{gi}", g.kind)),
            texture,
            ..Default::default()
        };
        let (mut m, _, _) = mesh_piece(&g.cloth, &cm, voxel * 1.15, cloth_budget)?;
        let skirt = g.kind != "loincloth";
        let (j, w) = skin_weights(&r, &m, |q, b| {
            let name = BONES[b].0;
            if skirt && q.y < hip_y {
                // Below the hips a skirt hangs from the pelvis and thighs only.
                return ["hips", "thigh_l", "thigh_r"].contains(&name);
            }
            !name.starts_with("shin") && !name.starts_with("foot") && !name.starts_with("toes")
        });
        m.joints = j;
        m.weights = w;
        let (m, _) = box_uvs(&m, 2.0);
        let mi = b.material(&cm)?;
        b.push(&g.kind, m, mi);
        if let Some(belt) = &g.belt {
            let bm = MaterialSpec {
                color: vec![0.16, 0.09, 0.045],
                roughness: 0.8,
                name: Some("belt".into()),
                texture: p.textures.then(|| json!({"preset": "bark", "size": 256})),
                ..Default::default()
            };
            let (mut m, _, _) = mesh_piece(belt, &bm, voxel, 2000)?;
            let (j, w) = skin_weights(&r, &m, |_, b| ["hips", "spine"].contains(&BONES[b].0));
            m.joints = j;
            m.weights = w;
            let (m, _) = box_uvs(&m, 4.0);
            let mi = b.material(&bm)?;
            b.push("belt", m, mi);
        }
    }

    let clips = crate::motion::standard_clips(&r, &skel, &p.motion);
    let mut skel = skel;
    if rest_pose == "idle" {
        rest_in_idle(&mut skel, &r, &p.motion);
    }
    b.asset.skeleton = Some(skel);
    b.asset.clips = clips;
    b.asset.morph_targets = face::MORPHS.iter().map(|s| s.to_string()).collect();
    b.asset.extras = json!({
        "forge": "humanoid",
        "conventions": "Y up, faces -Z, right is +X; the mesh is bound in an A-pose with unrotated bones; clip rotations are absolute local rotations",
        "rest_pose": rest_pose,
        "morph_targets": face::MORPHS,
    });
    if p.face.is_some() || p.portrait.as_ref().is_some_and(|s| s.fits_shape()) {
        b.asset.extras["face"] = serde_json::to_value(shape)?;
        b.asset.extras["face_notes"] = json!(face_notes);
    }
    Ok(b.asset)
}

/// Rests the skeleton in the first frame of `idle` (a relaxed contrapposto) while keeping the
/// A-pose bind: inverse binds still describe the mesh as sculpted, but a renderer drawing the
/// file with no animation shows a person standing naturally, arms down.
pub(crate) fn rest_in_idle(skel: &mut Skeleton, r: &Rig, motion: &crate::motion::MotionParams) {
    let idle = crate::motion::MotionParams { clips: vec!["idle".into()], ..motion.clone() };
    let clips = crate::motion::standard_clips(r, skel, &idle);
    let Some(c) = clips.first() else { return };
    let pose = c.sample(skel, 0.0);
    for (i, b) in skel.bones.iter_mut().enumerate() {
        b.rest.rotation = pose.rotations[i];
        b.rest.translation = pose.translations[i];
    }
}

/// Splits a skinned piece by material id and pushes each with box UVs.
fn split_push(
    b: &mut AssetBuilder,
    name: &str,
    mesh: &MeshData,
    ids: &[u16],
    mats: &[MaterialSpec],
    uv_scale: f32,
) -> Result<()> {
    let mut groups: std::collections::BTreeMap<u16, Vec<u32>> = Default::default();
    for t in mesh.indices.as_chunks::<3>().0 {
        let id = if ids[t[1] as usize] == ids[t[2] as usize] { ids[t[1] as usize] } else { ids[t[0] as usize] };
        groups.entry(id).or_default().extend_from_slice(t);
    }
    for (id, idx) in groups {
        let (m, _) = compact(mesh, &idx);
        let (m, _) = box_uvs(&m, uv_scale);
        let mi = b.material(&mats[id as usize])?;
        b.push(&format!("{name}_{}", mats[id as usize].name.clone().unwrap_or_default()), m, mi);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_check_draws_and_flags() {
        let dir = std::env::temp_dir().join(format!("velay_portrait_check_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::RgbImage::from_pixel(200, 260, image::Rgb([90, 60, 40])).save(dir.join("p.png")).unwrap();
        let ok = portrait_check(
            &json!({"image": "p.png", "eyes": [[0.4, 0.4], [0.6, 0.4]], "mouth": [0.5, 0.58]}),
            Some(&dir),
        )
        .unwrap();
        assert_eq!(ok["ok"], true, "{ok}");
        assert!(ok["images"][0]["png_base64"].as_str().unwrap().len() > 100);
        let tilted = portrait_check(
            &json!({"image": "p.png", "eyes": [[0.4, 0.37], [0.6, 0.43]], "mouth": [0.5, 0.6]}),
            Some(&dir),
        )
        .unwrap();
        assert_eq!(ok["face"]["jaw"], 0.0, "no shape points, no fit");
        assert!(ok["skin_sample"].as_array().is_some_and(|c| c.len() == 3), "{ok}");
        // Shape points fit the face; a hand-set value wins; a bad name is refused.
        let shaped = portrait_check(
            &json!({"image": "p.png", "eyes": [[0.4, 0.4], [0.6, 0.4]], "mouth": [0.5, 0.6],
                    "jaw": [[0.29, 0.58], [0.71, 0.58]], "chin": [0.5, 0.7], "face": {"lips": 0.5}}),
            Some(&dir),
        )
        .unwrap();
        assert!(shaped["face"]["jaw"].as_f64().unwrap() > 0.2, "{}", shaped["face"]);
        assert!(shaped["face"]["face_length"].as_f64().unwrap() > 0.0, "{}", shaped["face"]);
        assert_eq!(shaped["face"]["lips"], 0.5);
        let bad = portrait_check(
            &json!({"image": "p.png", "eyes": [[0.4, 0.4], [0.6, 0.4]], "mouth": [0.5, 0.6], "face": {"jaww": 1}}),
            Some(&dir),
        )
        .unwrap_err();
        assert!(format!("{bad:#}").contains("jaww"), "{bad:#}");
        assert_eq!(tilted["ok"], false);
        assert!(tilted["notes"][0].as_str().unwrap().contains("tilts"), "{tilted}");
        let err = portrait_check(
            &json!({"image": "missing.png", "eyes": [[0.4, 0.4], [0.6, 0.4]], "mouth": [0.5, 0.6]}),
            Some(&dir),
        )
        .unwrap_err();
        assert!(err.to_string().contains("missing.png"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn params(v: Value) -> HumanoidParams {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn skeleton_is_parent_first_and_binds_invert_rest() {
        let r = Rig::new(&params(json!({"name": "t"})));
        let skel = r.skeleton();
        assert_eq!(skel.bones.len(), BONES.len());
        let heads = crate::glb::rest_heads(&skel);
        for (i, h) in heads.iter().enumerate() {
            assert!(h.abs_diff_eq(r.joints[i], 1e-5), "{}", BONES[i].0);
            let ib = glam::Mat4::from_cols_array(&skel.bones[i].inverse_bind);
            assert!(ib.transform_point3(*h).length() < 1e-5);
        }
        // Figure faces -Z: toes are in front of the ankles; right side is +X.
        assert!(r.j("toes_r").z < r.j("foot_r").z);
        assert!(r.j("hand_r").x > 0.0 && r.j("hand_l").x < 0.0);
    }

    #[test]
    fn weights_are_normalised_and_local() {
        let p = params(
            json!({"name": "t", "detail": "low", "triangle_budget": 6000, "textures": false, "hair": {"style": "none"}}),
        );
        let r = Rig::new(&p);
        let skin = MaterialSpec::default();
        let (mesh, _, _) = mesh_piece(&body_node(&r, &skin), &skin, 0.012, 6000).unwrap();
        let (j, w) = skin_weights(&r, &mesh, |_, _| true);
        for (i, (jj, ww)) in j.iter().zip(&w).enumerate() {
            assert!((ww.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            let p = Vec3::from_array(mesh.positions[i]);
            // A vertex on the right hand is driven by the right arm, never the left leg.
            if (p - r.j("hand_r")).length() < 0.04 {
                let main = BONES[jj[0] as usize].0;
                assert!(main.ends_with("_r") && (main.starts_with("hand") || main.starts_with("lower_arm")), "{main}");
            }
            for (b, x) in jj.iter().zip(ww) {
                if *x > 0.0 && BONES[*b as usize].0.ends_with("_l") {
                    assert!(p.x < 0.02, "left bone on a right-side vertex");
                }
            }
        }
    }

    #[test]
    fn rests_in_idle_keeps_the_bind_and_writes_face_morphs() {
        let base = json!({"name": "t", "detail": "low", "triangle_budget": 5000, "textures": false,
                          "hair": {"style": "short", "beard": "short"}, "motion": {"clips": ["idle"]}});
        let a = build(&params(base.clone()), None).unwrap();
        let skel = a.skeleton.as_ref().unwrap();
        let r = Rig::new(&params(base.clone()));
        let bind = r.skeleton();
        // The bind (inverse binds) is still the A-pose the mesh was sculpted in...
        for (b, c) in skel.bones.iter().zip(&bind.bones) {
            assert_eq!(b.inverse_bind, c.inverse_bind, "{}", b.name);
        }
        // ...but the rest pose has the arms down: the hand rests below the hip, near the thigh.
        let heads = crate::glb::rest_heads(skel);
        assert!(heads[bone("hand_r")].x < r.j("hand_r").x - 0.1, "arms are down at rest");
        let a_pose = build(&params(json!({"name": "t", "detail": "low", "triangle_budget": 5000, "textures": false, "rest_pose": "a_pose", "motion": {"clips": ["idle"]}})), None).unwrap();
        assert!(a_pose.skeleton.unwrap().bones.iter().all(|b| b.rest.rotation.abs_diff_eq(glam::Quat::IDENTITY, 1e-6)));
        assert!(
            build(&params(json!({"name": "t", "rest_pose": "t_pose"})), None).unwrap_err().to_string().contains("idle")
        );

        // Face blend shapes: every primitive carries every target; blink closes the lids.
        assert_eq!(a.morph_targets, crate::face::MORPHS);
        let head = a.parts.iter().find(|p| p.name == "head").unwrap();
        let blink = &head.morphs[0];
        assert_eq!(blink.len(), head.mesh.positions.len());
        assert!(blink.iter().any(|d| d[1] < -0.004), "upper lids come down");
        let back = crate::glb::read_glb(&crate::glb::write_glb(&a).unwrap()).unwrap();
        assert_eq!(back.morph_targets, crate::face::MORPHS);
        assert!(back.morphs.iter().all(|m| m.len() == crate::face::MORPHS.len()));
    }

    #[test]
    fn rejects_unknown_garments() {
        let p = params(json!({"name": "t", "clothing": [{"kind": "tuxedo"}]}));
        assert!(build(&p, None).unwrap_err().to_string().contains("robe"));
    }
}
