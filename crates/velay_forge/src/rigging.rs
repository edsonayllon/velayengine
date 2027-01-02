//! `forge.rig`: turns a generated humanoid (a GLB from Meshy, TRELLIS.2 or any image-to-3D model,
//! of one person standing with arms away from the body) into a forge character: the standard
//! skeleton, the standard clips, a game-sized mesh, and a texture with the generator's painted-in
//! light taken out.
//!
//! The steps, in order:
//! 1. **Load** every triangle of the default scene with its node transforms, plus the one
//!    base-color texture (PNG, JPEG or WebP; `EXT_texture_webp` is understood).
//! 2. **Orient and scale** to the forge's conventions: Y up, facing -Z, right is +X, feet on
//!    y = 0, `height` meters tall. glTF generators face +Z, so `facing: "+z"` (the default)
//!    turns the body around.
//! 3. **Decimate** to `triangle_budget` (UV seams hold, so the texture still fits).
//! 4. **Measure** the body: where the knees and ankles are, the depth of the torso at each spine
//!    joint, and where each hand reaches. The skeleton is the forge's [`Rig`] for this height,
//!    moved onto those measurements.
//! 5. **Re-pose the arms** to the forge's A-pose ([`A_POSE_DEG`]) before binding. The standard
//!    clips aim the arms relative to that pose, so a body bound at any other arm angle would
//!    swing its arms wrong; rotating the arms first keeps every clip correct.
//! 6. **Skin** with the forge's own weighting ([`skin_weights`]) and attach the clips.
//! 7. **Delight** the texture: generators paint their own light into the color (Meshy's figures
//!    are lit from the front and dark behind). The color's brightness is fitted as a constant
//!    plus a directional term over the surface normal, and that light is divided out, so the
//!    engine's light is the only light on the figure.
//!
//! No face morphs or eyes are made: a generated head is one surface. The result faces -Z, rests
//! in `idle`, and plays every standard clip.

use crate::glb::{Asset, Part, PbrMaterial};
use crate::humanoid::{A_POSE_DEG, BONES, HumanoidParams, Rig, bone, skin_weights};
use crate::mesher::decimate_regions;
use crate::motion::MotionParams;
use anyhow::{Context, Result, anyhow, bail};
use glam::{Mat4, Quat, Vec2, Vec3};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;
use velay_core::mesh::MeshData;

/// `forge.rig` params.
#[derive(Clone, Debug, Deserialize)]
pub struct RigParams {
    pub name: String,
    /// Project path of the generated GLB.
    pub source: String,
    /// Standing height in meters.
    #[serde(default = "d_height")]
    pub height: f32,
    /// 0 = male, 1 = female, or "male" / "female": sets the skeleton's proportions.
    #[serde(default)]
    pub sex: Value,
    /// 0 = slender, 0.5 = athletic, 1 = heavy: flesh radii used for skin weights.
    #[serde(default = "d_half")]
    pub build: f32,
    /// Which way the source faces: "+z" (glTF's front, what generators write) or "-z".
    #[serde(default = "d_facing")]
    pub facing: String,
    #[serde(default = "d_budget")]
    pub triangle_budget: u32,
    /// How much of the generator's painted light to take out, 0..1.
    #[serde(default = "d_one")]
    pub delight: f32,
    /// Largest side of the output texture, in pixels.
    #[serde(default = "d_texture")]
    pub texture_size: u32,
    /// `idle` (rest in the idle clip's first frame) or `a_pose` (the bind pose).
    #[serde(default = "d_idle")]
    pub rest_pose: String,
    #[serde(default)]
    pub motion: MotionParams,
    /// Give the face the forge's blend shapes (blink, smile, wonder, sorrow, speak_a, speak_o,
    /// look_down), placed by finding the nose.
    #[serde(default = "d_true")]
    pub face_morphs: bool,
    /// Keep the source's metallic-roughness map (at half `texture_size`) and normal map.
    #[serde(default = "d_true")]
    pub maps: bool,
}

fn d_true() -> bool {
    true
}

fn d_height() -> f32 {
    1.8
}
fn d_half() -> f32 {
    0.5
}
fn d_one() -> f32 {
    1.0
}
fn d_facing() -> String {
    "+z".into()
}
fn d_budget() -> u32 {
    40_000
}
fn d_texture() -> u32 {
    2048
}
fn d_idle() -> String {
    "idle".into()
}

/// A loaded source: one merged mesh and, if it has one, its base-color texture (sRGB).
pub(crate) struct Source {
    pub(crate) mesh: MeshData,
    pub(crate) texture: Option<image::RgbImage>,
    /// Occlusion, roughness and metalness in red, green and blue, over the same surface.
    pub(crate) orm: Option<image::RgbImage>,
    pub(crate) normal: Option<image::RgbImage>,
    pub(crate) color: [f32; 4],
}

/// Builds the rigged character from a `forge.rig` request.
pub fn build(params: &Value, project_root: Option<&Path>) -> Result<Asset> {
    let p: RigParams = serde_json::from_value(params.clone()).context("bad forge.rig params")?;
    let root = project_root.context("forge.rig reads its source from the project; open one first")?;
    let path = root.join(&p.source);
    let bytes = std::fs::read(&path).with_context(|| format!("no source model at {:?} in the project", p.source))?;
    build_from_bytes(&p, &bytes, path.parent())
}

/// [`build`] on GLB bytes already in memory (`base` resolves external buffers and images).
pub fn build_from_bytes(p: &RigParams, bytes: &[u8], base: Option<&Path>) -> Result<Asset> {
    if !(0.5..=3.0).contains(&p.height) {
        bail!("height must be 0.5..3 meters, got {}", p.height);
    }
    if !["idle", "a_pose"].contains(&p.rest_pose.as_str()) {
        bail!("rest_pose must be \"idle\" or \"a_pose\", got {:?}", p.rest_pose);
    }
    let flip = match p.facing.as_str() {
        "+z" => true,
        "-z" => false,
        other => bail!("facing must be \"+z\" or \"-z\", got {other:?}"),
    };
    let sex = match &p.sex {
        Value::Null => 0.0,
        Value::String(s) if s == "male" => 0.0,
        Value::String(s) if s == "female" => 1.0,
        Value::Number(n) => n.as_f64().unwrap_or(0.0).clamp(0.0, 1.0) as f32,
        other => bail!("sex must be 0..1, \"male\" or \"female\", got {other}"),
    };
    let src = load_source(bytes, base, p.maps)?;
    let source_triangles = src.mesh.triangle_count();

    // Forge frame, scale and footing.
    let mut mesh = src.mesh;
    if flip {
        for v in mesh.positions.iter_mut().chain(mesh.normals.iter_mut()) {
            v[0] = -v[0];
            v[2] = -v[2];
        }
    }
    let (lo, hi) = bounds(&mesh);
    let scale = p.height / (hi.y - lo.y).max(1e-6);
    let offset = Vec3::new(-(lo.x + hi.x) / 2.0, -lo.y, -(lo.z + hi.z) / 2.0);
    for v in mesh.positions.iter_mut() {
        *v = ((Vec3::from_array(*v) + offset) * scale).to_array();
    }

    let hp: HumanoidParams =
        serde_json::from_value(json!({"name": p.name, "height": p.height, "sex": sex, "build": p.build}))?;
    let canon = Rig::new(&hp);

    // The head keeps a quarter of the triangles: the face is what the camera comes close to, and
    // an even cut leaves it a few percent of the budget.
    let budget = p.triangle_budget.clamp(2000, 300_000) as usize;
    let neck_y = canon.j("neck").y;
    let (mut mesh, _) = decimate_regions(&mesh, |c| usize::from(c.y < neck_y), &[budget / 4, budget - budget / 4]);
    // Light is fitted on the normals the texture was painted against, before the arms move.
    let lit_normals = mesh.normals.clone();
    let fit = measure(&mesh, &canon);

    // Re-pose the arms from where they are to the forge's A-pose, through a provisional rig.
    let posed = fit.rig_with_arms(&canon, |side| fit.arm[side].dir);
    let labels = surface_labels(&posed, &mesh);
    let (j0, w0) = welded_weights(&posed, &mesh, |q, b| labels.allows(q, b));
    let turns: [Quat; 2] =
        [0, 1].map(|side| Quat::from_rotation_arc(fit.arm[side].dir, canonical_arm(side).normalize()));
    let chain = |side: usize| {
        let s = SIDES[side];
        [bone(&format!("upper_arm_{s}")), bone(&format!("lower_arm_{s}")), bone(&format!("hand_{s}"))]
    };
    let chains = [chain(0), chain(1)];
    for (i, v) in mesh.positions.iter_mut().enumerate() {
        let p0 = Vec3::from_array(*v);
        let mut acc = Vec3::ZERO;
        let mut n_acc = Vec3::ZERO;
        let n0 = mesh.normals.get(i).map(|n| Vec3::from_array(*n)).unwrap_or(Vec3::Y);
        for k in 0..4 {
            let (b, w) = (j0[i][k] as usize, w0[i][k]);
            if w == 0.0 {
                continue;
            }
            match (0..2).find(|&s| chains[s].contains(&b)) {
                Some(s) => {
                    let pivot = fit.arm[s].root;
                    acc += (turns[s] * (p0 - pivot) + pivot) * w;
                    n_acc += turns[s] * n0 * w;
                }
                None => {
                    acc += p0 * w;
                    n_acc += n0 * w;
                }
            }
        }
        *v = acc.to_array();
        if let Some(n) = mesh.normals.get_mut(i) {
            *n = n_acc.normalize_or(Vec3::Y).to_array();
        }
    }
    let rig = fit.rig_with_arms(&canon, canonical_arm);
    let labels = surface_labels(&rig, &mesh);
    let (j, w) = welded_weights(&rig, &mesh, |q, b| labels.allows(q, b));
    mesh.joints = j;
    mesh.weights = w;

    // The texture, with the generator's light divided out.
    let (texture, light) = match src.texture {
        Some(img) => {
            let (img, light) = if p.delight > 0.0 {
                delight(&img, &mesh.uvs, &lit_normals, &mesh.indices, p.delight)
            } else {
                (img, None)
            };
            let img = fit_size(img, p.texture_size.clamp(256, 8192));
            let mut png = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)?;
            (Some(png), light)
        }
        None => (None, None),
    };

    // The maps beside it go along as they are: turning the figure and its arms leaves them true,
    // for they are written relative to the surface.
    let mut textures: Vec<Vec<u8>> = texture.into_iter().collect();
    let base_map = (!textures.is_empty()).then_some(0);
    let side = p.texture_size.clamp(256, 8192);
    let mut keep = |map: Option<image::RgbImage>, side: u32| -> Result<Option<usize>> {
        let Some(map) = map else { return Ok(None) };
        let mut png = Vec::new();
        fit_size(map, side).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)?;
        textures.push(png);
        Ok(Some(textures.len() - 1))
    };
    let (orm_texture, normal_texture) = (keep(src.orm, side / 2)?, keep(src.normal, side)?);

    let skel = rig.skeleton();
    let clips = crate::motion::standard_clips(&rig, &skel, &p.motion);
    let mut skel = skel;
    if p.rest_pose == "idle" {
        crate::humanoid::rest_in_idle(&mut skel, &rig, &p.motion);
    }
    // Blend shapes: the forge's face fields, laid over this face at its nose.
    let (morphs, face_fit) = if p.face_morphs {
        match fit_head(&mesh, &rig) {
            Some((head, nose)) => {
                let m = crate::face::morphs_for(&head, &mesh);
                (m, json!({"nose_tip": nose.to_array(), "head_center": head.c.to_array(), "head_scale": head.hs}))
            }
            None => (Vec::new(), json!("no nose found; no blend shapes")),
        }
    } else {
        (Vec::new(), Value::Null)
    };
    let morph_targets: Vec<String> =
        if morphs.is_empty() { Vec::new() } else { crate::face::MORPHS.iter().map(|s| s.to_string()).collect() };
    let output_triangles = mesh.triangle_count();
    let material = PbrMaterial {
        name: "body".into(),
        base_color: if base_map.is_some() { [1.0, 1.0, 1.0, src.color[3]] } else { src.color },
        metallic: if orm_texture.is_some() { 1.0 } else { 0.0 },
        roughness: if orm_texture.is_some() { 1.0 } else { 0.75 },
        texture: base_map,
        orm_texture,
        normal_texture,
        // Skin and cloth share one material here; a little scattering keeps skin warm in shade.
        subsurface: 0.35,
        ..Default::default()
    };
    Ok(Asset {
        name: p.name.clone(),
        parts: vec![Part { name: "body".into(), mesh, material: 0, morphs }],
        materials: vec![material],
        textures,
        skeleton: Some(skel),
        clips,
        extras: json!({
            "forge": "rig",
            "conventions": "Y up, faces -Z, right is +X; the mesh is bound in an A-pose with unrotated bones; clip rotations are absolute local rotations",
            "rest_pose": p.rest_pose,
            "source": p.source,
            "source_triangles": source_triangles,
            "triangles": output_triangles,
            "scale": scale,
            "arm_angle_deg": [fit.arm[0].angle_deg(), fit.arm[1].angle_deg()],
            "light_removed": light,
            "face": face_fit,
            "morph_targets": morph_targets,
        }),
        morph_targets,
    })
}

const SIDES: [&str; 2] = ["l", "r"];

/// Where the forge's nose tip sits in its head frame (`face.rs`): the tip's ball, at its front.
const NOSE_TIP: Vec3 = Vec3::new(0.0, -0.0705, -0.1203);

/// Places the forge's head frame over a generated face. The nose tip is the one landmark a mesh
/// shows reliably (hair moves the crown and beards the chin): the most forward point near the
/// midline around where the rig expects the nose. The frame keeps the rig's head scale.
fn fit_head(mesh: &MeshData, rig: &Rig) -> Option<(crate::face::Head, Vec3)> {
    let mut head = crate::face::Head::new(rig);
    let expected = head.c + NOSE_TIP * head.hs;
    // Generated heads differ from the rig's by a few centimetres; the window allows that much,
    // and stays above the lips and below the brow, so neither a beard nor a fringe wins.
    let nose = mesh
        .positions
        .iter()
        .map(|p| Vec3::from_array(*p))
        .filter(|p| p.x.abs() < 0.02 * head.hs && (p.y - expected.y).abs() < 0.035 * head.hs)
        .filter(|p| p.z < head.c.z)
        .min_by(|a, b| a.z.partial_cmp(&b.z).unwrap_or(std::cmp::Ordering::Equal))?;
    // A tip far in front of or behind where this head puts it is something else (a hand, a prop).
    if (nose.z - expected.z).abs() > 0.06 * head.hs {
        return None;
    }
    head.c = nose - NOSE_TIP * head.hs;
    Some((head, nose))
}

fn side_sign(side: usize) -> f32 {
    if side == 0 { -1.0 } else { 1.0 }
}

/// The forge's rest arm direction for a side (left is -X).
fn canonical_arm(side: usize) -> Vec3 {
    let a = A_POSE_DEG.to_radians();
    Vec3::new(side_sign(side) * a.sin(), -a.cos(), 0.0)
}

/// One measured arm: where it hangs from and which way it points.
#[derive(Clone, Copy, Debug)]
struct Arm {
    /// The upper-arm joint (the shoulder ball).
    root: Vec3,
    /// Unit direction from the shoulder to the fingertips.
    dir: Vec3,
    /// Shoulder-to-fingertip length.
    length: f32,
}

impl Arm {
    /// Angle from hanging straight down, in degrees.
    fn angle_deg(&self) -> f32 {
        self.dir.dot(Vec3::NEG_Y).clamp(-1.0, 1.0).acos().to_degrees()
    }
}

/// Measurements that move the standard rig onto a body.
struct Fit {
    /// Joint positions with the torso and legs moved onto the body (arms still the rig's).
    joints: Vec<Vec3>,
    tails: Vec<Vec3>,
    arm: [Arm; 2],
}

impl Fit {
    /// The rig with these joints and the arms laid along `dir(side)` at their measured length.
    fn rig_with_arms(&self, canon: &Rig, dir: impl Fn(usize) -> Vec3) -> Rig {
        let mut r = canon.clone();
        r.joints = self.joints.clone();
        r.tails = self.tails.clone();
        for (side, s) in SIDES.iter().enumerate() {
            let (ua, el, wr) =
                (bone(&format!("upper_arm_{s}")), bone(&format!("lower_arm_{s}")), bone(&format!("hand_{s}")));
            // The rig's own proportions: upper arm, forearm and hand (the hand tail is 3/4 of it).
            let upper = (canon.joints[el] - canon.joints[ua]).length();
            let fore = (canon.joints[wr] - canon.joints[el]).length();
            let hand = (canon.tails[wr] - canon.joints[wr]).length() / 0.75;
            let k = self.arm[side].length / (upper + fore + hand);
            let d = dir(side).normalize();
            let root = self.arm[side].root;
            r.joints[ua] = root;
            r.tails[bone(&format!("shoulder_{s}"))] = root;
            r.joints[el] = root + d * upper * k;
            r.tails[ua] = r.joints[el];
            r.joints[wr] = r.joints[el] + d * fore * k;
            r.tails[el] = r.joints[wr];
            r.tails[wr] = r.joints[wr] + d * hand * k * 0.75;
        }
        r.head_center = r.joints[bone("head")] + (canon.head_center - canon.joints[bone("head")]);
        r
    }
}

/// Moves the standard rig onto the body: legs onto their cross-sections at knee and ankle, the
/// spine onto the middle of the torso's depth, and each arm onto the line from the shoulder to
/// the farthest fingertip.
fn measure(mesh: &MeshData, canon: &Rig) -> Fit {
    let s = canon.s;
    let pts: Vec<Vec3> = mesh.positions.iter().map(|p| Vec3::from_array(*p)).collect();
    let band = 0.02 * s;
    // Extents (x and z) of the points in a horizontal band, filtered by `keep`.
    let slice = |y: f32, keep: &dyn Fn(Vec3) -> bool| -> Option<(Vec2, Vec2)> {
        let mut lo = Vec2::splat(f32::MAX);
        let mut hi = Vec2::splat(f32::MIN);
        let mut n = 0;
        for p in &pts {
            if (p.y - y).abs() <= band && keep(*p) {
                lo = lo.min(Vec2::new(p.x, p.z));
                hi = hi.max(Vec2::new(p.x, p.z));
                n += 1;
            }
        }
        (n >= 3).then_some((lo, hi))
    };
    let mut joints = canon.joints.clone();
    let mut tails = canon.tails.clone();

    // Torso: each spine joint at the middle of the body's depth there.
    let torso = |x: f32| x.abs() < 0.1 * s;
    for name in ["hips", "spine", "chest", "neck", "head"] {
        let b = bone(name);
        if let Some((lo, hi)) = slice(joints[b].y, &|p| torso(p.x)) {
            let dz = (lo.y + hi.y) / 2.0 - joints[b].z;
            joints[b].z += dz;
            tails[b].z += dz;
        }
    }
    // Spine tails meet the next joint up.
    for (lower, upper) in [("hips", "spine"), ("spine", "chest"), ("chest", "neck"), ("neck", "head")] {
        tails[bone(lower)] = joints[bone(upper)];
    }
    let chest_z = joints[bone("chest")].z;

    // Legs: the middle of each leg's cross-section at the knee and the ankle. Hands can hang at
    // knee height in a T- or A-pose, so only points close to the body count.
    for (side, s_) in SIDES.iter().enumerate() {
        let sx = side_sign(side);
        let leg = |p: Vec3| p.x * sx > 0.0 && p.x.abs() < 0.22 * s;
        let (thigh, shin, foot, toes) = (
            bone(&format!("thigh_{s_}")),
            bone(&format!("shin_{s_}")),
            bone(&format!("foot_{s_}")),
            bone(&format!("toes_{s_}")),
        );
        let knee = slice(joints[shin].y, &leg).map(|(lo, hi)| (lo + hi) / 2.0);
        let ankle = slice(joints[foot].y, &leg).map(|(lo, hi)| (lo + hi) / 2.0);
        if let Some(k) = knee {
            let d = Vec3::new(k.x - joints[shin].x, 0.0, k.y - joints[shin].z);
            joints[shin] += d;
            tails[thigh] = joints[shin];
            // The hip sits over the knee, as in the rig.
            joints[thigh].x += d.x;
            joints[thigh].z = joints[bone("hips")].z;
        }
        if let Some(a) = ankle {
            let d = Vec3::new(a.x - joints[foot].x, 0.0, a.y - joints[foot].z);
            joints[foot] += d;
            tails[shin] = joints[foot];
            joints[toes] += d;
            tails[foot] = joints[toes];
            tails[toes] += d;
        }
    }

    // Arms: from the shoulder joint (at the chest's depth) to the farthest point on that side
    // above the knees, which is the fingertips whether the arms are out or angled down.
    let arm = [0, 1].map(|side| {
        let sx = side_sign(side);
        let s_ = SIDES[side];
        let mut root = joints[bone(&format!("upper_arm_{s_}"))];
        root.z = chest_z + (root.z - canon.joints[bone("chest")].z);
        joints[bone(&format!("shoulder_{s_}"))].z = chest_z;
        let y_lo = canon.joints[bone(&format!("shin_{s_}"))].y;
        let tip = pts
            .iter()
            .filter(|p| p.y > y_lo && p.y < canon.joints[bone("head")].y)
            .max_by(|a, b| (a.x * sx).partial_cmp(&(b.x * sx)).unwrap_or(std::cmp::Ordering::Equal))
            .copied()
            .unwrap_or(root + canonical_arm(side));
        let v = tip - root;
        Arm { root, dir: v.normalize_or(canonical_arm(side)), length: v.length().max(0.3 * s) }
    });
    Fit { joints, tails, arm }
}

/// [`skin_weights`] on the mesh with its UV seams closed, handed back to every vertex. Generated
/// meshes split each seam vertex into copies with different neighbours; weighting them apart
/// (the weights are smoothed over neighbours) gives the copies different weights, and every pose
/// then pulls the seam open into a crack. Welded, coincident copies always move together.
fn welded_weights(r: &Rig, mesh: &MeshData, allow: impl Fn(Vec3, usize) -> bool) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    use std::collections::HashMap;
    let mut node_of: HashMap<[i32; 3], u32> = HashMap::new();
    let mut welded = MeshData::default();
    let vnode: Vec<u32> = mesh
        .positions
        .iter()
        .map(|p| {
            *node_of.entry(weld_key(Vec3::from_array(*p))).or_insert_with(|| {
                welded.positions.push(*p);
                welded.positions.len() as u32 - 1
            })
        })
        .collect();
    for t in mesh.indices.as_chunks::<3>().0 {
        let w = t.map(|i| vnode[i as usize]);
        if w[0] != w[1] && w[1] != w[2] && w[2] != w[0] {
            welded.indices.extend(w);
        }
    }
    let (j, w) = skin_weights(r, &welded, allow);
    (vnode.iter().map(|&n| j[n as usize]).collect(), vnode.iter().map(|&n| w[n as usize]).collect())
}

/// Which bone owns each point of the surface, by distance along the surface.
///
/// Distance-only weighting goes wrong where body parts touch without being joined: a hand
/// hanging at the thigh is centimetres from the thigh bone through the air, so it would follow
/// the leg and tear when the arm lifts. Along the surface the hand is far from the thigh (up the
/// arm, across the chest, down the hip). Each bone seeds the points clearly its own, ownership
/// spreads over the welded surface by shortest path, and a bone may then weight only its own
/// region and its skeleton neighbours'.
struct SurfaceLabels {
    owner: std::collections::HashMap<[i32; 3], usize>,
}

impl SurfaceLabels {
    /// Arms and legs never share surface: what an arm bone owns may not follow the hips or a
    /// leg, and what the hips or a leg own may not follow an arm. The torso is weighted by
    /// distance alone, as the forge weights its own bodies.
    fn allows(&self, p: Vec3, b: usize) -> bool {
        let Some(&o) = self.owner.get(&weld_key(p)) else { return true };
        let (owner, bone) = (limb(o), limb(b));
        !matches!((owner, bone), (Limb::Arm, Limb::Leg) | (Limb::Leg, Limb::Arm))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Limb {
    Arm,
    Leg,
    Torso,
}

/// The hips count with the legs: a hand resting on the hip must not follow the pelvis either.
fn limb(b: usize) -> Limb {
    let name = BONES[b].0;
    if ["upper_arm", "lower_arm", "hand"].iter().any(|n| name.starts_with(n)) {
        Limb::Arm
    } else if name == "hips" || ["thigh", "shin", "foot", "toes"].iter().any(|n| name.starts_with(n)) {
        Limb::Leg
    } else {
        Limb::Torso
    }
}

/// Positions within 0.1 mm count as one point (UV seams split vertices that share a position).
fn weld_key(p: Vec3) -> [i32; 3] {
    (p * 10_000.0).round().as_ivec3().to_array()
}

fn surface_labels(r: &Rig, mesh: &MeshData) -> SurfaceLabels {
    use std::cmp::Ordering;
    use std::collections::{BinaryHeap, HashMap};
    // Weld split vertices into graph nodes.
    let mut node_of: HashMap<[i32; 3], usize> = HashMap::new();
    let mut pos: Vec<Vec3> = Vec::new();
    let vnode: Vec<usize> = mesh
        .positions
        .iter()
        .map(|p| {
            let p = Vec3::from_array(*p);
            *node_of.entry(weld_key(p)).or_insert_with(|| {
                pos.push(p);
                pos.len() - 1
            })
        })
        .collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); pos.len()];
    for t in mesh.indices.as_chunks::<3>().0 {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (a, b) = (vnode[a as usize], vnode[b as usize]);
            if a != b {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
    }
    // Seeds: for points along each bone's axis, the nearest surface point. The surface nearest
    // the inside of a hand is the hand, even where the hand rests on a thigh.
    #[derive(PartialEq)]
    struct Item(f32, usize, usize);
    impl Eq for Item {}
    impl PartialOrd for Item {
        fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for Item {
        fn cmp(&self, o: &Self) -> Ordering {
            o.0.partial_cmp(&self.0).unwrap_or(Ordering::Equal)
        }
    }
    let mut dist = vec![f32::INFINITY; pos.len()];
    let mut owner = vec![usize::MAX; pos.len()];
    let mut heap = BinaryHeap::new();
    for b in 0..BONES.len() {
        for f in [0.25f32, 0.5, 0.75] {
            let q = r.joints[b].lerp(r.tails[b], f);
            let nearest = (0..pos.len()).min_by(|&i, &j| {
                (pos[i] - q).length_squared().partial_cmp(&(pos[j] - q).length_squared()).unwrap_or(Ordering::Equal)
            });
            if let Some(i) = nearest
                && dist[i] > 0.0
            {
                dist[i] = 0.0;
                owner[i] = b;
                heap.push(Item(0.0, i, b));
            }
        }
    }
    while let Some(Item(d, i, b)) = heap.pop() {
        if d > dist[i] {
            continue;
        }
        for &j in &adj[i] {
            let nd = d + (pos[i] - pos[j]).length();
            if nd < dist[j] {
                dist[j] = nd;
                owner[j] = b;
                heap.push(Item(nd, j, b));
            }
        }
    }
    // Pieces no seed reached (generators leave inner shells and loose bits under the skin) take
    // the owner of the nearest labelled point, so they bend with the skin over them instead of
    // following any bone at all and showing through.
    let cell = 0.03 * r.s;
    let key = |p: Vec3| (p / cell).floor().as_ivec3();
    let mut grid: HashMap<glam::IVec3, Vec<usize>> = HashMap::new();
    for (i, &o) in owner.iter().enumerate() {
        if o != usize::MAX {
            grid.entry(key(pos[i])).or_default().push(i);
        }
    }
    if !grid.is_empty() {
        let lost: Vec<usize> = (0..pos.len()).filter(|&i| owner[i] == usize::MAX).collect();
        for i in lost {
            let c = key(pos[i]);
            let mut best = (f32::INFINITY, usize::MAX);
            for ring in 0i32..64 {
                for dx in -ring..=ring {
                    for dy in -ring..=ring {
                        for dz in -ring..=ring {
                            if dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                                continue;
                            }
                            for &j in grid.get(&(c + glam::IVec3::new(dx, dy, dz))).into_iter().flatten() {
                                let d = (pos[i] - pos[j]).length_squared();
                                if d < best.0 {
                                    best = (d, owner[j]);
                                }
                            }
                        }
                    }
                }
                // A hit in this ring can still be beaten by one in the next; one more ring settles it.
                if best.1 != usize::MAX && (ring as f32) * cell > best.0.sqrt() {
                    break;
                }
            }
            owner[i] = best.1;
        }
    }
    let owner = node_of.into_iter().filter(|(_, n)| owner[*n] != usize::MAX).map(|(k, n)| (k, owner[n])).collect();
    SurfaceLabels { owner }
}

pub(crate) fn bounds(mesh: &MeshData) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for p in &mesh.positions {
        lo = lo.min(Vec3::from_array(*p));
        hi = hi.max(Vec3::from_array(*p));
    }
    (lo, hi)
}

/// Every triangle of the default scene, node transforms applied, merged into one mesh, plus the
/// one base-color texture they share.
pub(crate) fn load_source(bytes: &[u8], base: Option<&Path>, maps: bool) -> Result<Source> {
    let bytes = velay_assets::normalize_gltf(bytes);
    let gltf::Gltf { document: doc, mut blob } = gltf::Gltf::from_slice(&bytes).context("the source is not glTF")?;
    let mut buffers = Vec::new();
    for b in doc.buffers() {
        buffers.push(match b.source() {
            gltf::buffer::Source::Bin => blob.take().ok_or_else(|| anyhow!("missing GLB binary chunk"))?,
            gltf::buffer::Source::Uri(uri) => read_uri(uri, base)?,
        });
    }
    let mut mesh = MeshData::default();
    let mut texture: Option<(usize, image::RgbImage)> = None;
    let (mut orm, mut normal) = (None, None);
    let decode = |img: gltf::Image<'_>, what: &str| -> Result<image::RgbImage> {
        let data = match img.source() {
            gltf::image::Source::View { view, .. } => buffers
                .get(view.buffer().index())
                .and_then(|b| b.get(view.offset()..view.offset() + view.length()))
                .ok_or_else(|| anyhow!("texture data out of range"))?
                .to_vec(),
            gltf::image::Source::Uri { uri, .. } => read_uri(uri, base)?,
        };
        Ok(image::load_from_memory(&data).with_context(|| format!("the source's {what} can't be decoded"))?.to_rgb8())
    };
    let mut color = [0.8, 0.8, 0.8, 1.0];
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("the source has no scene")?;
    let mut stack: Vec<(gltf::Node<'_>, Mat4)> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = stack.pop() {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        for c in node.children() {
            stack.push((c, world));
        }
        let Some(m) = node.mesh() else { continue };
        let normal_m = glam::Mat3::from_mat4(world).inverse().transpose();
        for prim in m.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|b| buffers.get(b.index()).map(|v| v.as_slice()));
            let Some(pos) = reader.read_positions() else { continue };
            let start = mesh.positions.len() as u32;
            let pos: Vec<[f32; 3]> = pos.map(|p| world.transform_point3(Vec3::from_array(p)).to_array()).collect();
            let count = pos.len();
            mesh.positions.extend(pos);
            match reader.read_normals() {
                Some(n) => {
                    mesh.normals.extend(n.map(|n| (normal_m * Vec3::from_array(n)).normalize_or(Vec3::Y).to_array()))
                }
                None => mesh.normals.extend(std::iter::repeat_n([0.0, 0.0, 0.0], count)),
            }
            match reader.read_tex_coords(0) {
                Some(uv) => mesh.uvs.extend(uv.into_f32()),
                None => mesh.uvs.extend(std::iter::repeat_n([0.0, 0.0], count)),
            }
            match reader.read_indices() {
                Some(idx) => mesh.indices.extend(idx.into_u32().map(|i| i + start)),
                None => mesh.indices.extend((0..count as u32).map(|i| i + start)),
            }
            let pbr = prim.material().pbr_metallic_roughness();
            color = pbr.base_color_factor();
            if let Some(info) = pbr.base_color_texture() {
                let img = info.texture().source();
                match &texture {
                    Some((i, _)) if *i == img.index() => {}
                    Some(_) => bail!(
                        "the source has several base-color textures; forge.rig takes one (Meshy and TRELLIS.2 write one)"
                    ),
                    None => {
                        let decoded = decode(img.clone(), "texture")?;
                        // The maps that lie over the same surface: how rough and metallic it is, and its fine relief.
                        if let Some(mr) = pbr.metallic_roughness_texture().filter(|_| maps) {
                            let mut map = decode(mr.texture().source(), "metallic-roughness map")?;
                            let shade = prim.material().occlusion_texture().map(|o| o.texture().source().index());
                            let (rough, metal) = (pbr.roughness_factor(), pbr.metallic_factor());
                            for px in map.pixels_mut() {
                                // Red is occlusion only if the source says so.
                                if shade != Some(mr.texture().source().index()) {
                                    px[0] = 255;
                                }
                                px[1] = (px[1] as f32 * rough) as u8;
                                px[2] = (px[2] as f32 * metal) as u8;
                            }
                            orm = Some(map);
                        }
                        if let Some(n) = prim.material().normal_texture().filter(|_| maps) {
                            let mut map = decode(n.texture().source(), "normal map")?;
                            strengthen(&mut map, n.scale());
                            normal = Some(map);
                        }
                        texture = Some((img.index(), decoded));
                    }
                }
            }
        }
    }
    if mesh.indices.is_empty() {
        bail!("the source has no triangles");
    }
    if mesh.normals.contains(&[0.0, 0.0, 0.0]) {
        vertex_normals(&mut mesh);
    }
    Ok(Source { mesh, texture: texture.map(|t| t.1), orm, normal, color })
}

/// Writes a normal map's strength into the map itself.
fn strengthen(map: &mut image::RgbImage, scale: f32) {
    if scale == 1.0 {
        return;
    }
    for px in map.pixels_mut() {
        let n = Vec3::from_array(px.0.map(|c| c as f32 / 127.5 - 1.0)) * Vec3::new(scale, scale, 1.0);
        px.0 = n.normalize_or(Vec3::Z).to_array().map(|c| ((c + 1.0) * 127.5).round() as u8);
    }
}

fn read_uri(uri: &str, base: Option<&Path>) -> Result<Vec<u8>> {
    use base64::Engine as _;
    if let Some(rest) = uri.strip_prefix("data:") {
        let (_, data) = rest.split_once(";base64,").ok_or_else(|| anyhow!("unsupported data URI"))?;
        return base64::engine::general_purpose::STANDARD.decode(data).context("bad base64 in data URI");
    }
    let p = base.map(|b| b.join(uri)).unwrap_or_else(|| uri.into());
    std::fs::read(&p).with_context(|| format!("cannot read {}", p.display()))
}

/// Area-weighted vertex normals.
fn vertex_normals(mesh: &mut MeshData) {
    let mut acc = vec![Vec3::ZERO; mesh.positions.len()];
    for t in mesh.indices.as_chunks::<3>().0 {
        let p = |i: u32| Vec3::from_array(mesh.positions[i as usize]);
        let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        for &i in t {
            acc[i as usize] += n;
        }
    }
    mesh.normals = acc.into_iter().map(|n| n.normalize_or(Vec3::Y).to_array()).collect();
}

fn srgb_to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

/// Divides the generator's light out of the texture. Each texel the mesh covers gets the
/// surface normal there (rasterized in UV space); brightness is fitted as `a + b·n` by least
/// squares, and every covered texel is divided by that light (relative to its mean) raised to
/// `strength`. Returns the fitted light, for the record.
pub(crate) fn delight(
    img: &image::RgbImage,
    uvs: &[[f32; 2]],
    normals: &[[f32; 3]],
    indices: &[u32],
    strength: f32,
) -> (image::RgbImage, Option<Value>) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if uvs.len() != normals.len() || w == 0 || h == 0 {
        return (img.clone(), None);
    }
    let mut nmap: Vec<Option<Vec3>> = vec![None; w * h];
    for t in indices.as_chunks::<3>().0 {
        let uv = |i: u32| Vec2::from_array(uvs[i as usize]) * Vec2::new(w as f32, h as f32);
        let nm = |i: u32| Vec3::from_array(normals[i as usize]);
        let (a, b, c) = (uv(t[0]), uv(t[1]), uv(t[2]));
        let lo = a.min(b).min(c).floor().max(Vec2::ZERO);
        let hi = a.max(b).max(c).ceil().min(Vec2::new(w as f32 - 1.0, h as f32 - 1.0));
        let area = (b - a).perp_dot(c - a);
        if area.abs() < 1e-12 {
            continue;
        }
        for y in lo.y as usize..=hi.y.max(lo.y) as usize {
            for x in lo.x as usize..=hi.x.max(lo.x) as usize {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let wa = (b - p).perp_dot(c - p) / area;
                let wb = (c - p).perp_dot(a - p) / area;
                let wc = 1.0 - wa - wb;
                if wa < -0.01 || wb < -0.01 || wc < -0.01 {
                    continue;
                }
                let n = (nm(t[0]) * wa + nm(t[1]) * wb + nm(t[2]) * wc).normalize_or(Vec3::Y);
                nmap[y * w + x] = Some(n);
            }
        }
    }
    // Least squares for lum ≈ c0 + c1 nx + c2 ny + c3 nz (normal equations, f64).
    let lum = |p: &image::Rgb<u8>| {
        0.2126 * srgb_to_linear(p[0]) + 0.7152 * srgb_to_linear(p[1]) + 0.0722 * srgb_to_linear(p[2])
    };
    let mut ata = [[0.0f64; 4]; 4];
    let mut atb = [0.0f64; 4];
    let mut covered = 0usize;
    for (i, n) in nmap.iter().enumerate() {
        let Some(n) = n else { continue };
        let x = [1.0, n.x as f64, n.y as f64, n.z as f64];
        let l = lum(img.get_pixel((i % w) as u32, (i / w) as u32)) as f64;
        for r in 0..4 {
            for c in 0..4 {
                ata[r][c] += x[r] * x[c];
            }
            atb[r] += x[r] * l;
        }
        covered += 1;
    }
    if covered < 100 {
        return (img.clone(), None);
    }
    // A little ridge on the directional terms: a direction the surface never faces fits to no
    // light instead of leaving the system singular.
    for (d, row) in ata.iter_mut().enumerate().skip(1) {
        row[d] += 1e-4 * covered as f64;
    }
    let Some(c) = solve4(ata, atb) else { return (img.clone(), None) };
    if c[0] <= 1e-6 {
        return (img.clone(), None);
    }
    let dir = Vec3::new(c[1] as f32, c[2] as f32, c[3] as f32);
    let mut out = img.clone();
    for (i, n) in nmap.iter().enumerate() {
        let Some(n) = n else { continue };
        let shade = ((c[0] as f32 + dir.dot(*n)) / c[0] as f32).clamp(0.35, 3.0);
        let k = shade.powf(-strength.clamp(0.0, 1.0));
        let px = out.get_pixel_mut((i % w) as u32, (i / w) as u32);
        for ch in 0..3 {
            px[ch] = linear_to_srgb(srgb_to_linear(px[ch]) * k);
        }
    }
    let light = json!({
        "direction": dir.normalize_or(Vec3::Z).to_array(),
        "contrast": dir.length() / c[0] as f32,
        "mean": c[0],
        "texels": covered,
    });
    (out, Some(light))
}

/// Solves a 4x4 linear system by Gaussian elimination with partial pivoting.
fn solve4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let piv = (col..4).max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap())?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..4 {
            let f = a[r][col] / a[col][col];
            let pivot_row = a[col];
            for (x, p) in a[r].iter_mut().zip(pivot_row).skip(col) {
                *x -= f * p;
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0; 4];
    for r in (0..4).rev() {
        let s: f64 = (r + 1..4).map(|c| a[r][c] * x[c]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// Shrinks a texture so its larger side is at most `max` (never enlarges).
fn fit_size(img: image::RgbImage, max: u32) -> image::RgbImage {
    let big = img.width().max(img.height());
    if big <= max {
        return img;
    }
    let k = max as f32 / big as f32;
    let (w, h) = (((img.width() as f32) * k).round() as u32, ((img.height() as f32) * k).round() as u32);
    image::imageops::resize(&img, w.max(1), h.max(1), image::imageops::FilterType::Triangle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(v: Value) -> RigParams {
        serde_json::from_value(v).unwrap()
    }

    /// Armour stays metal: what the generator painted beside the colour comes along, at its size.
    #[test]
    fn the_maps_beside_the_colour_come_along() {
        let hp: HumanoidParams = serde_json::from_value(json!({
            "name": "probe", "height": 1.8, "detail": "low", "triangle_budget": 6000, "textures": false,
            "hair": {"style": "none"}
        }))
        .unwrap();
        let mut made = crate::humanoid::build(&hp, None).unwrap();
        let png = |c: [u8; 3]| {
            let mut out = Vec::new();
            image::RgbImage::from_pixel(1024, 1024, image::Rgb(c))
                .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
                .unwrap();
            out
        };
        made.textures = vec![png([200, 160, 60]), png([255, 80, 240]), png([128, 128, 255])];
        for part in &mut made.parts {
            part.mesh.uvs = part.mesh.positions.iter().map(|p| [p[0] * 0.4 + 0.5, p[1] * 0.4]).collect();
            part.mesh.tangents.clear();
        }
        for m in &mut made.materials {
            (m.texture, m.orm_texture, m.normal_texture) = (Some(0), Some(1), Some(2));
            (m.metallic, m.roughness) = (1.0, 0.5);
        }
        let glb = crate::glb::write_glb(&made).unwrap();
        let ask = |maps: bool| {
            let p = params(json!({"name": "r", "source": "x.glb", "facing": "-z", "triangle_budget": 4000,
                                  "texture_size": 512, "face_morphs": false, "maps": maps}));
            build_from_bytes(&p, &glb, None).unwrap()
        };
        let a = ask(true);
        let m = &a.materials[0];
        assert_eq!((m.texture, m.orm_texture, m.normal_texture, m.metallic), (Some(0), Some(1), Some(2), 1.0));
        let orm = image::load_from_memory(&a.textures[1]).unwrap().to_rgb8();
        assert_eq!((orm.width(), orm.get_pixel(9, 9).0), (256, [255, 40, 240]), "roughness takes in its factor");
        assert_eq!(image::load_from_memory(&a.textures[2]).unwrap().width(), 512);
        let plain = ask(false);
        assert_eq!((plain.textures.len(), plain.materials[0].metallic), (1, 0.0));
        // A map nobody asked for isn't even read: a broken one stops nothing.
        made.textures[2] = b"not a picture".to_vec();
        let glb = crate::glb::write_glb(&made).unwrap();
        assert!(load_source(&glb, None, false).is_ok());
        let told = load_source(&glb, None, true).err().unwrap();
        assert!(told.to_string().contains("normal map"), "{told}");
    }

    #[test]
    fn a_normal_maps_strength_goes_into_it() {
        let mut map = image::RgbImage::from_pixel(1, 1, image::Rgb([218, 128, 218]));
        strengthen(&mut map, 1.0);
        assert_eq!(map.get_pixel(0, 0).0, [218, 128, 218]);
        // Leaning 45 degrees; at no strength it is flat, and twice as strong it leans about 63.
        let mut twice = map.clone();
        strengthen(&mut twice, 2.0);
        assert!((twice.get_pixel(0, 0).0[0] as i32 - 242).abs() <= 1, "{:?}", twice.get_pixel(0, 0));
        strengthen(&mut map, 0.0);
        assert_eq!(map.get_pixel(0, 0).0, [128, 128, 255]);
    }

    /// A forge humanoid, written out and fed back in as if a generator had made it: the rig must
    /// find its arms where the forge put them, bind every vertex, and carry every clip.
    #[test]
    fn a_forge_body_comes_back_rigged() {
        let hp: HumanoidParams = serde_json::from_value(json!({
            "name": "probe", "height": 1.8, "detail": "low", "triangle_budget": 9000, "textures": false,
            "hair": {"style": "short"}
        }))
        .unwrap();
        let glb = crate::glb::write_glb(&crate::humanoid::build(&hp, None).unwrap()).unwrap();
        let p = params(json!({"name": "probe_rigged", "source": "x.glb", "height": 1.7, "facing": "-z",
                              "triangle_budget": 6000}));
        let a = build_from_bytes(&p, &glb, None).unwrap();
        let skel = a.skeleton.as_ref().unwrap();
        assert_eq!(skel.bones.len(), BONES.len());
        assert!(!a.clips.is_empty());
        let m = &a.parts[0].mesh;
        assert!(m.triangle_count() <= 6000, "{}", m.triangle_count());
        assert_eq!(m.joints.len(), m.positions.len());
        for w in &m.weights {
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-3);
        }
        let (lo, hi) = bounds(m);
        assert!((hi.y - lo.y - 1.7).abs() < 0.03, "scaled to the height asked for: {}", hi.y - lo.y);
        // The forge sculpts in its own A-pose, so the measured arms are near it.
        // The face is found and gets the forge's blend shapes.
        assert_eq!(a.morph_targets.len(), crate::face::MORPHS.len(), "{}", a.extras["face"]);
        let blink = crate::face::MORPHS.iter().position(|n| *n == "blink").unwrap();
        assert!(a.parts[0].morphs[blink].iter().any(|d| d.iter().any(|x| x.abs() > 1e-4)), "blink moves something");
        let arms = a.extras["arm_angle_deg"].as_array().unwrap();
        for a in arms {
            let deg = a.as_f64().unwrap() as f32;
            assert!((deg - A_POSE_DEG).abs() < 8.0, "arm at {deg}°");
        }
        // Left-side vertices hang from left bones only.
        for (p, j) in m.positions.iter().zip(&m.joints) {
            if p[0] < -0.15 {
                assert!(!BONES[j[0] as usize].0.ends_with("_r"), "a left vertex on a right bone");
            }
        }
    }

    #[test]
    fn a_hand_at_the_thigh_belongs_to_the_arm() {
        // A hand hanging a centimetre from the thigh, as generated A-poses hold them: a box for
        // the thigh and a box for the hand beside it, with the rig's hand moved there.
        let hp: HumanoidParams = serde_json::from_value(json!({"name": "probe", "height": 1.8})).unwrap();
        let mut r = Rig::new(&hp);
        let thigh = (r.j("thigh_r") + r.j("shin_r")) / 2.0;
        let hand = thigh + Vec3::new(0.07 + 0.01 + 0.04, 0.0, 0.0);
        let (h, l) = (bone("hand_r"), bone("lower_arm_r"));
        r.joints[h] = hand + Vec3::Y * 0.05;
        r.tails[h] = hand - Vec3::Y * 0.05;
        r.tails[l] = r.joints[h];
        let mut mesh = MeshData::default();
        let mut add_box = |c: Vec3, e: Vec3| {
            let base = mesh.positions.len() as u32;
            for k in 0..8u32 {
                let sgn = |bit: u32| if k & bit == 0 { -1.0 } else { 1.0 };
                mesh.positions.push((c + Vec3::new(sgn(1), sgn(2), sgn(4)) * e).to_array());
            }
            for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
                mesh.indices.extend([f[0], f[1], f[2], f[0], f[2], f[3]].map(|i| base + i));
            }
        };
        add_box(thigh, Vec3::new(0.07, 0.2, 0.07));
        // A flat hand, wide toward the thigh: its inner face is nearer the thigh bone (relative
        // to the bones' flesh radii) than the hand bone, so distance alone would give it away.
        add_box(hand, Vec3::new(0.04, 0.05, 0.015));
        let inner = Vec3::new(hand.x - 0.04, hand.y - 0.05, hand.z - 0.015);
        let labels = surface_labels(&r, &mesh);
        assert!(!labels.allows(inner, bone("thigh_r")), "the hand's inner face does not follow the thigh");
        assert!(labels.allows(inner, h));
    }

    #[test]
    fn seam_copies_share_their_weights() {
        // A strip of quads along the right arm, with the middle column split into two copies
        // (a UV seam): both copies must get the same weights, or posing opens the seam.
        let hp: HumanoidParams = serde_json::from_value(json!({"name": "probe", "height": 1.8})).unwrap();
        let r = Rig::new(&hp);
        let (a, b) = (r.j("upper_arm_r"), r.j("hand_r"));
        let mut mesh = MeshData::default();
        let up = Vec3::new(0.0, 0.0, 0.04);
        for k in 0..5 {
            let p = a.lerp(b, k as f32 / 4.0);
            mesh.positions.push((p - up).to_array());
            mesh.positions.push((p + up).to_array());
        }
        // Copies of column 2 (vertices 4 and 5) used only by the quads to its right.
        mesh.positions.push(mesh.positions[4]);
        mesh.positions.push(mesh.positions[5]);
        let quad = |m: &mut MeshData, l0: u32, l1: u32, r0: u32, r1: u32| m.indices.extend([l0, r0, r1, l0, r1, l1]);
        quad(&mut mesh, 0, 1, 2, 3);
        quad(&mut mesh, 2, 3, 4, 5);
        quad(&mut mesh, 10, 11, 6, 7);
        quad(&mut mesh, 6, 7, 8, 9);
        let (j, w) = welded_weights(&r, &mesh, |_, _| true);
        assert_eq!((j[4], w[4]), (j[10], w[10]));
        assert_eq!((j[5], w[5]), (j[11], w[11]));
    }

    #[test]
    fn delight_divides_out_a_front_light() {
        // A quad facing +Z and one facing -Z, mapped side by side: the front half is painted
        // twice as bright, as a generator lighting from the front would.
        let uvs = vec![[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]];
        let normals = vec![[0.0, 0.0, 1.0]; 4].into_iter().chain(vec![[0.0, 0.0, -1.0]; 4]).collect::<Vec<_>>();
        let indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let img = image::RgbImage::from_fn(64, 32, |x, _| {
            if x < 32 { image::Rgb([200, 160, 130]) } else { image::Rgb([150, 120, 98]) }
        });
        let (out, light) = delight(&img, &uvs, &normals, &indices, 1.0);
        let light = light.unwrap();
        assert!(light["direction"][2].as_f64().unwrap() > 0.9, "{light}");
        let (f, b) = (out.get_pixel(10, 10), out.get_pixel(50, 10));
        assert!((f[0] as i32 - b[0] as i32).abs() <= 3, "front {f:?} and back {b:?} even out");
    }
}
