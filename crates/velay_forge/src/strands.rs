//! Hair and fur as strands: thousands of thin tapered tubes that grow from the surface of another mesh, in
//! clumps that are combed, hang, curl and lie on what they grow from. The result is skinned to the bones
//! under its roots and has bones of its own along a few of its clumps, which `BoneSprings` swings.

use crate::face::Head;
use crate::glb::{Asset, Part, PbrMaterial, read_glb};
use crate::hair::above_hairline;
use crate::humanoid::{HumanoidParams, Rig};
use crate::noise::{hash, perlin3, unit};
use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::Path;
use velay_core::Transform;
use velay_core::mesh::{Bone, MeshData, Skeleton};

/// What `forge.strands` takes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StrandParams {
    pub name: String,
    /// The `.glb` it grows from.
    pub source: String,
    /// Only from the parts whose name contains this.
    pub part: String,
    /// Only where this bone carries the surface most.
    pub bone: String,
    /// Only within this box, in the mesh's own space.
    pub within: Option<Within>,
    /// Only where a person's hair grows, for a source with the forge's `head` bone.
    pub scalp: bool,
    pub count: u32,
    /// In metres, as are the others.
    pub length: f32,
    /// How much of its length a strand may lack.
    pub uneven: f32,
    pub thickness: f32,
    pub segments: u32,
    /// Which way it is combed, in the mesh's own space; longer is firmer.
    pub comb: [f32; 3],
    /// How flat it leaves the surface: 0 straight up, 1 along it, the way it is combed and hangs.
    pub lie: f32,
    /// How much it hangs, 0 to 1.
    pub gravity: f32,
    pub clump: f32,
    /// Strands in one clump.
    pub clump_size: u32,
    pub curl: f32,
    /// The length of hair that makes one turn of a curl.
    pub curl_length: f32,
    pub frizz: f32,
    pub color: [f32; 3],
    pub tip_color: Option<[f32; 3]>,
    /// Clumps with bones of their own, for `BoneSprings` to swing.
    pub guides: u32,
    pub stiffness: f32,
    pub seed: u32,
}

/// A box to grow in.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Within {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for StrandParams {
    fn default() -> Self {
        StrandParams {
            name: String::new(),
            source: String::new(),
            part: String::new(),
            bone: String::new(),
            within: None,
            scalp: false,
            count: 5000,
            length: 0.12,
            uneven: 0.3,
            thickness: 0.0009,
            segments: 6,
            comb: [0.0; 3],
            lie: 0.6,
            gravity: 0.5,
            clump: 0.6,
            clump_size: 20,
            curl: 0.0,
            curl_length: 0.05,
            frizz: 0.1,
            color: [0.09, 0.05, 0.03],
            tip_color: None,
            guides: 12,
            stiffness: 2.5,
            seed: 1,
        }
    }
}

/// A point of the surface it grows from.
#[derive(Clone, Copy)]
struct Root {
    at: Vec3,
    up: Vec3,
    joints: [u16; 4],
    weights: [f32; 4],
}

/// The surface around a place, to keep strands out of it.
struct Ground {
    cell: f32,
    near: HashMap<[i32; 3], Vec<(Vec3, Vec3)>>,
}

impl Ground {
    fn key(&self, p: Vec3) -> [i32; 3] {
        (p / self.cell).floor().as_ivec3().to_array()
    }

    /// `p`, moved out to `over` above the surface where it is nearer than that.
    fn clear(&self, p: Vec3, over: f32) -> Vec3 {
        let k = self.key(p);
        let mut best: Option<(f32, Vec3, Vec3)> = None;
        for i in 0..27 {
            let c = [k[0] + i % 3 - 1, k[1] + i / 3 % 3 - 1, k[2] + i / 9 - 1];
            for (at, up) in self.near.get(&c).into_iter().flatten() {
                let d = at.distance_squared(p);
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, *at, *up));
                }
            }
        }
        match best {
            Some((_, at, up)) if (p - at).dot(up) < over => p + up * (over - (p - at).dot(up)),
            _ => p,
        }
    }
}

/// Spread over the triangles of `mesh` by their area, `n` points, the same ones every time.
fn spread(mesh: &MeshData, n: usize, seed: u32) -> Vec<Root> {
    let at = |i: u32| Vec3::from_array(mesh.positions[i as usize]);
    let tris: Vec<[u32; 3]> = mesh.indices.as_chunks::<3>().0.to_vec();
    let mut sum = 0.0f64;
    let areas: Vec<f64> = tris
        .iter()
        .map(|t| {
            sum += ((at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).length() * 0.5) as f64;
            sum
        })
        .collect();
    if sum <= 0.0 || !sum.is_finite() {
        return Vec::new();
    }
    let skinned = mesh.joints.len() == mesh.positions.len() && mesh.weights.len() == mesh.positions.len();
    (0..n)
        .map(|i| {
            let r = |salt: u32| unit(hash(hash(i as u32 ^ seed.wrapping_mul(0x9e37_79b9)).wrapping_add(salt)));
            // One in each equal share of the area, so they are even without a pattern.
            let want = (i as f64 + r(1) as f64) / n as f64 * sum;
            let t = tris[areas.partition_point(|a| *a < want).min(tris.len() - 1)];
            let (a, b) = (r(2).sqrt(), r(3));
            let w = [1.0 - a, a * (1.0 - b), a * b];
            let normal = |i: u32| mesh.normals.get(i as usize).map_or(Vec3::ZERO, |n| Vec3::from_array(*n));
            let flat = (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).normalize_or(Vec3::Y);
            let (mut joints, mut weights) = ([0; 4], [0.0; 4]);
            if skinned {
                // Where three corners meet no more bones matter than four.
                let mut by: Vec<(u16, f32)> = Vec::new();
                for (i, w) in t.iter().zip(w) {
                    for (j, k) in mesh.joints[*i as usize].iter().zip(mesh.weights[*i as usize]) {
                        match by.iter_mut().find(|b| b.0 == *j) {
                            Some(b) => b.1 += k * w,
                            None => by.push((*j, k * w)),
                        }
                    }
                }
                by.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                for (i, (j, k)) in by.into_iter().take(4).enumerate() {
                    (joints[i], weights[i]) = (j, k);
                }
            }
            Root {
                at: at(t[0]) * w[0] + at(t[1]) * w[1] + at(t[2]) * w[2],
                up: (normal(t[0]) * w[0] + normal(t[1]) * w[1] + normal(t[2]) * w[2]).normalize_or(flat),
                joints,
                weights,
            }
        })
        .collect()
}

/// Grows the strands of `p`.
pub fn build(p: &StrandParams, project_root: Option<&Path>) -> Result<Asset> {
    ensure!(!p.source.is_empty(), "forge.strands needs a \"source\": the .glb the strands grow from");
    let path = project_root.map_or_else(|| Path::new(&p.source).to_path_buf(), |r| r.join(&p.source));
    let bytes = std::fs::read(&path).with_context(|| format!("cannot read {:?}", p.source))?;
    grow(p, &bytes)
}

/// As [`build`], from the bytes of the source.
pub fn grow(p: &StrandParams, bytes: &[u8]) -> Result<Asset> {
    let numbers =
        [p.length, p.uneven, p.thickness, p.lie, p.gravity, p.clump, p.curl, p.curl_length, p.frizz, p.stiffness];
    ensure!(numbers.iter().chain(&p.comb).all(|v| v.is_finite()), "every number of forge.strands must be finite");
    ensure!(p.length > 0.0 && p.thickness > 0.0, "`length` and `thickness` are in metres, above 0");
    let (count, segments) = (p.count.clamp(1, 60_000) as usize, p.segments.clamp(2, 24) as usize);
    let src = read_glb(bytes).with_context(|| format!("{:?} is not a readable .glb", p.source))?;
    let mut mesh = MeshData::default();
    for (_, m, _) in src.parts.iter().filter(|(n, ..)| n.contains(&p.part)) {
        let base = mesh.positions.len() as u32;
        mesh.positions.extend_from_slice(&m.positions);
        mesh.normals.extend_from_slice(&m.normals);
        mesh.normals.resize(mesh.positions.len(), [0.0; 3]);
        mesh.joints.extend_from_slice(&m.joints);
        mesh.joints.resize(mesh.positions.len(), [0; 4]);
        mesh.weights.extend_from_slice(&m.weights);
        mesh.weights.resize(mesh.positions.len(), [1.0, 0.0, 0.0, 0.0]);
        mesh.indices.extend(m.indices.iter().map(|i| i + base));
    }
    if mesh.indices.len() < 3 {
        let names: Vec<&str> = src.parts.iter().map(|x| x.0.as_str()).collect();
        bail!("no part of {:?} has {:?} in its name; its parts are {names:?}", p.source, p.part);
    }
    // A thing without bones gets one, so what grows on it can still swing.
    let mut skel = src.skeleton.unwrap_or_else(|| Skeleton {
        bones: vec![Bone {
            name: "root".into(),
            parent: None,
            rest: Transform::default(),
            inverse_bind: Mat4::IDENTITY.to_cols_array(),
        }],
    });
    // (The file says which points make a triangle and which bones move them, and may say it wrong.)
    ensure!(
        mesh.indices.iter().all(|i| (*i as usize) < mesh.positions.len())
            && mesh.joints.iter().flatten().all(|j| (*j as usize) < skel.bones.len()),
        "{:?} is damaged: it names points or bones that it doesn't have",
        p.source
    );
    let bone = match p.bone.is_empty() {
        true => None,
        false => Some(skel.bones.iter().position(|b| b.name == p.bone).with_context(|| {
            let names: Vec<&str> = skel.bones.iter().map(|b| b.name.as_str()).collect();
            format!("{:?} has no bone {:?}; it has {names:?}", p.source, p.bone)
        })? as u16),
    };
    let head = if p.scalp { Some(head_of(&skel)?) } else { None };
    let grows = |r: &Root| {
        let inside = p
            .within
            .is_none_or(|b| r.at.cmpge(Vec3::from_array(b.min)).all() && r.at.cmple(Vec3::from_array(b.max)).all());
        let heads = head.as_ref().is_none_or(|h| {
            skel.bones[r.joints[0] as usize].name == "head" && above_hairline((r.at - h.c) / h.hs, h.fem, h.old) > 0.0
        });
        inside && heads && bone.is_none_or(|b| r.joints[0] == b)
    };
    // How much of the surface that is, and then that many more.
    let tried = spread(&mesh, 20_000, p.seed ^ 0x51);
    let share = tried.iter().filter(|r| grows(r)).count() as f32 / tried.len().max(1) as f32;
    ensure!(
        share > 0.0,
        "nothing of {:?} is where the strands should grow (see `bone`, `within`, `part`, `scalp`)",
        p.source
    );
    let most = (count as f32 / share).min(3_000_000.0) as usize;
    let roots: Vec<Root> = spread(&mesh, most, p.seed).into_iter().filter(|r| grows(r)).collect();
    ensure!(!roots.is_empty(), "no strand found a place to grow; raise `count`");
    let mut ground = Ground { cell: (p.length * 0.2).clamp(0.004, 0.25), near: HashMap::new() };
    for r in tried {
        ground.near.entry(ground.key(r.at)).or_default().push((r.at, r.up));
    }

    // The middle strand of each clump, grown a step at a time; the others follow theirs.
    let rnd = |i: usize, salt: u32| {
        unit(hash(hash(i as u32 ^ p.seed.rotate_left(7)).wrapping_add(salt.wrapping_mul(0x9e37))))
    };
    let clumps = (roots.len() / p.clump_size.max(1) as usize).clamp(1, 4000);
    let comb = Vec3::from_array(p.comb).clamp_length_max(20.0);
    let step = p.length / segments as f32;
    let leaves = |up: Vec3| {
        let along = comb + Vec3::NEG_Y * p.gravity.clamp(0.0, 1.0) * 0.4;
        let along = along - up * along.dot(up);
        // Where it parts, and on a crown with no down to go by, it stands more, which covers the skin there.
        let along = along / (along.length() + 0.12);
        (up * (1.05 - p.lie.clamp(0.0, 1.0)) + along * p.lie.clamp(0.0, 1.0)).normalize_or(up)
    };
    let lies = p.thickness * 2.0;
    // (`roots` are in the order of the triangles: every so manieth is as even as they are.)
    let middles: Vec<(Root, Vec<Vec3>)> = (0..clumps)
        .map(|c| {
            let r = roots[c * roots.len() / clumps];
            let (mut at, mut way) = (r.at, leaves(r.up));
            let mut line = vec![at];
            for s in 0..segments {
                let t = s as f32 / segments as f32;
                let pull = comb + Vec3::NEG_Y * p.gravity.clamp(0.0, 1.0) * (0.3 + 1.7 * t);
                way = (way + pull * (5.0 / segments as f32)).normalize_or(way);
                at = ground.clear(at + way * step, lies + lies * 2.0 * rnd(c, 7));
                line.push(at);
            }
            (r, line)
        })
        .collect();

    let first = skel.bones.len();
    let chains = guide(&mut skel, &middles, p.guides.min(64) as usize, segments);
    let (clump, frizz) = (p.clump.clamp(0.0, 1.0), p.frizz.clamp(0.0, 1.0) * p.length * 0.12);
    let (root_color, tip) = (Vec3::from_array(p.color), Vec3::from_array(p.tip_color.unwrap_or(p.color)));
    let mut out = MeshData::default();
    for (i, r) in roots.iter().enumerate() {
        let (c, (middle, line)) = middles
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.0.at.distance_squared(r.at).total_cmp(&b.1.0.at.distance_squared(r.at)))
            .unwrap();
        let long = 1.0 - p.uneven.clamp(0.0, 0.95) * rnd(i, 11);
        let (apart, turned) = (r.at - middle.at, rnd(c, 12) * TAU + rnd(i, 13) * 1.2);
        let mut points: Vec<Vec3> = (0..=segments)
            .map(|s| {
                let t = s as f32 / segments as f32;
                let x = t * long * segments as f32;
                let (a, part) = (x as usize, x.fract());
                let b = line[a].lerp(line[(a + 1).min(segments)], part);
                let mut at = b + apart * (1.0 - clump * t);
                if p.curl > 0.0 {
                    let along = (line[(a + 1).min(segments)] - line[a.min(segments - 1)]).normalize_or(r.up);
                    let (u, v) = along.any_orthonormal_pair();
                    let angle = turned + t * long * p.length / p.curl_length.max(1e-3) * TAU;
                    at +=
                        (u * angle.cos() + v * angle.sin() - u * turned.cos() - v * turned.sin()) * p.curl * t.min(0.3)
                            / 0.3;
                }
                let n = |k: f32| perlin3(Vec3::new(i as f32 * 0.37, t * 3.0, k), p.seed);
                at + Vec3::new(n(0.5), n(7.5), n(15.5)) * frizz * t
            })
            .collect();
        for q in &mut points[1..] {
            *q = ground.clear(*q, lies);
        }
        // A strand that starts inside the surface has no gap under it.
        points[0] = r.at - r.up * p.thickness;
        tube(&mut out, &points, p.thickness * (0.75 + 0.5 * rnd(i, 14)), rnd(i, 15));
        let shade = 0.75 + 0.5 * rnd(i, 16);
        for s in 0..=segments {
            let t = s as f32 / segments as f32;
            // Darker at the roots, where the others stand between it and the light.
            let color = root_color.lerp(tip, t) * shade * (0.45 + 0.55 * (t * 2.5).min(1.0));
            out.colors.extend([color.to_array(); 3]);
            let (j, w) = held(r, chains.get(nearest(&chains, middle.at)), first, t * long);
            out.joints.extend([j; 3]);
            out.weights.extend([w; 3]);
        }
    }
    // (It hangs as it was grown: pulled down once more it would sink into the head.)
    let springs: Vec<Value> = chains
        .iter()
        .map(|g| json!({"from": skel.bones[first + g.bone].name, "stiffness": p.stiffness.clamp(0.1, 30.0), "damping": 0.35, "gravity": 0.0}))
        .collect();
    Ok(Asset {
        name: p.name.clone(),
        parts: vec![Part { name: "strands".into(), mesh: out, material: 0, morphs: Vec::new() }],
        materials: vec![PbrMaterial {
            name: "strands".into(),
            base_color: [1.0; 4],
            roughness: 0.42,
            ..Default::default()
        }],
        skeleton: Some(skel),
        extras: json!({"forge": "strands", "source": p.source, "strands": roots.len(), "chains": springs}),
        ..Default::default()
    })
}

/// The forge's head where the skeleton has it.
fn head_of(skel: &Skeleton) -> Result<Head> {
    let i = skel.bones.iter().position(|b| b.name == "head");
    let i =
        i.context("`scalp` needs a figure with the forge's bones (forge.humanoid, forge.rig); use `within` here")?;
    let at = Mat4::from_cols_array(&skel.bones[i].inverse_bind).inverse().w_axis.truncate();
    let plain = Rig::new(&serde_json::from_value::<HumanoidParams>(json!({"name": ""}))?);
    let joint = plain.joints[crate::humanoid::BONES.iter().position(|b| b.0 == "head").unwrap_or(0)];
    let size = at.y / joint.y;
    ensure!(size.is_finite() && size > 0.01, "the head of this figure is not above its feet");
    let mut head = Head::new(&plain);
    (head.c, head.hs) = (at + (head.c - joint) * size, head.hs * size);
    Ok(head)
}

/// Bones of one clump: the first one's place among those added, and the root they stand for.
struct Chain {
    bone: usize,
    root: Vec3,
}

/// Bones along one clump's middle strand.
const LINKS: usize = 3;

/// Adds bones along `n` of the clumps, as far from each other as can be.
fn guide(skel: &mut Skeleton, middles: &[(Root, Vec<Vec3>)], n: usize, segments: usize) -> Vec<Chain> {
    let first = skel.bones.len();
    let mut out: Vec<Chain> = Vec::new();
    let mut far = vec![f32::MAX; middles.len()];
    for g in 0..n.min(middles.len()) {
        let c = (0..middles.len()).max_by(|a, b| far[*a].total_cmp(&far[*b]).then(b.cmp(a))).unwrap_or(0);
        let (r, line) = &middles[c];
        for (f, m) in far.iter_mut().zip(middles) {
            *f = f.min(m.0.at.distance(r.at));
        }
        let mut parent = r.joints[0];
        for l in 0..LINKS {
            let x = l as f32 / LINKS as f32 * segments as f32;
            let at = line[x as usize].lerp(line[(x as usize + 1).min(segments)], x.fract());
            let bind = Mat4::from_cols_array(&skel.bones[parent as usize].inverse_bind);
            // Unturned in the mesh's own space, whatever way the bone under it lies.
            let (_, turn, place) = (bind * Mat4::from_translation(at)).to_scale_rotation_translation();
            skel.bones.push(Bone {
                name: format!("strands_{g}_{l}"),
                parent: Some(parent),
                rest: Transform { translation: place, rotation: turn, ..Default::default() },
                inverse_bind: Mat4::from_translation(-at).to_cols_array(),
            });
            parent = (skel.bones.len() - 1) as u16;
        }
        out.push(Chain { bone: skel.bones.len() - LINKS - first, root: r.at });
    }
    out
}

fn nearest(chains: &[Chain], at: Vec3) -> usize {
    (0..chains.len())
        .min_by(|a, b| chains[*a].root.distance_squared(at).total_cmp(&chains[*b].root.distance_squared(at)))
        .unwrap_or(0)
}

/// Which bones hold a strand at `t` of its length: those under its root there, and further out more and more
/// those of its chain.
fn held(r: &Root, chain: Option<&Chain>, first: usize, t: f32) -> ([u16; 4], [f32; 4]) {
    let total: f32 = r.weights.iter().sum();
    let Some(chain) = chain else { return (r.joints, r.weights.map(|w| w / total.max(1e-6))) };
    let x = t * LINKS as f32;
    let link = (x as usize).min(LINKS - 1);
    // Each bone turns what lies beyond it, and hands over to the next as that one is reached.
    let own = ((x - link as f32) * 2.0).min(1.0);
    let bone = |l: usize| (first + chain.bone + l) as u16;
    if link > 0 {
        return ([bone(link - 1), bone(link), 0, 0], [1.0 - own, own, 0.0, 0.0]);
    }
    let two = (r.weights[0] + r.weights[1]).max(1e-6);
    let [a, b] = [r.weights[0] / two, r.weights[1] / two].map(|w| w * (1.0 - own));
    ([r.joints[0], r.joints[1], bone(0), 0], [a, b, own, 0.0])
}

/// A tapered tube of three sides through `points`.
fn tube(out: &mut MeshData, points: &[Vec3], thick: f32, across: f32) {
    let base = out.positions.len() as u32;
    let last = points.len() - 1;
    let mut side = Vec3::ZERO;
    for (i, at) in points.iter().enumerate() {
        let along = (points[(i + 1).min(last)] - points[i.saturating_sub(1)]).normalize_or(Vec3::Y);
        side = (side - along * side.dot(along)).normalize_or(along.any_orthonormal_vector());
        let t = i as f32 / last as f32;
        let radius = thick * 0.5 * (1.0 - 0.85 * t * t);
        for k in 0..3 {
            let n = Quat::from_axis_angle(along, k as f32 / 3.0 * TAU) * side;
            out.positions.push((*at + n * radius).to_array());
            out.normals.push(n.to_array());
            out.uvs.push([t, across + k as f32 * 0.01]);
            out.tangents.push([along.x, along.y, along.z, 1.0]);
        }
        if i > 0 {
            let (a, b) = (base + (i as u32 - 1) * 3, base + i as u32 * 3);
            for k in 0..3 {
                let n = (k + 1) % 3;
                out.indices.extend([a + k, a + n, b + n, a + k, b + n, b + k]);
            }
        }
    }
}
