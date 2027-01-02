//! `forge.splat_from_mesh`: bakes a textured mesh (a generated prop, creature or figure) into a
//! Gaussian splat cloud, so it can stand in a splat world drawn the same way the world is: its
//! own painted colour shown as is, soft-edged, with no lit-mesh look next to a painting.
//!
//! Splats are scattered over the surface in proportion to area (deterministic, so the same mesh
//! always bakes the same cloud), each a flat Gaussian lying in the surface with the texture's
//! colour at that point. Like `forge.rig`, the generator's painted-in light is divided out first
//! and the mesh is turned and scaled to the forge's conventions (Y up, facing -Z, feet on y = 0).
//! The result is a standard 3DGS `.ply` for the `Splat` component.

use crate::rigging::{bounds, delight, load_source};
use anyhow::{Context, Result, bail};
use glam::{Quat, Vec2, Vec3};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// `forge.splat_from_mesh` params.
#[derive(Clone, Debug, Deserialize)]
pub struct SplatParams {
    pub name: String,
    /// Project path of the source GLB.
    pub source: String,
    /// Height in meters (feet on y = 0). Omit to keep the source's size.
    #[serde(default)]
    pub height: Option<f32>,
    /// Which way the source faces: "+z" (glTF's front, what generators write) or "-z".
    #[serde(default = "d_facing")]
    pub facing: String,
    /// Number of splats.
    #[serde(default = "d_count")]
    pub count: u32,
    /// How much of the generator's painted light to remove, 0..1.
    #[serde(default = "d_one")]
    pub delight: f32,
    /// Splat size relative to the spacing between them (1 covers the surface without gaps).
    #[serde(default = "d_one")]
    pub size: f32,
}

fn d_facing() -> String {
    "+z".into()
}
fn d_count() -> u32 {
    200_000
}
fn d_one() -> f32 {
    1.0
}

/// The degree-0 spherical harmonic constant: a splat's colour is `0.5 + SH_C0 * f_dc`.
const SH_C0: f32 = 0.282_094_8;

/// Bakes the cloud for a request: `(ply bytes, info)`.
pub fn bake(params: &Value, project_root: Option<&Path>) -> Result<(Vec<u8>, Value)> {
    let p: SplatParams = serde_json::from_value(params.clone()).context("bad forge.splat_from_mesh params")?;
    let root = project_root.context("forge.splat_from_mesh reads its source from the project; open one first")?;
    let path = root.join(&p.source);
    let bytes = std::fs::read(&path).with_context(|| format!("no source model at {:?} in the project", p.source))?;
    bake_bytes(&p, &bytes, path.parent())
}

/// [`bake`] on GLB bytes in memory.
pub fn bake_bytes(p: &SplatParams, bytes: &[u8], base: Option<&Path>) -> Result<(Vec<u8>, Value)> {
    let flip = match p.facing.as_str() {
        "+z" => true,
        "-z" => false,
        other => bail!("facing must be \"+z\" or \"-z\", got {other:?}"),
    };
    if !(100..=5_000_000).contains(&p.count) {
        bail!("count must be 100..5000000, got {}", p.count);
    }
    let src = load_source(bytes, base, false)?;
    let mut mesh = src.mesh;
    if flip {
        for v in mesh.positions.iter_mut().chain(mesh.normals.iter_mut()) {
            v[0] = -v[0];
            v[2] = -v[2];
        }
    }
    let (lo, hi) = bounds(&mesh);
    let scale = match p.height {
        Some(h) if h > 0.0 => h / (hi.y - lo.y).max(1e-6),
        Some(h) => bail!("height must be above 0, got {h}"),
        None => 1.0,
    };
    let offset = Vec3::new(-(lo.x + hi.x) / 2.0, -lo.y, -(lo.z + hi.z) / 2.0);
    for v in mesh.positions.iter_mut() {
        *v = ((Vec3::from_array(*v) + offset) * scale).to_array();
    }
    let texture = match src.texture {
        Some(img) if p.delight > 0.0 => Some(delight(&img, &mesh.uvs, &mesh.normals, &mesh.indices, p.delight).0),
        other => other,
    };

    // Area-weighted triangle choice.
    let pos = |i: u32| Vec3::from_array(mesh.positions[i as usize]);
    let tris = mesh.indices.as_chunks::<3>().0;
    let mut cdf = Vec::with_capacity(tris.len());
    let mut total = 0.0f64;
    for t in tris {
        total += 0.5 * (pos(t[1]) - pos(t[0])).cross(pos(t[2]) - pos(t[0])).length() as f64;
        cdf.push(total);
    }
    if total <= 0.0 {
        bail!("the source has no surface area");
    }
    let n = p.count as usize;
    // Spacing between neighbouring splats; each covers about that much of the surface.
    let spacing = (total as f32 / n as f32).sqrt();
    let sigma = spacing * 0.75 * p.size.clamp(0.1, 10.0);
    let (log_t, log_n) = (sigma.ln(), (sigma * 0.15).ln());
    // An opacity of 0.92 as a logit.
    let opacity = (0.92f32 / 0.08).ln();
    let fallback = Vec3::from_slice(&src.color[..3]).map(|c| c.powf(1.0 / 2.2));

    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut out = Vec::with_capacity(n * 17 * 4 + 512);
    let header = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {n}\n{}end_header\n",
        [
            "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1",
            "rot_2", "rot_3"
        ]
        .iter()
        .map(|p| format!("property float {p}\n"))
        .collect::<String>()
    );
    out.extend_from_slice(header.as_bytes());
    let (tw, th) = texture.as_ref().map(|t| (t.width() as f32, t.height() as f32)).unwrap_or((1.0, 1.0));
    for _ in 0..n {
        let r = next() as f64 * total;
        let k = cdf.partition_point(|&c| c < r).min(tris.len() - 1);
        let t = tris[k];
        let (mut u, mut v) = (next(), next());
        if u + v > 1.0 {
            (u, v) = (1.0 - u, 1.0 - v);
        }
        let w = 1.0 - u - v;
        let x = pos(t[0]) * w + pos(t[1]) * u + pos(t[2]) * v;
        let face = (pos(t[1]) - pos(t[0])).cross(pos(t[2]) - pos(t[0])).normalize_or(Vec3::Y);
        let nm = |i: u32| mesh.normals.get(i as usize).map(|n| Vec3::from_array(*n)).unwrap_or(face);
        let normal = (nm(t[0]) * w + nm(t[1]) * u + nm(t[2]) * v).normalize_or(face);
        let color = match &texture {
            Some(img) => {
                let uv = |i: u32| Vec2::from_array(mesh.uvs[i as usize]);
                let q = uv(t[0]) * w + uv(t[1]) * u + uv(t[2]) * v;
                let px = img.get_pixel(
                    ((q.x.rem_euclid(1.0) * tw) as u32).min(img.width() - 1),
                    ((q.y.rem_euclid(1.0) * th) as u32).min(img.height() - 1),
                );
                Vec3::new(px[0] as f32, px[1] as f32, px[2] as f32) / 255.0
            }
            None => fallback,
        };
        // Flat in the surface: the splat's local z is the normal.
        let q = Quat::from_rotation_arc(Vec3::Z, normal);
        let dc = (color - Vec3::splat(0.5)) / SH_C0;
        for f in [x.x, x.y, x.z, dc.x, dc.y, dc.z, opacity, log_t, log_t, log_n, q.w, q.x, q.y, q.z] {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    let (blo, bhi) = bounds(&mesh);
    Ok((
        out,
        json!({
            "splats": n,
            "source_triangles": tris.len(),
            "scale": scale,
            "size": (bhi - blo).to_array(),
            "splat_sigma_m": sigma,
            "conventions": "Y up, faces -Z, base on y = 0; colours are display-referred (Splat.true_color)",
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_body_bakes_into_a_cloud_on_its_surface() {
        let hp: crate::humanoid::HumanoidParams = serde_json::from_value(
            json!({"name": "probe", "detail": "low", "triangle_budget": 6000, "textures": false}),
        )
        .unwrap();
        let glb = crate::glb::write_glb(&crate::humanoid::build(&hp, None).unwrap()).unwrap();
        let p: SplatParams = serde_json::from_value(
            json!({"name": "s", "source": "x.glb", "facing": "-z", "count": 2000, "height": 1.5}),
        )
        .unwrap();
        let (ply, info) = bake_bytes(&p, &glb, None).unwrap();
        let end = ply.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
        assert!(std::str::from_utf8(&ply[..end]).unwrap().contains("element vertex 2000"));
        assert_eq!(ply.len() - end, 2000 * 14 * 4);
        // Every splat lies within the body's height, which was scaled to 1.5 m.
        for i in 0..2000 {
            let y = f32::from_le_bytes(ply[end + i * 56 + 4..end + i * 56 + 8].try_into().unwrap());
            assert!((-0.01..=1.51).contains(&y), "splat {i} at y {y}");
        }
        assert_eq!(info["splats"], 2000);
        // The same mesh always bakes the same cloud.
        assert_eq!(bake_bytes(&p, &glb, None).unwrap().0, ply);
    }
}
