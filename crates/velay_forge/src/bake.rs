//! The field bake: the full-detail signed distance field written into texture maps over a coarse
//! mesh, so fine form costs texels instead of voxels or triangles.
//!
//! For every texel of the part's atlas ([`crate::atlas`]) the bake takes the coarse mesh's point
//! and normal there and sphere-traces along the normal onto the fine field (`Sdf::fine`, with
//! `detail` nodes). At that point it reads:
//!
//! - the field gradient, written as a tangent-space normal in the MikkTSpace frame the renderer
//!   rebuilds (so the map bends the lit normal exactly back to the fine surface's);
//! - ambient occlusion, from field samples along the normal (how hemmed in the point is);
//! - curvature, from the field's Laplacian (convex positive, concave negative);
//! - height, the offset from the coarse mesh.
//!
//! Texels outside every chart are filled from their neighbours (dilation), so mip levels and
//! bilinear filtering never pull in the empty background. Every texel is computed on its own and
//! written to its own slot, so the bake is deterministic however rayon splits the work.

use crate::atlas::{Atlas, atlas};
use glam::{Mat3, Vec2, Vec3};
use rayon::prelude::*;
use velay_core::mesh::MeshData;

/// How a part is baked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakeSettings {
    /// Texels per metre (the atlas shrinks it if the cap forces).
    pub density: f32,
    /// Largest atlas side in texels.
    pub max_size: u32,
    /// Padding texels around every chart (and how far edges are bled).
    pub pad: u32,
}

impl Default for BakeSettings {
    fn default() -> Self {
        BakeSettings { density: 512.0, max_size: 2048, pad: 4 }
    }
}

/// Per-texel results the material layers read (all `size`², row-major; `covered` says which
/// texels belong to a chart rather than being bled into).
pub struct Channels {
    /// Ambient occlusion, 0 (hemmed in) .. 1 (open).
    pub ao: Vec<f32>,
    /// Curvature, about -1 (a tight crease) .. 0 (flat) .. 1 (a sharp ridge); `tanh` of the
    /// field's Laplacian times 1 cm.
    pub curvature: Vec<f32>,
    /// Offset from the coarse surface along its normal over the search reach, -1..1.
    pub height: Vec<f32>,
    /// How much the surface faces up (the fine normal's y), -1..1.
    pub up: Vec<f32>,
    /// World position of each texel on the coarse mesh (steady under detail: texture
    /// projections and noise masks read it without swimming).
    pub position: Vec<Vec3>,
    /// The coarse mesh's normal there.
    pub normal: Vec<Vec3>,
    pub covered: Vec<bool>,
}

/// A baked part: the atlas mesh (with MikkTSpace tangents) and its maps.
pub struct Baked {
    pub mesh: MeshData,
    pub size: u32,
    pub density: f32,
    pub charts: usize,
    /// Tangent-space normal map, RGB = xyz * 0.5 + 0.5.
    pub normal: image::RgbaImage,
    pub channels: Channels,
    /// Share of chart texels that two triangles both claim (overlapping UVs), 0..1.
    pub overlap: f32,
}

/// Bakes `field` (world space, metres) over the coarse `mesh`. `reach` is how far from the coarse
/// surface the fine one can be (the largest detail amplitude plus the meshing error).
pub fn bake(mesh: &MeshData, field: &(dyn Fn(Vec3) -> f32 + Sync), reach: f32, s: BakeSettings) -> Baked {
    let Atlas { mesh: mut m, size, density, charts, .. } = atlas(mesh, s.density, s.max_size, s.pad);
    m.tangents = velay_assets::generate_tangents(&m);
    let n = size as usize;
    let texel = 1.0 / density;
    let reach = reach.max(texel * 2.0);
    let (lo, hi) = m.bounds();
    let extent = (hi - lo).max_element().max(texel);

    // Rasterize: each texel centre takes the first triangle that covers it.
    let tris = m.indices.as_chunks::<3>().0;
    let mut owner = vec![u32::MAX; n * n];
    let mut twice = 0usize;
    for (ti, t) in tris.iter().enumerate() {
        let uv = |i: u32| Vec2::from_array(m.uvs[i as usize]) * size as f32;
        let (p0, p1, p2) = (uv(t[0]), uv(t[1]), uv(t[2]));
        let area = (p1 - p0).perp_dot(p2 - p0);
        if area.abs() < 1e-12 {
            continue;
        }
        let a = p0.min(p1).min(p2).floor().max(Vec2::ZERO);
        let b = p0.max(p1).max(p2).ceil().min(Vec2::splat(n as f32));
        for y in a.y as usize..b.y as usize {
            for x in a.x as usize..b.x as usize {
                let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let w0 = (p1 - c).perp_dot(p2 - c) / area;
                let w1 = (p2 - c).perp_dot(p0 - c) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let slot = &mut owner[y * n + x];
                if *slot == u32::MAX {
                    *slot = ti as u32;
                } else if w0 > 0.02 && w1 > 0.02 && w2 > 0.02 {
                    twice += 1;
                }
            }
        }
    }

    struct Texel {
        normal: [u8; 3],
        ao: f32,
        curvature: f32,
        height: f32,
        up: f32,
        position: Vec3,
        coarse: Vec3,
    }
    let flat = Texel {
        normal: [128, 128, 255],
        ao: 1.0,
        curvature: 0.0,
        height: 0.0,
        up: 0.0,
        position: Vec3::ZERO,
        coarse: Vec3::Y,
    };
    let texels: Vec<Option<Texel>> = (0..n * n)
        .into_par_iter()
        .map(|i| {
            let ti = owner[i];
            if ti == u32::MAX {
                return None;
            }
            let t = &tris[ti as usize];
            let (x, y) = (i % n, i / n);
            let uv = |k: u32| Vec2::from_array(m.uvs[k as usize]) * size as f32;
            let (p0, p1, p2) = (uv(t[0]), uv(t[1]), uv(t[2]));
            let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let area = (p1 - p0).perp_dot(p2 - p0);
            let w = [(p1 - c).perp_dot(p2 - c) / area, (p2 - c).perp_dot(p0 - c) / area];
            let w = [w[0], w[1], 1.0 - w[0] - w[1]];
            let lerp3 = |f: &dyn Fn(u32) -> Vec3| f(t[0]) * w[0] + f(t[1]) * w[1] + f(t[2]) * w[2];
            let p = lerp3(&|k| Vec3::from_array(m.positions[k as usize]));
            // Interpolated, not renormalized: the frame the shader rebuilds per pixel.
            let nv = lerp3(&|k| Vec3::from_array(m.normals[k as usize]));
            let tv = lerp3(&|k| glam::Vec4::from_array(m.tangents[k as usize]).truncate());
            let hand = m.tangents[t[0] as usize][3];
            let dir = nv.normalize_or(Vec3::Y);

            // Onto the fine surface along the normal (the field is close to a distance).
            let mut off = 0.0f32;
            for _ in 0..10 {
                let d = field(p + dir * off);
                off = (off - d).clamp(-reach, reach);
                if d.abs() < texel * 0.01 {
                    break;
                }
            }
            if field(p + dir * off).abs() > texel * 2.0 {
                off = 0.0; // lost (thin walls, deep overhangs): keep the coarse surface
            }
            let q = p + dir * off;

            // Gradient and Laplacian at texel scale: finer detail than a texel would alias.
            let h = texel * 0.75;
            let f0 = field(q);
            let fx = (field(q + Vec3::X * h), field(q - Vec3::X * h));
            let fy = (field(q + Vec3::Y * h), field(q - Vec3::Y * h));
            let fz = (field(q + Vec3::Z * h), field(q - Vec3::Z * h));
            let g = Vec3::new(fx.0 - fx.1, fy.0 - fy.1, fz.0 - fz.1);
            let hn = if g.length_squared() > 1e-20 { g.normalize() } else { dir };
            let lap = (fx.0 + fx.1 + fy.0 + fy.1 + fz.0 + fz.1 - 6.0 * f0) / (h * h);

            // Occlusion: field samples along the normal from detail scale out to form scale.
            let (r0, r1) = ((reach * 1.5).max(texel * 2.0), (extent * 0.06).max(reach * 6.0));
            let mut occ = 0.0;
            for k in 0..5 {
                let dd = r0 * (r1 / r0).powf(k as f32 / 4.0);
                occ += ((dd - field(q + hn * dd)) / dd).clamp(0.0, 1.0);
            }
            let ao = (1.0 - occ / 5.0 * 1.3).clamp(0.15, 1.0);

            // The tangent-space normal: the shader computes normalize(M * ts) with
            // M = [T, cross(N, T) * w, N] from the interpolated vertex frame; invert that.
            let bv = nv.cross(tv) * hand;
            let mtx = Mat3::from_cols(tv, bv, nv);
            let ts = if mtx.determinant().abs() > 1e-12 { mtx.inverse() * hn } else { Vec3::Z };
            let ts = ts.normalize_or(Vec3::Z);
            let ts = if ts.z < 0.05 { Vec3::new(ts.x, ts.y, 0.05).normalize() } else { ts };
            let enc = |v: f32| ((v * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            Some(Texel {
                normal: [enc(ts.x), enc(ts.y), enc(ts.z)],
                ao,
                curvature: (lap * 0.01).tanh(),
                height: off / reach,
                up: hn.y,
                position: p,
                coarse: dir,
            })
        })
        .collect();

    // Bleed chart edges outward, a ring at a time, from the previous ring only.
    let covered: Vec<bool> = texels.iter().map(Option::is_some).collect();
    let mut grid: Vec<Option<Texel>> = texels;
    for _ in 0..(s.pad * 2).max(2) {
        let fill: Vec<(usize, Texel)> = (0..n * n)
            .into_par_iter()
            .filter(|&i| grid[i].is_none())
            .filter_map(|i| {
                let (x, y) = ((i % n) as i64, (i / n) as i64);
                let mut acc = [0.0f32; 7];
                let mut cnt = 0.0;
                let mut pos = Vec3::ZERO;
                let mut coarse = Vec3::ZERO;
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= n as i64 || ny >= n as i64 {
                        continue;
                    }
                    if let Some(t) = &grid[ny as usize * n + nx as usize] {
                        for (a, c) in acc.iter_mut().zip(t.normal) {
                            *a += c as f32;
                        }
                        acc[3] += t.ao;
                        acc[4] += t.curvature;
                        acc[5] += t.height;
                        acc[6] += t.up;
                        pos += t.position;
                        coarse += t.coarse;
                        cnt += 1.0;
                    }
                }
                (cnt > 0.0).then(|| {
                    let a = acc.map(|v| v / cnt);
                    (
                        i,
                        Texel {
                            normal: [a[0].round() as u8, a[1].round() as u8, a[2].round() as u8],
                            ao: a[3],
                            curvature: a[4],
                            height: a[5],
                            up: a[6],
                            position: pos / cnt,
                            coarse: coarse.normalize_or(Vec3::Y),
                        },
                    )
                })
            })
            .collect();
        if fill.is_empty() {
            break;
        }
        for (i, t) in fill {
            grid[i] = Some(t);
        }
    }

    let get = |i: usize| grid[i].as_ref().unwrap_or(&flat);
    let normal = image::RgbaImage::from_fn(size, size, |x, y| {
        let t = get(y as usize * n + x as usize);
        image::Rgba([t.normal[0], t.normal[1], t.normal[2], 255])
    });
    let channels = Channels {
        ao: (0..n * n).map(|i| get(i).ao).collect(),
        curvature: (0..n * n).map(|i| get(i).curvature).collect(),
        height: (0..n * n).map(|i| get(i).height).collect(),
        up: (0..n * n).map(|i| get(i).up).collect(),
        position: (0..n * n).map(|i| get(i).position).collect(),
        normal: (0..n * n).map(|i| get(i).coarse).collect(),
        covered,
    };
    let chart_texels = channels.covered.iter().filter(|c| **c).count().max(1);
    Baked { mesh: m, size, density, charts, normal, channels, overlap: twice as f32 / chart_texels as f32 }
}

/// Encodes an image as PNG (deterministic: same pixels, same bytes).
pub fn png(img: &image::RgbaImage) -> Vec<u8> {
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png).expect("PNG encoding to memory");
    out
}

/// The ORM map from baked occlusion and per-texel roughness and metallic (0..1 each).
pub fn orm_image(size: u32, ao: &[f32], roughness: &[f32], metallic: &[f32]) -> image::RgbaImage {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    image::RgbaImage::from_fn(size, size, |x, y| {
        let i = (y * size + x) as usize;
        image::Rgba([b(ao[i]), b(roughness[i]), b(metallic[i]), 255])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesher::mesh_sdf;
    use crate::sdf::{Compiled, MaterialSpec, Node};
    use serde_json::json;

    fn baked(v: serde_json::Value, voxel: f32, density: f32) -> Baked {
        let n: Node = serde_json::from_value(v).unwrap();
        let c = Compiled::new(&n, MaterialSpec::default()).unwrap();
        let (lo, hi) = c.sdf.bounds();
        let m = mesh_sdf(&c, lo, hi, voxel).mesh;
        bake(&m, &|p| c.sdf.fine(p), voxel + 0.01, BakeSettings { density, max_size: 1024, pad: 3 })
    }

    #[test]
    fn a_smooth_shape_bakes_flat_normals_and_open_ao() {
        let b = baked(json!({"type": "sphere", "radius": 0.4}), 0.04, 128.0);
        let px: Vec<&image::Rgba<u8>> =
            b.normal.pixels().zip(&b.channels.covered).filter(|(_, c)| **c).map(|(p, _)| p).collect();
        // The coarse mesh already has the field's normals: the map stays near flat blue.
        let tilted = px.iter().filter(|p| (p[0] as i32 - 128).abs() > 20 || (p[1] as i32 - 128).abs() > 20).count();
        assert!(tilted * 50 < px.len(), "{tilted} of {} texels tilted", px.len());
        let ao: f32 = b.channels.ao.iter().zip(&b.channels.covered).filter(|(_, c)| **c).map(|(a, _)| a).sum::<f32>()
            / px.len() as f32;
        assert!(ao > 0.9, "a sphere is open everywhere, ao {ao}");
        assert!(b.overlap < 0.001, "overlap {}", b.overlap);
    }

    #[test]
    fn detail_shows_in_the_maps_not_the_mesh_and_bakes_the_same_twice() {
        let tree = json!({"type": "detail", "pattern": "cells", "amplitude": 0.01, "frequency": 10, "width": 0.12,
            "child": {"type": "cylinder", "radius": 0.25, "height": 1.0}});
        let plain = json!({"type": "cylinder", "radius": 0.25, "height": 1.0});
        let a = baked(tree.clone(), 0.03, 160.0);
        let p = baked(plain, 0.03, 160.0);
        // The same coarse mesh, give or take the grid shifting with the detail's wider bounds:
        // the mesher never saw the detail.
        let (va, vp) = (a.mesh.positions.len() as f32, p.mesh.positions.len() as f32);
        assert!((va / vp - 1.0).abs() < 0.02, "{va} vs {vp} vertices");
        // Cracks: tilted normals, occluded grooves and concave curvature in the maps.
        let tilted = |b: &Baked| {
            b.normal
                .pixels()
                .zip(&b.channels.covered)
                .filter(|(p, c)| **c && (p[0] as i32 - 128).abs() + (p[1] as i32 - 128).abs() > 40)
                .count()
        };
        assert!(tilted(&a) > tilted(&p) * 5 + 200, "{} vs {}", tilted(&a), tilted(&p));
        let creases = a.channels.curvature.iter().zip(&a.channels.covered).filter(|(c, k)| **k && **c < -0.5).count();
        assert!(creases > 100, "{creases} crease texels");
        let dark = a.channels.ao.iter().zip(&a.channels.covered).filter(|(o, k)| **k && **o < 0.8).count();
        assert!(dark > 100, "{dark} occluded texels");
        // The map is exact: decoding each texel and rebuilding the normal the way the shader
        // does (interpolated frame, bitangent from the cross product) lands on the fine field's
        // normal, to within 8-bit quantisation, on both sides of every chart seam.
        let n: Node = serde_json::from_value(tree.clone()).unwrap();
        let c = Compiled::new(&n, MaterialSpec::default()).unwrap();
        let tris = a.mesh.indices.as_chunks::<3>().0;
        let (mut checked, mut off) = (0, 0);
        for t in tris.iter().step_by(7) {
            let at = |w: [f32; 3]| {
                let lerp = |f: &dyn Fn(u32) -> Vec3| f(t[0]) * w[0] + f(t[1]) * w[1] + f(t[2]) * w[2];
                let p = lerp(&|k| Vec3::from_array(a.mesh.positions[k as usize]));
                let nv = lerp(&|k| Vec3::from_array(a.mesh.normals[k as usize]));
                let tv = lerp(&|k| glam::Vec4::from_array(a.mesh.tangents[k as usize]).truncate());
                let uv = Vec2::from_array(a.mesh.uvs[t[0] as usize]) * w[0]
                    + Vec2::from_array(a.mesh.uvs[t[1] as usize]) * w[1]
                    + Vec2::from_array(a.mesh.uvs[t[2] as usize]) * w[2];
                (p, nv, tv, uv)
            };
            // The texel holding the centroid, evaluated at that texel's centre.
            let (_, _, _, uv) = at([1.0 / 3.0; 3]);
            let px = (uv * a.size as f32).floor();
            let c2 = px + Vec2::splat(0.5);
            let u = |k: u32| Vec2::from_array(a.mesh.uvs[k as usize]) * a.size as f32;
            let (p0, p1, p2) = (u(t[0]), u(t[1]), u(t[2]));
            let area = (p1 - p0).perp_dot(p2 - p0);
            if area.abs() < 1e-9 {
                continue;
            }
            let w0 = (p1 - c2).perp_dot(p2 - c2) / area;
            let w1 = (p2 - c2).perp_dot(p0 - c2) / area;
            if w0 < 0.0 || w1 < 0.0 || w0 + w1 > 1.0 {
                continue; // that texel belongs to a neighbour
            }
            let (p, nv, tv, _) = at([w0, w1, 1.0 - w0 - w1]);
            let texel = a.normal.get_pixel(px.x as u32, px.y as u32);
            let ts = Vec3::new(texel[0] as f32, texel[1] as f32, texel[2] as f32) / 127.5 - Vec3::ONE;
            let bv = nv.cross(tv) * a.mesh.tangents[t[0] as usize][3];
            let shaded = (tv * ts.x + bv * ts.y + nv * ts.z).normalize();
            // The fine normal where the bake found the fine surface.
            let dir = nv.normalize();
            let mut o = 0.0f32;
            for _ in 0..10 {
                o -= c.sdf.fine(p + dir * o);
            }
            let q = p + dir * o;
            let h = 0.75 / a.density;
            let g = Vec3::new(
                c.sdf.fine(q + Vec3::X * h) - c.sdf.fine(q - Vec3::X * h),
                c.sdf.fine(q + Vec3::Y * h) - c.sdf.fine(q - Vec3::Y * h),
                c.sdf.fine(q + Vec3::Z * h) - c.sdf.fine(q - Vec3::Z * h),
            )
            .normalize();
            checked += 1;
            if shaded.dot(g) < 0.97 {
                off += 1;
            }
        }
        assert!(off * 50 < checked, "{off} of {checked} rebuilt normals miss the fine surface's");

        // Deterministic to the byte.
        let again = baked(tree, 0.03, 160.0);
        assert_eq!(png(&a.normal), png(&again.normal));
        assert_eq!(a.channels.ao, again.channels.ao);
    }
}
