//! Explicit mesh generators: lathe, loft, sweep and extrude. These build clean, UV-mapped
//! topology directly (no voxels), which suits turned and drawn forms — pots, columns, rails,
//! ropes, walls — better than an SDF.
//!
//! UVs are parametric and metric: `v` runs along the form (the profile, the stack of sections,
//! the curve) in meters, and `u` runs around it in meters of circumference rounded to whole
//! texture repeats, so a tiling texture wraps without a seam and keeps the same texel size on a
//! thin rope and a thick trunk. `build_uv(scale)` multiplies both by `scale` repeats per meter.

use anyhow::{Result, bail};
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;
use velay_core::mesh::MeshData;

fn d_segments() -> u32 {
    32
}
fn d_true() -> bool {
    true
}
fn d_sharp() -> f32 {
    35.0
}

/// Revolves a 2D profile `[[radius, y], ...]` (bottom to top) around the Y axis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lathe {
    pub profile: Vec<[f32; 2]>,
    #[serde(default = "d_segments")]
    pub segments: u32,
    /// Profile corners sharper than this (degrees) get a hard edge.
    #[serde(default = "d_sharp")]
    pub sharp_angle: f32,
}

/// A cross-section for [`Loft`]: a circle, an ellipse or a closed polygon in its XZ plane.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Section {
    /// Section centre.
    #[serde(default)]
    pub center: [f32; 3],
    #[serde(default)]
    pub radius: Option<f32>,
    /// Ellipse radii along X and Z.
    #[serde(default)]
    pub radii: Option<[f32; 2]>,
    /// Closed polygon `[[x, z], ...]`, counter-clockwise seen from above.
    #[serde(default)]
    pub points: Option<Vec<[f32; 2]>>,
    /// Rotation about Y in degrees.
    #[serde(default)]
    pub rotate: f32,
}

/// Skins a surface through cross-sections stacked along Y (any order of centres works).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Loft {
    pub sections: Vec<Section>,
    #[serde(default = "d_segments")]
    pub segments: u32,
    #[serde(default = "d_true")]
    pub caps: bool,
}

/// Sweeps a circle (or a polygon) along a smooth curve through `path` points.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sweep {
    pub path: Vec<[f32; 3]>,
    #[serde(default)]
    pub radius: Option<f32>,
    /// Radius at the end of the path (tapers linearly); defaults to `radius`.
    #[serde(default)]
    pub radius_end: Option<f32>,
    /// Profile polygon `[[x, y], ...]` in the curve's normal plane, instead of a circle.
    #[serde(default)]
    pub profile: Option<Vec<[f32; 2]>>,
    #[serde(default = "d_segments")]
    pub segments: u32,
    /// Samples along the curve per path segment.
    #[serde(default = "d_steps")]
    pub steps_per_segment: u32,
    #[serde(default = "d_true")]
    pub caps: bool,
    /// Join the end back to the start (a ring, a loop of rope).
    #[serde(default)]
    pub closed: bool,
}

fn d_steps() -> u32 {
    8
}

/// Extrudes a closed polygon `[[x, z], ...]` (counter-clockwise from above) upward by `height`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Extrude {
    pub polygon: Vec<[f32; 2]>,
    #[serde(default = "d_height")]
    pub height: f32,
}

fn d_height() -> f32 {
    1.0
}

/// Builds a mesh from connected strips of rings. Each ring is a closed loop of the same vertex
/// count; consecutive rings in a strip are joined. Normals are smoothed around each ring
/// (across the UV seam) and along a strip, but not between strips, which is how hard edges
/// are made.
///
/// `v_coord` is each ring's `v`; `u_len` is how many texture repeats `u` spans around each strip.
fn strips_mesh(strips: &[Vec<Vec<Vec3>>], v_coord: &[Vec<f32>], u_len: &[f32]) -> MeshData {
    let mut out = MeshData::default();
    for (s, strip) in strips.iter().enumerate() {
        if strip.len() < 2 {
            continue;
        }
        let n = strip[0].len();
        // Welded topology first, for seam-free normals.
        let mut welded = MeshData::default();
        for ring in strip {
            for p in ring {
                welded.positions.push(p.to_array());
            }
        }
        for r in 0..strip.len() - 1 {
            for i in 0..n {
                let a = (r * n + i) as u32;
                let b = (r * n + (i + 1) % n) as u32;
                let c = a + n as u32;
                let d = b + n as u32;
                welded.indices.extend([a, b, d, a, d, c]);
            }
        }
        welded.recompute_normals();
        // Unweld the seam: ring vertex count n+1 with u running 0..1.
        let base = out.positions.len() as u32;
        for (r, ring) in strip.iter().enumerate() {
            for i in 0..=n {
                let wi = r * n + i % n;
                out.positions.push(ring[i % n].to_array());
                out.normals.push(welded.normals[wi]);
                out.uvs.push([i as f32 / n as f32 * u_len[s], v_coord[s][r]]);
            }
        }
        let stride = (n + 1) as u32;
        for r in 0..strip.len() as u32 - 1 {
            for i in 0..n as u32 {
                let a = base + r * stride + i;
                let b = a + 1;
                let c = a + stride;
                let d = b + stride;
                out.indices.extend([a, b, d, a, d, c]);
            }
        }
    }
    out
}

/// Whole texture repeats around a ring of perimeter `len` meters (at least one, so it wraps).
fn wraps(len: f32, scale: f32) -> f32 {
    (len * scale).round().max(1.0)
}

/// Perimeter of a closed ring.
fn perimeter(ring: &[Vec3]) -> f32 {
    (0..ring.len()).map(|i| ring[i].distance(ring[(i + 1) % ring.len()])).sum()
}

/// A flat cap over a ring (fan from its centroid), planar-mapped in meters × `scale`.
/// `outward` picks which side faces out.
fn cap(out: &mut MeshData, ring: &[Vec3], outward: Vec3, scale: f32) {
    let c = ring.iter().copied().sum::<Vec3>() / ring.len() as f32;
    let base = out.positions.len() as u32;
    out.positions.push(c.to_array());
    out.normals.push(outward.to_array());
    out.uvs.push([0.0, 0.0]);
    let ax = outward.normalize_or(Vec3::Y).any_orthonormal_pair();
    for p in ring {
        out.positions.push(p.to_array());
        out.normals.push(outward.to_array());
        let d = *p - c;
        out.uvs.push([d.dot(ax.0) * scale, d.dot(ax.1) * scale]);
    }
    let n = ring.len() as u32;
    for i in 0..n {
        let (a, b) = (base + 1 + i, base + 1 + (i + 1) % n);
        // Choose winding so the face normal agrees with `outward`.
        let pa = Vec3::from_array(out.positions[a as usize]);
        let pb = Vec3::from_array(out.positions[b as usize]);
        if (pa - c).cross(pb - c).dot(outward) >= 0.0 {
            out.indices.extend([base, a, b]);
        } else {
            out.indices.extend([base, b, a]);
        }
    }
}

impl Lathe {
    /// The mesh with UVs at one texture repeat per meter.
    pub fn build(&self) -> Result<MeshData> {
        self.build_uv(1.0)
    }

    /// The mesh with UVs at `scale` repeats per meter: `v` up the profile, `u` around.
    pub fn build_uv(&self, scale: f32) -> Result<MeshData> {
        if self.profile.len() < 2 {
            bail!("lathe.profile needs at least 2 points [[radius, y], ...]");
        }
        let seg = self.segments.clamp(3, 512) as usize;
        let ring = |r: f32, y: f32| -> Vec<Vec3> {
            (0..seg)
                .map(|i| {
                    let a = i as f32 / seg as f32 * TAU;
                    Vec3::new(a.cos() * r.max(0.0), y, -a.sin() * r.max(0.0))
                })
                .collect()
        };
        let pts: Vec<Vec2> = self.profile.iter().map(|p| Vec2::from_array(*p)).collect();
        let cos_sharp = self.sharp_angle.to_radians().cos();
        let mut strips: Vec<Vec<Vec<Vec3>>> = vec![vec![]];
        let mut vs: Vec<Vec<f32>> = vec![vec![]];
        let mut acc = 0.0;
        for (i, p) in pts.iter().enumerate() {
            if i > 0 {
                acc += pts[i - 1].distance(*p);
            }
            let v = acc * scale;
            strips.last_mut().unwrap().push(ring(p.x, p.y));
            vs.last_mut().unwrap().push(v);
            if i > 0 && i + 1 < pts.len() {
                let d0 = (*p - pts[i - 1]).normalize_or_zero();
                let d1 = (pts[i + 1] - *p).normalize_or_zero();
                if d0.dot(d1) < cos_sharp {
                    strips.push(vec![ring(p.x, p.y)]);
                    vs.push(vec![v]);
                }
            }
        }
        // One repeat count for every strip, so hard-edged strips still meet texel to texel.
        let widest = pts.iter().map(|p| p.x).fold(0.0f32, f32::max);
        let u = vec![wraps(TAU * widest, scale); strips.len()];
        let mut m = strips_mesh(&strips, &vs, &u);
        // Profiles drawn top-down wind inward; flip so normals face out.
        orient_outward(&mut m);
        Ok(m)
    }
}

/// Flips every triangle when most face normals point toward the mesh's centroid.
fn orient_outward(m: &mut MeshData) {
    let c = m.positions.iter().map(|p| Vec3::from_array(*p)).sum::<Vec3>() / m.positions.len().max(1) as f32;
    let mut score = 0.0;
    for t in m.indices.as_chunks::<3>().0 {
        let p = |i: u32| Vec3::from_array(m.positions[i as usize]);
        let fnrm = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        score += fnrm.dot((p(t[0]) + p(t[1]) + p(t[2])) / 3.0 - c);
    }
    if score < 0.0 {
        for t in m.indices.as_chunks_mut::<3>().0 {
            t.swap(1, 2);
        }
        for n in &mut m.normals {
            *n = (-Vec3::from_array(*n)).to_array();
        }
    }
}

/// Resamples a closed polygon to `n` points evenly spaced by arc length.
fn resample_closed(poly: &[Vec2], n: usize) -> Vec<Vec2> {
    let m = poly.len();
    let lens: Vec<f32> = (0..m).map(|i| poly[i].distance(poly[(i + 1) % m])).collect();
    let total: f32 = lens.iter().sum::<f32>().max(1e-6);
    let mut out = Vec::with_capacity(n);
    let (mut seg, mut seg_start) = (0usize, 0.0f32);
    for k in 0..n {
        let target = k as f32 / n as f32 * total;
        while seg < m - 1 && seg_start + lens[seg] < target {
            seg_start += lens[seg];
            seg += 1;
        }
        let t = ((target - seg_start) / lens[seg].max(1e-6)).clamp(0.0, 1.0);
        out.push(poly[seg].lerp(poly[(seg + 1) % m], t));
    }
    out
}

impl Section {
    fn ring(&self, n: usize) -> Result<Vec<Vec3>> {
        let local: Vec<Vec2> = if let Some(pts) = &self.points {
            if pts.len() < 3 {
                bail!("a section's points need at least 3 [x, z] pairs");
            }
            resample_closed(&pts.iter().map(|p| Vec2::from_array(*p)).collect::<Vec<_>>(), n)
        } else {
            let r = self.radii.map(Vec2::from_array).or(self.radius.map(Vec2::splat)).unwrap_or(Vec2::splat(0.5));
            (0..n)
                .map(|i| {
                    let a = i as f32 / n as f32 * TAU;
                    Vec2::new(a.cos() * r.x, a.sin() * r.y)
                })
                .collect()
        };
        let rot = Quat::from_rotation_y(self.rotate.to_radians());
        let c = Vec3::from_array(self.center);
        Ok(local.into_iter().map(|p| c + rot * Vec3::new(p.x, 0.0, p.y)).collect())
    }
}

impl Loft {
    /// The mesh with UVs at one texture repeat per meter.
    pub fn build(&self) -> Result<MeshData> {
        self.build_uv(1.0)
    }

    /// The mesh with UVs at `scale` repeats per meter: `v` along the section centres, `u`
    /// around (sized by the widest section).
    pub fn build_uv(&self, scale: f32) -> Result<MeshData> {
        if self.sections.len() < 2 {
            bail!("loft.sections needs at least 2 sections");
        }
        let n = self.segments.clamp(3, 512) as usize;
        let rings: Vec<Vec<Vec3>> = self.sections.iter().map(|s| s.ring(n)).collect::<Result<_>>()?;
        let centres: Vec<Vec3> = rings.iter().map(|r| r.iter().copied().sum::<Vec3>() / n as f32).collect();
        let mut acc = 0.0;
        let v: Vec<f32> = (0..rings.len())
            .map(|i| {
                if i > 0 {
                    // Distance between sections along their surface, not just their centres, so a
                    // flaring bell still gets square texels.
                    let d = centres[i].distance(centres[i - 1]);
                    let r = (perimeter(&rings[i]) - perimeter(&rings[i - 1])) / TAU;
                    acc += (d * d + r * r).sqrt();
                }
                acc * scale
            })
            .collect();
        let widest = rings.iter().map(|r| perimeter(r)).fold(0.0f32, f32::max);
        let mut m = strips_mesh(std::slice::from_ref(&rings), &[v], &[wraps(widest, scale)]);
        orient_outward(&mut m);
        if self.caps {
            let dir = (centres[centres.len() - 1] - centres[0]).normalize_or(Vec3::Y);
            cap(&mut m, &rings[0], -dir, scale);
            cap(&mut m, rings.last().unwrap(), dir, scale);
        }
        Ok(m)
    }
}

/// Centripetal-ish Catmull-Rom through the points (uniform parameterisation).
fn catmull(pts: &[Vec3], steps: usize, closed: bool) -> Vec<Vec3> {
    let n = pts.len();
    let get = |i: isize| -> Vec3 {
        if closed { pts[i.rem_euclid(n as isize) as usize] } else { pts[i.clamp(0, n as isize - 1) as usize] }
    };
    let segs = if closed { n } else { n - 1 };
    let mut out = Vec::new();
    for s in 0..segs as isize {
        let (p0, p1, p2, p3) = (get(s - 1), get(s), get(s + 1), get(s + 2));
        for k in 0..steps {
            let t = k as f32 / steps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            out.push(
                0.5 * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3),
            );
        }
    }
    if !closed {
        out.push(pts[n - 1]);
    }
    out
}

impl Sweep {
    /// The mesh with UVs at one texture repeat per meter.
    pub fn build(&self) -> Result<MeshData> {
        self.build_uv(1.0)
    }

    /// The mesh with UVs at `scale` repeats per meter: `v` along the curve, `u` around it.
    pub fn build_uv(&self, scale: f32) -> Result<MeshData> {
        if self.path.len() < 2 {
            bail!("sweep.path needs at least 2 points");
        }
        let pts: Vec<Vec3> = self.path.iter().map(|p| Vec3::from_array(*p)).collect();
        let curve = catmull(&pts, self.steps_per_segment.clamp(1, 64) as usize, self.closed);
        let n = self.segments.clamp(3, 256) as usize;
        let profile: Vec<Vec2> = match &self.profile {
            Some(p) if p.len() >= 3 => resample_closed(&p.iter().map(|q| Vec2::from_array(*q)).collect::<Vec<_>>(), n),
            Some(_) => bail!("sweep.profile needs at least 3 [x, y] points"),
            None => (0..n)
                .map(|i| {
                    let a = i as f32 / n as f32 * TAU;
                    Vec2::new(a.cos(), a.sin())
                })
                .collect(),
        };
        let r0 = self.radius.unwrap_or(if self.profile.is_some() { 1.0 } else { 0.05 });
        let r1 = self.radius_end.unwrap_or(r0);
        // Parallel-transport frames: no sudden flips where the curve turns.
        let tangent = |i: usize| -> Vec3 {
            let m = curve.len();
            let (a, b) = if self.closed {
                (curve[(i + m - 1) % m], curve[(i + 1) % m])
            } else {
                (curve[i.saturating_sub(1)], curve[(i + 1).min(m - 1)])
            };
            (b - a).normalize_or(Vec3::Y)
        };
        let t0 = tangent(0);
        let mut normal =
            if t0.cross(Vec3::Y).length_squared() > 1e-4 { t0.cross(Vec3::Y).normalize() } else { Vec3::X };
        let mut rings = Vec::with_capacity(curve.len());
        let mut lens = vec![0.0f32];
        for i in 0..curve.len() {
            let t = tangent(i);
            normal = (normal - t * normal.dot(t)).normalize_or(normal);
            let binormal = t.cross(normal);
            let f = i as f32 / (curve.len() - 1).max(1) as f32;
            let r = r0 + (r1 - r0) * f;
            rings.push(profile.iter().map(|p| curve[i] + (normal * p.x + binormal * p.y) * r).collect::<Vec<_>>());
            if i > 0 {
                lens.push(lens[i - 1] + curve[i].distance(curve[i - 1]));
            }
        }
        if self.closed {
            rings.push(rings[0].clone());
            lens.push(lens.last().unwrap() + curve[0].distance(*curve.last().unwrap()));
        }
        let v: Vec<f32> = lens.iter().map(|l| l * scale).collect();
        // Repeats around from the mean girth, so a tapering branch keeps texels near square.
        let girth = rings.iter().map(|r| perimeter(r)).sum::<f32>() / rings.len().max(1) as f32;
        let mut m = strips_mesh(std::slice::from_ref(&rings), &[v], &[wraps(girth, scale)]);
        // Normals should point away from the curve.
        let mut score = 0.0;
        for (i, ring) in rings.iter().enumerate().take(curve.len()) {
            let nrm = Vec3::from_array(m.normals[i * (n + 1)]);
            score += nrm.dot(ring[0] - curve[i]);
        }
        if score < 0.0 {
            for t in m.indices.as_chunks_mut::<3>().0 {
                t.swap(1, 2);
            }
            for nn in &mut m.normals {
                *nn = (-Vec3::from_array(*nn)).to_array();
            }
        }
        if self.caps && !self.closed {
            cap(&mut m, &rings[0], -tangent(0), scale);
            cap(&mut m, rings.last().unwrap(), tangent(curve.len() - 1), scale);
        }
        Ok(m)
    }
}

/// Ear-clipping triangulation of a simple polygon (either winding). Returns index triples.
pub fn triangulate(poly: &[Vec2]) -> Vec<[usize; 3]> {
    let n = poly.len();
    let area: f32 = (0..n).map(|i| poly[i].perp_dot(poly[(i + 1) % n])).sum();
    let ccw = area > 0.0;
    let mut idx: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    let mut guard = 0;
    while idx.len() > 3 && guard < n * n {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let (a, b, c) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
            let (pa, pb, pc) = (poly[a], poly[b], poly[c]);
            let cross = (pb - pa).perp_dot(pc - pb);
            if (cross > 0.0) != ccw || cross.abs() < 1e-12 {
                continue;
            }
            let inside = idx.iter().any(|&j| {
                if j == a || j == b || j == c {
                    return false;
                }
                let p = poly[j];
                let s1 = (pb - pa).perp_dot(p - pa);
                let s2 = (pc - pb).perp_dot(p - pb);
                let s3 = (pa - pc).perp_dot(p - pc);
                if ccw { s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0 } else { s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0 }
            });
            if inside {
                continue;
            }
            out.push([a, b, c]);
            idx.remove(i);
            clipped = true;
            break;
        }
        if !clipped {
            break;
        }
    }
    if idx.len() == 3 {
        out.push([idx[0], idx[1], idx[2]]);
    }
    out
}

impl Extrude {
    /// The mesh with UVs at one texture repeat per meter.
    pub fn build(&self) -> Result<MeshData> {
        self.build_uv(1.0)
    }

    /// The mesh with UVs at `scale` repeats per meter: floor and roof planar in XZ, walls
    /// unrolled (`u` along the outline, `v` up).
    pub fn build_uv(&self, scale: f32) -> Result<MeshData> {
        if self.polygon.len() < 3 {
            bail!("extrude.polygon needs at least 3 [x, z] points");
        }
        let poly: Vec<Vec2> = self.polygon.iter().map(|p| Vec2::from_array(*p)).collect();
        let h = self.height;
        let mut m = MeshData::default();
        let tris = triangulate(&poly);
        // Polygon point [x, z] is world (x, y, z); both windings are accepted.
        for (y, up) in [(0.0, false), (h, true)] {
            let base = m.positions.len() as u32;
            for p in &poly {
                m.positions.push([p.x, y, p.y]);
                m.normals.push(if up { [0.0, 1.0, 0.0] } else { [0.0, -1.0, 0.0] });
                m.uvs.push([p.x * scale, p.y * scale]);
            }
            for t in &tris {
                let (a, b, c) = (base + t[0] as u32, base + t[1] as u32, base + t[2] as u32);
                let pa = Vec3::from_array(m.positions[a as usize]);
                let fnrm = (Vec3::from_array(m.positions[b as usize]) - pa)
                    .cross(Vec3::from_array(m.positions[c as usize]) - pa);
                if (fnrm.y > 0.0) == up {
                    m.indices.extend([a, b, c]);
                } else {
                    m.indices.extend([a, c, b]);
                }
            }
        }
        // Walls with hard edges: four vertices per side.
        let n = poly.len();
        let mut u = 0.0;
        let area: f32 = (0..n).map(|i| poly[i].perp_dot(poly[(i + 1) % n])).sum();
        for i in 0..n {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            let e = b - a;
            let len = e.length();
            // Outward normal in XZ for a polygon of either winding.
            let mut nrm = Vec3::new(e.y, 0.0, -e.x).normalize_or_zero();
            if area < 0.0 {
                nrm = -nrm;
            }
            let base = m.positions.len() as u32;
            for (p, y, uu) in [(a, 0.0, u), (b, 0.0, u + len), (b, h, u + len), (a, h, u)] {
                m.positions.push([p.x, y, p.y]);
                m.normals.push(nrm.to_array());
                m.uvs.push([uu * scale, y * scale]);
            }
            let (pa, pb, pc) = (Vec3::new(a.x, 0.0, a.y), Vec3::new(b.x, 0.0, b.y), Vec3::new(b.x, h, b.y));
            if (pb - pa).cross(pc - pa).dot(nrm) >= 0.0 {
                m.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
            } else {
                m.indices.extend([base, base + 2, base + 1, base, base + 3, base + 2]);
            }
            u += len;
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outward_fraction(m: &MeshData) -> f32 {
        let c = m.positions.iter().map(|p| Vec3::from_array(*p)).sum::<Vec3>() / m.positions.len() as f32;
        let mut good = 0;
        let tris = m.indices.as_chunks::<3>().0;
        let total = tris.len();
        for t in tris {
            let p = |i: u32| Vec3::from_array(m.positions[i as usize]);
            let fnrm = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
            if fnrm.dot((p(t[0]) + p(t[1]) + p(t[2])) / 3.0 - c) >= 0.0 {
                good += 1;
            }
        }
        good as f32 / total as f32
    }

    #[test]
    fn lathe_vase_faces_out() {
        let m = Lathe {
            profile: vec![[0.0, 0.0], [0.3, 0.0], [0.4, 0.3], [0.15, 0.7], [0.2, 0.9]],
            segments: 24,
            sharp_angle: 35.0,
        }
        .build()
        .unwrap();
        assert!(outward_fraction(&m) > 0.9);
        assert_eq!(m.uvs.len(), m.positions.len());
    }

    #[test]
    fn loft_sweep_extrude_build() {
        let loft = Loft {
            sections: vec![
                Section { center: [0.0, 0.0, 0.0], radius: Some(0.5), radii: None, points: None, rotate: 0.0 },
                Section { center: [0.0, 1.0, 0.0], radius: None, radii: Some([0.3, 0.2]), points: None, rotate: 45.0 },
            ],
            segments: 16,
            caps: true,
        }
        .build()
        .unwrap();
        assert!(outward_fraction(&loft) > 0.95);
        let sweep = Sweep {
            path: vec![[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.5]],
            radius: Some(0.1),
            radius_end: Some(0.02),
            profile: None,
            segments: 12,
            steps_per_segment: 8,
            caps: true,
            closed: false,
        }
        .build()
        .unwrap();
        assert!(sweep.triangle_count() > 300);
        let ex = Extrude { polygon: vec![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 0.5], [0.0, 1.0]], height: 0.5 }
            .build()
            .unwrap();
        assert_eq!(ex.triangle_count(), 3 * 2 + 5 * 2);
        assert!(outward_fraction(&ex) > 0.8);
    }

    #[test]
    fn ear_clipping_handles_concave() {
        let poly: Vec<Vec2> =
            [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [2.0, 1.0], [0.0, 4.0]].iter().map(|p| Vec2::from_array(*p)).collect();
        assert_eq!(triangulate(&poly).len(), 3);
    }
}

/// Flat cards, each a quad showing its whole picture once (UVs 0..1, the picture's top row at
/// the card's top): leaf clusters, flowers, anything drawn with a cut-out texture
/// (`MaterialSpec::alpha_cutoff`). A modern tree's crown is mostly these. Each card faces +Z
/// before its `rotate`, and is two-sided unless `two_sided` is false (each side its own quad,
/// since surfaces are drawn from the front only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cards {
    pub quads: Vec<Quad>,
    #[serde(default = "d_true")]
    pub two_sided: bool,
    /// Light every card as part of one rounded mass about this point (a tree crown's middle):
    /// normals point out from it instead of along each card, which is what keeps a crown of
    /// flat cards from shading in patches.
    #[serde(default)]
    pub round_about: Option<[f32; 3]>,
}

/// One card: its middle `at`, `size` (width, height) in metres, turned by `rotate` (Euler
/// degrees, `[pitch, yaw, roll]`, as a part's transform).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quad {
    pub at: [f32; 3],
    pub size: [f32; 2],
    #[serde(default)]
    pub rotate: [f32; 3],
}

impl Cards {
    pub fn build(&self) -> Result<MeshData> {
        if self.quads.is_empty() {
            bail!("cards needs at least one quad");
        }
        let mut m = MeshData::default();
        for q in &self.quads {
            let rot = Quat::from_euler(
                glam::EulerRot::YXZ,
                q.rotate[1].to_radians(),
                q.rotate[0].to_radians(),
                q.rotate[2].to_radians(),
            );
            let at = Vec3::from_array(q.at);
            let (hw, hh) = (q.size[0] * 0.5, q.size[1] * 0.5);
            let corners = [(-hw, hh, 0.0, 0.0), (hw, hh, 1.0, 0.0), (hw, -hh, 1.0, 1.0), (-hw, -hh, 0.0, 1.0)];
            let sides: &[f32] = if self.two_sided { &[1.0, -1.0] } else { &[1.0] };
            for &side in sides {
                let flat = rot * Vec3::new(0.0, 0.0, side);
                let base = m.positions.len() as u32;
                for (x, y, u, v) in corners {
                    let p = at + rot * Vec3::new(x, y, 0.0);
                    let n = match self.round_about {
                        Some(c) => (p - Vec3::from_array(c)).normalize_or(flat),
                        None => flat,
                    };
                    m.positions.push(p.to_array());
                    m.normals.push(n.to_array());
                    m.uvs.push([u, v]);
                }
                if side > 0.0 {
                    m.indices.extend([base, base + 2, base + 1, base, base + 3, base + 2]);
                } else {
                    m.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
                }
            }
        }
        Ok(m)
    }
}

#[cfg(test)]
mod card_tests {
    use super::*;

    #[test]
    fn a_two_sided_card_is_two_quads_facing_apart_with_the_whole_picture() {
        let c = Cards {
            quads: vec![Quad { at: [0.0, 1.0, 0.0], size: [2.0, 1.0], rotate: [0.0, 90.0, 0.0] }],
            two_sided: true,
            round_about: None,
        };
        let m = c.build().unwrap();
        assert_eq!((m.positions.len(), m.indices.len()), (8, 12));
        // Turned to face +X, then its back to -X.
        assert!((m.normals[0][0] - 1.0).abs() < 1e-5 && (m.normals[4][0] + 1.0).abs() < 1e-5);
        // The picture's top row at the card's top.
        assert_eq!(m.uvs[0], [0.0, 0.0]);
        assert!(m.positions[0][1] > m.positions[3][1]);
        let one = Cards { two_sided: false, ..c.clone() };
        assert_eq!(one.build().unwrap().indices.len(), 6);
        // Lit as one mass: a corner's normal points away from the crown's middle.
        let round = Cards { round_about: Some([0.0, 1.0, -5.0]), ..c.clone() }.build().unwrap();
        assert!(round.normals[0][2] > 0.9);
    }
}
