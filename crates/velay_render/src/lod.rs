//! Levels of detail: coarser index lists over a model's own vertices, made when it loads.
//!
//! A level reuses the vertex buffer, so it costs only its indices, works for skinned and morphing
//! parts as it does for static ones, and needs nothing in the file. Each level knows how far its
//! surface strays from the full one; an instance is drawn at the coarsest level whose error, where
//! it stands, is under `Environment::lod_pixels` of a pixel. The choice depends on the view alone
//! (no memory of the last frame), so a capture is the same whatever was drawn before it.

use crate::View;
use glam::Vec3;
use velay_core::mesh::MeshData;

/// Parts with fewer triangles than this aren't worth a level.
const MIN_TRIANGLES: usize = 256;
/// The share of a part's triangles each level aims for.
const LEVELS: [f32; 4] = [0.5, 0.25, 0.12, 0.05];

/// One coarser version of a part.
pub(crate) struct Level {
    pub indices: Vec<u32>,
    /// The furthest its surface strays from the full one, in the model's units.
    pub error: f32,
}

/// The levels of a part, finest first; empty for a small one.
#[cfg(not(target_arch = "wasm32"))]
fn levels(m: &MeshData, fixed: &[bool]) -> Vec<Level> {
    let full = m.indices.len() / 3;
    if full < MIN_TRIANGLES || m.positions.is_empty() {
        return Vec::new();
    }
    // Normals count too, so shading holds up and not only the outline. Open borders stay where
    // they are: they are where parts meet (a head and its neck).
    let normals: Vec<[f32; 3]> =
        (0..m.positions.len()).map(|i| m.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0])).collect();
    // So do colours at the vertices, by how different they look.
    let colored = m.colors.len() == m.positions.len();
    let (wide, weights) = (if colored { 6 } else { 3 }, [0.3, 0.3, 0.3, 0.6, 0.6, 0.6]);
    let told: Vec<f32> = (normals.iter().enumerate())
        .flat_map(|(i, n)| {
            let c = if colored { m.colors[i].map(|v| v.clamp(0.0, 1.0).sqrt()) } else { [0.0; 3] };
            [n[0], n[1], n[2], c[0], c[1], c[2]].into_iter().take(wide)
        })
        .collect();
    let fixed: Vec<bool> = (0..m.positions.len()).map(|i| fixed.get(i).copied().unwrap_or(false)).collect();
    let scale = meshopt::simplify_scale_decoder(&m.positions);
    let mut out: Vec<Level> = Vec::new();
    let mut last = full;
    for share in LEVELS {
        let mut error = 0.0f32;
        let indices = meshopt::simplify_with_attributes_and_locks_decoder(
            &m.indices,
            &m.positions,
            &told,
            &weights[..wide],
            std::mem::size_of::<f32>() * wide,
            &fixed,
            (full as f32 * share) as usize * 3,
            1.0,
            meshopt::SimplifyOptions::LockBorder,
            Some(&mut error),
        );
        let n = indices.len() / 3;
        // A level that saves little (all borders, or as coarse as it gets) ends the ladder.
        if n == 0 || n as f32 > last as f32 * 0.8 {
            break;
        }
        last = n;
        let coarsest = out.last().map_or(0.0, |l| l.error);
        out.push(Level { indices, error: (error * scale).max(coarsest) });
    }
    out
}

/// The levels of each of a model's parts (each with its [`crate::assets::ModelPart::fixed`]), worked out side by side: a model has a handful, and
/// they load while the game runs.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn levels_of(meshes: &[(&MeshData, &[bool])]) -> Vec<Vec<Level>> {
    std::thread::scope(|s| {
        let work: Vec<_> = meshes
            .iter()
            .map(|(m, fixed)| (m.indices.len() / 3 >= MIN_TRIANGLES).then(|| s.spawn(|| levels(m, fixed))))
            .collect();
        work.into_iter().map(|w| w.map_or(Vec::new(), |w| w.join().unwrap_or_default())).collect()
    })
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn levels_of(meshes: &[(&MeshData, &[bool])]) -> Vec<Vec<Level>> {
    let _ = (MIN_TRIANGLES, LEVELS);
    meshes.iter().map(|_| Vec::new()).collect()
}

/// How large an error looks from a view: what an instance's level is chosen by. One is used for
/// every pass of a frame (camera, shadows, reflection, ids) and for both eyes, so they agree on
/// the surface.
#[derive(Clone, Copy)]
pub(crate) struct LodView {
    pub eye: Vec3,
    pub forward: Vec3,
    /// Pixels a unit covers at a distance of 1, or at any distance in an orthographic view.
    pub pixels: f32,
    pub ortho: bool,
    /// The most a level may stray, in pixels (0: always full detail).
    pub allowed: f32,
    /// Where the view begins, which its depth is finest at.
    pub near: f32,
    /// The angle from `forward` to the furthest corner of the picture.
    pub corner: f32,
    /// Pixels a metre covers at a distance of 1 in the middle of the picture (at any, in an orthographic one).
    dense: f32,
    /// How far from `eye` an eye may really be.
    pub pad: f32,
}

impl LodView {
    pub fn new(view: &View, (width, height): (u32, u32), allowed: f32) -> LodView {
        let ortho = view.is_ortho();
        let span = if ortho { view.ortho_height } else { 2.0 * (view.fov_y_deg.to_radians() * 0.5).tan() };
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let proj = view.proj_matrix(aspect);
        let back = proj.inverse();
        let corner = |x, y| back.project_point3(Vec3::new(x, y, 0.5)).angle_between(Vec3::NEG_Z);
        let corners = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(-1.0, 1.0), corner(1.0, 1.0)];
        LodView {
            eye: view.eye,
            forward: view.rotation * Vec3::NEG_Z,
            pixels: height as f32 / span.max(1e-4),
            ortho,
            allowed: allowed.max(0.0),
            near: view.near,
            corner: corners.into_iter().fold(0.0, f32::max),
            dense: proj.y_axis.y * height as f32 * 0.5,
            pad: 0.0,
        }
    }

    /// The same, for what goes by where the camera is.
    pub fn viewer(&self) -> velay_core::Viewer {
        velay_core::Viewer { eye: self.eye, forward: self.forward, ortho: self.ortho }
    }

    /// How many pixels a metre covers at most anywhere on a thing in the box `lo` to `hi` placed by `m`,
    /// and whether some of it may be in view, as everything may that something `mirrors`.
    pub fn finest(&self, m: &glam::Mat4, lo: Vec3, hi: Vec3, mirrors: bool) -> (f32, bool) {
        if self.ortho {
            return (self.dense, true);
        }
        let nearest = m.transform_point3(m.inverse().transform_point3(self.eye).clamp(lo, hi));
        let near = (nearest.distance(self.eye) - self.pad).max(self.near).max(1e-3);
        let centre = m.transform_point3((lo + hi) * 0.5) - self.eye;
        let axes = [m.x_axis, m.y_axis, m.z_axis].map(|a| a.truncate().length());
        let radius = (hi - lo).length() * 0.5 * axes[0].max(axes[1]).max(axes[2]) + self.pad;
        let off = centre.length();
        let wide = if off > radius { (radius / off).asin() } else { std::f32::consts::PI };
        let angle = centre.angle_between(self.forward);
        if angle - wide > self.corner && !mirrors {
            return (self.dense / near, false);
        }
        // A picture's pixels cover less of an angle towards its corners.
        (self.dense / near / (angle + wide).min(self.corner).cos().powi(2), true)
    }

    /// The largest error, in world units, that stays unseen anywhere in the sphere.
    pub fn unseen(&self, center: Vec3, radius: f32) -> f32 {
        let near = if self.ortho { 1.0 } else { (self.eye.distance(center) - radius).max(0.0) };
        self.allowed * near / self.pixels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bumpy ball of `n` rings.
    fn ball(n: u32) -> MeshData {
        let mut m = MeshData::default();
        for i in 0..=n {
            for j in 0..=n * 2 {
                let (a, b) = (i as f32 / n as f32 * std::f32::consts::PI, j as f32 / n as f32 * std::f32::consts::PI);
                let p = Vec3::new(a.sin() * b.cos(), a.cos(), a.sin() * b.sin());
                m.positions.push((p * (1.0 + 0.02 * (a * 9.0).sin() * (b * 8.0).sin())).to_array());
                m.normals.push(p.to_array());
            }
        }
        let w = n * 2 + 1;
        for i in 0..n {
            for j in 0..n * 2 {
                let k = i * w + j;
                m.indices.extend([k, k + 1, k + w, k + 1, k + w + 1, k + w]);
            }
        }
        m
    }

    #[test]
    fn levels_shrink_and_stray_further() {
        let m = ball(48);
        let l = levels(&m, &[]);
        assert!(l.len() >= 3, "{} levels", l.len());
        let mut last = (m.indices.len(), 0.0);
        for x in &l {
            assert!(x.indices.len() < last.0 && x.error >= last.1, "{} {}", x.indices.len(), x.error);
            assert!(x.indices.iter().all(|&i| (i as usize) < m.positions.len()));
            last = (x.indices.len(), x.error);
        }
        assert!(l[0].error > 0.0 && l[0].error < 0.05, "a unit ball at half its triangles strays {}", l[0].error);
        assert!(levels(&ball(7), &[]).is_empty(), "a small part keeps its triangles");
    }

    #[test]
    fn what_goes_unseen_grows_with_distance() {
        let v = LodView::new(&View::look_at(Vec3::ZERO, Vec3::NEG_Z, 90.0), (1000, 1000), 1.0);
        // 90 degrees: 1000 pixels span 2 units at a distance of 1, so a pixel is 2 mm there.
        assert!((v.unseen(Vec3::NEG_Z * 11.0, 1.0) - 0.02).abs() < 1e-5);
        assert_eq!(v.unseen(Vec3::NEG_Z * 0.5, 1.0), 0.0, "full detail with the eye inside it");
        let off = LodView { allowed: 0.0, ..v };
        assert_eq!(off.unseen(Vec3::NEG_Z * 500.0, 1.0), 0.0);
    }

    /// What is flat but painted in stripes keeps enough vertices to show them.
    #[test]
    fn levels_keep_the_colours_of_the_vertices() {
        let n = 48u32;
        let mut m = MeshData::default();
        for i in 0..=n {
            for j in 0..=n {
                m.positions.push([i as f32 / n as f32, 0.0, j as f32 / n as f32]);
                m.normals.push([0.0, 1.0, 0.0]);
                m.colors.push(if i / 8 % 2 == 0 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] });
            }
        }
        for i in 0..n {
            for j in 0..n {
                let k = i * (n + 1) + j;
                m.indices.extend([k, k + 1, k + n + 1, k + 1, k + n + 2, k + n + 1]);
            }
        }
        let painted = levels(&m, &[]);
        m.colors.clear();
        let plain = levels(&m, &[]);
        // How wide the widest triangle is whose corners differ, in columns: a stripe's edge smeared over that.
        let smear = |l: &Level| {
            let across = |t: &[u32; 3]| {
                let col = t.map(|i| i / (n + 1));
                let hue = col.map(|c| c / 8 % 2);
                let wide = col.iter().max().unwrap() - col.iter().min().unwrap();
                if hue == [hue[0]; 3] { 0 } else { wide }
            };
            l.indices.as_chunks::<3>().0.iter().map(across).max().unwrap()
        };
        let widest = |l: &[Level]| l.iter().map(smear).collect::<Vec<_>>();
        assert!(painted.len() > 2 && painted.len() == plain.len());
        assert!(widest(&painted)[..3].iter().all(|w| *w <= 3), "{:?}", widest(&painted));
        assert!(widest(&plain).last() > widest(&painted).last(), "{:?}", widest(&plain));
    }
}
