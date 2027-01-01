//! What a room looks like from its middle, for its polished surfaces to mirror
//! ([`ReflectionProbe`]): six pictures of it, blurred for each roughness as the sky is (ibl.rs),
//! baked to a file, and laid over the sky's reflection inside a box. A surface looks up where its
//! reflected ray meets the box's walls, not merely which way it points, so what a floor mirrors
//! stands where the room has it.

use crate::Gpu;
use crate::ibl::{LEVELS, f16, face_dir, lobe};
use crate::renderer::{Renderer, read_texture};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};
use std::path::Path;
use velay_core::{EntityId, Environment, MeshRenderer, ParticleEmitter, ReflectionProbe, World, global_transform};

const MAGIC: &[u8; 8] = b"VMIRROR1";
/// Face size of the sharpest level, in texels.
const SIZE: u32 = 128;
/// How many times finer than that the room is drawn.
const FINER: u32 = 2;
/// Samples of a rough level's texel.
const SAMPLES: u32 = 64;
/// How many a frame uses (the nearest to the camera).
pub(crate) const MAX_MIRRORS: usize = 4;

/// A room as seen from a point, blurred for each roughness, and the box its walls stand on.
#[derive(Clone, Debug, PartialEq)]
pub struct MirrorCube {
    /// Where it was seen from.
    pub at: Vec3,
    /// The box's lowest and highest corner.
    pub min: Vec3,
    pub max: Vec3,
    /// RGBA half floats: every level's six faces (+X, -X, +Y, -Y, +Z, -Z), sharpest level first.
    texels: Vec<u16>,
}

/// How many texels a level's face has along a side.
fn side(level: u32) -> u32 {
    (SIZE >> level).max(1)
}

fn half_count() -> usize {
    (0..LEVELS).map(|l| (side(l) * side(l) * 6 * 4) as usize).sum()
}

fn from_half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    match e {
        0 => sign * m * 5.960_464_5e-8,
        // Too bright for a half (the sun in polished metal) is as bright as one goes. A pixel that is
        // no number would spread over every blurred level.
        31 => {
            if m == 0.0 {
                sign * 65504.0
            } else {
                0.0
            }
        }
        _ => sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

impl MirrorCube {
    /// As a file.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        for v in [self.at, self.min, self.max] {
            v.to_array().iter().for_each(|x| b.extend(x.to_le_bytes()));
        }
        self.texels.iter().for_each(|t| b.extend(t.to_le_bytes()));
        b
    }

    /// Reads [`MirrorCube::to_bytes`] back.
    pub fn from_bytes(b: &[u8]) -> Result<MirrorCube> {
        if !b.starts_with(MAGIC) {
            bail!("not a baked reflection (reflection.bake writes them)");
        }
        if b.len() != 44 + half_count() * 2 {
            bail!("{} bytes where a baked reflection has {}: the file is cut short", b.len(), 44 + half_count() * 2);
        }
        let v = |i: usize| {
            let f = |k: usize| f32::from_le_bytes(b[8 + i * 12 + k * 4..][..4].try_into().unwrap());
            Vec3::new(f(0), f(1), f(2))
        };
        let (at, min, max) = (v(0), v(1), v(2));
        if !(at.is_finite() && min.is_finite() && max.is_finite() && min.cmplt(max).all()) {
            bail!("a box from {min} to {max}");
        }
        let texels = b[44..].as_chunks::<2>().0.iter().map(|t| u16::from_le_bytes(*t)).collect();
        Ok(MirrorCube { at, min, max, texels })
    }

    /// The light from direction `d` on a mirror (roughness 0), the nearest texel of it.
    pub fn sharp(&self, d: Vec3) -> Vec3 {
        let (face, u, v) = face_of(d);
        let px = |c: f32| ((c * SIZE as f32) as u32).min(SIZE - 1);
        let i = ((face * SIZE * SIZE + px(v) * SIZE + px(u)) * 4) as usize;
        Vec3::new(from_half(self.texels[i]), from_half(self.texels[i + 1]), from_half(self.texels[i + 2]))
    }
}

/// The face direction `d` goes through, and where on it (0..1); [`face_dir`] the other way.
fn face_of(d: Vec3) -> (u32, f32, f32) {
    let a = d.abs();
    let (face, u, v, m) = if a.x >= a.y && a.x >= a.z {
        if d.x > 0.0 { (0, -d.z, -d.y, a.x) } else { (1, d.z, -d.y, a.x) }
    } else if a.y >= a.z {
        if d.y > 0.0 { (2, d.x, d.z, a.y) } else { (3, d.x, -d.z, a.y) }
    } else if d.z > 0.0 {
        (4, d.x, -d.y, a.z)
    } else {
        (5, -d.x, -d.y, a.z)
    };
    (face, u / m * 0.5 + 0.5, v / m * 0.5 + 0.5)
}

/// Six faces and their halves, down to one texel, to read a wide or a narrow part of at once.
struct Faces {
    /// `[level][face]`, each `side * side` texels, `side` halving.
    levels: Vec<[Vec<Vec3>; 6]>,
    size: u32,
}

impl Faces {
    fn new(sharp: [Vec<Vec3>; 6], size: u32) -> Faces {
        let mut levels = vec![sharp];
        let mut n = size;
        while n > 1 {
            let last = levels.last().unwrap();
            let h = n / 2;
            levels.push(std::array::from_fn(|f| {
                let at = |x: u32, y: u32| last[f][(y * n + x) as usize];
                let four = |x: u32, y: u32| (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) * 0.25;
                (0..h * h).map(|i| four(i % h * 2, i / h * 2)).collect()
            }));
            n = h;
        }
        Faces { levels, size }
    }

    /// The mean light from around `d`, over about `share` steradians.
    fn around(&self, d: Vec3, share: f32) -> Vec3 {
        // A texel of the sharpest level spans about 4 pi / 6 / size^2.
        let texel = 4.0 * std::f32::consts::PI / (6.0 * (self.size * self.size) as f32);
        let level = ((share / texel).max(1.0).log2() * 0.5).round() as usize;
        let level = level.min(self.levels.len() - 1);
        let n = (self.size >> level).max(1);
        let (face, u, v) = face_of(d);
        let px = |c: f32| ((c * n as f32) as u32).min(n - 1);
        self.levels[level][face as usize][(px(v) * n + px(u)) as usize]
    }
}

/// The faces of `sharp` (each [`SIZE`] a side) blurred for every roughness.
fn blurred(sharp: [Vec<Vec3>; 6]) -> Vec<u16> {
    let faces = Faces::new(sharp, SIZE);
    let mut out = Vec::with_capacity(half_count());
    for level in 0..LEVELS {
        let n = side(level);
        let rough = level as f32 / (LEVELS - 1) as f32;
        for face in 0..6 {
            for i in 0..n * n {
                let c = if level == 0 {
                    faces.levels[0][face as usize][i as usize]
                } else {
                    lobe(face_dir(face, i % n, i / n, n), rough, SAMPLES, &|d, share| faces.around(d, share))
                };
                out.extend([f16(c.x), f16(c.y), f16(c.z), f16(1.0)]);
            }
        }
    }
    out
}

/// The box of `probe` standing at `at`.
fn box_of(probe: &ReflectionProbe, at: Vec3) -> Result<(Vec3, Vec3)> {
    let size = Vec3::from_array(probe.size);
    if !(size.is_finite() && size.min_element() > 0.0) {
        bail!("ReflectionProbe.size is {:?}: the room's width, height and depth in metres, each above 0", probe.size);
    }
    Ok((at - size * 0.5, at + size * 0.5))
}

impl Renderer {
    /// Bakes what `probe`, standing at `at`, sees of `world`: its meshes, lights and sky. What
    /// shouldn't be mirrored where it stands now (things that move) is for the caller to take
    /// out of `world` first; skinned meshes, silhouettes and shadow catchers are left out here, and
    /// the meshes among them returned. What is baked already plays no part, so baking again gives the same.
    pub fn bake_reflection(
        &mut self,
        gpu: &Gpu,
        world: &World,
        probe: &ReflectionProbe,
        at: Vec3,
    ) -> Result<(MirrorCube, Vec<EntityId>)> {
        let (min, max) = box_of(probe, at)?;
        if !self.mirrors.can_draw() {
            bail!("this GPU has no cube array textures, which baked reflections need");
        }
        let mut world = world.clone();
        let mut left_out = Vec::new();
        for (e, r) in world.view::<MeshRenderer>().iter() {
            if r.material.shadow_catcher > 0.0 || r.material.silhouette.is_some() || self.is_skinned(gpu, &r.mesh) {
                left_out.push(e);
            }
        }
        for &e in &left_out {
            world.remove::<MeshRenderer>(e);
        }
        let all = |w: &World| -> Vec<EntityId> { w.view::<ReflectionProbe>().iter().map(|(e, _)| e).collect() };
        for e in all(&world) {
            world.remove::<ReflectionProbe>(e);
        }
        let dust: Vec<EntityId> = world.view::<ParticleEmitter>().iter().map(|(e, _)| e).collect();
        for e in dust {
            if velay_core::throws_solids(&world, e) {
                world.remove::<MeshRenderer>(e);
            }
            world.remove::<ParticleEmitter>(e);
        }
        let trails: Vec<EntityId> = world.view::<velay_core::Trail>().iter().map(|(e, _)| e).collect();
        for e in trails {
            world.remove::<velay_core::Trail>(e);
        }
        // (Nor today's weather.)
        let weathers: Vec<EntityId> = world.view::<velay_core::Weather>().iter().map(|(e, _)| e).collect();
        for e in weathers {
            world.remove::<velay_core::Weather>(e);
        }
        let fogs: Vec<EntityId> = world.view::<velay_core::FogVolume>().iter().map(|(e, _)| e).collect();
        for e in fogs {
            world.remove::<velay_core::FogVolume>(e);
        }
        let smokes: Vec<EntityId> = world.view::<velay_core::Smoke>().iter().map(|(e, _)| e).collect();
        for e in smokes {
            world.remove::<velay_core::Smoke>(e);
        }
        // The light itself: nothing of a lens, nor what is worked out from one view of the scene.
        let envs: Vec<(EntityId, Environment)> =
            world.view::<Environment>().iter().map(|(e, v)| (e, v.clone())).collect();
        for (e, v) in envs {
            let plain = Environment {
                temporal: None,
                motion_blur: 0.0,
                render_scale: 1.0,
                ssao: 0.0,
                near_light: None,
                // (All six sides by one light, from about the probe.)
                live_light: v.live_light.map(|l| velay_core::LiveLight { center: l.center.or(Some(at.into())), ..l }),
                lit_fog: None,
                screen_reflections: 0.0,
                skin_scatter: 0.0,
                light_shafts: 0.0,
                passthrough: false,
                // It drifts, and lies over the mirroring surface as it is.
                mist: None,
                ..v
            };
            world.insert(e, plain);
        }
        // Looked at twice: the second time its polished surfaces mirror the room as first seen, so
        // a mirrored metal floor isn't blue with a sky no one in the room can see.
        let first = MirrorCube { at, min, max, texels: blurred(self.six_sides(gpu, &world, at)?) };
        self.mirrors.show(&gpu.device, &gpu.queue, Some(&first));
        let second = self.six_sides(gpu, &world, at);
        self.mirrors.show(&gpu.device, &gpu.queue, None);
        Ok((MirrorCube { at, min, max, texels: blurred(second?) }, left_out))
    }

    /// `world`'s light on each face of a cube around `at`.
    fn six_sides(&mut self, gpu: &Gpu, world: &World, at: Vec3) -> Result<[Vec<Vec3>; 6]> {
        let mut sharp: [Vec<Vec3>; 6] = Default::default();
        for (face, out) in sharp.iter_mut().enumerate() {
            // The cube's faces are laid out as seen from outside it: a camera's picture, mirrored.
            let ahead = face_dir(face as u32, 0, 0, 1);
            let up = match face {
                2 => Vec3::NEG_Z,
                3 => Vec3::Z,
                _ => Vec3::Y,
            };
            let turn = Mat3::from_cols(ahead.cross(up), up, -ahead);
            let mut view = crate::View::look_at(at, at + ahead, 90.0);
            view.rotation = Quat::from_mat3(&turn);
            view.near = 0.02;
            let n = SIZE * FINER;
            let lit = self.scene_light(gpu, world, &view, n)?;
            if self.stats.missing_meshes > 0 {
                let missing = self.stats.missing_meshes;
                bail!("{missing} meshes of the room can't be read: {}", self.asset_errors().join("; "));
            }
            out.extend((0..SIZE * SIZE).map(|i| {
                let (x, y) = (SIZE - 1 - i % SIZE, i / SIZE);
                let mut sum = Vec3::ZERO;
                for k in 0..FINER * FINER {
                    let p = (((y * FINER + k / FINER) * n + x * FINER + k % FINER) * 4) as usize;
                    sum += Vec3::new(from_half(lit[p]), from_half(lit[p + 1]), from_half(lit[p + 2])).max(Vec3::ZERO);
                }
                sum / (FINER * FINER) as f32
            }));
        }
        Ok(sharp)
    }
}

// ----- drawing -----

/// One box as the frame's uniform holds it.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct GpuMirror {
    /// xyz the box's lowest corner, w the metres it fades over past its sides
    min: [f32; 4],
    /// xyz its highest, w how strong its light is
    max: [f32; 4],
    /// xyz where it was seen from, w its cube of `mirror_cubes`
    at: [f32; 4],
}

type Key = (String, Option<std::time::SystemTime>);

/// A cube of the texture, and what is in it.
#[derive(Default)]
struct Slot {
    key: Option<Key>,
    /// Its place, or none for a file that couldn't be read.
    held: Option<(Vec3, Vec3, Vec3)>,
    error: Option<String>,
}

/// The baked reflections in use, on the GPU.
pub(crate) struct Mirrors {
    /// `None` on a GPU without cube array textures (a simulator's), which goes without them.
    pub view: Option<wgpu::TextureView>,
    /// `None` until a world has one: `view` is then a stand-in of one texel a face.
    texture: Option<wgpu::Texture>,
    slots: [Slot; MAX_MIRRORS],
    /// The one box to light every frame with, while it is being baked ([`Mirrors::show`]).
    only: Option<GpuMirror>,
    /// `view` is another than the last frame had.
    remade: bool,
    /// Goes up whenever a cube changes.
    pub epoch: u32,
}

fn cubes(device: &wgpu::Device, size: u32, count: u32, levels: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("baked reflections"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 * count },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("baked reflections"),
        dimension: Some(wgpu::TextureViewDimension::CubeArray),
        ..Default::default()
    });
    (texture, view)
}

impl Mirrors {
    pub fn new(device: &wgpu::Device, can_draw: bool) -> Mirrors {
        Mirrors {
            view: can_draw.then(|| cubes(device, 1, 1, 1).1),
            texture: None,
            slots: Default::default(),
            only: None,
            remade: false,
            epoch: 0,
        }
    }

    pub fn can_draw(&self) -> bool {
        self.view.is_some()
    }

    pub fn errors(&self) -> impl Iterator<Item = String> + '_ {
        self.slots.iter().filter_map(|s| s.error.clone())
    }

    /// The boxes that light a frame seen from `eye`, smallest first: a cupboard's own goes before
    /// the room's it stands in. The second value is true when `view` is another.
    pub fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        root: Option<&Path>,
        world: &World,
        eye: Vec3,
    ) -> (Vec<GpuMirror>, bool) {
        if !self.can_draw() {
            return (Vec::new(), false);
        }
        let probes = world.view::<ReflectionProbe>();
        let mut near: Vec<(f32, EntityId, &ReflectionProbe)> = probes
            .iter()
            .filter(|(_, p)| !p.asset.is_empty() && p.intensity > 0.0)
            .map(|(e, p)| {
                let c = global_transform(world, e).w_axis.truncate();
                let past = ((eye - c).abs() - Vec3::from_array(p.size) * 0.5).max(Vec3::ZERO);
                (past.length_squared(), e, p)
            })
            .collect();
        if near.is_empty() || self.only.is_some() {
            return (self.only.into_iter().collect(), std::mem::take(&mut self.remade));
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.0.cmp(&b.1.0)));
        near.truncate(MAX_MIRRORS);
        self.make(device);
        let wanted: Vec<&str> = near.iter().map(|n| n.2.asset.as_str()).collect();
        let mut out: Vec<GpuMirror> = Vec::new();
        for &(_, _, p) in &near {
            let has = |s: &Slot, a: &str| s.key.as_ref().is_some_and(|k| k.0 == a);
            let i = self.slots.iter().position(|s| has(s, &p.asset)).unwrap_or_else(|| {
                let spare = |s: &Slot| !wanted.iter().any(|a| has(s, a));
                self.slots.iter().position(spare).expect("as many slots as boxes")
            });
            self.load(queue, root, i, &p.asset);
            let Some((at, min, max)) = self.slots[i].held else { continue };
            out.push(GpuMirror {
                min: min.extend(p.fade.max(1e-3)).into(),
                max: max.extend(p.intensity).into(),
                at: at.extend(i as f32).into(),
            });
        }
        let room = |m: &GpuMirror| (0..3).map(|a| m.max[a] - m.min[a]).product::<f32>();
        out.sort_by(|a, b| room(a).total_cmp(&room(b)));
        (out, std::mem::take(&mut self.remade))
    }

    fn make(&mut self, device: &wgpu::Device) {
        if self.texture.is_none() {
            let (texture, view) = cubes(device, SIZE, MAX_MIRRORS as u32, LEVELS);
            (self.texture, self.view, self.remade) = (Some(texture), Some(view), true);
        }
    }

    /// Lights every frame from now on with `cube` and no other, until `None`.
    fn show(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cube: Option<&MirrorCube>) {
        self.only = cube.map(|c| {
            self.make(device);
            self.slots[0] = Slot::default();
            self.fill(queue, 0, c);
            GpuMirror { min: c.min.extend(1e-3).into(), max: c.max.extend(1.0).into(), at: c.at.extend(0.0).into() }
        });
        self.epoch += 1;
    }

    /// Reads `asset` into cube `i` if that isn't what it holds (or its file changed).
    fn load(&mut self, queue: &wgpu::Queue, root: Option<&Path>, i: usize, asset: &str) {
        let slot = &mut self.slots[i];
        if slot.key.as_ref().is_some_and(|k| k.0 == asset) && !velay_assets::watching_files() {
            return;
        }
        let path = velay_assets::resolve(root, asset);
        let key = (asset.to_string(), velay_assets::file_stamp(&path));
        if slot.key.as_ref() == Some(&key) {
            return;
        }
        let read = velay_assets::read(&path).map_err(anyhow::Error::from).and_then(|b| MirrorCube::from_bytes(&b));
        self.epoch += 1;
        *slot = Slot { key: Some(key), held: None, error: None };
        let cube = match read {
            Ok(c) => c,
            Err(e) => {
                let error = format!("{asset}: {e:#}");
                log::warn!("baked reflection {error}");
                slot.error = Some(error);
                return;
            }
        };
        slot.held = Some((cube.at, cube.min, cube.max));
        self.fill(queue, i, &cube);
    }

    /// Puts `cube` in the texture as its `i`th.
    fn fill(&self, queue: &wgpu::Queue, i: usize, cube: &MirrorCube) {
        let mut from = 0;
        for level in 0..LEVELS {
            let n = side(level);
            let len = (n * n * 6 * 4) as usize;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: self.texture.as_ref().expect("made by make()"),
                    mip_level: level,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: i as u32 * 6 },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&cube.texels[from..from + len]),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 8), rows_per_image: Some(n) },
                wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 6 },
            );
            from += len;
        }
    }
}

/// [`Renderer::scene_light`]'s texture read back: RGBA half floats, row by row.
pub(crate) fn read_halves(gpu: &Gpu, tex: &wgpu::Texture, size: u32) -> Result<Vec<u16>> {
    let bytes = read_texture(gpu, tex, size, size, 8)?;
    Ok(bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_brightest_light_is_kept_and_a_broken_pixel_is_not() {
        assert_eq!((from_half(0x7c00), from_half(0x7e00)), (65504.0, 0.0));
    }

    #[test]
    fn faces_and_directions_agree() {
        for face in 0..6 {
            for (x, y) in [(0, 0), (5, 2), (7, 7), (3, 6)] {
                let (f, u, v) = face_of(face_dir(face, x, y, 8));
                assert_eq!((f, (u * 8.0) as u32, (v * 8.0) as u32), (face, x, y));
            }
        }
    }

    #[test]
    fn a_cube_comes_back_from_its_file_and_a_broken_one_says_why() {
        let sharp = std::array::from_fn(|f| vec![Vec3::new(f as f32, 0.5, 40.0); (SIZE * SIZE) as usize]);
        let c = MirrorCube { at: Vec3::Y, min: Vec3::ZERO, max: Vec3::ONE, texels: blurred(sharp) };
        let b = c.to_bytes();
        assert_eq!(MirrorCube::from_bytes(&b).unwrap(), c);
        assert!((c.sharp(Vec3::Z) - Vec3::new(4.0, 0.5, 40.0)).length() < 0.05);
        assert!(MirrorCube::from_bytes(&b[..99]).unwrap_err().to_string().contains("cut short"));
        assert!(MirrorCube::from_bytes(b"VPROBES1").is_err());
    }
}
