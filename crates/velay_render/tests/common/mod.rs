//! Test fixtures: procedurally built glTF files and a GPU that skips tests when absent.

#![allow(dead_code)]

use glam::{Mat4, Quat, Vec3};
use serde_json::{Value, json};
use velay_render::Gpu;

pub fn gpu() -> Option<Gpu> {
    match Gpu::headless() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

pub fn out_dir() -> std::path::PathBuf {
    let d = std::env::temp_dir().join("velay_render_tests");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A binary glTF under construction: accessors are appended to one buffer.
#[derive(Default)]
pub struct Glb {
    pub bin: Vec<u8>,
    pub views: Vec<Value>,
    pub accessors: Vec<Value>,
}

impl Glb {
    fn view(&mut self, bytes: &[u8]) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let off = self.bin.len();
        self.bin.extend_from_slice(bytes);
        self.views.push(json!({"buffer": 0, "byteOffset": off, "byteLength": bytes.len()}));
        self.views.len() - 1
    }

    pub fn f32s(&mut self, data: &[f32], ty: &str, n: usize, minmax: bool) -> usize {
        let v = self.view(bytemuck::cast_slice(data));
        let mut acc = json!({"bufferView": v, "componentType": 5126, "count": data.len() / n, "type": ty});
        if minmax {
            let mut lo = vec![f32::INFINITY; n];
            let mut hi = vec![f32::NEG_INFINITY; n];
            for c in data.chunks(n) {
                for k in 0..n {
                    lo[k] = lo[k].min(c[k]);
                    hi[k] = hi[k].max(c[k]);
                }
            }
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        self.accessors.push(acc);
        self.accessors.len() - 1
    }

    pub fn u16x4(&mut self, data: &[[u16; 4]]) -> usize {
        let v = self.view(bytemuck::cast_slice(data));
        self.accessors.push(json!({"bufferView": v, "componentType": 5123, "count": data.len(), "type": "VEC4"}));
        self.accessors.len() - 1
    }

    pub fn u32s(&mut self, data: &[u32]) -> usize {
        let v = self.view(bytemuck::cast_slice(data));
        self.accessors.push(json!({"bufferView": v, "componentType": 5125, "count": data.len(), "type": "SCALAR"}));
        self.accessors.len() - 1
    }

    pub fn image_view(&mut self, png: &[u8]) -> usize {
        self.view(png)
    }

    /// Serializes with `doc` (buffers, bufferViews and accessors are filled in).
    pub fn finish(mut self, mut doc: Value) -> Vec<u8> {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        doc["asset"] = json!({"version": "2.0"});
        doc["buffers"] = json!([{"byteLength": self.bin.len()}]);
        doc["bufferViews"] = Value::Array(self.views);
        doc["accessors"] = Value::Array(self.accessors);
        let mut js = serde_json::to_vec(&doc).unwrap();
        while !js.len().is_multiple_of(4) {
            js.push(b' ');
        }
        let total = 12 + 8 + js.len() + 8 + self.bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(js.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&js);
        out.extend_from_slice(&(self.bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&self.bin);
        out
    }
}

/// A checkerboard PNG (two colors, `cells` squares per side).
pub fn checker_png(size: u32, cells: u32, a: [u8; 3], b: [u8; 3]) -> Vec<u8> {
    let img = image::RgbaImage::from_fn(size, size, |x, y| {
        let c = if ((x * cells / size) + (y * cells / size)).is_multiple_of(2) { a } else { b };
        image::Rgba([c[0], c[1], c[2], 255])
    });
    let mut bytes = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png).unwrap();
    bytes
}

/// A box column from y=0 to y=`height` with `rings` subdivisions, as (positions, normals, indices).
fn column(half: f32, height: f32, rings: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>) {
    let mut p = Vec::new();
    let mut n = Vec::new();
    let mut uv = Vec::new();
    let mut idx = Vec::new();
    let sides = [(Vec3::X, Vec3::Z), (Vec3::Z, Vec3::NEG_X), (Vec3::NEG_X, Vec3::NEG_Z), (Vec3::NEG_Z, Vec3::X)];
    for (normal, right) in sides {
        let base = (p.len() / 3) as u32;
        for r in 0..=rings {
            let y = height * r as f32 / rings as f32;
            for s in [-1.0f32, 1.0] {
                let v = normal * half + right * half * s + Vec3::Y * y;
                p.extend([v.x, v.y, v.z]);
                n.extend([normal.x, normal.y, normal.z]);
                uv.extend([(s + 1.0) * 0.5, y / height]);
            }
        }
        for r in 0..rings as u32 {
            let a = base + r * 2;
            idx.extend([a, a + 1, a + 3, a, a + 3, a + 2]);
        }
    }
    // Top cap.
    let base = (p.len() / 3) as u32;
    for (x, z) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        p.extend([x * half, height, z * half]);
        n.extend([0.0, 1.0, 0.0]);
        uv.extend([0.0, 0.0]);
    }
    idx.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    (p, n, uv, idx)
}

/// A skinned two-bone column (red, untextured) standing on a textured slab.
///
/// The tip joint's rest pose is bent `rest_bend_deg` about Z relative to its bind pose, so a
/// renderer that treats identity skin matrices as the rest pose draws it straight (wrong).
pub fn skinned_column_glb(rest_bend_deg: f32, slab_rgb: [f32; 4]) -> Vec<u8> {
    let mut g = Glb::default();
    let (p, n, uv, idx) = column(0.25, 2.0, 16);
    let verts = p.len() / 3;
    let mut joints = Vec::with_capacity(verts);
    let mut weights = Vec::with_capacity(verts);
    for i in 0..verts {
        let y = p[i * 3 + 1];
        let t = ((y - 0.7) / 0.6).clamp(0.0, 1.0);
        joints.push([0u16, 1, 0, 0]);
        weights.extend([1.0 - t, t, 0.0, 0.0]);
    }
    let pos = g.f32s(&p, "VEC3", 3, true);
    let nrm = g.f32s(&n, "VEC3", 3, false);
    let tex = g.f32s(&uv, "VEC2", 2, false);
    let jnt = g.u16x4(&joints);
    let wgt = g.f32s(&weights, "VEC4", 4, false);
    let ind = g.u32s(&idx);
    let bind0 = Mat4::IDENTITY;
    let bind1 = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
    let ibm: Vec<f32> = [bind0.inverse(), bind1.inverse()].iter().flat_map(|m| m.to_cols_array()).collect();
    let ibm = g.f32s(&ibm, "MAT4", 16, false);

    // The slab: a flat box, textured with a checkerboard.
    let mut sp = Vec::new();
    let mut sn = Vec::new();
    let mut suv = Vec::new();
    let mut si = Vec::new();
    for (k, (x, z)) in [(-1.0f32, 1.0f32), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)].iter().enumerate() {
        sp.extend([x * 1.2, 0.0, z * 1.2]);
        sn.extend([0.0, 1.0, 0.0]);
        suv.extend([(x + 1.0) * 0.5, (z + 1.0) * 0.5]);
        let _ = k;
    }
    si.extend([0u32, 1, 2, 0, 2, 3]);
    let spos = g.f32s(&sp, "VEC3", 3, true);
    let snrm = g.f32s(&sn, "VEC3", 3, false);
    let suvs = g.f32s(&suv, "VEC2", 2, false);
    let sind = g.u32s(&si);
    let png = checker_png(64, 8, [230, 220, 200], [60, 40, 30]);
    let img_view = g.image_view(&png);

    let tip_rot = Quat::from_rotation_z(rest_bend_deg.to_radians());
    let doc = json!({
        "scene": 0,
        "scenes": [{"nodes": [0, 2, 3]}],
        "nodes": [
            {"name": "root", "children": [1]},
            {"name": "tip", "translation": [0.0, 1.0, 0.0], "rotation": tip_rot.to_array()},
            {"name": "column", "mesh": 0, "skin": 0},
            {"name": "slab", "mesh": 1, "translation": [0.0, 0.0, 0.0]}
        ],
        "skins": [{"joints": [0, 1], "inverseBindMatrices": ibm}],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": tex, "JOINTS_0": jnt, "WEIGHTS_0": wgt}, "indices": ind, "material": 0}]},
            {"primitives": [{"attributes": {"POSITION": spos, "NORMAL": snrm, "TEXCOORD_0": suvs}, "indices": sind, "material": 1}]}
        ],
        "materials": [
            {"pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.15, 0.1, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.5}},
            {"pbrMetallicRoughness": {"baseColorFactor": slab_rgb, "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.9}}
        ],
        "textures": [{"source": 0}],
        "images": [{"bufferView": img_view, "mimeType": "image/png"}]
    });
    g.finish(doc)
}

/// Skin matrices that bend the column's tip by `deg` about Z at its joint (y = 1).
pub fn bend_pose(deg: f32) -> Vec<[f32; 16]> {
    let bind1 = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
    let posed1 = bind1 * Mat4::from_rotation_z(deg.to_radians());
    vec![Mat4::IDENTITY.to_cols_array(), (posed1 * bind1.inverse()).to_cols_array()]
}

/// A red column with one morph target, `lean`, that slides its top 0.6 m along +X (the delta
/// grows linearly with height). Skinned to a single identity joint when `skinned`, so both the
/// static and the skinned vertex paths are exercised.
pub fn morph_column_glb(skinned: bool) -> Vec<u8> {
    let mut g = Glb::default();
    let (p, n, uv, idx) = column(0.25, 2.0, 16);
    let verts = p.len() / 3;
    let lean: Vec<f32> = (0..verts).flat_map(|i| [0.3 * p[i * 3 + 1], 0.0, 0.0]).collect();
    let pos = g.f32s(&p, "VEC3", 3, true);
    let nrm = g.f32s(&n, "VEC3", 3, false);
    let tex = g.f32s(&uv, "VEC2", 2, false);
    let ind = g.u32s(&idx);
    let lean = g.f32s(&lean, "VEC3", 3, true);
    let mut attributes = json!({"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": tex});
    let mut doc = json!({
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "column", "mesh": 0}],
        "materials": [
            {"pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.12, 0.1, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.5}}
        ],
    });
    if skinned {
        attributes["JOINTS_0"] = json!(g.u16x4(&vec![[0u16; 4]; verts]));
        let w: Vec<f32> = (0..verts).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        attributes["WEIGHTS_0"] = json!(g.f32s(&w, "VEC4", 4, false));
        let ibm = g.f32s(&Mat4::IDENTITY.to_cols_array(), "MAT4", 16, false);
        doc["scenes"] = json!([{"nodes": [0, 1]}]);
        doc["nodes"] = json!([{"name": "column", "mesh": 0, "skin": 0}, {"name": "root"}]);
        doc["skins"] = json!([{"joints": [1], "inverseBindMatrices": ibm}]);
    }
    doc["meshes"] = json!([{
        "primitives": [{"attributes": attributes, "indices": ind, "material": 0, "targets": [{"POSITION": lean}]}],
        "weights": [0.0],
        "extras": {"targetNames": ["lean"]}
    }]);
    g.finish(doc)
}

/// Lays images of one size side by side, `across` to a row, for looking at many at once.
pub fn sheet(images: &[image::RgbaImage], across: u32) -> image::RgbaImage {
    let (w, h) = images[0].dimensions();
    let rows = (images.len() as u32).div_ceil(across);
    let mut out = image::RgbaImage::new(w * across, h * rows);
    for (i, img) in images.iter().enumerate() {
        let i = i as u32;
        image::imageops::replace(&mut out, img, (i % across * w) as i64, (i / across * h) as i64);
    }
    out
}

/// The mean colour of a rectangle of an image (left, top, right, bottom).
pub fn mean(img: &image::RgbaImage, [x0, y0, x1, y1]: [u32; 4]) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    for y in y0..y1 {
        for x in x0..x1 {
            for (s, v) in sum.iter_mut().zip(img.get_pixel(x, y).0) {
                *s += v as f32;
            }
        }
    }
    sum.map(|s| s / ((x1 - x0) * (y1 - y0)) as f32)
}

/// A world made by a batch of ops.
pub fn world_of(ops: Value) -> velay_core::World {
    let ops: Vec<velay_core::Op> = serde_json::from_value(ops).unwrap();
    let mut w = velay_core::World::new();
    velay_core::ops::apply_batch(&mut w, &ops).unwrap();
    w
}

/// A cube with rounded edges, as real things have: `half` its size, `round` the edges' radius.
pub fn rounded_box_glb(half: f32, round: f32) -> Vec<u8> {
    let (mut p, mut n, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    // Grid lines crowd at the edges, where the shape turns.
    let turn = |k: usize| (k as f32 / 6.0 * std::f32::consts::FRAC_PI_4).tan();
    let mut lines: Vec<f32> = (0..=6).map(|k| -half + round - round * turn(6 - k)).collect();
    lines.extend((0..=6).map(|k| half - round + round * turn(k)));
    let across = lines.len() as u32;
    for (out, right) in
        [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)].iter().flat_map(|&(o, r)| [(o, r), (-o, r)])
    {
        let up = out.cross(right);
        let base = (p.len() / 3) as u32;
        for &v in &lines {
            for &u in &lines {
                let flat = out * half + right * u + up * v;
                let core = flat.clamp(Vec3::splat(round - half), Vec3::splat(half - round));
                let normal = (flat - core).normalize();
                p.extend((core + normal * round).to_array());
                n.extend(normal.to_array());
            }
        }
        for r in 0..across - 1 {
            for c in 0..across - 1 {
                let a = base + r * across + c;
                idx.extend([a, a + 1, a + across + 1, a, a + across + 1, a + across]);
            }
        }
    }
    let mut g = Glb::default();
    let (pos, nrm, ind) = (g.f32s(&p, "VEC3", 3, true), g.f32s(&n, "VEC3", 3, false), g.u32s(&idx));
    g.finish(json!({
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": pos, "NORMAL": nrm}, "indices": ind, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.25, 0.32, 0.2, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.7}}],
    }))
}

/// A window's frames, read back.
pub struct Screen(wgpu::Texture);

impl Screen {
    pub fn new(gpu: &Gpu, width: u32, height: u32) -> Screen {
        Screen(gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }))
    }

    pub fn draw(&self, r: &mut velay_render::Renderer, gpu: &Gpu, w: &velay_core::World, v: &velay_render::View) {
        r.render(gpu, w, v, &self.0.create_view(&Default::default()), self.0.format(), self.0.width(), self.0.height());
    }

    pub fn read(&self, gpu: &Gpu) -> image::RgbaImage {
        let (w, h) = (self.0.width(), self.0.height());
        let row = (w * 4).next_multiple_of(256);
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.0.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            self.0.size(),
        );
        gpu.queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = buf.slice(..).get_mapped_range().unwrap();
        image::RgbaImage::from_fn(w, h, |x, y| {
            let i = (y * row + x * 4) as usize;
            image::Rgba([data[i], data[i + 1], data[i + 2], data[i + 3]])
        })
    }
}
