//! 3D Gaussian splats: `.ply` (3DGS training output) and `.spz` loading, a per-cloud depth sort
//! on the CPU (re-run only when the view of that cloud changes), and alpha-blended quads drawn
//! inside the main pass after opaque geometry, so meshes in front hide them.

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Quat, Vec3};
use rustc_hash::FxHashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};
// The browser has no `std::time::Instant` (it panics); this is the same type natively.
use velay_core::EntityId;
use web_time::Instant;
use wgpu::util::DeviceExt;

const POLL: Duration = Duration::from_millis(250);
/// Zeroth-order spherical harmonic constant: DC coefficient → color.
const SH_C0: f32 = 0.282_094_8;

/// One splat on the GPU: center, 3D covariance (upper triangle) and packed color.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub(crate) struct GpuSplat {
    pub pos: [f32; 3],
    /// RGBA8 (linear color, opacity) packed little-endian.
    pub color: u32,
    /// xx, xy, xz, yy
    pub cov_a: [f32; 4],
    /// yz, zz, unused, unused
    pub cov_b: [f32; 4],
}

/// A decoded splat cloud.
#[derive(Default)]
pub(crate) struct SplatData {
    pub splats: Vec<GpuSplat>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn pack(pos: Vec3, rgb: [f32; 3], opacity: f32, scale: Vec3, rot: Quat) -> GpuSplat {
    let m = Mat3::from_quat(rot.normalize()) * Mat3::from_diagonal(scale);
    let s = m * m.transpose();
    // Trained colors are display-referred (sRGB); the scene is linear.
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let color = q(srgb_to_linear(rgb[0]))
        | (q(srgb_to_linear(rgb[1])) << 8)
        | (q(srgb_to_linear(rgb[2])) << 16)
        | (q(opacity) << 24);
    GpuSplat {
        pos: pos.to_array(),
        color,
        cov_a: [s.x_axis.x, s.y_axis.x, s.z_axis.x, s.y_axis.y],
        cov_b: [s.z_axis.y, s.z_axis.z, 0.0, 0.0],
    }
}

/// Loads a `.ply` or `.spz` splat file.
pub(crate) fn load(path: &Path) -> Result<SplatData> {
    let bytes = velay_assets::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "ply" => load_ply(&bytes),
        "spz" => load_spz(&bytes),
        _ => bail!("unsupported splat type .{ext} (use .ply or .spz)"),
    }
}

/// Binary little-endian PLY with the 3DGS vertex layout (`x y z f_dc_* opacity scale_* rot_*`,
/// extra properties ignored). Plain colored point clouds (`red green blue`) load as small dots.
pub(crate) fn load_ply(bytes: &[u8]) -> Result<SplatData> {
    let end =
        bytes.windows(11).position(|w| w == b"end_header\n").ok_or_else(|| anyhow!("PLY has no end_header"))? + 11;
    let header = std::str::from_utf8(&bytes[..end]).context("PLY header is not text")?;
    let mut lines = header.lines();
    if lines.next().map(str::trim) != Some("ply") {
        bail!("not a PLY file");
    }
    let mut count = 0usize;
    let mut in_vertex = false;
    let mut props: Vec<(String, usize, char)> = Vec::new(); // name, offset, kind
    let mut stride = 0usize;
    for line in lines {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["format", fmt, ..] if *fmt != "binary_little_endian" => {
                bail!("PLY format {fmt} unsupported (need binary_little_endian)")
            }
            ["element", name, n] => {
                in_vertex = *name == "vertex";
                if in_vertex {
                    count = n.parse().context("bad vertex count")?;
                } else if count > 0 && props.is_empty() {
                    bail!("PLY vertex element has no properties");
                }
            }
            ["property", "list", ..] if in_vertex => bail!("list properties on vertices are unsupported"),
            ["property", ty, name] if in_vertex => {
                let (size, kind) = match *ty {
                    "float" | "float32" => (4, 'f'),
                    "double" | "float64" => (8, 'd'),
                    "uchar" | "uint8" => (1, 'b'),
                    "char" | "int8" => (1, 'c'),
                    "short" | "int16" => (2, 's'),
                    "ushort" | "uint16" => (2, 'S'),
                    "int" | "int32" => (4, 'i'),
                    "uint" | "uint32" => (4, 'I'),
                    other => bail!("PLY property type {other} unsupported"),
                };
                props.push((name.to_string(), stride, kind));
                stride += size;
            }
            _ => {}
        }
    }
    let body = &bytes[end..];
    if body.len() < count * stride {
        bail!("PLY body has {} bytes, {} splats need {}", body.len(), count, count * stride);
    }
    let find = |n: &str| props.iter().find(|p| p.0 == n).map(|p| (p.1, p.2));
    let read = |rec: &[u8], (off, kind): (usize, char)| -> f32 {
        let b = &rec[off..];
        match kind {
            'f' => f32::from_le_bytes(b[..4].try_into().unwrap()),
            'd' => f64::from_le_bytes(b[..8].try_into().unwrap()) as f32,
            'b' => b[0] as f32,
            'c' => b[0] as i8 as f32,
            's' => i16::from_le_bytes(b[..2].try_into().unwrap()) as f32,
            'S' => u16::from_le_bytes(b[..2].try_into().unwrap()) as f32,
            'i' => i32::from_le_bytes(b[..4].try_into().unwrap()) as f32,
            _ => u32::from_le_bytes(b[..4].try_into().unwrap()) as f32,
        }
    };
    let pos = [find("x"), find("y"), find("z")];
    let [Some(px), Some(py), Some(pz)] = pos else { bail!("PLY vertices need x, y, z") };
    let dc = [find("f_dc_0"), find("f_dc_1"), find("f_dc_2")];
    let rgb8 = [find("red"), find("green"), find("blue")];
    let opacity = find("opacity");
    let scale = [find("scale_0"), find("scale_1"), find("scale_2")];
    let rot = [find("rot_0"), find("rot_1"), find("rot_2"), find("rot_3")];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let rec = &body[i * stride..(i + 1) * stride];
        let p = Vec3::new(read(rec, px), read(rec, py), read(rec, pz));
        let rgb = match (dc, rgb8) {
            ([Some(a), Some(b), Some(c)], _) => {
                [0.5 + SH_C0 * read(rec, a), 0.5 + SH_C0 * read(rec, b), 0.5 + SH_C0 * read(rec, c)]
            }
            (_, [Some(a), Some(b), Some(c)]) => [read(rec, a) / 255.0, read(rec, b) / 255.0, read(rec, c) / 255.0],
            _ => [0.8; 3],
        };
        let a = opacity.map(|o| sigmoid(read(rec, o))).unwrap_or(1.0);
        let s = match scale {
            [Some(a), Some(b), Some(c)] => Vec3::new(read(rec, a).exp(), read(rec, b).exp(), read(rec, c).exp()),
            _ => Vec3::splat(0.01),
        };
        let q = match rot {
            // 3DGS stores w first.
            [Some(w), Some(x), Some(y), Some(z)] => {
                Quat::from_xyzw(read(rec, x), read(rec, y), read(rec, z), read(rec, w))
            }
            _ => Quat::IDENTITY,
        };
        let q = if q.length_squared() > 1e-12 { q } else { Quat::IDENTITY };
        out.push(pack(p, rgb, a, s, q));
    }
    Ok(SplatData { splats: out })
}

/// Niantic `.spz` (gzip; versions 2 and 3). Only the base color is used, not higher-order SH.
pub(crate) fn load_spz(bytes: &[u8]) -> Result<SplatData> {
    let mut raw = Vec::new();
    flate2::read::GzDecoder::new(bytes).read_to_end(&mut raw).context("spz is not gzip")?;
    if raw.len() < 16 {
        bail!("spz header truncated");
    }
    let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    if u32_at(0) != 0x5053_474e {
        bail!("not an spz file (bad magic)");
    }
    let version = u32_at(4);
    if !(2..=3).contains(&version) {
        bail!("spz version {version} unsupported");
    }
    let n = u32_at(8) as usize;
    let frac = raw[13] as i32;
    let rot_bytes = if version >= 3 { 4 } else { 3 };
    let need = 16 + n * (9 + 1 + 3 + 3 + rot_bytes);
    if raw.len() < need {
        bail!("spz body truncated ({} of {} bytes)", raw.len(), need);
    }
    let positions = &raw[16..16 + n * 9];
    let alphas = &raw[16 + n * 9..16 + n * 10];
    let colors = &raw[16 + n * 10..16 + n * 13];
    let scales = &raw[16 + n * 13..16 + n * 16];
    let rots = &raw[16 + n * 16..16 + n * (16 + rot_bytes)];
    let scale_div = (1i64 << frac) as f32;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut p = [0.0f32; 3];
        for (k, v) in p.iter_mut().enumerate() {
            let b = &positions[i * 9 + k * 3..];
            let mut fixed = b[0] as i32 | (b[1] as i32) << 8 | (b[2] as i32) << 16;
            if fixed & 0x80_0000 != 0 {
                fixed |= !0xff_ffff;
            }
            *v = fixed as f32 / scale_div;
        }
        // Colors store the SH DC coefficient scaled by 0.15 around 0.5.
        let rgb = [0, 1, 2].map(|k| 0.5 + SH_C0 * ((colors[i * 3 + k] as f32 / 255.0 - 0.5) / 0.15));
        let s = Vec3::new(scales[i * 3] as f32, scales[i * 3 + 1] as f32, scales[i * 3 + 2] as f32) / 16.0 - 10.0;
        let q = if version >= 3 {
            let r = &rots[i * 4..i * 4 + 4];
            let mut comp = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
            let largest = (comp >> 30) as usize;
            let mut q = [0.0f32; 4];
            let mut sum = 0.0;
            for k in (0..4).rev() {
                if k != largest {
                    let mag = comp & 511;
                    let neg = (comp >> 9) & 1;
                    comp >>= 10;
                    let v = std::f32::consts::FRAC_1_SQRT_2 * mag as f32 / 511.0;
                    q[k] = if neg == 1 { -v } else { v };
                    sum += q[k] * q[k];
                }
            }
            q[largest] = (1.0 - sum).max(0.0).sqrt();
            Quat::from_xyzw(q[0], q[1], q[2], q[3])
        } else {
            let r = &rots[i * 3..i * 3 + 3];
            let xyz = Vec3::new(r[0] as f32, r[1] as f32, r[2] as f32) / 127.5 - 1.0;
            Quat::from_xyzw(xyz.x, xyz.y, xyz.z, (1.0 - xyz.length_squared()).max(0.0).sqrt())
        };
        out.push(pack(
            Vec3::from_array(p),
            rgb,
            alphas[i] as f32 / 255.0,
            Vec3::new(s.x.exp(), s.y.exp(), s.z.exp()),
            q,
        ));
    }
    Ok(SplatData { splats: out })
}

/// Orders splats back to front: one counting-sort pass over depth quantized to 16 bits across
/// the cloud's visible depth range. 65k depth levels is finer than blending can show, and a
/// single pass with a cache-resident histogram is several times faster than a full 32-bit sort.
/// `depth` holds (view depth, splat index) for splats in front of the camera.
fn depth_sort(depth: &[(f32, u32)], counts: &mut Vec<u32>, out: &mut Vec<u32>) {
    out.clear();
    if depth.is_empty() {
        return;
    }
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(d, _) in depth {
        lo = lo.min(d);
        hi = hi.max(d);
    }
    let scale = 65535.0 / (hi - lo).max(1e-6);
    let key = |d: f32| ((hi - d) * scale) as usize; // farthest first
    counts.clear();
    counts.resize(65536, 0);
    for &(d, _) in depth {
        counts[key(d)] += 1;
    }
    let mut sum = 0;
    for c in counts.iter_mut() {
        let v = *c;
        *c = sum;
        sum += v;
    }
    out.resize(depth.len(), 0);
    for &(d, i) in depth {
        let k = key(d);
        out[counts[k] as usize] = i;
        counts[k] += 1;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CloudUniform {
    model: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    /// viewport width, height, focal x, focal y (pixels)
    viewport: [f32; 4],
    /// opacity multiplier, tan half fov x, tan half fov y, exposure to undo for true colour (0: off)
    params: [f32; 4],
    /// x the tone curve to undo for true colour (`film::tone_number`)
    film: [f32; 4],
}

struct Asset {
    path: PathBuf,
    stamp: Option<SystemTime>,
    checked: Instant,
    gpu: Option<(wgpu::Buffer, u32)>,
    /// Centers, kept for sorting.
    centers: Vec<[f32; 3]>,
    error: Option<String>,
    generation: u64,
}

/// Per-entity sort state and buffers.
struct Cloud {
    uniform: wgpu::Buffer,
    order: wgpu::Buffer,
    order_cap: u64,
    bind_group: Option<wgpu::BindGroup>,
    /// What the current order was sorted for: (view * model, asset generation).
    sorted_for: Option<(Mat4, u64)>,
    count: u32,
    seen: bool,
}

/// One cloud ready to draw this frame.
pub(crate) struct CloudDraw {
    pub entity: EntityId,
    pub distance: f32,
}

pub(crate) struct Splats {
    assets: FxHashMap<String, Asset>,
    clouds: FxHashMap<EntityId, Cloud>,
    layout: wgpu::BindGroupLayout,
    /// Built with the first cloud drawn, for the targets it is drawn into (`into`).
    pipeline: Option<wgpu::RenderPipeline>,
    /// The same for a target of one sample a pixel, for the clouds before water.
    over_water: Option<wgpu::RenderPipeline>,
    into: (wgpu::TextureFormat, wgpu::TextureFormat, u32),
    pl: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    depth: Vec<(f32, u32)>,
    counts: Vec<u32>,
    order: Vec<u32>,
    pub draws: Vec<CloudDraw>,
    generation: u64,
}

impl Splats {
    fn pipeline(
        device: &wgpu::Device,
        pl: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        hdr: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        msaa: u32,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splats"),
            layout: Some(pl),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: msaa, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: crate::kept::store(device).as_ref(),
        })
    }

    /// Draws into scene targets with `msaa` samples a pixel from now on.
    pub fn set_samples(&mut self, msaa: u32) {
        self.into.2 = msaa;
        self.pipeline = None;
    }

    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, depth: wgpu::TextureFormat, msaa: u32) -> Splats {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty,
            count: None,
        };
        let storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(1, storage),
                entry(2, storage),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splats"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/splat.wgsl").into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splats"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        Splats {
            assets: FxHashMap::default(),
            clouds: FxHashMap::default(),
            layout,
            pipeline: None,
            over_water: None,
            into: (hdr, depth, msaa),
            pl,
            shader,
            depth: Vec::new(),
            counts: Vec::new(),
            order: Vec::new(),
            draws: Vec::new(),
            generation: 0,
        }
    }

    /// Loads or reloads `key` as needed; true when it has splats to draw.
    fn ensure_asset(&mut self, device: &wgpu::Device, root: Option<&Path>, key: &str) -> bool {
        let now = Instant::now();
        if let Some(a) = self.assets.get(key)
            && now.duration_since(a.checked) < POLL
        {
            return a.gpu.is_some();
        }
        let path = root.map(|r| r.join(key)).unwrap_or_else(|| PathBuf::from(key));
        let stamp = velay_assets::file_stamp(&path);
        if let Some(a) = self.assets.get_mut(key) {
            a.checked = now;
            if a.stamp == stamp {
                return a.gpu.is_some();
            }
        }
        let result =
            if stamp.is_none() { Err(anyhow!("splat file not found: {}", path.display())) } else { load(&path) };
        let entry = self.assets.entry(key.to_string()).or_insert_with(|| Asset {
            path: path.clone(),
            stamp: None,
            checked: now,
            gpu: None,
            centers: Vec::new(),
            error: None,
            generation: 0,
        });
        entry.stamp = stamp;
        entry.checked = now;
        entry.path = path;
        match result {
            Ok(data) if !data.splats.is_empty() => {
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("splats"),
                    contents: bytemuck::cast_slice(&data.splats),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                entry.centers = data.splats.iter().map(|s| s.pos).collect();
                entry.gpu = Some((buf, data.splats.len() as u32));
                entry.error = None;
                self.generation += 1;
                entry.generation = self.generation;
                log::info!("loaded splats {key} ({} splats)", data.splats.len());
            }
            Ok(_) => entry.error = Some(format!("{key}: no splats in file")),
            Err(e) => entry.error = Some(format!("{key}: {e:#}")),
        }
        entry.gpu.is_some()
    }

    /// Splat assets that are missing or failed to load.
    pub fn errors(&self) -> Vec<String> {
        let mut v: Vec<String> = self.assets.values().filter_map(|a| a.error.clone()).collect();
        v.sort();
        v
    }

    /// Updates every visible cloud: loads assets, re-sorts clouds whose view changed, and
    /// uploads the per-cloud uniform. Fills `self.draws`, back to front. Returns splats drawn.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        root: Option<&Path>,
        clouds: &[(EntityId, Mat4, String, f32, f32)],
        view: Mat4,
        proj: Mat4,
        (width, height): (u32, u32),
        tone: velay_core::ToneCurve,
    ) -> u32 {
        self.draws.clear();
        if !clouds.is_empty() && self.pipeline.is_none() {
            let (hdr, depth, msaa) = self.into;
            self.pipeline = Some(Self::pipeline(device, &self.pl, &self.shader, hdr, depth, msaa));
        }
        for c in self.clouds.values_mut() {
            c.seen = false;
        }
        let mut total = 0;
        for (e, model, asset, opacity, true_exposure) in clouds {
            if !self.ensure_asset(device, root, asset) {
                continue;
            }
            let a = &self.assets[asset.as_str()];
            let (buf, _) = a.gpu.as_ref().unwrap();
            let cloud = self.clouds.entry(*e).or_insert_with(|| Cloud {
                uniform: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("splat cloud"),
                    size: std::mem::size_of::<CloudUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                order: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("splat order"),
                    size: 4,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                order_cap: 1,
                bind_group: None,
                sorted_for: None,
                count: 0,
                seen: true,
            });
            cloud.seen = true;
            let vm = view * *model;
            let stale = match cloud.sorted_for {
                Some((m, g)) => g != a.generation || !m.abs_diff_eq(vm, 1e-4),
                None => true,
            };
            if stale {
                // Depth along the view axis; behind-the-camera splats are dropped.
                let r = vm.row(2);
                self.depth.clear();
                for (i, p) in a.centers.iter().enumerate() {
                    let d = -(r.x * p[0] + r.y * p[1] + r.z * p[2] + r.w);
                    if d > 0.0 {
                        self.depth.push((d, i as u32));
                    }
                }
                depth_sort(&self.depth, &mut self.counts, &mut self.order);
                let need = (self.order.len().max(1) as u64) * 4;
                if need > cloud.order_cap * 4 {
                    cloud.order_cap = need.div_ceil(4).next_power_of_two();
                    cloud.order = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("splat order"),
                        size: cloud.order_cap * 4,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    cloud.bind_group = None;
                }
                if !self.order.is_empty() {
                    queue.write_buffer(&cloud.order, 0, bytemuck::cast_slice(&self.order));
                }
                cloud.count = self.order.len() as u32;
                cloud.sorted_for = Some((vm, a.generation));
                cloud.bind_group = None; // the asset buffer may have changed too
            }
            if cloud.bind_group.is_none() {
                cloud.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("splat cloud"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: cloud.uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: cloud.order.as_entire_binding() },
                    ],
                }));
            }
            let fx = proj.x_axis.x * width as f32 * 0.5;
            let fy = proj.y_axis.y * height as f32 * 0.5;
            let u = CloudUniform {
                model: model.to_cols_array_2d(),
                view: view.to_cols_array_2d(),
                proj: proj.to_cols_array_2d(),
                viewport: [width as f32, height as f32, fx, fy],
                params: [opacity.clamp(0.0, 1.0), 1.0 / proj.x_axis.x, 1.0 / proj.y_axis.y, *true_exposure],
                film: [crate::film::tone_number(tone), 0.0, 0.0, 0.0],
            };
            queue.write_buffer(&cloud.uniform, 0, bytemuck::bytes_of(&u));
            total += cloud.count;
            let center = view.transform_point3(model.w_axis.truncate());
            self.draws.push(CloudDraw { entity: *e, distance: -center.z });
        }
        // Forget clouds whose entity is gone.
        self.clouds.retain(|_, c| c.seen);
        self.draws.sort_by(|a, b| b.distance.total_cmp(&a.distance));
        total
    }

    /// Whether no cloud was prepared for this frame.
    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }

    /// Draws the prepared clouds (inside the main pass, after opaque geometry and the sky).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_with(self.pipeline.as_ref(), pass);
    }

    /// Makes ready for [`Splats::draw_over_water`].
    pub fn prepare_over_water(&mut self, device: &wgpu::Device) {
        let (hdr, depth, _) = self.into;
        self.over_water.get_or_insert_with(|| Self::pipeline(device, &self.pl, &self.shader, hdr, depth, 1));
    }

    /// Draws them again into the lit scene, whose depth lets through only what stands before the water.
    pub fn draw_over_water(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_with(self.over_water.as_ref(), pass);
    }

    fn draw_with(&self, pipeline: Option<&wgpu::RenderPipeline>, pass: &mut wgpu::RenderPass<'_>) {
        let Some(pipeline) = pipeline.filter(|_| !self.draws.is_empty()) else { return };
        pass.set_pipeline(pipeline);
        for d in &self.draws {
            let c = &self.clouds[&d.entity];
            if c.count == 0 {
                continue;
            }
            pass.set_bind_group(0, c.bind_group.as_ref().unwrap(), &[]);
            pass.draw(0..4, 0..c.count);
        }
    }
}
