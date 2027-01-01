//! The sun's shadows as sharp as the picture, from one's feet to the horizon (`Environment::sharp_shadows`).
//!
//! The four shadow maps of shadow.rs each serve a stretch of the view with as many texels as the next, wherever
//! in it anything is seen. Here the sun's whole view of the world is cut into squares of [`INNER`] texels, at
//! [`LEVELS`] sizes each twice as coarse as the last, and only those are drawn that the picture shows something in, at
//! the size whose texels are as large there as a pixel (as in Unreal Engine's virtual shadow maps). Which those are the
//! GPU says from the depth of the last frame (pages.wgsl). They stand still in the world, so a square is drawn again
//! only when something that casts into it has changed.
//!
//! Where a square isn't drawn yet the shaders take the next coarser one (`page_shadow` in scene.wgsl), and past those
//! the shadow maps, which are drawn as ever. A sun that moves leaves no square as it was: then the maps serve alone.

use crate::resources::GpuModel;
use bytemuck::{Pod, Zeroable};
use glam::{IVec2, Mat3, Mat4, Vec2, Vec3, Vec4};
use rustc_hash::FxHashSet;
use std::hash::Hasher;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Sizes of squares. (As `PAGE_LEVELS` in scene.wgsl has it, and so on down to `FINEST`.)
pub(crate) const LEVELS: usize = 12;
/// Squares of a level that the book has room for, each way: those further off are in the next.
const SIDE: i32 = 64;
/// Texels a square is wide as it is drawn, how many of them on each side are its neighbours' too, and the rest.
const WIDE: u32 = 128;
const EDGE: i32 = 4;
const INNER: i32 = WIDE as i32 - 2 * EDGE;
/// Metres a texel of the finest level covers.
const FINEST: f32 = 0.0025;
/// Squares along each side of a layer, and layers.
const ACROSS: u32 = 4;
const LAYERS: u32 = 64;
const SLOTS: usize = (ACROSS * ACROSS * LAYERS) as usize;
/// The most squares a frame of a running game draws.
const A_FRAME: usize = 64;
/// Frames that a square is wanted for after it was last seen. (Each look is at another of every 16 pixels, and one
/// frame's answer is often awaited while the next goes by.)
const KEPT: u64 = 48;
/// How often a still picture is looked at: every pixel once, and on until `bias` has settled.
const LOOKS: u32 = 30;
const STRIDE: u64 = 256;
const WORDS: usize = LEVELS * (SIDE * SIDE) as usize / 32;

/// A square: its level, and its place among that level's.
type Key = (u8, IVec2);

struct Page {
    key: Key,
    /// A sum of all that cast into it when it was drawn; `None` before.
    print: Option<u64>,
    /// The frames it was last drawn in and last asked for.
    made: u64,
    seen: u64,
}

/// A thing that casts the sun's shadow.
pub(crate) struct Caster {
    pub instance: u32,
    pub sphere: Vec4,
    pub model: u32,
    pub part: u16,
    pub skinned: bool,
    /// How much larger the thing is than its model, for the choice of a coarser part; 0 for one whose part is settled.
    pub scale: f32,
    /// Everything its shadow comes from but the part.
    pub print: u64,
}

/// A run of `list` drawn as one.
struct Draw {
    model: u32,
    part: u16,
    skinned: bool,
    instances: std::ops::Range<u32>,
}

/// The view that asks for squares.
#[derive(Clone, Copy)]
pub(crate) struct Looks {
    pub inv_view_proj: Mat4,
    pub eye: Vec3,
    pub forward: Vec3,
    /// Metres a pixel covers a metre off, and at any distance in a view without perspective.
    pub pixel: [f32; 2],
    pub size: (u32, u32),
    pub samples: u32,
    /// The tangent of half the sun's width.
    pub wide: f32,
    /// How far from the eye shadows are looked for.
    pub reach: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Mark {
    inv_view_proj: [[f32; 4]; 4],
    from_world: [[f32; 4]; 4],
    eye: [f32; 4],
    forward: [f32; 4],
    steps: [i32; 4],
    more: [f32; 4],
}

const IDLE: u8 = 0;
const COMING: u8 = 1;
const HERE: u8 = 2;

pub(crate) struct Pages {
    frame: u64,
    slots: Vec<Option<Page>>,
    /// Which slot holds the square of each place in the book ([`place`]), or [`NONE`].
    by: Vec<u16>,
    /// How the light looks at the world: its turn, and the depths that are in the maps.
    turn: Mat3,
    depths: (f32, f32),
    /// How much coarser than the pixels the squares are, in levels, when there are too many of them.
    bias: f32,
    wanted: Vec<Key>,
    waiting: u32,
    drawn: u32,
    /// Changes with what the squares show.
    pub epoch: u64,
    book: wgpu::Texture,
    book_view: wgpu::TextureView,
    was: Vec<u32>,
    maps: wgpu::TextureView,
    layers: Vec<wgpu::TextureView>,
    /// The squares' matrices, and the instances that each draw reads.
    places: wgpu::Buffer,
    list: wgpu::Buffer,
    clear: wgpu::RenderPipeline,
    mark_layout: [wgpu::BindGroupLayout; 2],
    mark: [Option<wgpu::ComputePipeline>; 2],
    mark_uniform: wgpu::Buffer,
    bits: wgpu::Buffer,
    back: wgpu::Buffer,
    state: Arc<AtomicU8>,
    copied: bool,
    /// The light's turn when what is in `back` was asked for.
    asked: Mat3,
    /// The square under the eye at each level, when what is in `back` was asked for.
    about: [IVec2; LEVELS],
    /// This frame's.
    work: Vec<(u16, Vec<Draw>)>,
    instances: Vec<u32>,
    /// A sum of all that casts.
    cast: u64,
    /// Every square holds what it should, if nothing casts otherwise than in the last frame.
    calm: bool,
    /// Frames whose depth was looked at since anything changed.
    looked: u32,
    marks: u64,
    /// An answer has come that hasn't been acted on.
    answered: bool,
    /// From which frame `bias` may change again: what it did before is known then.
    eased: u64,
}

const NONE: u16 = u16::MAX;

/// A square's place in the book.
fn place((level, at): Key) -> usize {
    let at = at.rem_euclid(IVec2::splat(SIDE));
    (at.x + (at.y + level as i32 * SIDE) * SIDE) as usize
}

fn texel(level: usize) -> f32 {
    FINEST * (1u32 << level) as f32
}

/// The squares of a level that what lies within `r` of `at` on the light's plane shows in.
fn squares(level: usize, at: Vec2, r: f32) -> (IVec2, IVec2) {
    let t = texel(level);
    let (lo, hi) = ((at - r) / t, (at + r) / t);
    let (edge, inner) = (EDGE as f32, INNER as f32);
    (((lo - edge) / inner).floor().as_ivec2(), ((hi + edge) / inner).floor().as_ivec2())
}

impl Pages {
    pub fn new(device: &wgpu::Device) -> Pages {
        let size = WIDE * ACROSS;
        let maps = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow squares"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: LAYERS },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let layers = (0..LAYERS)
            .map(|k| {
                maps.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: k,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let book = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow squares' book"),
            size: wgpu::Extent3d { width: SIDE as u32, height: SIDE as u32 * LEVELS as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow squares, cleared"),
            source: wgpu::ShaderSource::Wgsl(
                "@vertex fn vs_clear(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                    return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 1.0, 1.0);
                }"
                .into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow squares, cleared"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let clear = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow squares, cleared"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_clear"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: crate::kept::store(device).as_ref(),
        });
        let mark_layout = [false, true].map(|multisampled| {
            let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty,
                count: None,
            };
            let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow squares, asked for"),
                entries: &[
                    entry(0, buffer(wgpu::BufferBindingType::Uniform)),
                    entry(
                        1,
                        wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled,
                        },
                    ),
                    entry(2, buffer(wgpu::BufferBindingType::Storage { read_only: false })),
                ],
            })
        });
        use wgpu::BufferUsages as U;
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shadow squares"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Pages {
            frame: 0,
            slots: std::iter::repeat_with(|| None).take(SLOTS).collect(),
            by: vec![NONE; LEVELS * (SIDE * SIDE) as usize],
            turn: Mat3::IDENTITY,
            depths: (0.0, 0.0),
            bias: 0.0,
            wanted: Vec::new(),
            waiting: 0,
            drawn: 0,
            epoch: 0,
            book_view: book.create_view(&Default::default()),
            book,
            was: vec![0; LEVELS * (SIDE * SIDE) as usize],
            maps: maps.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            }),
            layers,
            places: buffer(SLOTS as u64 * STRIDE, U::UNIFORM | U::COPY_DST),
            list: buffer(1 << 16, U::STORAGE | U::COPY_DST),
            clear,
            mark_layout,
            mark: [None, None],
            mark_uniform: buffer(std::mem::size_of::<Mark>() as u64, U::UNIFORM | U::COPY_DST),
            bits: buffer(WORDS as u64 * 4, U::STORAGE | U::COPY_SRC | U::COPY_DST),
            back: buffer(WORDS as u64 * 4, U::MAP_READ | U::COPY_DST),
            state: Arc::new(AtomicU8::new(IDLE)),
            copied: false,
            asked: Mat3::IDENTITY,
            cast: 0,
            calm: false,
            looked: 0,
            marks: 0,
            answered: false,
            eased: 0,
            about: [IVec2::ZERO; LEVELS],
            work: Vec::new(),
            instances: Vec::new(),
        }
    }

    /// What the scene's shader reads: where each square is, and the squares.
    pub fn views(&self) -> [&wgpu::TextureView; 2] {
        [&self.book_view, &self.maps]
    }

    /// From the world to metres on the light's plane (y down, as the maps lie) and depth in them.
    pub fn light_from_world(&self) -> Mat4 {
        let (near, far) = self.depths;
        let long = 1.0 / (far - near).max(1e-3);
        let flat = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, -1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -long, 0.0),
            Vec4::new(0.0, 0.0, -near * long, 1.0),
        );
        flat * Mat4::from_mat3(self.turn)
    }

    pub fn bias(&self) -> f32 {
        self.bias
    }

    /// Squares that are wanted and not drawn yet, or not as things are now.
    pub fn waiting(&self) -> u32 {
        self.waiting
    }

    /// Squares drawn for this frame.
    pub fn drawn(&self) -> u32 {
        self.drawn
    }

    /// A capture's squares are as coarse as its own view asks, whatever was seen before it.
    pub fn restart(&mut self) {
        self.bias = 0.0;
        self.wanted.clear();
    }

    /// A new frame, lit from `turn`, with the scene between `lo` and `hi`. Where the light comes another way than in
    /// the last, no square is as it should be.
    pub fn begin(&mut self, turn: Mat3, lo: Vec3, hi: Vec3) {
        self.frame += 1;
        self.work.clear();
        self.instances.clear();
        self.drawn = 0;
        let (mut near, mut far) = (f32::INFINITY, f32::NEG_INFINITY);
        for i in 0..8 {
            let c = Vec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            );
            let d = -(turn * c).z;
            (near, far) = (near.min(d), far.max(d));
        }
        // The depths of the scene, with room to grow: every square is drawn anew when they change.
        let (from, to) = self.depths;
        let long = (far - near).max(1.0);
        let fits = near >= from && far <= to && to - from <= long * 4.0 + 8.0;
        let same = turn == self.turn;
        if !same || !fits {
            self.turn = turn;
            self.depths = (near - long * 0.25 - 1.0, far + long * 0.25 + 1.0);
            self.slots.iter_mut().for_each(|s| *s = None);
            self.by.fill(NONE);
            self.calm = false;
            self.epoch += 1;
        }
        if !same {
            self.wanted.clear();
        }
    }

    /// Whether a picture that stays the same has been looked at everywhere; else it has to be drawn again for it.
    /// Called once a frame, with whether it is the last one's again.
    pub fn settle(&mut self, same: bool) -> bool {
        if !same {
            self.looked = 0;
        }
        self.looked > LOOKS && self.frame >= self.eased
    }

    /// Between the two pictures that a capture draws: whether the first asked for more than there is room for, and
    /// has to be drawn once more, with coarser squares.
    pub fn short(&mut self, device: &wgpu::Device) -> bool {
        self.collect(device, true);
        let over = self.wanted.len() as f32 / SLOTS as f32;
        if over <= 1.0 || self.bias >= 4.0 {
            return false;
        }
        self.bias += over.log2() * 0.5 + 0.1;
        true
    }

    fn find(&self, key: Key) -> Option<u16> {
        let slot = self.by[place(key)];
        (slot != NONE && self.slots[slot as usize].as_ref().is_some_and(|p| p.key == key)).then_some(slot)
    }

    fn drop_page(&mut self, slot: u16) {
        if let Some(old) = self.slots[slot as usize].take() {
            self.by[place(old.key)] = NONE;
        }
    }

    /// Takes in what the last frames asked for; `wait` for it, if it is on its way.
    fn collect(&mut self, device: &wgpu::Device, wait: bool) {
        if wait && self.state.load(Ordering::Acquire) == COMING {
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        if self.state.load(Ordering::Acquire) != HERE {
            return;
        }
        if self.asked == self.turn
            && let Ok(bytes) = self.back.slice(..).get_mapped_range()
        {
            self.wanted.clear();
            self.answered = true;
            let words: &[u32] = bytemuck::cast_slice(&bytes);
            for (k, word) in words.iter().enumerate() {
                let mut left = *word;
                while left != 0 {
                    let i = k as i32 * 32 + left.trailing_zeros() as i32;
                    left &= left - 1;
                    let level = (i / (SIDE * SIDE)) as usize;
                    let at = IVec2::new(i % SIDE, i / SIDE % SIDE);
                    // (The one of those that share the place in the book that is nearest to the eye.)
                    let about = self.about[level];
                    let off = (at - about + SIDE / 2).rem_euclid(IVec2::splat(SIDE)) - SIDE / 2;
                    self.wanted.push((level as u8, about + off));
                }
            }
        }
        self.back.unmap();
        self.state.store(IDLE, Ordering::Release);
    }

    /// Chooses the squares this frame draws, and of what: `casters`, whose coarser parts are in `models`.
    pub fn gather<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        casters: &[Caster],
        models: impl Fn(u32) -> &'a GpuModel,
        capturing: bool,
    ) {
        self.collect(device, capturing);
        // (A square shown anew begins with the coarsest: they cover the most.)
        let mut wanted = std::mem::take(&mut self.wanted);
        wanted.sort_unstable_by_key(|(level, at)| (std::cmp::Reverse(*level), at.y, at.x));
        let now = self.frame;
        let mut missing = Vec::new();
        for key in &wanted {
            match self.find(*key) {
                Some(slot) => self.slots[slot as usize].as_mut().expect("a square in the book").seen = now,
                None => missing.push(*key),
            }
        }
        // (A live frame asks for a sixteenth of what the picture shows: what the last ones asked for is in use too.)
        let lately = if capturing { now } else { now.saturating_sub(KEPT) };
        let in_use = |p: &Option<Page>| p.as_ref().is_some_and(|p| p.seen >= lately);
        let used = self.slots.iter().filter(|p| in_use(p)).count();
        let rested = std::mem::take(&mut self.answered) && !capturing && now >= self.eased;
        if !missing.is_empty() {
            let mut free: Vec<(u64, u16)> = (self.slots.iter().zip(0..))
                .filter(|(p, _)| !in_use(p))
                .map(|(p, k)| (p.as_ref().map_or(0, |p| p.seen), k))
                .collect();
            free.sort_unstable_by(|a, b| b.cmp(a));
            if missing.len() > free.len() && rested && self.bias < 4.0 {
                // (Those as fine as before are wanted no more, but for what this frame asks for again.)
                self.bias += 0.5;
                self.eased = now + KEPT;
                self.slots.iter_mut().flatten().filter(|p| p.seen < now).for_each(|p| p.seen = 0);
            }
            for key in missing {
                // (Two squares as far apart as the book is wide have one place in it: the one asked for takes it.)
                let taken = self.by[place(key)];
                let slot = if taken != NONE { Some(taken) } else { free.pop().map(|f| f.1) };
                let Some(slot) = slot else { continue };
                if self.slots[slot as usize].as_ref().is_some_and(|p| p.seen == now) {
                    continue;
                }
                self.drop_page(slot);
                self.slots[slot as usize] = Some(Page { key, print: None, made: 0, seen: now });
                self.by[place(key)] = slot;
                self.calm = false;
            }
        } else if rested && used * 4 < SLOTS && self.bias > 0.0 {
            // (Half a level finer takes twice the squares, which leaves room: this never goes back and forth.)
            self.bias = (self.bias - 0.5).max(0.0);
            self.eased = now + KEPT;
        }
        // (Until the next answer comes, these are still wanted.)
        self.wanted = wanted;

        // What casts into each.
        let cast = casters.iter().fold(0u64, |sum, c| sum.wrapping_add(c.print));
        if !self.calm || cast != self.cast {
            self.cast = cast;
            self.choose(casters, models, capturing);
        }
        self.write_book(queue);
    }

    /// Finds out which squares aren't as they should be, and what to draw them of.
    fn choose<'a>(&mut self, casters: &[Caster], models: impl Fn(u32) -> &'a GpuModel, capturing: bool) {
        let now = self.frame;
        let mut of_level: [Vec<(IVec2, u16)>; LEVELS] = Default::default();
        for (slot, p) in self.slots.iter().enumerate().filter_map(|(k, p)| Some((k, p.as_ref()?))) {
            of_level[p.key.0 as usize].push((p.key.1, slot as u16));
        }
        let ends = of_level
            .each_ref()
            .map(|l| l.iter().fold((IVec2::MAX, IVec2::MIN), |(lo, hi), (at, _)| (lo.min(*at), hi.max(*at))));
        let mut prints = vec![1u64; SLOTS];
        let mut hits: Vec<(u16, bool, u32, u16, u32)> = Vec::new();
        for c in casters {
            let at = self.turn * c.sphere.truncate();
            let at = Vec2::new(at.x, -at.y);
            for (level, there) in of_level.iter().enumerate().filter(|(_, l)| !l.is_empty()) {
                let (lo, hi) = squares(level, at, c.sphere.w);
                let (lo, hi) = (lo.max(ends[level].0), hi.min(ends[level].1));
                if lo.cmpgt(hi).any() {
                    continue;
                }
                let mut is = None;
                let mut hit = |slot: u16| {
                    let (part, print) = *is.get_or_insert_with(|| {
                        let part = match c.scale > 0.0 {
                            true => coarser(models(c.model), c.part, texel(level) * 0.75 / c.scale),
                            false => c.part,
                        };
                        let mut h = rustc_hash::FxHasher::default();
                        h.write_u64(c.print);
                        h.write_u16(part);
                        (part, h.finish())
                    });
                    let sum = &mut prints[slot as usize];
                    *sum = sum.wrapping_add(print);
                    hits.push((slot, c.skinned, c.model, part, c.instance));
                };
                let wide = hi.as_i64vec2() - lo.as_i64vec2() + 1;
                if wide.x * wide.y < there.len() as i64 {
                    for at in (lo.y..=hi.y).flat_map(|y| (lo.x..=hi.x).map(move |x| IVec2::new(x, y))) {
                        if let Some(slot) = self.find((level as u8, at)) {
                            hit(slot);
                        }
                    }
                } else {
                    for (_, slot) in there.iter().filter(|(at, _)| at.cmpge(lo).all() && at.cmple(hi).all()) {
                        hit(*slot);
                    }
                }
            }
        }

        // Those to draw now: what was never drawn first, then what has waited longest; the rest in the frames to come.
        let mut due: Vec<(u64, std::cmp::Reverse<u8>, u16)> = Vec::new();
        for (slot, page) in self.slots.iter().enumerate() {
            let Some(p) = page else { continue };
            if p.print != Some(prints[slot]) && now - p.seen < KEPT {
                due.push((p.made, std::cmp::Reverse(p.key.0), slot as u16));
            }
        }
        due.sort_unstable();
        self.waiting = 0;
        self.calm = capturing || due.len() <= A_FRAME;
        if !capturing && due.len() > A_FRAME {
            self.waiting = (due.len() - A_FRAME) as u32;
            due.truncate(A_FRAME);
        }
        // Whatever isn't as things are now, and that nobody has asked for, is let go.
        for slot in 0..SLOTS {
            if self.slots[slot].as_ref().is_some_and(|p| p.print != Some(prints[slot]) && now - p.seen >= KEPT) {
                self.drop_page(slot as u16);
            }
        }
        let chosen: FxHashSet<u16> = due.iter().map(|d| d.2).collect();
        hits.retain(|h| chosen.contains(&h.0));
        hits.sort_unstable();
        let mut slots: Vec<u16> = chosen.into_iter().collect();
        slots.sort_unstable();
        let mut from = hits.iter().peekable();
        for slot in slots {
            let mut draws: Vec<Draw> = Vec::new();
            while let Some((_, skinned, model, part, instance)) = from.next_if(|h| h.0 == slot) {
                let at = self.instances.len() as u32;
                self.instances.push(*instance);
                match draws.last_mut().filter(|d| (d.skinned, d.model, d.part) == (*skinned, *model, *part)) {
                    Some(d) => d.instances.end = at + 1,
                    None => {
                        draws.push(Draw { model: *model, part: *part, skinned: *skinned, instances: at..at + 1 });
                    }
                }
            }
            let page = self.slots[slot as usize].as_mut().expect("a square to draw");
            (page.print, page.made) = (Some(prints[slot as usize]), now);
            self.work.push((slot, draws));
        }
        self.drawn = self.work.len() as u32;
    }

    fn write_book(&mut self, queue: &wgpu::Queue) {
        let mut book = vec![0u32; self.was.len()];
        for (slot, page) in self.slots.iter().enumerate() {
            let Some(p) = page.as_ref().filter(|p| p.print.is_some()) else { continue };
            let far = (p.key.1.div_euclid(IVec2::splat(SIDE)) & 511).as_uvec2();
            book[place(p.key)] = 1 << 31 | far.x << 19 | far.y << 10 | slot as u32;
        }
        if book != self.was || !self.work.is_empty() {
            self.epoch += 1;
        }
        if book != self.was {
            queue.write_texture(
                self.book.as_image_copy(),
                bytemuck::cast_slice(&book),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIDE as u32 * 4), rows_per_image: None },
                self.book.size(),
            );
            self.was = book;
        }
    }

    /// What one square looks at.
    fn look(&self, (level, at): Key) -> Mat4 {
        let t = texel(level as usize);
        let lo = (at * INNER - EDGE).as_vec2() * t;
        let hi = lo + WIDE as f32 * t;
        let (near, far) = self.depths;
        glam::camera::rh::proj::directx::orthographic(lo.x, hi.x, -hi.y, -lo.y, near, far) * Mat4::from_mat3(self.turn)
    }

    /// Draws the chosen squares: `bind` makes the group that the shadow pipelines read from the squares' matrices and
    /// the list of instances, `draw` draws one part of a model for a run of them.
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        timer: &crate::timing::GpuTimer,
        bind: impl FnOnce(&wgpu::Buffer, &wgpu::Buffer) -> wgpu::BindGroup,
        mut draw: impl FnMut(&mut wgpu::RenderPass<'_>, bool, u32, u16, std::ops::Range<u32>),
    ) {
        if self.work.is_empty() {
            return;
        }
        let bytes = self.instances.len() as u64 * 4;
        if self.list.size() < bytes {
            self.list = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shadow squares"),
                size: bytes.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.list, 0, bytemuck::cast_slice(&self.instances));
        let mut places = vec![[0f32; STRIDE as usize / 4]; self.work.len()];
        for (to, (slot, _)) in places.iter_mut().zip(&self.work) {
            let key = self.slots[*slot as usize].as_ref().expect("a square to draw").key;
            to[..16].copy_from_slice(&self.look(key).to_cols_array());
        }
        queue.write_buffer(&self.places, 0, bytemuck::cast_slice(&places));
        let group = bind(&self.places, &self.list);
        let in_layer = (ACROSS * ACROSS) as u16;
        let mut k = 0;
        for of_layer in self.work.chunk_by(|a, b| a.0 / in_layer == b.0 / in_layer) {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow squares"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.layers[(of_layer[0].0 / in_layer) as usize],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.pass("shadow"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for (slot, draws) in of_layer {
                let (x, y) = (*slot as u32 % ACROSS * WIDE, *slot as u32 / ACROSS % ACROSS * WIDE);
                pass.set_viewport(x as f32, y as f32, WIDE as f32, WIDE as f32, 0.0, 1.0);
                pass.set_scissor_rect(x, y, WIDE, WIDE);
                pass.set_pipeline(&self.clear);
                pass.draw(0..3, 0..1);
                pass.set_bind_group(0, &group, &[(k * STRIDE) as u32]);
                k += 1;
                for d in draws {
                    draw(&mut pass, d.skinned, d.model, d.part, d.instances.clone());
                }
            }
        }
    }

    /// Asks which squares the picture whose depth is `depth` shows something in.
    pub fn mark(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        v: &Looks,
        capturing: bool,
    ) {
        self.collect(device, capturing);
        if self.state.load(Ordering::Acquire) != IDLE {
            return;
        }
        self.asked = self.turn;
        let eye = self.turn * v.eye;
        let eye = Vec2::new(eye.x, -eye.y);
        self.about = std::array::from_fn(|l| (eye / (texel(l) * INNER as f32)).floor().as_ivec2());
        // (A capture looks at every pixel; a game at one of sixteen, another each frame.)
        let step = if capturing { 1 } else { 4 };
        let nth = (self.marks * 7 % 16) as i32;
        self.marks += 1;
        self.looked += 1;
        let u = Mark {
            inv_view_proj: v.inv_view_proj.to_cols_array_2d(),
            from_world: self.light_from_world().to_cols_array_2d(),
            eye: v.eye.extend(v.pixel[0]).into(),
            forward: v.forward.extend(v.pixel[1]).into(),
            steps: [step, nth % step, nth / 4 % step, 0],
            more: [self.bias, v.wide, v.reach, 0.0],
        };
        queue.write_buffer(&self.mark_uniform, 0, bytemuck::bytes_of(&u));
        let multisampled = v.samples > 1;
        let layout = &self.mark_layout[multisampled as usize];
        let pipeline = self.mark[multisampled as usize].get_or_insert_with(|| {
            let text = include_str!("shaders/pages.wgsl");
            let text = if multisampled {
                text.replace("texture_depth_2d", "texture_depth_multisampled_2d")
            } else {
                text.to_string()
            };
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("shadow squares, asked for"),
                source: wgpu::ShaderSource::Wgsl(text.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow squares, asked for"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("shadow squares, asked for"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("cs_mark"),
                compilation_options: Default::default(),
                cache: crate::kept::store(device).as_ref(),
            })
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow squares, asked for"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.mark_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: self.bits.as_entire_binding() },
            ],
        });
        enc.clear_buffer(&self.bits, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("shadow squares, asked for"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            let each = 8 * step as u32;
            pass.dispatch_workgroups(v.size.0.div_ceil(each), v.size.1.div_ceil(each), 1);
        }
        enc.copy_buffer_to_buffer(&self.bits, 0, &self.back, 0, WORDS as u64 * 4);
        self.copied = true;
    }

    /// After the frame's submit: has the answer sent back.
    pub fn submitted(&mut self) {
        if std::mem::take(&mut self.copied) {
            let state = self.state.clone();
            state.store(COMING, Ordering::Release);
            self.back.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                state.store(if r.is_ok() { HERE } else { IDLE }, Ordering::Release);
            });
        }
    }
}

/// The coarsest level of a model's part that strays less than `error` from it.
fn coarser(model: &GpuModel, part: u16, error: f32) -> u16 {
    let whole = match (part as usize) < model.full_parts {
        true => part as usize,
        false => {
            let has = |p: &crate::resources::GpuPart| p.levels.iter().any(|l| l.0 == part);
            model.parts[..model.full_parts].iter().position(has).unwrap_or(part as usize)
        }
    };
    model.parts[whole].levels.iter().rev().find(|l| l.1 < error).map_or(whole as u16, |l| l.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_square_holds_what_stands_near_its_edge_too() {
        for level in [0, 5, 11] {
            let wide = texel(level) * INNER as f32;
            let (lo, hi) = squares(level, Vec2::new(wide * 2.5, -wide * 0.5), wide * 0.1);
            assert_eq!((lo, hi), (IVec2::new(2, -1), IVec2::new(2, -1)));
            // A texel from the edge between two: both show it.
            let (lo, hi) = squares(level, Vec2::new(wide * 2.0 - texel(level), wide * 0.5), 0.0);
            assert_eq!((lo.x, hi.x), (1, 2));
        }
    }
}
