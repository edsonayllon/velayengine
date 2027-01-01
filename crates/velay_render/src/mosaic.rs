//! Pictures too large to hold, drawn as finely as the screen shows them (`mosaic_file.rs` says how they lie on the
//! disk).
//!
//! The shader works out which level of the picture a pixel reads and which square of it, looks that up in the book (a
//! texel to every square of every such picture) and reads the square among those held (`mosaic_read` in scene.wgsl). One
//! that isn't held it asks for, by a bit of its own, and takes the next coarser; past the coarsest there is the
//! overview, an ordinary picture, which everything else that reads the material has too. What was asked for is read from
//! the disk away from the frame, and takes the place of what went longest unseen.

use crate::asked::{Asked, KEPT, Measure};
use crate::mosaic_file::{self as file, INNER, LARGEST, Mosaic, WIDE};
use image::RgbaImage;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// The book's width and height: room for a dozen pictures of 32768 texels each way. (`MOSAIC_BOOK` in scene.wgsl.)
const BOOK: u32 = 1024;
/// A layer of squares held, and how many of them it has each way.
const LAYER: u32 = 2048;
const ACROSS: u32 = LAYER / WIDE;
const LAYERS: u32 = 4;
const SLOTS: usize = (ACROSS * ACROSS * LAYERS) as usize;
/// Squares on their way at once, and the most a frame of a running game sends to the GPU.
const AT_ONCE: usize = 48;
const A_FRAME: usize = 24;
/// Frames before one that couldn't be read is tried again.
const REST: u64 = 600;
/// Levels there can be.
const LEVELS: usize = (LARGEST / file::OVERVIEW).ilog2() as usize;

/// Such a picture, as a material's texture.
#[derive(Clone, Debug)]
pub(crate) struct Whole {
    pub path: PathBuf,
    pub mosaic: Mosaic,
    /// Told apart from any other, before or after.
    pub made: u64,
}

/// A square: of which picture (`Whole::made`), at which level, and where.
type Key = (u64, u32, [u32; 2]);

struct Picture {
    whole: Whole,
    /// Where each of its levels begins in the book.
    bases: [u32; LEVELS],
    /// The frame that last drew it, and where its matrix is among that frame's.
    used: u64,
    at: u32,
}

impl Picture {
    fn entry(&self, level: u32, [x, y]: [u32; 2]) -> u32 {
        self.bases[level as usize] + x + y * file::squares(self.whole.mosaic.size, level)[0]
    }
}

struct Held {
    entry: u32,
    seen: u64,
}

struct Done {
    key: Key,
    img: anyhow::Result<RgbaImage>,
}

/// Of which picture, at which level and where, and its bytes.
type Chunk = (u64, u32, [u32; 2], Arc<Vec<u8>>);

/// Chunks read a moment ago: their other squares are wanted next.
#[derive(Default)]
struct Shelf(Mutex<VecDeque<Chunk>>);

impl Shelf {
    fn square(&self, path: &std::path::Path, (made, level, at): Key) -> anyhow::Result<RgbaImage> {
        let chunk = file::chunk_of(at);
        let all = || self.0.lock().unwrap_or_else(|e| e.into_inner());
        let known = all().iter().find(|c| (c.0, c.1, c.2) == (made, level, chunk)).map(|c| c.3.clone());
        let bytes = match known {
            Some(bytes) => bytes,
            None => {
                let bytes = Arc::new(file::read_chunk(path, level, chunk)?);
                let mut all = all();
                all.push_front((made, level, chunk, bytes.clone()));
                all.truncate(32);
                bytes
            }
        };
        file::square_in(&bytes, at)
    }
}

/// The threads that read, which end with their owner.
#[cfg(not(target_arch = "wasm32"))]
struct Readers {
    jobs: std::sync::mpsc::Sender<(Key, PathBuf)>,
    done: std::sync::mpsc::Receiver<Done>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Readers {
    fn start(shelf: &Arc<Shelf>) -> Readers {
        let (jobs, asked) = std::sync::mpsc::channel::<(Key, PathBuf)>();
        let (tell, done) = std::sync::mpsc::channel();
        let asked = Arc::new(Mutex::new(asked));
        for _ in 0..3 {
            let (asked, tell, shelf) = (asked.clone(), tell.clone(), shelf.clone());
            let run = move || {
                loop {
                    let job = asked.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok((key, path)) = job else { return };
                    if tell.send(Done { key, img: shelf.square(&path, key) }).is_err() {
                        return;
                    }
                }
            };
            if let Err(e) = std::thread::Builder::new().name("velay mosaic".into()).spawn(run) {
                log::warn!("large pictures are read more slowly: {e}");
            }
        }
        Readers { jobs, done }
    }
}

pub(crate) struct Mosaics {
    frame: u64,
    pictures: Vec<Picture>,
    /// Texels of the book taken, and whether a picture found no room.
    taken: u32,
    full: bool,
    slots: Vec<Option<Held>>,
    by: FxHashMap<u32, u16>,
    wanted: Vec<u32>,
    answered: bool,
    measure: Measure,
    asks: Asked,
    /// On their way, and those that failed with when to try again.
    coming: FxHashSet<Key>,
    failed: FxHashMap<Key, u64>,
    shelf: Arc<Shelf>,
    #[cfg(not(target_arch = "wasm32"))]
    readers: Option<Readers>,
    arrived: VecDeque<Done>,
    waiting: u32,
    /// Changes with what is held.
    pub epoch: u64,
    book: wgpu::Texture,
    tiles: wgpu::Texture,
    views: [wgpu::TextureView; 2],
}

/// The textures: the book, and the squares held.
fn textures(device: &wgpu::Device, book: u32, layer: u32, layers: u32) -> [wgpu::Texture; 2] {
    let make = |size, layers, format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mosaic"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    [make(book, 1, wgpu::TextureFormat::R32Uint), make(layer, layers, wgpu::TextureFormat::Rgba8UnormSrgb)]
}

fn views(textures: &[wgpu::Texture; 2]) -> [wgpu::TextureView; 2] {
    let tiles =
        wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() };
    [textures[0].create_view(&Default::default()), textures[1].create_view(&tiles)]
}

/// What the scene's shader is given while no world has such a picture.
pub(crate) struct NoMosaics {
    views: [wgpu::TextureView; 2],
    bits: wgpu::Buffer,
}

impl NoMosaics {
    pub fn new(device: &wgpu::Device) -> NoMosaics {
        NoMosaics { views: views(&textures(device, 1, 1, 1)), bits: Asked::new(device, "no mosaic", 1).bits }
    }

    pub fn bound(&self) -> ([&wgpu::TextureView; 2], &wgpu::Buffer) {
        (self.views.each_ref(), &self.bits)
    }
}

impl Mosaics {
    pub fn new(device: &wgpu::Device) -> Mosaics {
        let made = textures(device, BOOK, LAYER, LAYERS);
        let views = views(&made);
        let [book, tiles] = made;
        Mosaics {
            frame: 0,
            pictures: Vec::new(),
            taken: 0,
            full: false,
            slots: std::iter::repeat_with(|| None).take(SLOTS).collect(),
            by: FxHashMap::default(),
            wanted: Vec::new(),
            answered: false,
            measure: Measure::default(),
            asks: Asked::new(device, "mosaic", (BOOK * BOOK / 32) as usize),
            coming: FxHashSet::default(),
            failed: FxHashMap::default(),
            shelf: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            readers: None,
            arrived: VecDeque::new(),
            waiting: 0,
            epoch: 0,
            book,
            tiles,
            views,
        }
    }

    pub fn bound(&self) -> ([&wgpu::TextureView; 2], &wgpu::Buffer) {
        (self.views.each_ref(), &self.asks.bits)
    }

    /// Whether this frame draws any.
    pub fn drawn(&self) -> bool {
        self.pictures.iter().any(|p| p.used == self.frame)
    }

    /// Squares wanted that aren't in yet.
    pub fn waiting(&self) -> u32 {
        self.waiting
    }

    /// Squares held.
    pub fn held(&self) -> u32 {
        self.by.len() as u32
    }

    pub fn begin(&mut self, queue: &wgpu::Queue) {
        self.frame += 1;
        if std::mem::take(&mut self.full) {
            // Those that nobody draws any more make room, and the rest finds a new place.
            self.pictures.clear();
            self.taken = 0;
            self.slots.iter_mut().for_each(|s| *s = None);
            self.by.clear();
            self.wanted.clear();
            self.epoch += 1;
            let none = vec![0u8; (BOOK * BOOK * 4) as usize];
            self.write(queue, &self.book, [0, 0, 0], [BOOK, BOOK], &none);
        }
    }

    /// A picture that this frame draws: where the matrix is that tells the shader of it, in `joints`. 0 if there is no
    /// room for it, and its overview serves.
    pub fn place(&mut self, whole: &Whole, joints: &mut Vec<[f32; 16]>) -> u32 {
        let known = self.pictures.iter().position(|p| p.whole.made == whole.made);
        let k = known.unwrap_or_else(|| {
            let mut bases = [0; LEVELS];
            let mut next = self.taken;
            for l in 0..whole.mosaic.levels {
                bases[l as usize] = next;
                let [w, h] = file::squares(whole.mosaic.size, l);
                next = next.saturating_add(w * h);
            }
            if next > BOOK * BOOK {
                // (Unless those drawn take it all.)
                let drawn = self.pictures.iter().filter(|p| p.used + 1 >= self.frame);
                let squares =
                    |m: &Mosaic| -> u32 { (0..m.levels).map(|l| file::squares(m.size, l)).map(|[w, h]| w * h).sum() };
                self.full =
                    drawn.map(|p| squares(&p.whole.mosaic)).sum::<u32>() + squares(&whole.mosaic) <= BOOK * BOOK;
                return usize::MAX;
            }
            self.taken = next;
            self.pictures.push(Picture { whole: whole.clone(), bases, used: 0, at: 0 });
            self.pictures.len() - 1
        });
        let Some(p) = self.pictures.get_mut(k) else { return 0 };
        if p.used != self.frame {
            if joints.is_empty() {
                joints.push([0.0; 16]);
            }
            (p.used, p.at) = (self.frame, joints.len() as u32);
            let [w, h] = whole.mosaic.size.map(|s| s as f32);
            let mut m = [0.0; 16];
            m[..3].copy_from_slice(&[w, h, whole.mosaic.levels as f32]);
            m[4..4 + LEVELS].copy_from_slice(&p.bases.map(|b| b as f32));
            joints.push(m);
        }
        p.at
    }

    fn key_of(&self, entry: u32) -> Option<(Key, &Picture)> {
        let p = self.pictures.iter().rev().find(|p| p.bases[0] <= entry)?;
        let level = (0..p.whole.mosaic.levels).rev().find(|l| p.bases[*l as usize] <= entry)?;
        let [w, h] = file::squares(p.whole.mosaic.size, level);
        let k = entry - p.bases[level as usize];
        (k < w * h).then_some(((p.whole.made, level, [k % w, k / w]), p))
    }

    fn write(
        &self,
        queue: &wgpu::Queue,
        to: &wgpu::Texture,
        [x, y, z]: [u32; 3],
        [width, height]: [u32; 2],
        bytes: &[u8],
    ) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { origin: wgpu::Origin3d { x, y, z }, ..to.as_image_copy() },
            bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: None },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
    }

    fn note(&self, queue: &wgpu::Queue, entry: u32, word: u32) {
        self.write(queue, &self.book, [entry % BOOK, entry / BOOK, 0], [1, 1], &word.to_le_bytes());
    }

    /// Lets in what has come and sends for what the last frames asked; with `capturing`, all of it now.
    pub fn bring(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, capturing: bool) {
        let mut asked = Vec::new();
        if self.asks.collect(device, capturing, |k| asked.push(k)) {
            self.wanted = asked;
            self.answered = true;
        }
        let now = self.frame;
        let mut missing: Vec<(std::cmp::Reverse<u32>, u32, Key)> = Vec::new();
        for k in 0..self.wanted.len() {
            let entry = self.wanted[k];
            match self.by.get(&entry) {
                Some(slot) => self.slots[*slot as usize].as_mut().expect("a square held").seen = now,
                None => {
                    if let Some((key, _)) = self.key_of(entry)
                        && self.failed.get(&key).is_none_or(|until| *until <= now)
                    {
                        missing.push((std::cmp::Reverse(key.1), entry, key));
                    }
                }
            }
        }
        // (The coarsest first: they stand in for the others.)
        missing.sort_unstable();
        if capturing {
            self.read_all(&missing);
        } else {
            self.send_for(&missing);
        }
        // Into the places of those longest unseen.
        let lately = if capturing { now } else { now.saturating_sub(KEPT) };
        let in_use = |s: &Option<Held>| s.as_ref().is_some_and(|s| s.seen >= lately);
        let mut free: Vec<(u64, u16)> = (self.slots.iter().zip(0..))
            .filter(|(s, _)| !in_use(s))
            .map(|(s, k)| (s.as_ref().map_or(0, |s| s.seen), k))
            .collect();
        free.sort_unstable_by(|a, b| b.cmp(a));
        let answered = std::mem::take(&mut self.answered) && !capturing;
        if missing.len() > free.len() && answered {
            if self.measure.short(now) {
                self.slots.iter_mut().flatten().filter(|s| s.seen < now).for_each(|s| s.seen = 0);
            }
        } else if missing.is_empty() && answered {
            self.measure.roomy(now, SLOTS - free.len(), SLOTS);
        }
        let most = if capturing { usize::MAX } else { A_FRAME };
        for _ in 0..most {
            let Some(done) = self.arrived.pop_front() else { break };
            self.coming.remove(&done.key);
            let (made, level, at) = done.key;
            let Some(entry) = self.pictures.iter().find(|p| p.whole.made == made).map(|p| p.entry(level, at)) else {
                continue;
            };
            let img = match done.img {
                Ok(img) => img,
                Err(e) => {
                    if self.failed.insert(done.key, now + REST).is_none() {
                        log::warn!("part of a large picture is missing: {e:#}");
                    }
                    continue;
                }
            };
            if self.by.contains_key(&entry) {
                continue;
            }
            let Some((_, slot)) = free.pop() else { break };
            if let Some(old) = self.slots[slot as usize].take() {
                self.by.remove(&old.entry);
                self.note(queue, old.entry, 0);
            }
            let k = slot as u32;
            let corner = [k % ACROSS * WIDE, k / ACROSS % ACROSS * WIDE, k / (ACROSS * ACROSS)];
            self.write(queue, &self.tiles, corner, [WIDE, WIDE], &img);
            self.note(queue, entry, k + 1);
            self.slots[slot as usize] = Some(Held { entry, seen: now });
            self.by.insert(entry, slot);
            self.epoch += 1;
        }
        self.waiting = missing.iter().filter(|(_, entry, _)| !self.by.contains_key(entry)).count() as u32;
    }

    fn path_of(&self, made: u64) -> Option<PathBuf> {
        self.pictures.iter().find(|p| p.whole.made == made).map(|p| p.whole.path.clone())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn send_for(&mut self, missing: &[(std::cmp::Reverse<u32>, u32, Key)]) {
        if missing.is_empty() && self.coming.is_empty() {
            return;
        }
        let readers = self.readers.take().unwrap_or_else(|| Readers::start(&self.shelf));
        self.arrived.extend(readers.done.try_iter());
        for (_, _, key) in missing {
            if self.coming.len() >= AT_ONCE {
                break;
            }
            if !self.coming.contains(key)
                && let Some(path) = self.path_of(key.0)
                && readers.jobs.send((*key, path)).is_ok()
            {
                self.coming.insert(*key);
            }
        }
        self.readers = Some(readers);
    }

    /// (A page has no threads here: a few a frame.)
    #[cfg(target_arch = "wasm32")]
    fn send_for(&mut self, missing: &[(std::cmp::Reverse<u32>, u32, Key)]) {
        let still_coming = |e: &anyhow::Error| {
            e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::WouldBlock)
        };
        for (_, _, key) in missing.iter().take(AT_ONCE) {
            if self.arrived.len() >= 4 {
                break;
            }
            let Some(path) = self.path_of(key.0) else { continue };
            let img = self.shelf.square(&path, *key);
            if !img.as_ref().is_err_and(still_coming) {
                self.arrived.push_back(Done { key: *key, img });
            }
        }
    }

    fn read_all(&mut self, missing: &[(std::cmp::Reverse<u32>, u32, Key)]) {
        let jobs: Vec<(Key, PathBuf)> =
            missing.iter().take(SLOTS).filter_map(|(_, _, key)| Some((*key, self.path_of(key.0)?))).collect();
        let one = |(key, path): &(Key, PathBuf)| Done { key: *key, img: self.shelf.square(path, *key) };
        let hands = std::thread::available_parallelism().map_or(1, |n| n.get());
        let done: Vec<Done> = if cfg!(target_arch = "wasm32") || jobs.len() < 2 || hands < 2 {
            jobs.iter().map(one).collect()
        } else {
            std::thread::scope(|s| {
                let each = jobs.len().div_ceil(hands);
                let all: Vec<_> =
                    jobs.chunks(each).map(|some| s.spawn(move || some.iter().map(one).collect::<Vec<_>>())).collect();
                all.into_iter().flat_map(|t| t.join().expect("a reader")).collect()
            })
        };
        self.arrived.extend(done);
    }

    /// A capture's own picture is as fine as it needs, whatever was seen before it.
    pub fn restart(&mut self) {
        self.measure = Measure::default();
        self.wanted.clear();
    }

    /// Between the pictures that a capture draws: whether the last asked for more than there is room for, and has to be
    /// drawn once more, coarser.
    pub fn short(&mut self, device: &wgpu::Device) -> bool {
        let mut asked = Vec::new();
        if self.asks.collect(device, true, |k| asked.push(k)) {
            self.wanted = asked;
        }
        let over = self.wanted.len() as f32 / SLOTS as f32;
        if over <= 1.0 || self.measure.bias >= 4.0 {
            return false;
        }
        self.measure.bias += over.log2() * 0.5 + 0.1;
        true
    }

    /// For the frame's uniform: which pixels ask, and how much coarser than they are.
    pub fn look(&mut self, enc: &mut wgpu::CommandEncoder, capturing: bool) -> [f32; 4] {
        let step = if capturing { 1 } else { 4 };
        match self.asks.begin(enc, step) {
            Some([x, y]) => [step as f32, x as f32, y as f32, self.measure.bias],
            None => [0.0, 0.0, 0.0, self.measure.bias],
        }
    }

    pub fn settle(&mut self, same: bool) -> bool {
        self.asks.settle(same) && self.measure.rests(self.frame) && self.waiting == 0
    }

    pub fn end(&self, enc: &mut wgpu::CommandEncoder) {
        self.asks.end(enc);
    }

    pub fn submitted(&mut self) {
        self.asks.submitted();
    }
}

const _: () = assert!(INNER == 128 && WIDE == 136 && ACROSS == 15 && LEVELS <= 12);
