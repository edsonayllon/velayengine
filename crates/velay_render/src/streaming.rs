//! Pictures of materials held no finer than they are seen (`Environment::texture_memory_mb`).
//!
//! Each frame asks, for every picture on something in the world, for the level its nearest pixel would
//! read. A picture's finer levels are read from its file again when they are asked for, away from the
//! frame, and let go of when the memory given is needed for others. A picture keeps its id throughout, so
//! nothing that draws with it knows.

use std::path::PathBuf;
use std::time::Duration;

use image::RgbaImage;
use web_time::Instant;

use crate::assets::{self, ImageRecipe};

/// The longest side of what is always held of a picture.
const TAIL: u32 = 64;
/// Pixels are taken to be this much smaller than they are, for what the arithmetic of a surface's
/// slant leaves out.
const CARE: f32 = 1.15;
/// Pictures being read at once: more would only make the most wanted wait behind the others.
const AT_ONCE: usize = 4;
/// Bytes sent to the GPU a frame while a game runs: about a millisecond on a phone.
const A_FRAME: u64 = 6 << 20;

/// Where a picture's pixels can be read again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// A picture's own file.
    File(PathBuf),
    /// One inside a model's.
    Model(PathBuf, ImageRecipe),
}

impl Source {
    fn read(&self) -> anyhow::Result<RgbaImage> {
        match self {
            Source::File(path) => assets::load_image(path),
            Source::Model(path, recipe) => assets::load_gltf_image(path, *recipe),
        }
    }
}

/// What is known of a picture that can be held in part.
pub(crate) struct Streamed {
    pub source: Source,
    pub linear: bool,
    /// All its levels, and the finest held (0: all of it).
    pub levels: u32,
    pub top: u32,
    /// The finest level any use of it reads this frame, and whether one of those is in view.
    want: u32,
    seen: bool,
    /// The last frame that asked for it.
    asked: u64,
    /// The screen's UI or a sprite shows it too, whose pixels aren't followed: held whole.
    pub whole: bool,
    /// Told apart from what else had, or will have, the same id.
    pub made: u64,
    /// It couldn't be read again: when to try next, and how long that was from the last time.
    rest: Option<(Instant, Duration)>,
}

impl Streamed {
    pub fn new(source: Source, linear: bool, levels: u32, top: u32, made: u64) -> Streamed {
        Streamed { source, linear, levels, top, want: levels, seen: false, asked: 0, whole: false, made, rest: None }
    }

    /// It couldn't be read: not tried again for a while, longer each time.
    pub fn rest(&mut self) {
        let long = self.rest.map_or(Duration::from_secs(1), |(_, long)| (long * 2).min(Duration::from_secs(60)));
        self.rest = Some((Instant::now() + long, long));
    }

    /// Whether it isn't tried now.
    pub fn resting(&self) -> bool {
        self.rest.is_some_and(|(until, _)| Instant::now() < until)
    }
}

/// The level a picture of `size` always holds.
pub(crate) fn tail(size: (u32, u32)) -> u32 {
    let mut level = 0;
    while (size.0.max(size.1) >> level) > TAIL {
        level += 1;
    }
    level
}

/// How many levels a picture has.
pub(crate) fn levels_of(size: (u32, u32)) -> u32 {
    32 - size.0.max(size.1).max(1).leading_zeros()
}

/// The size of one of its levels.
pub(crate) fn level_size(size: (u32, u32), level: u32) -> (u32, u32) {
    ((size.0 >> level).max(1), (size.1 >> level).max(1))
}

/// What it takes from level `top` down.
pub(crate) fn bytes(size: (u32, u32), top: u32) -> u64 {
    (top..levels_of(size)).map(|l| level_size(size, l)).map(|(w, h)| w as u64 * h as u64 * 4).sum()
}

/// The finest level read of a picture of `size` that spans `metres` where a metre is `pixels`.
pub(crate) fn level_read(size: (u32, u32), metres: f32, pixels: f32) -> u32 {
    let texels = size.0.min(size.1) as f32 / (metres * pixels * CARE).max(1e-6);
    if texels.is_finite() && texels > 1.0 { (texels.log2() as u32).min(levels_of(size) - 1) } else { 0 }
}

/// The levels of `img` from `from` up to `to`, finest first.
pub(crate) fn halved(img: RgbaImage, linear: bool, from: u32, to: u32) -> Vec<RgbaImage> {
    let mut out = Vec::new();
    let mut level = img;
    for l in 0..to {
        let next = (l + 1 < to).then(|| crate::resources::halve(&level, linear));
        if l >= from {
            out.push(level);
        }
        match next {
            Some(n) => level = n,
            None => break,
        }
    }
    out
}

/// A picture to be read: levels `from..to` of it.
struct Job {
    id: u32,
    made: u64,
    source: Source,
    linear: bool,
    size: (u32, u32),
    from: u32,
    to: u32,
}

impl Job {
    fn run(&self) -> Read {
        let levels = self.source.read().and_then(|img| {
            anyhow::ensure!(img.dimensions() == self.size, "the picture changed size");
            Ok(halved(img, self.linear, self.from, self.to))
        });
        Read { id: self.id, made: self.made, from: self.from, to: self.to, levels }
    }
}

/// A job done.
pub(crate) struct Read {
    pub id: u32,
    pub made: u64,
    pub from: u32,
    pub to: u32,
    pub levels: anyhow::Result<Vec<RgbaImage>>,
}

/// The thread that reads, which ends with its owner.
#[cfg(not(target_arch = "wasm32"))]
struct Reader {
    jobs: std::sync::mpsc::Sender<Job>,
    done: std::sync::mpsc::Receiver<Read>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Reader {
    fn start() -> Option<Reader> {
        let (jobs, asked) = std::sync::mpsc::channel::<Job>();
        let (tell, done) = std::sync::mpsc::channel();
        let run = move || {
            while let Ok(job) = asked.recv() {
                if tell.send(job.run()).is_err() {
                    break;
                }
            }
        };
        std::thread::Builder::new().name("velay pictures".into()).spawn(run).ok()?;
        Some(Reader { jobs, done })
    }
}

/// Levels on their way to the GPU, a few rows a frame.
struct Arriving {
    read: Read,
    texture: wgpu::Texture,
    levels: Vec<RgbaImage>,
    /// The next row to send, of the first of `levels` not sent yet.
    row: u32,
}

/// Decides what is held, and brings it.
#[derive(Default)]
pub(crate) struct Streaming {
    /// Bytes given (`None`: every picture whole).
    pub budget: Option<u64>,
    /// Pictures are read away from the frame, which goes on with what there is.
    pub in_background: bool,
    frame: u64,
    #[cfg(not(target_arch = "wasm32"))]
    reader: Option<Reader>,
    /// Ids being read, with which picture each was then.
    reading: rustc_hash::FxHashMap<u32, u64>,
    arrived: std::collections::VecDeque<Read>,
    arriving: Option<Arriving>,
    /// The levels of pictures just read whole, for what their first frame asks for.
    pub fresh: rustc_hash::FxHashMap<u32, Vec<RgbaImage>>,
    /// Finer levels wanted that aren't in yet.
    pub waiting: u32,
    /// Bytes held of pictures that can be held in part.
    pub held: u64,
}

/// What the levels of one picture are worked out from.
struct Asked {
    id: u32,
    size: (u32, u32),
    /// What it gets.
    level: u32,
    tail: u32,
    seen: bool,
}

/// Coarsens what is asked for until it all fits in `budget`: things out of view first, and the picture
/// that takes most first.
fn fit(asked: &mut [Asked], budget: u64) {
    let mut total: u64 = asked.iter().map(|a| bytes(a.size, a.level)).sum();
    for seen in [false, true] {
        if total <= budget {
            return;
        }
        let key = |a: &Asked, i: usize| (bytes(a.size, a.level), std::cmp::Reverse(i));
        let mut heap: std::collections::BinaryHeap<_> = asked
            .iter()
            .enumerate()
            .filter(|(_, a)| a.seen == seen && a.level < a.tail)
            .map(|(i, a)| key(a, i))
            .collect();
        while total > budget
            && let Some((was, std::cmp::Reverse(i))) = heap.pop()
        {
            asked[i].level += 1;
            total -= was - bytes(asked[i].size, asked[i].level);
            if asked[i].level < asked[i].tail {
                heap.push(key(&asked[i], i));
            }
        }
    }
}

/// Told a picture's id, its size and what is held of it.
pub(crate) type Look<'a> = dyn FnMut(u32, (u32, u32), &mut Streamed) + 'a;

/// What `settle` needs of a picture's texture, which `Resources` holds.
pub(crate) trait Shelf {
    /// Every picture that can be held in part, by id, in order.
    fn each(&mut self, f: &mut Look<'_>);
    fn one(&mut self, id: u32) -> Option<((u32, u32), &mut Streamed)>;
    /// An empty texture for levels `top` and down.
    fn make(&self, size: (u32, u32), top: u32, linear: bool) -> wgpu::Texture;
    fn write(&self, to: &wgpu::Texture, mip: u32, img: &RgbaImage, rows: std::ops::Range<u32>);
    /// Gives `id` that texture, first copying into it the levels it has that this one lacks.
    fn swap(&mut self, id: u32, top: u32, texture: wgpu::Texture);
    fn failed(&mut self, id: u32, why: anyhow::Error);
}

impl Streaming {
    pub fn on(&self) -> bool {
        self.budget.is_some()
    }

    /// Begins a frame's asking.
    pub fn begin(&mut self, budget: Option<u64>) {
        self.frame += 1;
        self.budget = budget;
    }

    /// A use of the picture that reads it from `level` on.
    pub fn ask(&self, s: &mut Streamed, level: u32, seen: bool) {
        if s.asked != self.frame {
            s.asked = self.frame;
            (s.want, s.seen) = (level, seen);
        } else {
            s.want = s.want.min(level);
            s.seen |= seen;
        }
    }

    /// Brings and lets go of levels for what the frame asked; all of them `now`, or as they come.
    pub fn settle(&mut self, shelf: &mut dyn Shelf, now: bool) {
        let now = now || !self.in_background;
        if self.arriving.is_some() && (now || !self.fresh.is_empty()) {
            // What is about to be read follows on from what is held once this is in.
            self.go_on(shelf, u64::MAX);
        }
        let mut asked = Vec::new();
        let mut spare = Vec::new();
        self.held = 0;
        let (frame, budget) = (self.frame, self.budget);
        shelf.each(&mut |id, size, s| {
            // (The screen's own is none of this, once it is whole.)
            if s.whole && s.top == 0 {
                return;
            }
            self.held += bytes(size, s.top);
            let resting = s.resting();
            let tail = tail(size);
            let used = s.asked == frame;
            let level = match budget {
                None => 0,
                Some(_) if s.whole => 0,
                Some(_) if used => s.want.min(tail),
                Some(_) => tail,
            };
            // (Whole or out of reach: it takes what it takes.)
            let tail = if s.whole || resting { 0 } else { tail };
            let level = if resting { s.top } else { level };
            asked.push(Asked { id, size, level, tail, seen: used && s.seen });
            spare.push((s.asked, s.top));
        });
        let budget = budget.unwrap_or(u64::MAX);
        fit(&mut asked, budget);

        // What comes next: what is in view, and furthest from what it should be, first.
        let mut lacking: Vec<usize> = (0..asked.len()).filter(|&i| asked[i].level < spare[i].1).collect();
        lacking.sort_by_key(|&i| (!asked[i].seen, std::cmp::Reverse(spare[i].1 - asked[i].level), asked[i].id));
        self.waiting = lacking.len() as u32;
        // Room for it all, of what is held beyond what it need be: the longest unasked for first.
        let coming: u64 = lacking.iter().map(|&i| bytes(asked[i].size, asked[i].level)).sum::<u64>()
            - lacking.iter().map(|&i| bytes(asked[i].size, spare[i].1)).sum::<u64>();
        let mut over = (self.held + coming).saturating_sub(budget);
        if over > 0 {
            let mut idle: Vec<usize> = (0..asked.len()).filter(|&i| asked[i].level > spare[i].1).collect();
            idle.sort_by_key(|&i| (spare[i].0, asked[i].id));
            for i in idle {
                if over == 0 {
                    break;
                }
                let a = &asked[i];
                let (was, now) = (bytes(a.size, spare[i].1), bytes(a.size, a.level));
                let Some((_, s)) = shelf.one(a.id) else { continue };
                let linear = s.linear;
                let texture = shelf.make(a.size, a.level, linear);
                shelf.swap(a.id, a.level, texture);
                self.held -= was - now;
                over = over.saturating_sub(was - now);
            }
        }

        let jobs = lacking.iter().filter_map(|&i| {
            let a = &asked[i];
            let (_, s) = shelf.one(a.id)?;
            let job = Job {
                id: a.id,
                made: s.made,
                source: s.source.clone(),
                linear: s.linear,
                size: a.size,
                from: a.level,
                to: s.top,
            };
            Some(job)
        });
        let jobs: Vec<Job> = jobs.collect();
        for job in jobs {
            if let Some(mut all) = self.fresh.remove(&job.id) {
                all.truncate(job.to as usize);
                let levels = Ok(all.split_off(job.from.min(job.to) as usize));
                let read = Read { id: job.id, made: job.made, from: job.from, to: job.to, levels };
                self.take(shelf, read, u64::MAX);
                self.waiting -= 1;
            } else if now {
                self.take(shelf, job.run(), u64::MAX);
                self.waiting -= 1;
            } else {
                self.send(job);
            }
        }
        self.fresh.clear();
        if !now {
            self.receive(shelf);
        }
        self.held = 0;
        shelf.each(&mut |_, size, s| {
            self.held += if s.whole { 0 } else { bytes(size, s.top) };
        });
    }

    /// Brings a picture whole, now.
    pub fn fetch(&mut self, shelf: &mut dyn Shelf, id: u32) {
        self.go_on(shelf, u64::MAX);
        let Some((size, s)) = shelf.one(id) else { return };
        let (made, linear, to) = (s.made, s.linear, s.top);
        let read = match self.fresh.remove(&id) {
            Some(mut all) => {
                all.truncate(to as usize);
                Read { id, made, from: 0, to, levels: Ok(all) }
            }
            None => Job { id, made, source: s.source.clone(), linear, size, from: 0, to }.run(),
        };
        self.take(shelf, read, u64::MAX);
    }

    /// Has a picture read away from the frame.
    fn send(&mut self, job: Job) {
        if self.reading.get(&job.id).is_some_and(|made| *made == job.made) || self.reading.len() >= AT_ONCE {
            return;
        }
        self.reading.insert(job.id, job.made);
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.reader.is_none() {
                self.reader = Reader::start();
            }
            let lost = match &self.reader {
                Some(r) => r.jobs.send(job).err().map(|e| e.0),
                None => Some(job),
            };
            // (No thread to be had: here, then.)
            if let Some(job) = lost {
                self.arrived.push_back(job.run());
            }
        }
        // A page has one thread: a picture a frame.
        #[cfg(target_arch = "wasm32")]
        if self.arrived.is_empty() {
            self.arrived.push_back(job.run());
        } else {
            self.reading.remove(&job.id);
        }
    }

    /// Sends a frame's worth of what has been read to the GPU.
    fn receive(&mut self, shelf: &mut dyn Shelf) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(r) = &self.reader {
            self.arrived.extend(r.done.try_iter());
        }
        let mut left = A_FRAME;
        while left > 0 {
            if self.arriving.is_none() {
                let Some(read) = self.arrived.pop_front() else { return };
                left = self.take(shelf, read, left);
            } else {
                left = self.go_on(shelf, left);
            }
        }
    }

    /// Takes in levels that were read, sending `left` bytes at most now. Returns what is left of them.
    fn take(&mut self, shelf: &mut dyn Shelf, mut read: Read, left: u64) -> u64 {
        // Gone, or something else by now, or no longer lacking just these.
        let of = shelf.one(read.id).filter(|(_, s)| s.made == read.made && s.top == read.to);
        let Some((size, linear)) = of.map(|(size, s)| (size, s.linear)) else {
            self.forget(read.id, read.made);
            return left;
        };
        let levels = match std::mem::replace(&mut read.levels, Ok(Vec::new())) {
            Ok(levels) => levels,
            Err(e) => {
                self.forget(read.id, read.made);
                shelf.failed(read.id, e);
                return left;
            }
        };
        let texture = shelf.make(size, read.from, linear);
        self.arriving = Some(Arriving { read, texture, levels, row: 0 });
        self.go_on(shelf, left)
    }

    fn go_on(&mut self, shelf: &mut dyn Shelf, mut left: u64) -> u64 {
        let Some(a) = &mut self.arriving else { return left };
        while let Some(img) = a.levels.first() {
            let (w, h) = img.dimensions();
            let row = w as u64 * 4;
            let rows = (left / row).clamp(1, (h - a.row) as u64) as u32;
            let mip = a.read.to - a.read.from - a.levels.len() as u32;
            shelf.write(&a.texture, mip, img, a.row..a.row + rows);
            left = left.saturating_sub(rows as u64 * row);
            a.row += rows;
            if a.row >= h {
                a.levels.remove(0);
                a.row = 0;
            }
            if left == 0 && !a.levels.is_empty() {
                return 0;
            }
        }
        let a = self.arriving.take().expect("just looked at");
        self.forget(a.read.id, a.read.made);
        if shelf.one(a.read.id).is_some_and(|(_, s)| s.made == a.read.made && s.top == a.read.to) {
            shelf.swap(a.read.id, a.read.from, a.texture);
        }
        left
    }

    fn forget(&mut self, id: u32, made: u64) {
        if self.reading.get(&id).is_some_and(|r| *r == made) {
            self.reading.remove(&id);
        }
    }
}

/// How much of the least-covering part of a mesh's skin is left out of [`span`].
const FEW: f32 = 0.02;

/// How many metres of a mesh, in its own units, its texture coordinates take to go from 0 to 1, where they
/// are stretched the most and along the way they are: without end where they don't move at all, or only
/// one way (a flat colour, or a strip of them, out of a picture whose coarser levels mix it with others).
pub(crate) fn span(positions: &[[f32; 3]], uvs: &[[f32; 2]], indices: &[u32]) -> f32 {
    use glam::{Vec2, Vec3};
    let mut found: Vec<(f32, f32)> = Vec::new();
    let mut all = 0.0;
    for t in indices.as_chunks::<3>().0 {
        let at = t.map(|i| (positions.get(i as usize), uvs.get(i as usize).or(Some(&[0.0; 2]))));
        let [(Some(p0), Some(t0)), (Some(p1), Some(t1)), (Some(p2), Some(t2))] = at else { continue };
        let (a, b) = (Vec3::from(*p1) - Vec3::from(*p0), Vec3::from(*p2) - Vec3::from(*p0));
        let (u, v) = (Vec2::from(*t1) - Vec2::from(*t0), Vec2::from(*t2) - Vec2::from(*t0));
        let len = a.length();
        let (x, y) = (b.dot(a) / len, b.cross(a).length() / len);
        let area = len * y;
        if !(area > 0.0 && area.is_finite()) {
            continue;
        }
        // How the coordinates change with a metre each way in the triangle's plane, and the least of it.
        let du = u / len;
        let dv = (v - du * x) / y;
        let (e, f, g) = (du.length_squared(), du.dot(dv), dv.length_squared());
        let least = 0.5 * (e + g - ((e - g).powi(2) + 4.0 * f * f).sqrt());
        let still = e + g <= 1e-12 || least <= (e + g) * 1e-6;
        found.push((if still { f32::INFINITY } else { 1.0 / least.sqrt() }, area));
        all += area;
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut past = 0.0;
    for (metres, area) in &found {
        past += area;
        if past >= all * FEW {
            return *metres;
        }
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_read_as_fine_as_its_pixels() {
        // A metre of 1024 texels where a metre is 256 pixels: four texels a pixel, two levels down, and
        // one more held for care.
        assert_eq!(level_read((1024, 1024), 1.0, 256.0), 1);
        assert_eq!(level_read((1024, 1024), 1.0, 220.0), 2);
        assert_eq!(level_read((1024, 1024), 1.0, 5000.0), 0);
        assert_eq!(level_read((1024, 1024), 1.0, 0.0), 10);
        assert_eq!(bytes((4, 2), 0), (8 + 2 + 1) * 4);
        assert_eq!((tail((1024, 32)), tail((64, 64))), (4, 0));
    }

    #[test]
    fn stretched_coordinates_span_more() {
        let quad = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 3.0], [0.0, 0.0, 3.0]];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let span = |uvs: &[[f32; 2]]| super::span(&quad, uvs, &[0, 1, 2, 0, 2, 3]);
        assert!((span(&uvs) - 3.0).abs() < 1e-4, "{}", span(&uvs));
        assert!((span(&uvs.map(|t| [t[0] * 4.0, t[1] * 4.0])) - 0.75).abs() < 1e-4);
        assert_eq!(span(&[[0.5, 0.5]; 4]), f32::INFINITY);
        assert_eq!(level_read((256, 1), f32::INFINITY, 3.0), 0);
    }

    #[test]
    fn what_doesnt_fit_is_coarsened_largest_and_unseen_first() {
        let a = |id, side, seen| Asked { id, size: (side, side), level: 0, tail: tail((side, side)), seen };
        let mut all = [a(1, 1024, true), a(2, 512, true), a(3, 1024, false)];
        fit(&mut all, bytes((1024, 1024), 0) + bytes((512, 512), 0) + bytes((1024, 1024), 2));
        assert_eq!(all.each_ref().map(|a| a.level), [0, 0, 2]);
        fit(&mut all, bytes((512, 512), 0) * 2 + bytes((64, 64), 0));
        assert_eq!(all.each_ref().map(|a| a.level), [1, 0, 4]);
        fit(&mut all, 0);
        assert_eq!(all.each_ref().map(|a| a.level), [4, 3, 4]);
    }
}
