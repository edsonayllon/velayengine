//! What a picture asked for, a bit to each thing it can ask: written by shaders while a frame is drawn and read back a
//! frame or two later. And how much coarser it has to ask when there is too much of it.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const IDLE: u8 = 0;
const COMING: u8 = 1;
const HERE: u8 = 2;

/// Frames for which a thing is wanted after it was last asked for. (Each look is at another of every 16 pixels, and one
/// frame's answer is often awaited while the next goes by.)
pub(crate) const KEPT: u64 = 48;
/// How often a still picture is looked at: every pixel once, and on until the measure has settled.
const LOOKS: u32 = 30;

pub(crate) struct Asked {
    /// Shaders set the bits of this, which `begin` has cleared.
    pub bits: wgpu::Buffer,
    back: wgpu::Buffer,
    state: Arc<AtomicU8>,
    copied: bool,
    /// Frames that asked, and those since anything changed.
    marks: u64,
    looked: u32,
}

impl Asked {
    pub fn new(device: &wgpu::Device, label: &str, words: usize) -> Asked {
        let size = words as u64 * 4;
        use wgpu::BufferUsages as U;
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        Asked {
            bits: buffer(U::STORAGE | U::COPY_SRC | U::COPY_DST),
            back: buffer(U::MAP_READ | U::COPY_DST),
            state: Arc::new(AtomicU8::new(IDLE)),
            copied: false,
            marks: 0,
            looked: 0,
        }
    }

    /// The answer, if it has come (or once it has, with `wait`): `take` is told the number of every bit set.
    pub fn collect(&mut self, device: &wgpu::Device, wait: bool, mut take: impl FnMut(u32)) -> bool {
        if wait && self.state.load(Ordering::Acquire) == COMING {
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        if self.state.load(Ordering::Acquire) != HERE {
            return false;
        }
        let read = self.back.slice(..).get_mapped_range().map(|bytes| {
            for (k, word) in (0..).zip(bytemuck::cast_slice::<u8, u32>(&bytes)) {
                let mut left = *word;
                while left != 0 {
                    take(k * 32 + left.trailing_zeros());
                    left &= left - 1;
                }
            }
        });
        self.back.unmap();
        self.state.store(IDLE, Ordering::Release);
        read.is_ok()
    }

    /// Readies the bits for a frame: which of every `step` pixels each way it looks at, or `None` while the last answer
    /// is on its way.
    pub fn begin(&mut self, enc: &mut wgpu::CommandEncoder, step: i32) -> Option<[i32; 2]> {
        if self.state.load(Ordering::Acquire) != IDLE {
            return None;
        }
        enc.clear_buffer(&self.bits, 0, None);
        let nth = (self.marks * 7 % 16) as i32;
        self.marks += 1;
        self.looked += 1;
        self.copied = true;
        Some([nth % step, nth / 4 % step])
    }

    /// After what asks: the bits are sent back.
    pub fn end(&self, enc: &mut wgpu::CommandEncoder) {
        if self.copied {
            enc.copy_buffer_to_buffer(&self.bits, 0, &self.back, 0, self.back.size());
        }
    }

    /// After the frame's submit.
    pub fn submitted(&mut self) {
        if std::mem::take(&mut self.copied) {
            let state = self.state.clone();
            state.store(COMING, Ordering::Release);
            self.back.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                state.store(if r.is_ok() { HERE } else { IDLE }, Ordering::Release);
            });
        }
    }

    /// Whether a picture that stays the same has been looked at everywhere; else it has to be drawn again for it.
    /// Called once a frame, with whether it is the last one's again.
    pub fn settle(&mut self, same: bool) -> bool {
        if !same {
            self.looked = 0;
        }
        self.looked > LOOKS
    }
}

/// How many levels coarser than its pixels a picture asks, for all that it asks to fit.
#[derive(Default)]
pub(crate) struct Measure {
    pub bias: f32,
    /// From which frame it may change again: what it did before is known then.
    until: u64,
}

impl Measure {
    pub fn rests(&self, now: u64) -> bool {
        now >= self.until
    }

    /// There is too little room. Whether it asks for less from now on: what is as fine as before is then wanted no more.
    pub fn short(&mut self, now: u64) -> bool {
        let more = self.rests(now) && self.bias < 4.0;
        if more {
            self.bias += 0.5;
            self.until = now + KEPT;
        }
        more
    }

    /// There is room, `used` of `all` being taken.
    pub fn roomy(&mut self, now: u64, used: usize, all: usize) {
        // (Half a level finer takes twice as many, which leaves room: this never goes back and forth.)
        if self.bias > 0.0 && self.rests(now) && used * 4 < all {
            self.bias = (self.bias - 0.5).max(0.0);
            self.until = now + KEPT;
        }
    }
}
