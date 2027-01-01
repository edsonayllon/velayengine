//! GPU time per stage, from timestamp queries at the start and end of each render pass.
//!
//! Every pass asks the timer for its timestamp writes under a stage name (`shadow`, `main`,
//! `bloom`, ...). At the end of the frame the queries are resolved into a readback buffer that
//! is mapped once the GPU is done, so a windowed frame never waits: its numbers arrive a frame
//! or two later. A capture waits for its own frame, so its numbers are that frame's.
//!
//! Only pass-boundary timestamps are used (`TIMESTAMP_QUERY`), because that is all Metal on Apple
//! GPUs and WebGPU offer. A device without the feature gets no timer, and every pass runs with no
//! timestamp writes.
//!
//! Tile GPUs (Apple, Adreno on Quest, Mali) overlap neighbouring passes, so stage times can add
//! up to more than the frame. Budget against [`GpuTimes::frame_ms`]; read the stages for where the
//! time goes.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// The most passes timed in one frame. A frame with more runs the rest untimed and says how many.
const MAX_PASSES: usize = 128;
/// Frames whose timestamps can be on their way back at once. A window keeps about two in flight.
const SLOTS: usize = 3;
const BYTES: u64 = (MAX_PASSES * 2) as u64 * wgpu::QUERY_SIZE as u64;

const FREE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

/// The GPU time of one frame.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct GpuTimes {
    /// From the start of the frame's first pass to the end of its last, in milliseconds. In a
    /// stereo frame this spans both eyes. Budget against this.
    pub frame_ms: f32,
    /// The GPU time each stage adds, in the order the frame first ran them. They add up to the
    /// time the GPU was busy (at most `frame_ms`); see [`StageTime::ms`].
    pub stages: Vec<StageTime>,
    /// Passes that ran untimed because the frame had more than 128.
    pub untimed_passes: u32,
}

/// The GPU time one stage adds to the frame, over all its passes (e.g. the four shadow cascades).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct StageTime {
    /// `panels`, `shadow`, `mirror`, `main`, `ssao`, `dof`, `bloom`, `tonemap`, `painterly` or `ui`.
    pub name: &'static str,
    /// Milliseconds: each pass counts from the later of its start and the end of the passes
    /// before it, so time two overlapping passes share counts once, for the earlier one.
    pub ms: f32,
    pub passes: u32,
}

/// One frame's readback buffer and what its queries were.
struct Slot {
    buf: wgpu::Buffer,
    state: Arc<AtomicU8>,
    names: Vec<&'static str>,
    untimed: u32,
    frame: u64,
}

struct Inner {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period_ns: f64,
    /// This frame's passes, by query pair (pass `i` writes queries `2i` and `2i + 1`). A
    /// `RefCell` so passes can take writes while other parts of the renderer are borrowed.
    names: RefCell<Vec<&'static str>>,
    untimed: Cell<u32>,
    slots: Vec<Slot>,
    /// The slot this frame resolved into, mapped once the frame is submitted.
    armed: Option<usize>,
    /// The frame number of the last resolve, or `None` if the last frame couldn't be resolved.
    last_resolved: Option<u64>,
    next_frame: u64,
    latest: Option<(u64, GpuTimes)>,
    /// `latest` arrived since the last [`GpuTimer::take`].
    fresh: bool,
}

/// Times a renderer's passes on the GPU. Off (and free) on devices without timestamp queries.
pub(crate) struct GpuTimer(Option<Inner>);

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> GpuTimer {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return GpuTimer(None);
        }
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu timer"),
            ty: wgpu::QueryType::Timestamp,
            count: (MAX_PASSES * 2) as u32,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu timer resolve"),
            size: BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = (0..SLOTS)
            .map(|_| Slot {
                buf: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpu timer readback"),
                    size: BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(FREE)),
                names: Vec::new(),
                untimed: 0,
                frame: 0,
            })
            .collect();
        GpuTimer(Some(Inner {
            queries,
            resolve,
            period_ns: queue.get_timestamp_period() as f64,
            names: RefCell::new(Vec::with_capacity(MAX_PASSES)),
            untimed: Cell::new(0),
            slots,
            armed: None,
            last_resolved: None,
            next_frame: 0,
            latest: None,
            fresh: false,
        }))
    }

    /// Whether this device can time passes.
    pub fn enabled(&self) -> bool {
        self.0.is_some()
    }

    /// Starts a frame: takes in whatever earlier frames' timestamps have come back, and clears
    /// the pass list.
    pub fn begin_frame(&mut self) {
        let Some(t) = &mut self.0 else { return };
        t.collect();
        t.names.get_mut().clear();
        t.untimed.set(0);
    }

    /// As [`GpuTimer::pass`], for a compute pass.
    pub fn compute_pass(&self, stage: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.pass(stage).map(|w| wgpu::ComputePassTimestampWrites {
            query_set: w.query_set,
            beginning_of_pass_write_index: w.beginning_of_pass_write_index,
            end_of_pass_write_index: w.end_of_pass_write_index,
        })
    }

    /// Timestamp writes for one pass of `stage`, or `None` (timer off, or the frame is full).
    pub fn pass(&self, stage: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let t = self.0.as_ref()?;
        let mut names = t.names.borrow_mut();
        if names.len() >= MAX_PASSES {
            t.untimed.set(t.untimed.get() + 1);
            return None;
        }
        let i = names.len() as u32;
        names.push(stage);
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &t.queries,
            beginning_of_pass_write_index: Some(2 * i),
            end_of_pass_write_index: Some(2 * i + 1),
        })
    }

    /// Ends a frame: records the resolve of its queries into a free readback slot, in the
    /// frame's last encoder. With every slot still in flight the frame goes untimed.
    pub fn resolve(&mut self, enc: &mut wgpu::CommandEncoder) {
        let Some(t) = &mut self.0 else { return };
        t.last_resolved = None;
        let n = t.names.get_mut().len();
        if n == 0 {
            return;
        }
        let Some(i) = t.slots.iter().position(|s| s.state.load(Ordering::Acquire) == FREE) else { return };
        let bytes = (n * 2) as u64 * wgpu::QUERY_SIZE as u64;
        enc.resolve_query_set(&t.queries, 0..(n * 2) as u32, &t.resolve, 0);
        enc.copy_buffer_to_buffer(&t.resolve, 0, &t.slots[i].buf, 0, bytes);
        let frame = t.next_frame;
        t.next_frame += 1;
        let slot = &mut t.slots[i];
        slot.names.clear();
        slot.names.extend_from_slice(t.names.get_mut());
        slot.untimed = t.untimed.get();
        slot.frame = frame;
        t.armed = Some(i);
        t.last_resolved = Some(frame);
    }

    /// After the frame's last submit: asks for the resolved slot to be mapped.
    pub fn submitted(&mut self) {
        let Some(t) = &mut self.0 else { return };
        let Some(i) = t.armed.take() else { return };
        let state = t.slots[i].state.clone();
        state.store(MAPPING, Ordering::Release);
        t.slots[i].buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
        });
    }

    /// Blocks until the last resolved frame's timestamps are back. Afterwards [`GpuTimer::latest`]
    /// is that frame's, or `None` if it wasn't timed.
    pub fn wait(&mut self, device: &wgpu::Device) {
        let Some(t) = &mut self.0 else { return };
        let Some(frame) = t.last_resolved else {
            t.latest = None;
            return;
        };
        if t.slots.iter().any(|s| s.state.load(Ordering::Acquire) == MAPPING) {
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        t.collect();
        if t.latest.as_ref().is_none_or(|(f, _)| *f != frame) {
            t.latest = None;
        }
    }

    /// The most recent frame whose timestamps have come back.
    pub fn latest(&self) -> Option<&GpuTimes> {
        self.0.as_ref()?.latest.as_ref().map(|(_, g)| g)
    }

    /// Puts back what [`GpuTimer::latest`] was, for a picture drawn in parts that is measured by
    /// one of them.
    pub fn restore(&mut self, times: Option<GpuTimes>) {
        if let Some(t) = &mut self.0 {
            t.latest = times.map(|g| (t.next_frame, g));
        }
    }

    /// The most recent frame's times if they arrived since the last call: each frame once.
    pub fn take(&mut self) -> Option<GpuTimes> {
        let t = self.0.as_mut()?;
        if !std::mem::take(&mut t.fresh) {
            return None;
        }
        t.latest.as_ref().map(|(_, g)| g.clone())
    }
}

impl Inner {
    /// Reads every slot whose mapping finished, keeping the newest frame, and frees them.
    fn collect(&mut self) {
        for slot in &mut self.slots {
            match slot.state.load(Ordering::Acquire) {
                READY => {
                    let times = {
                        let data = slot.buf.slice(..).get_mapped_range();
                        data.ok().map(|d| {
                            // Byte-wise: a mapped range has no alignment promise for u64.
                            let ticks: Vec<u64> = d[..slot.names.len() * 16]
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .map(|c| u64::from_le_bytes(*c))
                                .collect();
                            times(&slot.names, &ticks, self.period_ns, slot.untimed)
                        })
                    };
                    slot.buf.unmap();
                    slot.state.store(FREE, Ordering::Release);
                    if let Some(g) = times
                        && self.latest.as_ref().is_none_or(|(f, _)| *f < slot.frame)
                    {
                        self.latest = Some((slot.frame, g));
                        self.fresh = true;
                    }
                }
                FAILED => slot.state.store(FREE, Ordering::Release),
                _ => {}
            }
        }
    }
}

/// One frame's times from its raw ticks (`begin, end` per pass, in the order the passes ran).
///
/// A pass is charged only for the time it adds: from the later of its own start and the end of
/// every pass before it, to its end. Tile GPUs overlap neighbouring passes heavily (on an M1,
/// raw in-pass times summed to three times the frame), so raw durations would double-count;
/// charged this way, the stages add up to the time the GPU was busy, and gaps where it waited
/// (between the eyes of a stereo frame, say) are charged to no one.
///
/// A pass whose end is before its begin (a driver that didn't write it) counts as zero and
/// doesn't stretch the frame.
fn times(names: &[&'static str], ticks: &[u64], period_ns: f64, untimed: u32) -> GpuTimes {
    let ms = |t: u64| (t as f64 * period_ns / 1e6) as f32;
    let mut stages: Vec<StageTime> = Vec::new();
    let (mut first, mut last) = (u64::MAX, 0u64);
    for (i, &name) in names.iter().enumerate() {
        let (b, e) = (ticks[2 * i], ticks[2 * i + 1]);
        let d = if b != 0 && e >= b {
            let from = b.max(last);
            first = first.min(b);
            last = last.max(e);
            e.saturating_sub(from)
        } else {
            0
        };
        match stages.iter_mut().find(|s| s.name == name) {
            Some(s) => {
                s.ms += ms(d);
                s.passes += 1;
            }
            None => stages.push(StageTime { name, ms: ms(d), passes: 1 }),
        }
    }
    GpuTimes { frame_ms: if last > first { ms(last - first) } else { 0.0 }, stages, untimed_passes: untimed }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_add_up_to_the_busy_time_and_the_frame_spans_them() {
        // Two shadow passes, then main; 1 tick = 1 µs.
        let names = ["shadow", "shadow", "main"];
        let ticks = [1_000, 2_000, 2_000, 3_500, 4_000, 10_000];
        let g = times(&names, &ticks, 1_000.0, 0);
        assert_eq!(g.stages.len(), 2);
        assert_eq!((g.stages[0].name, g.stages[0].passes), ("shadow", 2));
        assert!((g.stages[0].ms - 2.5).abs() < 1e-6, "{g:?}");
        // The idle gap 3.5..4 ms is charged to no one.
        assert!((g.stages[1].ms - 6.0).abs() < 1e-6, "{g:?}");
        assert!((g.frame_ms - 9.0).abs() < 1e-6, "{g:?}");
    }

    #[test]
    fn overlapping_passes_count_shared_time_once() {
        // A tile GPU: bloom starts before main ends, and ends 1 ms after it.
        let g = times(&["main", "bloom"], &[1, 5_000, 2_000, 6_000], 1_000.0, 0);
        assert!((g.stages[0].ms - 4.999).abs() < 1e-3, "{g:?}");
        assert!((g.stages[1].ms - 1.0).abs() < 1e-6, "{g:?}");
        let sum: f32 = g.stages.iter().map(|s| s.ms).sum();
        assert!((sum - g.frame_ms).abs() < 1e-3, "{g:?}");
    }

    #[test]
    fn an_unwritten_pass_counts_as_zero() {
        let g = times(&["main", "ui"], &[100, 300, 0, 0], 1e6, 2);
        assert_eq!(g.stages[1].ms, 0.0);
        assert!((g.frame_ms - 200.0).abs() < 1e-3);
        assert_eq!(g.untimed_passes, 2);
    }
}
