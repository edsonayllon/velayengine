//! Per-method latency statistics, reported by `perf.stats` and `engine.status`.
//!
//! Each method keeps its call count, error count and a ring of the most recent latencies, so
//! percentiles describe current behaviour rather than the whole uptime.

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

/// How many recent samples each method keeps for percentiles.
const WINDOW: usize = 4096;
/// Upper bound on tracked method names, so garbage method names can't grow the map forever.
const MAX_METHODS: usize = 256;

#[derive(Default)]
struct Series {
    count: u64,
    errors: u64,
    /// Recent latencies in microseconds, used as a ring once full.
    ring: Vec<u32>,
    next: usize,
}

impl Series {
    fn push(&mut self, us: u32) {
        if self.ring.len() < WINDOW {
            self.ring.push(us);
        } else {
            self.ring[self.next] = us;
            self.next = (self.next + 1) % WINDOW;
        }
    }

    fn summary(&self) -> Value {
        let mut v = self.ring.clone();
        v.sort_unstable();
        let pct = |q: f64| -> f64 {
            if v.is_empty() {
                return 0.0;
            }
            let i = ((v.len() - 1) as f64 * q).floor() as usize;
            round3(v[i] as f64 / 1000.0)
        };
        json!({
            "count": self.count,
            "errors": self.errors,
            "p50_ms": pct(0.5),
            "p90_ms": pct(0.9),
            "p99_ms": pct(0.99),
            "max_ms": pct(1.0),
        })
    }
}

/// Latency statistics for every engine method called so far.
#[derive(Default)]
pub struct Stats {
    methods: Mutex<BTreeMap<String, Series>>,
}

impl Stats {
    /// Records one call of `method` that took `elapsed` and succeeded (`ok`) or failed.
    pub fn record(&self, method: &str, elapsed: Duration, ok: bool) {
        let us = elapsed.as_micros().min(u32::MAX as u128) as u32;
        let mut m = self.methods.lock().unwrap_or_else(|e| e.into_inner());
        if !m.contains_key(method) && m.len() >= MAX_METHODS {
            return;
        }
        let s = m.entry(method.to_string()).or_default();
        s.count += 1;
        if !ok {
            s.errors += 1;
        }
        s.push(us);
    }

    /// `{method: {count, errors, p50_ms, p90_ms, p99_ms, max_ms}}` for every method called.
    pub fn report(&self) -> Value {
        let m = self.methods.lock().unwrap_or_else(|e| e.into_inner());
        Value::Object(m.iter().map(|(k, s)| (k.clone(), s.summary())).collect())
    }

    /// The `q` quantile (0..1) of `method`'s recent latencies in milliseconds.
    pub fn quantile_ms(&self, method: &str, q: f64) -> Option<f64> {
        let m = self.methods.lock().unwrap_or_else(|e| e.into_inner());
        let s = m.get(method)?;
        let mut v = s.ring.clone();
        if v.is_empty() {
            return None;
        }
        v.sort_unstable();
        Some(v[((v.len() - 1) as f64 * q).floor() as usize] as f64 / 1000.0)
    }
}

/// Rounds to three decimals, which keeps reports short.
pub fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// A frame's GPU stages as `[{stage, ms, passes}]`, in the order the frame ran them.
pub(crate) fn stages_json(g: &velay_render::GpuTimes) -> Value {
    g.stages.iter().map(|s| json!({"stage": s.name, "ms": round3(s.ms as f64), "passes": s.passes})).collect()
}

/// Frames a live session keeps: about eight seconds at 72 Hz.
const FRAMES: usize = 600;
/// Slow ticks a live session keeps (`FrameSample::slow_tick`).
const SLOW_TICKS: usize = 64;

/// A tick that ran long: its milliseconds, and its slowest systems with theirs, slowest first.
pub type SlowTick = (f32, Vec<(String, f32)>);

/// One frame a running game drew, as its player measured it.
#[derive(Clone, Debug, Default)]
pub struct FrameSample {
    /// Wall-clock time since the previous frame, in milliseconds: the frame rate the person
    /// sees, vsync and compositor included. `None` for the first frame.
    pub interval_ms: Option<f32>,
    /// CPU time the renderer took to encode the frame.
    pub cpu_ms: f32,
    /// CPU time the game's own ticks took for this frame (all of them, when it ran more than
    /// one): the simulation, as `cpu_ms` is the drawing.
    pub tick_ms: f32,
    /// The frame's slowest tick, when one ran long (the player's `SLOW_TICK_MS`): its time in
    /// milliseconds and its three slowest systems with theirs.
    pub slow_tick: Option<SlowTick>,
    /// A development build's own work this frame (copying its world for the tools), in ms.
    pub dev_ms: f32,
    /// Of `cpu_ms`: laying out and painting world-space panels.
    pub panel_ms: f32,
    /// Scene pipelines the renderer built for this frame (`FrameStats::pipelines_built`).
    pub pipelines_built: u32,
    /// How hot the device says it is, where the host can tell: 0 nominal, 1 fair, 2 serious,
    /// 3 critical (iOS's `ProcessInfo.ThermalState`). A device slows itself from serious on.
    /// The scene was the one kept from the frame before (`FrameStats::still`): only what lies
    /// over it was drawn.
    pub still: bool,
    /// Only the water's clock moved, so only the water was drawn over the kept scene
    /// (`FrameStats::calm`).
    pub calm: bool,
    pub thermal: Option<u8>,
    /// A timed frame's GPU time, when one came back since the last sample (they arrive a frame
    /// or two late, so this isn't always this frame's).
    pub gpu: Option<velay_render::GpuTimes>,
    /// The frame rate the player was asking for at this frame, where it chooses one
    /// (`export.max_fps` above 60): the rate, the most the host allows, and how many times the
    /// fast rate has been given up so far.
    pub pace: Option<FramePace>,
}

/// See [`FrameSample::pace`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FramePace {
    pub hz: f32,
    pub cap: f32,
    pub falls: u32,
}

/// The last [`FRAMES`] frames of a running game, for `perf.stats`.
#[derive(Default)]
pub(crate) struct FrameLog {
    ring: std::collections::VecDeque<FrameSample>,
    total: u64,
    /// The last [`SLOW_TICKS`] slow ticks with the frame each was in (counted from the start),
    /// kept past the frame window and a `clear`: a stutter a reading missed is still there for
    /// the next one.
    slow: std::collections::VecDeque<(u64, SlowTick)>,
    /// The last [`SLOW_TICKS`] frames that took over two periods, with what the CPU did in
    /// them: `(frame, interval, tick, draw, panels, dev)` in ms, and the pipelines built. A late frame whose CPU parts
    /// are small was the GPU's or the display's.
    slow_frames: std::collections::VecDeque<(u64, f32, f32, f32, f32, f32, u32)>,
    /// Whether the game's GPU has timestamp queries (as last reported).
    gpu_timing: bool,
}

impl FrameLog {
    pub fn push(&mut self, f: FrameSample, gpu_timing: bool) {
        if self.ring.len() == FRAMES {
            self.ring.pop_front();
        }
        let period = 1000.0 / f.pace.map_or(60.0, |p| p.hz.max(1.0));
        if let Some(iv) = f.interval_ms
            && iv > 2.0 * period
            && iv < 250.0
        {
            if self.slow_frames.len() == SLOW_TICKS {
                self.slow_frames.pop_front();
            }
            self.slow_frames.push_back((self.total, iv, f.tick_ms, f.cpu_ms, f.panel_ms, f.dev_ms, f.pipelines_built));
        }
        if let Some(slow) = &f.slow_tick {
            if self.slow.len() == SLOW_TICKS {
                self.slow.pop_front();
            }
            self.slow.push_back((self.total, slow.clone()));
        }
        self.ring.push_back(f);
        self.total += 1;
        self.gpu_timing = gpu_timing;
    }

    /// Forgets the frames kept, so the next summary covers only frames drawn from now on.
    pub fn clear(&mut self) {
        self.ring.clear();
    }

    /// How many frames are kept.
    pub fn len(&self) -> usize {
        self.ring.len()
    }

    /// `{frames, total, window_s, fps, interval_ms, late, cpu_ms, tick_ms, gpu_ms, gpu_stages, budget, gpu_timing,
    /// thermal, pace, slow_ticks, slow_frames}`
    /// over the frames kept; each `*_ms` is `{p50, p95, max}`, and `late` counts the frames that
    /// took over half as long again as the usual one.
    pub fn summary(&self) -> Value {
        let pct = |mut v: Vec<f32>| -> Value {
            if v.is_empty() {
                return Value::Null;
            }
            v.sort_unstable_by(f32::total_cmp);
            let at = |q: f64| round3(v[((v.len() - 1) as f64 * q).round() as usize] as f64);
            json!({"p50": at(0.5), "p95": at(0.95), "max": at(1.0)})
        };
        let intervals: Vec<f32> = self.ring.iter().filter_map(|f| f.interval_ms).collect();
        let window_ms: f64 = intervals.iter().map(|&x| x as f64).sum();
        // Frames that took half as long again as the usual one: on a display that shows a frame
        // every refresh, each is a refresh missed, which is what a player sees as a stutter.
        let usual = {
            let mut v = intervals.clone();
            v.sort_unstable_by(f32::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let late = intervals.iter().filter(|&&x| usual > 0.0 && x > usual * 1.5).count();
        let timed: Vec<&velay_render::GpuTimes> = self.ring.iter().filter_map(|f| f.gpu.as_ref()).collect();
        // Stages in the order frames first ran them; a frame without a stage counts it as 0.
        let mut names: Vec<&'static str> = Vec::new();
        for g in &timed {
            for s in &g.stages {
                if !names.contains(&s.name) {
                    names.push(s.name);
                }
            }
        }
        let stages: Vec<Value> = names
            .iter()
            .map(|&n| {
                let v: Vec<f32> =
                    timed.iter().map(|g| g.stages.iter().filter(|s| s.name == n).map(|s| s.ms).sum()).collect();
                let mut row = pct(v);
                row["stage"] = json!(n);
                row
            })
            .collect();
        // A frame's time at the fastest rate the display runs at, and the share of the timed
        // frames whose CPU or GPU work took longer than that: 0 holds the rate. Read it while
        // something moves: a device at rest lowers its clocks, and every frame then takes longer.
        let budget = self.ring.back().and_then(|f| f.pace).filter(|p| p.cap > 0.0).map(|p| {
            let ms = 1000.0 / p.cap;
            let over = |v: Vec<f32>| {
                if v.is_empty() {
                    Value::Null
                } else {
                    round3(v.iter().filter(|&&t| t > ms).count() as f64 / v.len() as f64).into()
                }
            };
            json!({
                "ms": round3(ms as f64),
                "cpu_over": over(self.ring.iter().map(|f| f.tick_ms + f.cpu_ms).collect()),
                "gpu_over": over(timed.iter().map(|g| g.frame_ms).collect()),
            })
        });
        json!({
            "frames": self.ring.len(),
            "total": self.total,
            "window_s": round3(window_ms / 1000.0),
            "fps": if window_ms > 0.0 { round3(intervals.len() as f64 * 1000.0 / window_ms) } else { 0.0 },
            "interval_ms": pct(intervals),
            "late": late,
            "cpu_ms": pct(self.ring.iter().map(|f| f.cpu_ms).collect()),
            "tick_ms": pct(self.ring.iter().map(|f| f.tick_ms).collect()),
            "gpu_ms": pct(timed.iter().map(|g| g.frame_ms).collect()),
            "gpu_stages": stages,
            "budget": budget,
            "gpu_timing": self.gpu_timing,
            // The device's own word on its heat at the last frame, and the most it said over the
            // frames kept; null where the host doesn't say.
            "thermal": self.ring.back().and_then(|f| f.thermal),
            "thermal_max": self.ring.iter().filter_map(|f| f.thermal).max(),
            // The share of the frames kept whose scene was kept from the frame before (a still
            // view), 0 to 1.
            "still": if self.ring.is_empty() { 0.0 } else {
                round3(self.ring.iter().filter(|f| f.still).count() as f64 / self.ring.len() as f64)
            },
            // The share whose scene under the water was kept and only the water drawn again (a
            // still view over rippling water), 0 to 1.
            "calm": if self.ring.is_empty() { 0.0 } else {
                round3(self.ring.iter().filter(|f| f.calm).count() as f64 / self.ring.len() as f64)
            },
            // What the player asks for now (the last frame's): `hz` under `cap` means it gave
            // the fast rate up, `falls` times since it started.
            "pace": self.ring.back().and_then(|f| f.pace).map(|p| json!({"hz": p.hz, "cap": p.cap, "falls": p.falls})),
            // The last slow ticks, oldest first (`frame` counts from the start, as `total`):
            // each one's time and the systems that took most of it.
            "slow_ticks": self.slow.iter().map(|(frame, (ms, systems))| json!({
                "frame": frame,
                "ms": round3(*ms as f64),
                "systems": systems.iter().map(|(n, t)| json!([n, round3(*t as f64)])).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            // The last frames that took over two periods (a quarter second or more is the app
            // held up or away, left out), each with the CPU's parts of it.
            "slow_frames": self.slow_frames.iter().map(|&(frame, iv, tick, draw, panels, dev, built)| json!({
                "frame": frame, "interval_ms": round3(iv as f64), "tick_ms": round3(tick as f64),
                "draw_ms": round3(draw as f64), "panel_ms": round3(panels as f64), "dev_ms": round3(dev as f64),
                "pipelines_built": built,
            })).collect::<Vec<_>>(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_render::{GpuTimes, StageTime};

    fn timed(frame_ms: f32, main: f32) -> Option<GpuTimes> {
        Some(GpuTimes { frame_ms, stages: vec![StageTime { name: "main", ms: main, passes: 1 }], untimed_passes: 0 })
    }

    #[test]
    fn a_frame_log_reports_rate_and_percentiles_over_its_window() {
        let mut log = FrameLog::default();
        log.push(FrameSample { interval_ms: None, cpu_ms: 1.0, ..Default::default() }, true);
        for i in 0..99 {
            let gpu = if i % 2 == 0 { timed(10.0 + i as f32 * 0.01, 6.0) } else { None };
            log.push(
                FrameSample {
                    interval_ms: Some(1000.0 / 72.0),
                    cpu_ms: 2.0,
                    tick_ms: 0.5,
                    gpu,
                    thermal: Some(i % 3),
                    ..Default::default()
                },
                true,
            );
        }
        let s = log.summary();
        assert_eq!(s["frames"], 100);
        assert!((s["fps"].as_f64().unwrap() - 72.0).abs() < 0.01, "{s}");
        assert_eq!(s["cpu_ms"]["p50"], 2.0);
        assert_eq!(s["tick_ms"]["p95"], 0.5);
        assert_eq!((s["thermal"].as_u64(), s["thermal_max"].as_u64()), (Some(98 % 3), Some(2)));
        assert!(s["gpu_ms"]["p50"].as_f64().unwrap() > 10.0, "{s}");
        assert_eq!(s["gpu_stages"][0]["stage"], "main");
        assert_eq!(s["gpu_stages"][0]["p95"], 6.0);
        for _ in 0..FRAMES {
            log.push(FrameSample { interval_ms: Some(16.0), cpu_ms: 1.0, ..Default::default() }, false);
        }
        let s = log.summary();
        assert_eq!((s["frames"].as_u64(), s["total"].as_u64()), (Some(FRAMES as u64), Some(100 + FRAMES as u64)));
        assert_eq!(s["gpu_ms"], Value::Null);
        assert_eq!(s["gpu_timing"], false);
        assert_eq!(s["thermal"], Value::Null, "a host that doesn't say: {s}");
    }

    #[test]
    fn a_budget_says_how_many_frames_took_longer_than_the_display_gives() {
        let mut log = FrameLog::default();
        let pace = Some(FramePace { hz: 60.0, cap: 120.0, falls: 0 });
        for i in 0..100 {
            let gpu = timed(if i < 25 { 9.0 } else { 5.0 }, 4.0);
            log.push(FrameSample { cpu_ms: 2.0, tick_ms: 1.0, gpu, pace, ..Default::default() }, true);
        }
        let b = &log.summary()["budget"];
        assert_eq!(
            (b["ms"].as_f64(), b["cpu_over"].as_f64(), b["gpu_over"].as_f64()),
            (Some(8.333), Some(0.0), Some(0.25))
        );
        log.clear();
        log.push(FrameSample::default(), true);
        assert_eq!(log.summary()["budget"], Value::Null, "a host that has no pace");
    }

    #[test]
    fn slow_ticks_say_which_systems_took_the_time_and_outlast_the_window() {
        let mut log = FrameLog::default();
        let slow = |ms: f32| Some((ms, vec![("carve".to_string(), ms - 1.0), ("pick".to_string(), 0.5)]));
        log.push(FrameSample { interval_ms: Some(8.3), ..Default::default() }, true);
        log.push(FrameSample { interval_ms: Some(40.0), slow_tick: slow(36.0), ..Default::default() }, true);
        let s = log.summary();
        assert_eq!(s["slow_ticks"].as_array().unwrap().len(), 1, "{s}");
        assert_eq!(s["slow_ticks"][0]["frame"], 1);
        assert_eq!(s["slow_ticks"][0]["ms"], 36.0);
        assert_eq!(s["slow_ticks"][0]["systems"][0], json!(["carve", 35.0]));
        // Kept past a clear and past the frame window, and only the latest are kept.
        log.clear();
        for _ in 0..FRAMES {
            log.push(FrameSample { interval_ms: Some(8.3), ..Default::default() }, true);
        }
        assert_eq!(log.summary()["slow_ticks"].as_array().unwrap().len(), 1);
        for i in 0..SLOW_TICKS + 5 {
            log.push(
                FrameSample { interval_ms: Some(8.3), slow_tick: slow(5.0 + i as f32), ..Default::default() },
                true,
            );
        }
        let s = log.summary();
        let ticks = s["slow_ticks"].as_array().unwrap();
        assert_eq!(ticks.len(), SLOW_TICKS);
        assert_eq!(ticks.last().unwrap()["ms"], 5.0 + (SLOW_TICKS + 4) as f64);
        // A frame over two periods long is kept with its CPU's parts.
        let pace = Some(FramePace { hz: 120.0, cap: 120.0, falls: 0 });
        log.push(FrameSample { interval_ms: Some(8.3), pace, ..Default::default() }, true);
        log.push(
            FrameSample {
                interval_ms: Some(30.0),
                cpu_ms: 3.0,
                panel_ms: 2.0,
                dev_ms: 20.0,
                pace,
                ..Default::default()
            },
            true,
        );
        let s = log.summary();
        let late = s["slow_frames"].as_array().unwrap();
        assert_eq!(late.len(), 2, "the 40 ms frame above and this one: {s}");
        let last = late.last().unwrap();
        assert_eq!((last["interval_ms"].as_f64(), last["dev_ms"].as_f64()), (Some(30.0), Some(20.0)));
    }
}
