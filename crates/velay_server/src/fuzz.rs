//! `playtest.fuzz` (plan: AI-first verification, move 2): many generated input traces run on
//! fresh copies of the world, with invariants, forbidden events and the layout checks tested
//! as they go. The first failing trace is shrunk to its shortest form (fewer segments, fewer
//! ticks, less input) and saved as a playtest file, so the bug becomes a test.
//!
//! Everything is deterministic: traces come from a seeded generator and run on the fixed step,
//! so the same params find and shrink to the same trace on every machine.

use crate::engine::{Engine, Session};
use crate::play::{Expect, ExpectEvent, check, layout_issues, project_path};
use crate::stats::round3;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use velay_core::{Input, Pointer, PointerKind, PointerPhase, Time, World};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Params {
    #[serde(default)]
    branch: Option<String>,
    /// How many traces to try (default 100).
    #[serde(default = "traces")]
    traces: usize,
    /// Ticks per trace (default 600: ten seconds at 60 Hz).
    #[serde(default = "length")]
    length: u64,
    #[serde(default = "seed")]
    seed: u64,
    /// Actions the generator holds and releases (default: the UI navigation actions).
    #[serde(default = "nav")]
    actions: Vec<String>,
    /// Axes the generator moves, each to -1, -0.5, 0, 0.5 or 1.
    #[serde(default)]
    axes: Vec<String>,
    /// Tap at random: half the time on a UI button, otherwise anywhere (default true).
    #[serde(default = "yes")]
    taps: bool,
    #[serde(default = "screen")]
    screen: [f32; 2],
    /// Checked after every tick; any failure fails the trace.
    #[serde(default)]
    invariants: Vec<Expect>,
    /// Event kinds that must never happen.
    #[serde(default)]
    forbid_events: Vec<String>,
    /// Run the layout checks every `layout_every` ticks and at the end (default on).
    #[serde(default = "yes")]
    layout: bool,
    #[serde(default = "every")]
    layout_every: u64,
    #[serde(default = "glyph")]
    min_glyph_px: f32,
    /// Stop generating and shrinking after this many seconds (default 60): fuzzing never hangs.
    #[serde(default = "budget")]
    budget_s: f64,
    /// Save the shrunk failure under tests/playtests/ (default true when there is a project).
    #[serde(default = "yes")]
    save: bool,
    /// The saved file's name (default `fuzz-<seed>-<trace>`).
    #[serde(default)]
    name: Option<String>,
}

fn traces() -> usize {
    100
}
fn length() -> u64 {
    600
}
fn seed() -> u64 {
    1
}
fn nav() -> Vec<String> {
    ["ui_up", "ui_down", "ui_left", "ui_right", "ui_confirm"].map(String::from).to_vec()
}
fn yes() -> bool {
    true
}
fn screen() -> [f32; 2] {
    [1280.0, 720.0]
}
fn every() -> u64 {
    10
}
fn glyph() -> f32 {
    9.0
}
fn budget() -> f64 {
    60.0
}

/// One stretch of a trace: an input held for some ticks. Tap segments are one tick each.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct Segment {
    ticks: u64,
    input: Input,
}

/// SplitMix64: small, seedable, the same everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }
}

/// What failed, as a stable key (so shrinking keeps the same bug) and a description.
#[derive(Clone, Debug)]
struct Failure {
    key: String,
    tick: u64,
    segment: usize,
    detail: Value,
}

struct Ctx<'a> {
    engine: &'a Engine,
    base: World,
    p: &'a Params,
    root: Option<std::path::PathBuf>,
    runs: usize,
}

impl Ctx<'_> {
    fn session(&self) -> Result<Session> {
        self.engine.fresh_session(self.base.clone())
    }

    /// Runs a trace on a fresh session; the first failure, if any.
    fn run(&mut self, trace: &[Segment]) -> Result<Option<Failure>> {
        self.runs += 1;
        let mut s = self.session()?;
        let mut since_layout = 0;
        for (si, seg) in trace.iter().enumerate() {
            s.world.insert_resource(seg.input.clone());
            for _ in 0..seg.ticks {
                s.code.clone().step(&mut s.schedule, &mut s.world, 1)?;
                let tick = s.world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
                for (k, x) in self.p.invariants.iter().enumerate() {
                    let (ok, actual, note) = check(&s.world, x);
                    if !ok {
                        return Ok(Some(Failure {
                            key: format!("invariant:{k}"),
                            tick,
                            segment: si,
                            detail: json!({"invariant": x, "actual": actual, "note": note}),
                        }));
                    }
                }
                for e in velay_sim::drain_events(&mut s.world) {
                    if self.p.forbid_events.contains(&e.kind) {
                        return Ok(Some(Failure {
                            key: format!("event:{}", e.kind),
                            tick,
                            segment: si,
                            detail: json!({"event": e}),
                        }));
                    }
                }
                since_layout += 1;
                let last = si + 1 == trace.len();
                if self.p.layout && (since_layout >= self.p.layout_every || last) {
                    since_layout = 0;
                    let issues = layout_issues(&s.world, self.root.as_deref(), self.p.screen, self.p.min_glyph_px);
                    if let Some(i) = issues.first() {
                        return Ok(Some(Failure {
                            key: format!("layout:{}:{}", i.kind, i.entity),
                            tick,
                            segment: si,
                            detail: json!({"layout": i}),
                        }));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Whether `trace` still fails the same way.
    fn still(&mut self, trace: &[Segment], key: &str) -> Result<bool> {
        Ok(self.run(trace)?.is_some_and(|f| f.key == key))
    }
}

/// A random trace about `length` ticks long.
fn generate(rng: &mut Rng, p: &Params, buttons: &[[f32; 2]]) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut total = 0;
    while total < p.length {
        let mut input = Input { screen: p.screen, ..Default::default() };
        for a in &p.actions {
            if rng.chance(0.25) {
                input.held.insert(a.clone());
            }
        }
        for a in &p.axes {
            let v = [-1.0, -0.5, 0.0, 0.5, 1.0][rng.below(5) as usize];
            input.axes.insert(a.clone(), v);
        }
        if p.taps && rng.chance(0.2) {
            let pos = if !buttons.is_empty() && rng.chance(0.5) {
                buttons[rng.below(buttons.len() as u64) as usize]
            } else {
                [rng.below(p.screen[0] as u64) as f32, rng.below(p.screen[1] as u64) as f32]
            };
            for phase in [PointerPhase::Down, PointerPhase::Up] {
                let mut i = input.clone();
                i.pointers.push(Pointer::at(1, PointerKind::Touch, phase, pos));
                out.push(Segment { ticks: 1, input: i });
            }
            total += 2;
            continue;
        }
        let ticks = 1 + rng.below(20);
        total += ticks;
        out.push(Segment { ticks, input });
    }
    out
}

fn is_tap(s: &Segment) -> bool {
    !s.input.pointers.is_empty()
}

/// Shrinks a failing trace: cut the tail, drop chunks of segments, shorten each segment, then
/// strip input it doesn't need. Every candidate must fail with the same key.
fn shrink(ctx: &mut Ctx, mut trace: Vec<Segment>, f: &Failure, deadline: Instant) -> Result<Vec<Segment>> {
    let key = f.key.clone();
    let out_of_time = || Instant::now() > deadline;
    // 1. Nothing after the failing segment matters.
    trace.truncate(f.segment + 1);
    // 2. Delta debugging over segments.
    let mut n = 2usize;
    while trace.len() >= 2 && !out_of_time() {
        let chunk = trace.len().div_ceil(n);
        let mut removed = false;
        let mut start = 0;
        while start < trace.len() {
            let end = (start + chunk).min(trace.len());
            let mut cand = trace.clone();
            cand.drain(start..end);
            if !cand.is_empty() && ctx.still(&cand, &key)? {
                trace = cand;
                removed = true;
                break;
            }
            start = end;
            if out_of_time() {
                break;
            }
        }
        if removed {
            n = (n - 1).max(2);
        } else if n >= trace.len() {
            break;
        } else {
            n = (n * 2).min(trace.len());
        }
    }
    // 3. Fewest ticks per segment (binary search; tap segments are already one tick).
    for i in 0..trace.len() {
        if is_tap(&trace[i]) || out_of_time() {
            continue;
        }
        let (mut lo, mut hi) = (1u64, trace[i].ticks);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let mut cand = trace.clone();
            cand[i].ticks = mid;
            if ctx.still(&cand, &key)? {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        trace[i].ticks = hi;
    }
    // 4. Less input: drop held actions and zero axes one at a time.
    for i in 0..trace.len() {
        let held: Vec<String> = trace[i].input.held.iter().cloned().collect();
        for a in held {
            if out_of_time() {
                break;
            }
            let mut cand = trace.clone();
            cand[i].input.held.remove(&a);
            if ctx.still(&cand, &key)? {
                trace = cand;
            }
        }
        let axes: Vec<String> = trace[i].input.axes.keys().cloned().collect();
        for a in axes {
            if out_of_time() {
                break;
            }
            let mut cand = trace.clone();
            cand[i].input.axes.remove(&a);
            if ctx.still(&cand, &key)? {
                trace = cand;
            }
        }
    }
    // 5. Neighbours that now hold the same input become one segment.
    let mut merged: Vec<Segment> = Vec::new();
    for s in trace {
        match merged.last_mut() {
            Some(last) if last.input == s.input && !is_tap(&s) => last.ticks += s.ticks,
            _ => merged.push(s),
        }
    }
    Ok(merged)
}

impl Engine {
    /// A play session of `world` that isn't registered anywhere (fuzzing, bisecting).
    pub(crate) fn fresh_session(&self, mut world: World) -> Result<Session> {
        let code = crate::engine::rd(&self.code).clone();
        if let Some(p) = &self.project {
            world.insert_resource(velay_core::AssetRoot(p.root.clone()));
        }
        code.setup(&mut world)?;
        let hz = self.project.as_ref().map(|p| p.config.tick_hz).unwrap_or(60.0);
        world.insert_resource(Time::with_hz(hz));
        world.insert_resource(Input::default());
        let schedule = code.schedule()?;
        Ok(Session {
            world,
            schedule,
            source: "fuzz".into(),
            code,
            last_step: None,
            live: None,
            net: None,
            save: None,
            feed: None,
            script_net: None,
        })
    }

    pub(crate) fn fuzz(&self, p: Value) -> Result<Value> {
        let t0 = Instant::now();
        let params: Params = serde_json::from_value(p).context(
            "playtest.fuzz params: {traces?, length?, seed?, actions?, axes?, taps?, screen?, invariants?: [expect], forbid_events?, layout?, layout_every?, min_glyph_px?, budget_s?, save?, name?, branch?}",
        )?;
        let deadline = t0 + Duration::from_secs_f64(params.budget_s.clamp(1.0, 3600.0));
        let base = match &params.branch {
            Some(b) => self.clone_world(&crate::engine::Target { branch: Some(b.clone()), session: None })?,
            None => self.clone_world(&crate::engine::Target::default())?,
        };
        let root = self.project.as_ref().map(|p| p.root.clone());
        // Button centres in the starting world, so half the random taps hit something.
        let buttons: Vec<[f32; 2]> = {
            let s = self.fresh_session(base.clone())?;
            let layout = crate::inspect::layout_for(&s.world, root.as_deref(), params.screen[0], params.screen[1]);
            let bs = s.world.view::<velay_core::UiButton>();
            layout
                .elements
                .iter()
                .filter(|el| el.drawn() && bs.contains(el.entity))
                .map(|el| [el.rect[0] + el.rect[2] * 0.5, el.rect[1] + el.rect[3] * 0.5])
                .collect()
        };
        let mut ctx = Ctx { engine: self, base, p: &params, root: root.clone(), runs: 0 };
        let mut rng = Rng(params.seed);
        let mut tried = 0;
        let mut found: Option<(usize, Vec<Segment>, Failure)> = None;
        while tried < params.traces && Instant::now() < deadline {
            let trace = generate(&mut rng, &params, &buttons);
            tried += 1;
            if let Some(f) = ctx.run(&trace)? {
                found = Some((tried - 1, trace, f));
                break;
            }
        }
        let Some((index, trace, failure)) = found else {
            return Ok(json!({
                "failed": false, "traces": tried, "ticks_each": params.length, "seed": params.seed,
                "out_of_time": tried < params.traces,
                "ms": round3(t0.elapsed().as_secs_f64() * 1000.0),
            }));
        };
        let original: u64 = trace.iter().map(|s| s.ticks).sum();
        let original_segments = trace.len();
        let small = shrink(&mut ctx, trace, &failure, deadline + Duration::from_secs(30))?;
        // Re-run the shrunk trace for its exact failure.
        let fin = ctx.run(&small)?.unwrap_or(failure.clone());
        let steps: Vec<Value> = small
            .iter()
            .map(|s| {
                let mut step = json!({"ticks": s.ticks, "input": s.input});
                if !params.invariants.is_empty() {
                    let always: Vec<Value> = params
                        .invariants
                        .iter()
                        .map(|x| {
                            let mut v = serde_json::to_value(x).unwrap_or(Value::Null);
                            v["when"] = json!("always");
                            v
                        })
                        .collect();
                    step["expect"] = json!(always);
                }
                if !params.forbid_events.is_empty() {
                    let ev: Vec<ExpectEvent> = params
                        .forbid_events
                        .iter()
                        .map(|k| ExpectEvent {
                            kind: k.clone(),
                            name: None,
                            data: Default::default(),
                            count: None,
                            absent: true,
                        })
                        .collect();
                    step["events"] = json!(ev);
                }
                step
            })
            .collect();
        let name = params.name.clone().unwrap_or_else(|| format!("fuzz-{}-{index}", params.seed));
        let playtest = json!({
            "steps": steps, "screen": params.screen, "min_glyph_px": params.min_glyph_px,
            "fuzz": {"seed": params.seed, "trace": index, "failure": fin.key, "detail": fin.detail},
        });
        let mut saved = Value::Null;
        if params.save
            && let Some(project) = &self.project
        {
            let rel = format!("tests/playtests/{name}.json");
            let path = project_path(&project.root, &rel)?;
            std::fs::create_dir_all(path.parent().unwrap_or(&project.root))?;
            std::fs::write(&path, serde_json::to_string_pretty(&playtest)?)
                .with_context(|| format!("could not write {}", path.display()))?;
            saved = json!(rel);
        }
        Ok(json!({
            "failed": true,
            "failure": {"key": fin.key, "tick": fin.tick, "detail": fin.detail},
            "trace": {"index": index, "seed": params.seed, "original": {"segments": original_segments, "ticks": original},
                      "shrunk": {"segments": small.len(), "ticks": small.iter().map(|s| s.ticks).sum::<u64>()}},
            "steps": playtest["steps"],
            "saved": saved,
            "rerun": if saved.is_null() { Value::Null } else { json!({"method": "playtest.run", "params": {"file": saved}}) },
            "runs": ctx.runs,
            "ms": round3(t0.elapsed().as_secs_f64() * 1000.0),
        }))
    }
}
