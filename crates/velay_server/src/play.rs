//! How agents test games: `playtest.run` (scripted input plus assertions on a fresh session),
//! `view.record` (motion as one contact sheet) and `view.compare` (golden images).

use crate::engine::{Engine, Target, image_json, lock, png};
use crate::stats::round3;
use crate::visual;
use anyhow::{Context, Result, bail};
use glam::Vec2;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Component, PathBuf};
use std::time::Instant;
use velay_core::{EntityId, EntityRef, Input, Pointer, PointerKind, PointerPhase, Time, World};

/// One check on the world after a playtest step.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub(crate) struct Expect {
    pub entity: EntityRef,
    pub component: String,
    #[serde(default)]
    pub path: String,
    pub op: String,
    #[serde(default)]
    pub value: Value,
    /// Allowed difference for numeric `==` / `!=` (default 1e-6).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tolerance: Option<f64>,
    /// When it must hold: `end` of the step (default), at `any` tick during it ("settles within
    /// the step"), or at `always` every tick of it.
    #[serde(default)]
    when: When,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum When {
    #[default]
    End,
    Any,
    Always,
}

/// An event a step must (or must not) produce, e.g. `{kind: "tap", data: {face: "+z"}}`.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExpectEvent {
    pub kind: String,
    /// The event's entity name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Fields the event's data must have: keys are field names or JSON pointers (`/uv/0`).
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub data: serde_json::Map<String, Value>,
    /// Exactly this many matching events (default: at least one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<usize>,
    /// No matching event may happen.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub absent: bool,
}

/// A tap for one step: at a pixel, on a UI element's centre, on the middle of a sprite's
/// picture, or on any other entity's origin as the world's camera sees it. It takes two ticks (down, then up) before the step's own ticks.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Tap {
    #[serde(default)]
    at: Option<[f32; 2]>,
    #[serde(default)]
    ui: Option<EntityRef>,
    #[serde(default)]
    entity: Option<EntityRef>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct CaptureSpec {
    cameras: Option<Value>,
    width: Option<u64>,
    height: Option<u64>,
}

/// A playtest step that walks a character to a point or another entity: the engine steers on the
/// world-space axes (`move_world_x`/`move_world_z`) every tick, so scripts need no camera maths.
#[derive(Clone, Debug, Deserialize)]
struct WalkTo {
    /// The character to walk (name or id). Default: the only entity with a `CharacterController`.
    #[serde(default)]
    entity: Option<EntityRef>,
    /// Where to: `[x, z]`, `[x, y, z]`, or an entity (name or id).
    to: Value,
    /// Done when this close on the ground plane, meters (default 0.5).
    #[serde(default = "arrive")]
    arrive: f32,
    /// Give up (and fail the step) after this many ticks (default 3600 = a minute at 60 Hz).
    #[serde(default = "max_ticks")]
    max_ticks: u64,
    /// Hold `run` while walking.
    #[serde(default)]
    run: bool,
}

fn arrive() -> f32 {
    0.5
}
fn max_ticks() -> u64 {
    3600
}

#[derive(Clone, Debug, Deserialize)]
struct Step {
    #[serde(default)]
    ticks: u64,
    /// Ops applied to the session before anything else in the step (a recording's live tuning).
    #[serde(default)]
    ops: Vec<velay_core::Op>,
    /// Tap before this step's ticks run.
    #[serde(default)]
    tap: Option<Tap>,
    /// Events this step (tap, walk and ticks) must or must not produce.
    #[serde(default)]
    events: Vec<ExpectEvent>,
    /// Walk a character somewhere before this step's `ticks` run.
    #[serde(default)]
    walk_to: Option<WalkTo>,
    /// Input held during this step's ticks. Absent means nothing held.
    #[serde(default)]
    input: Option<Input>,
    #[serde(default)]
    expect: Vec<Expect>,
    #[serde(default)]
    capture: Option<CaptureSpec>,
}

/// Evaluates one expectation; returns (pass, actual value, error note).
pub(crate) fn check(world: &World, x: &Expect) -> (bool, Value, Option<String>) {
    let entity = match world.resolve(&x.entity) {
        Ok(e) => e,
        Err(e) => return (x.op == "absent", Value::Null, (x.op != "absent").then(|| e.to_string())),
    };
    let comp = world.get_json(entity, &x.component);
    let actual = comp.as_ref().and_then(|c| if x.path.is_empty() { Some(c) } else { c.pointer(&x.path) }).cloned();
    let Some(actual) = actual else {
        let what = if comp.is_none() {
            format!("entity has no {} component", x.component)
        } else {
            format!("no {} in {}", x.path, x.component)
        };
        return (x.op == "absent", Value::Null, (x.op != "absent").then_some(what));
    };
    // A field that holds `null` (an `Option` that is `None`) is absent, so `absent` passes on it
    // as it does on a missing one; `== null` still works for agents that prefer it.
    if actual.is_null() && x.op == "absent" {
        return (true, actual, None);
    }
    let num = |v: &Value| v.as_f64();
    let tol = x.tolerance.unwrap_or(1e-6);
    let pass = match x.op.as_str() {
        "exists" => true,
        "absent" => false,
        "==" | "!=" => {
            let eq = match (num(&actual), num(&x.value)) {
                (Some(a), Some(b)) => (a - b).abs() <= tol,
                _ => actual == x.value,
            };
            eq == (x.op == "==")
        }
        // Text holds a part, or a list holds an item.
        "contains" => match (&actual, &x.value) {
            (Value::String(a), Value::String(b)) => a.contains(b.as_str()),
            (Value::Array(a), v) => a.contains(v),
            _ => return (false, actual, Some("contains needs text or a list".into())),
        },
        "<" | "<=" | ">" | ">=" => match (num(&actual), num(&x.value)) {
            (Some(a), Some(b)) => match x.op.as_str() {
                "<" => a < b,
                "<=" => a <= b,
                ">" => a > b,
                _ => a >= b,
            },
            _ => return (false, actual, Some(format!("{} needs numbers", x.op))),
        },
        other => {
            return (false, actual, Some(format!("unknown op {other:?}; use < <= > >= == != contains exists absent")));
        }
    };
    (pass, actual, None)
}

/// The ground-plane point a `walk_to.to` names in `world`.
fn walk_target(world: &World, to: &Value) -> Result<Vec2> {
    if let Some(a) = to.as_array() {
        let n: Vec<f32> = a.iter().filter_map(Value::as_f64).map(|v| v as f32).collect();
        return match n.as_slice() {
            [x, z] | [x, _, z] => Ok(Vec2::new(*x, *z)),
            _ => bail!("walk_to.to must be [x, z], [x, y, z] or an entity name (got {to})"),
        };
    }
    let r: EntityRef =
        serde_json::from_value(to.clone()).context("walk_to.to must be [x, z], [x, y, z] or an entity")?;
    let e = world.resolve(&r)?;
    ground_pos(world, e).context("walk_to target has no Transform")
}

/// The entity a `walk_to` moves: the named one, or the world's only character.
fn walker(world: &World, w: &WalkTo) -> Result<EntityId> {
    if let Some(r) = &w.entity {
        return Ok(world.resolve(r)?);
    }
    let ccs = world.with_components(&["CharacterController"]);
    match ccs.as_slice() {
        [e] => Ok(*e),
        [] => bail!("walk_to needs an entity: no entity has a CharacterController"),
        _ => bail!("walk_to needs an entity: {} entities have a CharacterController", ccs.len()),
    }
}

/// Where an entity stands on the ground plane, in world space.
fn ground_pos(world: &World, e: EntityId) -> Option<Vec2> {
    let p = if world.has::<velay_core::Parent>(e) {
        velay_core::global_transforms(world).get(&e)?.w_axis.truncate()
    } else {
        world.get::<velay_core::Transform>(e)?.translation
    };
    Some(Vec2::new(p.x, p.z))
}

/// Steers `w`'s character toward its target one tick at a time. Returns (arrived, ticks used,
/// final position). Deterministic: the steering is a function of the world state.
fn walk(s: &mut crate::engine::Session, w: &WalkTo, base: &Input) -> Result<(bool, u64, Value)> {
    let e = walker(&s.world, w)?;
    let mut used = 0;
    loop {
        let target = walk_target(&s.world, &w.to)?;
        let at = ground_pos(&s.world, e).context("walk_to entity has no Transform")?;
        let d = target - at;
        let here = s.world.get_json(e, "Transform").and_then(|t| t.get("translation").cloned()).unwrap_or(Value::Null);
        if d.length() <= w.arrive.max(0.01) {
            return Ok((true, used, here));
        }
        if used >= w.max_ticks {
            return Ok((false, used, here));
        }
        // Full speed until close, then ease in so the character doesn't overshoot.
        let dir = d.normalize() * (d.length() / 0.75).clamp(0.3, 1.0);
        let mut input = base.clone();
        input.axes.insert(velay_sim::MOVE_WORLD_X.into(), dir.x);
        input.axes.insert(velay_sim::MOVE_WORLD_Z.into(), dir.y);
        if w.run {
            input.held.insert("run".into());
        }
        s.world.insert_resource(input);
        s.advance(1)?;
        used += 1;
    }
}

/// Playtest-wide settings.
pub(crate) struct PlaytestOptions {
    /// Run the layout checks after every step (default on; turning them off needs a reason).
    pub layout: bool,
    pub layout_reason: Option<String>,
    pub min_glyph_px: f32,
    /// The screen the UI is laid out on and pointers are measured on.
    pub screen: [f32; 2],
}

impl PlaytestOptions {
    pub fn from_params(p: &Value) -> Result<PlaytestOptions> {
        let layout = p.get("layout").and_then(Value::as_bool).unwrap_or(true);
        let layout_reason = p.get("layout_reason").and_then(Value::as_str).map(String::from);
        if !layout && layout_reason.as_deref().is_none_or(|r| r.trim().is_empty()) {
            bail!("layout: false needs a layout_reason (the layout checks run by default so no UI change skips them)");
        }
        let screen = match p.get("screen") {
            Some(v) => serde_json::from_value(v.clone()).context("screen must be [width, height] in pixels")?,
            None => [1280.0, 720.0],
        };
        Ok(PlaytestOptions {
            layout,
            layout_reason,
            min_glyph_px: p.get("min_glyph_px").and_then(Value::as_f64).unwrap_or(9.0) as f32,
            screen,
        })
    }
}

/// The layout problems in a world's UI on a `screen`-sized view.
pub(crate) fn layout_issues(
    world: &World,
    root: Option<&std::path::Path>,
    screen: [f32; 2],
    min_glyph_px: f32,
) -> Vec<velay_ui::Issue> {
    if world.view::<velay_core::UiText>().is_empty()
        && world.view::<velay_core::UiPanel>().is_empty()
        && world.view::<velay_core::UiImage>().is_empty()
    {
        return Vec::new();
    }
    let layout = crate::inspect::layout_for(world, root, screen[0], screen[1]);
    velay_ui::check(world, &layout, &velay_ui::CheckOptions { min_glyph_px })
}

/// Whether events match an expectation; returns (pass, the matching events, at most 5).
pub(crate) fn match_events(events: &[velay_sim::Event], x: &ExpectEvent) -> (bool, Vec<Value>) {
    let close = |a: &Value, b: &Value| match (a.as_f64(), b.as_f64()) {
        (Some(a), Some(b)) => (a - b).abs() <= 1e-4,
        _ => a == b,
    };
    let matching: Vec<&velay_sim::Event> = events
        .iter()
        .filter(|e| e.kind == x.kind)
        .filter(|e| x.name.as_ref().is_none_or(|n| e.name.as_deref() == Some(n.as_str())))
        .filter(|e| {
            x.data.iter().all(|(k, v)| {
                let ptr = if k.starts_with('/') { k.clone() } else { format!("/{k}") };
                e.data.pointer(&ptr).is_some_and(|a| close(a, v))
            })
        })
        .collect();
    let n = matching.len();
    let pass = if x.absent {
        n == 0
    } else {
        match x.count {
            Some(c) => n == c,
            None => n >= 1,
        }
    };
    let shown = if n > 0 || pass {
        matching.iter().take(5).map(|e| json!(e)).collect()
    } else {
        // Nothing matched: show the same kind of events, so the agent sees what did happen.
        events.iter().filter(|e| e.kind == x.kind).take(5).map(|e| json!(e)).collect()
    };
    (pass, shown)
}

/// Where a playtest tap lands, in pixels.
fn tap_pos(world: &World, tap: &Tap, root: Option<&std::path::Path>, screen: [f32; 2]) -> Result<[f32; 2]> {
    if let Some(at) = tap.at {
        return Ok(at);
    }
    if let Some(r) = &tap.ui {
        let e = world.resolve(r)?;
        let layout = crate::inspect::layout_for(world, root, screen[0], screen[1]);
        let el = layout.get(e).with_context(|| format!("{r:?} is not a UI element"))?;
        if !el.drawn() {
            bail!("UI element {r:?} isn't drawn (hidden, faded out or scrolled away)");
        }
        let rect = match el.clip {
            Some(c) => velay_ui::intersect(el.rect, c).unwrap_or(el.rect),
            None => el.rect,
        };
        return Ok([rect[0] + rect[2] * 0.5, rect[1] + rect[3] * 0.5]);
    }
    if let Some(r) = &tap.entity {
        let e = world.resolve(r)?;
        let view = velay_render::View::for_world(world);
        if world.has::<velay_core::Sprite>(e) {
            // A sprite is tapped in the middle of its picture, wherever its pivot puts that.
            let vp = view.proj_matrix(screen[0].max(1.0) / screen[1].max(1.0)) * view.view_matrix();
            let quads = velay_ui::sprite_quads(world, vp, screen[0], screen[1], &mut |path| {
                image::image_dimensions(match root {
                    Some(root) => root.join(path),
                    None => path.into(),
                })
                .ok()
            });
            let q = quads
                .iter()
                .find(|q| q.entity == e)
                .with_context(|| format!("sprite {r:?} isn't drawn (hidden, clear or outside the camera's depth)"))?;
            return Ok(q.centre);
        }
        let origin = velay_core::global_transforms(world).get(&e).map(|m| m.w_axis.truncate()).unwrap_or_default();
        let p = view
            .project(screen[0] as u32, screen[1] as u32, origin)
            .with_context(|| format!("{r:?} is behind the camera"))?;
        return Ok([p.x, p.y]);
    }
    bail!("tap needs at: [x, y], ui: <element> or entity: <name>")
}

/// A project-relative path that can't escape the project.
pub(crate) fn project_path(root: &std::path::Path, rel: &str) -> Result<PathBuf> {
    let r = std::path::Path::new(rel);
    if r.is_absolute() || r.components().any(|c| !matches!(c, Component::Normal(_))) {
        bail!("{rel:?} must be a relative path inside the project");
    }
    Ok(root.join(r))
}

/// Rejects golden paths that would escape `tests/golden/`.
fn golden_path(root: &std::path::Path, name: &str) -> Result<PathBuf> {
    let rel = std::path::Path::new(name);
    if rel.is_absolute() || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        bail!("golden must be a relative path inside tests/golden/ (got {name:?})");
    }
    let mut p = root.join("tests/golden").join(rel);
    if p.extension().is_none() {
        p.set_extension("png");
    }
    Ok(p)
}

impl Engine {
    pub(crate) fn playtest(&self, p: Value) -> Result<Value> {
        let t0 = Instant::now();
        let session = p.get("session").and_then(Value::as_str).unwrap_or("playtest").to_string();
        // A saved playtest (`tests/playtests/<name>.json`, e.g. one `playtest.fuzz` wrote) runs
        // with any params given here layered on top.
        let mut p = p;
        if let Some(file) = p.get("file").and_then(Value::as_str) {
            let project = self.project.as_ref().context("playtest file needs a project")?;
            let path = project_path(&project.root, file)?;
            let text = std::fs::read_to_string(&path).with_context(|| format!("no playtest at {file}"))?;
            let mut saved: Value = serde_json::from_str(&text).with_context(|| format!("{file} is not JSON"))?;
            if let (Some(base), Some(over)) = (saved.as_object_mut(), p.as_object()) {
                for (k, v) in over {
                    if k != "file" {
                        base.insert(k.clone(), v.clone());
                    }
                }
            }
            p = saved;
        }
        let steps: Vec<Step> = serde_json::from_value(p.get("steps").cloned().context("missing steps")?)
            .context("steps: [{ticks, input?: {held, axes, pointers}, tap?, walk_to?, expect?: [{entity, component, path, op, value, when?}], events?: [{kind, name?, data?, count?, absent?}], capture?}]")?;
        let opts = PlaytestOptions::from_params(&p)?;
        let mut reset = json!({"session": session});
        if let Some(s) = p.get("scenario") {
            reset["scenario"] = s.clone();
        }
        if let Some(b) = p.get("branch") {
            reset["branch"] = b.clone();
        }
        self.sim_reset(reset)?;
        let cell = self.session_cell(&session)?;
        // `net`: the server, scripted as data, for a networked game's playtest.
        if let Some(rules) = p.get("net") {
            let rules: Vec<Value> = serde_json::from_value(rules.clone()).context(
                "net: [{http: \"url part\", status?, body?} | {send: \"text part\", reply: [message]} | {open: true}]",
            )?;
            lock(&cell.session).script_net = Some(scripted_server(rules));
        }
        let start_hash = lock(&cell.session).world.hash();
        let root = self.project.as_ref().map(|p| p.root.clone());
        let (mut sim_ms, mut capture_ms) = (0.0, 0.0);
        let (mut results, mut images) = (Vec::new(), Vec::new());
        let (mut passed, mut failed) = (0usize, 0usize);
        let mut seen_issues = std::collections::BTreeSet::new();
        let mut event_counts: std::collections::BTreeMap<String, usize> = Default::default();
        let mut tally = |pass: bool| if pass { passed += 1 } else { failed += 1 };
        for (i, step) in steps.iter().enumerate() {
            let (tick, frame) = {
                let mut guard = lock(&cell.session);
                let s = &mut *guard;
                let ts = Instant::now();
                let mut input = step.input.clone().unwrap_or_default();
                if input.screen == [0.0, 0.0] {
                    input.screen = opts.screen;
                }
                let mut events = Vec::new();
                if !step.ops.is_empty() {
                    velay_core::ops::apply_batch(&mut s.world, &step.ops)
                        .map_err(|e| anyhow::anyhow!("step {i} ops: {e}"))?;
                }
                if let Some(tap) = &step.tap {
                    let pos = tap_pos(&s.world, tap, root.as_deref(), input.screen_size())
                        .with_context(|| format!("step {i} tap"))?;
                    for phase in [PointerPhase::Down, PointerPhase::Up] {
                        let mut tick_input = input.clone();
                        tick_input.pointers.push(Pointer::at(1, PointerKind::Touch, phase, pos));
                        s.world.insert_resource(tick_input);
                        s.advance(1).with_context(|| format!("step {i} tap"))?;
                    }
                    events.extend(velay_sim::drain_events(&mut s.world));
                }
                if let Some(w) = &step.walk_to {
                    let walked = walk(s, w, &input);
                    let tick = s.world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
                    let (arrived, used, at) =
                        walked.with_context(|| format!("step {i} walk_to stopped at tick {tick}"))?;
                    tally(arrived);
                    let mut r = json!({"step": i, "tick": tick, "walk_to": w.to, "arrived": arrived, "ticks": used,
                        "at": at, "pass": arrived});
                    if !arrived {
                        r["note"] = json!(format!(
                            "did not arrive within {} ticks; physics_debug {{session, entity}} shows what blocks it",
                            w.max_ticks
                        ));
                    }
                    results.push(r);
                    events.extend(velay_sim::drain_events(&mut s.world));
                }
                s.world.insert_resource(input);
                // Properties over time (`when: any | always`) are checked after every tick.
                let timed: Vec<&Expect> = step.expect.iter().filter(|x| x.when != When::End).collect();
                let mut any_seen = vec![false; timed.len()];
                let mut always_broke: Vec<Option<(u64, Value)>> = vec![None; timed.len()];
                if timed.is_empty() {
                    let stepped = s.advance(step.ticks);
                    let tick = s.world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
                    stepped.with_context(|| format!("step {i} stopped at tick {tick}"))?;
                } else {
                    for _ in 0..step.ticks {
                        let stepped = s.advance(1);
                        let tick = s.world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
                        stepped.with_context(|| format!("step {i} stopped at tick {tick}"))?;
                        for (k, x) in timed.iter().enumerate() {
                            let (ok, actual, _) = check(&s.world, x);
                            if ok {
                                any_seen[k] = true;
                            } else if x.when == When::Always && always_broke[k].is_none() {
                                always_broke[k] = Some((tick, actual));
                            }
                        }
                    }
                }
                events.extend(velay_sim::drain_events(&mut s.world));
                sim_ms += ts.elapsed().as_secs_f64() * 1000.0;
                let tick = s.world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
                for x in step.expect.iter().filter(|x| x.when == When::End) {
                    let (pass, actual, note) = check(&s.world, x);
                    tally(pass);
                    let mut r = json!({"step": i, "tick": tick, "entity": x.entity, "component": x.component,
                        "path": x.path, "op": x.op, "expected": x.value, "actual": actual, "pass": pass});
                    if let Some(n) = note {
                        r["note"] = json!(n);
                    }
                    results.push(r);
                }
                for (k, x) in timed.iter().enumerate() {
                    let pass = match x.when {
                        When::Any => any_seen[k],
                        _ => always_broke[k].is_none(),
                    };
                    tally(pass);
                    let mut r = json!({"step": i, "tick": tick, "entity": x.entity, "component": x.component,
                        "path": x.path, "op": x.op, "expected": x.value, "when": x.when, "pass": pass});
                    if let Some((at, actual)) = &always_broke[k] {
                        r["broke_at_tick"] = json!(at);
                        r["actual"] = actual.clone();
                    }
                    if x.when == When::Any && !pass {
                        r["note"] = json!(format!("never held during the step's {} ticks", step.ticks));
                    }
                    results.push(r);
                }
                for x in &step.events {
                    let (pass, found) = match_events(&events, x);
                    tally(pass);
                    results.push(json!({"step": i, "tick": tick, "event": x, "found": found, "pass": pass}));
                }
                for e in &events {
                    *event_counts.entry(e.kind.clone()).or_default() += 1;
                }
                if opts.layout {
                    for issue in layout_issues(&s.world, root.as_deref(), opts.screen, opts.min_glyph_px) {
                        // Each problem is reported once, at the first step that shows it.
                        if seen_issues.insert((issue.kind, issue.entity)) {
                            tally(false);
                            results.push(json!({"step": i, "tick": tick, "layout": issue, "pass": false,
                                "note": "layout checks run by default; fix it, or pass layout: false with layout_reason"}));
                        }
                    }
                }
                (tick, step.capture.as_ref().map(|c| (c.clone(), s.world.clone())))
            };
            if let Some((c, world)) = frame {
                let tc = Instant::now();
                let cp = json!({"cameras": c.cameras, "width": c.width, "height": c.height});
                let (specs, w, h) = Engine::capture_params(&cp, 480, 270)?;
                let (frames, _) = self.render_world(world, &specs, w, h)?;
                for (img, _, _) in frames {
                    images.push(image_json(&png(&img)?, json!({"step": i, "tick": tick})));
                }
                capture_ms += tc.elapsed().as_secs_f64() * 1000.0;
            }
        }
        let (tick, hash) = {
            let s = lock(&cell.session);
            (s.world.resource::<Time>().map(|t| t.tick).unwrap_or(0), s.world.hash())
        };
        self.changes.notify();
        // Keep replies compact: with many assertions, list only the failures.
        if results.len() > 100 {
            results.retain(|r| r["pass"] == false);
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(json!({
            "passed": failed == 0,
            "assertions": passed + failed,
            "failed": failed,
            "results": results,
            "events": event_counts,
            "layout_checks": if opts.layout { json!(true) } else { json!({"off": opts.layout_reason}) },
            "session": session,
            "start_hash": start_hash,
            "final": {"tick": tick, "hash": hash},
            "timing": {"total_ms": round3(total_ms), "sim_ms": round3(sim_ms), "capture_ms": round3(capture_ms),
                       "overhead_ms": round3(total_ms - sim_ms - capture_ms)},
            "images": images,
        }))
    }

    pub(crate) fn record(&self, p: Value) -> Result<Value> {
        let t0 = Instant::now();
        let session = p.get("session").and_then(Value::as_str).unwrap_or("play").to_string();
        let ticks = p.get("ticks").and_then(Value::as_u64).unwrap_or(120);
        let every = p.get("every").and_then(Value::as_u64).unwrap_or((ticks / 8).max(1)).max(1);
        let frames_n = ticks / every + 1;
        if frames_n > 64 {
            bail!("ticks/every gives {frames_n} frames; at most 64 fit a contact sheet (raise every)");
        }
        let input: Option<Input> = match p.get("input") {
            Some(v) => Some(serde_json::from_value(v.clone()).context("input must be {held: [...], axes: {...}}")?),
            None => None,
        };
        if self.session_cell(&session).is_err() {
            let mut reset = json!({"session": session});
            if let Some(b) = p.get("branch") {
                reset["branch"] = b.clone();
            }
            self.sim_reset(reset)?;
        }
        let cell = self.session_cell(&session)?;
        let (specs, w, h) = Engine::capture_params(&p, 320, 180)?;
        let specs = specs.into_iter().take(1).collect::<Vec<_>>();
        // Step and clone under the session lock in short pieces; render afterwards, unlocked.
        let mut worlds: Vec<(u64, World)> = Vec::new();
        let mut done = 0;
        loop {
            let mut guard = lock(&cell.session);
            let s = &mut *guard;
            if let Some(i) = &input {
                s.world.insert_resource(i.clone());
            }
            let tick = s.world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
            worlds.push((tick, s.world.clone()));
            if done >= ticks {
                break;
            }
            let n = every.min(ticks - done);
            s.advance(n).with_context(|| format!("stopped at tick {tick}"))?;
            done += n;
        }
        self.changes.notify();
        let mut frames = Vec::new();
        let mut run = Vec::new();
        let mut ticks_seen = Vec::new();
        for (tick, world) in worlds {
            let view = Engine::views(&world, &specs)?.into_iter().next().context("no camera to record from")?;
            run.push((world, view));
            ticks_seen.push(tick);
        }
        for ((img, _), tick) in self.gpu()?.run(run, w, h)?.images.into_iter().zip(ticks_seen) {
            frames.push((img, format!("t={tick}")));
        }
        let ticks_list: Vec<String> = frames.iter().map(|f| f.1.clone()).collect();
        let columns = p.get("columns").and_then(Value::as_u64).map(|c| c as u32);
        let sheet = visual::contact_sheet(&frames, columns);
        Ok(json!({
            "session": session,
            "frames": frames.len(),
            "labels": ticks_list,
            "sheet": {"width": sheet.width(), "height": sheet.height()},
            "total_ms": round3(t0.elapsed().as_secs_f64() * 1000.0),
            "images": [image_json(&png(&sheet)?, json!({"kind": "contact_sheet"}))],
        }))
    }

    pub(crate) fn compare(&self, p: Value) -> Result<Value> {
        let project = self.project.as_ref().context("view.compare needs a project (goldens live in tests/golden/)")?;
        let name = p
            .get("golden")
            .and_then(Value::as_str)
            .context("missing golden (a name like \"courtyard\" under tests/golden/)")?;
        let path = golden_path(&project.root, name)?;
        let update = p.get("update").and_then(Value::as_bool).unwrap_or(false);
        let threshold = p.get("threshold").and_then(Value::as_u64).unwrap_or(16).min(255) as u8;
        let min_similarity = p.get("min_similarity").and_then(Value::as_f64).unwrap_or(0.99);
        let t: Target = serde_json::from_value(p.clone())?;
        let (specs, w, h) = Engine::capture_params(&p, 960, 540)?;
        let world = self.scene(&t, &specs)?;
        let (mut frames, _) = self.render_world(world, &specs[..specs.len().min(1)], w, h)?;
        let actual = frames.remove(0).0;
        let rel = path.strip_prefix(&project.root).unwrap_or(&path).display().to_string();
        if update {
            std::fs::create_dir_all(path.parent().unwrap_or(&project.root))?;
            actual.save(&path).with_context(|| format!("could not write {}", path.display()))?;
            return Ok(json!({"updated": true, "golden": rel, "width": w, "height": h}));
        }
        let golden = image::open(&path)
            .with_context(|| format!("no golden at {rel}; call view_compare with update: true to create it"))?
            .to_rgba8();
        if golden.dimensions() != actual.dimensions() {
            bail!(
                "golden {rel} is {}x{} but the capture is {w}x{h}; capture at the golden's size or update it",
                golden.width(),
                golden.height()
            );
        }
        let c = visual::compare(&actual, &golden, threshold);
        Ok(json!({
            "golden": rel,
            "similarity": (c.similarity * 1e5).round() / 1e5,
            "changed_fraction": (c.changed_fraction * 1e5).round() / 1e5,
            "pass": c.similarity >= min_similarity,
            "min_similarity": min_similarity,
            "images": [image_json(&png(&c.diff)?, json!({"kind": "diff", "note": "changed pixels in red"}))],
        }))
    }
}

/// A playtest's scripted server: rules matched in order against what the game sends.
/// `{http: "part of the url", status?: 200, body?: json or text}` answers HTTP requests;
/// `{send: "part of the text", reply: [json or text, ...]}` answers socket messages (`$cid` in a
/// reply becomes the message's `cid`, as Nakama-style protocols echo it); sockets open unless a
/// rule says `{open: false}`. Unmatched HTTP gets a 404 naming the URL, so a missing rule shows.
pub(crate) fn scripted_server(rules: Vec<Value>) -> velay_net::ScriptedNet {
    use velay_core::{NetReply, NetRequest};
    let text_of = |v: &Value| match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    velay_net::ScriptedNet::new(move |r| match r {
        NetRequest::Http { id, url, .. } => {
            match rules.iter().find(|x| x["http"].as_str().is_some_and(|part| url.contains(part))) {
                Some(rule) => vec![NetReply::Http {
                    id: id.clone(),
                    status: rule["status"].as_u64().unwrap_or(200) as u16,
                    body: if rule["body"].is_null() { String::new() } else { text_of(&rule["body"]) },
                    error: String::new(),
                    saved: String::new(),
                }],
                None => vec![NetReply::Http {
                    id: id.clone(),
                    status: 404,
                    body: String::new(),
                    error: format!("no playtest net rule matches {url}"),
                    saved: String::new(),
                }],
            }
        }
        NetRequest::Open { id, .. } => {
            if rules.iter().any(|x| x["open"] == false) {
                vec![NetReply::Closed { id: id.clone(), code: 0, reason: "refused by the playtest's net rules".into() }]
            } else {
                vec![NetReply::Opened { id: id.clone() }]
            }
        }
        NetRequest::Send { id, text } => {
            let cid = serde_json::from_str::<Value>(text)
                .ok()
                .and_then(|v| v["cid"].as_str().map(String::from))
                .unwrap_or_default();
            rules
                .iter()
                .filter(|x| x["send"].as_str().is_some_and(|part| text.contains(part)))
                .take(1)
                .flat_map(|x| x["reply"].as_array().cloned().unwrap_or_default())
                .map(|m| NetReply::Message { id: id.clone(), text: text_of(&m).replace("$cid", &cid) })
                .collect()
        }
        NetRequest::Close { id } => vec![NetReply::Closed { id: id.clone(), code: 1000, reason: String::new() }],
    })
}
