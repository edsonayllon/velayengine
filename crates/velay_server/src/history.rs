//! The person's history and the agent's regression hunt, over the op log:
//!
//! - `history.step` closes a step: every op since the previous step, under the request that
//!   caused it, a one-line summary, the world hash and the code snapshot (`velay_core::history`).
//! - `history.list` lists steps compactly, with a `since` cursor.
//! - `history.goto` moves the trunk (or a branch) to the world right after a step, rebuilt from
//!   the inverses stored in the log, and commits the difference as ordinary ops (so going to a
//!   step is itself in the history and can be undone or gone back from).
//! - `world.bisect` finds the first op (and step) after which a playtest fails.
//!
//! It also holds the API-layer half of approved values: parsing `override`, stamping `at`/`by`
//! on new locks from the server clock (outside the simulation), and reporting overrides.
//!
//! Why one `history.step` call rather than `begin`/`end`: an agent always knows when it has
//! finished a request, but a `begin` it forgets (or a session that dies between the two) leaves
//! a dangling range. A single call after the work, like a commit, can't be left open, and the
//! range it closes (every op since the last step) is exactly what the request changed.

use crate::engine::{BranchCell, Engine, rd, wr};
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use velay_core::history::{diff_ops, seek};
use velay_core::oplog::LogEntry;
use velay_core::{Branch, CodeSnapshot, Op, OpLog, Step, World};

// ----- approved values at the API layer -----

/// The `override: {reason}` param, if given. A reason is required: it is what the log keeps.
pub(crate) fn override_reason(p: &Value) -> Result<Option<String>> {
    let Some(v) = p.get("override").filter(|v| !v.is_null()) else { return Ok(None) };
    let obj = v.as_object().context("override must be {reason: \"why the approved value must change\"}")?;
    if let Some(k) = obj.keys().find(|k| *k != "reason") {
        bail!("override takes only {{reason}} (unknown field {k:?})");
    }
    let reason = obj.get("reason").and_then(Value::as_str).map(str::trim).unwrap_or("");
    if reason.is_empty() {
        bail!(
            "override needs a non-empty reason: override: {{reason: \"why the approved value must change\"}} (it is recorded in world_log)"
        );
    }
    Ok(Some(reason.to_string()))
}

/// Fills in `at` (the server's UTC clock) and `by` (the op's author) on `Approved` locks written
/// by these ops when they're left out. Done here, at the API layer, because worlds never read
/// the wall clock.
pub(crate) fn stamp_approvals(ops: &mut [Op], author: &str) {
    let mut now: Option<String> = None;
    for op in ops {
        let value = match op {
            Op::Spawn { components, .. } => components.get_mut("Approved"),
            Op::Set { component, value, .. } | Op::Patch { component, value, .. } if component == "Approved" => {
                Some(value)
            }
            _ => None,
        };
        let Some(locks) = value.and_then(|v| v.get_mut("locks")).and_then(Value::as_array_mut) else { continue };
        for lock in locks.iter_mut().filter_map(Value::as_object_mut) {
            if lock.get("at").and_then(Value::as_str).is_none_or(str::is_empty) {
                lock.insert("at".into(), json!(now.get_or_insert_with(utc_now).clone()));
            }
            if lock.get("by").and_then(Value::as_str).is_none_or(str::is_empty) {
                lock.insert("by".into(), json!(author));
            }
        }
    }
}

/// Adds what an override did to an `apply_ops`-style reply.
pub(crate) fn report_override(r: &mut Value, entries: &[LogEntry], reason: Option<&str>) {
    let Some(reason) = reason else { return };
    let broke: Vec<&String> = entries.iter().filter_map(|e| e.overrode.as_ref()).flat_map(|o| &o.broke).collect();
    if broke.is_empty() {
        r["note"] = json!("override was not needed: no approved value changed (nothing was recorded)");
    } else {
        r["override"] = json!({"reason": reason, "broke": broke});
    }
}

/// The current UTC time as `YYYY-MM-DDTHH:MM:SSZ`.
pub(crate) fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

// ----- code snapshots -----

/// `git rev-parse HEAD` of the project and whether its game crate has uncommitted changes.
fn git_head(root: &std::path::Path, game_dir: &std::path::Path) -> (Option<String>, bool) {
    use std::process::{Command, Stdio};
    let git = || {
        let mut c = Command::new("git");
        c.arg("-C").arg(root).env("GIT_OPTIONAL_LOCKS", "0").stdin(Stdio::null()).stderr(Stdio::null());
        c
    };
    let head = git()
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());
    let Some(head) = head else { return (None, false) };
    let dirty = game_dir.is_dir()
        && git()
            .args(["status", "--porcelain", "--"])
            .arg(game_dir)
            .output()
            .is_ok_and(|o| o.status.success() && !o.stdout.is_empty());
    (Some(head), dirty)
}

/// Whether two snapshots name the same code (git commit and hot-reload build).
fn same_code(a: &Option<CodeSnapshot>, b: &Option<CodeSnapshot>) -> bool {
    let key = |c: &Option<CodeSnapshot>| c.as_ref().map(|c| (c.git.clone(), c.build)).unwrap_or_default();
    key(a) == key(b)
}

fn describe_code(c: &Option<CodeSnapshot>) -> String {
    match c {
        None => "unknown code (no git commit, no hot-reload build)".into(),
        Some(c) => {
            let mut parts = Vec::new();
            if let Some(g) = &c.git {
                parts.push(format!("git {}{}", &g[..g.len().min(12)], if c.dirty { " (dirty)" } else { "" }));
            }
            if let Some(b) = c.build {
                parts.push(format!("hot build {b}"));
            }
            if parts.is_empty() { "the built-in game code".into() } else { parts.join(", ") }
        }
    }
}

fn step_row(s: &Step) -> Value {
    let mut v = serde_json::to_value(s).unwrap_or_default();
    v["ops"] = json!(s.first.zip(s.last).map(|(a, b)| b + 1 - a).unwrap_or(0));
    v
}

/// Whether a step changed the world or the game's code since the one before it. A question answered,
/// or a "thanks", closes a step that didn't. Uncommitted code with no build number can't be told
/// apart, so it counts as changed.
fn step_changed(steps: &[Step], s: &Step) -> bool {
    let before = steps.iter().rev().find(|b| b.id < s.id);
    let unknown = s.code.as_ref().is_some_and(|c| c.dirty && c.build.is_none());
    s.first.is_some() || unknown || before.is_none_or(|b| !same_code(&b.code, &s.code))
}

/// The step holding op `seq`.
fn step_of(steps: &[Step], seq: u64) -> Option<&Step> {
    steps.iter().find(|s| s.first.zip(s.last).is_some_and(|(a, b)| a <= seq && seq <= b))
}

static BISECT_RUNS: AtomicU64 = AtomicU64::new(0);

impl Engine {
    /// The code running now, as a step records it.
    fn code_snapshot(&self) -> Option<CodeSnapshot> {
        let build = rd(&self.code).build();
        let (git, dirty) = match &self.project {
            Some(p) => git_head(&p.root, &p.game_crate_dir()),
            None => (None, false),
        };
        let s = CodeSnapshot { git, dirty, build };
        (!s.is_empty()).then_some(s)
    }

    /// Log entries with `seq >= from` for `log`: the in-memory ones, plus (for the trunk) older
    /// ones read back from `ops.jsonl`.
    fn entries_from(&self, log: &OpLog, from: u64, trunk: bool) -> Result<Vec<LogEntry>> {
        let mem_first = log.entries.first().map(|e| e.seq).unwrap_or(log.head());
        let mut out = Vec::new();
        if trunk
            && from < mem_first
            && let Some(p) = &self.project
        {
            out = p.read_ops(from, mem_first)?;
        }
        out.extend(log.since(from).iter().cloned());
        Ok(out)
    }

    // ----- history.step / history.list -----

    pub(crate) fn history_step(&self, p: Value) -> Result<Value> {
        let text = |k: &str| p.get(k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
        let summary = text("summary")
            .context("missing summary: one line saying what changed, e.g. \"the tower is twice as tall\"")?
            .to_string();
        let request = text("request").unwrap_or("on its own").to_string();
        let author = text("author").unwrap_or("agent").to_string();
        let capture_hash = text("capture_hash").map(String::from);
        let cost = text("cost").map(String::from);
        let code = self.code_snapshot();
        let at = utc_now();
        let make = |log: &OpLog| {
            let start = log.steps.last().map(|s| s.head).unwrap_or(1);
            let head = log.head();
            let has_ops = start < head;
            Step {
                id: log.steps.last().map(|s| s.id).unwrap_or(0) + 1,
                first: has_ops.then_some(start),
                last: has_ops.then(|| head - 1),
                head,
                request: request.clone(),
                summary: summary.clone(),
                author: author.clone(),
                hash: log.world.hash(),
                capture_hash: capture_hash.clone(),
                code: code.clone(),
                cost: cost.clone(),
                at: at.clone(),
            }
        };
        let step = match p.get("branch").and_then(Value::as_str) {
            Some(b) => {
                let cell = self.branch_cell(b)?;
                let mut br = wr(&cell.branch);
                let step = make(&br.log);
                br.log.steps.push(step.clone());
                step
            }
            None => {
                let mut t = wr(&self.trunk);
                let step = make(&t);
                if let Some(project) = &self.project {
                    project.append_step(&step).context("could not save the step to .velay/steps.jsonl")?;
                }
                t.steps.push(step.clone());
                step
            }
        };
        self.log(format!("step {}: {}", step.id, step.summary));
        Ok(step_row(&step))
    }

    pub(crate) fn history_list(&self, p: Value) -> Result<Value> {
        let since = p.get("since").and_then(Value::as_u64).unwrap_or(0);
        let limit = p.get("limit").and_then(Value::as_u64).unwrap_or(20).max(1) as usize;
        let render = |log: &OpLog, trunk: bool| {
            let all: Vec<&Step> = log.steps.iter().filter(|s| s.id >= since).collect();
            let start = all.len().saturating_sub(limit);
            let next = log.steps.last().map(|s| s.id + 1).unwrap_or(1).max(since);
            let unstepped = log.head() - log.steps.last().map(|s| s.head).unwrap_or(1).min(log.head());
            let rows = all[start..].iter().map(|s| {
                let mut row = step_row(s);
                row["changed"] = json!(step_changed(&log.steps, s));
                row
            });
            let mut r = json!({
                "total": all.len(), "steps": rows.collect::<Vec<_>>(),
                "next": next, "head": log.head(), "ops_since_last_step": unstepped,
                "at": self.step_at(log, trunk),
            });
            if start > 0 {
                r["truncated"] = json!(format!("showing the last {limit} of {}; raise limit or pass since", all.len()));
            }
            r
        };
        match p.get("branch").and_then(Value::as_str) {
            Some(b) => Ok(render(&rd(&self.branch_cell(b)?.branch).log, false)),
            None => Ok(render(&rd(&self.trunk), true)),
        }
    }

    /// The step `log`'s world stands at: the one last gone to, if that was after the newest step,
    /// else the newest. Work since then doesn't move it. `None` before the first step.
    fn step_at(&self, log: &OpLog, trunk: bool) -> Option<u64> {
        let newest = log.steps.last()?;
        // An op log that can't be read back only loses the mark, not the list.
        let since = self.entries_from(log, newest.head, trunk).unwrap_or_default();
        let gone_to = since.iter().rev().find_map(|e| e.author.strip_prefix("goto:")?.parse().ok());
        // Gone back, then undone: the newest again.
        Some(gone_to.filter(|_| log.world.hash() != newest.hash).unwrap_or(newest.id))
    }

    // ----- history.goto -----

    pub(crate) fn history_goto(&self, p: Value) -> Result<Value> {
        let id = p.get("step").and_then(Value::as_u64).context("missing step (a step id from history_list)")?;
        let overriding = override_reason(&p)?;
        let author = format!("goto:{id}");
        let goto = |log: &mut OpLog, trunk: bool| -> Result<(Value, usize)> {
            let step = log.steps.iter().find(|s| s.id == id).cloned().with_context(|| {
                format!(
                    "no step {id} (steps: {}); history_list shows them",
                    match (log.steps.first(), log.steps.last()) {
                        (Some(a), Some(b)) => format!("{}..={}", a.id, b.id),
                        _ => "none yet; history_step records one".into(),
                    }
                )
            })?;
            let head = log.head();
            let entries = self.entries_from(log, step.head, trunk)?;
            let mut past = log.world.clone();
            seek(&mut past, &entries, head, step.head)
                .map_err(|e| anyhow!("can't rebuild the world at step {id}: {:#}", anyhow::Error::from(e)))?;
            let rebuilt = past.hash();
            let ops = diff_ops(&log.world, &past);
            let first = log.entries.len();
            log.commit_with(&author, &ops, overriding.as_deref()).map_err(|e| {
                anyhow!("going to step {id} was refused: {:#}; nothing was applied", anyhow::Error::from(e))
            })?;
            let hash = log.world.hash();
            let mut r = json!({
                "step": id, "summary": step.summary, "request": step.request,
                "applied": ops.len(), "head": log.head(), "hash": hash, "step_hash": step.hash,
                "hash_matches": hash == step.hash,
            });
            let mut notes = Vec::new();
            if ops.is_empty() {
                notes.push(format!("already at step {id}"));
            }
            if rebuilt != step.hash {
                notes.push(format!(
                    "the rebuilt world (hash {rebuilt}) differs from the one recorded with step {id} ({}): something changed \
                     the world outside the op log since then (a code_reload migrating it, or ops.jsonl edited by hand)",
                    step.hash
                ));
            }
            let now = self.code_snapshot();
            let code_matches = step.code.is_none() || same_code(&step.code, &now);
            r["code_matches"] = json!(code_matches);
            if !code_matches {
                notes.push(format!(
                    "the world is back at step {id}, but the code is not: the step ran with {}, the code now is {}. \
                     Check out that commit (and code_reload) to pair them again",
                    describe_code(&step.code),
                    describe_code(&now)
                ));
            }
            if let Some(c) = &step.code {
                r["code"] = json!(c);
            }
            if !notes.is_empty() {
                r["notes"] = json!(notes);
            }
            report_override(&mut r, &log.entries[first..], overriding.as_deref());
            Ok((r, first))
        };
        let r = match p.get("branch").and_then(Value::as_str) {
            Some(b) => {
                let cell = self.branch_cell(b)?;
                let mut br = wr(&cell.branch);
                goto(&mut br.log, false)?.0
            }
            None => {
                let mut t = wr(&self.trunk);
                let (r, first) = goto(&mut t, true)?;
                self.persist(&t.entries[first..])?;
                r
            }
        };
        self.changes.notify();
        Ok(r)
    }

    // ----- world.bisect -----

    /// Runs the playtest in `p` against `world` (the trunk at log head `head`) on a scratch
    /// branch and session that are removed afterwards. Returns (passed, a compact result row).
    fn bisect_test(&self, world: World, head: u64, p: &Value) -> (bool, Value) {
        let name = format!("bisect-{}", BISECT_RUNS.fetch_add(1, Ordering::Relaxed));
        let branch = Branch { name: name.clone(), base: head, log: OpLog::resume(world, head) };
        wr(&self.branches)
            .insert(name.clone(), Arc::new(BranchCell { generation: self.next_gen(), branch: RwLock::new(branch) }));
        let mut params = p.clone();
        if let Some(o) = params.as_object_mut() {
            o.remove("good");
            o.insert("branch".into(), json!(name));
            o.insert("session".into(), json!(name));
            // Captures cost GPU time on every probe and say nothing about pass or fail.
            if let Some(steps) = o.get_mut("steps").and_then(Value::as_array_mut) {
                for s in steps.iter_mut().filter_map(Value::as_object_mut) {
                    s.remove("capture");
                }
            }
        }
        let r = self.playtest(params);
        wr(&self.sessions).remove(&name);
        wr(&self.branches).remove(&name);
        let after = head.saturating_sub(1);
        match r {
            Ok(v) => {
                let passed = v["passed"] == true;
                let mut row = json!({"after_seq": after, "passed": passed, "failed": v["failed"]});
                if let Some(f) = v["results"].as_array().and_then(|a| a.iter().find(|r| r["pass"] == false)) {
                    row["first_failure"] = f.clone();
                }
                (passed, row)
            }
            Err(e) => (false, json!({"after_seq": after, "passed": false, "error": format!("{e:#}")})),
        }
    }

    pub(crate) fn bisect(&self, p: Value) -> Result<Value> {
        let steps_ok = p.get("steps").and_then(Value::as_array).is_some_and(|a| a.iter().all(Value::is_object));
        if !steps_ok {
            bail!(
                "missing steps: world_bisect takes the same steps as playtest_run ([{{ticks, input?, expect?, walk_to?}}])"
            );
        }
        if p.get("branch").is_some() {
            bail!("world_bisect searches the trunk's log (merge the branch first, then bisect)");
        }
        let good = match p.get("good") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_u64().context("good must be an op seq after which the playtest passed")?),
        };
        // A snapshot of the trunk; the search runs on copies, never on the trunk itself.
        let (world, head, entries, steps) = {
            let t = rd(&self.trunk);
            (t.world.clone(), t.head(), self.entries_from(&t, 1, true)?, t.steps.clone())
        };
        // The earliest head the log can rebuild: the start of the unbroken run of entries
        // ending at the head.
        let mut earliest = head;
        for e in entries.iter().rev() {
            if e.seq + 1 != earliest {
                break;
            }
            earliest = e.seq;
        }
        let entries: Vec<LogEntry> = entries.into_iter().filter(|e| e.seq >= earliest).collect();
        let mut tested = Vec::new();
        let probe = |w: World, h: u64, tested: &mut Vec<Value>| {
            let (pass, row) = self.bisect_test(w, h, &p);
            tested.push(row);
            pass
        };
        let finish = |mut r: Value, tested: Vec<Value>| {
            r["tested"] = json!(tested.len());
            r["results"] = json!(tested);
            r["head"] = json!(head);
            Ok(r)
        };

        if probe(world.clone(), head, &mut tested) {
            return finish(
                json!({"nothing_to_bisect": true, "note": format!(
                    "the playtest passes at the head (after op {}); nothing to bisect", head.saturating_sub(1))}),
                tested,
            );
        }
        let mut cursor = world;
        let mut at = head;
        let move_to = |cursor: &mut World, at: &mut u64, h: u64| -> Result<()> {
            seek(cursor, &entries, *at, h)
                .map_err(|e| anyhow!("can't rebuild the trunk after op {}: {:#}", h - 1, anyhow::Error::from(e)))?;
            *at = h;
            Ok(())
        };
        let code_now = self.code_snapshot();
        let code_hint = || {
            format!(
                "every probe runs the code running now ({}); if the code changed, the bug may be in the code rather than the world",
                describe_code(&code_now)
            )
        };

        // Find a passing head: the given one, or galloping back from the head (1, 2, 4, … ops),
        // which finds the most recent regression without replaying the whole history.
        let (mut lo, mut hi) = match good {
            Some(g) => {
                let h = g + 1;
                if h < earliest || h >= head {
                    bail!(
                        "good must be an op seq from {} to {} (the log can rebuild the trunk after op {} at the earliest)",
                        earliest.saturating_sub(1),
                        head.saturating_sub(2),
                        earliest.saturating_sub(1)
                    );
                }
                move_to(&mut cursor, &mut at, h)?;
                if !probe(cursor.clone(), h, &mut tested) {
                    return finish(
                        json!({"first_bad": null, "good_fails": true, "note": format!(
                            "the playtest fails after op {g} too, which was given as good; pass an earlier good, or leave it out to search back"),
                            "code_note": code_hint()}),
                        tested,
                    );
                }
                (h, head)
            }
            None => {
                let mut back = 1u64;
                let mut hi = head;
                loop {
                    let h = head.saturating_sub(back).max(earliest);
                    move_to(&mut cursor, &mut at, h)?;
                    if probe(cursor.clone(), h, &mut tested) {
                        break (h, hi);
                    }
                    hi = h;
                    if h == earliest {
                        return finish(
                            json!({"first_bad": null, "fails_at_earliest": true, "earliest_seq": earliest.saturating_sub(1),
                                "note": format!(
                                    "the playtest fails at every world tried, back to the earliest the log can rebuild (after op {}, \
                                     before any logged op if 0); nothing in the op log made it pass", earliest.saturating_sub(1)),
                                "code_note": code_hint()}),
                            tested,
                        );
                    }
                    back *= 2;
                }
            }
        };
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            move_to(&mut cursor, &mut at, mid)?;
            if probe(cursor.clone(), mid, &mut tested) {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let seq = hi - 1;
        let entry = entries.iter().find(|e| e.seq == seq);
        let mut first_bad =
            json!({"seq": seq, "author": entry.map(|e| e.author.clone()), "op": entry.map(|e| e.op.clone())});
        let mut r = json!({"last_good": lo - 1});
        if let Some(step) = step_of(&steps, seq) {
            first_bad["step"] =
                json!({"id": step.id, "request": step.request, "summary": step.summary, "author": step.author});
            let prev = steps.iter().rev().find(|s| s.id < step.id);
            if let Some(prev) = prev
                && !same_code(&prev.code, &step.code)
            {
                first_bad["step"]["code_changed"] = json!({"from": prev.code, "to": step.code});
                r["code_note"] = json!(format!(
                    "the first bad step (step {}) also changed the game code ({} -> {}); the probes replayed worlds with the \
                     code running now, so check that change too",
                    step.id,
                    describe_code(&prev.code),
                    describe_code(&step.code)
                ));
            }
        } else if !steps.is_empty() {
            r["step_note"] = json!(format!("op {seq} is after the last step (not in a step yet)"));
        }
        r["first_bad"] = first_bad;
        finish(r, tested)
    }
}

impl Engine {
    /// `history.timelapse`: "show me how we got here". Every step's world rebuilt from the op
    /// log and rendered as one contact sheet, each frame labelled with its step.
    pub(crate) fn timelapse(&self, p: Value) -> Result<Value> {
        let width = p.get("width").and_then(Value::as_u64).unwrap_or(320).clamp(64, 1280) as u32;
        let height = p.get("height").and_then(Value::as_u64).unwrap_or(180).clamp(36, 720) as u32;
        let last = p.get("last").and_then(Value::as_u64).unwrap_or(24).clamp(1, 64) as usize;
        let (worlds, total) = {
            let log = rd(&self.trunk);
            if log.steps.is_empty() {
                anyhow::bail!("no steps yet: history_step records one after each finished request");
            }
            let head = log.head();
            let changed = log.steps.iter().rev().filter(|s| step_changed(&log.steps, s));
            let mut picked: Vec<_> = changed.take(last).cloned().collect();
            picked.reverse();
            let mut worlds = Vec::new();
            for step in &picked {
                let entries = self.entries_from(&log, step.head, true)?;
                let mut past = log.world.clone();
                seek(&mut past, &entries, head, step.head)
                    .map_err(|e| anyhow!("can't rebuild step {}: {:#}", step.id, anyhow::Error::from(e)))?;
                worlds.push((format!("#{} {}", step.id, step.summary), past));
            }
            (worlds, log.steps.len())
        };
        let mut frames = Vec::new();
        for (label, world) in worlds {
            let (mut imgs, _) = self.render_world(world, &[], width, height)?;
            frames.push((imgs.remove(0).0, label));
        }
        let sheet = crate::visual::contact_sheet(&frames, p.get("columns").and_then(Value::as_u64).map(|c| c as u32));
        Ok(json!({
            "steps": frames.len(), "of": total,
            "labels": frames.iter().map(|f| f.1.clone()).collect::<Vec<_>>(),
            "images": [crate::engine::image_json(&crate::engine::png(&sheet)?, json!({"kind": "timelapse"}))],
        }))
    }
}
