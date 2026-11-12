//! The person's side (plan: "The person's side"): the only ways an agent addresses the person,
//! and what the person's app reads.
//!
//! - `ui.say`: speak one line (the app speaks it and shows a fading subtitle).
//! - `ui.ask`: ask a question, optionally with variants built on branches and shown side by
//!   side. The person's choice is merged into the trunk and becomes approved values.
//! - `ui.answer`, `ui.tell`: the person answering, or talking (with what they point at).
//! - `ui.status`: the sphere's state (idle, listening, thinking, working, needs_you) and a quiet
//!   progress note for long jobs.
//! - `ui.feed`: everything above since a cursor, for the app and for agents catching up.
//! - `ui.demo`: ask the app to play a playtest in its preview ("Watch.").
//!
//! Anything else an agent writes goes to the history silently; speaking is a tool, so "only
//! speak when needed" holds for any agent.

use crate::engine::{Engine, lock};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

/// The sphere's state. Each looks distinct, so the AI rarely needs words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sphere {
    #[default]
    Idle,
    Listening,
    Thinking,
    Working,
    NeedsYou,
}

/// One entry of the conversation feed.
#[derive(Clone, Debug, Serialize)]
pub struct Line {
    pub seq: u64,
    /// `said` (ui.say), `asked`, `answered`, `person` (ui.tell), `note` (progress), `text`
    /// (anything else an agent wrote: history only), `demo`.
    pub kind: &'static str,
    pub text: String,
    #[serde(skip_serializing_if = "Value::is_null")]
    pub data: Value,
    /// Milliseconds since the engine started.
    pub at_ms: u64,
}

/// A variant shown side by side: the world on a branch.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variant {
    pub label: String,
    pub branch: String,
    /// Where to look from (default: the branch world's own camera).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<Value>,
    /// What the choice approves: `[{entity, component, path}]` locked once it's chosen.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locks: Vec<LockSpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LockSpec {
    pub entity: String,
    pub component: String,
    #[serde(default)]
    pub path: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Question {
    pub id: u64,
    pub question: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<Variant>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<Value>,
}

/// A playtest the app should play in its preview.
#[derive(Clone, Debug, Serialize)]
pub struct Demo {
    pub id: u64,
    pub title: String,
    pub params: Value,
}

/// The person's side of the engine.
pub struct UiState {
    seq: u64,
    pub lines: VecDeque<Line>,
    pub questions: BTreeMap<u64, Question>,
    pub sphere: Sphere,
    pub note: Option<String>,
    /// What an agent working outside the studio is doing right now, in a few plain words
    /// ("Changing the game's code: garden"), from `ui.agent`. Shown where the note is when
    /// there is no note, and said aloud in a pause when it is news (see the studio); not kept
    /// in the feed, since it changes with every tool.
    pub doing: Option<String>,
    pub demos: VecDeque<Demo>,
    /// Speech on (default): `ui.say` is spoken. Off: lines go to the history as text.
    pub speech: bool,
    started: Instant,
}

impl Default for UiState {
    fn default() -> Self {
        UiState {
            seq: 0,
            lines: VecDeque::new(),
            questions: BTreeMap::new(),
            sphere: Sphere::Idle,
            note: None,
            doing: None,
            demos: VecDeque::new(),
            speech: true,
            started: Instant::now(),
        }
    }
}

impl UiState {
    fn push(&mut self, kind: &'static str, text: impl Into<String>, data: Value) -> u64 {
        self.seq += 1;
        let at_ms = self.started.elapsed().as_millis() as u64;
        self.lines.push_back(Line { seq: self.seq, kind, text: text.into(), data, at_ms });
        while self.lines.len() > 2000 {
            self.lines.pop_front();
        }
        self.seq
    }

    /// The questions still waiting for the person.
    pub fn open(&self) -> impl Iterator<Item = &Question> {
        self.questions.values().filter(|q| q.answer.is_none())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AskParams {
    question: String,
    #[serde(default)]
    choices: Vec<String>,
    #[serde(default)]
    variants: Vec<Variant>,
    /// Wait this long (seconds, at most 600) for the answer instead of returning at once.
    #[serde(default)]
    wait_s: f64,
}

impl Engine {
    pub(crate) fn ui_call(&self, method: &str, p: Value) -> Result<Value> {
        match method {
            "ui.say" => {
                let text = p.get("text").and_then(Value::as_str).map(str::trim).unwrap_or("");
                if text.is_empty() {
                    bail!("ui.say needs text: one short line for the person");
                }
                let mut ui = lock(&self.ui);
                let seq = ui.push("said", text, Value::Null);
                let spoken = ui.speech;
                drop(ui);
                self.ui_changed.notify_all();
                Ok(json!({"seq": seq, "spoken": spoken}))
            }
            "ui.ask" => self.ui_ask(p),
            "ui.answer" => self.ui_answer(p),
            "ui.tell" => {
                let text = p.get("text").and_then(Value::as_str).unwrap_or("").trim().to_string();
                let pointing = p.get("pointing").cloned().unwrap_or(Value::Null);
                if text.is_empty() {
                    bail!("ui.tell needs text (what the person said)");
                }
                let seq = lock(&self.ui).push("person", text, pointing);
                self.ui_changed.notify_all();
                Ok(json!({"seq": seq}))
            }
            "ui.status" => {
                let mut ui = lock(&self.ui);
                if let Some(s) = p.get("state") {
                    ui.sphere = serde_json::from_value(s.clone())
                        .context("state must be idle, listening, thinking, working or needs_you")?;
                }
                if let Some(n) = p.get("note") {
                    let note = n.as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from);
                    if let Some(t) = &note
                        && ui.note.as_ref() != Some(t)
                    {
                        ui.push("note", t.clone(), Value::Null);
                    }
                    ui.note = note;
                }
                if let Some(sp) = p.get("speech").and_then(Value::as_bool) {
                    ui.speech = sp;
                }
                let r = json!({"state": ui.sphere, "note": ui.note, "doing": ui.doing, "speech": ui.speech,
                    "open_questions": ui.open().count()});
                drop(ui);
                self.ui_changed.notify_all();
                Ok(r)
            }
            "ui.feed" => {
                let since = p.get("since").and_then(Value::as_u64).unwrap_or(0);
                let ui = lock(&self.ui);
                let lines: Vec<&Line> = ui.lines.iter().filter(|l| l.seq > since).collect();
                Ok(json!({
                    "next": ui.seq, "lines": lines, "state": ui.sphere, "note": ui.note, "speech": ui.speech,
                    "questions": ui.open().collect::<Vec<_>>(),
                    "demos": ui.demos,
                }))
            }
            "ui.demo" => {
                let steps = p.get("steps").cloned().context("ui.demo needs steps (as playtest_run takes them)")?;
                let title = p.get("title").and_then(Value::as_str).unwrap_or("Watch.").to_string();
                let mut params = p.clone();
                if let Some(o) = params.as_object_mut() {
                    o.remove("title");
                }
                params["steps"] = steps;
                let mut ui = lock(&self.ui);
                ui.seq += 1;
                let id = ui.seq;
                ui.demos.push_back(Demo { id, title: title.clone(), params });
                ui.push("demo", title, json!({"demo": id}));
                drop(ui);
                self.ui_changed.notify_all();
                Ok(json!({"demo": id, "note": "the person's app plays it in its preview"}))
            }
            _ => bail!("unknown method {method:?}"),
        }
    }

    fn ui_ask(&self, p: Value) -> Result<Value> {
        let a: AskParams = serde_json::from_value(p).context(
            "ui.ask params: {question, choices?: [text], variants?: [{label, branch, camera?, locks?}], wait_s?}",
        )?;
        if a.question.trim().is_empty() {
            bail!("ui.ask needs a question");
        }
        for v in &a.variants {
            // A variant the person can't see is a guess, not a question.
            crate::engine::rd(&self.branches).get(&v.branch).with_context(|| {
                format!("variant {:?}: no branch {:?} (world_branch it and build the variant first)", v.label, v.branch)
            })?;
        }
        let id = {
            let mut ui = lock(&self.ui);
            ui.seq += 1;
            let id = ui.seq;
            ui.questions.insert(
                id,
                Question { id, question: a.question.clone(), choices: a.choices, variants: a.variants, answer: None },
            );
            ui.push("asked", a.question, json!({"question": id}));
            ui.sphere = Sphere::NeedsYou;
            id
        };
        self.ui_changed.notify_all();
        if a.wait_s <= 0.0 {
            return Ok(
                json!({"question": id, "answered": false, "note": "ui_feed shows the answer when the person gives it"}),
            );
        }
        let deadline = Instant::now() + Duration::from_secs_f64(a.wait_s.min(600.0));
        let mut ui = lock(&self.ui);
        loop {
            if let Some(ans) = ui.questions.get(&id).and_then(|q| q.answer.clone()) {
                return Ok(json!({"question": id, "answered": true, "answer": ans}));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(json!({"question": id, "answered": false,
                    "note": "no answer yet; carry on with other work and check ui_feed later"}));
            }
            ui = self.ui_changed.wait_timeout(ui, left).map(|(g, _)| g).unwrap_or_else(|e| e.into_inner().0);
        }
    }

    fn ui_answer(&self, p: Value) -> Result<Value> {
        let id = p.get("question").and_then(Value::as_u64).context("missing question (its id)")?;
        let choice = p.get("choice").cloned().context("missing choice (a label, or an index)")?;
        let q = lock(&self.ui).questions.get(&id).cloned().with_context(|| format!("no question {id}"))?;
        if q.answer.is_some() {
            bail!("question {id} is already answered");
        }
        let pick = |labels: Vec<&str>| -> Option<usize> {
            match &choice {
                Value::Number(n) => n.as_u64().map(|i| i as usize).filter(|i| *i < labels.len()),
                Value::String(s) => labels.iter().position(|l| l.eq_ignore_ascii_case(s)),
                _ => None,
            }
        };
        let mut answer = json!({"choice": choice});
        if !q.variants.is_empty() {
            let i = pick(q.variants.iter().map(|v| v.label.as_str()).collect())
                .with_context(|| format!("choice must be one of the variants' labels or indexes (question {id})"))?;
            let v = &q.variants[i];
            let others: Vec<&str> =
                q.variants.iter().filter(|o| o.label != v.label).map(|o| o.label.as_str()).collect();
            // The chosen world lands, and what it decided becomes approved.
            let merged = self.call("world.merge", json!({"name": v.branch}))?;
            let evidence =
                format!("the person chose {:?} over {} (ui.ask #{id}: {})", v.label, others.join(", "), q.question);
            let mut locked = Vec::new();
            for l in &v.locks {
                let current = self.call("world.query", json!({"entities": [l.entity], "components": ["Approved"]}))?;
                let mut locks =
                    current["entities"][0]["components"]["Approved"]["locks"].as_array().cloned().unwrap_or_default();
                locks.push(json!({"component": l.component, "path": l.path, "by": "person", "evidence": evidence,
                    "reason": format!("chosen from variants: {}", v.label)}));
                self.call(
                    "world.apply_ops",
                    json!({"author": "person", "ops": [{"op": "set", "entity": l.entity, "component": "Approved", "value": {"locks": locks}}]}),
                )?;
                locked.push(json!({"entity": l.entity, "component": l.component, "path": l.path}));
            }
            answer = json!({"choice": v.label, "variant": i, "merged": merged, "locked": locked});
        } else if !q.choices.is_empty() {
            let i = pick(q.choices.iter().map(String::as_str).collect());
            if let Some(i) = i {
                answer = json!({"choice": q.choices[i], "index": i});
            }
        }
        {
            let mut ui = lock(&self.ui);
            if let Some(qq) = ui.questions.get_mut(&id) {
                qq.answer = Some(answer.clone());
            }
            let text = answer["choice"].as_str().map(String::from).unwrap_or_else(|| choice.to_string());
            ui.push("answered", text, json!({"question": id}));
            if ui.open().count() == 0 && ui.sphere == Sphere::NeedsYou {
                ui.sphere = Sphere::Working;
            }
        }
        self.ui_changed.notify_all();
        Ok(json!({"question": id, "answer": answer}))
    }

    /// Records text an agent wrote that wasn't addressed to the person (history only).
    pub fn ui_text(&self, text: &str) {
        lock(&self.ui).push("text", text, Value::Null);
        self.ui_changed.notify_all();
    }

    /// Takes the next demonstration the app should play.
    pub fn ui_next_demo(&self) -> Option<Demo> {
        lock(&self.ui).demos.pop_front()
    }

    /// The person's side state, for the app (read it briefly).
    pub fn ui_state(&self) -> std::sync::MutexGuard<'_, UiState> {
        lock(&self.ui)
    }
}
