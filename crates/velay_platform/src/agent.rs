//! The credits path's agent proxy (`POST /v1/agent/messages`): Velay's own
//! agent sends Claude Messages API requests here instead of to Anthropic, so Velay's API key
//! stays on Velay's servers and every turn is metered against the person's credits.
//!
//! Per request: check the model and cap `max_tokens`, reserve credits at an upper-bound estimate,
//! forward to Anthropic ([`Upstream`]), then commit at the usage the API reports (input, cache
//! writes, cache reads, output) times the list price plus Velay's margin, or refund on failure.
//! The reply is the Messages API response with a `velay` field: `{cost_cents, reservation}`.
//!
//! With `stream: true` ([`proxy_stream`]) the Messages API's server-sent events pass through as
//! they arrive, followed by one `velay` event with the same fields. Which attempts are charged is
//! the same either way ([`AgentPrices::billable_cents`]).

use crate::ledger::Meter;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::BufRead;

/// Refusal categories Anthropic bills even before any output (`stop_details.category`). Every
/// other refusal before output is free, so the person isn't charged for it either.
const BILLED_REFUSALS: [&str; 3] = ["bio", "frontier_llm", "reasoning_extraction"];

/// List prices in US dollars per million tokens.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelPrice {
    pub input: f64,
    pub output: f64,
    /// Cache reads.
    pub cache_read: f64,
    /// Cache writes (5-minute TTL): 1.25x input.
    pub cache_write: f64,
}

/// What the proxy charges and allows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentPrices {
    /// Models the proxy serves, with their list prices.
    pub models: BTreeMap<String, ModelPrice>,
    /// Velay's margin on top of list price, as a fraction (0.1 = 10%). Defaults to 0 until the
    /// hosting costs are known.
    pub margin: f64,
    /// The most output tokens one turn may ask for (and reserve).
    pub max_tokens_cap: u32,
}

impl Default for AgentPrices {
    fn default() -> Self {
        let mut models = BTreeMap::new();
        // Anthropic list prices (cached 2026-10-06). Cache writes are 1.25x input, as for the rest.
        models.insert(
            "claude-fable-5-1".into(),
            ModelPrice { input: 10.0, output: 50.0, cache_read: 0.25, cache_write: 12.5 },
        );
        models.insert(
            "claude-opus-5-5".into(),
            ModelPrice { input: 4.0, output: 20.0, cache_read: 0.20, cache_write: 5.0 },
        );
        models.insert(
            "claude-sonnet-5-5".into(),
            ModelPrice { input: 2.0, output: 10.0, cache_read: 0.20, cache_write: 2.5 },
        );
        models.insert(
            "claude-haiku-5-5".into(),
            ModelPrice { input: 0.10, output: 0.50, cache_read: 0.01, cache_write: 0.125 },
        );
        AgentPrices { models, margin: 0.0, max_tokens_cap: 32_000 }
    }
}

impl AgentPrices {
    /// The cost in US cents (rounded up) of a response's reported usage on `model`.
    pub fn cost_cents(&self, model: &str, usage: &Value) -> Result<u32> {
        Ok(self.to_cents(self.list_usd(model, usage)?))
    }

    fn list_usd(&self, model: &str, usage: &Value) -> Result<f64> {
        let p = self.models.get(model).with_context(|| format!("no price for model {model:?}"))?;
        let n = |k: &str| usage.get(k).and_then(Value::as_u64).unwrap_or(0) as f64;
        Ok((n("input_tokens") * p.input
            + n("cache_creation_input_tokens") * p.cache_write
            + n("cache_read_input_tokens") * p.cache_read
            + n("output_tokens") * p.output)
            / 1_000_000.0)
    }

    fn to_cents(&self, usd: f64) -> u32 {
        (usd * (1.0 + self.margin.max(0.0)) * 100.0).ceil() as u32
    }

    /// What a finished response costs the person, following how Anthropic bills it.
    ///
    /// With fallbacks, `usage.iterations` is the per-attempt record and top-level `usage` covers
    /// only the last attempt, so each attempt is priced at the model that ran it. An attempt that
    /// declined before any output is free unless its category is billed; only the last attempt's
    /// category is reported, so an earlier one is treated as free (Velay absorbs the rare billed
    /// case rather than guessing against the person). A model with no listed price, such as a
    /// fallback model outside the served set, is priced as `requested`.
    pub fn billable_cents(&self, requested: &str, resp: &Value) -> Result<u32> {
        let usage = resp.get("usage").unwrap_or(&Value::Null);
        let priced = |m: Option<&str>| m.filter(|m| self.models.contains_key(*m)).unwrap_or(requested).to_string();
        let refused_free = resp["stop_reason"] == "refusal"
            && !resp["stop_details"]["category"].as_str().is_some_and(|c| BILLED_REFUSALS.contains(&c));
        let has_output = |u: &Value| u["output_tokens"].as_u64().unwrap_or(0) > 0;
        let usd = match usage["iterations"].as_array().filter(|l| !l.is_empty()) {
            Some(list) => {
                let mut sum = 0.0;
                for (i, attempt) in list.iter().enumerate() {
                    if has_output(attempt) || (i + 1 == list.len() && !refused_free) {
                        sum += self.list_usd(&priced(attempt["model"].as_str()), attempt)?;
                    }
                }
                sum
            }
            None if refused_free && !has_output(usage) => 0.0,
            None => self.list_usd(&priced(resp["model"].as_str()), usage)?,
        };
        Ok(self.to_cents(usd))
    }

    /// An upper bound for a request before it runs: every input byte as a token (a generous
    /// over-count) plus all of `max_tokens` as output.
    pub fn estimate_cents(&self, model: &str, body: &Value) -> Result<u32> {
        let input_bytes = body.get("messages").map(|m| m.to_string().len()).unwrap_or(0)
            + body.get("system").map(|s| s.to_string().len()).unwrap_or(0)
            + body.get("tools").map(|t| t.to_string().len()).unwrap_or(0);
        let max = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(0);
        self.cost_cents(model, &json!({"input_tokens": input_bytes, "output_tokens": max}))
    }
}

/// One server-sent event.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SseFrame {
    /// The `event:` line (empty if there was none).
    pub event: String,
    /// The `data:` lines, joined.
    pub data: String,
}

impl SseFrame {
    /// A frame carrying `data` as JSON.
    pub fn json(event: &str, data: &Value) -> SseFrame {
        SseFrame { event: event.into(), data: data.to_string() }
    }

    /// The frame as bytes on the wire.
    pub fn wire(&self) -> String {
        format!("event: {}\ndata: {}\n\n", self.event, self.data)
    }
}

/// Reads server-sent events until the stream ends or `sink` returns false.
pub fn read_sse(reader: impl BufRead, sink: &mut dyn FnMut(SseFrame) -> bool) -> Result<()> {
    let mut frame = SseFrame::default();
    for line in reader.lines() {
        let line = line.context("the event stream broke")?;
        if line.is_empty() {
            if !frame.data.is_empty() && !sink(std::mem::take(&mut frame)) {
                return Ok(());
            }
            frame = SseFrame::default();
        } else if let Some(v) = line.strip_prefix("event:") {
            frame.event = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("data:") {
            if !frame.data.is_empty() {
                frame.data.push('\n');
            }
            frame.data.push_str(v.strip_prefix(' ').unwrap_or(v));
        }
    }
    Ok(())
}

/// Builds the complete Messages API response from its events, for the agent loop (which needs
/// the whole turn) and the proxy's meter (which needs the final usage).
#[derive(Debug, Default)]
pub struct StreamCollector {
    message: Option<Value>,
    blocks: Vec<Value>,
    partial_json: BTreeMap<usize, String>,
    velay: Option<Value>,
    error: Option<String>,
    stopped: bool,
}

impl StreamCollector {
    /// Takes in one event.
    pub fn push(&mut self, frame: &SseFrame) -> Result<()> {
        let v: Value = serde_json::from_str(&frame.data).context("an event isn't JSON")?;
        let kind = if frame.event.is_empty() { v["type"].as_str().unwrap_or("") } else { frame.event.as_str() };
        let index = v["index"].as_u64().unwrap_or(0) as usize;
        match kind {
            "message_start" => self.message = Some(v["message"].clone()),
            "content_block_start" => {
                if self.blocks.len() <= index {
                    self.blocks.resize(index + 1, Value::Null);
                }
                self.blocks[index] = v["content_block"].clone();
                // A fallback block marks a switch: the model after it wrote the message.
                if v["content_block"]["type"] == "fallback"
                    && let (Some(m), Some(to)) = (self.message.as_mut(), v["content_block"]["to"]["model"].as_str())
                {
                    m["model"] = json!(to);
                }
            }
            "content_block_delta" => {
                let d = &v["delta"];
                let append = |block: &mut Value, key: &str, field: &str| {
                    let text = block[key].as_str().unwrap_or("").to_string() + d[field].as_str().unwrap_or("");
                    block[key] = json!(text);
                };
                match (d["type"].as_str().unwrap_or(""), self.blocks.get_mut(index)) {
                    ("input_json_delta", _) => {
                        self.partial_json.entry(index).or_default().push_str(d["partial_json"].as_str().unwrap_or(""));
                    }
                    ("text_delta", Some(b)) => append(b, "text", "text"),
                    ("thinking_delta", Some(b)) => append(b, "thinking", "thinking"),
                    ("signature_delta", Some(b)) => append(b, "signature", "signature"),
                    _ => {}
                }
            }
            "content_block_stop" => {
                if let (Some(text), Some(b)) = (self.partial_json.remove(&index), self.blocks.get_mut(index))
                    && !text.is_empty()
                {
                    b["input"] = serde_json::from_str(&text).context("a tool's input isn't JSON")?;
                }
            }
            "message_delta" => {
                if let Some(m) = self.message.as_mut() {
                    for key in ["stop_reason", "stop_sequence", "stop_details"] {
                        if let Some(x) = v["delta"].get(key) {
                            m[key] = x.clone();
                        }
                    }
                    // Counts in the delta are cumulative, so they replace those from the start.
                    for (k, x) in v["usage"].as_object().into_iter().flatten() {
                        if !x.is_null() {
                            m["usage"][k] = x.clone();
                        }
                    }
                }
            }
            "message_stop" => self.stopped = true,
            "velay" => self.velay = Some(v),
            "error" => {
                let text = v["error"]["message"].as_str().or(v["message"].as_str()).unwrap_or("the stream failed");
                self.error = Some(text.to_string());
            }
            _ => {}
        }
        Ok(())
    }

    /// The stream reported an error.
    pub fn failed(&self) -> bool {
        self.error.is_some()
    }

    /// The whole message has arrived.
    pub fn complete(&self) -> bool {
        self.stopped
    }

    /// The message so far, or none before `message_start`.
    fn snapshot(&self) -> Option<Value> {
        let mut m = self.message.clone()?;
        m["content"] = Value::Array(self.blocks.clone());
        if let Some(v) = &self.velay {
            m["velay"] = v.clone();
        }
        Some(m)
    }

    /// The finished response, in the shape a non-streaming request returns.
    ///
    /// After a fallback partway through the output, the thinking and tool calls before the last
    /// `fallback` block belong to the abandoned attempt: they're dropped so they're neither run
    /// nor sent back on the next turn, which the API would reject.
    pub fn finish(self) -> Result<Value> {
        if let Some(e) = &self.error {
            bail!("{e}");
        }
        if !self.stopped {
            bail!("the response ended before it was complete");
        }
        let mut m = self.snapshot().context("the response ended before it started")?;
        let blocks = m["content"].as_array().cloned().unwrap_or_default();
        if let Some(last) = blocks.iter().rposition(|b| b["type"] == "fallback") {
            let abandoned = ["thinking", "redacted_thinking", "tool_use"];
            let kept = blocks
                .iter()
                .enumerate()
                .filter(|(i, b)| *i >= last || !abandoned.contains(&b["type"].as_str().unwrap_or("")));
            m["content"] = Value::Array(kept.map(|(_, b)| b.clone()).collect());
        }
        Ok(m)
    }
}

/// Plays a whole response as the events a stream would have sent.
fn replay_message(message: &Value, sink: &mut dyn FnMut(SseFrame) -> bool) {
    let mut start = message.clone();
    start["content"] = json!([]);
    let mut events = vec![SseFrame::json("message_start", &json!({"type": "message_start", "message": start}))];
    for (index, b) in message["content"].as_array().into_iter().flatten().enumerate() {
        let (first, deltas) = match b["type"].as_str() {
            Some("text") => {
                (json!({"type": "text", "text": ""}), vec![json!({"type": "text_delta", "text": b["text"]})])
            }
            Some("thinking") => (
                json!({"type": "thinking", "thinking": "", "signature": ""}),
                vec![
                    json!({"type": "thinking_delta", "thinking": b["thinking"]}),
                    json!({"type": "signature_delta", "signature": b["signature"]}),
                ],
            ),
            Some("tool_use") => {
                let mut open = b.clone();
                open["input"] = json!({});
                (open, vec![json!({"type": "input_json_delta", "partial_json": b["input"].to_string()})])
            }
            _ => (b.clone(), Vec::new()),
        };
        events.push(SseFrame::json(
            "content_block_start",
            &json!({"type": "content_block_start", "index": index, "content_block": first}),
        ));
        for delta in deltas {
            events.push(SseFrame::json(
                "content_block_delta",
                &json!({"type": "content_block_delta", "index": index, "delta": delta}),
            ));
        }
        events.push(SseFrame::json("content_block_stop", &json!({"type": "content_block_stop", "index": index})));
    }
    let delta = json!({"stop_reason": message["stop_reason"], "stop_details": message["stop_details"]});
    events.push(SseFrame::json(
        "message_delta",
        &json!({"type": "message_delta", "delta": delta, "usage": message["usage"]}),
    ));
    events.push(SseFrame::json("message_stop", &json!({"type": "message_stop"})));
    for e in events {
        if !sink(e) {
            return;
        }
    }
}

/// Where the proxy sends requests: Anthropic's Messages API with Velay's key, or a test double.
pub trait Upstream: Send + Sync {
    /// Sends a Messages API request body; returns the response body.
    fn messages(&self, body: &Value) -> Result<Value>;

    /// Sends a streaming request, passing each event to `sink` until it returns false. By
    /// default this asks for the whole response and replays it as events.
    fn messages_stream(&self, body: &Value, sink: &mut dyn FnMut(SseFrame) -> bool) -> Result<()> {
        let mut whole = body.clone();
        if let Some(o) = whole.as_object_mut() {
            o.remove("stream");
        }
        replay_message(&self.messages(&whole)?, sink);
        Ok(())
    }
}

/// Checks the model and caps `max_tokens`; returns the requested model.
fn validate(body: &mut Value, prices: &AgentPrices) -> Result<String> {
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    if !prices.models.contains_key(&model) {
        bail!(
            "model {model:?} isn't served on Velay credits (served: {})",
            prices.models.keys().cloned().collect::<Vec<_>>().join(", ")
        );
    }
    let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(0);
    if asked == 0 {
        bail!("max_tokens is required");
    }
    if asked > prices.max_tokens_cap as u64 {
        body["max_tokens"] = json!(prices.max_tokens_cap);
    }
    Ok(model)
}

/// The ledger never charges more than was held, so this reports what was actually charged.
fn receipt(cost: u32, r: &crate::ledger::Reservation) -> Value {
    json!({"cost_cents": cost.min(r.cents), "usage_cents": cost, "reserved_cents": r.cents, "reservation": r.id})
}

/// Serves one `stream: true` request. Each event goes to `write` as it arrives (false means the
/// client left), then a final `velay` event with the charge.
///
/// Before the first event, errors return `Err` so the server can answer with a plain status. An
/// upstream failure or an `error` event refunds, as the non-streaming path does. If the client
/// leaves partway, the tokens it asked for were still generated, so it pays for the usage
/// reported so far.
pub fn proxy_stream(
    mut body: Value,
    meter: &dyn Meter,
    upstream: &dyn Upstream,
    prices: &AgentPrices,
    write: &mut dyn FnMut(&[u8]) -> bool,
) -> Result<()> {
    let model = validate(&mut body, prices)?;
    body["stream"] = json!(true);
    let est = prices.estimate_cents(&model, &body)?;
    let r = meter.reserve("agent.messages", est.max(1))?;
    let mut collected = StreamCollector::default();
    let mut gone = false;
    let result = upstream.messages_stream(&body, &mut |frame| {
        // A frame the meter can't read is still the client's to see.
        let _ = collected.push(&frame);
        if !write(frame.wire().as_bytes()) {
            gone = true;
            return false;
        }
        !collected.failed()
    });
    if let Err(e) = result {
        meter.refund(&r)?;
        return Err(e.context("the Claude API request failed; nothing was charged"));
    }
    if collected.failed() {
        meter.refund(&r)?; // the client has already seen the error event
        return Ok(());
    }
    if !gone && !collected.complete() {
        meter.refund(&r)?;
        bail!("the Claude API response ended early; nothing was charged");
    }
    let Some(so_far) = collected.snapshot() else {
        meter.refund(&r)?;
        return Ok(());
    };
    let cost = prices.billable_cents(&model, &so_far)?;
    meter.commit(&r, cost)?;
    if !gone {
        write(SseFrame::json("velay", &receipt(cost, &r)).wire().as_bytes());
    }
    Ok(())
}

/// Serves one `/v1/agent/messages` request: validate, reserve, forward, commit or refund.
pub fn proxy_messages(
    mut body: Value,
    meter: &dyn Meter,
    upstream: &dyn Upstream,
    prices: &AgentPrices,
) -> Result<Value> {
    let model = validate(&mut body, prices)?;
    let est = prices.estimate_cents(&model, &body)?;
    let r = meter.reserve("agent.messages", est.max(1))?;
    let resp = match upstream.messages(&body) {
        Ok(v) => v,
        Err(e) => {
            meter.refund(&r)?;
            return Err(e.context("the Claude API request failed; nothing was charged"));
        }
    };
    let cost = prices.billable_cents(&model, &resp)?;
    meter.commit(&r, cost)?;
    let mut out = resp;
    out["velay"] = receipt(cost, &r);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::Reservation;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Book {
        log: Mutex<Vec<String>>,
    }
    impl Meter for Book {
        fn reserve(&self, op: &str, est_cents: u32) -> Result<Reservation> {
            self.log.lock().unwrap().push(format!("reserve {op} {est_cents}"));
            Ok(Reservation { id: "r1".into(), op: op.into(), cents: est_cents, metered: true })
        }
        fn commit(&self, _r: &Reservation, actual_cents: u32) -> Result<()> {
            self.log.lock().unwrap().push(format!("commit {actual_cents}"));
            Ok(())
        }
        fn refund(&self, _r: &Reservation) -> Result<()> {
            self.log.lock().unwrap().push("refund".into());
            Ok(())
        }
    }

    struct Fixed(Result<Value, String>, Mutex<Option<Value>>);
    impl Upstream for Fixed {
        fn messages(&self, body: &Value) -> Result<Value> {
            *self.1.lock().unwrap() = Some(body.clone());
            self.0.clone().map_err(|e| anyhow::anyhow!(e))
        }
    }

    #[test]
    fn a_turn_is_reserved_forwarded_and_charged_at_reported_usage() {
        let book = Book::default();
        let up = Fixed(
            Ok(json!({"model": "claude-opus-5-5", "stop_reason": "end_turn", "content": [],
                "usage": {"input_tokens": 100_000, "output_tokens": 10_000, "cache_read_input_tokens": 200_000}})),
            Mutex::new(None),
        );
        let prices = AgentPrices { margin: 0.10, ..Default::default() };
        let body =
            json!({"model": "claude-opus-5-5", "max_tokens": 100_000, "messages": [{"role": "user", "content": "hi"}]});
        let out = proxy_messages(body, &book, &up, &prices).unwrap();
        // 0.1M x $4 + 0.01M x $20 + 0.2M x $0.20 = $0.64, plus 10% = 70.4 -> 71 cents.
        assert_eq!(out["velay"]["cost_cents"], 71);
        assert_eq!(up.1.lock().unwrap().as_ref().unwrap()["max_tokens"], 32_000, "capped");
        let log = book.log.lock().unwrap();
        assert!(log[0].starts_with("reserve agent.messages "), "{log:?}");
        assert_eq!(log[1], "commit 71");
    }

    /// An upstream that plays scripted frames, then optionally breaks.
    struct Script(Vec<SseFrame>, Option<&'static str>);
    impl Upstream for Script {
        fn messages(&self, _body: &Value) -> Result<Value> {
            bail!("streaming only")
        }
        fn messages_stream(&self, _body: &Value, sink: &mut dyn FnMut(SseFrame) -> bool) -> Result<()> {
            for f in &self.0 {
                if !sink(f.clone()) {
                    return Ok(());
                }
            }
            match self.1 {
                Some(e) => bail!("{e}"),
                None => Ok(()),
            }
        }
    }

    fn start(input: u64) -> SseFrame {
        SseFrame::json(
            "message_start",
            &json!({"type": "message_start", "message": {"model": "claude-opus-5-5", "role": "assistant", "content": [], "usage": {"input_tokens": input, "output_tokens": 1}}}),
        )
    }
    fn text(i: usize, t: &str) -> [SseFrame; 3] {
        [
            SseFrame::json("content_block_start", &json!({"index": i, "content_block": {"type": "text", "text": ""}})),
            SseFrame::json("content_block_delta", &json!({"index": i, "delta": {"type": "text_delta", "text": t}})),
            SseFrame::json("content_block_stop", &json!({"index": i})),
        ]
    }
    fn end(output: u64) -> [SseFrame; 2] {
        [
            SseFrame::json(
                "message_delta",
                &json!({"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": output}}),
            ),
            SseFrame::json("message_stop", &json!({})),
        ]
    }
    const BODY: fn() -> Value = || json!({"model": "claude-opus-5-5", "max_tokens": 32_000, "messages": []});

    fn run(up: &Script, book: &Book, stop_after: Option<usize>) -> (Result<()>, Vec<String>) {
        let mut wire = Vec::new();
        let r = proxy_stream(BODY(), book, up, &AgentPrices::default(), &mut |b| {
            if stop_after.is_some_and(|n| wire.len() >= n) {
                return false;
            }
            wire.push(String::from_utf8(b.to_vec()).unwrap());
            true
        });
        (r, wire)
    }

    #[test]
    fn a_stream_passes_through_and_is_charged_at_its_final_usage() {
        let book = Book::default();
        let mut frames = vec![start(100_000)];
        frames.extend(text(0, "hello"));
        frames.extend(end(10_000));
        let (r, wire) = run(&Script(frames.clone(), None), &book, None);
        r.unwrap();
        // Every event, in order, then the receipt: 0.1M x $4 + 0.01M x $20 = 60 cents.
        assert_eq!(wire.len(), frames.len() + 1);
        assert_eq!(wire[1], frames[1].wire());
        assert!(
            wire.last().unwrap().starts_with("event: velay\n") && wire.last().unwrap().contains("\"cost_cents\":60")
        );
        assert_eq!(book.log.lock().unwrap().last().unwrap(), "commit 60");

        // A client rebuilds the same message from the wire.
        let mut c = StreamCollector::default();
        read_sse(wire.concat().as_bytes(), &mut |f| {
            c.push(&f).unwrap();
            true
        })
        .unwrap();
        let m = c.finish().unwrap();
        assert_eq!(m["content"][0]["text"], "hello");
        assert_eq!(m["usage"]["output_tokens"], 10_000);
        assert_eq!(m["velay"]["cost_cents"], 60);
    }

    #[test]
    fn stream_failures_refund_and_a_departed_client_pays_for_what_was_generated() {
        // An error event reaches the client, and nothing is charged.
        let book = Book::default();
        let error = SseFrame::json(
            "error",
            &json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}),
        );
        let (r, wire) = run(&Script(vec![start(1000), error.clone()], None), &book, None);
        r.unwrap();
        assert_eq!(wire.last().unwrap(), &error.wire());
        assert_eq!(book.log.lock().unwrap().last().unwrap(), "refund");

        // The connection to Anthropic breaks.
        let book = Book::default();
        let (r, _) = run(&Script(vec![start(1000)], Some("reset")), &book, None);
        assert!(format!("{:#}", r.unwrap_err()).contains("nothing was charged"));
        assert_eq!(book.log.lock().unwrap().last().unwrap(), "refund");

        // It stops cleanly but never finished.
        let book = Book::default();
        let (r, _) = run(&Script(vec![start(1000)], None), &book, None);
        assert!(r.is_err());
        assert_eq!(book.log.lock().unwrap().last().unwrap(), "refund");

        // The client leaves after the start: it pays for the reported input (100k x $4 = 40c).
        let book = Book::default();
        let mut frames = vec![start(100_000)];
        frames.extend(text(0, "never read"));
        let (r, wire) = run(&Script(frames, None), &book, Some(1));
        r.unwrap();
        assert_eq!(wire.len(), 1);
        assert_eq!(book.log.lock().unwrap().last().unwrap(), "commit 41");
    }

    #[test]
    fn billing_follows_the_attempts_that_anthropic_bills() {
        let p = AgentPrices::default();
        let opus = "claude-opus-5-5";
        let attempt = |kind: &str, model: &str, input: u64, output: u64| json!({"type": kind, "model": model, "input_tokens": input, "output_tokens": output});
        // A decline before output is free; the fallback is charged at its own model's price.
        let r = json!({"model": "claude-sonnet-5-5", "stop_reason": "end_turn", "usage": {
            "input_tokens": 100_000, "output_tokens": 0, "iterations": [
                attempt("message", opus, 100_000, 0), attempt("fallback_message", "claude-sonnet-5-5", 100_000, 0)]}});
        assert_eq!(p.billable_cents(opus, &r).unwrap(), 20, "only 0.1M x $2");

        // A decline partway through is charged as well as the fallback.
        let r = json!({"model": "claude-sonnet-5-5", "stop_reason": "end_turn", "usage": {"iterations": [
            attempt("message", opus, 100_000, 1000), attempt("fallback_message", "claude-sonnet-5-5", 100_000, 1000)]}});
        assert_eq!(p.billable_cents(opus, &r).unwrap(), 40 + 2 + 20 + 1);

        // A fallback model off the price list is charged as the requested model.
        let r = json!({"model": "claude-opus-5", "stop_reason": "end_turn", "usage": {"iterations": [
            attempt("fallback_message", "claude-opus-5", 100_000, 0)]}});
        assert_eq!(p.billable_cents(opus, &r).unwrap(), 40);

        // A refusal before output: free, unless Anthropic bills its category.
        let refused = |category: Value| {
            json!({"model": opus, "stop_reason": "refusal", "stop_details": {"category": category},
                "usage": {"input_tokens": 100_000, "output_tokens": 0}})
        };
        assert_eq!(p.billable_cents(opus, &refused(json!("cyber"))).unwrap(), 0);
        assert_eq!(p.billable_cents(opus, &refused(Value::Null)).unwrap(), 0);
        assert_eq!(p.billable_cents(opus, &refused(json!("bio"))).unwrap(), 40);
    }

    #[test]
    fn a_mid_output_fallback_drops_the_abandoned_attempts_work() {
        let mut c = StreamCollector::default();
        let frames = [
            start(10),
            SseFrame::json(
                "content_block_start",
                &json!({"index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
            ),
            SseFrame::json(
                "content_block_start",
                &json!({"index": 1, "content_block": {"type": "text", "text": "kept"}}),
            ),
            SseFrame::json(
                "content_block_start",
                &json!({"index": 2, "content_block": {"type": "tool_use", "id": "t1", "name": "x", "input": {}}}),
            ),
            SseFrame::json(
                "content_block_start",
                &json!({"index": 3, "content_block": {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-sonnet-5-5"}}}),
            ),
            SseFrame::json(
                "content_block_start",
                &json!({"index": 4, "content_block": {"type": "tool_use", "id": "t2", "name": "y", "input": {}}}),
            ),
            SseFrame::json(
                "content_block_delta",
                &json!({"index": 4, "delta": {"type": "input_json_delta", "partial_json": "{\"a\":"}}),
            ),
            SseFrame::json(
                "content_block_delta",
                &json!({"index": 4, "delta": {"type": "input_json_delta", "partial_json": "1}"}}),
            ),
            SseFrame::json("content_block_stop", &json!({"index": 4})),
            SseFrame::json("message_stop", &json!({})),
        ];
        for f in &frames {
            c.push(f).unwrap();
        }
        let m = c.finish().unwrap();
        assert_eq!(m["model"], "claude-sonnet-5-5", "the served model comes from the fallback block");
        let kinds: Vec<&str> = m["content"].as_array().unwrap().iter().map(|b| b["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["text", "fallback", "tool_use"]);
        assert_eq!(m["content"][2]["id"], "t2");
        assert_eq!(m["content"][2]["input"]["a"], 1);
    }

    #[test]
    fn failures_refund_and_unknown_models_are_refused() {
        let book = Book::default();
        let up = Fixed(Err("overloaded".into()), Mutex::new(None));
        let body = json!({"model": "claude-opus-5-5", "max_tokens": 1000, "messages": []});
        let err = proxy_messages(body, &book, &up, &AgentPrices::default()).unwrap_err();
        assert!(format!("{err:#}").contains("nothing was charged"));
        assert_eq!(book.log.lock().unwrap().last().unwrap(), "refund");
        let err = proxy_messages(json!({"model": "gpt-x", "max_tokens": 10}), &book, &up, &AgentPrices::default())
            .unwrap_err();
        assert!(format!("{err:#}").contains("isn't served"));
    }
}
