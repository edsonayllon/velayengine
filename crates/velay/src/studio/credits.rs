//! Velay's own agent: the
//! paid alternative to the person's own Claude Code. A small agent loop on the Claude Messages API
//! whose tools are the engine's methods, run in-process, with the same speaking rules
//! ([`super::agent::RULES`]) so either path gives the same helper.
//!
//! Transports: the Velay proxy (`/v1/agent/messages`, metered against the person's credits; the
//! API key stays on Velay's servers), the Claude API directly with a person's own API key, or a
//! function (tests). [`serve_proxy`] is the reference proxy server.

use super::agent::{Mind, RULES, Signal};
use super::picture::{self, Picture};
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use velay_platform::agent::{AgentPrices, SseFrame, StreamCollector, Upstream, proxy_messages, proxy_stream, read_sse};
use velay_platform::ledger::Meter;
use velay_server::Engine;

/// The model Velay's agent runs on until the person picks another ([`Mind::default`]).
pub const MODEL: &str = "claude-opus-5-5";
/// The Messages API version header.
pub const API_VERSION: &str = "2026-10-21";
/// The beta header for server-side refusal fallbacks (`fallbacks: "default"`).
pub const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
/// Model calls per request before the loop stops (fails fast instead of spinning).
const MAX_CALLS: usize = 40;

/// Where requests go.
pub trait Transport: Send {
    fn send(&self, body: &Value) -> Result<Value>;
}

impl<F: Fn(&Value) -> Result<Value> + Send> Transport for F {
    fn send(&self, body: &Value) -> Result<Value> {
        self(body)
    }
}

fn http_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(600)))
        .http_status_as_error(false)
        .build()
        .new_agent()
}

/// For streamed requests. A long turn can run for many minutes, so there's no overall limit
/// beyond a long ceiling; a stalled connection or a dead server still fails in minutes.
fn stream_agent() -> ureq::Agent {
    use std::time::Duration;
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(300)))
        .timeout_recv_body(Some(Duration::from_secs(1800)))
        .http_status_as_error(false)
        .build()
        .new_agent()
}

/// The request body with streaming on.
fn streaming(body: &Value) -> Value {
    let mut b = body.clone();
    b["stream"] = json!(true);
    b
}

fn is_stream(resp: &ureq::http::Response<ureq::Body>) -> bool {
    resp.headers().get("content-type").and_then(|v| v.to_str().ok()).is_some_and(|t| t.starts_with("text/event-stream"))
}

/// Reads a reply that's either the event stream or (errors, plain servers) one JSON body.
fn read_reply(resp: ureq::http::Response<ureq::Body>, what: &str) -> Result<Value> {
    if !is_stream(&resp) {
        return read_json(resp, what);
    }
    let mut collector = StreamCollector::default();
    let mut bad = None;
    read_sse(BufReader::new(resp.into_body().into_reader()), &mut |frame| match collector.push(&frame) {
        Ok(()) => !collector.failed(),
        Err(e) => {
            bad = Some(e);
            false
        }
    })
    .with_context(|| format!("reading the {what} reply"))?;
    if let Some(e) = bad {
        return Err(e.context(format!("reading the {what} reply")));
    }
    collector.finish().with_context(|| format!("{what} failed"))
}

fn read_json(mut resp: ureq::http::Response<ureq::Body>, what: &str) -> Result<Value> {
    let status = resp.status();
    let text = resp.body_mut().read_to_string().with_context(|| format!("reading the {what} reply"))?;
    if !status.is_success() {
        bail!("{what} returned {status}: {}", text.chars().take(600).collect::<String>());
    }
    serde_json::from_str(&text).with_context(|| format!("the {what} reply isn't JSON"))
}

/// The Claude Messages API with an API key (a person's own, or Velay's inside the proxy).
pub struct Anthropic {
    pub api_key: String,
    pub base_url: String,
}

impl Anthropic {
    pub fn new(api_key: impl Into<String>) -> Anthropic {
        Anthropic { api_key: api_key.into(), base_url: "https://api.anthropic.com".into() }
    }

    fn post_with(&self, agent: ureq::Agent, body: &Value) -> Result<ureq::http::Response<ureq::Body>> {
        let mut req = agent
            .post(format!("{}/v1/messages", self.base_url))
            .header("content-type", "application/json")
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", API_VERSION);
        if body.get("fallbacks").is_some() {
            req = req.header("anthropic-beta", FALLBACK_BETA);
        }
        req.send(body.to_string().as_bytes()).context("can't reach the Claude API")
    }

    fn post(&self, body: &Value) -> Result<Value> {
        read_json(self.post_with(http_agent(), body)?, "the Claude API")
    }
}

impl Transport for Anthropic {
    fn send(&self, body: &Value) -> Result<Value> {
        read_reply(self.post_with(stream_agent(), &streaming(body))?, "the Claude API")
    }
}

impl Upstream for Anthropic {
    fn messages(&self, body: &Value) -> Result<Value> {
        self.post(body)
    }

    fn messages_stream(&self, body: &Value, sink: &mut dyn FnMut(SseFrame) -> bool) -> Result<()> {
        let resp = self.post_with(stream_agent(), &streaming(body))?;
        if !is_stream(&resp) {
            // An HTTP error, or a server that answered whole; `read_json` reports the former.
            let whole = read_json(resp, "the Claude API")?;
            bail!("the Claude API didn't stream: {}", whole.to_string().chars().take(300).collect::<String>());
        }
        read_sse(BufReader::new(resp.into_body().into_reader()), sink)
    }
}

/// The Velay proxy, with the person's Velay session token.
pub struct Proxy {
    pub base_url: String,
    pub token: String,
}

impl Transport for Proxy {
    fn send(&self, body: &Value) -> Result<Value> {
        let resp = stream_agent()
            .post(format!("{}/v1/agent/messages", self.base_url.trim_end_matches('/')))
            .header("content-type", "application/json")
            .header("authorization", &format!("Bearer {}", self.token))
            .send(streaming(body).to_string().as_bytes())
            .context("can't reach Velay's agent service")?;
        read_reply(resp, "Velay's agent service")
    }
}

/// The transport the environment asks for: `VELAY_API_URL` + `VELAY_TOKEN` (credits), else
/// `ANTHROPIC_API_KEY` (direct). The error says how to set either up.
pub fn transport_from_env() -> Result<Box<dyn Transport>> {
    if let (Ok(url), Ok(token)) = (std::env::var("VELAY_API_URL"), std::env::var("VELAY_TOKEN")) {
        return Ok(Box::new(Proxy { base_url: url, token }));
    }
    if let Ok(key) = std::env::var("ANTHROPIC_API_KEY").map(|k| k.trim().to_string())
        && !key.is_empty()
    {
        return Ok(Box::new(Anthropic::new(key)));
    }
    bail!("Velay's agent needs credits (sign in: VELAY_API_URL and VELAY_TOKEN) or an API key (ANTHROPIC_API_KEY)")
}

/// The engine's methods as Claude tools (`world.apply_ops` → `world_apply_ops`), and the way back.
pub fn tools(engine: &Engine) -> (Value, BTreeMap<String, String>) {
    let mut names = BTreeMap::new();
    let list: Vec<Value> = engine
        .tools()
        .into_iter()
        .map(|t| {
            let name = t.name.replace('.', "_");
            names.insert(name.clone(), t.name.clone());
            json!({"name": name, "description": t.description, "input_schema": t.input_schema})
        })
        .collect();
    (Value::Array(list), names)
}

/// A tool's result as `tool_result` content: images as image blocks, the rest as JSON text.
fn result_blocks(mut v: Value) -> Value {
    let mut blocks = Vec::new();
    if let Some(images) = v.get_mut("images").and_then(Value::as_array_mut).map(std::mem::take) {
        for img in images.into_iter().take(3) {
            if let Some(data) = img.get("png_base64").and_then(Value::as_str) {
                blocks.push(
                    json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}),
                );
            }
        }
    }
    let mut text = v.to_string();
    if text.len() > 40_000 {
        text = format!(
            "{}… (truncated; ask for less, e.g. with limit or names_only)",
            text.chars().take(40_000).collect::<String>()
        );
    }
    blocks.insert(0, json!({"type": "text", "text": text}));
    Value::Array(blocks)
}

/// One request from the person: model calls and tool runs until the model ends its turn.
fn turn(
    engine: &Engine,
    transport: &dyn Transport,
    messages: &mut Vec<Value>,
    tools: &Value,
    names: &BTreeMap<String, String>,
    tx: &Sender<Signal>,
    mind: Mind,
) -> Result<(String, f64)> {
    let mut last_text = String::new();
    let mut cost = 0.0;
    for _ in 0..MAX_CALLS {
        let _ = tx.send(Signal::Thinking);
        let mut body = json!({
            "model": mind.model.id(),
            "max_tokens": 16000,
            "system": RULES,
            "tools": tools,
            "messages": messages,
            "output_config": {"effort": mind.effort.api()},
        });
        if mind.model.has_fallbacks() {
            body["fallbacks"] = json!("default");
        }
        let resp = transport.send(&body)?;
        cost += resp["velay"]["cost_cents"].as_f64().unwrap_or(0.0) / 100.0;
        let content = resp.get("content").cloned().unwrap_or_else(|| json!([]));
        // The whole content goes back unchanged (thinking blocks included) on the next call.
        messages.push(json!({"role": "assistant", "content": content}));
        let mut results = Vec::new();
        for block in content.as_array().into_iter().flatten() {
            match block["type"].as_str() {
                Some("text") => {
                    let t = block["text"].as_str().unwrap_or("").trim();
                    if !t.is_empty() {
                        last_text = t.to_string();
                        let _ = tx.send(Signal::Text(t.to_string()));
                    }
                }
                Some("tool_use") => {
                    let name = block["name"].as_str().unwrap_or("");
                    let _ = tx.send(Signal::Tool(name.to_string()));
                    let id = block["id"].clone();
                    let out = match names.get(name) {
                        Some(method) => engine.call(method, block["input"].clone()),
                        None => Err(anyhow!("no tool {name:?}")),
                    };
                    results.push(match out {
                        Ok(v) => json!({"type": "tool_result", "tool_use_id": id, "content": result_blocks(v)}),
                        Err(e) => json!({"type": "tool_result", "tool_use_id": id, "content": format!("{e:#}"), "is_error": true}),
                    });
                }
                _ => {}
            }
        }
        match resp["stop_reason"].as_str() {
            Some("tool_use") => messages.push(json!({"role": "user", "content": results})),
            // A long server-side step paused: send the conversation back to continue it.
            Some("pause_turn") => {}
            Some("refusal") => bail!("the model declined this request"),
            Some("max_tokens") => bail!("the reply hit its length limit; try a smaller request"),
            _ => return Ok((last_text, cost)),
        }
    }
    bail!("stopped after {MAX_CALLS} model calls in one request")
}

/// Velay's agent, running on its own thread; the same signals as the Claude Code runner.
pub struct CreditsAgent {
    requests: Sender<(Value, Mind)>,
    /// The model and effort the next request runs on. It changes between requests without a
    /// restart: the conversation is kept, and a model that can't read the earlier thinking
    /// blocks drops them.
    mind: Mind,
    pub signals: Receiver<Signal>,
}

impl CreditsAgent {
    pub fn start(engine: Arc<Engine>, transport: Box<dyn Transport>) -> CreditsAgent {
        let (requests, rx) = channel::<(Value, Mind)>();
        let (tx, signals) = channel();
        std::thread::Builder::new()
            .name("velay-credits-agent".into())
            .spawn(move || {
                let (tools, names) = tools(&engine);
                // Each request names its own model, so there is none to report up front.
                let _ = tx.send(Signal::Started { model: None, session: None });
                let mut messages: Vec<Value> = Vec::new();
                for (content, mind) in rx {
                    messages.push(json!({"role": "user", "content": content}));
                    let done = match turn(&engine, transport.as_ref(), &mut messages, &tools, &names, &tx, mind) {
                        Ok((text, cost)) => Signal::Done { text, cost_usd: Some(cost), error: false },
                        Err(e) => {
                            // Keep the history valid for the next request: it must end on an
                            // assistant turn after the person's words.
                            if messages.last().is_some_and(|m| m["role"] == "user") {
                                messages.push(json!({"role": "assistant", "content": [{"type": "text", "text": format!("(stopped: {e:#})")}]}));
                            }
                            Signal::Done { text: format!("{e:#}"), cost_usd: None, error: true }
                        }
                    };
                    if tx.send(done).is_err() {
                        return;
                    }
                }
            })
            .expect("spawning the agent thread");
        CreditsAgent { requests, mind: Mind::default(), signals }
    }

    /// The model and effort for the requests sent from now on.
    pub fn set_mind(&mut self, mind: Mind) {
        self.mind = mind;
    }

    /// Sends the person's words, and the pictures that go with them.
    pub fn send(&mut self, text: &str, pictures: &[Picture]) -> Result<()> {
        self.requests.send((picture::content(text, pictures), self.mind)).map_err(|_| anyhow!("Velay's agent stopped"))
    }
}

fn write_json(mut out: std::net::TcpStream, status: u16, reply: &Value) {
    let text = reply.to_string();
    let reason = if status == 200 { "OK" } else { "Error" };
    let _ = write!(
        out,
        "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
        text.len()
    );
}

/// Answers a `stream: true` request. The status line waits for the first event, so a request
/// refused up front (no credits, an unknown model) still gets a plain error status.
fn serve_stream(
    mut out: std::net::TcpStream,
    request: Value,
    meter: &dyn Meter,
    upstream: &dyn Upstream,
    prices: &AgentPrices,
) {
    const HEAD: &str =
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\nconnection: close\r\n\r\n";
    // A client that stops reading mustn't hold the upstream connection and its reservation.
    let _ = out.set_write_timeout(Some(std::time::Duration::from_secs(60)));
    let mut started = false;
    let result = proxy_stream(request, meter, upstream, prices, &mut |bytes| {
        if !started {
            if out.write_all(HEAD.as_bytes()).is_err() {
                return false;
            }
            started = true;
        }
        out.write_all(bytes).and_then(|_| out.flush()).is_ok()
    });
    if let Err(e) = result {
        let message = format!("{e:#}");
        if started {
            let frame = SseFrame::json(
                "error",
                &json!({"type": "error", "error": {"type": "velay_error", "message": message}}),
            );
            let _ = out.write_all(frame.wire().as_bytes());
        } else {
            write_json(out, 402, &json!({"error": message}));
        }
    }
}

/// The reference agent proxy: `POST /v1/agent/messages` with `Authorization: Bearer <token>`,
/// metered by `meter`, forwarded to `upstream`. Serves until the listener closes.
pub fn serve_proxy(
    listener: std::net::TcpListener,
    token: String,
    meter: Arc<dyn Meter>,
    upstream: Arc<dyn Upstream>,
    prices: AgentPrices,
) {
    for stream in listener.incoming().flatten() {
        let (token, meter, upstream, prices) = (token.clone(), meter.clone(), upstream.clone(), prices.clone());
        std::thread::spawn(move || {
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
            let mut reader = BufReader::new(match stream.try_clone() {
                Ok(s) => s,
                Err(_) => return,
            });
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() {
                return;
            }
            let (mut len, mut auth) = (0usize, String::new());
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).is_err() || h.trim().is_empty() {
                    break;
                }
                let (k, v) = h.split_once(':').unwrap_or((&h, ""));
                match k.trim().to_ascii_lowercase().as_str() {
                    "content-length" => len = v.trim().parse().unwrap_or(0),
                    "authorization" => auth = v.trim().to_string(),
                    _ => {}
                }
            }
            let mut body = vec![0u8; len.min(32 << 20)];
            let read = reader.read_exact(&mut body);
            if line.starts_with("POST /v1/agent/messages ")
                && auth == format!("Bearer {token}")
                && read.is_ok()
                && let Ok(request) = serde_json::from_slice::<Value>(&body)
                && request["stream"] == true
            {
                serve_stream(stream, request, meter.as_ref(), upstream.as_ref(), &prices);
                return;
            }
            let (status, reply) = if !line.starts_with("POST /v1/agent/messages ") {
                (404, json!({"error": "not found"}))
            } else if auth != format!("Bearer {token}") {
                (401, json!({"error": "sign in to Velay to use credits"}))
            } else if read.is_err() {
                (400, json!({"error": "short body"}))
            } else {
                match serde_json::from_slice::<Value>(&body)
                    .map_err(anyhow::Error::from)
                    .and_then(|b| proxy_messages(b, meter.as_ref(), upstream.as_ref(), &prices))
                {
                    Ok(v) => (200, v),
                    Err(e) => (402, json!({"error": format!("{e:#}")})),
                }
            };
            write_json(stream, status, &reply);
        });
    }
}
