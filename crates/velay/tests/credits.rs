//! Velay's own agent on credits (plan: "The person's side", step 6): the agent loop runs the
//! engine's tools, its requests go through the metered proxy over HTTP, and the ledger is charged
//! at the usage the API reports. The Claude API is a scripted stand-in here, so nothing is billed.

use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use velay::studio::agent::Signal;
use velay::studio::credits::{Anthropic, CreditsAgent, MODEL, Proxy, serve_proxy, tools};
use velay_platform::agent::{AgentPrices, SseFrame, Upstream};
use velay_platform::ledger::{Ledger, Meter};
use velay_server::Engine;

/// Two model calls: the first uses two tools, the second (after seeing their results) finishes.
struct Scripted {
    calls: Mutex<Vec<Value>>,
}

impl Upstream for Scripted {
    fn messages(&self, body: &Value) -> anyhow::Result<Value> {
        let mut calls = self.calls.lock().unwrap();
        calls.push(body.clone());
        let usage = json!({"input_tokens": 50_000, "output_tokens": 2_000});
        Ok(if calls.len() == 1 {
            json!({"model": MODEL, "stop_reason": "tool_use", "usage": usage, "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": "Adding the sphere."},
                {"type": "tool_use", "id": "toolu_1", "name": "world_apply_ops", "input": {"ops": [
                    {"op": "spawn", "name": "ball", "components": {"Transform": {"translation": [1, 0.5, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere"}}}}
                ]}},
                {"type": "tool_use", "id": "toolu_2", "name": "ui_say", "input": {"text": "The sphere is ready."}}
            ]})
        } else {
            json!({"model": MODEL, "stop_reason": "end_turn", "usage": usage, "content": [
                {"type": "text", "text": "Added a sphere next to the tower."}
            ]})
        })
    }
}

#[test]
fn a_request_runs_through_the_metered_proxy() {
    let home = std::env::temp_dir().join(format!("velay_credits_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    let ledger = Ledger::open(&home);
    ledger.grant(500, "test credits").unwrap();
    let meter: Arc<dyn Meter> = Arc::new(Ledger::open(&home));
    let upstream = Arc::new(Scripted { calls: Mutex::new(Vec::new()) });
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    {
        let (meter, up) = (meter.clone(), upstream.clone() as Arc<dyn Upstream>);
        std::thread::spawn(move || serve_proxy(listener, "tok".into(), meter, up, AgentPrices::default()));
    }

    let engine = Arc::new(Engine::new(velay_core::Game::empty(), None).unwrap());
    let mut agent = CreditsAgent::start(
        engine.clone(),
        Box::new(Proxy { base_url: format!("http://{addr}"), token: "tok".into() }),
    );
    let dot = image::DynamicImage::new_rgb8(4, 4);
    let picture = velay::studio::picture::Picture::from_image(&std::env::temp_dir(), dot).unwrap();
    agent.send("put a sphere next to the tower", &[picture]).unwrap();
    let mut seen = Vec::new();
    let done = loop {
        let s = agent.signals.recv_timeout(std::time::Duration::from_secs(20)).expect("the agent answers");
        if let Signal::Done { .. } = s {
            break s;
        }
        seen.push(s);
    };
    let Signal::Done { text, cost_usd, error } = done else { unreachable!() };
    assert!(!error, "{text}");
    assert_eq!(text, "Added a sphere next to the tower.");
    assert!(seen.contains(&Signal::Tool("world_apply_ops".into())) && seen.contains(&Signal::Tool("ui_say".into())));

    // The tools ran in the engine.
    assert_eq!(engine.call("world.query", json!({"entities": ["ball"]})).unwrap()["total"], 1);
    assert_eq!(engine.call("ui.feed", json!({})).unwrap()["lines"][0]["text"], "The sphere is ready.");

    // What the model saw: the engine's tools, the speaking rules, its own turn returned unchanged
    // (thinking included), and both results in one user message.
    let calls = upstream.calls.lock().unwrap();
    assert_eq!(calls[0]["model"], MODEL);
    assert!(calls[0]["system"].as_str().unwrap().contains("ui_say"));
    let (list, _) = tools(&engine);
    assert_eq!(calls[0]["tools"], list);
    let asked = &calls[0]["messages"][0]["content"];
    assert_eq!((&asked[0]["type"], &asked[1]["text"]), (&json!("image"), &json!("put a sphere next to the tower")));
    let second = calls[1]["messages"].as_array().unwrap();
    assert_eq!(second[1]["content"][0]["type"], "thinking");
    let results = second[2]["content"].as_array().unwrap();
    assert_eq!((results.len(), results[0]["tool_use_id"].as_str()), (2, Some("toolu_1")));

    // Charged at reported usage: two calls of 50k in + 2k out on Opus 5.5 = 2 x 24 cents.
    assert_eq!(cost_usd, Some(0.48));
    let b = Ledger::open(&home).balance().unwrap();
    assert_eq!((b.balance_cents, b.held_cents), (500 - 48, 0), "{b:?}");

    // A wrong token is refused, and nothing is charged.
    let mut bad =
        CreditsAgent::start(engine, Box::new(Proxy { base_url: format!("http://{addr}"), token: "nope".into() }));
    bad.send("hi", &[]).unwrap();
    let s = loop {
        if let s @ Signal::Done { .. } = bad.signals.recv_timeout(std::time::Duration::from_secs(20)).unwrap() {
            break s;
        }
    };
    assert!(matches!(&s, Signal::Done { error: true, text, .. } if text.contains("sign in")), "{s:?}");
    assert_eq!(Ledger::open(&home).balance().unwrap().balance_cents, 452);
}

/// Sends its first event, then waits until the test has read it off the socket.
struct Gated {
    release: Mutex<std::sync::mpsc::Receiver<()>>,
}

impl Upstream for Gated {
    fn messages(&self, _body: &Value) -> anyhow::Result<Value> {
        anyhow::bail!("this request should have streamed")
    }
    fn messages_stream(&self, _body: &Value, sink: &mut dyn FnMut(SseFrame) -> bool) -> anyhow::Result<()> {
        let start = json!({"type": "message_start", "message": {"model": MODEL, "role": "assistant", "content": [],
            "usage": {"input_tokens": 1000, "output_tokens": 1}}});
        assert!(sink(SseFrame::json("message_start", &start)));
        self.release
            .lock()
            .unwrap()
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("the client saw the first event");
        sink(SseFrame::json(
            "message_delta",
            &json!({"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 500}}),
        ));
        sink(SseFrame::json("message_stop", &json!({})));
        Ok(())
    }
}

#[test]
fn the_proxy_delivers_events_while_the_model_is_still_writing() {
    use std::io::{BufRead, BufReader, Write};
    let home = std::env::temp_dir().join(format!("velay_stream_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    let ledger = Ledger::open(&home);
    ledger.grant(500, "test").unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let upstream = Arc::new(Gated { release: Mutex::new(rx) });
    std::thread::spawn(move || serve_proxy(listener, "tok".into(), Arc::new(ledger), upstream, AgentPrices::default()));

    let body = json!({"model": MODEL, "max_tokens": 1000, "stream": true, "messages": []}).to_string();
    let mut socket = std::net::TcpStream::connect(addr).unwrap();
    socket.set_read_timeout(Some(std::time::Duration::from_secs(20))).unwrap();
    write!(
        socket,
        "POST /v1/agent/messages HTTP/1.1\r\nauthorization: Bearer tok\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut reader = BufReader::new(socket);
    let mut read_until = |needle: &str| {
        let mut all = String::new();
        loop {
            let mut line = String::new();
            assert_ne!(reader.read_line(&mut line).unwrap(), 0, "closed before {needle:?}: {all}");
            all.push_str(&line);
            if line.contains(needle) {
                return all;
            }
        }
    };
    // The upstream is parked until this first event has been read, so it can only have been
    // delivered mid-response.
    let head = read_until("event: message_start");
    assert!(head.starts_with("HTTP/1.1 200") && head.contains("text/event-stream"), "{head}");
    tx.send(()).unwrap();
    read_until("event: message_stop");
    let receipt = read_until("usage_cents");
    assert!(receipt.contains("reservation"), "{receipt}");
}

/// A stand-in for api.anthropic.com that answers with `reply` once.
fn one_reply(reply: String) -> (String, std::thread::JoinHandle<String>) {
    use std::io::{BufRead, BufReader, Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(socket.try_clone().unwrap());
        let mut len = 0;
        loop {
            let mut h = String::new();
            reader.read_line(&mut h).unwrap();
            if h.trim().is_empty() {
                break;
            }
            if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                len = v.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; len];
        reader.read_exact(&mut body).unwrap();
        socket.write_all(reply.as_bytes()).unwrap();
        String::from_utf8(body).unwrap()
    });
    (url, server)
}

#[test]
fn the_direct_path_streams_and_rebuilds_the_message() {
    use velay::studio::credits::Transport;
    let events = [
        (
            "message_start",
            json!({"type": "message_start", "message": {"model": MODEL, "role": "assistant", "content": [], "usage": {"input_tokens": 9, "output_tokens": 1}}}),
        ),
        ("ping", json!({"type": "ping"})),
        (
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}}),
        ),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}}),
        ),
        ("content_block_stop", json!({"type": "content_block_stop", "index": 0})),
        (
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 7}}),
        ),
        ("message_stop", json!({"type": "message_stop"})),
    ];
    let wire: String = events.iter().map(|(e, d)| SseFrame::json(e, d).wire()).collect();
    let (url, server) =
        one_reply(format!("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n{wire}"));
    let api = Anthropic { api_key: "k".into(), base_url: url };
    let m = api.send(&json!({"model": MODEL, "max_tokens": 10, "messages": []})).unwrap();
    assert_eq!(m["content"][0]["text"], "Hello");
    assert_eq!((m["stop_reason"].as_str(), m["usage"]["output_tokens"].as_u64()), (Some("end_turn"), Some(7)));
    assert_eq!(serde_json::from_str::<Value>(&server.join().unwrap()).unwrap()["stream"], true);

    // An API error stays a readable error, not a parse failure.
    let text = r#"{"type":"error","error":{"message":"rate limited"}}"#;
    let (url, _server) = one_reply(format!(
        "HTTP/1.1 429 Too Many\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
        text.len()
    ));
    let api = Anthropic { api_key: "k".into(), base_url: url };
    let e = api.send(&json!({"model": MODEL, "max_tokens": 10, "messages": []})).unwrap_err();
    assert!(format!("{e:#}").contains("rate limited"), "{e:#}");
}
