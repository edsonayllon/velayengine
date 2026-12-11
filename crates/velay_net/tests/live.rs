//! `LiveNet` against real local servers: an HTTP responder and a WebSocket echo, driven
//! through a world's `Net` component and `pump`, the way a running game uses them.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::time::{Duration, Instant};
use velay_core::{Net, NetReply, NetRequest, World};
use velay_net::{LiveNet, NetHost, ScriptedNet, pump};

fn world() -> (World, velay_core::EntityId) {
    let mut w = World::new();
    let e = w.spawn();
    w.insert(e, Net::default());
    (w, e)
}

/// Pumps until `done` holds for the inbox (or 10 s pass).
fn pump_until(w: &mut World, e: velay_core::EntityId, host: &mut dyn NetHost, done: impl Fn(&[NetReply]) -> bool) {
    let t0 = Instant::now();
    loop {
        pump(w, host);
        if done(&w.get::<Net>(e).unwrap().inbox) {
            return;
        }
        assert!(t0.elapsed() < Duration::from_secs(10), "timed out; inbox: {:?}", w.get::<Net>(e).unwrap().inbox);
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn queue(w: &mut World, e: velay_core::EntityId, r: NetRequest) {
    let mut n = w.get::<Net>(e).unwrap();
    n.request(r);
    w.insert(e, n);
}

#[test]
fn http_round_trip_keeps_status_and_body() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut s, _) = listener.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut first = String::new();
            r.read_line(&mut first).unwrap();
            let mut len = 0;
            let mut auth = String::new();
            loop {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                let l = line.trim().to_ascii_lowercase();
                if l.is_empty() {
                    break;
                }
                if let Some(v) = l.strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
                if let Some(v) = l.strip_prefix("authorization:") {
                    auth = v.trim().to_string();
                }
            }
            let mut body = vec![0; len];
            r.read_exact(&mut body).unwrap();
            let (status, out) = if first.starts_with("POST /echo") {
                ("200 OK", format!("{{\"got\":{},\"auth\":\"{auth}\"}}", String::from_utf8(body).unwrap()))
            } else {
                ("404 Not Found", "{\"message\":\"no such route\"}".to_string())
            };
            write!(s, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}", out.len()).unwrap();
        }
    });
    let (mut w, e) = world();
    let mut host = LiveNet::default();
    queue(
        &mut w,
        e,
        NetRequest::Http {
            id: "a".into(),
            method: "POST".into(),
            url: format!("http://127.0.0.1:{port}/echo"),
            headers: [("Authorization".to_string(), "Bearer t0k".to_string())].into(),
            body: "{\"x\":1}".into(),
            save_to: String::new(),
            sha256: String::new(),
            unzip: false,
        },
    );
    pump_until(&mut w, e, &mut host, |i| !i.is_empty());
    queue(
        &mut w,
        e,
        NetRequest::Http {
            id: "b".into(),
            method: "GET".into(),
            url: format!("http://127.0.0.1:{port}/nope"),
            headers: Default::default(),
            body: String::new(),
            save_to: String::new(),
            sha256: String::new(),
            unzip: false,
        },
    );
    pump_until(&mut w, e, &mut host, |i| i.len() == 2);
    let inbox = w.get::<Net>(e).unwrap().inbox;
    assert_eq!(
        inbox[0],
        NetReply::Http {
            id: "a".into(),
            status: 200,
            body: "{\"got\":{\"x\":1},\"auth\":\"bearer t0k\"}".into(),
            error: String::new(),
            saved: String::new()
        }
    );
    assert!(
        matches!(&inbox[1], NetReply::Http { id, status: 404, body, .. } if id == "b" && body.contains("no such route"))
    );
    assert!(w.get::<Net>(e).unwrap().requests.is_empty(), "the host took the requests");
}

#[test]
fn http_to_a_closed_port_fails_with_a_reason() {
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let (mut w, e) = world();
    let mut host = LiveNet::default();
    queue(
        &mut w,
        e,
        NetRequest::Http {
            id: "x".into(),
            method: "GET".into(),
            url: format!("http://127.0.0.1:{port}/"),
            headers: Default::default(),
            body: String::new(),
            save_to: String::new(),
            sha256: String::new(),
            unzip: false,
        },
    );
    pump_until(&mut w, e, &mut host, |i| !i.is_empty());
    match &w.get::<Net>(e).unwrap().inbox[0] {
        NetReply::Http { status: 0, error, .. } => assert!(!error.is_empty()),
        other => panic!("expected a failure, got {other:?}"),
    }
}

#[test]
fn websocket_opens_echoes_and_closes() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let mut ws = tungstenite::accept(s).unwrap();
        // A message the client didn't ask for, then echoes until the client closes.
        ws.send(tungstenite::Message::text("hello")).unwrap();
        while let Ok(m) = ws.read() {
            if m.is_text() {
                ws.send(tungstenite::Message::text(format!("echo:{}", m.to_text().unwrap()))).unwrap();
            }
        }
    });
    let (mut w, e) = world();
    let mut host = LiveNet::default();
    queue(&mut w, e, NetRequest::Open { id: "rt".into(), url: format!("ws://127.0.0.1:{port}/ws?token=t") });
    pump_until(&mut w, e, &mut host, |i| i.iter().any(|r| matches!(r, NetReply::Message { .. })));
    let net = w.get::<Net>(e).unwrap();
    assert!(net.is_open("rt"));
    assert_eq!(net.inbox[0], NetReply::Opened { id: "rt".into() });
    assert_eq!(net.inbox[1], NetReply::Message { id: "rt".into(), text: "hello".into() });

    let mut n = w.get::<Net>(e).unwrap();
    n.take_inbox();
    n.request(NetRequest::Send { id: "rt".into(), text: "one".into() });
    n.request(NetRequest::Send { id: "rt".into(), text: "two".into() });
    w.insert(e, n);
    pump_until(&mut w, e, &mut host, |i| i.len() == 2);
    let texts: Vec<_> = w
        .get::<Net>(e)
        .unwrap()
        .inbox
        .iter()
        .map(|r| match r {
            NetReply::Message { text, .. } => text.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(texts, ["echo:one", "echo:two"], "in order");

    let mut n = w.get::<Net>(e).unwrap();
    n.take_inbox();
    n.request(NetRequest::Close { id: "rt".into() });
    w.insert(e, n);
    pump_until(&mut w, e, &mut host, |i| i.iter().any(|r| matches!(r, NetReply::Closed { .. })));
    assert!(!w.get::<Net>(e).unwrap().is_open("rt"));
}

#[test]
fn websocket_to_nowhere_closes_with_code_zero() {
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let (mut w, e) = world();
    let mut host = LiveNet::default();
    queue(&mut w, e, NetRequest::Open { id: "s".into(), url: format!("ws://127.0.0.1:{port}/") });
    pump_until(&mut w, e, &mut host, |i| !i.is_empty());
    assert!(
        matches!(&w.get::<Net>(e).unwrap().inbox[0], NetReply::Closed { code: 0, reason, .. } if !reason.is_empty())
    );
}

#[test]
fn scripted_host_answers_and_pushes() {
    let (mut w, e) = world();
    let mut host = ScriptedNet::new(|r| match r {
        NetRequest::Open { id, .. } => vec![NetReply::Opened { id: id.clone() }],
        _ => vec![],
    });
    queue(&mut w, e, NetRequest::Open { id: "s".into(), url: "ws://example/".into() });
    let ops = pump(&mut w, &mut host);
    assert_eq!(ops.len(), 1, "one recorded op per pump");
    host.push(NetReply::Message { id: "s".into(), text: "hi".into() });
    pump(&mut w, &mut host);
    let net = w.get::<Net>(e).unwrap();
    assert!(net.is_open("s"));
    assert_eq!(net.inbox.len(), 2);
    assert!(pump(&mut w, &mut host).is_empty(), "nothing new: no op");
}

/// Serves `body` to every request on a fresh port, for `n` requests.
fn serve_bytes(body: Vec<u8>, n: usize) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for _ in 0..n {
            let (mut s, _) = listener.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            loop {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                if line.trim().is_empty() {
                    break;
                }
            }
            write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
            s.write_all(&body).unwrap();
        }
    });
    port
}

#[test]
fn downloads_save_check_and_unzip_into_the_user_folder() {
    use sha2::Digest;
    use std::io::Write as _;
    let user = std::env::temp_dir().join(format!("velay_user_{}", std::process::id()));
    velay_assets::set_user_root(user.clone());
    // A bundle laid out like the game's assets.
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    zip.start_file("cards/deco/Ah.txt", zip::write::SimpleFileOptions::default()).unwrap();
    zip.write_all(b"ace of hearts").unwrap();
    let bytes = zip.finish().unwrap().into_inner();
    let sha: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    let port = serve_bytes(bytes, 3);
    let get = |id: &str, sha256: &str, unzip: bool, save_to: &str| NetRequest::Http {
        id: id.into(),
        method: "GET".into(),
        url: format!("http://127.0.0.1:{port}/front.deco.zip"),
        headers: Default::default(),
        body: String::new(),
        save_to: save_to.into(),
        sha256: sha256.into(),
        unzip,
    };
    let (mut w, e) = world();
    let mut host = LiveNet::default();
    queue(&mut w, e, get("ok", &sha, true, "user://cosmetics/front.deco.zip"));
    queue(&mut w, e, get("bad", &"0".repeat(64), true, "user://cosmetics/other.zip"));
    queue(&mut w, e, get("raw", "", false, "user://raw/front.deco.zip"));
    pump_until(&mut w, e, &mut host, |i| i.len() == 3);
    let inbox = w.get::<Net>(e).unwrap().inbox;
    let by = |id: &str| inbox.iter().find(|r| matches!(r, NetReply::Http { id: x, .. } if x == id)).unwrap().clone();
    match by("ok") {
        NetReply::Http { status: 200, saved, error, .. } => {
            assert_eq!(saved, "user://cosmetics/front.deco.zip", "{error}");
            let unpacked = velay_assets::resolve(None, "user://cosmetics/cards/deco/Ah.txt");
            assert_eq!(std::fs::read_to_string(unpacked).unwrap(), "ace of hearts");
        }
        other => panic!("{other:?}"),
    }
    match by("bad") {
        NetReply::Http { saved, error, .. } => {
            assert!(saved.is_empty() && error.contains("sha256 mismatch"), "{error}");
        }
        other => panic!("{other:?}"),
    }
    match by("raw") {
        NetReply::Http { saved, .. } => assert!(velay_assets::resolve(None, &saved).is_file(), "kept as a file"),
        other => panic!("{other:?}"),
    }
    std::fs::remove_dir_all(user).ok();
}
