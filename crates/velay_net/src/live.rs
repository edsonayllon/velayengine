//! Real I/O: each HTTP request and each socket runs on its own thread and reports back through
//! one channel, so [`LiveNet::poll`] never blocks the frame.

use crate::NetHost;
use std::collections::BTreeMap;
use std::io::Read;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::Duration;
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Message, WebSocket};
use velay_core::{NetReply, NetRequest};

/// How long a connection may take to open, and an HTTP request to finish.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(8);
const HTTP_TIMEOUT: Duration = Duration::from_secs(20);
/// How often a socket thread wakes to send what the game queued.
const SOCKET_POLL: Duration = Duration::from_millis(5);
/// The largest HTTP body read (a bigger one is cut off and reported).
const MAX_BODY: u64 = 32 << 20;

enum Cmd {
    Send(String),
    Close,
}

/// The real network.
pub struct LiveNet {
    tx: Sender<NetReply>,
    rx: Receiver<NetReply>,
    sockets: BTreeMap<String, Sender<Cmd>>,
    agent: ureq::Agent,
}

impl Default for LiveNet {
    fn default() -> Self {
        let (tx, rx) = channel();
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(HTTP_TIMEOUT))
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .http_status_as_error(false)
            .build()
            .into();
        LiveNet { tx, rx, sockets: BTreeMap::new(), agent }
    }
}

impl Drop for LiveNet {
    fn drop(&mut self) {
        for s in self.sockets.values() {
            let _ = s.send(Cmd::Close);
        }
    }
}

impl NetHost for LiveNet {
    fn submit(&mut self, request: NetRequest) {
        match request {
            NetRequest::Http { id, method, url, headers, body, save_to, sha256, unzip } => {
                let (tx, agent) = (self.tx.clone(), self.agent.clone());
                std::thread::spawn(move || {
                    let reply = if save_to.is_empty() {
                        http(&agent, id, &method, &url, &headers, body)
                    } else {
                        download(&agent, id, &url, &headers, &save_to, &sha256, unzip)
                    };
                    let _ = tx.send(reply);
                });
            }
            NetRequest::Open { id, url } => {
                if let Some(old) = self.sockets.remove(&id) {
                    let _ = old.send(Cmd::Close);
                }
                let (cmd_tx, cmd_rx) = channel();
                self.sockets.insert(id.clone(), cmd_tx);
                let tx = self.tx.clone();
                std::thread::spawn(move || socket(id, url, cmd_rx, tx));
            }
            NetRequest::Send { id, text } => match self.sockets.get(&id) {
                Some(s) if s.send(Cmd::Send(text)).is_ok() => {}
                _ => {
                    let _ = self.tx.send(NetReply::Closed { id, code: 0, reason: "not open".into() });
                }
            },
            NetRequest::Close { id } => {
                if let Some(s) = self.sockets.remove(&id) {
                    let _ = s.send(Cmd::Close);
                }
            }
        }
    }

    fn poll(&mut self) -> Vec<NetReply> {
        let out: Vec<NetReply> = self.rx.try_iter().collect();
        for r in &out {
            if let NetReply::Closed { id, .. } = r {
                self.sockets.remove(id);
            }
        }
        out
    }
}

fn http(
    agent: &ureq::Agent,
    id: String,
    method: &str,
    url: &str,
    headers: &BTreeMap<String, String>,
    body: String,
) -> NetReply {
    let fail =
        |id: String, error: String| NetReply::Http { id, status: 0, body: String::new(), error, saved: String::new() };
    let mut req = match ureq::http::Request::builder().method(method.to_ascii_uppercase().as_str()).uri(url).body(body)
    {
        Ok(r) => r,
        Err(e) => return fail(id, format!("bad request ({method} {url}): {e}")),
    };
    for (k, v) in headers {
        match (ureq::http::HeaderName::try_from(k.as_str()), ureq::http::HeaderValue::try_from(v.as_str())) {
            (Ok(k), Ok(v)) => {
                req.headers_mut().insert(k, v);
            }
            _ => return fail(id, format!("bad header {k:?}")),
        }
    }
    match agent.run(req) {
        Ok(mut res) => {
            let status = res.status().as_u16();
            let mut text = String::new();
            let read = res.body_mut().as_reader().take(MAX_BODY).read_to_string(&mut text);
            let error = read.err().map(|e| format!("body unreadable: {e}")).unwrap_or_default();
            NetReply::Http { id, status, body: text, error, saved: String::new() }
        }
        Err(e) => fail(id, e.to_string()),
    }
}

/// The largest download kept (a bigger one is an error).
const MAX_DOWNLOAD: u64 = 512 << 20;

/// A GET whose bytes go to a file (`save_to`, a `user://` key or a path), checked against
/// `sha256` when given and unpacked when `unzip`; the reply carries the key, or why not.
fn download(
    agent: &ureq::Agent,
    id: String,
    url: &str,
    headers: &BTreeMap<String, String>,
    save_to: &str,
    sha256: &str,
    unzip: bool,
) -> NetReply {
    let reply = |status: u16, error: String, saved: &str| NetReply::Http {
        id: id.clone(),
        status,
        body: String::new(),
        error,
        saved: saved.to_string(),
    };
    let mut req = agent.get(url);
    for (k, v) in headers {
        req = req.header(k.as_str(), v.as_str());
    }
    let mut res = match req.call() {
        Ok(r) => r,
        Err(e) => return reply(0, e.to_string(), ""),
    };
    let status = res.status().as_u16();
    if !(200..300).contains(&status) {
        return reply(status, format!("{url} answered {status}"), "");
    }
    let mut bytes = Vec::new();
    if let Err(e) = res.body_mut().as_reader().take(MAX_DOWNLOAD + 1).read_to_end(&mut bytes) {
        return reply(status, format!("download cut off: {e}"), "");
    }
    if bytes.len() as u64 > MAX_DOWNLOAD {
        return reply(status, format!("larger than {} MB", MAX_DOWNLOAD >> 20), "");
    }
    if !sha256.is_empty() {
        use sha2::Digest;
        let got: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        if !got.eq_ignore_ascii_case(sha256) {
            return reply(status, format!("sha256 mismatch: expected {sha256}, got {got}"), "");
        }
    }
    let path = velay_assets::resolve(None, save_to);
    let written = (|| -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        if !unzip {
            let tmp = path.with_extension("part");
            std::fs::write(&tmp, &bytes)?;
            return std::fs::rename(tmp, &path);
        }
        let dir = path.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
        let mut zip = zip::ZipArchive::new(std::io::Cursor::new(&bytes)).map_err(std::io::Error::other)?;
        for i in 0..zip.len() {
            let mut f = zip.by_index(i).map_err(std::io::Error::other)?;
            // Only paths inside the folder: a bundle can't write elsewhere.
            let Some(rel) = f.enclosed_name() else { continue };
            let out = dir.join(rel);
            if f.is_dir() {
                std::fs::create_dir_all(&out)?;
                continue;
            }
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            let mut w = std::fs::File::create(&out)?;
            std::io::copy(&mut f, &mut w)?;
        }
        Ok(())
    })();
    match written {
        Ok(()) => reply(status, String::new(), save_to),
        Err(e) => reply(status, format!("couldn't save {}: {e}", path.display()), ""),
    }
}

fn connect(url: &str) -> Result<WebSocket<MaybeTlsStream<TcpStream>>, String> {
    let uri: tungstenite::http::Uri = url.parse().map_err(|e| format!("bad url {url}: {e}"))?;
    let host = uri.host().ok_or_else(|| format!("no host in {url}"))?;
    let tls = uri.scheme_str() == Some("wss");
    let port = uri.port_u16().unwrap_or(if tls { 443 } else { 80 });
    let addr = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("can't resolve {host}: {e}"))?
        .next()
        .ok_or_else(|| format!("no address for {host}"))?;
    let stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT).map_err(|e| format!("{e}"))?;
    stream.set_nodelay(true).ok();
    stream.set_read_timeout(Some(CONNECT_TIMEOUT)).ok();
    let (ws, _) = tungstenite::client_tls(url, stream).map_err(|e| format!("handshake failed: {e}"))?;
    let tcp = match ws.get_ref() {
        MaybeTlsStream::Plain(s) => s,
        MaybeTlsStream::Rustls(s) => s.get_ref(),
        _ => return Err("unsupported stream".into()),
    };
    tcp.set_read_timeout(Some(SOCKET_POLL)).map_err(|e| e.to_string())?;
    Ok(ws)
}

fn socket(id: String, url: String, cmds: Receiver<Cmd>, tx: Sender<NetReply>) {
    let mut ws = match connect(&url) {
        Ok(ws) => ws,
        Err(reason) => {
            let _ = tx.send(NetReply::Closed { id, code: 0, reason });
            return;
        }
    };
    if tx.send(NetReply::Opened { id: id.clone() }).is_err() {
        return;
    }
    let closed = |code: u16, reason: String| NetReply::Closed { id: id.clone(), code, reason };
    loop {
        loop {
            match cmds.try_recv() {
                Ok(Cmd::Send(text)) => {
                    if let Err(e) = ws.send(Message::text(text)) {
                        let _ = tx.send(closed(1006, format!("send failed: {e}")));
                        return;
                    }
                }
                Ok(Cmd::Close) | Err(TryRecvError::Disconnected) => {
                    let _ = ws.close(None);
                    let _ = ws.flush();
                    let _ = tx.send(closed(1000, String::new()));
                    return;
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        match ws.read() {
            Ok(Message::Text(t)) => {
                if tx.send(NetReply::Message { id: id.clone(), text: t.to_string() }).is_err() {
                    return;
                }
            }
            Ok(Message::Binary(b)) => {
                let text = String::from_utf8_lossy(&b).into_owned();
                if tx.send(NetReply::Message { id: id.clone(), text }).is_err() {
                    return;
                }
            }
            Ok(Message::Close(frame)) => {
                let (code, reason) =
                    frame.map(|f| (u16::from(f.code), f.reason.to_string())).unwrap_or((1005, String::new()));
                let _ = tx.send(closed(code, reason));
                return;
            }
            Ok(_) => {}
            Err(tungstenite::Error::Io(e))
                if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
            Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed) => {
                let _ = tx.send(closed(1006, "connection closed".into()));
                return;
            }
            Err(e) => {
                let _ = tx.send(closed(1006, e.to_string()));
                return;
            }
        }
    }
}
