//! Line-delimited JSON over local TCP. Requests are `{"id", "method", "params"}`; replies are
//! `{"id", "result"}` or `{"id", "error"}`. A `subscribe` request (`{"target": "trunk" |
//! "branch:<name>" | "session:<name>"}`) adds a live feed to the connection: one
//! `{"event": "snapshot", "version", "world"}` message, then `{"event": "delta", "version",
//! "changed": {id: {name, components}}, "removed": [id]}` messages as the target changes.
//!
//! Each connection has its own thread and calls the shared engine directly, so agents on
//! different connections only wait for each other where they touch the same world.

use crate::engine::Engine;
use crate::feed::{FeedState, Update};
use crate::project::{Project, ServerInfo};
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Serves an engine on `addr` (use port 0 for any free port). Blocks forever.
pub fn serve(engine: Engine, addr: &str) -> Result<()> {
    // One engine per project: a second server would split the agent's work from what the
    // person watches (the studio serves its project itself).
    if let Some(p) = engine.project()
        && let Some(info) = p.read_server_info()
        && info.pid != std::process::id()
        && Client::connect(&info.addr).is_ok()
    {
        bail!(
            "{} is already served at {} (process {}, e.g. the studio); agents reach it with `velay call`, \
             so there's nothing to start",
            p.root.display(),
            info.addr,
            info.pid
        );
    }
    let listener = TcpListener::bind(addr)?;
    let local = listener.local_addr()?.to_string();
    if let Some(p) = engine.project() {
        p.write_server_info(&ServerInfo { addr: local.clone(), pid: std::process::id() })?;
    }
    velay_core::stderr_line(format_args!("velay server listening on {local}"));
    accept_loop(engine.shared(), listener, Arc::new(AtomicBool::new(false)));
    Ok(())
}

/// A server running on a background thread (for tests and embedding).
pub struct ServerHandle {
    /// The address clients connect to.
    pub addr: String,
    stop: Arc<AtomicBool>,
}

impl ServerHandle {
    /// Stops accepting connections. Open connections end when their clients disconnect.
    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(&self.addr); // wakes the accept loop
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Serves a shared engine on `addr` from a background thread and returns at once.
pub fn spawn_server(engine: Arc<Engine>, addr: &str) -> Result<ServerHandle> {
    let listener = TcpListener::bind(addr)?;
    let local = listener.local_addr()?.to_string();
    let stop = Arc::new(AtomicBool::new(false));
    let s = stop.clone();
    std::thread::Builder::new().name("velay-accept".into()).spawn(move || accept_loop(engine, listener, s))?;
    Ok(ServerHandle { addr: local, stop })
}

fn accept_loop(engine: Arc<Engine>, listener: TcpListener, stop: Arc<AtomicBool>) {
    for stream in listener.incoming() {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let Ok(stream) = stream else { continue };
        let engine = engine.clone();
        let _ = std::thread::Builder::new().name("velay-conn".into()).spawn(move || {
            if let Err(e) = handle(engine, stream) {
                log::debug!("connection closed: {e}");
            }
        });
    }
}

type Writer = Arc<Mutex<TcpStream>>;

fn handle(engine: Arc<Engine>, stream: TcpStream) -> Result<()> {
    stream.set_nodelay(true)?;
    let writer: Writer = Arc::new(Mutex::new(stream.try_clone()?));
    let closed = Arc::new(AtomicBool::new(false));
    let result = serve_requests(&engine, stream, &writer, &closed);
    closed.store(true, Ordering::Relaxed);
    result
}

fn serve_requests(engine: &Arc<Engine>, stream: TcpStream, writer: &Writer, closed: &Arc<AtomicBool>) -> Result<()> {
    let reader = BufReader::new(stream);
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                send(writer, &json!({"id": null, "error": format!("bad JSON: {e}")}))?;
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(Value::Null);
        if method == "subscribe" {
            let target = params.get("target").and_then(Value::as_str).unwrap_or("trunk").to_string();
            send(writer, &json!({"id": id, "result": {"subscribed": target}}))?;
            let (engine, writer, closed) = (engine.clone(), writer.clone(), closed.clone());
            std::thread::Builder::new()
                .name("velay-feed".into())
                .spawn(move || push_updates(&engine, &writer, &target, &closed))?;
            continue;
        }
        engine.note_remote_call(method);
        let reply = match engine.call_shared(method, params) {
            Ok(result) => json!({"id": id, "result": result}),
            Err(e) => json!({"id": id, "error": format!("{e:#}")}),
        };
        send(writer, &reply)?;
    }
    Ok(())
}

fn send(writer: &Writer, v: &Value) -> Result<()> {
    let mut s = serde_json::to_string(v)?;
    s.push('\n');
    let mut w = writer.lock().map_err(|_| anyhow!("writer lock poisoned"))?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

/// Sends the target's world, then a delta each time it changes. Wakes on every engine change
/// (no polling interval), so an op reaches viewers within a millisecond or two.
fn push_updates(engine: &Engine, writer: &Writer, target: &str, closed: &AtomicBool) {
    let mut st = FeedState::default();
    loop {
        if closed.load(Ordering::Relaxed) {
            return;
        }
        let seen = engine.changes.current();
        if let Some(m) = engine.poll_feed(target, &mut st)
            && send(writer, &m).is_err()
        {
            return;
        }
        engine.changes.wait(seen, Duration::from_millis(250));
    }
}

/// A connection to a running server.
pub struct Client {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    next_id: AtomicU64,
}

impl Client {
    /// Connects to a server at `addr` (`host:port`).
    pub fn connect(addr: &str) -> Result<Client> {
        let s = TcpStream::connect(addr).with_context(|| format!("no Velay server at {addr}"))?;
        s.set_nodelay(true)?;
        Ok(Client { writer: s.try_clone()?, reader: BufReader::new(s), next_id: AtomicU64::new(1) })
    }

    /// Connects to the project's server, starting one (`velay serve`) in the background if
    /// none is running.
    pub fn for_project(root: &Path, autostart: bool) -> Result<Client> {
        let project = Project::open(root)?;
        if let Some(info) = project.read_server_info()
            && let Ok(c) = Client::connect(&info.addr)
        {
            return Ok(c);
        }
        if !autostart {
            bail!("no Velay server is running for {}; start one with `velay serve`", root.display());
        }
        let _ = std::fs::remove_file(project.server_info_path());
        let exe = std::env::current_exe()?;
        let log = std::fs::File::create(root.join(".velay/server.log"))?;
        std::process::Command::new(exe)
            .arg("serve")
            .arg("--project")
            .arg(root)
            .stdin(std::process::Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()
            .context("could not start the Velay server")?;
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(20) {
            if let Some(info) = project.read_server_info()
                && let Ok(c) = Client::connect(&info.addr)
            {
                return Ok(c);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        bail!("the Velay server did not start; see {}", root.join(".velay/server.log").display())
    }

    /// Calls an engine method and waits for its result.
    pub fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut s = serde_json::to_string(&json!({"id": id, "method": method, "params": params}))?;
        s.push('\n');
        self.writer.write_all(s.as_bytes())?;
        loop {
            let mut line = String::new();
            if self.reader.read_line(&mut line)? == 0 {
                bail!("the Velay server closed the connection");
            }
            let v: Value = serde_json::from_str(&line)?;
            if v.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(e) = v.get("error") {
                bail!("{}", e.as_str().unwrap_or(&e.to_string()));
            }
            return Ok(v.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    /// Turns this connection into a live feed of `target` (`trunk`, `branch:<name>` or
    /// `session:<name>`): a snapshot, then deltas. Each call to the returned iterator blocks
    /// until the next update; apply updates in order with [`Update::apply`].
    pub fn subscribe(mut self, target: &str) -> Result<impl Iterator<Item = Update> + use<>> {
        self.call("subscribe", json!({"target": target}))?;
        let reader = self.reader;
        Ok(reader.lines().map_while(Result::ok).filter_map(|line| Update::from_json(serde_json::from_str(&line).ok()?)))
    }
}
