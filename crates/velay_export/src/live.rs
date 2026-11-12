//! The live web preview (`velay web`): serves a web export over HTTP with the project's files
//! read live from the project folder, so a phone or a browser watching it sees what agents
//! build without re-exporting.
//!
//! ```text
//! GET /                     dist/web/index.html, plus a script that reloads on changes
//! GET /project/velay.json   from the project folder, as it is now
//! GET /project/world.json   (the trunk world the dev server keeps saving)
//! GET /project/assets/...
//! GET /project/manifest.json the project's file list, made on each request
//! GET /__velay/version      a stamp of the project and the build; it changes when either does
//! GET /<anything else>      from dist/web (the wasm, its JS glue, the icon)
//! ```
//!
//! Only the shippable parts of the project are served (what [`bundle::stage_project`] would
//! copy); `.velay/`, hidden files and paths that climb out with `..` are refused.
//!
//! The page polls the version and reloads when it changes, which restarts the game from the
//! saved world: this shows what was built, not a session in play.

use crate::bundle::{MANIFEST, PROJECT_DIR};
use anyhow::{Context, Result};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Where the page asks whether anything changed.
pub const VERSION_PATH: &str = "/__velay/version";

/// How often the page asks, in milliseconds.
const POLL_MS: u32 = 1000;

/// What a live preview serves: a web export and the project it was made from.
#[derive(Clone, Debug)]
pub struct Live {
    /// The web export (`dist/web`), holding `index.html` and the wasm.
    pub dist: PathBuf,
    /// The project folder (`velay.json`, `world.json`, `assets/`).
    pub project: PathBuf,
}

/// One HTTP answer.
#[derive(Debug)]
pub struct Response {
    /// HTTP status code.
    pub status: u16,
    /// `Content-Type` header.
    pub content_type: &'static str,
    /// The body.
    pub body: Vec<u8>,
}

impl Response {
    fn ok(content_type: &'static str, body: Vec<u8>) -> Response {
        Response { status: 200, content_type, body }
    }

    fn error(status: u16, msg: impl Into<String>) -> Response {
        Response { status, content_type: "text/plain; charset=utf-8", body: msg.into().into_bytes() }
    }
}

impl Live {
    /// Answers a `GET` for `path` (the request target, query string allowed).
    pub fn respond(&self, path: &str) -> Response {
        let path = path.split(['?', '#']).next().unwrap_or("/");
        if path == VERSION_PATH {
            return Response::ok("text/plain; charset=utf-8", self.version().into_bytes());
        }
        let Some(rel) = clean(path) else {
            return Response::error(400, format!("{path} is not a path this preview serves"));
        };
        if rel.is_empty() || rel == "index.html" {
            return match std::fs::read_to_string(self.dist.join("index.html")) {
                Ok(html) => Response::ok("text/html; charset=utf-8", with_reload(&html).into_bytes()),
                Err(e) => Response::error(500, format!("no index.html in {}: {e}", self.dist.display())),
            };
        }
        if let Some(file) = rel.strip_prefix(PROJECT_DIR).and_then(|r| r.strip_prefix('/')) {
            if file == MANIFEST {
                let files = project_files(&self.project);
                let body = serde_json::json!({ "files": files, "stamp": self.version() });
                return Response::ok("application/json", body.to_string().into_bytes());
            }
            if !shippable(file) {
                return Response::error(404, format!("{file} is not part of the project the game ships with"));
            }
            return read(&self.project.join(file), file);
        }
        read(&self.dist.join(&rel), &rel)
    }

    /// A stamp of everything the page shows: the project's shippable files and the build's
    /// `index.html` and wasm. Any edit, new asset or rebuild changes it.
    pub fn version(&self) -> String {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for f in project_files(&self.project) {
            f.hash(&mut h);
            let p = self.project.join(&f);
            // The world is small enough to hash; assets are compared by size and time.
            if f == "world.json" || f == "velay.json" {
                std::fs::read(&p).unwrap_or_default().hash(&mut h);
            } else {
                stamp(&p).hash(&mut h);
            }
        }
        if let Ok(entries) = std::fs::read_dir(&self.dist) {
            let mut built: Vec<_> = entries
                .flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "wasm" || x == "html"))
                .map(|e| (e.file_name(), stamp(&e.path())))
                .collect();
            built.sort();
            built.hash(&mut h);
        }
        format!("{:016x}", h.finish())
    }

    /// Serves until the process ends, one thread per connection.
    pub fn serve(self, listener: TcpListener) -> Result<()> {
        let live = std::sync::Arc::new(self);
        for stream in listener.incoming().flatten() {
            let live = live.clone();
            std::thread::spawn(move || {
                if let Err(e) = handle(&live, stream) {
                    log::debug!("web preview request: {e:#}");
                }
            });
        }
        Ok(())
    }
}

/// Reads one request from `stream` and answers it.
fn handle(live: &Live, stream: TcpStream) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    // Drain the headers; nothing in them changes the answer.
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
    }
    let mut parts = line.split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or("/"));
    let r = match method {
        "GET" | "HEAD" => live.respond(target),
        _ => Response::error(405, format!("{method} is not supported; the preview only serves files")),
    };
    let mut out = stream;
    write!(
        out,
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        r.status,
        reason(r.status),
        r.content_type,
        r.body.len()
    )?;
    if method != "HEAD" {
        out.write_all(&r.body)?;
    }
    out.flush().context("sending the answer")
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Internal Server Error",
    }
}

/// The request path as a relative path with `/` separators, or `None` when it climbs out
/// (`..`), names a hidden file or folder, or isn't plain text.
fn clean(path: &str) -> Option<String> {
    let path = percent_decode(path)?;
    let mut parts = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            s if s.starts_with('.') || s.contains('\\') => return None,
            s => parts.push(s),
        }
    }
    Some(parts.join("/"))
}

/// Decodes `%XX` escapes; `None` for broken escapes or text that isn't UTF-8.
fn percent_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Whether `file` (relative to the project) is something an export ships.
fn shippable(file: &str) -> bool {
    file == "velay.json" || file == "world.json" || file.starts_with("assets/")
}

/// The project's shippable files, sorted, as `stage_project` would list them.
pub fn project_files(root: &Path) -> Vec<String> {
    let mut files: Vec<String> =
        ["velay.json", "world.json"].into_iter().filter(|f| root.join(f).is_file()).map(String::from).collect();
    let mut assets = Vec::new();
    walk(&root.join("assets"), "assets", &mut assets);
    assets.sort();
    files.extend(assets);
    files
}

fn walk(dir: &Path, rel: &str, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let r = format!("{rel}/{name}");
        if e.file_type().is_ok_and(|t| t.is_dir()) {
            walk(&e.path(), &r, out);
        } else {
            out.push(r);
        }
    }
}

/// Size and modification time, which change when a file is rewritten.
fn stamp(p: &Path) -> (u64, Option<std::time::SystemTime>) {
    std::fs::metadata(p).map(|m| (m.len(), m.modified().ok())).unwrap_or((0, None))
}

fn read(path: &Path, rel: &str) -> Response {
    match std::fs::read(path) {
        Ok(body) => Response::ok(content_type(rel), body),
        Err(_) => Response::error(404, format!("{rel} is not in the build or the project")),
    }
}

fn content_type(rel: &str) -> &'static str {
    match rel.rsplit('.').next().unwrap_or("").to_ascii_lowercase().as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "wasm" => "application/wasm",
        "json" => "application/json",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "glb" => "model/gltf-binary",
        "gltf" => "model/gltf+json",
        "wav" => "audio/wav",
        "ogg" => "audio/ogg",
        "mp3" => "audio/mpeg",
        "css" => "text/css; charset=utf-8",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// The export's page with a script that reloads it when [`Live::version`] changes.
fn with_reload(html: &str) -> String {
    let script = format!(
        r#"<script>
  // Velay live preview: reload when the project or the build changes.
  (() => {{
    let seen = null;
    setInterval(async () => {{
      try {{
        const v = await (await fetch("{VERSION_PATH}", {{ cache: "no-store" }})).text();
        if (seen !== null && v !== seen) location.reload();
        seen = v;
      }} catch (_) {{ /* the preview server is restarting; ask again next time */ }}
    }}, {POLL_MS});
  }})();
</script>
"#
    );
    match html.rfind("</body>") {
        Some(i) => format!("{}{script}{}", &html[..i], &html[i..]),
        None => format!("{html}{script}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (tempdir::Dir, Live) {
        let d = tempdir::Dir::new();
        let (dist, project) = (d.0.join("dist"), d.0.join("proj"));
        std::fs::create_dir_all(dist.join("x")).unwrap();
        std::fs::create_dir_all(project.join("assets/models")).unwrap();
        std::fs::create_dir_all(project.join(".velay")).unwrap();
        std::fs::write(dist.join("index.html"), "<html><body>game</body></html>").unwrap();
        std::fs::write(dist.join("velay_game_bg.wasm"), b"\0asm").unwrap();
        std::fs::write(project.join("velay.json"), r#"{"name":"t"}"#).unwrap();
        std::fs::write(project.join("world.json"), "{}").unwrap();
        std::fs::write(project.join("assets/models/hero.glb"), b"glb").unwrap();
        std::fs::write(project.join("assets/.DS_Store"), b"x").unwrap();
        std::fs::write(project.join(".velay/ops.jsonl"), b"secret").unwrap();
        (d, Live { dist, project })
    }

    /// A temp folder removed on drop (no extra dependency for one test module).
    mod tempdir {
        pub struct Dir(pub std::path::PathBuf);
        impl Dir {
            pub fn new() -> Dir {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let p = std::env::temp_dir().join(format!("velay-live-{}-{n}", std::process::id()));
                let _ = std::fs::remove_dir_all(&p);
                std::fs::create_dir_all(&p).unwrap();
                Dir(p)
            }
        }
        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    #[test]
    fn index_gets_the_reload_script_inside_body() {
        let (_d, live) = fixture();
        let r = live.respond("/");
        assert_eq!(r.status, 200);
        let html = String::from_utf8(r.body).unwrap();
        assert!(html.contains(VERSION_PATH));
        assert!(html.find(VERSION_PATH).unwrap() < html.find("</body>").unwrap());
    }

    #[test]
    fn project_files_are_read_live() {
        let (_d, live) = fixture();
        assert_eq!(live.respond("/project/world.json").body, b"{}");
        std::fs::write(live.project.join("world.json"), r#"{"entities":[]}"#).unwrap();
        assert_eq!(live.respond("/project/world.json?t=1").body, br#"{"entities":[]}"#);
        assert_eq!(live.respond("/project/assets/models/hero.glb").content_type, "model/gltf-binary");
        assert_eq!(live.respond("/velay_game_bg.wasm").content_type, "application/wasm");
    }

    #[test]
    fn manifest_lists_shippable_files_only() {
        let (_d, live) = fixture();
        let m: serde_json::Value = serde_json::from_slice(&live.respond("/project/manifest.json").body).unwrap();
        assert_eq!(m["files"], serde_json::json!(["velay.json", "world.json", "assets/models/hero.glb"]));
    }

    #[test]
    fn private_and_escaping_paths_are_refused() {
        let (_d, live) = fixture();
        for p in [
            "/project/.velay/ops.jsonl",
            "/project/%2evelay/ops.jsonl",
            "/../proj/velay.json",
            "/project/../../etc/passwd",
            "/project/assets/.DS_Store",
            "/%zz",
        ] {
            assert_eq!(live.respond(p).status, 400, "{p}");
        }
        assert_eq!(live.respond("/project/dist/web/index.html").status, 404);
    }

    #[test]
    fn version_changes_with_the_world_and_the_build() {
        let (_d, live) = fixture();
        let a = live.version();
        assert_eq!(a, live.version(), "stable while nothing changes");
        std::fs::write(live.project.join("world.json"), r#"{"x":1}"#).unwrap();
        let b = live.version();
        assert_ne!(a, b);
        std::fs::write(live.dist.join("velay_game_bg.wasm"), b"\0asm-rebuilt").unwrap();
        assert_ne!(b, live.version());
    }

    #[test]
    fn serves_over_http() {
        let (_d, live) = fixture();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || live.serve(listener));
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(b"GET /project/velay.json HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        let mut text = String::new();
        std::io::Read::read_to_string(&mut s, &mut text).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK"), "{text}");
        assert!(text.ends_with(r#"{"name":"t"}"#), "{text}");
    }
}
