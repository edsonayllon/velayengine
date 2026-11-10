//! Process and file helpers shared by the target builders.

use anyhow::{Context, Result, bail};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Runs `cmd`, streaming its output, and fails if it exits non-zero or runs past `timeout`.
/// Every external tool goes through here so a hung build fails in minutes, not hours.
pub fn run(cmd: &mut Command, timeout: Duration) -> Result<()> {
    let desc = describe(cmd);
    eprintln!("  $ {desc}");
    let mut child = cmd.stdin(Stdio::null()).spawn().with_context(|| format!("could not start `{desc}`"))?;
    let t0 = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            if status.success() {
                return Ok(());
            }
            bail!("`{desc}` failed ({status})");
        }
        if t0.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            bail!("`{desc}` timed out after {}s and was stopped", timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Runs `cmd` and returns its stdout; stderr passes through. Same timeout rules as [`run`].
pub fn output(cmd: &mut Command, timeout: Duration) -> Result<String> {
    let desc = describe(cmd);
    let child =
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).spawn().with_context(|| format!("could not start `{desc}`"))?;
    let pid = child.id();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(child.wait_with_output());
    });
    match rx.recv_timeout(timeout) {
        Ok(out) => {
            let out = out?;
            if !out.status.success() {
                bail!("`{desc}` failed ({})", out.status);
            }
            Ok(String::from_utf8_lossy(&out.stdout).into_owned())
        }
        Err(_) => {
            let _ = Command::new("kill").arg(pid.to_string()).status();
            bail!("`{desc}` timed out after {}s and was stopped", timeout.as_secs())
        }
    }
}

/// Like [`run`], but also returns stderr (still echoed live), for tools that report on stderr
/// (`rustc --print native-static-libs`).
pub fn run_capturing_stderr(cmd: &mut Command, timeout: Duration) -> Result<String> {
    use std::io::BufRead;
    let desc = describe(cmd);
    eprintln!("  $ {desc}");
    let mut child =
        cmd.stdin(Stdio::null()).stderr(Stdio::piped()).spawn().with_context(|| format!("could not start `{desc}`"))?;
    let stderr = child.stderr.take().context("no stderr")?;
    let reader = std::thread::spawn(move || {
        let mut all = String::new();
        for line in std::io::BufReader::new(stderr).lines().map_while(Result::ok) {
            eprintln!("{line}");
            all.push_str(&line);
            all.push('\n');
        }
        all
    });
    let t0 = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if t0.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            bail!("`{desc}` timed out after {}s and was stopped", timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let text = reader.join().unwrap_or_default();
    if !status.success() {
        bail!("`{desc}` failed ({status})");
    }
    Ok(text)
}

/// True when `program` can be started (found on PATH).
pub fn has_tool(program: &str) -> bool {
    Command::new(program).arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok()
}

fn describe(cmd: &Command) -> String {
    let mut s = cmd.get_program().to_string_lossy().into_owned();
    for a in cmd.get_args() {
        s.push(' ');
        s.push_str(&a.to_string_lossy());
    }
    s
}

/// Minutes, for timeouts.
pub fn mins(n: u64) -> Duration {
    Duration::from_secs(n * 60)
}

/// Writes `contents` to `path`, creating parent folders.
pub fn write(path: &Path, contents: impl AsRef<[u8]>) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).with_context(|| format!("creating {}", p.display()))?;
    }
    std::fs::write(path, contents).with_context(|| format!("writing {}", path.display()))
}

/// Writes only when the contents differ, so generated sources don't trigger rebuilds.
pub fn write_if_changed(path: &Path, contents: &str) -> Result<()> {
    if std::fs::read_to_string(path).is_ok_and(|old| old == contents) {
        return Ok(());
    }
    write(path, contents)
}

/// Removes `path` (file or folder) if it exists.
pub fn remove(path: &Path) -> Result<()> {
    if path.is_dir() {
        std::fs::remove_dir_all(path).with_context(|| format!("removing {}", path.display()))?;
    } else if path.exists() {
        std::fs::remove_file(path).with_context(|| format!("removing {}", path.display()))?;
    }
    Ok(())
}

/// Copies a folder tree, skipping names `skip` returns true for. Returns the relative paths
/// of the files copied, sorted, with `/` separators.
pub fn copy_tree(from: &Path, to: &Path, skip: &dyn Fn(&str) -> bool) -> Result<Vec<String>> {
    let mut files = Vec::new();
    copy_rec(from, to, Path::new(""), skip, &mut files)?;
    files.sort();
    Ok(files)
}

fn copy_rec(from: &Path, to: &Path, rel: &Path, skip: &dyn Fn(&str) -> bool, files: &mut Vec<String>) -> Result<()> {
    std::fs::create_dir_all(to.join(rel))?;
    let mut entries: Vec<_> = std::fs::read_dir(from.join(rel))?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name().to_string_lossy().into_owned();
        if skip(&name) {
            continue;
        }
        let r = rel.join(&name);
        if e.file_type()?.is_dir() {
            copy_rec(from, to, &r, skip, files)?;
        } else {
            std::fs::copy(from.join(&r), to.join(&r)).with_context(|| format!("copying {}", r.display()))?;
            files.push(r.to_string_lossy().replace('\\', "/"));
        }
    }
    Ok(())
}

/// Escapes text for an XML/plist string value.
pub fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}
