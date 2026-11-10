//! The speech model's files: OpenAI's Whisper `base.en`, fetched once from Hugging Face at a
//! pinned revision, each file checked against its hash before it's used. About 290 MB, kept in
//! `~/.velay/models/` (or `VELAY_VOICE_MODEL`, a folder that already holds the three files).

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const REPO: &str = "https://huggingface.co/openai/whisper-base.en/resolve/911407f4214e0e1d82085af863093ec0b66f9cd6";

/// The files the transcriber loads, with their SHA-256.
pub const FILES: [(&str, &str); 3] = [
    ("config.json", "160c1df40a60d4ef5a6014d536fd845c33aabfd1f318458ac7f87cfe91ebbe76"),
    ("tokenizer.json", "5eb60cec1e77aeeb6869a2bb5a8e01a84c3fe5d072d75369343021fe6f5310d0"),
    ("model.safetensors", "d4dd5542fd6a1d35639e21384238f3bfe6c557c849d392b5905d33ee29e71db5"),
];

/// Where the model is, or would be downloaded to.
pub fn dir() -> PathBuf {
    if let Some(d) = std::env::var_os("VELAY_VOICE_MODEL") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from);
    home.unwrap_or_else(std::env::temp_dir).join(".velay/models/whisper-base.en")
}

/// Whether every file is already there (tests skip themselves when it isn't).
pub fn present() -> bool {
    FILES.iter().all(|(name, _)| dir().join(name).is_file())
}

/// A file's SHA-256, by the system tool (`shasum` on macOS, `sha256sum` on Linux).
fn sha256(file: &Path) -> Result<String> {
    let run = |program: &str, args: &[&str]| {
        let out = Command::new(program).args(args).arg(file).stderr(Stdio::null()).output().ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).split_whitespace().next().unwrap_or("").to_string())
    };
    run("shasum", &["-a", "256"])
        .or_else(|| run("sha256sum", &[]))
        .context("no shasum or sha256sum to check the download with")
}

/// Makes sure the model is on disk, downloading what's missing. `progress` is told what's
/// happening, for the studio's quiet progress note. Returns the model's folder.
pub fn ensure(progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    let dir = dir();
    fetch(&dir, REPO, &FILES, "speech model", progress)?;
    Ok(dir)
}

/// Downloads into `dir` whichever of `files` (name, SHA-256) aren't there yet, from `repo` (a
/// pinned revision's URL). A file only takes its name once its hash matches, so a cut-off or
/// tampered download is never loaded. `what` names the model in notes and errors.
pub(crate) fn fetch(
    dir: &Path,
    repo: &str,
    files: &[(&str, &str)],
    what: &str,
    progress: &mut dyn FnMut(&str),
) -> Result<()> {
    for (name, sha) in files {
        let file = dir.join(name);
        if file.is_file() {
            continue;
        }
        let folder = file.parent().unwrap_or(dir);
        std::fs::create_dir_all(folder).with_context(|| format!("creating {}", folder.display()))?;
        progress(&format!("Getting the {what} ({name}), once"));
        let part = dir.join(format!("{name}.part"));
        // -C - resumes a download that was cut off; the time limit is for a stalled connection.
        let status = Command::new("curl")
            .args(["-fsSL", "-C", "-", "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "60", "-o"])
            .arg(&part)
            .arg(format!("{repo}/{name}"))
            .stdin(Stdio::null())
            .status()
            .with_context(|| format!("couldn't run curl to download the {what}"))?;
        if !status.success() {
            bail!(
                "couldn't download the {what} ({name}): check the connection and try again; it resumes where it stopped"
            );
        }
        let got = sha256(&part)?;
        if got != *sha {
            let _ = std::fs::remove_file(&part);
            bail!("the downloaded {what} file {name} doesn't match its pinned hash (got {got}); it was discarded");
        }
        std::fs::rename(&part, &file)?;
    }
    Ok(())
}
