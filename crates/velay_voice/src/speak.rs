//! Text to speech inside Velay: Kokoro (82M parameters, Apache-2.0) speaking with one voice,
//! Bella, on this machine. The model is fetched once from Hugging Face at a pinned revision, each
//! file checked against its hash: about 330 MB, kept in `~/.velay/models/` (or
//! `VELAY_SPEECH_MODEL`, a folder that already holds the files). Nobody installs a system voice.

use crate::model::fetch;
use any_tts::models::kokoro::KokoroModel;
use any_tts::traits::TtsModel;
use any_tts::{ModelType, SynthesisRequest, TtsConfig};
use anyhow::{Context, Result, anyhow};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

const REPO: &str = "https://huggingface.co/hexgrad/Kokoro-82M/resolve/f3ff3571791e39611d31c381e3a41a3af07b4987";

/// The voice Velay speaks with: the owner's choice after listening to Kokoro's.
pub const VOICE: &str = "af_bella";

/// The files the voice loads, with their SHA-256.
pub const FILES: [(&str, &str); 3] = [
    ("config.json", "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f"),
    ("voices/af_bella.pt", "8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6"),
    ("kokoro-v1_0.pth", "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4"),
];

/// The sample rate the voice speaks at.
pub const SAMPLE_RATE: u32 = 24_000;

/// Where the voice is, or would be downloaded to.
pub fn dir() -> PathBuf {
    if let Some(d) = std::env::var_os("VELAY_SPEECH_MODEL") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from);
    home.unwrap_or_else(std::env::temp_dir).join(".velay/models/kokoro-82m")
}

/// Whether every file is already there (tests skip themselves when it isn't).
pub fn present() -> bool {
    FILES.iter().all(|(name, _)| dir().join(name).is_file())
}

/// Makes sure the voice is on disk, downloading what's missing. `progress` is told what's
/// happening, for the studio's quiet progress note. Returns the voice's folder.
pub fn ensure(progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    let dir = dir();
    fetch(&dir, REPO, &FILES, "voice", progress)?;
    Ok(dir)
}

/// The loaded voice: text in, [`SAMPLE_RATE`] mono samples out.
pub struct Voice {
    model: KokoroModel,
}

impl Voice {
    /// Loads the voice from a folder holding [`FILES`] (about a second).
    pub fn load(dir: &Path) -> Result<Self> {
        let model = KokoroModel::load(TtsConfig::new(ModelType::Kokoro).with_model_path(dir.display().to_string()))
            .map_err(|e| anyhow!("{e}"))
            .with_context(|| format!("loading the voice from {}", dir.display()))?;
        // The pronunciation dictionary, now instead of during the first line spoken.
        let _ = any_tts::models::kokoro::phonemizer::prewarm("en");
        Ok(Self { model })
    }

    /// Speaks `text`. Takes about half as long as the audio it makes, so long text is best
    /// given a sentence at a time ([`sentences`]) and played as each one is ready.
    pub fn speak(&self, text: &str) -> Result<Vec<f32>> {
        let request = SynthesisRequest::new(text).with_language("en").with_voice(VOICE);
        let audio = self.model.synthesize(&request).map_err(|e| anyhow!("couldn't speak {text:?}: {e}"))?;
        Ok(audio.samples)
    }
}

/// What the [`Speaker`] reports, for the studio's progress note.
#[derive(Clone, Debug, PartialEq)]
pub enum Said {
    /// Progress while the voice is fetched or loaded; empty when it's done.
    Note(String),
    /// The voice can't be used (no connection, a bad download); whoever asked should fall back.
    Failed(String),
}

/// Speaks lines in the background: fetches and loads the voice once, then makes each line a
/// sentence at a time and plays it, so the first words are heard while the rest are made. A new
/// line or [`Speaker::stop`] cuts off whatever is being said. Dropping it stops it.
pub struct Speaker {
    lines: Sender<(u64, String)>,
    /// Bumped by every stop: a line or a sentence made under an older value is dropped.
    turn: Arc<AtomicU64>,
    ready: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
    talking: Arc<AtomicBool>,
    /// Lines sent and not yet finished (or dropped): being made, playing or waiting their turn.
    pending: Arc<AtomicUsize>,
    /// Progress and failure, as they happen.
    pub events: Receiver<Said>,
}

impl Speaker {
    /// Starts the voice's thread. It downloads the voice first if it isn't there yet.
    pub fn start() -> Self {
        let (lines, rx) = channel::<(u64, String)>();
        let (events_tx, events) = channel();
        let turn = Arc::new(AtomicU64::new(0));
        let ready = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicBool::new(false));
        let talking = Arc::new(AtomicBool::new(false));
        let pending = Arc::new(AtomicUsize::new(0));
        let (t, r, f, k, p) = (turn.clone(), ready.clone(), failed.clone(), talking.clone(), pending.clone());
        std::thread::Builder::new()
            .name("velay-voice".into())
            .spawn(move || {
                if let Err(e) = run(&rx, &events_tx, &t, &r, &k, &p) {
                    f.store(true, Ordering::Relaxed);
                    let _ = events_tx.send(Said::Failed(format!("{e:#}")));
                }
                k.store(false, Ordering::Relaxed);
            })
            .expect("starting the voice's thread");
        Self { lines, turn, ready, failed, talking, pending, events }
    }

    /// Whether the voice is loaded and can speak now.
    pub fn ready(&self) -> bool {
        self.ready.load(Ordering::Relaxed) && !self.failed.load(Ordering::Relaxed)
    }

    /// Whether the voice gave up (see [`Said::Failed`]).
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    /// Whether sound is coming out right now (the microphone is shut meanwhile).
    pub fn talking(&self) -> bool {
        self.talking.load(Ordering::Relaxed)
    }

    /// Whether anything is being made, said or waiting to be said.
    pub fn busy(&self) -> bool {
        self.talking() || self.pending.load(Ordering::SeqCst) > 0
    }

    /// Says `text`, cutting off whatever was being said.
    pub fn say(&self, text: &str) {
        self.stop();
        self.then(text);
    }

    /// Says `text` after whatever is being said, cutting nothing off. A later [`Speaker::say`] or
    /// [`Speaker::stop`] drops it if it hasn't been said yet.
    pub fn then(&self, text: &str) {
        self.pending.fetch_add(1, Ordering::SeqCst);
        if self.lines.send((self.turn.load(Ordering::SeqCst), text.to_string())).is_err() {
            self.pending.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Stops talking at once, and drops anything still waiting to be said.
    pub fn stop(&self) {
        self.turn.fetch_add(1, Ordering::SeqCst);
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The voice's thread: load, then speak each line until the [`Speaker`] is dropped.
fn run(
    lines: &Receiver<(u64, String)>,
    events: &Sender<Said>,
    turn: &AtomicU64,
    ready: &AtomicBool,
    talking: &AtomicBool,
    pending: &AtomicUsize,
) -> Result<()> {
    let dir = ensure(&mut |note| {
        let _ = events.send(Said::Note(note.to_string()));
    })?;
    let _ = events.send(Said::Note("Warming up the voice".into()));
    let voice = Voice::load(&dir)?;
    let _ = events.send(Said::Note(String::new()));
    ready.store(true, Ordering::Relaxed);
    let current = |at: u64| turn.load(Ordering::SeqCst) == at;
    let file = std::env::temp_dir().join(format!("velay-voice-{}.wav", std::process::id()));
    while let Ok((at, line)) = lines.recv() {
        let said = say_line(&voice, &file, &line, &current, at, talking);
        pending.fetch_sub(1, Ordering::SeqCst);
        said?;
    }
    let _ = std::fs::remove_file(&file);
    Ok(())
}

/// Says one line a sentence at a time, stopping as soon as its turn has passed.
fn say_line(
    voice: &Voice,
    file: &Path,
    line: &str,
    current: &dyn Fn(u64) -> bool,
    at: u64,
    talking: &AtomicBool,
) -> Result<()> {
    {
        for sentence in sentences(line) {
            if !current(at) {
                break;
            }
            let samples = voice.speak(&sentence)?;
            if !current(at) {
                break;
            }
            std::fs::write(file, crate::wav::encode_at(&samples, SAMPLE_RATE))
                .with_context(|| format!("writing {}", file.display()))?;
            let Some(mut player) = play(file) else { break };
            talking.store(true, Ordering::Relaxed);
            loop {
                if !current(at) {
                    let _ = player.kill();
                    let _ = player.wait();
                    break;
                }
                if !matches!(player.try_wait(), Ok(None)) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            talking.store(false, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Plays a WAV file with the system's player (`afplay` on macOS, `aplay` on Linux).
fn play(file: &Path) -> Option<std::process::Child> {
    let player = if cfg!(target_os = "macos") { "afplay" } else { "aplay" };
    let mut cmd = Command::new(player);
    if player == "aplay" {
        cmd.arg("-q");
    }
    cmd.arg(file).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().ok()
}

/// Splits what's to be said into sentences, so the first can be heard while the rest are made.
/// A sentence ends at `.`, `!` or `?` followed by a space; very short pieces ("No.", "3.") stay
/// with what follows, which also keeps most abbreviations and list numbers whole.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut chars = text.trim().chars().peekable();
    while let Some(c) = chars.next() {
        current.push(c);
        let ends = matches!(c, '.' | '!' | '?') && chars.peek().is_some_and(|n| n.is_whitespace());
        if ends && current.trim().chars().count() >= 12 {
            out.push(current.trim().to_string());
            current.clear();
        }
    }
    if !current.trim().is_empty() {
        out.push(current.trim().to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_said_splits_into_sentences() {
        assert_eq!(
            sentences("The tower is ready. Want it taller? I can do that!  "),
            ["The tower is ready.", "Want it taller?", "I can do that!"]
        );
        // Short pieces ride along; a number's point and an unfinished line aren't sentence ends.
        assert_eq!(sentences("No. It's 2.5 metres tall"), ["No. It's 2.5 metres tall"]);
        assert!(sentences("   ").is_empty());
    }
}
