//! The microphone, as a channel of what was heard. One thread owns the audio stream; another
//! finds utterances and transcribes them, so a slow transcription never drops audio.

use crate::{Endpointer, SAMPLE_RATE, Transcriber, model, wav};
use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

/// Whether the system lets this app use the microphone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// The person hasn't been asked: opening the microphone shows the system's prompt.
    NotAsked,
    Allowed,
    /// Refused (or restricted): only the system's settings can change it.
    Denied,
}

/// The person's answer to [`request`] in this run: 0 none yet, 1 allowed, 2 refused. The
/// system's own status is read once per process and then cached by AVFoundation, so an answer
/// given while the app is open is only ever seen here.
static ANSWER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(target_os = "macos")]
#[link(name = "AVFoundation", kind = "framework")]
unsafe extern "C" {
    static AVMediaTypeAudio: *const objc2::runtime::AnyObject;
}

/// Reads the microphone permission without asking for it, so an app can explain itself before
/// the system's prompt appears. Systems with no such permission report `Allowed`.
pub fn access() -> Access {
    match ANSWER.load(Ordering::Relaxed) {
        1 => return Access::Allowed,
        2 => return Access::Denied,
        _ => {}
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: a class method taking the framework's own constant and returning an NSInteger.
        let status: isize = unsafe {
            objc2::msg_send![objc2::class!(AVCaptureDevice), authorizationStatusForMediaType: AVMediaTypeAudio]
        };
        match status {
            0 => Access::NotAsked,
            3 => Access::Allowed,
            _ => Access::Denied,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        Access::Allowed
    }
}

/// Asks the system for the microphone: its prompt appears if the person hasn't answered before.
/// Returns at once; [`access`] reports the answer when it's given.
pub fn request() {
    #[cfg(target_os = "macos")]
    {
        let answered = block2::RcBlock::new(|granted: objc2::runtime::Bool| {
            ANSWER.store(if granted.as_bool() { 1 } else { 2 }, Ordering::Relaxed);
        });
        // SAFETY: a class method taking the framework's constant and a block it copies and
        // calls once with a BOOL.
        unsafe {
            let _: () = objc2::msg_send![
                objc2::class!(AVCaptureDevice),
                requestAccessForMediaType: AVMediaTypeAudio,
                completionHandler: &*answered
            ];
        }
    }
}

/// Something the listener reports.
#[derive(Clone, Debug, PartialEq)]
pub enum Heard {
    /// The person started (true) or stopped (false) talking.
    Speaking(bool),
    /// What they said.
    Text(String),
    /// A quiet progress note (the first-run model download).
    Note(String),
    /// Listening stopped; the reason says what to do.
    Failed(String),
}

/// A running listener. Dropping it stops listening.
pub struct Listener {
    /// What was heard, in order.
    pub events: Receiver<Heard>,
    stop: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
}

impl Listener {
    /// Stops (or resumes) taking in sound. The studio mutes it while it speaks: with no echo
    /// cancellation, the microphone hears the speakers, and the studio's own voice would be
    /// taken for the person interrupting.
    pub fn mute(&self, on: bool) {
        self.muted.store(on, Ordering::Relaxed);
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Starts listening on the default microphone. Returns at once: the model loads (and, the first
/// time, downloads) in the background, reported as [`Heard::Note`]s.
pub fn listen() -> Listener {
    let (events, rx) = channel();
    let stop = Arc::new(AtomicBool::new(false));
    let muted = Arc::new(AtomicBool::new(false));
    let muted_b = muted.clone();
    let (audio_tx, audio_rx) = channel::<Vec<f32>>();
    let (stop_a, stop_b, fail) = (stop.clone(), stop.clone(), events.clone());
    std::thread::spawn(move || {
        if let Err(e) = capture(audio_tx, &stop_a) {
            let _ = fail.send(Heard::Failed(format!("{e:#}")));
        }
    });
    std::thread::spawn(move || {
        if let Err(e) = hear(audio_rx, &events, &stop_b, &muted_b) {
            let _ = events.send(Heard::Failed(format!("{e:#}")));
        }
    });
    Listener { events: rx, stop, muted }
}

/// Owns the input stream until told to stop, sending 16 kHz mono chunks.
fn capture(out: Sender<Vec<f32>>, stop: &AtomicBool) -> Result<()> {
    let device = cpal::default_host().default_input_device().context("no microphone was found")?;
    let config = device.default_input_config().context("the microphone has no usable format")?;
    if config.sample_format() != cpal::SampleFormat::F32 {
        bail!("the microphone's sample format ({:?}) isn't supported yet", config.sample_format());
    }
    let channels = config.channels() as usize;
    let rate = config.sample_rate();
    let stream = device
        .build_input_stream(
            config.into(),
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                let mono: Vec<f32> =
                    data.chunks(channels.max(1)).map(|c| c.iter().sum::<f32>() / c.len() as f32).collect();
                let _ = out.send(wav::resample(&mono, rate, SAMPLE_RATE));
            },
            |e| eprintln!("microphone: {e}"),
            None,
        )
        .context("couldn't open the microphone: allow microphone access for this app in System Settings")?;
    stream.play().context("couldn't start the microphone")?;
    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    Ok(())
}

/// Loads the model, then turns audio into [`Heard`] events until the audio ends or it's stopped.
fn hear(audio: Receiver<Vec<f32>>, events: &Sender<Heard>, stop: &AtomicBool, muted: &AtomicBool) -> Result<()> {
    let dir = model::ensure(&mut |note| {
        let _ = events.send(Heard::Note(note.to_string()));
    })?;
    let mut model = Transcriber::load(&dir)?;
    let _ = events.send(Heard::Note(String::new()));
    let mut endpointer = Endpointer::new();
    let mut speaking = false;
    while !stop.load(Ordering::Relaxed) {
        let Ok(chunk) = audio.recv_timeout(std::time::Duration::from_millis(200)) else { continue };
        if muted.load(Ordering::Relaxed) {
            endpointer.reset();
            if speaking {
                speaking = false;
                let _ = events.send(Heard::Speaking(false));
            }
            continue;
        }
        let done = endpointer.push(&chunk);
        if endpointer.speaking() != speaking && done.is_empty() {
            speaking = endpointer.speaking();
            let _ = events.send(Heard::Speaking(speaking));
        }
        for utterance in done {
            speaking = false;
            let _ = events.send(Heard::Speaking(false));
            let text = model.transcribe(&utterance)?;
            if !text.is_empty() && events.send(Heard::Text(text)).is_err() {
                return Ok(());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod access_tests {
    use super::*;

    /// Only where the answer is already yes, so the test can never put a prompt on screen.
    #[test]
    fn a_request_reports_an_answer_already_given() {
        if access() != Access::Allowed {
            eprintln!("skipped: the microphone isn't already allowed here");
            return;
        }
        request();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while ANSWER.load(Ordering::Relaxed) == 0 && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(ANSWER.load(Ordering::Relaxed), 1, "the system called back with the answer");
        assert_eq!(access(), Access::Allowed);
    }
}
