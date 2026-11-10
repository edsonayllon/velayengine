//! Speech inside Velay, both ways (plan: "Voice is Velay's own"). The studio listens through the
//! microphone, cuts the stream into utterances where the person pauses, and transcribes each
//! with a Whisper model that runs on this machine: nothing is sent anywhere and nothing is billed.
//!
//! - [`model`]: the pinned model files, downloaded once and checked against their hashes.
//! - [`Transcriber`]: 16 kHz mono samples in, text out.
//! - [`Endpointer`]: finds where an utterance starts and ends.
//! - [`wav`]: reads WAV files (tests, and `velay voice <file>`).
//! - `mic` (feature `mic`): the microphone, as a channel of transcripts.
//! - `speak` (feature `speak`): text to speech with a Kokoro voice, downloaded the same way.

pub mod endpoint;
#[cfg(feature = "mic")]
pub mod mic;
pub mod model;
#[cfg(feature = "speak")]
pub mod speak;
pub mod transcribe;
pub mod wav;

pub use endpoint::Endpointer;
pub use transcribe::Transcriber;

/// The sample rate Whisper hears at.
pub const SAMPLE_RATE: u32 = 16_000;
