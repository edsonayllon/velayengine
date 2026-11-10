//! Cuts a stream of samples into utterances: speech starts when the level rises above the room's
//! noise, and ends after a pause. The noise floor follows the room, so a fan doesn't count as talk.

use crate::SAMPLE_RATE;

/// 20 ms of audio.
const FRAME: usize = SAMPLE_RATE as usize / 50;
/// A pause this long ends an utterance.
const PAUSE_FRAMES: usize = 35; // 0.7 s
/// Shorter bursts than this are a click or a cough, not speech.
const MIN_SPEECH_FRAMES: usize = 10; // 0.2 s
/// Audio kept from just before speech was detected, so the first consonant isn't cut off.
const LEAD_FRAMES: usize = 10;
/// An utterance is cut here even without a pause (Whisper hears 30 s at a time).
const MAX_FRAMES: usize = 28 * 50;

/// Finds utterances in a stream of 16 kHz mono samples.
#[derive(Debug, Default)]
pub struct Endpointer {
    pending: Vec<f32>,
    lead: std::collections::VecDeque<Vec<f32>>,
    utterance: Vec<f32>,
    speech_frames: usize,
    quiet_frames: usize,
    noise: f32,
    speaking: bool,
}

fn rms(frame: &[f32]) -> f32 {
    (frame.iter().map(|s| s * s).sum::<f32>() / frame.len().max(1) as f32).sqrt()
}

impl Endpointer {
    /// A new endpointer, assuming a quiet room until it hears otherwise.
    pub fn new() -> Endpointer {
        Endpointer { noise: 0.003, ..Default::default() }
    }

    /// Whether the person is talking right now (the sphere's listening state).
    pub fn speaking(&self) -> bool {
        self.speaking
    }

    /// Forgets anything half-heard, keeping what it knows of the room's noise. Used while the
    /// studio itself is speaking, so its own voice is never taken for the person's.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.lead.clear();
        self.utterance.clear();
        self.speech_frames = 0;
        self.quiet_frames = 0;
        self.speaking = false;
    }

    /// Takes in samples; returns the utterances that ended inside them.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        let mut done = Vec::new();
        self.pending.extend_from_slice(samples);
        let mut at = 0;
        while self.pending.len() - at >= FRAME {
            let frame = self.pending[at..at + FRAME].to_vec();
            at += FRAME;
            if let Some(u) = self.frame(frame) {
                done.push(u);
            }
        }
        self.pending.drain(..at);
        done
    }

    fn frame(&mut self, frame: Vec<f32>) -> Option<Vec<f32>> {
        let level = rms(&frame);
        let loud = level > (self.noise * 3.5).max(0.008);
        if !self.speaking {
            if loud {
                self.speaking = true;
                self.speech_frames = 1;
                self.quiet_frames = 0;
                self.utterance = self.lead.drain(..).flatten().collect();
                self.utterance.extend(frame);
            } else {
                // Only quiet frames teach it the room.
                self.noise = self.noise * 0.95 + level * 0.05;
                self.lead.push_back(frame);
                if self.lead.len() > LEAD_FRAMES {
                    self.lead.pop_front();
                }
            }
            return None;
        }
        self.utterance.extend(frame);
        if loud {
            self.speech_frames += 1;
            self.quiet_frames = 0;
        } else {
            self.quiet_frames += 1;
        }
        let too_long = self.utterance.len() >= MAX_FRAMES * FRAME;
        if self.quiet_frames < PAUSE_FRAMES && !too_long {
            return None;
        }
        self.speaking = false;
        let utterance = std::mem::take(&mut self.utterance);
        (self.speech_frames >= MIN_SPEECH_FRAMES).then_some(utterance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: f32, level: f32) -> Vec<f32> {
        (0..(seconds * SAMPLE_RATE as f32) as usize).map(|i| (i as f32 * 0.2).sin() * level).collect()
    }

    #[test]
    fn a_pause_ends_an_utterance_and_keeps_its_start() {
        let mut e = Endpointer::new();
        assert!(e.push(&tone(0.5, 0.001)).is_empty());
        assert!(e.push(&tone(1.0, 0.2)).is_empty());
        assert!(e.speaking());
        // Fed in odd-sized pieces, as a microphone delivers it.
        let quiet = tone(1.0, 0.001);
        let mut out = Vec::new();
        for chunk in quiet.chunks(777) {
            out.extend(e.push(chunk));
        }
        assert_eq!(out.len(), 1);
        assert!(!e.speaking());
        let seconds = out[0].len() as f32 / SAMPLE_RATE as f32;
        // 0.2 s of lead-in, the second of speech, and the 0.7 s pause that ended it.
        assert!((1.8..=2.0).contains(&seconds), "{seconds}");
    }

    #[test]
    fn a_reset_drops_what_was_half_heard() {
        let mut e = Endpointer::new();
        e.push(&tone(0.5, 0.001));
        e.push(&tone(0.6, 0.2));
        assert!(e.speaking());
        e.reset();
        assert!(!e.speaking());
        // The pause that follows ends nothing: there's no utterance left to end.
        assert!(e.push(&tone(1.5, 0.001)).is_empty());
    }

    #[test]
    fn clicks_and_steady_noise_are_not_speech() {
        let mut e = Endpointer::new();
        let mut out = e.push(&tone(0.5, 0.001));
        out.extend(e.push(&tone(0.06, 0.5))); // a click
        out.extend(e.push(&tone(1.0, 0.001)));
        assert!(out.is_empty(), "a click was taken for speech");
        // A fan comes on: after it has learned the room, the fan alone starts nothing.
        let mut e = Endpointer::new();
        e.push(&tone(3.0, 0.004));
        let before = e.speaking();
        let out = e.push(&tone(2.0, 0.004));
        assert!(!before && out.is_empty() && !e.speaking());
    }

    #[test]
    fn talk_without_a_pause_is_cut_before_the_models_limit() {
        let mut e = Endpointer::new();
        let out = e.push(&tone(40.0, 0.2));
        assert_eq!(out.len(), 1);
        assert!(out[0].len() <= 29 * SAMPLE_RATE as usize);
    }
}
