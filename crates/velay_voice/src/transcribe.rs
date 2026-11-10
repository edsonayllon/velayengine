//! Whisper, run with candle (pure Rust): samples in, text out.

use crate::SAMPLE_RATE;
use anyhow::{Context, Result, anyhow};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self as whisper, Config, audio, model::Whisper};
use std::path::Path;
use tokenizers::Tokenizer;

/// A loaded speech model.
pub struct Transcriber {
    model: Whisper,
    config: Config,
    tokenizer: Tokenizer,
    mel_filters: Vec<f32>,
    device: Device,
    sot: u32,
    eot: u32,
    no_timestamps: u32,
    /// The token the model writes first when it hears no speech.
    no_speech: Option<u32>,
    /// Added to the logits: minus infinity for tokens the model must not write.
    suppress: Tensor,
}

/// The mel filterbank Whisper was trained with (librosa's Slaney-style filters, 0 to 8 kHz),
/// as `n_mels` rows of `n_fft / 2 + 1` weights.
pub fn mel_filters(n_mels: usize) -> Vec<f32> {
    let n_freqs = whisper::N_FFT / 2 + 1;
    let (f_sp, min_log_hz) = (200.0f64 / 3.0, 1000.0f64);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    let to_mel = |hz: f64| if hz >= min_log_hz { min_log_mel + (hz / min_log_hz).ln() / logstep } else { hz / f_sp };
    let to_hz =
        |mel: f64| if mel >= min_log_mel { min_log_hz * (logstep * (mel - min_log_mel)).exp() } else { mel * f_sp };
    let top = to_mel(SAMPLE_RATE as f64 / 2.0);
    let points: Vec<f64> = (0..n_mels + 2).map(|i| to_hz(top * i as f64 / (n_mels + 1) as f64)).collect();
    let mut out = vec![0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let (lo, mid, hi) = (points[m], points[m + 1], points[m + 2]);
        let norm = 2.0 / (hi - lo);
        for k in 0..n_freqs {
            let f = k as f64 * SAMPLE_RATE as f64 / whisper::N_FFT as f64;
            let w = ((f - lo) / (mid - lo)).min((hi - f) / (hi - mid)).max(0.0);
            out[m * n_freqs + k] = (w * norm) as f32;
        }
    }
    out
}

impl Transcriber {
    /// Loads the model from a folder holding `config.json`, `tokenizer.json` and
    /// `model.safetensors` (see [`crate::model::ensure`]).
    pub fn load(dir: &Path) -> Result<Transcriber> {
        let device = Device::Cpu;
        let config: Config = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json"))
                .with_context(|| format!("no speech model in {}", dir.display()))?,
        )
        .context("the speech model's config.json is unreadable")?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("the speech model's tokenizer: {e}"))?;
        // SAFETY: the file is memory-mapped read-only and was checked against its hash on download.
        let vb =
            unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], whisper::DTYPE, &device)? };
        let model = Whisper::load(&vb, config.clone())?;
        let id = |t: &str| tokenizer.token_to_id(t).with_context(|| format!("the speech model has no {t} token"));
        let (sot, eot, no_timestamps) =
            (id(whisper::SOT_TOKEN)?, id(whisper::EOT_TOKEN)?, id(whisper::NO_TIMESTAMPS_TOKEN)?);
        let no_speech = whisper::NO_SPEECH_TOKENS.iter().find_map(|t| tokenizer.token_to_id(t));
        let mut mask = vec![0f32; config.vocab_size];
        for &t in &config.suppress_tokens {
            if let Some(m) = mask.get_mut(t as usize) {
                *m = f32::NEG_INFINITY;
            }
        }
        // With no timestamps asked for, it must not write any.
        for m in mask.iter_mut().skip(no_timestamps as usize) {
            *m = f32::NEG_INFINITY;
        }
        let suppress = Tensor::new(mask.as_slice(), &device)?;
        let mel_filters = mel_filters(config.num_mel_bins);
        Ok(Transcriber { model, config, tokenizer, mel_filters, device, sot, eot, no_timestamps, no_speech, suppress })
    }

    /// Transcribes up to 30 seconds of 16 kHz mono speech. Silence gives an empty string.
    pub fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
        // Whisper writes a plausible word ("you", "Thank you.") for silence, so silence never
        // reaches it: too short, or too quiet to be speech.
        let level = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt();
        if samples.len() < SAMPLE_RATE as usize / 10 || level < 0.002 {
            return Ok(String::new());
        }
        let samples = &samples[..samples.len().min(whisper::N_SAMPLES)];
        let mel = audio::pcm_to_mel(&self.config, samples, &self.mel_filters);
        let bins = self.config.num_mel_bins;
        let frames = mel.len() / bins;
        let mel = Tensor::from_vec(mel, (1, bins, frames), &self.device)?;
        // The encoder takes exactly 30 s of frames: pad with the spectrogram's floor, or trim.
        let mel = if frames >= whisper::N_FRAMES {
            mel.narrow(2, 0, whisper::N_FRAMES)?
        } else {
            let floor = mel.min_all()?.to_scalar::<f32>()?;
            let pad = Tensor::full(floor, (1, bins, whisper::N_FRAMES - frames), &self.device)?;
            Tensor::cat(&[&mel, &pad], 2)?
        };
        let features = self.model.encoder.forward(&mel, true)?;
        // An English-only model's prompt is just the start token and "no timestamps".
        let mut tokens = vec![self.sot, self.no_timestamps];
        let limit = self.config.max_target_positions / 2;
        let mut log_prob_sum = 0f64;
        for step in 0..limit {
            let input = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
            let ys = self.model.decoder.forward(&input, &features, step == 0)?;
            let (_, len, _) = ys.dims3()?;
            let logits = self.model.decoder.final_linear(&ys.i((..1, len - 1..))?)?.i(0)?.i(0)?;
            if step == 0
                && let Some(token) = self.no_speech
            {
                // What the model thinks before anything is suppressed: noise, not words.
                let p = candle_nn::ops::softmax(&logits, 0)?.i(token as usize)?.to_scalar::<f32>()? as f64;
                if p > whisper::NO_SPEECH_THRESHOLD {
                    return Ok(String::new());
                }
            }
            let logits = logits.broadcast_add(&self.suppress)?;
            let next = logits.argmax(0)?.to_scalar::<u32>()?;
            log_prob_sum += candle_nn::ops::log_softmax(&logits, 0)?.i(next as usize)?.to_scalar::<f32>()? as f64;
            if next == self.eot {
                break;
            }
            tokens.push(next);
            // Stuck repeating one token: stop instead of filling the transcript with it.
            if tokens.len() > 8 && tokens[tokens.len() - 6..].iter().all(|t| *t == next) {
                tokens.truncate(tokens.len() - 5);
                break;
            }
        }
        // Words it wasn't sure of at all are a guess at noise (Whisper's own threshold).
        let written = (tokens.len() - 2).max(1) as f64;
        if log_prob_sum / (written + 1.0) < -1.0 {
            return Ok(String::new());
        }
        let text = self.tokenizer.decode(&tokens[2..], true).map_err(|e| anyhow!("decoding the transcript: {e}"))?;
        let text = text.trim().to_string();
        // A cough or a scrap of sound comes back as one of a few stock words. A real request
        // that short is rare, and asking again costs less than acting on a word never said.
        let seconds = samples.len() as f32 / SAMPLE_RATE as f32;
        if seconds < 1.5 && is_stock_guess(&text) {
            return Ok(String::new());
        }
        Ok(text)
    }
}

/// What Whisper writes for near-silence: its training data's most common short captions.
fn is_stock_guess(text: &str) -> bool {
    let plain: String = text.to_lowercase().chars().filter(|c| c.is_alphanumeric() || *c == ' ').collect();
    matches!(plain.trim(), "" | "you" | "thank you" | "thanks" | "thanks for watching" | "bye" | "okay" | "so" | "the")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stock_guesses_are_recognised_whatever_their_punctuation() {
        for t in ["you", "You.", " Thank you. ", "Thanks for watching!", ""] {
            assert!(is_stock_guess(t), "{t:?}");
        }
        for t in ["Make it red.", "You can make the tower taller.", "Thank you, now add a tree."] {
            assert!(!is_stock_guess(t), "{t:?}");
        }
    }

    #[test]
    fn mel_filters_have_whispers_shape() {
        let f = mel_filters(80);
        let n = whisper::N_FFT / 2 + 1;
        assert_eq!(f.len(), 80 * n);
        // Each filter is a triangle with some weight, none at 0 Hz, and they climb in frequency.
        let peak = |m: usize| (0..n).max_by(|a, b| f[m * n + a].total_cmp(&f[m * n + b])).unwrap();
        assert!((0..80).all(|m| f[m * n..(m + 1) * n].iter().sum::<f32>() > 0.0));
        assert!(f[0] == 0.0 && peak(0) >= 1 && (1..80).all(|m| peak(m) >= peak(m - 1)));
        // librosa's first filter peaks at bin 1 with weight 0.0249 (= 2 / (2 x 40.2 Hz spacing) x 1.0).
        assert!((f[1] - 0.02486).abs() < 2e-4, "{}", f[1]);
    }
}
