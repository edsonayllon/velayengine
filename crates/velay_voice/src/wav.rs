//! Reads WAV files into what the transcriber takes: 16 kHz mono samples in -1..1.

use crate::SAMPLE_RATE;
use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

/// Reads a PCM (16-bit or 32-bit float) WAV file as 16 kHz mono.
pub fn read(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    decode(&bytes).with_context(|| format!("{} isn't a WAV file this can read", path.display()))
}

/// Decodes WAV bytes as 16 kHz mono.
pub fn decode(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE", "no RIFF/WAVE header");
    let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    let (mut format, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    let mut data: Option<&[u8]> = None;
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let size = u32_at(at + 4) as usize;
        let body = at + 8;
        let end = (body + size).min(bytes.len());
        match &bytes[at..at + 4] {
            b"fmt " if size >= 16 && end >= body + 16 => {
                format = u16_at(body);
                channels = u16_at(body + 2);
                rate = u32_at(body + 4);
                bits = u16_at(body + 14);
            }
            b"data" => data = Some(&bytes[body..end]),
            _ => {}
        }
        at = body + size + (size & 1);
    }
    let data = data.context("no data chunk")?;
    ensure!(channels > 0 && rate > 0, "no fmt chunk");
    let samples: Vec<f32> = match (format, bits) {
        (1, 16) => data.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect(),
        (3, 32) => data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        (f, b) => bail!("format {f} at {b} bits isn't supported (16-bit PCM or 32-bit float is)"),
    };
    let mono: Vec<f32> =
        samples.chunks_exact(channels as usize).map(|c| c.iter().sum::<f32>() / channels as f32).collect();
    Ok(resample(&mono, rate, SAMPLE_RATE))
}

/// Resamples by linear interpolation, after averaging when going down (so high tones don't fold
/// back into the speech band).
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let step = from as f64 / to as f64;
    let len = (input.len() as f64 / step).floor() as usize;
    let width = (step.ceil() as usize).max(1);
    (0..len)
        .map(|i| {
            let pos = i as f64 * step;
            let k = pos as usize;
            if step > 1.0 {
                let end = (k + width).min(input.len());
                input[k..end].iter().sum::<f32>() / (end - k) as f32
            } else {
                let frac = (pos - k as f64) as f32;
                let next = input[(k + 1).min(input.len() - 1)];
                input[k] * (1.0 - frac) + next * frac
            }
        })
        .collect()
}

/// Encodes 16 kHz mono samples as a 16-bit WAV (tests and recordings).
pub fn encode(samples: &[f32]) -> Vec<u8> {
    encode_at(samples, SAMPLE_RATE)
}

/// Encodes mono samples at `rate` Hz as a 16-bit WAV (what the studio's voice is played from).
pub fn encode_at(samples: &[f32], rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wav_round_trips_and_other_rates_become_16k() {
        let tone: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let back = decode(&encode(&tone)).unwrap();
        assert_eq!(back.len(), tone.len());
        assert!(tone.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-3));
        // 48 kHz stereo: a third as many samples, half as many channels.
        let mut wav = encode(&[0.25; 9600]);
        wav[22] = 2;
        wav[24..28].copy_from_slice(&48_000u32.to_le_bytes());
        let mono = decode(&wav).unwrap();
        assert_eq!(mono.len(), 1600);
        assert!(mono.iter().all(|s| (s - 0.25).abs() < 1e-3));
        assert!(decode(b"not a wav file at all").is_err());
        assert_eq!(resample(&[0.0, 1.0], 8000, 16000), [0.0, 0.5, 1.0, 1.0]);
    }
}
