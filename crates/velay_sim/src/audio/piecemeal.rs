//! Sound files in a browser. There is no thread to decode them on, and a minute of music takes
//! about half a second: decoded at once, the game would stand still for it. So the loader does a
//! little every tick, the shortest file first, and a blow is heard while the music is on its way.

use super::{Job, Loaded, Recorded, load};
use kira::Frame;
use kira::sound::static_sound::StaticSoundData;
use std::io::{Cursor, ErrorKind};
use std::sync::Arc;
use std::time::Duration;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioDecoder;
use symphonia::core::formats::{FormatReader, TrackType};
use web_time::Instant;

/// A sound file part of the way through being decoded.
pub(super) struct Decoding {
    reader: Box<dyn FormatReader>,
    decoder: Box<dyn AudioDecoder>,
    track: u32,
    rate: u32,
    frames: Vec<Frame>,
    /// One packet's samples, channels interleaved.
    packet: Vec<f32>,
}

impl Decoding {
    pub(super) fn open(bytes: Vec<u8>) -> Result<Decoding, String> {
        let source = symphonia::core::io::MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
        let reader = symphonia::default::get_probe()
            .probe(&Default::default(), source, Default::default(), Default::default())
            .map_err(|e| e.to_string())?;
        let track = reader.default_track(TrackType::Audio).ok_or("there is no sound in it")?;
        let id = track.id;
        let Some(CodecParameters::Audio(params)) = track.codec_params.as_ref() else {
            return Err("there is no sound in it".into());
        };
        let rate = params.sample_rate.ok_or("it doesn't say its sample rate")?;
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(params, &Default::default())
            .map_err(|e| e.to_string())?;
        Ok(Decoding { reader, decoder, track: id, rate, frames: Vec::new(), packet: Vec::new() })
    }

    /// Decodes one packet (a few hundredths of a second). `false` at the end of the file.
    pub(super) fn step(&mut self) -> Result<bool, String> {
        let Some(packet) = self.reader.next_packet().map_err(|e| e.to_string())? else { return Ok(false) };
        if packet.track_id != self.track {
            return Ok(true);
        }
        let heard = self.decoder.decode(&packet).map_err(|e| e.to_string())?;
        let channels = heard.spec().channels().count();
        heard.copy_to_vec_interleaved(&mut self.packet);
        match channels {
            1 => self.frames.extend(self.packet.iter().map(|s| Frame::from_mono(*s))),
            2 => self.frames.extend(self.packet.as_chunks::<2>().0.iter().map(|s| Frame::new(s[0], s[1]))),
            n => return Err(format!("it has {n} channels; one or two can be played")),
        }
        Ok(true)
    }

    pub(super) fn sound(self) -> StaticSoundData {
        StaticSoundData {
            sample_rate: self.rate,
            frames: self.frames.into(),
            settings: Default::default(),
            slice: None,
        }
    }
}

/// A file being decoded, and what it is wanted for.
struct Open {
    id: u64,
    size: usize,
    /// For a recorded echo, the samples a second it is wanted at.
    echo: Option<u32>,
    decoding: Decoding,
}

/// What has been asked for and isn't ready.
#[derive(Default)]
pub(super) struct Pieces {
    asked: Vec<(u64, Job)>,
    open: Vec<Open>,
}

impl Pieces {
    pub(super) fn ask(&mut self, id: u64, job: Job) {
        self.asked.push((id, job));
    }

    /// Works for about as long as it is given, and returns what got ready. A file still on its
    /// way from the server is asked for again the next time.
    pub(super) fn work(&mut self, time: Duration) -> Vec<(u64, Result<Loaded, String>)> {
        let start = Instant::now();
        let mut done = Vec::new();
        for (id, job) in std::mem::take(&mut self.asked) {
            let (path, echo) = match &job {
                Job::File(path, _) => (path, None),
                Job::Echo(path, rate) => (path, Some(*rate)),
                Job::Around(path) => match velay_assets::read(path) {
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        self.asked.push((id, job));
                        continue;
                    }
                    _ => {
                        done.push((id, load(job)));
                        continue;
                    }
                },
                Job::Synth(..) => {
                    done.push((id, load(job)));
                    continue;
                }
            };
            match velay_assets::read(path) {
                Ok(bytes) => {
                    let size = bytes.len();
                    match Decoding::open(bytes) {
                        Ok(decoding) => self.open.push(Open { id, size, echo, decoding }),
                        Err(e) => done.push((id, Err(e))),
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => self.asked.push((id, job)),
                Err(e) => done.push((id, Err(e.to_string()))),
            }
        }
        while let Some(i) = (0..self.open.len()).min_by_key(|i| (self.open[*i].size, self.open[*i].id)) {
            let more = loop {
                match self.open[i].decoding.step() {
                    Ok(true) if start.elapsed() < time => {}
                    more => break more,
                }
            };
            match more {
                Ok(true) => break,
                Ok(false) => {
                    let o = self.open.swap_remove(i);
                    done.push((o.id, finish(o.decoding.sound(), o.echo)));
                }
                Err(e) => {
                    let o = self.open.swap_remove(i);
                    done.push((o.id, Err(e)));
                }
            }
        }
        done
    }
}

fn finish(sound: StaticSoundData, echo: Option<u32>) -> Result<Loaded, String> {
    match echo {
        None => Ok(Loaded::Whole(sound)),
        Some(rate) => Recorded::new(&sound.frames, sound.sample_rate, rate)
            .map(|e| Loaded::Echo(Arc::new(e)))
            .ok_or_else(|| "there is nothing in it".into()),
    }
}
