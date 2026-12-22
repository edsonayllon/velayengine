//! Sound with kira. Audio never affects the world (and so never the hash): it only reads
//! components. It is off unless the world has an [`AudioEnabled`] resource, which only the
//! windowed player inserts, so headless sessions, tests and the dev server never open a device.

use crate::events::Events;
use crate::util::{sorted, world_pose};
#[cfg(not(target_arch = "wasm32"))]
use kira::sound::FromFileError;
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle};
#[cfg(not(target_arch = "wasm32"))]
use kira::sound::streaming::{StreamingSoundData, StreamingSoundHandle};
use kira::track::{SpatialTrackBuilder, SpatialTrackHandle};
use kira::{AudioManager, AudioManagerSettings, Decibels, DefaultBackend, Tween};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Mutex;
use velay_core::{Component, EntityId, Parent, Time, Transform, World};

/// Plays a sound file from the project's assets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AudioSource {
    /// Path relative to the project root, e.g. `assets/sfx/door.ogg` (ogg, mp3, wav, flac).
    pub asset: String,
    /// Linear volume, 1 = as recorded, 0 = silent.
    pub volume: f32,
    /// Repeat forever (music, ambience).
    pub looping: bool,
    /// Position the sound at this entity, panned and attenuated relative to the `AudioListener`.
    pub spatial: bool,
    /// Distance in meters at which a spatial sound is inaudible.
    pub max_distance: f32,
    /// Start playing as soon as the entity exists.
    pub autoplay: bool,
    /// Also play whenever an event of this kind happens on this entity (e.g. `trigger_enter`).
    pub play_on_event: String,
    /// Playback speed, 1 = as recorded: 2 plays an octave up in half the time, 0.5 an octave
    /// down. A few percent either way, chosen per play, keeps a sound that repeats often (a
    /// footstep, a hammer blow) from sounding like a loop.
    pub pitch: f32,
    /// Plays the file straight from disk, a little at a time, instead of decoding all of it
    /// into memory first: for music and other long files (three minutes of stereo is about
    /// 70 MB decoded, and decoding it holds the game up on the tick it starts). Short sounds
    /// played often are better left off: they are decoded once and kept.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub stream: bool,
}
impl Component for AudioSource {
    const NAME: &'static str = "AudioSource";
}

impl Default for AudioSource {
    fn default() -> Self {
        AudioSource {
            asset: String::new(),
            volume: 1.0,
            looping: false,
            spatial: false,
            max_distance: 30.0,
            autoplay: true,
            play_on_event: String::new(),
            pitch: 1.0,
            stream: false,
        }
    }
}

/// The "ears" for spatial sound. Put it on the camera or the player; the first one by id is used.
/// Without one, the active camera listens.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AudioListener {}
impl Component for AudioListener {
    const NAME: &'static str = "AudioListener";
}

/// Marker resource: this world may play sound. `asset_root` is the project folder that
/// `AudioSource.asset` paths are relative to.
#[derive(Clone, Debug, Default)]
pub struct AudioEnabled {
    pub asset_root: Option<PathBuf>,
}

static PROCESS_AUDIO: Mutex<Option<AudioEnabled>> = Mutex::new(None);

/// Allows sound output for worlds set up from now on in this process (see [`crate::setup`]).
/// The windowed player calls it; nothing else should, so headless runs stay silent.
pub fn enable_audio_output(asset_root: Option<PathBuf>) {
    if let Ok(mut g) = PROCESS_AUDIO.lock() {
        *g = Some(AudioEnabled { asset_root });
    }
}

pub(crate) fn process_audio() -> Option<AudioEnabled> {
    PROCESS_AUDIO.lock().ok().and_then(|g| g.clone())
}

/// What [`enable_audio_output`] allowed, if it has been called in this process. A host that
/// makes worlds for game code it loaded as a library gives them this itself
/// ([`allow_audio`]): the library has its own copy of this crate, so its setup looks at a
/// switch nobody flipped, and the game would be silent.
pub fn audio_output() -> Option<AudioEnabled> {
    process_audio()
}

/// Lets `world` play sound if this process allows it (see [`audio_output`]). Does nothing in a
/// process that never enabled sound, so headless runs stay silent.
pub fn allow_audio(world: &mut World) {
    if world.resource::<AudioEnabled>().is_none()
        && let Some(a) = process_audio()
    {
        world.insert_resource(a);
    }
}

/// Stops every sound where it is, or takes them all up again from there. For a host whose game has
/// left the screen and is no longer ticked: nothing else would ever stop what is playing.
pub fn pause_audio(world: &mut World, paused: bool) {
    let Some(st) = world.resource_mut::<AudioState>() else { return };
    for p in st.playing.values_mut().flatten() {
        p.sound.pause(paused);
    }
}

/// A sound that is playing: decoded whole, or streamed from its file.
enum Sound {
    Whole(StaticSoundHandle),
    #[cfg(not(target_arch = "wasm32"))]
    Streamed(StreamingSoundHandle<FromFileError>),
}

impl Sound {
    fn stop(&mut self) {
        match self {
            Sound::Whole(h) => h.stop(Tween::default()),
            #[cfg(not(target_arch = "wasm32"))]
            Sound::Streamed(h) => h.stop(Tween::default()),
        }
    }

    fn pause(&mut self, paused: bool) {
        let t = Tween::default();
        match (self, paused) {
            (Sound::Whole(h), true) => h.pause(t),
            (Sound::Whole(h), false) => h.resume(t),
            #[cfg(not(target_arch = "wasm32"))]
            (Sound::Streamed(h), true) => h.pause(t),
            #[cfg(not(target_arch = "wasm32"))]
            (Sound::Streamed(h), false) => h.resume(t),
        }
    }

    fn stopped(&self) -> bool {
        let state = match self {
            Sound::Whole(h) => h.state(),
            #[cfg(not(target_arch = "wasm32"))]
            Sound::Streamed(h) => h.state(),
        };
        state == kira::sound::PlaybackState::Stopped
    }
}

struct Playing {
    sound: Sound,
    // Kept alive for the sound's lifetime: dropping a track handle removes the track.
    track: Option<SpatialTrackHandle>,
}

struct Device {
    manager: AudioManager<DefaultBackend>,
    listener: kira::listener::ListenerHandle,
}

/// A sound file made ready to play, off the game's thread ([`Loader`]).
enum Loaded {
    Whole(StaticSoundData),
    #[cfg(not(target_arch = "wasm32"))]
    Streamed(StreamingSoundData<FromFileError>),
}

/// A source waiting for its file before it starts: decoded whole (shared by every play of that
/// file, so waited for by `asset`) or opened for streaming (one per play, by `job`).
struct Waiting {
    entity: EntityId,
    asset: String,
    job: Option<u64>,
}

/// Decodes and opens sound files on a thread of its own, so a tick never waits on a file: a
/// sound's first play decoded it on the game's thread, about 3 ms a file on an iPhone 17 Pro and
/// far more for a long one (the music, a garden's bed, a finishing phrase), each a dropped
/// frame at 120 a second (2026-12-21). A sound then starts on the tick after its file is ready,
/// a few milliseconds late the first time only. The web has no threads here: it loads at once.
struct Loader {
    #[cfg(not(target_arch = "wasm32"))]
    jobs: std::sync::mpsc::Sender<(u64, PathBuf, bool)>,
    #[cfg(not(target_arch = "wasm32"))]
    done: std::sync::mpsc::Receiver<(u64, Result<Loaded, String>)>,
    #[cfg(target_arch = "wasm32")]
    done: Vec<(u64, Result<Loaded, String>)>,
    next: u64,
}

impl Loader {
    fn new() -> Loader {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (jobs, rx) = std::sync::mpsc::channel::<(u64, PathBuf, bool)>();
            let (tx, done) = std::sync::mpsc::channel();
            let spawned = std::thread::Builder::new().name("velay-audio-load".into()).spawn(move || {
                for (id, path, stream) in rx {
                    if tx.send((id, load(&path, stream))).is_err() {
                        break;
                    }
                }
            });
            if let Err(e) = spawned {
                log::warn!("audio: no thread to load sounds on ({e}); they won't play");
            }
            Loader { jobs, done, next: 0 }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Loader { done: Vec::new(), next: 0 }
        }
    }

    /// Asks for a file; its result comes from [`Loader::finished`] under the returned id.
    fn submit(&mut self, path: PathBuf, stream: bool) -> u64 {
        self.next += 1;
        let id = self.next;
        #[cfg(not(target_arch = "wasm32"))]
        if self.jobs.send((id, path, stream)).is_err() {
            log::warn!("audio: the loading thread is gone");
        }
        #[cfg(target_arch = "wasm32")]
        self.done.push((id, load(&path, stream)));
        id
    }

    /// Files finished since the last call.
    fn finished(&mut self) -> Vec<(u64, Result<Loaded, String>)> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.done.try_iter().collect()
        }
        #[cfg(target_arch = "wasm32")]
        {
            std::mem::take(&mut self.done)
        }
    }
}

/// Decodes a file whole, or opens it for streaming.
fn load(path: &std::path::Path, stream: bool) -> Result<Loaded, String> {
    #[cfg(not(target_arch = "wasm32"))]
    if stream {
        return StreamingSoundData::from_file(path).map(Loaded::Streamed).map_err(|e| e.to_string());
    }
    let _ = stream;
    load_sound(path).map(Loaded::Whole)
}

/// Runtime audio state: the device (opened on first use, off the game's thread) and what is
/// playing.
#[derive(Default)]
struct AudioState {
    // Mutex because kira's manager is Send but not Sync, and resources must be both.
    device: Option<Mutex<Device>>,
    /// The device being opened (it took an iPhone 112 ms, all of one tick).
    #[cfg(not(target_arch = "wasm32"))]
    opening: Option<Mutex<std::sync::mpsc::Receiver<Result<Device, String>>>>,
    failed: bool,
    loader: Option<Mutex<Loader>>,
    cache: HashMap<String, StaticSoundData>,
    /// Files being decoded whole: the job of each, by asset.
    decoding: HashMap<u64, String>,
    /// Streams opened and not yet started, by job (a Mutex as `device`: a stream is Send, not
    /// Sync).
    opened: Mutex<HashMap<u64, Loaded>>,
    /// Files that failed to load, so they aren't asked for again.
    unloadable: std::collections::HashSet<String>,
    waiting: Vec<Waiting>,
    playing: BTreeMap<EntityId, Vec<Playing>>,
    autoplayed: std::collections::BTreeSet<EntityId>,
    last_event_tick: u64,
    /// Sounds that started this tick (source and file), reported as `sound` events.
    started: Vec<(EntityId, String, f32)>,
    /// How many of `last_event_tick`'s events were already heard: game systems run after this
    /// one and can add more to that tick.
    seen_on_last_tick: usize,
}

fn volume_db(v: f32) -> Decibels {
    if v <= 0.0001 { Decibels::SILENCE } else { Decibels(20.0 * v.log10()) }
}

/// System: starts and positions sounds. A no-op without [`AudioEnabled`].
pub fn audio(world: &mut World) {
    let Some(enabled) = world.resource::<AudioEnabled>().cloned() else { return };
    if world.view::<AudioSource>().is_empty() {
        return;
    }
    let mut st = world.take_resource::<AudioState>().unwrap_or_default();
    run(world, &mut st, &enabled);
    // Each sound that really started is an event, so a session's report says what was heard:
    // an agent building a game can't listen to it. Only where sound is on, so headless runs
    // report none.
    for (e, asset, volume) in std::mem::take(&mut st.started) {
        crate::events::emit(world, "sound", Some(e), serde_json::json!({"asset": asset, "volume": volume}));
    }
    world.insert_resource(st);
}

/// Whether the device is open, opening it (off the game's thread where there are threads) the
/// first time. Sources that ask to start meanwhile are heard once it is.
fn device_ready(st: &mut AudioState) -> bool {
    if st.device.is_some() {
        return true;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if st.opening.is_none() {
            let (tx, rx) = std::sync::mpsc::channel();
            let spawned = std::thread::Builder::new().name("velay-audio-open".into()).spawn(move || {
                let _ = tx.send(open_device());
            });
            if let Err(e) = spawned {
                log::warn!("audio disabled: no thread to open the device on ({e})");
                st.failed = true;
                return false;
            }
            st.opening = Some(Mutex::new(rx));
        }
        let got = st.opening.as_ref().and_then(|o| o.lock().ok()).map(|rx| rx.try_recv());
        let opened = match got {
            Some(Ok(r)) => r,
            Some(Err(std::sync::mpsc::TryRecvError::Empty)) => return false,
            _ => Err("the thread opening it stopped".into()),
        };
        st.opening = None;
        st.take_device(opened)
    }
    #[cfg(target_arch = "wasm32")]
    {
        st.take_device(open_device())
    }
}

impl AudioState {
    fn take_device(&mut self, opened: Result<Device, String>) -> bool {
        match opened {
            Ok(d) => {
                log::debug!("audio: sound device opened");
                self.device = Some(Mutex::new(d));
                true
            }
            Err(e) => {
                log::warn!("audio disabled: {e}");
                self.failed = true;
                false
            }
        }
    }
}

fn run(world: &World, st: &mut AudioState, enabled: &AudioEnabled) {
    if st.failed || !device_ready(st) {
        return;
    }
    let loader = st.loader.get_or_insert_with(|| Mutex::new(Loader::new()));
    // Files finished since the last tick: decoded ones are kept for every play, opened streams
    // wait for the play that asked for them.
    let finished = loader.get_mut().map(|l| l.finished()).unwrap_or_default();
    for (job, result) in finished {
        let asset = st.decoding.remove(&job);
        match (result, asset) {
            (Ok(Loaded::Whole(d)), Some(asset)) => {
                st.cache.insert(asset, d);
            }
            (Ok(stream), None) => {
                st.opened.get_mut().unwrap_or_else(|e| e.into_inner()).insert(job, stream);
            }
            (Ok(_), Some(_)) => {}
            (Err(err), asset) => {
                let asset = asset.or_else(|| st.waiting.iter().find(|w| w.job == Some(job)).map(|w| w.asset.clone()));
                log::warn!("audio: can't load {}: {err}", asset.as_deref().unwrap_or("a sound"));
                if let Some(a) = asset {
                    st.unloadable.insert(a);
                }
            }
        }
    }
    let Ok(mut dev) = st.device.as_ref().unwrap().lock() else { return };
    let transforms = world.view::<Transform>();
    let parents = world.view::<Parent>();
    let sources = world.view::<AudioSource>();

    // Listener: first AudioListener, else the active camera.
    let listener =
        world.view::<AudioListener>().entities().iter().copied().min().or_else(|| crate::util::active_camera(world));
    if let Some(l) = listener {
        let p = world_pose(&transforms, &parents, l);
        dev.listener.set_position(p.translation, Tween::default());
        dev.listener.set_orientation(p.rotation, Tween::default());
    }

    // Which sources should start this tick: autoplay once, plus event-triggered plays.
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
    let events = world.resource::<Events>();
    let (fresh, seen) = match events {
        Some(ev) => unheard_events(ev, st.last_event_tick, st.seen_on_last_tick, tick),
        None => (Vec::new(), 0),
    };
    for e in sorted(&sources) {
        let s = sources.get(e).unwrap();
        let asked = (s.autoplay && st.autoplayed.insert(e))
            || (!s.play_on_event.is_empty() && fresh.iter().any(|x| x.entity == Some(e) && x.kind == s.play_on_event));
        if !asked || st.unloadable.contains(&s.asset) {
            continue;
        }
        // Every play waits its turn below, even one whose file is ready, so plays start in the
        // order they were asked for.
        #[cfg(not(target_arch = "wasm32"))]
        let streamed = s.stream;
        #[cfg(target_arch = "wasm32")]
        let streamed = false;
        let job = if streamed {
            let path = velay_assets::resolve(enabled.asset_root.as_deref(), &s.asset);
            Some(st.loader.as_mut().unwrap().get_mut().map(|l| l.submit(path, true)).unwrap_or(0))
        } else {
            if !st.cache.contains_key(&s.asset) && !st.decoding.values().any(|a| a == &s.asset) {
                let path = velay_assets::resolve(enabled.asset_root.as_deref(), &s.asset);
                if let Ok(l) = st.loader.as_mut().unwrap().get_mut() {
                    let id = l.submit(path, false);
                    st.decoding.insert(id, s.asset.clone());
                }
            }
            None
        };
        st.waiting.push(Waiting { entity: e, asset: s.asset.clone(), job });
    }
    st.last_event_tick = tick;
    st.seen_on_last_tick = seen;

    // Start what is ready; drop what can't load or whose source has gone.
    let waiting = std::mem::take(&mut st.waiting);
    for w in waiting {
        let Some(s) = sources.get(w.entity) else {
            if let Some(job) = w.job {
                st.opened.get_mut().unwrap_or_else(|e| e.into_inner()).remove(&job);
            }
            continue;
        };
        if st.unloadable.contains(&w.asset) {
            continue;
        }
        let data = match w.job {
            Some(job) => match st.opened.get_mut().unwrap_or_else(|e| e.into_inner()).remove(&job) {
                Some(d) => d,
                None => {
                    st.waiting.push(w);
                    continue;
                }
            },
            None => match st.cache.get(&w.asset) {
                Some(d) => Loaded::Whole(d.clone()),
                None => {
                    st.waiting.push(w);
                    continue;
                }
            },
        };
        let pos = world_pose(&transforms, &parents, w.entity).translation;
        let Device { manager, listener } = &mut *dev;
        if let Some(p) = begin(manager, listener, s, pos, data) {
            // Said in the log, because whoever is building the game may not be able to hear it.
            log::debug!("audio: playing {} at volume {:.2}", s.asset, s.volume);
            st.started.push((w.entity, s.asset.clone(), s.volume));
            st.playing.entry(w.entity).or_default().push(p);
        } else {
            log::warn!("audio: {} did not start", s.asset);
        }
    }

    // Move spatial tracks with their entities; stop sounds whose source is gone.
    st.playing.retain(|&e, list| {
        if !sources.contains(e) {
            for p in list.iter_mut() {
                p.sound.stop();
            }
            return false;
        }
        let pos = world_pose(&transforms, &parents, e).translation;
        list.retain(|p| !p.sound.stopped());
        for p in list.iter_mut() {
            if let Some(t) = &mut p.track {
                t.set_position(pos, Tween::default());
            }
        }
        !list.is_empty()
    });
    st.autoplayed.retain(|e| sources.contains(*e));
}

/// Starts one play of a ready file: on a spatial track of its own at `pos` when the source is
/// spatial, at the source's volume and pitch, looped if it loops.
fn begin(
    manager: &mut AudioManager<DefaultBackend>,
    listener: &kira::listener::ListenerHandle,
    s: &AudioSource,
    pos: glam::Vec3,
    data: Loaded,
) -> Option<Playing> {
    let pitch = (s.pitch != 1.0 && s.pitch > 0.0).then(|| s.pitch.clamp(0.25, 4.0) as f64);
    let mut track = None;
    if s.spatial {
        let builder = SpatialTrackBuilder::new().distances((1.0, s.max_distance.max(1.1)));
        match manager.add_spatial_sub_track(listener.id(), pos, builder) {
            Ok(t) => track = Some(t),
            Err(err) => {
                log::warn!("audio: {err}");
                return None;
            }
        }
    }
    let sound = match data {
        Loaded::Whole(data) => {
            let mut data = data.volume(volume_db(s.volume));
            if let Some(rate) = pitch {
                data = data.playback_rate(rate);
            }
            if s.looping {
                data = data.loop_region(..);
            }
            match &mut track {
                Some(t) => t.play(data).ok().map(Sound::Whole),
                None => manager.play(data).ok().map(Sound::Whole),
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        Loaded::Streamed(data) => {
            let mut data = data.volume(volume_db(s.volume));
            if let Some(rate) = pitch {
                data = data.playback_rate(rate);
            }
            if s.looping {
                data = data.loop_region(..);
            }
            match &mut track {
                Some(t) => t.play(data).ok().map(Sound::Streamed),
                None => manager.play(data).ok().map(Sound::Streamed),
            }
        }
    }?;
    Some(Playing { sound, track })
}

fn open_device() -> Result<Device, String> {
    let mut manager =
        AudioManager::<DefaultBackend>::new(AudioManagerSettings::default()).map_err(|e| e.to_string())?;
    let listener = manager.add_listener(glam::Vec3::ZERO, glam::Quat::IDENTITY).map_err(|e| e.to_string())?;
    Ok(Device { manager, listener })
}

/// Decodes a sound file. The web has no file system (kira has no `from_file` there), so sounds
/// don't load in browser builds yet.
fn load_sound(path: &std::path::Path) -> Result<StaticSoundData, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        StaticSoundData::from_file(path).map_err(|e| e.to_string())
    }
    #[cfg(target_arch = "wasm32")]
    {
        Err(format!("{}: sound files are not loaded on the web yet", path.display()))
    }
}

/// The events not yet heard: everything after `last_tick`, plus those added to `last_tick` after
/// the first `seen` of it. Returns them and how many of `now`'s events have now been heard.
fn unheard_events(ev: &Events, last_tick: u64, seen: usize, now: u64) -> (Vec<&crate::events::Event>, usize) {
    let mut on_last = 0;
    let fresh = ev
        .since(last_tick)
        .filter(|e| {
            if e.tick == last_tick {
                on_last += 1;
                on_last > seen
            } else {
                true
            }
        })
        .collect::<Vec<_>>();
    let heard_now = ev.since(now).filter(|e| e.tick == now).count();
    (fresh, heard_now)
}

#[cfg(test)]
mod event_tests {

    /// A long file is opened for streaming without being decoded whole: a second of silence
    /// written as a WAV is enough to show the file is found and understood.
    #[test]
    fn a_file_can_be_opened_for_streaming() {
        let path = std::env::temp_dir().join(format!("velay_stream_{}.wav", std::process::id()));
        let (rate, frames) = (8000u32, 8000u32);
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + frames * 2).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(frames * 2).to_le_bytes());
        wav.resize(wav.len() + frames as usize * 2, 0);
        std::fs::write(&path, wav).unwrap();
        let opened = StreamingSoundData::from_file(&path);
        let _ = std::fs::remove_file(&path);
        assert!(opened.is_ok(), "{:?}", opened.err().map(|e| e.to_string()));
    }
    use super::*;
    use crate::events::Event;

    fn at(tick: u64, kind: &str) -> Event {
        Event { tick, kind: kind.into(), entity: None, name: None, data: serde_json::Value::Null }
    }

    #[test]
    fn events_added_after_the_audio_system_are_still_heard_once() {
        let mut ev = Events::default();
        ev.events.push_back(at(5, "early"));
        // Tick 5's audio hears `early`.
        let (fresh, seen) = unheard_events(&ev, 4, 0, 5);
        assert_eq!(fresh.len(), 1);
        // A game system, later in tick 5, adds `late`; tick 6's audio hears only that.
        ev.events.push_back(at(5, "late"));
        ev.events.push_back(at(6, "next"));
        let (fresh, seen) = unheard_events(&ev, 5, seen, 6);
        assert_eq!(fresh.iter().map(|e| e.kind.as_str()).collect::<Vec<_>>(), ["late", "next"]);
        // Nothing new: nothing is heard twice.
        let (fresh, _) = unheard_events(&ev, 6, seen, 7);
        assert!(fresh.is_empty());
    }
}
