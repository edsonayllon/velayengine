//! Sound with kira. Audio never affects the world (and so never the hash): it only reads
//! components. It is off unless the world has an [`AudioEnabled`] resource, which only the
//! windowed player inserts, so headless sessions, tests and the dev server never open a device.

mod around;
mod effects;
#[cfg(any(target_arch = "wasm32", test))]
mod piecemeal;
mod scene;
mod synth;

pub use scene::{Ambience, AudioBus, AudioMix, AudioSpace, MusicLayer, MusicScore};
pub use synth::{Synth, Wave};

use crate::events::Events;
use crate::physics::PhysicsState;
use crate::steps::{Footsteps, within};
use crate::util::{sorted, world_pose};
use around::{Around, AroundHandle, Bed};
use effects::{Echo, Recorded, Room, RoomDials, Way, WayDials};
use glam::Vec3;
use kira::backend::Backend;
use kira::clock::{ClockHandle, ClockSpeed, ClockTime};
use kira::effect::EffectBuilder;
use kira::effect::reverb::{ReverbBuilder, ReverbHandle};
#[cfg(not(target_arch = "wasm32"))]
use kira::sound::FromFileError;
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle};
#[cfg(not(target_arch = "wasm32"))]
use kira::sound::streaming::{StreamingSoundData, StreamingSoundHandle};
use kira::track::{SendTrackBuilder, SendTrackHandle, SpatialTrackBuilder, SpatialTrackHandle};
use kira::{AudioManager, AudioManagerSettings, Decibels, DefaultBackend, Mix, Tween};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use velay_core::{Component, EntityId, Parent, Time, Transform, World};

/// Plays a sound file from the project's assets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AudioSource {
    /// Path relative to the project root, e.g. `assets/sfx/door.ogg` (ogg, mp3, wav, flac).
    pub asset: String,
    /// Linear volume, 1 = as recorded, 0 = silent. Changing it (or `pitch`) changes a looping
    /// sound as it plays; any other keeps what it started with.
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
    /// A sound made from numbers, played when `asset` is empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub synth: Option<Synth>,
    /// The file holds sound from every side at once (first-order ambisonics: a WAV with the channels W, Y, Z, X
    /// that AmbiX recorders and tools write): a forest or a crowd all around the listener, which stays where it
    /// is as they turn their head. Turning the entity turns it. Heard the same everywhere, so `spatial` and
    /// what goes with it isn't used. It is read whole, `stream` or not: a minute is about 45 MB.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ambisonic: bool,
    /// The group in `AudioMix` this sound belongs to, e.g. `music` or `voice`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub bus: String,
    /// How much walls between a spatial sound and the listener muffle it, 0 (not at all) to 1 (as
    /// they do). Anything with a collider is a wall, except characters.
    #[serde(skip_serializing_if = "is_zero")]
    pub occlusion: f32,
    /// How much a spatial sound's pitch rises as it comes nearer and falls as it goes away, 0 (not
    /// at all) to 1 (as it does).
    #[serde(skip_serializing_if = "is_zero")]
    pub doppler: f32,
    /// How much of a spatial sound rings in the `AudioSpace` the listener is in, 0 to 1. Only
    /// where there is one.
    #[serde(skip_serializing_if = "is_one")]
    pub reverb: f32,
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

fn is_one(v: &f32) -> bool {
    *v == 1.0
}

/// A number from 0 to 1 for each `i` of a series, the same every time and unlike its neighbours'.
pub(crate) fn random(i: u64, series: u64) -> f32 {
    let mut z = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ series.wrapping_mul(0xd1b5_4a32_d192_ed03);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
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
            synth: None,
            ambisonic: false,
            bus: String::new(),
            occlusion: 0.0,
            doppler: 0.0,
            reverb: 1.0,
        }
    }
}

/// The "ears" for spatial sound. Put it on the camera or the player; the first one by id is used.
/// Without one, the active camera listens.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AudioListener {
    /// The person wears headphones: spatial sounds reach each ear as they would around a head,
    /// later and duller at the far one and coloured by the shape of the ear, so they are heard outside it, in
    /// front or behind, above or below. Over loudspeakers leave it
    /// off. Counts for sounds that start after it is set.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub headphones: bool,
}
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
        hold(p, paused);
    }
}

fn hold(p: &mut Playing, paused: bool) {
    if p.ending {
        // Taken up again it would come back in full: a fade that is interrupted just ends.
        p.sound.stop(0.02);
    } else {
        p.sound.pause(paused);
    }
}

/// Calls the same thing on whichever kind of sound it is.
macro_rules! either {
    ($sound:expr, $h:ident => $do:expr) => {
        match $sound {
            Sound::Whole($h) => $do,
            #[cfg(not(target_arch = "wasm32"))]
            Sound::Streamed($h) => $do,
            Sound::Around($h) => $do,
        }
    };
}

/// A sound that is playing: decoded whole, streamed from its file, or all around.
enum Sound {
    Whole(StaticSoundHandle),
    #[cfg(not(target_arch = "wasm32"))]
    Streamed(StreamingSoundHandle<FromFileError>),
    Around(AroundHandle),
}

impl Sound {
    fn stop(&mut self, seconds: f32) {
        either!(self, h => h.stop(over(seconds)))
    }

    fn pause(&mut self, paused: bool) {
        let t = Tween::default();
        either!(self, h => if paused { h.pause(t) } else { h.resume(t) })
    }

    fn set_volume(&mut self, volume: f32) {
        either!(self, h => h.set_volume(volume_db(volume), over(0.05)))
    }

    fn set_pitch(&mut self, rate: f64) {
        either!(self, h => h.set_playback_rate(rate, over(0.03)))
    }

    fn stopped(&self) -> bool {
        either!(self, h => h.state()) == kira::sound::PlaybackState::Stopped
    }
}

fn over(seconds: f32) -> Tween {
    Tween { duration: std::time::Duration::from_secs_f32(seconds.clamp(0.0, 60.0)), ..Tween::default() }
}

/// What a play belongs to, which says how long it lasts and where it is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Of {
    /// The entity's `AudioSource`: moves with it, and stops with it.
    Source,
    /// A layer of the entity's `MusicScore`.
    Layer(usize),
    /// Something heard once at a place (a step, a bird): it rings out whatever becomes of the entity.
    Place(Vec3),
}

struct Playing {
    of: Of,
    /// The source as it was when this started.
    source: AudioSource,
    sound: Sound,
    // Kept alive for the sound's lifetime: dropping a track handle removes the track.
    track: Option<SpatialTrackHandle>,
    way: Option<Arc<WayDials>>,
    /// The volume, pitch and share of the room last asked of kira, so it is only told of changes.
    volume: f32,
    pitch: f64,
    send: f32,
    /// How far a music layer has come in, 0 to 1.
    level: f32,
    /// How much is in the way, 0 to 1.
    muffle: f32,
    /// How far the listener was last tick, and how fast that grows (m/s, smoothed).
    distance: Option<f32>,
    speed: f32,
    /// The same measured over the last tick alone.
    rushed: f32,
    /// Told to fade out; it ends by itself.
    ending: bool,
}

struct Device<B: Backend> {
    manager: AudioManager<B>,
    listener: kira::listener::ListenerHandle,
    /// Where spatial sounds send what rings in the room. Never dropped: its track would go.
    room: SendTrackHandle,
    reverb: ReverbHandle,
    dials: Arc<RoomDials>,
    /// Keeps the layers of a piece in step: they all start on the same tick of it.
    clock: ClockHandle,
}

/// A sound file made ready to play, off the game's thread ([`Loader`]).
enum Loaded {
    Whole(StaticSoundData),
    #[cfg(not(target_arch = "wasm32"))]
    Streamed(StreamingSoundData<FromFileError>),
    Around(Arc<Bed>),
    /// A room's recorded echo.
    Echo(Arc<Recorded>),
}

/// Something for the [`Loader`] to make ready.
enum Job {
    /// Decode a file whole, or open it for streaming (never on the web).
    File(PathBuf, bool),
    /// Read a recording from every side.
    Around(PathBuf),
    /// Make a sound, to be looped or not.
    Synth(Box<Synth>, bool),
    /// Read a recorded echo for a device that plays this many samples a second.
    Echo(PathBuf, u32),
}

/// A source waiting for its file before it starts: decoded whole (shared by every play of that
/// file, so waited for by `key`) or opened for streaming (one per play, by `job`).
struct Waiting {
    entity: EntityId,
    of: Of,
    /// The source to play, where it isn't the entity's own `AudioSource`.
    made: Option<Box<AudioSource>>,
    key: String,
    job: Option<u64>,
}

/// What a source's sound is kept under: its file, or the numbers it is made from.
fn key_of(s: &AudioSource) -> String {
    match &s.synth {
        Some(m) if s.asset.is_empty() => {
            format!("synth:{}:{}", s.looping, serde_json::to_string(m).unwrap_or_default())
        }
        _ if s.ambisonic => format!("around:{}", s.asset),
        _ => s.asset.clone(),
    }
}

/// Decodes and opens sound files on a thread of its own, so a tick never waits on a file: a
/// sound's first play decoded it on the game's thread, about 3 ms a file on an iPhone 17 Pro and
/// far more for a long one (the music, a garden's bed, a finishing phrase), each a dropped
/// frame at 120 a second (2026-12-21). A sound then starts on the tick after its file is ready,
/// a few milliseconds late the first time only. The web has no threads here: there the work is done
/// a little at a time ([`piecemeal`]).
struct Loader {
    #[cfg(not(target_arch = "wasm32"))]
    jobs: std::sync::mpsc::Sender<(u64, Job)>,
    #[cfg(not(target_arch = "wasm32"))]
    done: std::sync::mpsc::Receiver<(u64, Result<Loaded, String>)>,
    #[cfg(target_arch = "wasm32")]
    pieces: piecemeal::Pieces,
    next: u64,
}

impl Loader {
    fn new() -> Loader {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (jobs, rx) = std::sync::mpsc::channel::<(u64, Job)>();
            let (tx, done) = std::sync::mpsc::channel();
            let spawned = std::thread::Builder::new().name("velay-audio-load".into()).spawn(move || {
                for (id, job) in rx {
                    if tx.send((id, load(job))).is_err() {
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
            Loader { pieces: Default::default(), next: 0 }
        }
    }

    /// Asks for a sound; its result comes from [`Loader::finished`] under the returned id.
    fn submit(&mut self, job: Job) -> u64 {
        self.next += 1;
        let id = self.next;
        #[cfg(not(target_arch = "wasm32"))]
        if self.jobs.send((id, job)).is_err() {
            log::warn!("audio: the loading thread is gone");
        }
        #[cfg(target_arch = "wasm32")]
        self.pieces.ask(id, job);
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
            self.pieces.work(std::time::Duration::from_millis(3))
        }
    }
}

fn load(job: Job) -> Result<Loaded, String> {
    match job {
        #[cfg(not(target_arch = "wasm32"))]
        Job::File(path, true) => StreamingSoundData::from_file(path).map(Loaded::Streamed).map_err(|e| e.to_string()),
        Job::File(path, _stream) => load_sound(&path).map(Loaded::Whole),
        Job::Around(path) => {
            let bytes = velay_assets::read(&path).map_err(|e| e.to_string())?;
            Bed::read(&bytes).map(|b| Loaded::Around(Arc::new(b)))
        }
        Job::Synth(s, looping) => {
            let frames = s.samples(looping).into_iter().map(kira::Frame::from_mono).collect();
            Ok(Loaded::Whole(StaticSoundData {
                sample_rate: synth::RATE,
                frames,
                settings: Default::default(),
                slice: None,
            }))
        }
        Job::Echo(path, rate) => {
            let d = load_sound(&path)?;
            match Recorded::new(&d.frames, d.sample_rate, rate) {
                Some(e) => Ok(Loaded::Echo(Arc::new(e))),
                None => Err("there is nothing in it".into()),
            }
        }
    }
}

/// The device on its way from the thread that opens it.
#[cfg(not(target_arch = "wasm32"))]
type Opening<B> = std::sync::mpsc::Receiver<Result<Device<B>, String>>;

/// Runtime audio state: the device (opened on first use, off the game's thread) and what is
/// playing.
struct AudioState<B: Backend = DefaultBackend> {
    // Mutex because kira's manager is Send but not Sync, and resources must be both.
    device: Option<Mutex<Device<B>>>,
    /// The device being opened (it took an iPhone 112 ms, all of one tick).
    #[cfg(not(target_arch = "wasm32"))]
    opening: Option<Mutex<Opening<B>>>,
    failed: bool,
    loader: Option<Mutex<Loader>>,
    cache: HashMap<String, StaticSoundData>,
    /// As `cache`, for recordings from every side.
    beds: HashMap<String, Arc<Bed>>,
    /// Sounds being decoded or made whole: what each job's is kept under.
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
    /// How far each bus has sunk to make way for another, 1 = not at all.
    ducked: BTreeMap<String, f32>,
    /// The pieces that have been started (or are waiting for their files), each with what its
    /// layers play.
    scores: BTreeMap<EntityId, Vec<String>>,
    /// For each `Ambience`: seconds until its next sound, how many it has had, and the last one.
    scattered: BTreeMap<EntityId, (f32, u64, usize)>,
    /// The recorded echo in the room, with the rate it was made for.
    echo: Option<(String, u32)>,
    /// Every recorded echo made so far (`None` if it can't be), and the job making another.
    echoes: HashMap<(String, u32), Option<Arc<Recorded>>>,
    echo_job: Option<(u64, (String, u32))>,
    /// Made sounds in `cache`, the one asked for longest ago first.
    made: Vec<String>,
    /// The echo last asked of kira.
    echoing: scene::Echoing,
}

// By hand: derived, it would ask for a default of the backend as well.
impl<B: Backend> Default for AudioState<B> {
    fn default() -> Self {
        AudioState {
            device: None,
            #[cfg(not(target_arch = "wasm32"))]
            opening: None,
            failed: false,
            loader: None,
            cache: HashMap::new(),
            beds: HashMap::new(),
            decoding: HashMap::new(),
            opened: Mutex::default(),
            unloadable: Default::default(),
            waiting: Vec::new(),
            playing: BTreeMap::new(),
            autoplayed: Default::default(),
            last_event_tick: 0,
            started: Vec::new(),
            seen_on_last_tick: 0,
            ducked: BTreeMap::new(),
            scores: Default::default(),
            scattered: BTreeMap::new(),
            echo: None,
            echoes: HashMap::new(),
            echo_job: None,
            made: Vec::new(),
            echoing: Default::default(),
        }
    }
}

fn volume_db(v: f32) -> Decibels {
    if v <= 0.0001 { Decibels::SILENCE } else { Decibels(20.0 * v.log10()) }
}

/// System: starts and positions sounds. A no-op without [`AudioEnabled`].
pub fn audio(world: &mut World) {
    let Some(enabled) = world.resource::<AudioEnabled>().cloned() else { return };
    // Once something has been heard this goes on even when nothing is left to play, so what is
    // still ringing is stopped or let finish.
    if world.resource::<AudioState>().is_none()
        && world.view::<AudioSource>().is_empty()
        && world.view::<MusicScore>().is_empty()
        && world.view::<Ambience>().is_empty()
        && world.view::<Footsteps>().is_empty()
    {
        return;
    }
    let mut st: AudioState = world.take_resource::<AudioState>().unwrap_or_default();
    if !st.failed && device_ready(&mut st) {
        run(world, &mut st, &enabled);
    }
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
    fn take_device(&mut self, opened: Result<Device<DefaultBackend>, String>) -> bool {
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

/// A play somebody asked for, on its way to the queue.
struct Ask {
    entity: EntityId,
    of: Of,
    made: Option<Box<AudioSource>>,
}

fn run<B: Backend>(world: &World, st: &mut AudioState<B>, enabled: &AudioEnabled) {
    let Some(device) = st.device.take() else { return };
    let mut dev = device.into_inner().unwrap_or_else(|e| e.into_inner());
    run_on(world, st, &mut dev, enabled);
    st.device = Some(Mutex::new(dev));
}

fn run_on<B: Backend>(world: &World, st: &mut AudioState<B>, dev: &mut Device<B>, enabled: &AudioEnabled) {
    take_finished(st);
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
    let transforms = world.view::<Transform>();
    let parents = world.view::<Parent>();
    let sources = world.view::<AudioSource>();
    let scores = world.view::<MusicScore>();

    // Listener: first AudioListener, else the active camera.
    let ears = world.view::<AudioListener>();
    let listener = ears.entities().iter().copied().min();
    let headphones = listener.and_then(|l| ears.get(l)).is_some_and(|l| l.headphones);
    let listener = listener.or_else(|| crate::util::active_camera(world));
    let head = listener.map(|l| world_pose(&transforms, &parents, l));
    if let Some(p) = &head {
        dev.listener.set_position(p.translation, Tween::default());
        dev.listener.set_orientation(p.rotation, Tween::default());
    }
    let head = head.unwrap_or(crate::util::WorldPose {
        translation: Vec3::ZERO,
        rotation: glam::Quat::IDENTITY,
        scale: Vec3::ONE,
    });

    let mut asks = Vec::new();
    // Which sources should start this tick: autoplay once, plus event-triggered plays.
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
    let events = world.resource::<Events>();
    let (fresh, seen) = match events {
        Some(ev) => ev.unheard(st.last_event_tick, st.seen_on_last_tick, tick),
        None => (Vec::new(), 0),
    };
    for e in sorted(&sources) {
        let s = sources.get(e).unwrap();
        let asked = (s.autoplay && st.autoplayed.insert(e))
            || (!s.play_on_event.is_empty() && fresh.iter().any(|x| x.entity == Some(e) && x.kind == s.play_on_event));
        if asked {
            asks.push(Ask { entity: e, of: Of::Source, made: None });
        }
    }
    let walkers = world.view::<Footsteps>();
    for x in fresh.iter().filter(|x| x.kind == "footstep") {
        let Some((e, f)) = x.entity.and_then(|e| Some((e, walkers.get(e)?))) else { continue };
        if let Some(s) = step_sound(f, &x.data, e) {
            let at = world_pose(&transforms, &parents, e).translation;
            asks.push(Ask { entity: e, of: Of::Place(at), made: Some(Box::new(s)) });
        }
    }
    scatter(world, st, &head, dt, &mut asks);
    // The layers of a piece are asked for together, and start together once all are ready.
    for e in sorted(&scores) {
        let m = scores.get(e).unwrap();
        if !m.playing {
            continue;
        }
        let layer = |l: &MusicLayer| AudioSource {
            asset: l.asset.clone(),
            synth: l.synth.clone(),
            looping: true,
            stream: m.stream && !l.asset.is_empty(),
            bus: m.bus.clone(),
            ..Default::default()
        };
        let layers: Vec<_> = m.layers.iter().map(layer).collect();
        let keys: Vec<_> = layers.iter().map(key_of).collect();
        let had = st.scores.insert(e, keys.clone());
        if had.as_ref() == Some(&keys) {
            continue;
        }
        // Other recordings are another piece: what plays goes out as they come in.
        for p in st.playing.get_mut(&e).into_iter().flatten().filter(|p| matches!(p.of, Of::Layer(_)) && !p.ending) {
            p.ending = true;
            p.sound.stop(m.fade.max(0.02));
        }
        for w in st.waiting.extract_if(.., |w| w.entity == e && matches!(w.of, Of::Layer(_))) {
            if let Some(job) = w.job {
                st.opened.get_mut().unwrap_or_else(|e| e.into_inner()).remove(&job);
            }
        }
        for (i, s) in layers.into_iter().enumerate() {
            asks.push(Ask { entity: e, of: Of::Layer(i), made: Some(Box::new(s)) });
        }
    }
    st.last_event_tick = tick;
    st.seen_on_last_tick = seen;

    let mut loader = st.loader.take().unwrap_or_else(|| Mutex::new(Loader::new()));
    if let Ok(l) = loader.get_mut() {
        for a in asks {
            queue(st, l, a, &sources, enabled);
        }
        ring(world, st, dev, l, head.translation, enabled);
    }
    st.loader = Some(loader);

    let mix = world.view::<AudioMix>();
    let mix = sorted(&mix).first().and_then(|e| mix.get(*e)).cloned().unwrap_or_default();
    duck(st, &mix, dt);

    // Start what is ready; drop what can't load or whose source has gone.
    let waiting = std::mem::take(&mut st.waiting);
    let mut together: BTreeMap<EntityId, Option<ClockTime>> = BTreeMap::new();
    for e in st.scores.keys() {
        // A piece whose files aren't all here yet waits, whole.
        let mine = waiting.iter().filter(|w| w.entity == *e && matches!(w.of, Of::Layer(_)));
        let ready = mine.clone().all(|w| st.unloadable.contains(&w.key) || ready(st, w));
        together.insert(*e, ready.then(|| dev.clock.time() + 2));
    }
    for w in waiting {
        let own = sources.get(w.entity);
        let wanted = match w.of {
            Of::Source => own.is_some(),
            Of::Layer(_) => scores.get(w.entity).is_some_and(|m| m.playing),
            Of::Place(_) => true,
        };
        let Some(s) = w.made.as_deref().or(own).filter(|_| wanted) else {
            if let Some(job) = w.job {
                st.opened.get_mut().unwrap_or_else(|e| e.into_inner()).remove(&job);
            }
            continue;
        };
        if st.unloadable.contains(&w.key) {
            continue;
        }
        let start = match w.of {
            Of::Layer(_) => together.get(&w.entity).copied().flatten(),
            _ => None,
        };
        if !ready(st, &w) || (matches!(w.of, Of::Layer(_)) && start.is_none()) {
            st.waiting.push(w);
            continue;
        }
        let data = match w.job {
            Some(job) => st.opened.get_mut().unwrap_or_else(|e| e.into_inner()).remove(&job).unwrap(),
            None => match st.beds.get(&w.key) {
                Some(b) => Loaded::Around(b.clone()),
                None => Loaded::Whole(st.cache[&w.key].clone()),
            },
        };
        let own = world_pose(&transforms, &parents, w.entity);
        let pos = match w.of {
            Of::Place(p) => p,
            _ => own.translation,
        };
        let level = match w.of {
            Of::Layer(i) => scores.get(w.entity).map_or(0.0, |m| layer_volume(m, i)),
            _ => 1.0,
        };
        let piece =
            if matches!(w.of, Of::Layer(_)) { scores.get(w.entity).map_or(1.0, |m| m.volume.max(0.0)) } else { 1.0 };
        let volume = s.volume * level * piece * gain(&mix, &st.ducked, &s.bus);
        let name = if s.asset.is_empty() { "a made sound" } else { &s.asset };
        let whose = (w.entity, listener);
        let muffle = if s.spatial { in_the_way(world, whose, pos, &head, s.occlusion) } else { 0.0 };
        let hear =
            Hear { pos, facing: own.rotation, head: &head, headphones, volume, muffle, wet: st.echoing.wet, start };
        if let Some(mut p) = begin(dev, s, hear, data) {
            // Said in the log, because whoever is building the game may not be able to hear it.
            log::debug!("audio: playing {name} at volume {:.2}", s.volume);
            st.started.push((w.entity, s.asset.clone(), s.volume));
            (p.of, p.level) = (w.of, level);
            st.playing.entry(w.entity).or_default().push(p);
        } else {
            log::warn!("audio: {name} did not start");
        }
    }

    // Everything that plays, as it is now: where it is, how loud, what is in its way. Sounds
    // whose source is gone stop.
    let held = velay_core::held_still(world);
    let wet = st.echoing.wet;
    let ducked = &st.ducked;
    st.playing.retain(|&e, list| {
        let own = sources.get(e);
        let score = scores.get(e);
        list.retain(|p| !p.sound.stopped());
        list.retain_mut(|p| {
            let here = match p.of {
                Of::Source if own.is_none() => {
                    p.sound.stop(0.01);
                    return false;
                }
                Of::Layer(i) => {
                    let fade = score.map_or(1.0, |m| m.fade).max(0.02);
                    match score {
                        Some(m) if m.playing && i < m.layers.len() && !p.ending => {
                            let want = layer_volume(m, i);
                            let step = dt / fade;
                            p.level += (want - p.level).clamp(-step, step);
                        }
                        _ if !p.ending => {
                            p.ending = true;
                            p.sound.stop(fade);
                        }
                        _ => {}
                    }
                    Vec3::ZERO
                }
                Of::Place(at) => at,
                Of::Source => world_pose(&transforms, &parents, e).translation,
            };
            // A looping sound follows its source's numbers; any other was given them as it began.
            let now = own.filter(|s| p.of == Of::Source && p.source.looping && s.looping);
            let (volume, pitch) = now.map_or((p.source.volume, p.source.pitch), |s| (s.volume, s.pitch));
            let level = match (p.of, score) {
                (Of::Layer(_), Some(m)) => p.level * m.volume.max(0.0),
                (Of::Layer(_), None) => p.level,
                _ => 1.0,
            };
            if !p.ending {
                let volume = volume * level * gain(&mix, ducked, &p.source.bus);
                if (volume - p.volume).abs() > 1e-4 {
                    p.volume = volume;
                    p.sound.set_volume(volume);
                }
            }
            if let Sound::Around(h) = &mut p.sound {
                h.face(world_pose(&transforms, &parents, e).rotation.inverse() * head.rotation);
            }
            let mut rate = rate_of(pitch);
            if let Some(t) = &mut p.track {
                t.set_position(here, Tween::default());
                let far = here.distance(head.translation);
                if !held {
                    let before = p.distance.replace(far).unwrap_or(far);
                    let speed = (far - before) / dt.max(1e-6);
                    // A camera that cuts, or a sound that is put elsewhere, is fast for one tick only
                    // and unlike the ticks around it; what really moves was about as fast before.
                    if (speed - std::mem::replace(&mut p.rushed, speed)).abs() < 40.0 {
                        p.speed += (speed - p.speed) * (1.0 - (-dt / 0.05).exp());
                    }
                }
                if p.source.doppler > 0.0 {
                    rate *= scene::doppler(p.speed, p.source.doppler) as f64;
                }
                if let Some(way) = &p.way {
                    // Looked at a third of the time each: walls don't come and go faster.
                    if p.source.occlusion > 0.0 && (tick + e.0).is_multiple_of(3) && far < p.source.max_distance {
                        p.muffle = in_the_way(world, (e, listener), here, &head, p.source.occlusion);
                    }
                    turn(way, here, &head, p.muffle);
                }
                let send = share(wet, p.source.reverb, p.muffle);
                if (send - p.send).abs() > 1e-3 || (send == 0.0) != (p.send == 0.0) {
                    p.send = send;
                    let _ = t.set_send(dev.room.id(), volume_db(send), over(0.05));
                }
            }
            if (rate / p.pitch - 1.0).abs() > 5e-4 {
                p.pitch = rate;
                p.sound.set_pitch(rate);
            }
            true
        });
        !list.is_empty()
    });
    st.autoplayed.retain(|e| sources.contains(*e));
    st.scores.retain(|e, _| scores.get(*e).is_some_and(|m| m.playing));
}

/// Files finished since the last tick: decoded ones are kept for every play, opened streams wait
/// for the play that asked for them, recorded echoes for the listener to come by.
fn take_finished<B: Backend>(st: &mut AudioState<B>) {
    let Some(loader) = &mut st.loader else { return };
    let finished = loader.get_mut().map(|l| l.finished()).unwrap_or_default();
    for (job, result) in finished {
        if let Some((_, of)) = st.echo_job.take_if(|(id, _)| *id == job) {
            let made = match result {
                Ok(Loaded::Echo(e)) => Some(e),
                Ok(_) => None,
                Err(err) => {
                    log::warn!("audio: can't use {} as an echo: {err}", of.0);
                    None
                }
            };
            st.echoes.insert(of, made);
            continue;
        }
        let key = st.decoding.remove(&job);
        match (result, key) {
            (Ok(Loaded::Whole(d)), Some(key)) => {
                // A browser can't stream: a piece of music is decoded whole, some 20 MB a minute,
                // and a page on a phone is closed if it holds too much. So one is kept at a time.
                // (What still plays keeps its own.)
                #[cfg(target_arch = "wasm32")]
                if long(&d) {
                    let waiting = &st.waiting;
                    st.cache.retain(|k, d| !long(d) || waiting.iter().any(|w| w.key == *k));
                }
                st.cache.insert(key, d);
                forget(st);
            }
            (Ok(Loaded::Around(b)), Some(key)) => {
                st.beds.insert(key, b);
            }
            (Ok(Loaded::Echo(_)), _) => {}
            #[cfg(not(target_arch = "wasm32"))]
            (Ok(Loaded::Streamed(_)), Some(_)) => {}
            (Ok(stream), None) => {
                st.opened.get_mut().unwrap_or_else(|e| e.into_inner()).insert(job, stream);
            }
            (Err(err), key) => {
                let key = key.or_else(|| st.waiting.iter().find(|w| w.job == Some(job)).map(|w| w.key.clone()));
                log::warn!("audio: can't load {}: {err}", key.as_deref().unwrap_or("a sound"));
                if let Some(k) = key {
                    st.unloadable.insert(k);
                }
            }
        }
    }
}

/// Whether a sound is long enough to be music rather than an effect.
#[cfg(target_arch = "wasm32")]
fn long(d: &StaticSoundData) -> bool {
    d.frames.len() > d.sample_rate as usize * 20
}

/// Lets go of the made sounds asked for longest ago once there are two minutes of them: a game may
/// make every shot a little different, and each is kept to be played again. What still plays or
/// waits keeps its own.
fn forget<B: Backend>(st: &mut AudioState<B>) {
    const KEPT: usize = synth::RATE as usize * 120;
    let mut frames: usize = st.made.iter().filter_map(|k| st.cache.get(k)).map(|d| d.frames.len()).sum();
    st.made.retain(|k| {
        let Some(d) = st.cache.get(k) else { return true };
        if frames <= KEPT || st.waiting.iter().any(|w| w.key == *k) {
            return true;
        }
        frames -= d.frames.len();
        st.cache.remove(k);
        false
    });
}

/// Whether what `w` waits for has come.
fn ready<B: Backend>(st: &AudioState<B>, w: &Waiting) -> bool {
    match w.job {
        Some(job) => st.opened.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&job),
        None => st.cache.contains_key(&w.key) || st.beds.contains_key(&w.key),
    }
}

/// Puts a play in the queue and asks for its sound if nobody has. Every play waits its turn, even
/// one whose file is ready, so plays start in the order they were asked for.
fn queue<B: Backend>(
    st: &mut AudioState<B>,
    loader: &mut Loader,
    ask: Ask,
    sources: &velay_core::storage::SparseSet<AudioSource>,
    enabled: &AudioEnabled,
) {
    let Some(s) = ask.made.as_deref().or_else(|| sources.get(ask.entity)) else { return };
    let key = key_of(s);
    if st.unloadable.contains(&key) {
        return;
    }
    let made = s.asset.is_empty().then(|| s.synth.clone()).flatten();
    if made.is_some() {
        st.made.retain(|k| *k != key);
        st.made.push(key.clone());
    }
    let file = |stream| Job::File(velay_assets::resolve(enabled.asset_root.as_deref(), &s.asset), stream);
    let streamed = cfg!(not(target_arch = "wasm32")) && s.stream && made.is_none() && !s.ambisonic;
    let job = if streamed {
        Some(loader.submit(file(true)))
    } else {
        if !st.cache.contains_key(&key) && !st.beds.contains_key(&key) && !st.decoding.values().any(|a| *a == key) {
            let id = loader.submit(match made {
                Some(m) => Job::Synth(Box::new(m), s.looping),
                None if s.ambisonic => Job::Around(velay_assets::resolve(enabled.asset_root.as_deref(), &s.asset)),
                None => file(false),
            });
            st.decoding.insert(id, key.clone());
        }
        None
    };
    st.waiting.push(Waiting { entity: ask.entity, of: ask.of, made: ask.made, key, job });
}

/// The sound of one `footstep` event, or `None` when its walker is silent.
fn step_sound(f: &Footsteps, data: &serde_json::Value, e: EntityId) -> Option<AudioSource> {
    if f.volume <= 0.0 {
        return None;
    }
    let surface = data["surface"].as_str().unwrap_or("");
    let speed = data["speed"].as_f64().unwrap_or(0.0) as f32;
    let landing = data["landing"].as_bool().unwrap_or(false);
    let files = f.surfaces.get(surface).filter(|l| !l.is_empty());
    // A ground the engine has no step for either falls back to the game's step for any ground.
    let files = files.or_else(|| f.surfaces.get("").filter(|l| !l.is_empty()));
    let n = f.taken as u64;
    let asset = files.map(|l| l[pick(l.len(), n, e.0)].clone()).unwrap_or_default();
    let loud = if landing { 1.6 } else { (0.75 + speed / 5.6).clamp(0.75, 1.6) };
    Some(AudioSource {
        synth: asset.is_empty().then(|| synth::step(surface)),
        asset,
        volume: f.volume * loud,
        pitch: 1.0 + (random(n, e.0 ^ 0x5eed) * 2.0 - 1.0) * f.vary.clamp(0.0, 0.5),
        spatial: true,
        max_distance: f.max_distance,
        bus: f.bus.clone(),
        ..Default::default()
    })
}

/// Which of `len` things the `n`th draw of a series picks: hardly ever (once in 64 draws, at most)
/// the same twice in a row.
fn pick(len: usize, n: u64, series: u64) -> usize {
    if len < 2 {
        return 0;
    }
    // Each draw steps on from the last by 1 to len - 1, which can't land where it stood.
    let steps = |n: u64| 1 + (random(n, series) * (len - 1) as f32) as usize % (len - 1);
    let from = n - n % 64;
    (0..64).take_while(|i| from + i <= n).fold((from / 64) as usize % len, |at, i| (at + steps(from + i)) % len)
}

/// Asks for the next sound of each [`Ambience`] whose time has come.
fn scatter<B: Backend>(
    world: &World,
    st: &mut AudioState<B>,
    head: &crate::util::WorldPose,
    dt: f32,
    asks: &mut Vec<Ask>,
) {
    let all = world.view::<Ambience>();
    st.scattered.retain(|e, _| all.contains(*e));
    let (transforms, parents) = (world.view::<Transform>(), world.view::<Parent>());
    let span = |r: [f32; 2], x: f32| r[0] + (r[1].max(r[0]) - r[0]) * x;
    for e in sorted(&all) {
        let a = all.get(e).unwrap();
        let len = a.sounds.len() + a.synths.len();
        if len == 0 {
            continue;
        }
        let draw = |n: u64, what: u64| random(n, e.0.wrapping_mul(8) + what);
        // The first comes soon after the start, within one wait of it.
        let (wait, n, last) = st.scattered.entry(e).or_insert_with(|| (span(a.every, draw(0, 0)) * draw(0, 6), 0, len));
        let pose = world_pose(&transforms, &parents, e);
        let inside = AudioSpace { size: a.size, ..Default::default() }
            .around(pose.rotation.inverse() * (head.translation - pose.translation))
            >= 1.0;
        if !inside {
            continue;
        }
        *wait -= dt;
        if *wait > 0.0 {
            continue;
        }
        *n += 1;
        *wait = span(a.every, draw(*n, 0)).max(0.05);
        let mut i = pick(len, *n, e.0);
        if i == *last && len > 1 {
            i = (i + 1) % len;
        }
        *last = i;
        let turn = draw(*n, 2) * std::f32::consts::TAU;
        // Evenly over the ring's ground, not its radius, or they crowd round the listener.
        let (near, far) = (a.distance[0].max(0.5), a.distance[1].max(a.distance[0]).max(0.5));
        let away = (near * near + (far * far - near * near) * draw(*n, 3)).sqrt();
        let at = head.translation + Vec3::new(turn.cos() * away, span(a.height, draw(*n, 4)), turn.sin() * away);
        let s = AudioSource {
            asset: a.sounds.get(i).cloned().unwrap_or_default(),
            synth: i.checked_sub(a.sounds.len()).and_then(|i| a.synths.get(i).cloned()),
            volume: a.volume,
            pitch: 1.0 + (draw(*n, 5) * 2.0 - 1.0) * a.vary.clamp(0.0, 0.5),
            spatial: true,
            // Heard from its farthest place at about a third: they say how far they are.
            max_distance: far * 3.0,
            bus: a.bus.clone(),
            ..Default::default()
        };
        asks.push(Ask { entity: e, of: Of::Place(at), made: Some(Box::new(s)) });
    }
}

/// Sets the room to the echo of the spaces around the listener at `head`.
fn ring<B: Backend>(
    world: &World,
    st: &mut AudioState<B>,
    dev: &mut Device<B>,
    loader: &mut Loader,
    head: Vec3,
    enabled: &AudioEnabled,
) {
    let spaces = world.view::<AudioSpace>();
    let (transforms, parents) = (world.view::<Transform>(), world.view::<Parent>());
    let around: Vec<_> = sorted(&spaces)
        .into_iter()
        .map(|e| {
            let (s, p) = (spaces.get(e).unwrap(), world_pose(&transforms, &parents, e));
            (s, s.around(p.rotation.inverse() * (head - p.translation)))
        })
        .collect();
    let in_room = st.echo.as_ref().map_or("", |e| e.0.as_str());
    let mut now = scene::blend(around.iter().copied(), in_room);
    let rate = dev.dials.rate.load(std::sync::atomic::Ordering::Relaxed);
    if !now.impulse.is_empty() && rate > 0 {
        let want = (now.impulse.clone(), rate);
        if st.echo.as_ref() != Some(&want) {
            match st.echoes.get(&want) {
                Some(Some(e)) => {
                    // Whatever is there comes from the sound thread, done with, and is freed here.
                    let mut slot = dev.dials.swap.lock().unwrap_or_else(|e| e.into_inner());
                    *slot = (true, Some(Box::new(Echo::new(e.clone()))));
                    st.echo = Some(want);
                }
                Some(None) => {}
                None if st.echo_job.is_none() => {
                    let path = velay_assets::resolve(enabled.asset_root.as_deref(), &want.0);
                    st.echo_job = Some((loader.submit(Job::Echo(path, rate)), want));
                }
                None => {}
            }
        }
    }
    // Until its recording is here (or if it can't be read) a place keeps the echo the listener
    // brought along, and without one a made room stands in.
    if st.echo.is_none() {
        now.recorded = 0.0;
    }
    if now.wet == 0.0 {
        // Leaving every space, what rings in the last one rings out as it was.
        st.echoing.wet = 0.0;
        return;
    }
    let was = &st.echoing;
    if (now.seconds - was.seconds).abs() > 1e-3 || (now.damping - was.damping).abs() > 1e-3 {
        dev.reverb.set_feedback(scene::feedback(now.seconds), over(0.2));
        dev.reverb.set_damping(now.damping as f64 * 0.8, over(0.2));
    }
    dev.dials.recorded.set(now.recorded);
    st.echoing = now;
}

/// Moves each bus towards making way, or back.
fn duck<B: Backend>(st: &mut AudioState<B>, mix: &AudioMix, dt: f32) {
    let heard: std::collections::BTreeSet<&str> =
        st.playing.values().flatten().filter(|p| !p.ending).map(|p| p.source.bus.as_str()).collect();
    st.ducked.retain(|b, _| mix.buses.contains_key(b));
    for (name, bus) in &mix.buses {
        let sink = !bus.duck_for.is_empty() && bus.duck_for != *name && heard.contains(bus.duck_for.as_str());
        let to = bus.duck_to.clamp(0.0, 1.0);
        let want = if sink { to } else { 1.0 };
        let at = st.ducked.entry(name.clone()).or_insert(1.0);
        let step = (1.0 - to) * dt / bus.duck_seconds.max(0.02);
        *at = if *at < want { (*at + step.max(1e-3)).min(want) } else { (*at - step.max(1e-3)).max(want) };
    }
}

/// How loud the mix makes a sound on `bus`.
fn gain(mix: &AudioMix, ducked: &BTreeMap<String, f32>, bus: &str) -> f32 {
    let of = mix.buses.get(bus).map_or(1.0, |b| b.volume.max(0.0) * ducked.get(bus).copied().unwrap_or(1.0));
    mix.volume.max(0.0) * of
}

/// How loud layer `i` of a piece should be, the piece's own volume left out.
fn layer_volume(m: &MusicScore, i: usize) -> f32 {
    m.layers.get(i).map_or(0.0, |l| l.level(m.intensity))
}

/// How much of a sound goes to a room that is `wet`. What a wall keeps from the ears still fills
/// the room they are in, so half of what it takes is given back.
fn share(wet: f32, reverb: f32, muffle: f32) -> f32 {
    wet * reverb.clamp(0.0, 1.0) * 10f32.powf(effects::WALL_DB / 20.0 * muffle * 0.5)
}

/// The playback rate for a source's `pitch`.
fn rate_of(pitch: f32) -> f64 {
    if pitch > 0.0 { pitch.clamp(0.25, 4.0) as f64 } else { 1.0 }
}

/// How much stands between a sound at `pos` and the head, 0 to `strength`: rays to it and to the
/// places round it, so a sound at the edge of a doorway is half muffled, not switched.
fn in_the_way(
    world: &World,
    (source, listener): (EntityId, Option<EntityId>),
    pos: Vec3,
    head: &crate::util::WorldPose,
    strength: f32,
) -> f32 {
    /// How far round the sound the rays look, in meters.
    const ROUND: f32 = 0.6;
    /// How near the sound something is part of it (the box a loudspeaker sits in).
    const NEAR: f32 = 0.3;
    if strength <= 0.0 {
        return 0.0;
    }
    let Some(physics) = world.resource::<PhysicsState>() else { return 0.0 };
    let from = head.translation;
    let Some(way) = (pos - from).try_normalize() else { return 0.0 };
    let (side, up) = way.any_orthonormal_pair();
    // Neither end is muffled by what it is part of: itself, what hangs from it, and the moving body
    // it rides on (a driver's own car). A house that holds a radio is still all walls.
    let part = |h: EntityId, of: EntityId| within(world, h, of) || (physics.moves(h) && within(world, of, h));
    let counts = |h: EntityId| {
        !part(h, source) && !listener.is_some_and(|l| part(h, l)) && !world.has::<crate::CharacterController>(h)
    };
    let mut blocked = 0;
    for off in [Vec3::ZERO, side, -side, up, -up] {
        // Only places the sound itself reaches: those under the floor it stands on say nothing.
        let open = match physics.first_hit(pos - way * 0.05, off, ROUND, &counts) {
            Some((_, far)) if off != Vec3::ZERO => (far - 0.05).max(0.0),
            _ => ROUND,
        };
        let to = pos + off * open - from;
        let far = to.length() - NEAR;
        if far > 0.0 && physics.first_hit(from, to.normalize(), far, &counts).is_some() {
            blocked += 1;
        }
    }
    blocked as f32 / 5.0 * strength.min(1.0)
}

/// Tells the sound thread what lies between a sound at `pos` and the head.
fn turn(way: &WayDials, pos: Vec3, head: &crate::util::WorldPose, muffle: f32) {
    let d = (head.rotation.inverse() * (pos - head.translation)).normalize_or(Vec3::NEG_Z);
    way.right.set(d.x);
    way.up.set(d.y);
    way.back.set(d.z);
    way.muffle.set(muffle);
}

/// How a sound is heard as it begins.
struct Hear<'a> {
    pos: Vec3,
    /// How its entity is turned.
    facing: glam::Quat,
    head: &'a crate::util::WorldPose,
    headphones: bool,
    volume: f32,
    muffle: f32,
    wet: f32,
    start: Option<ClockTime>,
}

/// A [`Way`] or [`Room`] already made, for a track to take.
struct Ready<E>(E);

impl<E: kira::effect::Effect + 'static> EffectBuilder for Ready<E> {
    type Handle = ();

    fn build(self) -> (Box<dyn kira::effect::Effect>, ()) {
        (Box::new(self.0), ())
    }
}

/// Starts one play of a ready file: on a spatial track of its own when the source is spatial, at
/// the volume it is heard with and the source's pitch, looped if it loops.
fn begin<B: Backend>(dev: &mut Device<B>, s: &AudioSource, hear: Hear, data: Loaded) -> Option<Playing> {
    let rate = rate_of(s.pitch);
    let (mut track, mut way) = (None, None);
    let send = share(hear.wet, s.reverb, hear.muffle);
    if s.spatial && !matches!(data, Loaded::Around(_)) {
        let mut builder = SpatialTrackBuilder::new()
            .distances((1.0, s.max_distance.max(1.1)))
            .with_send(dev.room.id(), volume_db(send));
        if s.occlusion > 0.0 || hear.headphones {
            let dials = Arc::new(WayDials::default());
            turn(&dials, hear.pos, hear.head, hear.muffle);
            builder = builder.with_effect(Ready(Way::new(dials.clone(), hear.headphones)));
            if hear.headphones {
                // The head does the panning.
                builder = builder.spatialization_strength(0.0);
            }
            way = Some(dials);
        }
        match dev.manager.add_spatial_sub_track(dev.listener.id(), hear.pos, builder) {
            Ok(t) => track = Some(t),
            Err(err) => {
                log::warn!("audio: {err}");
                return None;
            }
        }
    }
    /// The same settings and start for either kind of sound.
    macro_rules! play {
        ($data:expr) => {{
            let mut data = $data.volume(volume_db(hear.volume));
            if rate != 1.0 {
                data = data.playback_rate(rate);
            }
            if s.looping {
                data = data.loop_region(..);
            }
            if let Some(at) = hear.start {
                data = data.start_time(at);
            }
            match &mut track {
                Some(t) => t.play(data).ok(),
                None => dev.manager.play(data).ok(),
            }
        }};
    }
    let sound = match data {
        Loaded::Whole(data) => Sound::Whole(play!(data)?),
        #[cfg(not(target_arch = "wasm32"))]
        Loaded::Streamed(data) => Sound::Streamed(play!(data)?),
        Loaded::Around(bed) => {
            let turn = hear.facing.inverse() * hear.head.rotation;
            let (looping, headphones, volume) = (s.looping, hear.headphones, volume_db(hear.volume));
            Sound::Around(dev.manager.play(Around { bed, looping, headphones, volume, rate, turn }).ok()?)
        }
        Loaded::Echo(_) => return None,
    };
    Some(Playing {
        of: Of::Source,
        source: s.clone(),
        sound,
        track,
        way,
        volume: hear.volume,
        pitch: rate,
        send,
        level: 1.0,
        muffle: hear.muffle,
        distance: None,
        speed: 0.0,
        rushed: 0.0,
        ending: false,
    })
}

fn open_device<B: Backend>() -> Result<Device<B>, String>
where
    B::Settings: Default,
    B::Error: std::fmt::Display,
{
    let mut manager = AudioManager::<B>::new(AudioManagerSettings::default()).map_err(|e| e.to_string())?;
    let listener = manager.add_listener(Vec3::ZERO, glam::Quat::IDENTITY).map_err(|e| e.to_string())?;
    let dials = Arc::new(RoomDials::default());
    let (room, reverb) = Room::new(dials.clone(), ReverbBuilder::new().mix(Mix::WET));
    let room = manager.add_send_track(SendTrackBuilder::new().with_effect(Ready(room))).map_err(|e| e.to_string())?;
    let mut clock = manager.add_clock(ClockSpeed::TicksPerSecond(20.0)).map_err(|e| e.to_string())?;
    clock.start();
    Ok(Device { manager, listener, room, reverb, dials, clock })
}

/// Decodes a sound file whole. (In a browser, [`piecemeal`] does it instead.)
fn load_sound(path: &std::path::Path) -> Result<StaticSoundData, String> {
    let bytes = velay_assets::read(path).map_err(|e| e.to_string())?;
    StaticSoundData::from_cursor(std::io::Cursor::new(bytes)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests;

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
        let (fresh, seen) = ev.unheard(4, 0, 5);
        assert_eq!(fresh.len(), 1);
        // A game system, later in tick 5, adds `late`; tick 6's audio hears only that.
        ev.events.push_back(at(5, "late"));
        ev.events.push_back(at(6, "next"));
        let (fresh, seen) = ev.unheard(5, seen, 6);
        assert_eq!(fresh.iter().map(|e| e.kind.as_str()).collect::<Vec<_>>(), ["late", "next"]);
        // Nothing new: nothing is heard twice.
        let (fresh, _) = ev.unheard(6, seen, 7);
        assert!(fresh.is_empty());
    }
}
