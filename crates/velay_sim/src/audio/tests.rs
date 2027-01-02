//! The whole of the audio system heard through a device that writes to memory, so what reaches the
//! ears can be measured without one.

use super::*;
use kira::backend::Renderer;
use velay_core::Transform;

const RATE: u32 = 48_000;

/// A sound device that keeps what it is asked to play.
#[derive(Default)]
struct Tape(Option<Mutex<Renderer>>);

impl Backend for Tape {
    type Settings = ();
    type Error = String;

    fn setup(_: (), _: usize) -> Result<(Self, u32), String> {
        Ok((Tape(None), RATE))
    }

    fn start(&mut self, renderer: Renderer) -> Result<(), String> {
        self.0 = Some(Mutex::new(renderer));
        Ok(())
    }
}

struct Stage {
    world: World,
    st: AudioState<Tape>,
    tick: u64,
}

impl Stage {
    fn new() -> Stage {
        let mut world = World::new();
        crate::setup(&mut world);
        world.insert_resource(Time::default());
        let st = AudioState { device: Some(Mutex::new(open_device().unwrap())), ..Default::default() };
        let mut stage = Stage { world, st, tick: 0 };
        let ears = stage.put([0.0; 3]);
        stage.world.insert(ears, AudioListener::default());
        stage
    }

    fn put(&mut self, at: [f32; 3]) -> EntityId {
        let e = self.world.spawn();
        self.world.insert(e, Transform { translation: at.into(), ..Default::default() });
        e
    }

    fn ears(&self) -> EntityId {
        self.world.view::<AudioListener>().entities()[0]
    }

    /// One tick, and the sound of it: left and right.
    fn tick(&mut self) -> Vec<[f32; 2]> {
        self.tick += 1;
        self.world.insert_resource(Time { tick: self.tick, ..Time::default() });
        run(&self.world, &mut self.st, &AudioEnabled::default());
        self.listen()
    }

    fn listen(&mut self) -> Vec<[f32; 2]> {
        let mut out = vec![0.0; RATE as usize / 60 * 2];
        let dev = self.st.device.as_mut().unwrap().get_mut().unwrap();
        let r = dev.manager.backend_mut().0.as_mut().unwrap().get_mut().unwrap();
        r.on_start_processing();
        r.process(&mut out, 2);
        out.as_chunks::<2>().0.to_vec()
    }

    /// Runs until every sound asked for has started, then `seconds` more, and gives those.
    fn hear(&mut self, seconds: f32) -> Vec<[f32; 2]> {
        for _ in 0..1000 {
            self.tick();
            if self.st.waiting.is_empty() && self.st.echo_job.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(self.st.waiting.is_empty(), "a sound never came");
        self.run(seconds)
    }

    fn run(&mut self, seconds: f32) -> Vec<[f32; 2]> {
        (0..(seconds * 60.0) as usize).flat_map(|_| self.tick()).collect()
    }
}

fn loud(s: &[[f32; 2]]) -> f32 {
    (s.iter().map(|f| f[0] * f[0] + f[1] * f[1]).sum::<f32>() / (2 * s.len()).max(1) as f32).sqrt()
}

/// The pitch of a tone, from how often it crosses zero.
fn pitch(s: &[[f32; 2]]) -> f32 {
    let up = s.windows(2).filter(|w| w[0][0] <= 0.0 && w[1][0] > 0.0).count();
    up as f32 * RATE as f32 / s.len() as f32
}

fn hum() -> AudioSource {
    AudioSource {
        synth: Some(Synth { hz: 400.0, seconds: 0.5, ..Default::default() }),
        looping: true,
        ..Default::default()
    }
}

fn hiss() -> Synth {
    Synth { noise: 1.0, seconds: 1.0, ..Default::default() }
}

#[test]
fn a_made_sound_is_heard_and_a_loop_follows_its_source() {
    let mut s = Stage::new();
    let e = s.put([0.0; 3]);
    s.world.insert(e, hum());
    let first = s.hear(0.5);
    assert!(loud(&first) > 0.1);
    assert!((pitch(&first) - 400.0).abs() < 4.0, "{}", pitch(&first));
    s.world.insert(e, AudioSource { volume: 0.25, pitch: 1.5, ..hum() });
    s.run(0.3);
    let then = s.run(0.5);
    assert!((loud(&then) / loud(&first) - 0.25).abs() < 0.02);
    assert!((pitch(&then) - 600.0).abs() < 6.0, "{}", pitch(&then));
    s.world.despawn(e);
    s.run(0.1);
    assert_eq!(loud(&s.run(0.1)), 0.0, "a sound ends with its source");
}

#[test]
fn a_wall_muffles_what_is_behind_it() {
    let mut s = Stage::new();
    let e = s.put([0.0, 0.0, -6.0]);
    s.world.insert(e, AudioSource { synth: Some(hiss()), looping: true, spatial: true, occlusion: 1.0, ..hum() });
    let clear = s.hear(0.5);
    let wall = s.put([0.0, 0.0, -3.0]);
    let slab = crate::ColliderShape::Box { half_extents: [4.0, 4.0, 0.1] };
    s.world.insert(wall, crate::Collider { shape: slab, ..Default::default() });
    crate::physics::physics_sync(&mut s.world);
    crate::physics::physics_step(&mut s.world);
    s.run(0.4);
    let behind = s.run(0.5);
    assert!(loud(&behind) < loud(&clear) * 0.2, "{} {}", loud(&behind), loud(&clear));
    // Half way past its edge, half the rays get by.
    let half = Transform { translation: [4.0, 0.0, -3.0].into(), ..Default::default() };
    s.world.insert(wall, half);
    crate::physics::physics_sync(&mut s.world);
    crate::physics::physics_step(&mut s.world);
    s.run(0.4);
    let edge = s.run(0.5);
    assert!(loud(&edge) > loud(&behind) * 1.3 && loud(&edge) < loud(&clear) * 0.95);
}

#[test]
fn a_sound_coming_nearer_is_higher() {
    let mut s = Stage::new();
    let e = s.put([0.0, 0.0, -28.0]);
    s.world.insert(e, AudioSource { doppler: 1.0, spatial: true, max_distance: 200.0, ..hum() });
    s.hear(0.1);
    let mut heard = Vec::new();
    for i in 0..45 {
        let z = -28.0 + i as f32 * 30.0 / 60.0;
        s.world.insert(e, Transform { translation: [0.0, 0.0, z].into(), ..Default::default() });
        let t = s.tick();
        if i > 20 {
            heard.extend(t);
        }
    }
    let want = 400.0 * 343.0 / 313.0;
    assert!((pitch(&heard) - want).abs() < 6.0, "{} for {want}", pitch(&heard));
}

/// How loud the half second after a short knock has gone quiet is.
fn after_a_knock(space: Option<AudioSpace>) -> f32 {
    let mut s = Stage::new();
    if let Some(space) = space {
        let e = s.put([0.0; 3]);
        s.world.insert(e, space);
        s.hear(0.1);
    }
    let e = s.put([0.0, 0.0, -2.0]);
    let knock = Synth { seconds: 0.05, release: 0.04, ..hiss() };
    s.world.insert(e, AudioSource { synth: Some(knock), spatial: true, ..Default::default() });
    s.hear(0.2);
    loud(&s.run(0.5))
}

#[test]
fn a_room_rings_and_the_open_does_not() {
    assert_eq!(after_a_knock(None), 0.0);
    let short = after_a_knock(Some(AudioSpace { seconds: 0.3, ..Default::default() }));
    let long = after_a_knock(Some(AudioSpace { seconds: 4.0, ..Default::default() }));
    assert!(long > 1e-3 && long > short * 5.0, "{short} {long}");
    let elsewhere = AudioSpace { size: [1.0; 3], seconds: 4.0, ..Default::default() };
    let mut s = Stage::new();
    let e = s.put([50.0, 0.0, 0.0]);
    s.world.insert(e, elsewhere);
    s.hear(0.1);
    assert_eq!(s.st.echoing.wet, 0.0);
}

/// Writes a sound file of `frames` (left, right) and gives its path.
fn wav(name: &str, frames: &[[f32; 2]]) -> String {
    let path = std::env::temp_dir().join(format!("velay_{name}_{}.wav", std::process::id()));
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + frames.len() as u32 * 4).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    for v in [1u16, 2] {
        w.extend_from_slice(&v.to_le_bytes());
    }
    w.extend_from_slice(&RATE.to_le_bytes());
    w.extend_from_slice(&(RATE * 4).to_le_bytes());
    w.extend_from_slice(&4u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(frames.len() as u32 * 4).to_le_bytes());
    for f in frames {
        for v in f {
            w.extend_from_slice(&((v * 32000.0) as i16).to_le_bytes());
        }
    }
    std::fs::write(&path, w).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn a_recorded_echo_is_the_rooms() {
    // A canyon: one clap comes back once, 0.4 s later, from the right.
    let mut ir = vec![[0.0; 2]; RATE as usize / 2];
    ir[RATE as usize * 2 / 5] = [0.0, 0.9];
    let impulse = wav("canyon", &ir);
    let mut s = Stage::new();
    let e = s.put([0.0; 3]);
    s.world.insert(e, AudioSpace { impulse: impulse.clone(), wet: 1.0, ..Default::default() });
    s.hear(1.5);
    let _ = std::fs::remove_file(&impulse);
    let e = s.put([0.0, 0.0, -2.0]);
    let knock = Synth { seconds: 0.05, release: 0.04, ..hiss() };
    s.world.insert(e, AudioSource { synth: Some(knock), spatial: true, ..Default::default() });
    s.hear(0.0);
    let gap = s.run(0.3);
    let back = s.run(0.3);
    let quiet = &gap[gap.len() / 2..];
    assert!(loud(&back) > 0.005 && loud(&back) > loud(quiet) * 5.0, "{} {}", loud(&back), loud(quiet));
    let side = |i: usize| back.iter().map(|f| f[i] * f[i]).sum::<f32>();
    assert!(side(1) > side(0) * 20.0, "the echo comes from the right");
}

#[test]
fn a_bus_makes_way_for_another() {
    let mut s = Stage::new();
    let mix = s.put([0.0; 3]);
    let music = AudioBus { duck_for: "voice".into(), duck_to: 0.2, ..Default::default() };
    s.world.insert(mix, AudioMix { buses: [("music".to_string(), music)].into(), ..Default::default() });
    let e = s.put([0.0; 3]);
    s.world.insert(e, AudioSource { bus: "music".into(), ..hum() });
    let before = s.hear(0.3);
    let voice = s.put([0.0; 3]);
    s.world.insert(voice, AudioSource { bus: "voice".into(), volume: 0.0, ..hum() });
    s.hear(0.6);
    let under = s.run(0.3);
    assert!((loud(&under) / loud(&before) - 0.2).abs() < 0.02);
    s.world.despawn(voice);
    s.run(0.6);
    assert!((loud(&s.run(0.3)) / loud(&before) - 1.0).abs() < 0.02);
    s.world.insert(mix, AudioMix { volume: 0.0, ..Default::default() });
    s.run(0.3);
    assert_eq!(loud(&s.run(0.1)), 0.0);
}

#[test]
fn the_layers_of_a_piece_start_together_and_come_and_go() {
    let mut s = Stage::new();
    let e = s.put([0.0; 3]);
    let tone = |turned: f32| MusicLayer {
        synth: Some(Synth { hz: 300.0, seconds: 1.0, ..Default::default() }),
        from: turned,
        ..Default::default()
    };
    let piece = MusicScore { layers: vec![tone(0.0), tone(0.6)], intensity: 1.0, fade: 0.5, ..Default::default() };
    s.world.insert(e, piece.clone());
    s.hear(0.2);
    // Two of the same tone, in step, are exactly twice one.
    let both = s.run(0.3);
    s.world.insert(e, MusicScore { intensity: 0.0, ..piece.clone() });
    s.run(0.7);
    let one = s.run(0.3);
    assert!((loud(&both) / loud(&one) - 2.0).abs() < 0.01, "{} {}", loud(&both), loud(&one));
    s.world.insert(e, MusicScore { playing: false, ..piece.clone() });
    s.run(0.7);
    assert_eq!(loud(&s.run(0.1)), 0.0);
    s.world.insert(e, piece);
    s.hear(0.3);
    assert!(loud(&s.run(0.3)) > 0.1, "it starts again");
}

#[test]
fn headphones_hear_the_near_ear_first() {
    let mut s = Stage::new();
    let ears = s.ears();
    s.world.insert(ears, AudioListener { headphones: true });
    let e = s.put([5.0, 0.0, 0.0]);
    s.world.insert(e, AudioSource { synth: Some(hiss()), spatial: true, looping: true, ..Default::default() });
    let h = s.hear(0.3);
    let alike = |late: usize| h.windows(late + 1).map(|w| w[late][0] * w[0][1]).sum::<f32>();
    let best = (0..60).max_by(|a, b| alike(*a).total_cmp(&alike(*b))).unwrap();
    assert!((24..36).contains(&best), "the left ear hears it {best} samples late");
}

#[test]
fn a_recording_from_every_side_stays_where_it_is() {
    // A hiss recorded straight to the left: as loud along y as it is at all.
    let path = std::env::temp_dir().join(format!("velay_around_{}.wav", std::process::id()));
    let mut wav = b"RIFF....WAVEfmt ".to_vec();
    wav.extend(16u32.to_le_bytes());
    for v in [3u16, 4] {
        wav.extend(v.to_le_bytes());
    }
    wav.extend(RATE.to_le_bytes());
    wav.extend((RATE * 16).to_le_bytes());
    for v in [16u16, 32] {
        wav.extend(v.to_le_bytes());
    }
    wav.extend(b"data");
    wav.extend((RATE * 16).to_le_bytes());
    for i in 0..RATE as u64 {
        let v = random(i, 3) - 0.5;
        for c in [v, v, 0.0, 0.0] {
            wav.extend(c.to_le_bytes());
        }
    }
    std::fs::write(&path, wav).unwrap();
    for headphones in [false, true] {
        let mut s = Stage::new();
        let ears = s.ears();
        s.world.insert(ears, AudioListener { headphones });
        let e = s.put([9.0, 0.0, 0.0]);
        let asset = path.to_string_lossy().into_owned();
        s.world.insert(e, AudioSource { asset, ambisonic: true, looping: true, ..Default::default() });
        let sides = |h: Vec<[f32; 2]>| [0, 1].map(|i| loud(&h.iter().map(|f| [f[i]; 2]).collect::<Vec<_>>()));
        let [l, r] = sides(s.hear(0.3));
        assert!(l > 1.5 * r && l > 0.05, "{headphones}: {l} {r}");
        // Facing away from it, it is at the other ear; so it is when it is the recording that turns.
        let about = |s: &mut Stage, e, turn: f32| {
            let t = s.world.get::<Transform>(e).unwrap();
            s.world.insert(e, Transform { rotation: glam::Quat::from_rotation_y(turn), ..t });
            s.run(0.4);
        };
        about(&mut s, ears, std::f32::consts::PI);
        let [l2, r2] = sides(s.run(0.3));
        assert!(r2 > 1.5 * l2 && (r2 / l - 1.0).abs() < 0.2, "{headphones}: {l2} {r2}");
        about(&mut s, e, std::f32::consts::PI);
        let [l3, r3] = sides(s.run(0.3));
        assert!(l3 > 1.5 * r3, "{headphones}: {l3} {r3}");
        s.world.remove::<AudioSource>(e);
        s.run(0.2);
        assert_eq!(loud(&s.run(0.1)), 0.0);
    }
    let _ = std::fs::remove_file(&path);
    assert!(Bed::read(b"RIFF....WAVE").is_err() && Bed::read(b"no").is_err());
}

#[test]
fn ambience_scatters_sounds_and_a_step_sounds_like_its_ground() {
    let mut s = Stage::new();
    let e = s.put([0.0; 3]);
    let drip = Synth { seconds: 0.1, ..Default::default() };
    s.world.insert(e, Ambience { synths: vec![drip], every: [0.2, 0.4], ..Default::default() });
    let mut places = Vec::new();
    for _ in 0..240 {
        s.tick();
        std::thread::sleep(std::time::Duration::from_millis(1));
        for p in s.st.playing.values().flatten() {
            if let Of::Place(at) = p.of
                && !places.contains(&at)
            {
                places.push(at);
            }
        }
    }
    assert!((8..=20).contains(&places.len()), "{}", places.len());
    assert!(places.iter().all(|p| (5.9..20.1).contains(&p.with_y(0.0).length()) && (0.0..=5.0).contains(&p.y)));

    let f = Footsteps { surfaces: [("wood".into(), vec!["a.ogg".to_string()])].into(), ..Default::default() };
    let on = |surface: &str| step_sound(&f, &serde_json::json!({"surface": surface, "speed": 1.4}), e).unwrap();
    assert_eq!(on("wood").asset, "a.ogg");
    assert_eq!(on("snow").synth, Some(synth::step("snow")));
    let any = Footsteps { surfaces: [(String::new(), vec!["b.ogg".to_string()])].into(), ..Default::default() };
    assert_eq!(step_sound(&any, &serde_json::json!({"surface": "snow"}), e).unwrap().asset, "b.ogg");
    assert!(step_sound(&Footsteps { volume: 0.0, ..f }, &serde_json::json!({}), e).is_none());
}

#[test]
fn a_pick_hardly_ever_repeats() {
    for len in [2, 3, 5] {
        let same = (1..640).filter(|n| pick(len, *n, 9) == pick(len, n - 1, 9)).count();
        assert!(same <= 9, "{len}: {same}");
        assert!((0..200).all(|n| pick(len, n, 9) < len));
    }
}

fn block(s: &mut Stage, at: [f32; 3], half_extents: [f32; 3]) -> EntityId {
    let e = s.put(at);
    let shape = crate::ColliderShape::Box { half_extents };
    s.world.insert(e, crate::Collider { shape, ..Default::default() });
    e
}

/// How much is in the way of the one sound that plays.
fn muffle(s: &mut Stage) -> f32 {
    crate::physics::physics_sync(&mut s.world);
    crate::physics::physics_step(&mut s.world);
    s.hear(0.1);
    s.st.playing.values().flatten().next().unwrap().muffle
}

#[test]
fn nothing_is_muffled_by_what_it_stands_on_or_rides_in() {
    let radio = AudioSource { spatial: true, occlusion: 1.0, ..hum() };
    let mut s = Stage::new();
    // On the floor, in plain view.
    block(&mut s, [0.0, -2.0, 0.0], [20.0, 0.5, 20.0]);
    let e = s.put([0.0, -1.5, -8.0]);
    s.world.insert(e, radio.clone());
    assert_eq!(muffle(&mut s), 0.0);

    // The ears of a body whose capsule or shell is around them.
    let mut s = Stage::new();
    let car = block(&mut s, [0.0; 3], [1.0; 3]);
    s.world.insert(car, crate::RigidBody { kind: crate::BodyKind::Kinematic, ..Default::default() });
    let ears = s.ears();
    s.world.insert(ears, Parent { entity: car });
    let e = s.put([0.0, 0.0, -8.0]);
    s.world.insert(e, radio.clone());
    assert_eq!(muffle(&mut s), 0.0);

    // A house muffles the radio it holds: walls are walls.
    let mut s = Stage::new();
    let house = block(&mut s, [0.0, 0.0, -8.0], [2.0; 3]);
    let e = s.put([0.0; 3]);
    s.world.insert(e, Parent { entity: house });
    s.world.insert(e, radio);
    assert_eq!(muffle(&mut s), 1.0);
}

#[test]
fn a_cut_is_not_a_flight() {
    let mut s = Stage::new();
    let e = s.put([0.0, 0.0, -10.0]);
    s.world.insert(e, AudioSource { doppler: 1.0, spatial: true, ..hum() });
    s.hear(0.2);
    s.world.insert(e, Transform { translation: [0.0, 0.0, -7.5].into(), ..Default::default() });
    for _ in 0..5 {
        s.tick();
        assert_eq!(s.st.playing[&e][0].speed, 0.0);
    }
}

#[test]
fn a_piece_takes_up_the_layers_it_is_given_and_ends_when_told() {
    let mut s = Stage::new();
    let e = s.put([0.0; 3]);
    s.world.insert(e, MusicScore::default());
    s.run(0.1);
    let tone =
        |hz: f32| MusicLayer { synth: Some(Synth { hz, seconds: 1.0, ..Default::default() }), ..Default::default() };
    let piece = |hz: f32| MusicScore { layers: vec![tone(hz)], fade: 0.5, ..Default::default() };
    s.world.insert(e, piece(300.0));
    s.hear(0.2); // the layers start together, a tenth of a second on
    let h = s.run(0.3);
    assert!((pitch(&h) - 300.0).abs() < 5.0);
    s.world.insert(e, piece(500.0));
    s.hear(0.6);
    assert!((pitch(&s.run(0.3)) - 500.0).abs() < 5.0);
    assert_eq!(s.st.playing[&e].len(), 1);
    // Left and taken up again while it fades: it must not come back.
    s.world.insert(e, MusicScore { playing: false, fade: 5.0, ..piece(500.0) });
    s.run(0.1);
    for paused in [true, false] {
        for p in s.st.playing.values_mut().flatten() {
            hold(p, paused);
        }
        s.run(0.2);
    }
    assert_eq!(loud(&s.run(0.1)), 0.0);
    assert!(s.st.playing.is_empty());
}

#[test]
fn one_recorded_echo_hands_over_to_another_without_being_read_twice() {
    let mut ir = vec![[0.0; 2]; 4000];
    ir[0] = [0.9, 0.0];
    let left = wav("left", &ir);
    ir[0] = [0.0, 0.9];
    let right = wav("right", &ir);
    let mut s = Stage::new();
    let ears = s.ears();
    for (x, impulse) in [(0.0, &left), (10.0, &right)] {
        let e = s.put([x, 0.0, 0.0]);
        s.world.insert(e, AudioSpace { size: [8.0; 3], impulse: impulse.clone(), wet: 1.0, ..Default::default() });
    }
    let e = s.put([5.0, 0.0, -300.0]);
    s.world.insert(e, AudioSource { synth: Some(hiss()), spatial: true, looping: true, max_distance: 1e6, ..hum() });
    s.hear(1.5);
    let side = |s: &mut Stage| {
        let h = s.run(0.2);
        h.iter().map(|f| f[0] * f[0]).sum::<f32>() / h.iter().map(|f| f[1] * f[1]).sum::<f32>()
    };
    assert!(side(&mut s) > 1.5);
    let go = |s: &mut Stage, x: f32| {
        s.world.insert(ears, Transform { translation: [x, 0.0, 0.0].into(), ..Default::default() });
        s.hear(1.0);
    };
    go(&mut s, 10.0);
    assert!(side(&mut s) < 0.7);
    // Both are kept now, so the way back needs no file.
    let _ = (std::fs::remove_file(&left), std::fs::remove_file(&right));
    go(&mut s, 0.0);
    assert!(side(&mut s) > 1.5);
    go(&mut s, 10.0);
    assert!(side(&mut s) < 0.7);
}

#[test]
fn made_sounds_are_not_kept_for_ever() {
    let mut s = Stage::new();
    for seed in 0..12 {
        let e = s.put([0.0; 3]);
        let long = Synth { seconds: 20.0, seed, ..hiss() };
        s.world.insert(e, AudioSource { synth: Some(long), ..Default::default() });
        s.hear(0.0);
    }
    assert!((5..=7).contains(&s.st.cache.len()), "{}", s.st.cache.len());
    assert_eq!(s.st.cache.len(), s.st.made.len());
}

#[test]
fn a_file_decoded_a_little_at_a_time_is_the_whole_file() {
    use super::piecemeal::Pieces;
    let tone = |n: usize| (0..n).map(|i| [(i as f32 * 0.05).sin() * 0.5, 0.25]).collect::<Vec<_>>();
    let long = wav("piecemeal_long", &tone(RATE as usize * 4));
    let short = wav("piecemeal_short", &tone(900));
    let mut p = Pieces::default();
    p.ask(1, Job::File(long.clone().into(), false));
    p.ask(2, Job::File(short.into(), false));
    p.ask(3, Job::File("/nowhere/to/be/heard.wav".into(), false));
    let (mut order, mut turns) = (Vec::new(), 0);
    while order.len() < 3 {
        for (id, r) in p.work(std::time::Duration::ZERO) {
            if id == 1 {
                let Ok(Loaded::Whole(d)) = &r else { panic!("the long one is a sound") };
                let whole = load_sound(std::path::Path::new(&long)).unwrap();
                assert_eq!((d.sample_rate, &d.frames), (whole.sample_rate, &whole.frames));
            }
            order.push((id, r.is_ok()));
        }
        turns += 1;
        assert!(turns < 10_000, "it never ends");
    }
    // What isn't there is told at once, and the short one doesn't wait for the long one.
    assert_eq!(order, [(3, false), (2, true), (1, true)]);
    assert!(turns > 10, "the long file took {turns} turns: it was decoded at one go");
}
