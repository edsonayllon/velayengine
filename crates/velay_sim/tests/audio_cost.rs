//! The game's tick never waits on a sound file or the sound device: both are made ready on
//! other threads, and a sound starts on a later tick. Ignored by default: it opens this
//! machine's sound device. `cargo test -p velay_sim --test audio_cost -- --ignored --nocapture`
use std::time::{Duration, Instant};
use velay_core::{Time, World};
use velay_sim::{AudioEnabled, AudioSource};

/// A second of a 440 Hz tone at 48 kHz, stereo 16-bit: about 190 KB, enough to take a decoder
/// a while.
fn tone(path: &std::path::Path, seconds: u32) {
    let (rate, ch) = (48_000u32, 2u16);
    let frames = rate * seconds;
    let mut wav = Vec::new();
    let data = frames * ch as u32 * 2;
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&ch.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * ch as u32 * 2).to_le_bytes());
    wav.extend_from_slice(&(ch * 2).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data.to_le_bytes());
    for i in 0..frames {
        let v = ((i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * 3000.0) as i16;
        for _ in 0..ch {
            wav.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, wav).unwrap();
}

#[test]
#[ignore]
fn a_tick_never_waits_on_a_sound_file_or_the_device() {
    let dir = std::env::temp_dir().join(format!("velay_audio_cost_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    tone(&dir.join("assets/long.wav"), 6);
    let mut world = World::new();
    velay_sim::setup(&mut world);
    world.insert_resource(Time::default());
    world.insert_resource(AudioEnabled { asset_root: Some(dir.clone()) });
    let mut worst = Duration::ZERO;
    let mut tick = |world: &mut World, n: u64| {
        world.insert_resource(Time { tick: n, ..Time::default() });
        let t = Instant::now();
        velay_sim::audio::audio(world);
        worst = worst.max(t.elapsed());
        std::thread::sleep(Duration::from_millis(8));
    };
    let e = world.spawn();
    world.insert(e, AudioSource { asset: "assets/long.wav".into(), volume: 0.0, ..Default::default() });
    let mut heard = None;
    for n in 0..400u64 {
        tick(&mut world, n);
        let sounds = world
            .resource::<velay_sim::events::Events>()
            .map(|ev| ev.events.iter().filter(|x| x.kind == "sound").count());
        if sounds.unwrap_or(0) > 0 {
            heard = Some(n);
            break;
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    println!("the sound started on tick {heard:?}; the slowest tick took {:.3} ms", worst.as_secs_f64() * 1e3);
    assert!(heard.is_some(), "the sound never started");
    assert!(worst < Duration::from_millis(2), "a tick waited {:.1} ms on audio", worst.as_secs_f64() * 1e3);
}
