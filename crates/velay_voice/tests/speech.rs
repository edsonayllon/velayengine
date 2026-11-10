//! End to end on real audio: a sentence spoken by the system's voice goes through the endpointer
//! and the model, and comes back as its words. Skips where there's no model or no `say`.

use velay_voice::{Endpointer, SAMPLE_RATE, Transcriber, model, wav};

fn words(text: &str) -> Vec<String> {
    text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect()
}

#[test]
fn a_spoken_request_is_transcribed() {
    if !model::present() {
        eprintln!("skipping: no speech model in {} (velay voice --fetch gets it)", model::dir().display());
        return;
    }
    let file = std::env::temp_dir().join(format!("velay_voice_{}.wav", std::process::id()));
    let said = "Make the red tower twice as tall, and put a tree next to it.";
    let made = std::process::Command::new("say")
        .args(["-o", file.to_str().unwrap(), "--data-format=LEI16@16000", said])
        .status();
    if !made.is_ok_and(|s| s.success()) {
        eprintln!("skipping: no `say` to speak the test sentence");
        return;
    }
    let speech = wav::read(&file).unwrap();
    let _ = std::fs::remove_file(&file);
    assert!(speech.len() > SAMPLE_RATE as usize, "the spoken file is too short");

    // As the microphone would deliver it: quiet, the sentence, quiet, in small pieces.
    let quiet = vec![0.0f32; SAMPLE_RATE as usize];
    let stream: Vec<f32> = quiet.iter().chain(&speech).chain(&quiet).copied().collect();
    let mut endpointer = Endpointer::new();
    let mut utterances = Vec::new();
    for chunk in stream.chunks(512) {
        utterances.extend(endpointer.push(chunk));
    }
    assert!(!utterances.is_empty(), "the endpointer heard nothing");

    let mut model = Transcriber::load(&model::dir()).unwrap();
    let started = std::time::Instant::now();
    let heard: Vec<String> = utterances.iter().map(|u| model.transcribe(u).unwrap()).collect();
    let heard = heard.join(" ");
    eprintln!("heard {heard:?} in {:.1}s", started.elapsed().as_secs_f32());
    let (want, got) = (words(said), words(&heard));
    let missing: Vec<&String> = want.iter().filter(|w| !got.contains(w)).collect();
    assert!(missing.len() <= 1, "heard {heard:?}; missing {missing:?}");

    // The scraps a room makes (a short burst of noise, the tail of the studio's own voice) are
    // nothing either: before this, each came back as "you" and was sent as a request.
    let mut seed = 12345u32;
    let mut noise = |n: usize, level: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * level
            })
            .collect()
    };
    for (seconds, level) in [(0.4, 0.05), (0.8, 0.02), (1.2, 0.1)] {
        let burst = noise((seconds * SAMPLE_RATE as f32) as usize, level);
        assert_eq!(model.transcribe(&burst).unwrap(), "", "{seconds}s of noise at {level}");
    }
    let tail = &speech[speech.len() - SAMPLE_RATE as usize / 4..];
    assert_eq!(model.transcribe(tail).unwrap(), "", "a quarter second of a voice's tail");

    // Silence is nothing, not a made-up sentence.
    assert_eq!(model.transcribe(&vec![0.0; SAMPLE_RATE as usize * 2]).unwrap(), "");
}
