//! The voice says what it's given: Velay's own ears hear the words back. Skips itself unless both
//! models are already on disk (it never downloads).
#![cfg(feature = "speak")]

use velay_voice::{Transcriber, model, speak, wav};

#[test]
fn the_voice_is_heard_back_word_for_word() {
    if !speak::present() || !model::present() {
        eprintln!("skipped: the voice or the speech model isn't downloaded");
        return;
    }
    let voice = speak::Voice::load(&speak::dir()).unwrap();
    let said = voice.speak("The tower is ready to look at.").unwrap();
    let seconds = said.len() as f32 / speak::SAMPLE_RATE as f32;
    assert!((1.0..6.0).contains(&seconds), "{seconds}s of audio");
    let heard = Transcriber::load(&model::dir())
        .unwrap()
        .transcribe(&wav::resample(&said, speak::SAMPLE_RATE, velay_voice::SAMPLE_RATE))
        .unwrap();
    assert_eq!(heard.trim().trim_end_matches('.').to_lowercase(), "the tower is ready to look at");
}
