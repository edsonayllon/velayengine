//! `cargo run -p velay_voice --example voice -- fetch` downloads the speech model;
//! `... -- <file.wav>` transcribes a recording.

fn main() -> anyhow::Result<()> {
    let arg = std::env::args().nth(1).unwrap_or_default();
    let dir = velay_voice::model::ensure(&mut |note| eprintln!("{note}"))?;
    if arg == "fetch" || arg.is_empty() {
        println!("the speech model is in {}", dir.display());
        return Ok(());
    }
    let samples = velay_voice::wav::read(std::path::Path::new(&arg))?;
    let started = std::time::Instant::now();
    let text = velay_voice::Transcriber::load(&dir)?.transcribe(&samples)?;
    eprintln!("{:.1}s of audio in {:.1}s", samples.len() as f32 / 16000.0, started.elapsed().as_secs_f32());
    println!("{text}");
    Ok(())
}
