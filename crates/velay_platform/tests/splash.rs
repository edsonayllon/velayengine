//! Renders splash frames offscreen with the real renderer. Skips when there is no GPU adapter.
//! Frames land in `$CARGO_TARGET_TMPDIR/splash/` for looking at.

use velay_platform::splash::{self, Splash};
use velay_render::{Gpu, Renderer, View};

#[test]
fn splash_frames_render() {
    let gpu = match Gpu::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping: no GPU ({e:#})");
            return;
        }
    };
    let out = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("splash");
    std::fs::create_dir_all(&out).unwrap();
    let tex = splash::write_wordmark(&out).unwrap();
    let mut s = Splash::with_texture(&tex);
    let mut r = Renderer::new(&gpu);
    let mut lum = Vec::new();
    for (name, t, w, h) in [
        ("start", 0.0, 640, 360),
        ("fade_in", 0.25, 1280, 720),
        ("hold", 1.0, 1280, 720),
        ("hold_wide", 1.0, 1600, 640),
        ("fade_out", 1.9, 1280, 720),
    ] {
        let world = s.world_at(t);
        let img = r.capture(&gpu, world, &View::for_world(world), w, h).unwrap();
        img.save(out.join(format!("{name}.png"))).unwrap();
        let max = img.pixels().map(|p| p[0]).max().unwrap();
        lum.push((name, max));
    }
    eprintln!("splash frames in {} ({lum:?})", out.display());
    let get = |n: &str| lum.iter().find(|(k, _)| *k == n).unwrap().1;
    assert!(get("start") < 10, "starts black");
    assert!(get("hold") > 200, "wordmark visible at full opacity");
    assert!(get("fade_in") < get("hold") && get("fade_out") < get("hold"));
    assert!(r.asset_errors().is_empty(), "texture loaded: {:?}", r.asset_errors());
}
