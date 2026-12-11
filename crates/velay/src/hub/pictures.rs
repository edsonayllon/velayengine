//! Every world in the hub has a picture, without anyone remembering to make one.
//!
//! A world's picture comes from the best source it has: the studio's own (`.velay/picture.png`,
//! written on every step: the game as the person sees it, without its UI), a picture the
//! project ships (`.velay/thumbnail.png`, `thumbnail.png`, the first of `screenshots/`), or else
//! a render the hub makes itself from the saved world, the way `velay play` loads it. The export
//! icon is the last resort, since it shows the brand rather than the world.
//!
//! Whatever the source, the hub keeps two copies under `$VELAY_HOME/hub/pictures/`: the picture
//! cover-cropped to the hub's 4:5 tile ([`PICTURE`]), and a small blurred one ([`SOFT`]) that
//! the GPU stretches into the dream at the window's edges and the chosen world's ground. Both are
//! made once per version of the source, on a worker thread, so the hub never waits on them and
//! never adds per-pixel work to a frame.

use super::Entry;
use anyhow::{Context, Result};
use image::imageops::FilterType;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::SystemTime;
use velay_core::{Game, World};
use velay_render::View;
use velay_server::Project;

/// The size of a world's picture, in pixels: the hub's 4:5 tile at twice its largest size on a
/// 16:9 window, so it stays sharp on a Retina screen. The studio captures at this size too.
pub const PICTURE: [u32; 2] = [640, 800];
/// The soft copy: small, and blurred before it's stretched, so stretching shows no texels.
const SOFT: [u32; 2] = [160, 200];
/// How much the soft copy is blurred, in its own pixels.
const SOFT_SIGMA: f32 = 6.0;
/// Bumped when the hub's own render changes, so pictures made the old way are redone.
const RENDER_VERSION: &[u8] = b"render-4";

/// A world's picture in the hub's two forms.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// Cover-cropped to [`PICTURE`].
    pub sharp: PathBuf,
    /// Blurred, for the dream at the edges and the chosen world's ground.
    pub soft: PathBuf,
}

/// Where a world's picture comes from.
#[derive(Clone, Debug, PartialEq)]
enum Source {
    /// A picture file.
    File(PathBuf),
    /// The hub renders the saved world.
    Render,
}

/// The source a world's picture comes from now, and a key that changes whenever the source does
/// (its path and modified time), so a stale picture is never shown as current.
fn source(root: &Path) -> (Source, u64) {
    let shipped = [".velay/picture.png", ".velay/thumbnail.png", "thumbnail.png"]
        .into_iter()
        .map(|p| root.join(p))
        .find(|p| p.is_file())
        .or_else(|| first_screenshot(root));
    match shipped {
        Some(file) => {
            let key = hash(&[root.as_os_str().as_encoded_bytes(), file.as_os_str().as_encoded_bytes(), &stamp(&file)]);
            (Source::File(file), key)
        }
        None => {
            // A render is as fresh as the saved world: its snapshot and the ops after it.
            let (world, ops) = Project::open(root)
                .map(|p| (p.world_path(), p.ops_path()))
                .unwrap_or_else(|_| (root.join("velay.json"), root.join("velay.json")));
            let key = hash(&[root.as_os_str().as_encoded_bytes(), RENDER_VERSION, &stamp(&world), &stamp(&ops)]);
            (Source::Render, key)
        }
    }
}

fn first_screenshot(root: &Path) -> Option<PathBuf> {
    let mut shots: Vec<PathBuf> = std::fs::read_dir(root.join("screenshots"))
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("png")))
        .collect();
    shots.sort();
    shots.into_iter().next()
}

/// The export icon, if the project names one: a picture of last resort.
fn icon(root: &Path) -> Option<PathBuf> {
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("velay.json")).ok()?).ok()?;
    let icon = root.join(cfg["export"]["icon"].as_str()?);
    icon.is_file().then_some(icon)
}

fn stamp(p: &Path) -> [u8; 16] {
    let t = std::fs::metadata(p).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    let d = t.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default();
    let mut out = [0; 16];
    out[..8].copy_from_slice(&d.as_secs().to_le_bytes());
    out[8..12].copy_from_slice(&d.subsec_nanos().to_le_bytes());
    out
}

/// FNV-1a over the parts: stable across runs and Rust versions, unlike `DefaultHasher`.
fn hash(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for b in part.iter().chain(&[0xFF]) {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
thread_local! {
    /// Where this test thread's pictures go, instead of `$VELAY_HOME`.
    static TEST_DIR: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

fn dir() -> PathBuf {
    #[cfg(test)]
    if let Some(d) = TEST_DIR.with(|d| d.borrow().clone()) {
        return d;
    }
    velay_platform::velay_home().join("hub/pictures")
}

/// The cache files for a world (`root`) and a version of its source (`key`). They share a prefix
/// per world, so writing a new version can clear the old ones.
fn paths(root: &Path, key: u64) -> (String, Picture) {
    let prefix = format!("{:016x}", hash(&[root.as_os_str().as_encoded_bytes()]));
    let d = dir();
    let pic = Picture {
        sharp: d.join(format!("{prefix}-{key:016x}.png")),
        soft: d.join(format!("{prefix}-{key:016x}-soft.png")),
    };
    (prefix, pic)
}

/// The world's picture, if it's already made for the current version of its source. Only reads
/// file times, so the hub can call it for every world while it lists them.
pub fn cached(root: &Path) -> Option<Picture> {
    let (_, key) = source(root);
    let (_, pic) = paths(root, key);
    (pic.sharp.is_file() && pic.soft.is_file()).then_some(pic)
}

/// Makes the world's picture for the current version of its source (or returns it, if it's
/// already made). `gpu` is made on first use, for worlds the hub has to render.
pub fn make(root: &Path, game: Game, gpu: &mut Option<velay_render::Gpu>) -> Result<Picture> {
    let (src, key) = source(root);
    let (prefix, pic) = paths(root, key);
    if pic.sharp.is_file() && pic.soft.is_file() {
        return Ok(pic);
    }
    let img = match src {
        Source::File(file) => image::open(&file).with_context(|| format!("reading {}", file.display()))?.into_rgba8(),
        Source::Render => match render(root, game, gpu) {
            Ok(img) => img,
            Err(e) => {
                // No GPU, or a world that won't load: the icon, if there is one, is better than
                // nothing.
                let icon = icon(root).ok_or(e)?;
                image::open(&icon).with_context(|| format!("reading {}", icon.display()))?.into_rgba8()
            }
        },
    };
    save(&prefix, &pic, &img)?;
    Ok(pic)
}

/// Draws the saved world as `velay play` would open it: without its screen UI when there's a
/// scene under it, with it when the UI is the whole game.
fn render(root: &Path, game: Game, gpu: &mut Option<velay_render::Gpu>) -> Result<image::RgbaImage> {
    let project = Project::open(root)?;
    let mut saved = World::new();
    saved.insert_resource(velay_core::AssetRoot(root.to_path_buf()));
    (game.setup)(&mut saved);
    let saved = project.load(saved)?.world;
    // An empty world would be a picture of sky, which reads as broken: it keeps its initial
    // until there's something to show.
    anyhow::ensure!(saved.entity_count() > 0, "the world is empty");
    let mut world = crate::window::start_world(game, &saved, Some(root));
    if velay_ui::has_scene(&world) {
        velay_ui::strip_screen_ui(&mut world);
    }
    if gpu.is_none() {
        *gpu = Some(velay_render::Gpu::headless()?);
    }
    let gpu = gpu.as_ref().expect("made above");
    let mut renderer = velay_render::Renderer::new(gpu);
    renderer.capture(gpu, &world, &View::for_world(&world), PICTURE[0], PICTURE[1])
}

/// Writes both copies of `img` and clears the world's older versions.
fn save(prefix: &str, pic: &Picture, img: &image::RgbaImage) -> Result<()> {
    let d = dir();
    std::fs::create_dir_all(&d).with_context(|| format!("creating {}", d.display()))?;
    let img = image::DynamicImage::ImageRgba8(img.clone());
    let sharp = img.resize_to_fill(PICTURE[0], PICTURE[1], FilterType::Lanczos3);
    let small = img.resize_to_fill(SOFT[0], SOFT[1], FilterType::Triangle);
    let soft = image::imageops::blur(&small.to_rgba8(), SOFT_SIGMA);
    // Written beside the final name and moved into place, so the hub never reads half a file.
    for (to, data) in [(&pic.sharp, sharp.to_rgba8()), (&pic.soft, soft)] {
        let part = to.with_extension("part");
        data.save_with_format(&part, image::ImageFormat::Png).with_context(|| format!("writing {}", part.display()))?;
        std::fs::rename(&part, to)?;
    }
    if let Ok(read) = std::fs::read_dir(&d) {
        for old in read.flatten().map(|e| e.path()) {
            let name = old.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if name.starts_with(prefix) && old != pic.sharp && old != pic.soft {
                let _ = std::fs::remove_file(old);
            }
        }
    }
    Ok(())
}

/// Makes pictures on a worker thread. Ask for a world with [`Painter::want`]; finished pictures
/// arrive from [`Painter::done`].
pub struct Painter {
    jobs: Sender<PathBuf>,
    done: Receiver<(PathBuf, Picture)>,
    /// Worlds asked for, by root and source version: asked once each, even when making fails.
    asked: BTreeSet<(PathBuf, u64)>,
}

impl Painter {
    /// Starts the worker. It lives as long as the hub, rendering with `game`'s setup.
    pub fn new(game: Game) -> Painter {
        let (jobs, rx) = channel::<PathBuf>();
        let (tx, done) = channel();
        std::thread::spawn(move || {
            let mut gpu = None;
            for root in rx {
                match make(&root, game, &mut gpu) {
                    Ok(pic) => {
                        if tx.send((root, pic)).is_err() {
                            return;
                        }
                    }
                    Err(e) => log::debug!("no picture for {}: {e:#}", root.display()),
                }
            }
        });
        Painter { jobs, done, asked: BTreeSet::new() }
    }

    /// Asks for pictures of every listed world that has none for its current source.
    pub fn want(&mut self, entries: &[Entry]) {
        for e in entries.iter().filter(|e| e.picture.is_none()) {
            let (_, key) = source(&e.root);
            if self.asked.insert((e.root.clone(), key)) {
                let _ = self.jobs.send(e.root.clone());
            }
        }
    }

    /// Pictures finished since the last call: (root, picture).
    pub fn done(&self) -> Vec<(PathBuf, Picture)> {
        self.done.try_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_cover_cropped_to_the_tile_and_redone_when_its_source_changes() {
        let tmp = std::env::temp_dir().join(format!("velay_hub_pictures_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        TEST_DIR.with(|d| *d.borrow_mut() = Some(tmp.join("pictures")));
        let root = tmp.join("world");
        Project::create(&root, "Hero").unwrap();
        std::fs::create_dir_all(root.join(".velay")).unwrap();
        // A wide 16:9 picture: red on the left half, blue on the right.
        let wide = image::RgbaImage::from_fn(320, 180, |x, _| {
            if x < 160 { image::Rgba([255, 0, 0, 255]) } else { image::Rgba([0, 0, 255, 255]) }
        });
        wide.save(root.join(".velay/picture.png")).unwrap();

        assert_eq!(cached(&root), None, "nothing made yet");
        let pic = make(&root, Game::empty(), &mut None).unwrap();
        let sharp = image::open(&pic.sharp).unwrap();
        assert_eq!((sharp.width(), sharp.height()), (PICTURE[0], PICTURE[1]), "the tile's 4:5, not stretched");
        let soft = image::open(&pic.soft).unwrap();
        assert_eq!((soft.width(), soft.height()), (SOFT[0], SOFT[1]));
        assert_eq!(cached(&root), Some(pic.clone()));

        // The studio writes a new picture: the old one is no longer current, and goes.
        std::thread::sleep(std::time::Duration::from_millis(20));
        wide.save(root.join(".velay/picture.png")).unwrap();
        let later = SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options()
            .write(true)
            .open(root.join(".velay/picture.png"))
            .unwrap()
            .set_modified(later)
            .unwrap();
        assert_eq!(cached(&root), None, "a changed source isn't served stale");
        let again = make(&root, Game::empty(), &mut None).unwrap();
        assert_ne!(again, pic);
        assert!(!pic.sharp.exists() && !pic.soft.exists(), "the older version is cleared");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_game_made_of_screen_ui_keeps_it_in_its_picture() {
        use velay_core::{MeshRenderer, UiPanel};
        let mut cards = World::new();
        let e = cards.spawn();
        cards.insert(e, UiPanel::default());
        assert!(!velay_ui::has_scene(&cards), "a card game is all screen UI: its picture keeps the UI");
        let mut scene = cards.clone();
        let m = scene.spawn();
        scene.insert(m, MeshRenderer::default());
        assert!(velay_ui::has_scene(&scene), "with a scene under it, the game's words come off");
        // A scene the game hides (3D waiting behind its opening menu) is no scene yet.
        let mut menu = cards.clone();
        let hidden = menu.spawn();
        menu.insert(hidden, MeshRenderer { visible: false, ..Default::default() });
        let face = menu.spawn();
        menu.insert(face, velay_core::UiWorld { visible: false, ..Default::default() });
        assert!(!velay_ui::has_scene(&menu), "a menu over hidden 3D keeps its UI in the picture");
        // Background art the game tags `decor` (a fan of cards over the stage) is the picture.
        let art = scene.spawn();
        scene.insert(art, velay_core::UiImage::default());
        scene.insert(art, velay_core::Tags(vec!["decor".into()]));
        let under = scene.spawn();
        scene.insert(under, velay_core::UiImage::default());
        scene.insert(under, velay_core::Parent { entity: art });
        velay_ui::strip_screen_ui(&mut scene);
        assert!(!scene.has::<UiPanel>(e) && scene.has::<MeshRenderer>(m));
        assert!(scene.has::<velay_core::UiImage>(art) && scene.has::<velay_core::UiImage>(under), "decor stays");
    }
}
