//! Velay: an AI-first game engine.
//!
//! A game binary is one line: `fn main() { velay::run(my_game::GAME) }`. The binary then
//! understands every Velay command (`serve`, `mcp`, `view`, `play`, ...), so the game's own
//! systems run in the dev server, in play sessions agents drive, and in the shipped build.

pub mod agent_hook;
mod app;
mod hub;
pub mod look;
mod menu;
pub mod on_target;
#[cfg(not(target_os = "android"))]
pub use velay_pad as pad;
pub mod replay;
pub mod studio;
mod window;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use velay_server::{Client, Engine, Project};

pub use velay_core as core;
pub use velay_core::{Game, Schedule, World};
pub use velay_render as render;
pub use velay_sim as sim;

/// The stock game: no game code of its own, but every `velay_sim` component and system
/// (physics, character controller, cameras, behaviours, triggers, audio), so projects built
/// purely from world data still move. Games with Rust systems call `velay_sim::setup` and
/// `velay_sim::add_systems` from their own `Game`.
pub use velay_std::standard_game;

const HELP: &str = "\
velay — an AI-first game engine

USAGE: velay <command> [options]

COMMANDS
  hub [DIR...] [--capture F [--dark] [--hover]]
                              Browse your projects and open them (DIRs are remembered as places to
                              look); --capture renders the hub to a PNG instead of opening it
  app [--out PATH]            Make Velay.app, which opens the hub from Finder or the Dock (macOS;
                              default ~/Applications/Velay.app; run again after rebuilding velay)
  studio [--chat] [--credits] The person's side: the game full screen, a sphere for the AI, voice
                              or typing (build with --features voice for the on-device speech model;
                              otherwise macOS Dictation types into it), pointing, history (Tab). Runs your own
                              Claude Code as the agent (--credits: Velay's own agent on credits,
                              or ANTHROPIC_API_KEY). --capture F renders one frame instead
                              (for the hub too: --width W --height H in pixels, --scale S pixels
                              per point)
  tidy [--dry-run]            Remove old builds from the engine's and your projects' build folders
                              (the hub does it daily); keeps what hot reload links to
  agent-hook [working|idle]   Tell open studios an outside agent is working (Claude Code's hooks run
                              it with the event on stdin); --install adds those hooks to this
                              project's .claude/settings.local.json, never to your user settings
  agent-proxy [--port 8787]   The reference credits proxy for Velay's agent (ANTHROPIC_API_KEY,
                              VELAY_PROXY_TOKEN; meters turns on the local ledger)
  new <dir> [--name N]        Create a project
  serve                       Run the dev server for the project (agents and viewers connect to it)
  mcp [--in-process]          MCP server on stdio for AI agents (starts the dev server if needed)
  view [--session S|--branch B|--trunk]
                              Watch the game live as agents build it: by default it follows the
                              agent (the session or branch it works in); you can click and type in
                              a running session (the agent runs one with sim.run)
  play [--scenario NAME] [--host [PORT] [--players N] | --join ADDRESS] [--delay TICKS]
                              Play the game in a window; --scenario starts it in a named state
                              its setup code knows (a late level, the result screen). --host
                              waits for players (2 in all unless --players says more, on UDP port
                              7777) and plays with them; --join plays on another machine's match
  netplay [json]              Try the game with several players over a pretend bad network, without
                              a window, and print as JSON whether they stayed in step, which
                              component they first differed in, and what it costs. Params:
                              {players, ticks, delay, seed, network: {latency_ms, jitter_ms, loss,
                              twice}}, e.g. '{\"network\": {\"latency_ms\": 100, \"loss\": 10}}'
  replay <trace.json> [--out DIR] [--every 0.5] [--fps 30] [--width W] [--height H]
                              Play a recorded trace of mouse and keyboard events through a fresh
                              session, tick by tick (no window, no GPU speed needed), saving a frame
                              to DIR every --every seconds; the trace's `scenario` picks the start.
                              With no events and a short duration it is a build check: the code
                              compiles, the game starts and runs those ticks, or it fails
  capture [--out F] [--session S|--branch B] [--width W] [--height H]
                              Render the world to a PNG
  call <method> [json|@file] [--addr HOST:PORT]
                              Call an engine method (e.g. world.query '{}'); @file.json or @- reads
                              the params from a file or stdin; --addr calls another server, such as
                              a dev build running on a device (port 7878)
  status                      Show the server status
  doctor                      what this machine can build and run on, as JSON: toolchains,
                              attached devices and simulators, blockers, recorded proofs
  verify                      run every package's tests here and record what passed
  proofs [--plan]             recorded runs (item, target, level); --plan rewrites the status
                              table in plan.md from them and features.json (see VELAY_DOCS)
  web [--addr A] [--release] [--no-build]
                              Live web preview: exports the game for the web, then serves it with
                              the project's files read live, so the page reloads as agents build
                              (default 127.0.0.1:8080; on a phone, open the address in Safari or
                              the Claude app's preview)
  export <target> [--release] [--out DIR] [--smoke]
                              Package the game (macos, windows, linux, web, ios, ios-sim, android,
                              quest, visionos, visionos-sim, steam); `velay export --help` for more

OPTIONS
  --project DIR               Project folder (default: the folder containing velay.json above the cwd)
";

struct Args {
    cmd: String,
    positional: Vec<String>,
    flags: Vec<(String, Option<String>)>,
}

/// The project's own game code, or `stock` when it has none.
fn load_project_game_or(root: &Path, project: &Project, stock: Game) -> Result<Game> {
    Ok(velay_server::load_project_game(root, &project.game_crate_dir())?.unwrap_or(stock))
}

/// The match `velay play` was asked to host or join.
fn meet(args: &Args) -> Result<Option<window::Meet>> {
    if !args.has("host") && !args.has("join") {
        return Ok(None);
    }
    fn number<T: std::str::FromStr>(args: &Args, name: &str, usual: T) -> Result<T> {
        let Some(v) = args.flag(name) else { return Ok(usual) };
        v.parse().ok().with_context(|| format!("--{name} {v:?} is not a number it can be"))
    }
    let usual = velay_netplay::Rules::default();
    let rules = velay_netplay::Rules {
        seats: number(args, "players", usual.seats)?,
        delay: number(args, "delay", usual.delay)?.min(10),
        ..usual
    };
    let join = match args.has("join") {
        true => Some(args.flag("join").context("--join needs the host's address, such as 192.168.1.20")?.to_string()),
        false => None,
    };
    Ok(Some(window::Meet { join, port: number(args, "host", velay_netplay::PORT)?, rules }))
}

/// `--scale S`: the pixels per point a capture of Velay's own screens is drawn at (default 1; 2
/// is a Retina display, so `--width 2560 --scale 2` pictures a window 1280 points wide).
fn capture_scale(args: &Args) -> f32 {
    args.flag("scale").and_then(|s| s.parse::<f32>().ok()).filter(|s| s.is_finite()).unwrap_or(1.0).clamp(0.5, 4.0)
}

impl Args {
    fn parse() -> Args {
        // Finder used to pass a `-psn_…` process serial number to apps; it means nothing here.
        let mut it = std::env::args().skip(1).filter(|a| !a.starts_with("-psn_")).peekable();
        // Opened as Velay.app (from Finder or the Dock), there's no command: open the hub.
        let cmd = it.next().unwrap_or_else(|| if app::launched_as_app() { "hub".into() } else { "help".into() });
        let mut positional = Vec::new();
        let mut flags = Vec::new();
        while let Some(a) = it.next() {
            if let Some(name) = a.strip_prefix("--") {
                let value = match it.peek() {
                    Some(v) if !v.starts_with("--") && !is_switch(name) => it.next(),
                    _ => None,
                };
                flags.push((name.to_string(), value));
            } else {
                positional.push(a);
            }
        }
        Args { cmd, positional, flags }
    }

    fn flag(&self, name: &str) -> Option<&str> {
        self.flags.iter().find(|(n, _)| n == name).and_then(|(_, v)| v.as_deref())
    }

    fn has(&self, name: &str) -> bool {
        self.flags.iter().any(|(n, _)| n == name)
    }

    fn project_root(&self) -> Result<PathBuf> {
        if let Some(p) = self.flag("project").map(String::from).or_else(|| std::env::var("VELAY_PROJECT").ok()) {
            return Ok(PathBuf::from(p));
        }
        let cwd = std::env::current_dir()?;
        Project::find(&cwd).with_context(|| {
            format!("no Velay project here ({}); create one with `velay new <dir>` or pass --project", cwd.display())
        })
    }

    fn target(&self) -> String {
        match (self.flag("session"), self.flag("branch")) {
            (Some(s), _) => format!("session:{s}"),
            (None, Some(b)) => format!("branch:{b}"),
            _ => "trunk".into(),
        }
    }

    fn target_params(&self) -> Value {
        let mut p = json!({});
        if let Some(s) = self.flag("session") {
            p["session"] = json!(s);
        }
        if let Some(b) = self.flag("branch") {
            p["branch"] = json!(b);
        }
        p
    }
}

fn is_switch(name: &str) -> bool {
    matches!(
        name,
        "in-process" | "help" | "release" | "generate-only" | "lib-only" | "smoke" | "dark" | "hover" | "no-build"
    )
}

/// Runs the Velay command line for `game`. Call this from your game's `main`.
/// The build folders Velay makes: the engine's own (a development build), and each known
/// project's `target`.
fn build_folders() -> (Vec<PathBuf>, Vec<PathBuf>) {
    let projects = hub::HubConfig::load().recent;
    let mut targets: Vec<PathBuf> = velay_server::engine_target_dir().into_iter().collect();
    for p in &projects {
        let t = p.join("target");
        if t.is_dir() && !targets.contains(&t) {
            targets.push(t);
        }
    }
    (targets, projects)
}

/// Removes the builds no build can use again (`velay_server::tidy`).
fn tidy(dry: bool) -> velay_server::tidy::Report {
    let (targets, projects) = build_folders();
    let protect = velay_server::tidy::hot_links(&projects);
    let mut r = velay_server::tidy::Report::default();
    for t in targets {
        r += velay_server::tidy::tidy_target(&t, &protect, dry);
    }
    r
}

/// Tidies the build folders in the background, at most once a day, so building games doesn't
/// slowly fill the disk. Every command that stays open calls it (the hub, the studio, the
/// server, a play or view window), so it runs however Velay is used. The day is only marked
/// done once a tidy has finished: a command that closes sooner leaves it to the next.
fn tidy_daily() {
    let stamp = velay_platform::velay_home().join("tidied");
    let due = std::fs::metadata(&stamp)
        .and_then(|m| m.modified())
        .map(|t| t.elapsed().unwrap_or_default() > std::time::Duration::from_secs(24 * 3600))
        .unwrap_or(true);
    if !due {
        return;
    }
    std::thread::spawn(move || {
        let r = tidy(false);
        let _ = std::fs::create_dir_all(velay_platform::velay_home());
        let _ = std::fs::write(&stamp, "");
        if r.files > 0 {
            log::info!("tidied the build folders: {} files, {:.1} GB", r.files, r.bytes as f64 / 1e9);
        }
    });
}

pub fn run(game: Game) {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    if let Err(e) = run_cli(game, Args::parse()) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run_cli(game: Game, args: Args) -> Result<()> {
    // The commands that stay open keep the build folders tidy while they run.
    if matches!(args.cmd.as_str(), "studio" | "serve" | "mcp" | "view" | "play" | "web") && !args.has("capture") {
        tidy_daily();
    }
    match args.cmd.as_str() {
        "new" => {
            let dir = args.positional.first().context("usage: velay new <dir>")?;
            let root = PathBuf::from(dir);
            if root.join("velay.json").exists() {
                bail!("{} is already a Velay project", root.display());
            }
            let name = args.flag("name").map(String::from).unwrap_or_else(|| {
                root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "game".into())
            });
            Project::create(&root, &name)?;
            write_mcp_config(&root)?;
            hub::remember(&root);
            println!("Created {} — open it with Claude Code and use the velay MCP tools.", root.display());
            Ok(())
        }
        "serve" => {
            let project = Project::open(&args.project_root()?)?;
            let engine = Engine::new(game, Some(project))?;
            velay_server::serve(engine, args.flag("addr").unwrap_or("127.0.0.1:0"))
        }
        "mcp" => {
            let root = args.project_root()?;
            if args.has("in-process") {
                let mut engine = Engine::new(game, Some(Project::open(&root)?))?;
                velay_mcp::run_stdio(&mut engine)
            } else {
                let mut client = Client::for_project(&root, true)?;
                velay_mcp::run_stdio(&mut client)
            }
        }
        "app" => {
            let app = app::build(args.flag("out").map(Path::new))?;
            println!("Made {}: open it from Finder or Spotlight, or drag it to the Dock.", app.display());
            // A copy opened before this rebuild keeps running the old app: closing its window
            // doesn't quit it, so say so instead of leaving the person looking at the old one.
            let running = std::process::Command::new("pgrep")
                .arg("-f")
                .arg(app.join("Contents/MacOS"))
                .output()
                .is_ok_and(|o| o.status.success() && !o.stdout.is_empty());
            if running {
                println!("Velay is open and still running the old version: quit it (Cmd+Q) and open it again.");
            }
            Ok(())
        }
        "hub" => {
            let folders: Vec<PathBuf> = args.positional.iter().map(PathBuf::from).collect();
            let capture = args.flag("capture").map(|out| hub::Capture {
                out: Path::new(out),
                width: args.flag("width").and_then(|w| w.parse::<u32>().ok()).unwrap_or(1280),
                height: args.flag("height").and_then(|h| h.parse::<u32>().ok()).unwrap_or(720),
                scale: capture_scale(&args),
                dark: args.has("dark"),
                hover: args.has("hover"),
                scroll: args.flag("scroll").and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0),
                removed: args.has("removed"),
            });
            if capture.is_none() {
                tidy_daily();
            }
            hub::run(game, &folders, capture)
        }
        "tidy" => {
            let dry = args.has("dry-run");
            let did = if dry { "would remove" } else { "removed" };
            // Folder by folder, so it shows where the space was.
            let (targets, projects) = build_folders();
            let protect = velay_server::tidy::hot_links(&projects);
            let mut all = velay_server::tidy::Report::default();
            for t in &targets {
                let r = velay_server::tidy::tidy_target(t, &protect, dry);
                println!("{}: {did} {} files, {:.1} GB", t.display(), r.files, r.bytes as f64 / 1e9);
                all += r;
            }
            println!("{did} {} files, {:.1} GB in all", all.files, all.bytes as f64 / 1e9);
            Ok(())
        }
        "view" => {
            let root = args.project_root()?;
            hub::remember(&root);
            let client = Client::for_project(&root, true)?;
            // With no --session or --branch, the view follows the agent (its `focus`).
            let target = if args.flag("session").is_none() && args.flag("branch").is_none() && !args.has("trunk") {
                "focus".to_string()
            } else {
                args.target()
            };
            // Watching play, the person can play too: their input goes to the session.
            let input = (target == "focus" || target.starts_with("session:"))
                .then(|| Client::for_project(&root, false).ok())
                .flatten();
            let updates = Arc::new(Mutex::new(Vec::new()));
            let feed = updates.clone();
            let mut stream = client.subscribe(&target)?;
            std::thread::spawn(move || {
                for u in &mut stream {
                    if let Ok(mut q) = feed.lock() {
                        // A snapshot replaces everything queued before it.
                        if u.is_snapshot() {
                            q.clear();
                        }
                        q.push(u);
                    }
                }
            });
            let mut world = World::new();
            world.insert_resource(velay_core::AssetRoot(root.clone()));
            (game.setup)(&mut world);
            let title = format!("Velay — {}", project_name(&root));
            window::run(game, title, Some(root), world, window::Mode::Watch { updates, target, input })
        }
        "agent-proxy" => {
            // The reference credits proxy: Velay's API key stays here; turns are metered on the
            // local ledger. For development of the cloud service.
            let key =
                std::env::var("ANTHROPIC_API_KEY").context("agent-proxy forwards with Velay's ANTHROPIC_API_KEY")?;
            let token =
                std::env::var("VELAY_PROXY_TOKEN").context("set VELAY_PROXY_TOKEN: the bearer token clients send")?;
            let port = args.flag("port").unwrap_or("8787");
            let listener = std::net::TcpListener::bind(format!("127.0.0.1:{port}"))?;
            eprintln!(
                "velay agent proxy on http://{} (ledger in {})",
                listener.local_addr()?,
                velay_platform::velay_home().display()
            );
            let meter: Arc<dyn velay_platform::Meter> =
                Arc::new(velay_platform::Ledger::open(&velay_platform::velay_home()));
            studio::credits::serve_proxy(
                listener,
                token,
                meter,
                Arc::new(studio::credits::Anthropic::new(key)),
                velay_platform::agent::AgentPrices::default(),
            );
            Ok(())
        }
        "studio" => {
            let root = args.project_root()?;
            hub::remember(&root);
            let mode = if args.has("chat") { studio::overlay::Mode::Chat } else { studio::overlay::Mode::Voice };
            if args.has("credits") {
                // SAFETY: set before any thread reads the environment (the studio starts below).
                unsafe { std::env::set_var("VELAY_AGENT", "velay") };
            }
            let capture = args.flag("capture").map(|out| studio::Capture {
                out: PathBuf::from(out),
                width: args.flag("width").and_then(|w| w.parse::<u32>().ok()).unwrap_or(1280),
                height: args.flag("height").and_then(|h| h.parse::<u32>().ok()).unwrap_or(720),
                scale: capture_scale(&args),
                sphere: args
                    .flag("sphere")
                    .and_then(|s| serde_json::from_value(serde_json::json!(s)).ok())
                    .unwrap_or_default(),
                mode,
                history: args.has("history"),
                scroll: args.flag("scroll").and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0),
                pointer: args
                    .flag("pointer")
                    .and_then(|p| p.split_once(','))
                    .and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?))),
                say: args.flag("say").map(String::from),
                typed: args.flag("typed").map(String::from),
                ask: args.flag("ask").map(String::from),
                setup: args.has("setup"),
                voice: args.has("voice"),
                speak: args.has("speak"),
                fold: args.flag("fold").and_then(|f| f.parse::<f32>().ok()),
                mind: args.has("mind"),
                selected: args.has("selected"),
                pictures: args.flag("pictures").map(|p| p.split(',').map(PathBuf::from).collect()).unwrap_or_default(),
                code: args.flag("code").map(String::from),
            });
            studio::run(&root, game, capture)
        }
        "play" => {
            let root = args.project_root()?;
            hub::remember(&root);
            // Only the windowed player opens an audio device; headless sessions stay silent.
            velay_sim::enable_audio_output(Some(root.clone()));
            let project = Project::open(&root)?;
            // The project's own game code, as it is on disk now, never the game this binary was
            // built with (the engine's stock game, or an old copy of this one).
            let game = load_project_game_or(&root, &project, game)?;
            let mut saved = World::new();
            saved.insert_resource(velay_core::AssetRoot(root.clone()));
            (game.setup)(&mut saved);
            let mut saved = project.load(saved)?.world;
            if let Some(s) = args.flag("scenario").filter(|s| !s.is_empty()) {
                saved.insert_resource(velay_core::Scenario(s.to_string()));
            }
            let world = window::start_world(game, &saved, Some(&root));
            let meet = meet(&args)?;
            let mode = window::Mode::Play { schedule: (game.schedule)(), initial: Box::new(saved), meet };
            window::run(game, project.config.name.clone(), Some(root), world, mode)
        }
        "netplay" => {
            let trial = match args.positional.first() {
                Some(text) => serde_json::from_str(text).context("the params aren't right")?,
                None => velay_netplay::trial::Trial::default(),
            };
            let root = args.project_root()?;
            let project = Project::open(&root)?;
            let game = load_project_game_or(&root, &project, game)?;
            let mut saved = World::new();
            saved.insert_resource(velay_core::AssetRoot(root.clone()));
            (game.setup)(&mut saved);
            let saved = project.load(saved)?.world;
            let world = window::start_world(game, &saved, Some(&root));
            let press = velay_netplay::trial::wander(trial.seed);
            let report = velay_netplay::trial::run(game, &world, &trial, press).map_err(anyhow::Error::msg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.in_sync || report.stopped.is_some() {
                bail!("the players didn't stay in step");
            }
            Ok(())
        }
        "replay" => {
            let path = args.positional.first().context("usage: velay replay <trace.json> [--out DIR]")?;
            let text = std::fs::read_to_string(path).with_context(|| format!("can't read the trace {path}"))?;
            let trace: replay::Trace = serde_json::from_str(&text).with_context(|| format!("{path} is not a trace"))?;
            let root = args.project_root()?;
            let num = |name: &str, default: f32| args.flag(name).and_then(|v| v.parse::<f32>().ok()).unwrap_or(default);
            let (width, height) = (num("width", 1280.0).max(16.0) as u32, num("height", 720.0).max(16.0) as u32);
            let hz = Project::open(&root)?.config.tick_hz;
            let inputs = replay::inputs(&trace, num("fps", 30.0), hz, [width as f32, height as f32])?;
            // A frame is saved at the start and then every `--every` seconds of game time.
            let every = ((num("every", 0.5) * hz).round() as usize).max(1);
            let out = PathBuf::from(args.flag("out").unwrap_or("replay"));
            std::fs::create_dir_all(&out).with_context(|| format!("can't make {}", out.display()))?;
            let session = args.flag("session").unwrap_or("replay");
            let mut client = Client::for_project(&root, true)?;
            // The project's own game code, as it is on disk now: built and swapped in first, so
            // a replay never shows an older build (or the engine's stock game) by mistake.
            if Project::open(&root)?.game_crate_dir().join("Cargo.toml").exists() {
                let r = client.call("code.reload", json!({}))?;
                if r["ok"] != true {
                    let first =
                        r["errors"][0]["rendered"].as_str().or(r["errors"][0]["message"].as_str()).unwrap_or("");
                    bail!("the game's code doesn't build ({} errors)\n{first}", r["error_count"]);
                }
            }
            let mut reset = json!({"session": session});
            if let Some(s) = &trace.scenario {
                reset["scenario"] = json!(s);
            }
            client.call("sim.reset", reset)?;
            let mut frames = 0;
            let mut save = |client: &mut Client| -> Result<()> {
                let r = client.call("view.capture", json!({"session": session, "width": width, "height": height}))?;
                let b64 = r["images"][0]["png_base64"].as_str().context("no image returned")?;
                use base64::Engine as _;
                let png = base64::engine::general_purpose::STANDARD.decode(b64)?;
                std::fs::write(out.join(format!("frame_{frames:04}.png")), png)?;
                frames += 1;
                Ok(())
            };
            save(&mut client)?;
            for (i, input) in inputs.iter().enumerate() {
                client
                    .call("sim.step", json!({"session": session, "ticks": 1, "input": input}))
                    .with_context(|| format!("the game failed on tick {}", i + 1))?;
                if (i + 1) % every == 0 {
                    save(&mut client)?;
                }
            }
            let seconds = inputs.len() as f32 / hz;
            println!(
                "{}",
                json!({"ticks": inputs.len(), "seconds": seconds, "frames": frames, "frame_seconds": every as f32 / hz, "out": out})
            );
            Ok(())
        }
        "capture" => {
            let root = args.project_root()?;
            let mut client = Client::for_project(&root, true)?;
            let mut p = args.target_params();
            p["width"] = json!(args.flag("width").and_then(|w| w.parse::<u32>().ok()).unwrap_or(1280));
            p["height"] = json!(args.flag("height").and_then(|h| h.parse::<u32>().ok()).unwrap_or(720));
            let r = client.call("view.capture", p)?;
            let b64 = r["images"][0]["png_base64"].as_str().context("no image returned")?;
            use base64::Engine as _;
            let png = base64::engine::general_purpose::STANDARD.decode(b64)?;
            let out = args.flag("out").unwrap_or("capture.png");
            std::fs::write(out, png)?;
            println!("wrote {out} ({} ms)", r["images"][0]["render_ms"].as_f64().unwrap_or(0.0).round());
            Ok(())
        }
        "call" => {
            let method = args.positional.first().context("usage: velay call <method> [json]")?;
            let params: Value = match args.positional.get(1) {
                // `@file.json` (or `@-` for stdin) reads the params from a file: nested JSON is
                // fragile to quote on a command line, and some sandboxes refuse it.
                Some(s) if s.starts_with('@') => {
                    let text = match &s[1..] {
                        "-" => std::io::read_to_string(std::io::stdin())?,
                        path => std::fs::read_to_string(path).with_context(|| format!("reading params from {path}"))?,
                    };
                    serde_json::from_str(&text).with_context(|| format!("params in {} must be JSON", &s[1..]))?
                }
                Some(s) => serde_json::from_str(s).context("params must be JSON (or @file.json to read a file)")?,
                None => json!({}),
            };
            // `--addr host:port` calls a server that isn't this project's own: a dev build of
            // the game running on a device (`velay export --dev`, port 7878).
            let mut client = match args.flag("addr") {
                Some(addr) => Client::connect(addr)?,
                None => Client::for_project(&args.project_root()?, true)?,
            };
            let r = client.call(method, params)?;
            println!("{}", serde_json::to_string_pretty(&r)?);
            Ok(())
        }
        "status" => {
            let mut client = Client::for_project(&args.project_root()?, false)?;
            println!("{}", serde_json::to_string_pretty(&client.call("engine.status", json!({}))?)?);
            Ok(())
        }
        "export" => export(&args),
        "web" => web(&args),
        "verify" => {
            let r = velay_export::proof::verify_host()?;
            println!("{}", serde_json::to_string_pretty(&r)?);
            if r["failed"] != 0 {
                bail!("{} tests failed", r["failed"]);
            }
            Ok(())
        }
        "proofs" => {
            if args.has("plan") {
                print!("{}", velay_export::proof::write_plan()?);
            } else {
                print!("{}", velay_export::proof::table());
            }
            Ok(())
        }
        "doctor" => {
            println!("{}", serde_json::to_string_pretty(&velay_export::doctor::report())?);
            Ok(())
        }
        "agent-hook" => {
            if args.has("install") {
                // The hooks belong to a project: in the user's settings they would run in every repository.
                let path = agent_hook::install(&std::env::current_exe()?, &args.project_root()?)?;
                println!(
                    "Claude Code's hooks in this project now tell open studios when it's working ({})",
                    path.display()
                );
                if let Some(user) = agent_hook::in_user_settings() {
                    println!(
                        "{} still runs `velay agent-hook` in every repository: remove those entries.",
                        user.display()
                    );
                }
                return Ok(());
            }
            // A hook never fails the agent it runs in.
            let _ = agent_hook::run(args.positional.first().map(String::as_str));
            Ok(())
        }
        "help" | "--help" | "-h" => {
            print!("{HELP}");
            Ok(())
        }
        other => bail!("unknown command {other:?}\n\n{HELP}"),
    }
}

/// `velay export <target>`: packaging lives in `velay_export`; this only maps flags.
fn export(args: &Args) -> Result<()> {
    let Some(target) = args.positional.first().filter(|_| !args.has("help")) else {
        print!("{}", velay_export::HELP);
        return Ok(());
    };
    let opts = velay_export::ExportOptions {
        release: args.has("release"),
        out: args.flag("out").map(PathBuf::from),
        generate_only: args.has("generate-only"),
        lib_only: args.has("lib-only"),
        simulator: args.has("simulator"),
        simulator_only: args.has("simulator-only"),
        xcode_in: args.flag("xcode-in").map(PathBuf::from),
        catalyst: args.has("catalyst"),
        smoke: args.has("smoke"),
        jobs: args.flag("jobs").and_then(|j| j.parse().ok()),
        dev: args.has("dev"),
        app_id: args.flag("app-id").map(String::from),
        display_name: args.flag("name").map(String::from),
        version: args.flag("version").map(String::from),
        build: match args.flag("build") {
            Some(b) => Some(b.parse().map_err(|_| anyhow::anyhow!("--build wants a whole number, not {b:?}"))?),
            None => None,
        },
        on_running: Some(on_target::suite),
    };
    let r = velay_export::export(&args.project_root()?, velay_export::Target::parse(target)?, opts)?;
    println!("exported {} → {}", r.target, r.artifact.display());
    for n in r.notes {
        println!("  - {n}");
    }
    Ok(())
}

/// `velay web`: a web export served with the project read live (`velay_export::live`).
fn web(args: &Args) -> Result<()> {
    let root = std::fs::canonicalize(args.project_root()?)?;
    let dist = match args.flag("out") {
        Some(o) => PathBuf::from(o).join("web"),
        None => root.join("dist/web"),
    };
    if args.has("no-build") {
        if !dist.join("index.html").exists() {
            bail!("no web build in {}; run `velay web` without --no-build first", dist.display());
        }
    } else {
        let opts = velay_export::ExportOptions {
            release: args.has("release"),
            out: args.flag("out").map(PathBuf::from),
            generate_only: false,
            lib_only: false,
            smoke: false,
            jobs: args.flag("jobs").and_then(|j| j.parse().ok()),
            dev: false,
            on_running: None,
            ..Default::default()
        };
        velay_export::export(&root, velay_export::Target::Web, opts)?;
    }
    let addr = args.flag("addr").unwrap_or("127.0.0.1:8080");
    let listener = std::net::TcpListener::bind(addr)
        .with_context(|| format!("can't listen on {addr}; pass --addr with a free port (e.g. 127.0.0.1:8081)"))?;
    let port = listener.local_addr()?.port();
    println!("live web preview of {} on http://localhost:{port}", project_name(&root));
    println!("  - it reloads when the world, the assets or the build change; Ctrl+C stops it");
    println!("  - changes to the game's Rust code need `velay web` again (it rebuilds the wasm)");
    velay_export::live::Live { dist, project: root }.serve(listener)
}

fn project_name(root: &Path) -> String {
    Project::open(root).map(|p| p.config.name).unwrap_or_else(|_| "game".into())
}

/// Writes `.mcp.json` so Claude Code in the project folder finds the velay tools.
fn write_mcp_config(root: &Path) -> Result<()> {
    let exe = std::env::current_exe()?;
    let cfg = json!({"mcpServers": {"velay": {"command": exe, "args": ["mcp"]}}});
    std::fs::write(root.join(".mcp.json"), serde_json::to_string_pretty(&cfg)?)?;
    Ok(())
}
