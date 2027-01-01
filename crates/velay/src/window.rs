//! The windowed runtime, in two modes:
//! - **watch**: mirrors a world from the dev server (trunk, branch or play session) live, so a
//!   person can watch agents work;
//! - **play**: runs the game itself, with keyboard input, from the project's saved world. This is
//!   the runtime that exported games ship.
//!
//! The window is also the game's host: each tick's input carries what it knows about itself
//! ([`host_state`]: full screen, the local time zone), and after each tick it answers what the
//! game asked of it (`velay_core::HostRequest`: open a page, go full screen, buzz the pad).
//! The studio's Play does the same through these functions.
//!
//! A trackpad is told from a wheel by how it scrolls ([`wheel`]): by the pixel is two fingers
//! (a pointer's `pan`), by the line is a wheel's notches (its `scroll`). A pinch is its own
//! gesture (`pinch`).

use anyhow::Result;
use glam::{Quat, Vec3};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use velay_core::{Game, HostRequest, Input, Schedule, Time, World};
use velay_render::{Gpu, Renderer, View, wgpu};
use velay_server::Update;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// What the window does with its world.
pub enum Mode {
    /// Mirror a world from the server: updates (a snapshot, then deltas) queued by the network
    /// thread are applied in order each frame.
    Watch {
        updates: Arc<Mutex<Vec<Update>>>,
        target: String,
        /// Watching a running session (or the agent's focus): the person's clicks and keys go
        /// to it through `sim.input`, so they can play while the agent builds.
        input: Option<velay_server::Client>,
    },
    /// Run the game from a saved world.
    /// `meet` hosts or joins a match as soon as the game runs (`velay play --host`, `--join`).
    Play { schedule: Schedule, initial: Box<World>, meet: Option<Meet> },
}

/// The most simulation steps one frame runs to catch up; past this the game slows down instead
/// of spiralling.
const MAX_CATCH_UP_STEPS: u32 = 8;
/// How often a window nobody can see wakes up. Short enough that the simulation keeps real time
/// within [`MAX_CATCH_UP_STEPS`], long enough not to burn a core on frames that draw nothing.
const HIDDEN_FRAME: Duration = Duration::from_millis(50);

/// Set by the hub on a game it opens: the hub window's frame as `x,y,w,h` in physical pixels,
/// so the game's window opens in its place.
pub(crate) const HUB_FRAME: &str = "VELAY_HUB_FRAME";
/// Set by the hub on a game it opens: a file the game creates once its first frame is on screen.
/// That is the hub's cue to hide, so there is one window and never a blank wait in between.
pub(crate) const HUB_READY: &str = "VELAY_HUB_READY";

/// Set by the hub on a game it opens: a file the game creates to bring the hub back, so the
/// person can open another project alongside this one (⌘⇧N, Ctrl+Shift+N elsewhere).
pub(crate) const HUB_SHOW: &str = "VELAY_HUB_SHOW";

/// Whether `mods` + `key` is the "show the hub" shortcut: ⌘⇧N on macOS, Ctrl+Shift+N elsewhere,
/// as New Window is in editors.
pub(crate) fn is_hub_shortcut(mods: winit::keyboard::ModifiersState, key: PhysicalKey) -> bool {
    let command = if cfg!(target_os = "macos") { mods.super_key() } else { mods.control_key() };
    command && mods.shift_key() && key == PhysicalKey::Code(KeyCode::KeyN)
}

/// Brings back the hub this window was opened from. Does nothing when it wasn't (a game run
/// from a terminal, an exported game).
pub(crate) fn show_hub() {
    if let Some(path) = std::env::var_os(HUB_SHOW)
        && let Err(e) = std::fs::write(&path, b"")
    {
        log::warn!("could not bring back the hub: {e}");
    }
}

/// Parses a [`HUB_FRAME`] value: `x,y,w,h`.
pub(crate) fn parse_frame(s: &str) -> Option<(i32, i32, u32, u32)> {
    let mut it = s.split(',').map(str::trim);
    let frame =
        (it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?);
    (it.next().is_none() && frame.2 > 0 && frame.3 > 0).then_some(frame)
}

/// What the game in `world` asked of its host on the last `ticks` ticks it ran, in order.
pub(crate) fn host_requests(world: &World, ticks: u32) -> Vec<HostRequest> {
    let Some(events) = world.resource::<velay_sim::Events>() else { return Vec::new() };
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
    let mut out: Vec<HostRequest> = events
        .events
        .iter()
        .rev()
        .take_while(|e| e.tick + ticks as u64 > tick)
        .filter(|e| e.tick <= tick)
        .filter_map(|e| HostRequest::from_event(&e.kind, &e.data))
        .collect();
    out.reverse();
    out
}

/// Does what the game asked, as far as this host can. `window` is the one the game is shown in.
pub(crate) fn answer(request: HostRequest, window: Option<&Window>) {
    match request {
        HostRequest::OpenUrl(url) => open_url(&url),
        HostRequest::Fullscreen(on) => {
            if let Some(w) = window {
                set_fullscreen(w, on);
            }
        }
        HostRequest::Rumble { strength, seconds, .. } => {
            #[cfg(not(target_os = "android"))]
            crate::pad::rumble(strength, seconds);
            #[cfg(target_os = "android")]
            let _ = (strength, seconds);
        }
        // The play window runs the game being made; it stays open.
        HostRequest::Quit => log::info!("the game asked to quit"),
    }
}

/// Fills the screen with `window` (on its own monitor, without changing the display's mode), or
/// makes it a window again.
pub(crate) fn set_fullscreen(window: &Window, on: bool) {
    if window.fullscreen().is_some() != on {
        window.set_fullscreen(on.then_some(winit::window::Fullscreen::Borderless(None)));
    }
}

/// What this host tells the game with each tick's input.
pub(crate) fn host_state(window: Option<&Window>) -> velay_core::HostState {
    velay_core::HostState {
        text_percent: 0,
        fullscreen: window.is_some_and(|w| w.fullscreen().is_some()),
        utc_offset_minutes: utc_offset_minutes(),
        unix_seconds: chrono::Utc::now().timestamp(),
        // A desktop window has nothing of the device in the way.
        safe_area: [0; 4],
        screen_points: [0; 2],
        fold: [0; 4],
        reduce_motion: false,
        screen_reader: false,
        // The play window doesn't report its frame pace: a game being built is judged on the
        // device it ships to.
        frame_ms: 0,
        frames_late: 0,
        backgrounded: false,
        unfocused: false,
        // The play window runs the game being made.
        development: true,
        max_fps: window
            .and_then(|w| w.current_monitor()?.refresh_rate_millihertz())
            .map_or(0, |mhz| (mhz as f32 / 1000.0).round() as u16),
        language: velay_platform::device_language(),
    }
}

/// Minutes the system's clock is ahead of UTC now. Asked of the system at most once a minute,
/// so a daylight-saving change during a long session still arrives.
pub(crate) fn utc_offset_minutes() -> i32 {
    static LAST: Mutex<Option<(Instant, i32)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    match *last {
        Some((at, minutes)) if at.elapsed() < Duration::from_secs(60) => minutes,
        _ => {
            let minutes = chrono::Local::now().offset().local_minus_utc() / 60;
            *last = Some((Instant::now(), minutes));
            minutes
        }
    }
}

/// Opens `url` in the player's browser. Anything but a web address is ignored and logged.
pub(crate) fn open_url(url: &str) {
    if !velay_core::is_web_url(url) {
        log::warn!("open_url ignored: {url:?} is not an http or https address");
        return;
    }
    // The address is one argument to the system's opener, never a shell's command line.
    #[cfg(target_os = "macos")]
    let opener = Some(("open", vec![url]));
    #[cfg(target_os = "windows")]
    let opener = Some(("rundll32", vec!["url.dll,FileProtocolHandler", url]));
    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
    let opener = Some(("xdg-open", vec![url]));
    #[cfg(not(any(unix, target_os = "windows")))]
    let opener: Option<(&str, Vec<&str>)> = None;
    #[cfg(target_os = "android")]
    let opener: Option<(&str, Vec<&str>)> = None;
    let Some((program, args)) = opener else {
        log::warn!("open_url: this platform has no browser to open {url:?} in");
        return;
    };
    use std::process::{Command, Stdio};
    match Command::new(program).args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
        // Waited for off the window's thread, so the opener never lingers as a zombie.
        Ok(mut child) => drop(std::thread::spawn(move || child.wait())),
        Err(e) => log::warn!("open_url: couldn't run {program}: {e}"),
    }
}

/// A scroll event as the game's pointer takes it: the delta in pixels with `Pointer::scroll`'s
/// sign (+y scrolls content up), and whether it came by the pixel (two fingers on a trackpad:
/// `Pointer::pan`) rather than by the line (a wheel's notches, 40 pixels each:
/// `Pointer::scroll`).
pub(crate) fn wheel(delta: MouseScrollDelta) -> ([f32; 2], bool) {
    match delta {
        MouseScrollDelta::LineDelta(x, y) => ([-x * 40.0, -y * 40.0], false),
        MouseScrollDelta::PixelDelta(p) => ([-p.x as f32, -p.y as f32], true),
    }
}

/// What became of a frame handed to [`Gfx::draw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Drawn {
    /// It reached the screen.
    Presented,
    /// The surface had to be reconfigured; the next frame can draw straight away.
    Retry,
    /// There is nothing to draw on (the window is covered or minimized). wgpu answers this at
    /// once instead of waiting for the display, so nothing but [`FramePacer`] slows the loop.
    Hidden,
}

/// Paces a window's redraws and counts the frames that really reached the screen. It takes the
/// time as an argument so all of this is testable without a window.
pub(crate) struct FramePacer {
    frames: u32,
    since: Instant,
    resume_at: Option<Instant>,
}

impl FramePacer {
    pub fn new(now: Instant) -> FramePacer {
        FramePacer { frames: 0, since: now, resume_at: None }
    }

    /// Records the outcome of a frame.
    pub fn drawn(&mut self, drawn: Drawn, now: Instant) {
        self.resume_at = (drawn == Drawn::Hidden).then_some(now + HIDDEN_FRAME);
        if drawn == Drawn::Presented {
            self.frames += 1;
        }
    }

    /// Every half second, the frames per second that reached the screen since the last report.
    pub fn fps(&mut self, now: Instant) -> Option<f32> {
        let secs = now.duration_since(self.since).as_secs_f32();
        if secs < 0.5 {
            return None;
        }
        let fps = self.frames as f32 / secs;
        self.frames = 0;
        self.since = now;
        Some(fps)
    }

    /// When the next frame is due, or `None` if it should draw now.
    fn wait_until(&self, now: Instant) -> Option<Instant> {
        self.resume_at.filter(|t| *t > now)
    }

    /// Asks for the next frame, now or when it is due. Call from `about_to_wait`.
    pub fn schedule(&self, el: &ActiveEventLoop, window: &Window) {
        match self.wait_until(Instant::now()) {
            Some(t) => el.set_control_flow(ControlFlow::WaitUntil(t)),
            None => {
                el.set_control_flow(ControlFlow::Wait);
                window.request_redraw();
            }
        }
    }
}

/// A window with a GPU surface and a renderer: what every Velay window (player, viewer, hub)
/// draws through.
pub(crate) struct Gfx {
    pub window: Arc<Window>,
    pub gpu: Gpu,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pub renderer: Renderer,
    /// The hub's [`HUB_READY`] file, until the first frame creates it.
    hub_ready: Option<std::path::PathBuf>,
}

impl Gfx {
    /// Opens a 1280×720 window titled `title` (or, opened from the hub, one in the hub's place)
    /// and sets up the GPU for it.
    pub fn new(el: &ActiveEventLoop, title: &str, asset_root: Option<&std::path::Path>) -> Result<Gfx> {
        let mut attrs =
            Window::default_attributes().with_title(title).with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        let hub_frame = std::env::var(HUB_FRAME).ok().as_deref().and_then(parse_frame);
        if let Some((_, _, w, h)) = hub_frame {
            // Opened hidden and placed before it shows: a creation-time position means the
            // content's corner on macOS but the frame's elsewhere, while `set_outer_position`
            // means the frame everywhere.
            attrs = attrs.with_inner_size(winit::dpi::PhysicalSize::new(w, h)).with_visible(false);
        }
        let hub_ready = std::env::var_os(HUB_READY).map(std::path::PathBuf::from);
        let window = Arc::new(el.create_window(attrs)?);
        if let Some((x, y, _, _)) = hub_frame {
            window.set_outer_position(winit::dpi::PhysicalPosition::new(x, y));
            log::debug!("opened in the hub's place: asked {x},{y}, at {:?}", window.outer_position());
            window.set_visible(true);
            window.focus_window();
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(window.clone())));
        let surface = instance.create_surface(window.clone())?;
        let gpu = Gpu::with_instance(instance, Some(&surface))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow::anyhow!("surface is not supported by this GPU"))?;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&gpu.device, &config);
        if let Some(root) = asset_root {
            gpu.keep_compiled(&root.join(".velay/hot/compiled"));
        }
        let mut renderer = Renderer::new(&gpu);
        renderer.set_stream_in_background(true);
        if let Some(root) = asset_root {
            renderer.set_asset_root(root.to_path_buf());
        }
        log::info!("window ready on {}", gpu.adapter_name());
        Ok(Gfx { window, gpu, surface, config, renderer, hub_ready })
    }

    /// The surface size in physical pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Physical pixels per point on the display the window is on (2 on a Retina display).
    pub fn scale(&self) -> f32 {
        (self.window.scale_factor() as f32).max(0.1)
    }

    /// The window's size in points: what Velay's own screens are laid out in.
    pub fn points(&self) -> [f32; 2] {
        let (w, h) = self.size();
        [w as f32 / self.scale(), h as f32 / self.scale()]
    }

    /// Keeps the window from being dragged smaller than Velay's own screens fit.
    pub fn keep_usable(&self) {
        let [w, h] = crate::look::MIN_WINDOW;
        self.window.set_min_inner_size(Some(winit::dpi::LogicalSize::new(w, h)));
    }

    /// Follows a window resize.
    pub fn resize(&mut self, size: winit::dpi::PhysicalSize<u32>) {
        self.config.width = size.width.max(1);
        self.config.height = size.height.max(1);
        self.surface.configure(&self.gpu.device, &self.config);
    }

    /// Renders `world` from `view` into the window and presents it. Skips the frame (and
    /// reconfigures) when the surface is outdated, and when there is nothing to draw on.
    pub fn draw(&mut self, world: &World, view: &View) -> Drawn {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.gpu.device, &self.config);
                return Drawn::Retry;
            }
            _ => return Drawn::Hidden,
        };
        let target = frame.texture.create_view(&Default::default());
        let (w, h) = self.size();
        self.renderer.render(&self.gpu, world, view, &target, self.config.format, w, h);
        self.gpu.queue.present(frame);
        if let Some(path) = self.hub_ready.take()
            && let Err(e) = std::fs::write(&path, b"")
        {
            log::warn!("could not tell the hub this window is up ({}): {e}", path.display());
        }
        Drawn::Presented
    }
}

/// A free orbit camera for looking around without changing the world.
struct Orbit {
    target: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

impl Orbit {
    fn rotation(&self) -> Quat {
        Quat::from_euler(glam::EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }

    /// What it sees of `world`, as brightly as the world's own camera does.
    fn view(&self, world: &World) -> View {
        let rot = self.rotation();
        let eye = self.target + rot * Vec3::new(0.0, 0.0, self.distance);
        View {
            eye,
            rotation: rot,
            fov_y_deg: 50.0,
            ortho_height: 0.0,
            near: 0.05,
            far: 2000.0,
            shift: [0.0; 2],
            frame: [0.0; 4],
            depth_of_field: Default::default(),
            exposure: View::exposure_of(world),
        }
    }

    fn from_view(v: &View, focus: f32) -> Orbit {
        let (yaw, pitch, _) = v.rotation.to_euler(glam::EulerRot::YXZ);
        Orbit { target: v.eye + v.rotation * Vec3::new(0.0, 0.0, -focus), yaw, pitch, distance: focus }
    }
}

struct App {
    title: String,
    asset_root: Option<std::path::PathBuf>,
    game: Game,
    mode: Mode,
    world: World,
    version: u64,
    gfx: Option<Gfx>,
    /// File ▸ New Window, when the hub opened this window.
    menu: Option<crate::menu::AppMenu>,
    orbit: Option<Orbit>,
    dragging: Option<MouseButton>,
    last_cursor: Option<(f64, f64)>,
    keys: BTreeSet<KeyCode>,
    /// Mouse buttons other than the left one, held as actions (`mouse_right`, `mouse_middle`)
    /// while the game has the input (play mode, or watching with input).
    buttons: BTreeSet<&'static str>,
    /// Keys and buttons pressed since the last tick. A press and its release can both arrive
    /// between two ticks (a quick tap, a synthetic click); these hold the press until one tick
    /// has seen it, as `PointerQueue` does for the left button.
    tapped: (BTreeSet<KeyCode>, BTreeSet<&'static str>),
    mods: winit::keyboard::ModifiersState,
    /// The mouse as a game pointer (play mode), edges delivered once per tick.
    pointers: velay_core::PointerQueue,
    cursor: (f32, f32),
    pacer: FramePacer,
    sim_t0: Instant,
    sim_accum: f64,
    /// Text typed since the last tick (play mode), for the game's text fields.
    typed: String,
    /// Watch mode with input: pointer events and the held actions last sent to the session.
    sent: (Vec<serde_json::Value>, Vec<String>),
    /// The game's network (play mode): replies land between ticks (see `velay_net`).
    net: velay_net::LiveNet,
    /// Runs the ticks, alone or in a match with others.
    netplay: velay_netplay::Netplay,
    /// The game's `LocalSave` on disk: the project's `.velay/save.json` while developing.
    save: velay_net::SaveFile,
    error: Option<anyhow::Error>,
    /// The "Made with Velay" card (play mode, per the project's plan) and when it started
    /// (its first drawn frame).
    splash: Option<(velay_platform::splash::Splash, Option<Instant>)>,
}

/// Opens the window and runs until it closes.
pub fn run(game: Game, title: String, asset_root: Option<std::path::PathBuf>, world: World, mode: Mode) -> Result<()> {
    let event_loop = EventLoop::new()?;
    // Only the play runtime shows the splash; watch mode, the server and captures never do.
    let splash = (matches!(mode, Mode::Play { .. })
        && velay_platform::License::for_runtime(asset_root.as_deref()).splash_required())
    .then(velay_platform::splash::Splash::new)
    .and_then(|s| s.map_err(|e| log::warn!("splash unavailable: {e:#}")).ok())
    .map(|s| (s, None));
    let netplay = velay_netplay::Netplay::new(&title, &world);
    let mut app = App {
        splash,
        title,
        asset_root,
        game,
        mode,
        world,
        version: u64::MAX,
        gfx: None,
        menu: None,
        orbit: None,
        dragging: None,
        last_cursor: None,
        keys: BTreeSet::new(),
        buttons: BTreeSet::new(),
        tapped: Default::default(),
        mods: Default::default(),
        pointers: Default::default(),
        cursor: (0.0, 0.0),
        pacer: FramePacer::new(Instant::now()),
        sim_t0: Instant::now(),
        sim_accum: 0.0,
        typed: String::new(),
        sent: Default::default(),
        net: Default::default(),
        netplay,
        save: velay_net::SaveFile::at(None),
        error: None,
    };
    app.save = velay_net::SaveFile::at(app.asset_root.as_ref().map(|r| r.join(".velay/save.json")));
    if let Mode::Play { meet: Some(meet), .. } = &app.mode {
        meet.start(&mut app.netplay)?;
    }
    event_loop.run_app(&mut app)?;
    app.netplay.leave(&mut app.world);
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

impl App {
    /// Watching a session with its input: clicks and keys go to the game, not the camera.
    fn forwards_input(&self) -> bool {
        matches!(&self.mode, Mode::Watch { input: Some(_), .. })
    }

    fn init_gfx(&mut self, el: &ActiveEventLoop) -> Result<()> {
        self.gfx = Some(Gfx::new(el, &self.title, self.asset_root.as_deref())?);
        self.menu = crate::menu::AppMenu::for_game();
        Ok(())
    }

    fn update(&mut self) {
        match &mut self.mode {
            Mode::Watch { updates, target, input } => {
                // The person's input since last frame, to the session being watched.
                if let Some(client) = input {
                    let held: Vec<String> =
                        held_input(&self.keys, &self.buttons, &mut self.tapped).held.into_iter().collect();
                    let events = std::mem::take(&mut self.sent.0);
                    if !events.is_empty() || held != self.sent.1 || !self.typed.is_empty() {
                        let screen = self.gfx.as_ref().map(|g| g.size()).unwrap_or((0, 0));
                        let session = target.strip_prefix("session:").unwrap_or("focus");
                        let p = serde_json::json!({"session": session, "events": events, "held": held,
                            "text": std::mem::take(&mut self.typed), "screen": [screen.0 as f32, screen.1 as f32]});
                        if let Err(e) = client.call("sim.input", p) {
                            log::debug!("input not delivered: {e:#}");
                        }
                        self.sent.1 = held;
                    }
                }
                let batch = updates.lock().map(|mut q| std::mem::take(&mut *q)).unwrap_or_default();
                for u in &batch {
                    if let Err(e) = u.apply(&mut self.world) {
                        log::warn!("bad world update: {e}");
                    }
                    self.version = u.version();
                }
            }
            Mode::Play { schedule, .. } => {
                let screen = self.gfx.as_ref().map(|g| g.size()).unwrap_or((0, 0));
                let window = self.gfx.as_ref().map(|g| &*g.window);
                let host = host_state(window);
                let dt = self.world.resource::<Time>().map(|t| t.dt as f64).unwrap_or(1.0 / 60.0);
                let now = self.sim_t0.elapsed().as_secs_f64();
                // Fixed-step simulation decoupled from the frame rate; cap catch-up to avoid spirals.
                let mut steps = 0;
                while self.sim_accum + dt <= now && steps < MAX_CATCH_UP_STEPS {
                    // Each tick gets its own pointers, so a click's down and up land once each.
                    let mut input = held_input(&self.keys, &self.buttons, &mut self.tapped);
                    #[cfg(not(target_os = "android"))]
                    crate::pad::apply(&mut input);
                    input.pointers = self.pointers.next_tick();
                    input.screen = [screen.0 as f32, screen.1 as f32];
                    input.text = std::mem::take(&mut self.typed);
                    input.host = host;
                    // What happens on this machine alone stays out of a match.
                    if !self.netplay.in_match() {
                        self.world.insert_resource(input.clone());
                        velay_net::pump(&mut self.world, &mut self.net);
                        self.save.pump(&mut self.world);
                    }
                    let ran = self.netplay.tick(&mut self.world, schedule, input);
                    for request in host_requests(&self.world, ran) {
                        answer(request, window);
                    }
                    self.sim_accum += dt;
                    steps += 1;
                }
                if steps == MAX_CATCH_UP_STEPS {
                    self.sim_accum = now;
                }
            }
        }
    }

    fn frame(&mut self) {
        let mut splash_t = None;
        if let Some((s, start)) = &mut self.splash
            && self.gfx.is_some()
        {
            let t = start.get_or_insert_with(Instant::now).elapsed().as_secs_f32();
            if s.done(t) {
                // The game starts now, not when the window opened.
                self.splash = None;
                self.sim_t0 = Instant::now();
                self.sim_accum = 0.0;
            } else {
                splash_t = Some(t);
            }
        }
        if splash_t.is_none() {
            self.update();
        }
        let Some(g) = self.gfx.as_mut() else { return };
        let world = match (splash_t, &mut self.splash) {
            (Some(t), Some((s, _))) => s.world_at(t),
            _ => &self.world,
        };
        let view = match &self.orbit {
            Some(o) if splash_t.is_none() => o.view(world),
            _ => View::for_world(world),
        };
        let drawn = g.draw(world, &view);
        let now = Instant::now();
        self.pacer.drawn(drawn, now);

        if let Some(fps) = self.pacer.fps(now) {
            let what = match &self.mode {
                Mode::Watch { target, .. } => format!("watching {target}"),
                Mode::Play { .. } => {
                    let s = self.netplay.status();
                    match s.stage {
                        "off" => "playing".to_string(),
                        "playing" => format!("player {} — {:.0} ms ping", s.seat + 1, s.ping_ms),
                        stage => format!("match: {stage}"),
                    }
                }
            };
            let s = g.renderer.stats;
            g.window.set_title(&format!(
                "{} — {what} — {fps:.0} fps, {} entities, {} draws, {} tris{}",
                self.title,
                self.world.entity_count(),
                s.draw_calls,
                s.triangles,
                if self.orbit.is_some() { " — free camera (C to reset)" } else { "" }
            ));
        }
    }

    fn orbit_mut(&mut self) -> &mut Orbit {
        if self.orbit.is_none() {
            let v = View::for_world(&self.world);
            self.orbit = Some(Orbit::from_view(&v, 8.0));
        }
        self.orbit.as_mut().unwrap()
    }
}

/// The keys and mouse buttons held now as an [`Input`], plus any in `tapped` (pressed, and
/// perhaps already released, since this was last asked): each of those is held for this one
/// reading, which empties `tapped`.
pub(crate) fn held_input(
    keys: &BTreeSet<KeyCode>,
    buttons: &BTreeSet<&'static str>,
    tapped: &mut (BTreeSet<KeyCode>, BTreeSet<&'static str>),
) -> Input {
    let (tapped_keys, tapped_buttons) = std::mem::take(tapped);
    let mut input = if tapped_keys.is_subset(keys) {
        keyboard_input(keys)
    } else {
        keyboard_input(&keys.union(&tapped_keys).copied().collect())
    };
    input.held.extend(buttons.iter().chain(&tapped_buttons).map(|b| b.to_string()));
    input
}

/// A mouse button other than the left one (the pointer) as its held action, the names exported
/// players use (`velay_export::player::input::mouse_action`).
fn mouse_action(button: MouseButton) -> Option<&'static str> {
    match button {
        MouseButton::Right => Some("mouse_right"),
        MouseButton::Middle => Some("mouse_middle"),
        MouseButton::Back => Some("mouse_back"),
        MouseButton::Forward => Some("mouse_forward"),
        _ => None,
    }
}

/// WASD/arrows to `move_x`/`move_y`, Space to `jump`, E to `interact`, Shift to `run`.
/// A key's own held action (`key_f`, `key_1`, `key_space`...): the same names exported players
/// use (`velay_export::player::input::key_name`).
fn key_name(code: KeyCode) -> Option<String> {
    let name = format!("{code:?}");
    let short = name.strip_prefix("Key").or_else(|| name.strip_prefix("Digit")).filter(|s| s.len() == 1);
    if let Some(c) = short {
        return Some(format!("key_{}", c.to_ascii_lowercase()));
    }
    Some(
        match code {
            KeyCode::Space => "key_space",
            KeyCode::Enter | KeyCode::NumpadEnter => "key_enter",
            KeyCode::Escape => "key_escape",
            KeyCode::Backspace => "key_backspace",
            KeyCode::Tab => "key_tab",
            KeyCode::ArrowUp => "key_up",
            KeyCode::ArrowDown => "key_down",
            KeyCode::ArrowLeft => "key_left",
            KeyCode::ArrowRight => "key_right",
            KeyCode::Minus | KeyCode::NumpadSubtract => "key_minus",
            KeyCode::Equal | KeyCode::NumpadAdd => "key_plus",
            KeyCode::Delete => "key_delete",
            // Modifiers are keys too, so a game can tell Shift+arrow from an arrow and Cmd+Z
            // from Z. Either side holds the plain name.
            KeyCode::ShiftLeft | KeyCode::ShiftRight => "key_shift",
            KeyCode::ControlLeft | KeyCode::ControlRight => "key_ctrl",
            KeyCode::AltLeft | KeyCode::AltRight => "key_alt",
            KeyCode::SuperLeft | KeyCode::SuperRight => "key_cmd",
            KeyCode::Numpad0 => "key_kp_0",
            KeyCode::Numpad1 => "key_kp_1",
            KeyCode::Numpad2 => "key_kp_2",
            KeyCode::Numpad3 => "key_kp_3",
            KeyCode::Numpad4 => "key_kp_4",
            KeyCode::Numpad5 => "key_kp_5",
            KeyCode::Numpad6 => "key_kp_6",
            KeyCode::Numpad7 => "key_kp_7",
            KeyCode::Numpad8 => "key_kp_8",
            KeyCode::Numpad9 => "key_kp_9",
            KeyCode::Comma => "key_comma",
            KeyCode::Period => "key_period",
            KeyCode::Slash => "key_slash",
            KeyCode::Semicolon => "key_semicolon",
            KeyCode::Quote => "key_quote",
            KeyCode::Backquote => "key_backquote",
            KeyCode::Backslash => "key_backslash",
            KeyCode::BracketLeft => "key_bracket_left",
            KeyCode::BracketRight => "key_bracket_right",
            KeyCode::CapsLock => "key_caps_lock",
            KeyCode::Insert => "key_insert",
            KeyCode::Home => "key_home",
            KeyCode::End => "key_end",
            KeyCode::PageUp => "key_page_up",
            KeyCode::PageDown => "key_page_down",
            KeyCode::F1 => "key_f1",
            KeyCode::F2 => "key_f2",
            KeyCode::F3 => "key_f3",
            KeyCode::F4 => "key_f4",
            KeyCode::F5 => "key_f5",
            KeyCode::F6 => "key_f6",
            KeyCode::F7 => "key_f7",
            KeyCode::F8 => "key_f8",
            KeyCode::F9 => "key_f9",
            KeyCode::F10 => "key_f10",
            KeyCode::F11 => "key_f11",
            KeyCode::F12 => "key_f12",
            _ => return None,
        }
        .into(),
    )
}

pub(crate) fn keyboard_input(keys: &BTreeSet<KeyCode>) -> Input {
    let mut input = Input::default();
    let k = |c: KeyCode| keys.contains(&c);
    let x = (k(KeyCode::KeyD) || k(KeyCode::ArrowRight)) as i32 - (k(KeyCode::KeyA) || k(KeyCode::ArrowLeft)) as i32;
    let y = (k(KeyCode::KeyW) || k(KeyCode::ArrowUp)) as i32 - (k(KeyCode::KeyS) || k(KeyCode::ArrowDown)) as i32;
    input.axes.insert("move_x".into(), x as f32);
    input.axes.insert("move_y".into(), y as f32);
    for (code, action) in [
        (KeyCode::Space, "jump"),
        (KeyCode::KeyE, "interact"),
        (KeyCode::ShiftLeft, "run"),
        (KeyCode::ShiftRight, "run"),
        (KeyCode::Enter, "confirm"),
        (KeyCode::Enter, "ui_confirm"),
        (KeyCode::ArrowUp, "ui_up"),
        (KeyCode::KeyW, "ui_up"),
        (KeyCode::ArrowDown, "ui_down"),
        (KeyCode::KeyS, "ui_down"),
        (KeyCode::ArrowLeft, "ui_left"),
        (KeyCode::KeyA, "ui_left"),
        (KeyCode::ArrowRight, "ui_right"),
        (KeyCode::KeyD, "ui_right"),
    ] {
        if k(code) {
            input.held.insert(action.into());
        }
    }
    // Every key also as its own action (`key_f`), so a game can bind any key.
    for code in keys {
        if let Some(n) = key_name(*code) {
            input.held.insert(n);
        }
    }
    input
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_none()
            && let Err(e) = self.init_gfx(el)
        {
            self.error = Some(e);
            el.exit();
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                if let Some(g) = self.gfx.as_mut() {
                    g.resize(size);
                }
            }
            WindowEvent::RedrawRequested => self.frame(),
            WindowEvent::ModifiersChanged(m) => self.mods = m.state(),
            // The hub's shortcut is the engine's, not the game's: it never reaches the game.
            WindowEvent::KeyboardInput { event, .. } if is_hub_shortcut(self.mods, event.physical_key) => {
                if event.state == ElementState::Pressed && !event.repeat {
                    show_hub();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed if code != KeyCode::Escape && self.splash.is_some() => {
                            // During the splash, any key (after 0.5 s) skips it; keys don't
                            // reach the game.
                            if let Some((s, Some(start))) = &mut self.splash {
                                s.skip(start.elapsed().as_secs_f32());
                            }
                        }
                        ElementState::Pressed => {
                            self.keys.insert(code);
                            self.tapped.0.insert(code);
                            if let Some(t) = &event.text {
                                self.typed.push_str(t);
                            }
                            match code {
                                // While the player chooses a key, Escape is the game's: it cancels.
                                KeyCode::Escape if velay_sim::controls::listening(&self.world) => {}
                                KeyCode::Escape => el.exit(),
                                KeyCode::KeyC => self.orbit = None,
                                // Restart is Cmd/Ctrl+R: R alone belongs to the game.
                                KeyCode::KeyR
                                    if matches!(self.mode, Mode::Play { .. })
                                        && (self.mods.super_key() || self.mods.control_key()) =>
                                {
                                    // Restart: back to the saved world with a fresh schedule.
                                    if let Mode::Play { schedule, initial, .. } = &mut self.mode {
                                        *schedule = (self.game.schedule)();
                                        self.netplay.leave(&mut self.world);
                                        self.world = start_world(self.game, initial, self.asset_root.as_deref());
                                    }
                                    // A fresh network too: the old world's sockets close.
                                    self.net = Default::default();
                                    self.save = velay_net::SaveFile::at(
                                        self.asset_root.as_ref().map(|r| r.join(".velay/save.json")),
                                    );
                                    self.sim_t0 = Instant::now();
                                    self.sim_accum = 0.0;
                                }
                                _ => {}
                            }
                        }
                        ElementState::Released => {
                            self.keys.remove(&code);
                        }
                    }
                }
            }
            // Watching a session with input: the left button is the game's pointer there.
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } if self.forwards_input() => {
                let kind = if state == ElementState::Pressed { "down" } else { "up" };
                self.sent.0.push(serde_json::json!({"type": kind, "x": self.cursor.0, "y": self.cursor.1}));
            }
            // In play mode the left button is the game's pointer.
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. }
                if matches!(self.mode, Mode::Play { .. }) =>
            {
                self.pointers.pressed(
                    0,
                    velay_core::PointerKind::Mouse,
                    [self.cursor.0, self.cursor.1],
                    state == ElementState::Pressed,
                );
            }
            // When the game has the input, the right and middle buttons are its held actions
            // (as exported players give them), not the free camera's: a game that right-clicks
            // must not swing the view. Watching without input still orbits with them.
            WindowEvent::MouseInput { state, button, .. }
                if (matches!(self.mode, Mode::Play { .. }) || self.forwards_input())
                    && mouse_action(button).is_some() =>
            {
                let name = mouse_action(button).unwrap_or_default();
                if state == ElementState::Pressed {
                    self.buttons.insert(name);
                    self.tapped.1.insert(name);
                } else {
                    self.buttons.remove(name);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                self.dragging = (state == ElementState::Pressed).then_some(button);
                self.last_cursor = None;
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x, position.y);
                self.cursor = (x as f32, y as f32);
                if matches!(self.mode, Mode::Play { .. }) {
                    self.pointers.moved(0, velay_core::PointerKind::Mouse, [x as f32, y as f32]);
                }
                if self.forwards_input() {
                    // One move per frame is enough: replace the last unsent one.
                    if self.sent.0.last().is_some_and(|e| e["type"] == "move") {
                        self.sent.0.pop();
                    }
                    self.sent.0.push(serde_json::json!({"type": "move", "x": x as f32, "y": y as f32}));
                }
                if let (Some(button), Some((lx, ly))) = (self.dragging, self.last_cursor) {
                    let (dx, dy) = ((x - lx) as f32, (y - ly) as f32);
                    let pan = button == MouseButton::Right || self.keys.contains(&KeyCode::ShiftLeft);
                    let o = self.orbit_mut();
                    if pan {
                        let turned = o.rotation();
                        let s = o.distance * 0.0015;
                        o.target += turned * Vec3::new(-dx * s, dy * s, 0.0);
                    } else {
                        o.yaw -= dx * 0.006;
                        o.pitch = (o.pitch - dy * 0.006).clamp(-1.55, 1.55);
                    }
                }
                self.last_cursor = Some((x, y));
            }
            WindowEvent::MouseWheel { delta, .. } if self.forwards_input() => {
                let (dx, dy) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x * 40.0, y * 40.0),
                    MouseScrollDelta::PixelDelta(p) => (p.x as f32, p.y as f32),
                };
                self.sent.0.push(
                    serde_json::json!({"type": "scroll", "x": self.cursor.0, "y": self.cursor.1, "dx": -dx, "dy": -dy}),
                );
            }
            WindowEvent::MouseWheel { delta, .. } if matches!(self.mode, Mode::Play { .. }) => {
                let (at, (by, fingers)) = ([self.cursor.0, self.cursor.1], wheel(delta));
                if fingers {
                    self.pointers.panned(0, velay_core::PointerKind::Mouse, at, by);
                } else {
                    self.pointers.scrolled(0, velay_core::PointerKind::Mouse, at, by);
                }
            }
            WindowEvent::PinchGesture { delta, .. } if matches!(self.mode, Mode::Play { .. }) => {
                self.pointers.pinched(0, velay_core::PointerKind::Mouse, [self.cursor.0, self.cursor.1], delta as f32);
            }
            WindowEvent::CursorLeft { .. } => self.pointers.cancel(0),
            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.02,
                };
                let o = self.orbit_mut();
                o.distance = (o.distance * (1.0 - d * 0.08)).clamp(0.2, 5000.0);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if let Some(crate::menu::MenuCommand::NewWindow) = self.menu.as_ref().and_then(|m| m.poll()) {
            show_hub();
        }
        if let Some(g) = &self.gfx {
            self.pacer.schedule(el, &g.window);
        }
    }
}

/// A match to host or join from the command line.
pub struct Meet {
    /// The host's address, to join; without one, this machine hosts.
    pub join: Option<String>,
    pub port: u16,
    pub rules: velay_netplay::Rules,
}

impl Meet {
    fn start(&self, netplay: &mut velay_netplay::Netplay) -> Result<()> {
        let done = match &self.join {
            Some(address) => netplay.join(address, self.rules.clone()),
            None => netplay.host(self.port, self.rules.clone()),
        };
        done.map_err(anyhow::Error::msg)
    }
}

/// A playable copy of a saved world: the game's setup applied and runtime resources inserted.
pub fn start_world(game: Game, saved: &World, asset_root: Option<&std::path::Path>) -> World {
    let mut w = saved.clone();
    // The scenario asked for (`velay play --scenario`) rides in the saved world, so a restart
    // (Cmd/Ctrl+R) begins in it again.
    if let Some(s) = saved.resource::<velay_core::Scenario>().cloned() {
        w.insert_resource(s);
    }
    if let Some(root) = asset_root {
        w.insert_resource(velay_core::AssetRoot(root.to_path_buf()));
    }
    (game.setup)(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drives a pacer for `secs` with a fake clock, as the event loop would: draw whenever a
    /// frame is due, otherwise jump to when it is. Returns how many frames ran.
    fn run_for(pacer: &mut FramePacer, start: Instant, secs: f32, drawn: Drawn) -> u32 {
        let (mut now, mut frames) = (start, 0);
        let end = start + Duration::from_secs_f32(secs);
        while now < end {
            match pacer.wait_until(now) {
                Some(t) => now = t,
                None => {
                    frames += 1;
                    pacer.drawn(drawn, now);
                    // An unthrottled loop takes next to no time per frame.
                    now += Duration::from_micros(40);
                }
            }
        }
        frames
    }

    /// A key or button pressed and released between two ticks is held for exactly one, and
    /// one still down stays held.
    #[test]
    fn a_quick_press_reaches_one_tick() {
        let (mut keys, mut buttons) = (BTreeSet::new(), BTreeSet::new());
        let mut tapped = (BTreeSet::from([KeyCode::KeyF]), BTreeSet::from(["mouse_right"]));
        keys.insert(KeyCode::Space);
        buttons.insert("mouse_middle");
        let first = held_input(&keys, &buttons, &mut tapped);
        assert!(first.held("key_f") && first.held("mouse_right"));
        assert!(first.held("key_space") && first.held("mouse_middle"));
        let second = held_input(&keys, &buttons, &mut tapped);
        assert!(!second.held("key_f") && !second.held("mouse_right"));
        assert!(second.held("key_space") && second.held("mouse_middle"));
    }

    #[test]
    fn host_requests_are_read_from_the_ticks_events() {
        use serde_json::json;
        // Only the tick that just ran is answered, in the order the game asked.
        let mut w = World::new();
        velay_sim::setup(&mut w);
        w.insert_resource(Time::default());
        let mut s = velay_sim::schedule();
        s.step(&mut w);
        velay_sim::emit(&mut w, "fullscreen", None, json!({"on": true}));
        s.step(&mut w);
        velay_sim::emit(&mut w, "rumble", None, json!({"strength": 1.0, "seconds": 0.5}));
        velay_sim::emit(&mut w, "tap", None, json!({}));
        velay_sim::emit(&mut w, "open_url", None, json!({"url": "https://example.com"}));
        assert_eq!(
            host_requests(&w, 1),
            [
                HostRequest::Rumble { strength: 1.0, seconds: 0.5, hand: None },
                HostRequest::OpenUrl("https://example.com".into())
            ]
        );
    }

    #[test]
    fn a_trackpad_scrolls_by_the_pixel_and_a_wheel_by_the_line() {
        let fingers = wheel(MouseScrollDelta::PixelDelta(winit::dpi::PhysicalPosition::new(6.0, -14.0)));
        assert_eq!(fingers, ([-6.0, 14.0], true));
        assert_eq!(wheel(MouseScrollDelta::LineDelta(0.0, 1.0)), ([0.0, -40.0], false), "one notch up");
    }

    #[test]
    fn the_local_time_zone_is_a_whole_plausible_offset() {
        let minutes = utc_offset_minutes();
        assert!((-12 * 60..=14 * 60).contains(&minutes), "{minutes}");
        assert_eq!(utc_offset_minutes(), minutes, "asked again within the minute: the same answer");
    }

    #[test]
    fn hub_frame_parses_only_a_whole_frame() {
        assert_eq!(parse_frame("-10, 40,2560,1440"), Some((-10, 40, 2560, 1440)));
        for bad in ["", "1,2,3", "1,2,3,4,5", "1,2,0,4", "a,2,3,4", "1,2,-3,4"] {
            assert_eq!(parse_frame(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_hub_shortcut_needs_command_and_shift() {
        use winit::keyboard::ModifiersState as M;
        let command = if cfg!(target_os = "macos") { M::SUPER } else { M::CONTROL };
        let n = PhysicalKey::Code(KeyCode::KeyN);
        assert!(is_hub_shortcut(command | M::SHIFT, n));
        assert!(!is_hub_shortcut(command, n), "plain New stays the game's");
        assert!(!is_hub_shortcut(M::SHIFT, n));
        assert!(!is_hub_shortcut(command | M::SHIFT, PhysicalKey::Code(KeyCode::KeyM)));
    }

    #[test]
    fn a_hidden_window_does_not_spin() {
        let start = Instant::now();
        let mut pacer = FramePacer::new(start);
        let frames = run_for(&mut pacer, start, 1.0, Drawn::Hidden);
        assert!(frames <= 21, "{frames} frames in a second with nothing to draw on");
    }

    #[test]
    fn frames_that_never_reached_the_screen_are_not_counted() {
        let start = Instant::now();
        let mut pacer = FramePacer::new(start);
        for i in 0..5000 {
            pacer.drawn(Drawn::Hidden, start + Duration::from_micros(i * 100));
        }
        assert_eq!(pacer.fps(start + Duration::from_secs(1)), Some(0.0));
    }

    #[test]
    fn fps_counts_presented_frames_every_half_second() {
        let start = Instant::now();
        let mut pacer = FramePacer::new(start);
        for i in 0..30 {
            pacer.drawn(Drawn::Presented, start + Duration::from_millis(i * 16));
        }
        assert_eq!(pacer.fps(start + Duration::from_millis(400)), None, "too soon to report");
        let fps = pacer.fps(start + Duration::from_millis(500)).unwrap();
        assert!((fps - 60.0).abs() < 0.5, "{fps}");
        assert_eq!(pacer.fps(start + Duration::from_millis(600)), None, "the count restarted");
    }

    #[test]
    fn showing_the_window_again_resumes_at_full_speed() {
        let start = Instant::now();
        let mut pacer = FramePacer::new(start);
        pacer.drawn(Drawn::Hidden, start);
        assert!(pacer.wait_until(start).is_some());
        let later = start + HIDDEN_FRAME;
        assert_eq!(pacer.wait_until(later), None, "due once the wait is over");
        pacer.drawn(Drawn::Presented, later);
        assert_eq!(pacer.wait_until(later), None);
    }

    #[test]
    fn a_reconfigured_surface_retries_without_waiting() {
        let start = Instant::now();
        let mut pacer = FramePacer::new(start);
        pacer.drawn(Drawn::Retry, start);
        assert_eq!(pacer.wait_until(start), None);
    }

    #[test]
    fn a_hidden_game_keeps_real_time() {
        let steps_per_frame = HIDDEN_FRAME.as_secs_f64() * 60.0;
        assert!(steps_per_frame < MAX_CATCH_UP_STEPS as f64, "{steps_per_frame} steps needed per hidden frame");
    }
}
