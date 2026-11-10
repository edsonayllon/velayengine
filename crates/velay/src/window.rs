//! The windowed runtime, in two modes:
//! - **watch**: mirrors a world from the dev server (trunk, branch or play session) live, so a
//!   person can watch agents work;
//! - **play**: runs the game itself, with keyboard input, from the project's saved world. This is
//!   the runtime that exported games ship.

use anyhow::Result;
use glam::{Quat, Vec3};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use velay_core::{Game, Input, Schedule, Time, World};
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
    Watch { updates: Arc<Mutex<Vec<Update>>>, target: String },
    /// Run the game from a saved world.
    Play { schedule: Schedule, initial: Box<World> },
}

/// The most simulation steps one frame runs to catch up; past this the game slows down instead
/// of spiralling.
const MAX_CATCH_UP_STEPS: u32 = 8;
/// How often a window nobody can see wakes up. Short enough that the simulation keeps real time
/// within [`MAX_CATCH_UP_STEPS`], long enough not to burn a core on frames that draw nothing.
const HIDDEN_FRAME: Duration = Duration::from_millis(50);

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
}

impl Gfx {
    /// Opens a 1280×720 window titled `title` and sets up the GPU for it.
    pub fn new(el: &ActiveEventLoop, title: &str, asset_root: Option<&std::path::Path>) -> Result<Gfx> {
        let attrs =
            Window::default_attributes().with_title(title).with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(el.create_window(attrs)?);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(window.clone())));
        let surface = instance.create_surface(window.clone())?;
        let gpu = Gpu::with_instance(instance, Some(&surface))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow::anyhow!("surface is not supported by this GPU"))?;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&gpu.device, &config);
        let mut renderer = Renderer::new(&gpu);
        if let Some(root) = asset_root {
            renderer.set_asset_root(root.to_path_buf());
        }
        log::info!("window ready on {}", gpu.adapter_name());
        Ok(Gfx { window, gpu, surface, config, renderer })
    }

    /// The surface size in physical pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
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
    fn view(&self) -> View {
        let rot = Quat::from_euler(glam::EulerRot::YXZ, self.yaw, self.pitch, 0.0);
        let eye = self.target + rot * Vec3::new(0.0, 0.0, self.distance);
        View { eye, rotation: rot, fov_y_deg: 50.0, near: 0.05, far: 2000.0, shift: [0.0; 2] }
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
    orbit: Option<Orbit>,
    dragging: Option<MouseButton>,
    last_cursor: Option<(f64, f64)>,
    keys: BTreeSet<KeyCode>,
    /// The mouse as a game pointer (play mode), edges delivered once per tick.
    pointers: velay_core::PointerQueue,
    cursor: (f32, f32),
    pacer: FramePacer,
    sim_t0: Instant,
    sim_accum: f64,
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
    let mut app = App {
        splash,
        title,
        asset_root,
        game,
        mode,
        world,
        version: u64::MAX,
        gfx: None,
        orbit: None,
        dragging: None,
        last_cursor: None,
        keys: BTreeSet::new(),
        pointers: Default::default(),
        cursor: (0.0, 0.0),
        pacer: FramePacer::new(Instant::now()),
        sim_t0: Instant::now(),
        sim_accum: 0.0,
        error: None,
    };
    event_loop.run_app(&mut app)?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

impl App {
    fn init_gfx(&mut self, el: &ActiveEventLoop) -> Result<()> {
        self.gfx = Some(Gfx::new(el, &self.title, self.asset_root.as_deref())?);
        Ok(())
    }

    fn update(&mut self) {
        match &mut self.mode {
            Mode::Watch { updates, .. } => {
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
                let dt = self.world.resource::<Time>().map(|t| t.dt as f64).unwrap_or(1.0 / 60.0);
                let now = self.sim_t0.elapsed().as_secs_f64();
                // Fixed-step simulation decoupled from the frame rate; cap catch-up to avoid spirals.
                let mut steps = 0;
                while self.sim_accum + dt <= now && steps < MAX_CATCH_UP_STEPS {
                    // Each tick gets its own pointers, so a click's down and up land once each.
                    let mut input = keyboard_input(&self.keys);
                    input.pointers = self.pointers.next_tick();
                    input.screen = [screen.0 as f32, screen.1 as f32];
                    self.world.insert_resource(input);
                    schedule.step(&mut self.world);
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
            Some(o) if splash_t.is_none() => o.view(),
            _ => View::for_world(world),
        };
        let drawn = g.draw(world, &view);
        let now = Instant::now();
        self.pacer.drawn(drawn, now);

        if let Some(fps) = self.pacer.fps(now) {
            let what = match &self.mode {
                Mode::Watch { target, .. } => format!("watching {target}"),
                Mode::Play { .. } => "playing".to_string(),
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

/// WASD/arrows to `move_x`/`move_y`, Space to `jump`, E to `interact`, Shift to `run`.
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
                            match code {
                                KeyCode::Escape => el.exit(),
                                KeyCode::KeyC => self.orbit = None,
                                KeyCode::KeyR if matches!(self.mode, Mode::Play { .. }) => {
                                    // Restart: back to the saved world with a fresh schedule.
                                    if let Mode::Play { schedule, initial } = &mut self.mode {
                                        *schedule = (self.game.schedule)();
                                        self.world = start_world(self.game, initial, self.asset_root.as_deref());
                                    }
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
            // In play mode the left button is the game's pointer; the right button still orbits.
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
                if let (Some(button), Some((lx, ly))) = (self.dragging, self.last_cursor) {
                    let (dx, dy) = ((x - lx) as f32, (y - ly) as f32);
                    let pan = button == MouseButton::Right || self.keys.contains(&KeyCode::ShiftLeft);
                    let o = self.orbit_mut();
                    if pan {
                        let v = o.view();
                        let s = o.distance * 0.0015;
                        o.target += v.rotation * Vec3::new(-dx * s, dy * s, 0.0);
                    } else {
                        o.yaw -= dx * 0.006;
                        o.pitch = (o.pitch - dy * 0.006).clamp(-1.55, 1.55);
                    }
                }
                self.last_cursor = Some((x, y));
            }
            WindowEvent::MouseWheel { delta, .. } if matches!(self.mode, Mode::Play { .. }) => {
                let (dx, dy) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x * 40.0, y * 40.0),
                    MouseScrollDelta::PixelDelta(p) => (p.x as f32, p.y as f32),
                };
                self.pointers.scrolled(0, velay_core::PointerKind::Mouse, [self.cursor.0, self.cursor.1], [-dx, -dy]);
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
        if let Some(g) = &self.gfx {
            self.pacer.schedule(el, &g.window);
        }
    }
}

/// A playable copy of a saved world: the game's setup applied and runtime resources inserted.
pub fn start_world(game: Game, saved: &World, asset_root: Option<&std::path::Path>) -> World {
    let mut w = saved.clone();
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
