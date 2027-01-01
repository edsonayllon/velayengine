//! The windowed player on winit: desktop (macOS, Windows, Linux, Steam), web (canvas +
//! WebGPU) and Android (NativeActivity).
//!
//! GPU setup is async (the web can't block), so the window is created first and the
//! [`Running`] state arrives when the device and the project are ready: immediately on native
//! (`pollster`), a few frames later on the web (`spawn_local`).

use super::input::{InputState, TouchPhase, key_from_winit, key_name};
use super::look::{Fingers, Look};
use super::pace::RestWatch;
use super::{Bundle, Screen, Session};
use anyhow::Result;
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use velay_core::Game;
use velay_render::wgpu;
use web_time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux", target_arch = "wasm32")))]
use no_pads::{self as pads, PadState};
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux", target_arch = "wasm32"))]
use velay_pad::{self as pads, PadState};

/// Android's window has no gamepads yet.
#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux", target_arch = "wasm32")))]
mod no_pads {
    #[derive(PartialEq, Eq)]
    #[allow(dead_code)]
    pub enum PadState {
        None,
        Idle,
        Busy,
    }
    pub fn apply(_: &mut velay_core::Input) {}
    pub fn state() -> PadState {
        PadState::None
    }
    pub fn ignore() {}
    pub fn rumble(_: f32, _: f32) {}
}

/// Where the project comes from.
#[derive(Clone, Debug)]
pub enum Source {
    /// A folder on disk (desktop, Android after extraction).
    Dir(PathBuf),
    /// A URL prefix the files are fetched from (web), e.g. `"project/"`.
    Http(String),
}

/// The game once the GPU and the project are loaded.
struct Running {
    screen: Screen,
    session: Session,
    size: (u32, u32),
    /// The "Made with Velay" card and when it started, while it is showing (free plan).
    splash: Option<(velay_platform::splash::Splash, Option<Instant>)>,
}

struct App {
    game: Game,
    source: Source,
    window: Option<Arc<Window>>,
    running: Rc<RefCell<Option<Running>>>,
    started: Rc<Cell<bool>>,
    input: InputState,
    /// The mouse position in pixels (winit reports buttons without one).
    cursor: (f32, f32),
    /// Held modifiers (Cmd/Ctrl+R restarts a dev build).
    mods: winit::keyboard::ModifiersState,
    error: Rc<RefCell<Option<anyhow::Error>>>,
    /// The last tick whose host requests (`velay_core::HostRequest`) were answered.
    host_tick: u64,
    /// The free camera, once the person has moved it while looking around (`look`).
    look: Option<Look>,
    /// Touches turning the free camera.
    fingers: Fingers,
    /// Whether the left mouse button is held while looking around, and where it last was.
    look_drag: Option<(f32, f32)>,
    /// Whether the game is at rest (nothing pressed or moved, nothing on screen moving), the
    /// frames a second it is shown at while it is, and when the last frame was drawn: at rest
    /// the loop waits between frames instead of drawing at the screen's rate.
    rest: RestWatch,
    rest_hz: Option<f32>,
    clock: Instant,
    last_drawn: Option<Instant>,
    /// Whether the window is in front, as its last focus event said; none before the first. A
    /// Wayland desktop without a keyboard never sends one.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    focused: Option<bool>,
}

impl App {
    fn new(game: Game, source: Source) -> App {
        App {
            game,
            source,
            window: None,
            running: Rc::new(RefCell::new(None)),
            started: Rc::new(Cell::new(false)),
            input: InputState::default(),
            cursor: (0.0, 0.0),
            mods: Default::default(),
            error: Rc::new(RefCell::new(None)),
            host_tick: 0,
            look: None,
            fingers: Fingers::default(),
            look_drag: None,
            rest: RestWatch::default(),
            rest_hz: None,
            clock: Instant::now(),
            last_drawn: None,
            focused: None,
        }
    }

    /// Whether the host asked for the free camera instead of play (`super::look`). Only a web
    /// page can ask so far.
    fn looking(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            super::web::look_requested()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            false
        }
    }

    /// Whether the game waits for the player to press the key an action should have.
    #[cfg(not(target_arch = "wasm32"))]
    fn choosing_a_key(&self) -> bool {
        self.running.borrow().as_ref().is_some_and(|r| velay_sim::controls::listening(&r.session.world))
    }

    /// Moves the free camera with `turn`, starting it from the game's own view on first use.
    /// `turn` also gets the pixels per point, so gestures feel the same on dense screens.
    fn turn_look(&mut self, turn: impl FnOnce(&mut Look, &mut Fingers, f32)) {
        let scale = self.window.as_ref().map_or(1.0, |w| w.scale_factor() as f32);
        if self.look.is_none() {
            let running = self.running.borrow();
            let Some(r) = running.as_ref() else { return };
            self.look = Some(Look::for_world(&r.session.world));
        }
        if let Some(look) = &mut self.look {
            turn(look, &mut self.fingers, scale);
        }
    }

    fn window(&mut self, el: &ActiveEventLoop) -> Result<Arc<Window>> {
        if let Some(w) = &self.window {
            return Ok(w.clone());
        }
        let attrs = Window::default_attributes().with_title("Velay");
        // On the web the page lays the canvas out (the export's page fills the viewport with
        // it). A size given here would become the canvas's CSS size: a phone would show the
        // top-left corner of a 1280x720 picture.
        #[cfg(target_arch = "wasm32")]
        let attrs = {
            use winit::platform::web::WindowAttributesExtWebSys;
            attrs.with_append(true)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let attrs = attrs.with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        let w = Arc::new(el.create_window(attrs)?);
        self.window = Some(w.clone());
        Ok(w)
    }

    /// Whether a pad plays this game: pads are heard whichever window is in front, and only the
    /// game in front plays by them.
    fn in_front(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            super::web::in_front()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.focused.unwrap_or(true)
        }
    }

    fn frame(&mut self) {
        let Some(window) = self.window.clone() else { return };
        let in_front = self.in_front();
        let mut running = self.running.borrow_mut();
        let Some(r) = running.as_mut() else { return };
        let size = window.inner_size();
        let size = (size.width.max(1), size.height.max(1));
        if size != r.size {
            r.screen.resize(size.0, size.1);
            r.size = size;
        }
        self.input.screen = (size.0 as f32, size.1 as f32);
        if let Some((card, start)) = &mut r.splash {
            let t = start.get_or_insert_with(Instant::now).elapsed().as_secs_f32();
            if !card.done(t) {
                let world = card.world_at(t);
                let view = velay_render::View::for_world(world);
                r.screen.render(world, &view);
                return;
            }
            // The game's clock starts when the card is gone, not when the window opened.
            r.splash = None;
            r.session.reset_clock();
        }
        self.input.host.fullscreen = window.fullscreen().is_some();
        let shows = window.current_monitor().and_then(|m| m.refresh_rate_millihertz());
        self.input.set_max_fps(shows.map_or(0.0, |mhz| mhz as f32 / 1000.0));
        let input = &mut self.input;
        if !in_front {
            pads::ignore();
        } else if pads::state() == PadState::Busy {
            // Playing on a pad keeps the game at its full rate, as keys do.
            self.rest.input(self.clock.elapsed().as_secs_f64());
        }
        r.session.advance_with(|| {
            let mut tick = input.next_tick();
            if in_front {
                pads::apply(&mut tick);
            }
            tick
        });
        // What the game asked of its host on the ticks just run. This shell answers
        // `fullscreen` and buzzes the pad; opening a page is each platform's own to add.
        let tick = r.session.world.resource::<velay_core::Time>().map_or(0, |t| t.tick);
        if tick < self.host_tick {
            // The game was restarted: its ticks count from the start again.
            self.host_tick = 0;
        }
        if let Some(events) = r.session.world.resource::<velay_sim::Events>() {
            for e in events.since(self.host_tick + 1) {
                match velay_core::HostRequest::from_event(&e.kind, &e.data) {
                    Some(velay_core::HostRequest::Fullscreen(on)) if window.fullscreen().is_some() != on => {
                        window.set_fullscreen(on.then_some(winit::window::Fullscreen::Borderless(None)));
                    }
                    Some(velay_core::HostRequest::Rumble { strength, seconds, .. }) if in_front => {
                        pads::rumble(strength, seconds);
                    }
                    _ => {}
                }
            }
        }
        self.host_tick = tick;
        // Leaving the free camera gives the game's own camera back.
        if self.look.is_some() && !self.looking() {
            self.look = None;
            self.fingers.clear();
            self.look_drag = None;
        }
        let view = self.look.as_ref().map_or_else(|| r.session.view(), Look::view);
        r.screen.render(&r.session.world, &view);
        r.session.rendered(&mut r.screen.renderer);
        let stats = &r.screen.renderer.stats;
        let rest =
            self.rest.frame(stats.settled, stats.unchanged, stats.scene_unchanged, self.clock.elapsed().as_secs_f64());
        self.rest_hz = rest.map(|rest| {
            let screen = window.current_monitor().and_then(|m| m.refresh_rate_millihertz());
            rest.hz(screen.map_or(60.0, |mhz| mhz as f32 / 1000.0))
        });
        if rest.is_some() {
            self.input.frame_drawn_at_rest();
        } else {
            self.input.frame_drawn();
        }
        self.last_drawn = Some(Instant::now());
    }
}

/// The splash card when the project's plan requires it. The card's wordmark texture is written
/// to the temp folder, so platforms without a file system (the web) skip it.
fn splash_for(bundle: &Bundle) -> Option<(velay_platform::splash::Splash, Option<Instant>)> {
    if cfg!(target_arch = "wasm32") || !velay_platform::License::for_runtime(bundle.root.as_deref()).splash_required() {
        return None;
    }
    match velay_platform::splash::Splash::new() {
        Ok(s) => Some((s, None)),
        Err(e) => {
            log::warn!("splash unavailable: {e:#}");
            None
        }
    }
}

/// Opens the GPU on `window`, loads the project and starts the game.
async fn start(game: Game, source: Source, window: Arc<Window>) -> Result<Running> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(window.clone())));
    let surface = instance.create_surface(window.clone())?;
    let size = window.inner_size();
    let size = (size.width.max(1), size.height.max(1));
    let mut screen = Screen::new(instance, surface, size.0, size.1).await?;
    let bundle = match source {
        Source::Dir(d) => Bundle::load_dir(&d)?,
        #[cfg(target_arch = "wasm32")]
        Source::Http(base) => super::web::fetch_bundle(&base).await?,
        #[cfg(not(target_arch = "wasm32"))]
        Source::Http(base) => anyhow::bail!("loading a project over HTTP ({base}) is only supported on the web"),
    };
    if let Some(root) = &bundle.root {
        screen.renderer.set_asset_root(root.clone());
    }
    window.set_title(&bundle.name);
    let session = Session::new(game, &bundle)?;
    Ok(Running { screen, session, size, splash: splash_for(&bundle) })
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        let window = match self.window(el) {
            Ok(w) => w,
            Err(e) => {
                *self.error.borrow_mut() = Some(e);
                el.exit();
                return;
            }
        };
        // Android destroys the native window on every pause; give the renderer a new surface.
        if let Some(r) = self.running.borrow_mut().as_mut() {
            match r.screen.gpu.instance.create_surface(window.clone()) {
                Ok(s) => r.screen.set_surface(Some(s)),
                Err(e) => log::error!("could not recreate the surface: {e}"),
            }
            return;
        }
        if self.started.replace(true) {
            return;
        }
        let fut = start(self.game, self.source.clone(), window.clone());
        #[cfg(not(target_arch = "wasm32"))]
        match pollster::block_on(fut) {
            Ok(r) => *self.running.borrow_mut() = Some(r),
            Err(e) => {
                *self.error.borrow_mut() = Some(e);
                el.exit();
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let running = self.running.clone();
            wasm_bindgen_futures::spawn_local(async move {
                match fut.await {
                    Ok(r) => {
                        *running.borrow_mut() = Some(r);
                        window.request_redraw();
                    }
                    Err(e) => super::web::show_error(&format!("{e:#}")),
                }
            });
        }
    }

    fn suspended(&mut self, _el: &ActiveEventLoop) {
        if let Some(r) = self.running.borrow_mut().as_mut() {
            r.screen.set_surface(None);
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        // Anything the player does wakes a game at rest before it is handled.
        if matches!(
            event,
            WindowEvent::KeyboardInput { .. }
                | WindowEvent::Touch(_)
                | WindowEvent::CursorMoved { .. }
                | WindowEvent::MouseInput { .. }
                | WindowEvent::MouseWheel { .. }
                | WindowEvent::PinchGesture { .. }
                | WindowEvent::Resized(_)
                | WindowEvent::Focused(_)
        ) {
            self.rest.input(self.clock.elapsed().as_secs_f64());
            self.rest_hz = None;
        }
        if let WindowEvent::Focused(on) = event {
            self.focused = Some(on);
            // What was pressed for another window isn't this game's.
            pads::ignore();
        }
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::RedrawRequested => self.frame(),
            WindowEvent::ModifiersChanged(m) => self.mods = m.state(),
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                let down = event.state == ElementState::Pressed;
                if let Some(k) = key_from_winit(code) {
                    self.input.key(k, down);
                }
                if let Some(n) = key_name(code) {
                    self.input.key(super::input::Key::Named(n), down);
                }
                if down && let Some(t) = &event.text {
                    self.input.type_text(t);
                }
                if down
                    && !event.repeat
                    && let Some(r) = self.running.borrow_mut().as_mut()
                    && let Some((card, Some(start))) = &mut r.splash
                    && code != KeyCode::Escape
                {
                    card.skip(start.elapsed().as_secs_f32());
                    return;
                }
                if down && !event.repeat {
                    match code {
                        // While the player chooses a key, Escape is the game's: it cancels.
                        #[cfg(not(target_arch = "wasm32"))]
                        KeyCode::Escape if self.choosing_a_key() => {}
                        #[cfg(not(target_arch = "wasm32"))]
                        KeyCode::Escape => el.exit(),
                        // Restart is for developing (R alone belongs to the game).
                        #[cfg(feature = "dev")]
                        KeyCode::KeyR if self.mods.super_key() || self.mods.control_key() => {
                            if let Some(r) = self.running.borrow_mut().as_mut() {
                                r.session.restart();
                            }
                        }
                        _ => {}
                    }
                }
            }
            // Looking around: touches and the mouse turn the free camera and never reach the game.
            WindowEvent::Touch(t) if self.looking() => match t.phase {
                winit::event::TouchPhase::Started | winit::event::TouchPhase::Moved => {
                    let (x, y) = (t.location.x as f32, t.location.y as f32);
                    self.turn_look(|look, fingers, scale| fingers.moved(look, t.id, x, y, scale));
                }
                winit::event::TouchPhase::Ended | winit::event::TouchPhase::Cancelled => self.fingers.lifted(t.id),
            },
            WindowEvent::CursorMoved { position, .. } if self.looking() => {
                let now = (position.x as f32, position.y as f32);
                self.cursor = now;
                if let Some(last) = self.look_drag {
                    self.look_drag = Some(now);
                    let pan = self.mods.shift_key();
                    self.turn_look(|look, _, scale| {
                        let (dx, dy) = ((now.0 - last.0) / scale, (now.1 - last.1) / scale);
                        if pan { look.pan(dx, dy) } else { look.orbit(dx, dy) }
                    });
                }
            }
            WindowEvent::MouseInput { state, button: winit::event::MouseButton::Left, .. } if self.looking() => {
                self.look_drag = (state == ElementState::Pressed).then_some(self.cursor);
            }
            WindowEvent::MouseWheel { delta, .. } if self.looking() => {
                let lines = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.02,
                };
                self.turn_look(|look, _, _| look.zoom(1.0 + (lines * 0.08).clamp(-0.5, 0.5)));
            }
            WindowEvent::PinchGesture { delta, .. } if self.looking() => {
                self.turn_look(|look, _, _| look.zoom(1.0 + delta as f32));
            }
            WindowEvent::Touch(t) => {
                let phase = match t.phase {
                    winit::event::TouchPhase::Started => TouchPhase::Began,
                    winit::event::TouchPhase::Moved => TouchPhase::Moved,
                    winit::event::TouchPhase::Ended => TouchPhase::Ended,
                    winit::event::TouchPhase::Cancelled => TouchPhase::Cancelled,
                };
                self.input.touch(phase, t.id, t.location.x as f32, t.location.y as f32);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = (position.x as f32, position.y as f32);
                self.input.mouse_moved(self.cursor.0, self.cursor.1);
            }
            WindowEvent::MouseInput { state, button: winit::event::MouseButton::Left, .. } => {
                self.input.mouse_button(self.cursor.0, self.cursor.1, state == ElementState::Pressed);
            }
            // The other buttons are held actions, like keys: the left button is the pointer.
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(n) = super::input::mouse_action(button) {
                    self.input.key(super::input::Key::Named(n), state == ElementState::Pressed);
                }
            }
            // Wheel down (negative y) shows content further down. A wheel scrolls by the line;
            // by the pixel is two fingers on a trackpad, which the game hears as a pan.
            WindowEvent::MouseWheel { delta, .. } => match delta {
                winit::event::MouseScrollDelta::LineDelta(x, y) => {
                    self.input.wheel(self.cursor.0, self.cursor.1, -x * 40.0, -y * 40.0);
                }
                winit::event::MouseScrollDelta::PixelDelta(p) => {
                    self.input.pan(self.cursor.0, self.cursor.1, -p.x as f32, -p.y as f32);
                }
            },
            WindowEvent::PinchGesture { delta, .. } => {
                self.input.pinch(self.cursor.0, self.cursor.1, delta as f32);
            }
            WindowEvent::CursorLeft { .. } => self.input.pointers.cancel(0),
            WindowEvent::Focused(false) => {
                // Keys released while unfocused never arrive; drop them so nothing sticks.
                self.input.release_keys();
                pads::rumble(0.0, 0.0);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let Some(w) = &self.window else { return };
        // At rest the next frame waits its turn (anything the player does brings it sooner);
        // otherwise each frame is drawn as the screen takes it.
        if let (Some(hz), Some(last)) = (self.rest_hz, self.last_drawn) {
            let next = last + std::time::Duration::from_secs_f32(1.0 / hz);
            let now = Instant::now();
            // No event says a pad's button went down, so with one connected the wait looks.
            let pad = if self.in_front() { pads::state() } else { PadState::None };
            if pad == PadState::Busy {
                self.rest.input(self.clock.elapsed().as_secs_f64());
                self.rest_hz = None;
            } else if now < next {
                let look = now + std::time::Duration::from_millis(16);
                let next = if pad == PadState::Idle { next.min(look) } else { next };
                el.set_control_flow(ControlFlow::WaitUntil(next));
                return;
            }
        }
        el.set_control_flow(ControlFlow::Wait);
        w.request_redraw();
    }
}

/// Plays the project in `dir` in a desktop window until it's closed (Esc quits, R restarts).
#[cfg(not(target_arch = "wasm32"))]
pub fn run_native(game: Game, dir: PathBuf) -> Result<()> {
    let el = EventLoop::new()?;
    let mut app = App::new(game, Source::Dir(dir));
    el.run_app(&mut app)?;
    match app.error.borrow_mut().take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Plays the extracted project in `dir` in the NativeActivity window.
#[cfg(target_os = "android")]
pub fn run_android(game: Game, dir: PathBuf, android: super::AndroidApp) -> Result<()> {
    use winit::platform::android::EventLoopBuilderExtAndroid;
    let el = EventLoop::builder().with_android_app(android).build()?;
    let mut app = App::new(game, Source::Dir(dir));
    el.run_app(&mut app)?;
    match app.error.borrow_mut().take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Starts the game in the page: a canvas appended to `<body>`, files fetched from `project/`.
/// Returns immediately; the browser drives the loop.
#[cfg(target_arch = "wasm32")]
pub fn run_web(game: Game) {
    use winit::platform::web::EventLoopExtWebSys;
    match EventLoop::new() {
        Ok(el) => el.spawn_app(App::new(game, Source::Http("project/".into()))),
        Err(e) => super::web::show_error(&format!("could not start: {e}")),
    }
}
