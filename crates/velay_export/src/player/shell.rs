//! The windowed player on winit: desktop (macOS, Windows, Linux, Steam), web (canvas +
//! WebGPU) and Android (NativeActivity).
//!
//! GPU setup is async (the web can't block), so the window is created first and the
//! [`Running`] state arrives when the device and the project are ready: immediately on native
//! (`pollster`), a few frames later on the web (`spawn_local`).

use super::input::{InputState, TouchPhase, key_from_winit, key_name};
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
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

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
        }
    }

    fn window(&mut self, el: &ActiveEventLoop) -> Result<Arc<Window>> {
        if let Some(w) = &self.window {
            return Ok(w.clone());
        }
        #[allow(unused_mut)]
        let mut attrs = Window::default_attributes()
            .with_title("Velay")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        #[cfg(target_arch = "wasm32")]
        {
            use winit::platform::web::WindowAttributesExtWebSys;
            attrs = attrs.with_append(true);
        }
        let w = Arc::new(el.create_window(attrs)?);
        self.window = Some(w.clone());
        Ok(w)
    }

    fn frame(&mut self) {
        let Some(window) = self.window.clone() else { return };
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
        let input = &mut self.input;
        r.session.advance_with(|| input.next_tick());
        // What the game asked of its host on the ticks just run. This shell answers
        // `fullscreen`; opening a page and buzzing a pad are each platform's own to add.
        let tick = r.session.world.resource::<velay_core::Time>().map_or(0, |t| t.tick);
        if tick < self.host_tick {
            // The game was restarted: its ticks count from the start again.
            self.host_tick = 0;
        }
        if let Some(events) = r.session.world.resource::<velay_sim::Events>() {
            for e in events.since(self.host_tick + 1) {
                if let Some(velay_core::HostRequest::Fullscreen(on)) =
                    velay_core::HostRequest::from_event(&e.kind, &e.data)
                    && window.fullscreen().is_some() != on
                {
                    window.set_fullscreen(on.then_some(winit::window::Fullscreen::Borderless(None)));
                }
            }
        }
        self.host_tick = tick;
        let view = r.session.view();
        r.screen.render(&r.session.world, &view);
        r.session.rendered(&mut r.screen.renderer);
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
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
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
