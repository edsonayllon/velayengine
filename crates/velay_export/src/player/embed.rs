//! The player inside a native host view (iOS, iPadOS, visionOS).
//!
//! The generated Xcode project's Swift code owns the app lifecycle, a `CAMetalLayer`-backed
//! view and a `CADisplayLink`; it calls the C functions [`entry_points!`](crate::entry_points)
//! generates, which land here. Keeping UIKit in Swift is what makes visionOS possible (winit
//! has no visionOS backend) and is the path to CompositorServices for immersive rendering.
//!
//! ```c
//! void *velay_embed_create(const char *bundle_dir, void *metal_layer, uint32_t w, uint32_t h);
//! void  velay_embed_frame(void *h);
//! void  velay_embed_resize(void *h, uint32_t w, uint32_t h);
//! void  velay_embed_touch(void *h, uint32_t phase, uint64_t id, float x, float y);
//! void  velay_embed_destroy(void *h);
//! void  velay_embed_tick(void *h);   // advance the game without drawing the window
//! int   velay_embed_render_eye(void *h, void *mtl_texture, const float eye[16],
//!                              float left, float right, float top, float bottom,
//!                              uint32_t w, uint32_t h, uint32_t mtl_pixel_format);
//! void  velay_embed_hover(void *h, uint32_t kind, int32_t phase, float x, float y); // Pencil/trackpad
//! void  velay_embed_scroll(void *h, uint32_t kind, float x, float y, float dx, float dy);  // 0 wheel, 1 trackpad, 2 pinch (dx)
//! void  velay_embed_key(void *h, uint32_t usage, uint32_t down);  // a keyboard key, by USB HID usage
//! void  velay_embed_set_text_scale(void *h, float scale);  // Dynamic Type
//! void  velay_embed_set_max_fps(void *h, float hz);  // the most the device can show now
//! void  velay_embed_set_thermal(void *h, uint32_t state);  // 0 nominal .. 3 critical
//! float velay_embed_frame_rate(void *h);             // what to set the display link to
//! void  velay_embed_set_safe_area(void *h, float top, float right, float bottom, float left);  // pixels
//! void  velay_embed_set_accessibility(void *h, uint32_t reduce_motion, uint32_t screen_reader);
//! void  velay_embed_pen_tap(void *h);  // the Pencil's double tap or squeeze
//! void  velay_embed_set_fold(void *h, float x, float y, float width, float height);  // pixels; zeros for none
//! void  velay_embed_set_points(void *h, float width, float height);  // the view, in points
//! void  velay_embed_set_active(void *h, uint32_t active);  // 0 leaving the foreground, 1 back
//! const char *velay_embed_accessibility(void *h);  // the VoiceOver tree (JSON)
//! uint32_t velay_embed_accessibility_scroll(void *h, float x, float y);  // turns a page; 1 if it moved
//! uint32_t velay_embed_accessibility_choose(void *h, const char *action);  // a VoiceOver action; 1 if on offer
//! const char *velay_embed_store_take(void *h);   // store, cloud and haptic requests (JSON)
//! void  velay_embed_store_result(void *h, const char *json);  // StoreKit / iCloud results
//! ```

use super::input::{InputState, TouchPhase};
use super::pace::{Pacer, RestWatch};
use super::{Bundle, Screen, Session};
use anyhow::{Context, Result};
use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use velay_core::Game;
use velay_render::wgpu;

/// A game running in a host view.
pub struct Embedded {
    screen: Screen,
    session: Session,
    input: InputState,
    /// The last `velay_embed_store_take` reply, kept alive until the next call.
    store_out: std::ffi::CString,
    /// Where the headset's tracking space sits in the game (immersive space), fixed when the
    /// first eye is drawn, from the game's camera: its position and its heading.
    rig: Option<(glam::Vec3, f32)>,
    /// The last tick whose events were turned into haptics.
    haptic_tick: u64,
    /// The last `velay_embed_accessibility` reply, kept alive until the next call.
    a11y_out: std::ffi::CString,
    /// Whether a frame rate above 60 is kept, from how the frames come; the clock it is told
    /// the time by, and when the last frame was drawn on it.
    pacer: Pacer,
    clock: web_time::Instant,
    last_frame: Option<f64>,
    /// When the player last touched the screen (or a pointer moved), and since when the frames
    /// have been settled ([`velay_render::FrameStats::settled`]): together they decide rest.
    rest: RestWatch,
    /// The system's own text field, kept the same as the game's.
    mirror: super::typing::Mirror,
}

impl Embedded {
    /// Starts `game` from the project in `bundle_dir`, drawing into the `CAMetalLayer` at `layer`.
    ///
    /// # Safety
    /// `layer` must be a valid `CAMetalLayer` that outlives the returned value.
    pub unsafe fn create(
        game: Game,
        bundle_dir: &Path,
        layer: *mut c_void,
        width: u32,
        height: u32,
    ) -> Result<Embedded> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        // SAFETY: the caller guarantees `layer` is a live CAMetalLayer.
        let surface = unsafe { instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer)) }
            .context("could not create a Metal surface on the host layer")?;
        let mut screen = pollster::block_on(Screen::new(instance, surface, width, height))?;
        let bundle = Bundle::load_dir(bundle_dir)?;
        if let Some(root) = &bundle.root {
            screen.renderer.set_asset_root(root.clone());
            // A page's or a skin's pictures go a minute after the player leaves it.
            screen.renderer.set_texture_keep(Some(std::time::Duration::from_secs(60)));
        }
        velay_sim::enable_audio_output(bundle.root.clone());
        let mut session = Session::new(game, &bundle)?;
        // StoreKit 2 and iCloud live in the Swift host, which drives them through the channel.
        session.set_store(super::StoreHostKind::Channel(Default::default()));
        let input = InputState::new(width as f32, height as f32);
        Ok(Embedded {
            screen,
            session,
            input,
            store_out: Default::default(),
            rig: None,
            haptic_tick: 0,
            a11y_out: Default::default(),
            pacer: {
                let mut pacer = Pacer::default();
                // For measuring a device at its fast rate whether or not it holds it.
                pacer.pin(std::env::var("VELAY_PIN_FPS").is_ok_and(|v| v == "1"));
                pacer
            },
            clock: web_time::Instant::now(),
            last_frame: None,
            rest: RestWatch::default(),
            mirror: Default::default(),
        })
    }

    /// Advances by wall-clock time and draws.
    pub fn frame(&mut self) {
        for e in super::typing::take() {
            self.woken();
            self.mirror.heard(&e);
            self.input.text_edit(e);
        }
        let input = &mut self.input;
        self.session.advance_with(|| input.next_tick());
        if !self.input.typing()
            && let Some(f) = self.mirror.follow(super::typing::focused(&self.session.world))
            && let Some(c) = self.session.store_channel()
        {
            c.push_host(f.json());
        }
        // A dev build's stand-in for a hand on the screen, for measuring play at the rate a finger
        // gets (`tools/soak.py --held`): while the world holds an entity named `dev_touch`, the
        // player counts as touching, so rest waits and the fast rate holds as under a finger.
        if self.session.dev_addr().is_some() && self.session.world.find("dev_touch").is_some() {
            self.woken();
        }
        self.haptics();
        let view = self.session.view();
        self.screen.render(&self.session.world, &view);
        // How the frames are coming decides whether a rate above 60 is kept.
        let now = self.clock.elapsed().as_secs_f64();
        if let Some(last) = self.last_frame.replace(now) {
            // The CPU's part of the frame: the game's ticks (and a dev build's own work), and
            // drawing. A frame late with that over a frame long was held up by the work, which
            // a lower rate wouldn't cure; one late without it is the GPU or the display.
            let work = (self.session.work_ms() + self.screen.renderer.stats.cpu_ms) / 1000.0;
            let changed = self.pacer.frame_with_work((now - last) as f32, work, now);
            self.apply_rate(changed);
        }
        // At rest when nothing has been touched and nothing in the scene has moved for a while;
        // anything that moves wakes it on the frame it moves (a touch wakes it at once).
        let stats = &self.screen.renderer.stats;
        let rest = self.rest.frame(stats.settled, stats.unchanged, stats.scene_unchanged, now);
        let changed = self.pacer.set_rest(rest, now);
        self.apply_rate(changed);
        self.session.set_pace(self.pacer.rate(), self.pacer.cap(), self.pacer.falls());
        self.session.rendered(&mut self.screen.renderer);
        if self.pacer.resting() {
            self.input.frame_drawn_at_rest();
        } else {
            self.input.frame_drawn();
        }
    }

    /// Button presses since the last frame, as haptic requests for the host (unless
    /// `UiSettings.haptics` is off), and the game's own `haptic` and `open_url` events.
    fn haptics(&mut self) {
        let world = &self.session.world;
        let on = world.view::<velay_core::UiSettings>().values().first().is_none_or(|s| s.haptics);
        let Some(ev) = world.resource::<velay_sim::Events>() else { return };
        let now = world.resource::<velay_core::Time>().map_or(0, |t| t.tick);
        let (taps, last) = haptic_requests(ev, self.haptic_tick, now, on);
        self.haptic_tick = last;
        if let Some(c) = self.session.store_channel() {
            for t in taps {
                c.push_host(t);
            }
        }
    }

    /// A hovering pointer (Pencil hover, a trackpad): `kind` 0 mouse, 2 pen; `phase` 0 hover,
    /// -1 gone.
    pub fn hover(&mut self, kind: u32, phase: i32, x: f32, y: f32) {
        let k = if kind == 2 { velay_core::PointerKind::Pen } else { velay_core::PointerKind::Mouse };
        // Hover pointers use ids above touches' range.
        let id = 1_000_000 + kind;
        self.woken();
        if phase < 0 {
            self.input.pointers.cancel(id);
        } else {
            self.input.pointers.moved(id, k, [x, y]);
        }
    }

    /// A mouse or trackpad gesture at `x`,`y` pixels: `kind` 0 a wheel and 1 two fingers sliding,
    /// both by `dx`,`dy` pixels (as [`InputState::wheel`]); 2 a pinch, `dx` its change of scale.
    pub fn scroll(&mut self, kind: u32, at: [f32; 2], by: [f32; 2]) {
        // The pointer that hovers there (`hover`), so one mouse is one pointer.
        let (id, mouse) = (1_000_000, velay_core::PointerKind::Mouse);
        self.woken();
        match kind {
            0 => self.input.pointers.scrolled(id, mouse, at, by),
            1 => self.input.pointers.panned(id, mouse, at, by),
            _ => self.input.pointers.pinched(id, mouse, at, by[0]),
        }
    }

    /// A keyboard key went down or up, by its USB HID usage number.
    #[cfg_attr(target_os = "visionos", allow(unused_variables))]
    pub fn key(&mut self, usage: u32, down: bool) {
        self.woken();
        #[cfg(not(target_os = "visionos"))]
        if let Some((key, name)) = super::input::key_from_hid(usage) {
            for k in key.into_iter().chain(name.map(super::input::Key::Named)) {
                self.input.key(k, down);
            }
        }
    }

    /// The app left the foreground or came back (`HostState::backgrounded`). Leaving, the game
    /// gets one last tick that says so, and its save is written at once: nothing promises it
    /// will run again. Coming back, its clock starts afresh, so the time away isn't played
    /// through in a rush.
    pub fn set_active(&mut self, active: bool) {
        if self.input.host.backgrounded == !active {
            return;
        }
        self.input.host.backgrounded = !active;
        if active {
            self.session.come_back();
            self.woken();
            let now = self.clock.elapsed().as_secs_f64();
            self.last_frame = None;
            let changed = self.pacer.resumed(now);
            self.apply_rate(changed);
        } else {
            // Keys let go while away are never heard of.
            self.input.release_keys();
            let input = self.input.next_tick();
            self.session.leave(input);
        }
    }

    /// What the player asked their device for (`HostState::reduce_motion`, `screen_reader`).
    pub fn set_accessibility(&mut self, reduce_motion: bool, screen_reader: bool) {
        self.input.host.reduce_motion = reduce_motion;
        self.input.host.screen_reader = screen_reader;
        self.woken();
    }

    /// A Pencil was double-tapped or squeezed: the input `pen_tap`, held for a tick.
    pub fn pen_tap(&mut self) {
        self.woken();
        for down in [true, false] {
            self.input.key(super::input::Key::Named("pen_tap"), down);
        }
    }

    /// Where the screen creases (`HostState::fold`), in pixels; all zero for nowhere.
    pub fn set_fold(&mut self, x: f32, y: f32, width: f32, height: f32) {
        self.input.host.fold = [x, y, width, height].map(|v| v.max(0.0).round() as u32);
        self.woken();
    }

    /// The view's size in points (`HostState::screen_points`).
    pub fn set_points(&mut self, width: f32, height: f32) {
        self.input.host.screen_points = [width, height].map(|v| v.max(0.0).round() as u32);
    }

    /// The margins of the screen something of the device covers (`HostState::safe_area`), in
    /// pixels from the top, right, bottom and left edges.
    pub fn set_safe_area(&mut self, top: f32, right: f32, bottom: f32, left: f32) {
        self.input.host.safe_area = [top, right, bottom, left].map(|v| v.max(0.0).round() as u32);
    }

    /// The most frames a second the device can show now, as the host knows it: the screen's
    /// rate up to what the game asks for (`export.max_fps`), and no more than 60 while the device
    /// is in Low Power Mode or hot. The game reads it as `HostState::max_fps`. Above 60 the game is ticked and drawn that often while the device
    /// holds it ([`Pacer`]).
    pub fn set_max_fps(&mut self, hz: f32) {
        self.input.set_max_fps(hz);
        let now = self.clock.elapsed().as_secs_f64();
        let changed = self.pacer.set_cap(hz, now);
        self.apply_rate(changed);
    }

    /// How hot the device says it is (iOS's `ProcessInfo.ThermalState`: 0 nominal, 1 fair,
    /// 2 serious, 3 critical), for a dev build's frame log, where a long run shows the heat
    /// building alongside the frame times.
    pub fn set_thermal(&mut self, state: u32) {
        self.session.set_thermal(state.min(3) as u8);
    }

    /// The frames a second to show now: the host sets its display link to this.
    pub fn frame_rate(&self) -> f32 {
        self.pacer.rate()
    }

    /// Ticks the game at a rate the pacer has just changed to, and says so in the log.
    fn apply_rate(&mut self, changed: Option<f32>) {
        let Some(rate) = changed else { return };
        self.session.set_tick_hz(rate);
        log::info!(
            "frame rate: {rate} a second{} (the device can show {}; given up {} times)",
            if self.pacer.resting() { " at rest" } else { "" },
            self.pacer.cap(),
            self.pacer.falls()
        );
    }

    /// The player's text size (Dynamic Type) as a multiple of the designed size.
    pub fn set_text_scale(&mut self, scale: f32) {
        let scale = scale.clamp(0.5, 4.0);
        self.input.host.text_percent = (scale * 100.0).round() as u16;
        self.woken();
        let existing =
            self.session.world.view::<velay_core::UiSettings>().iter().next().map(|(e, s)| (e, s.text_scale));
        let op = match existing {
            Some((_, now)) if now == scale => return,
            Some((e, _)) => {
                serde_json::json!({"op": "patch", "entity": e, "component": "UiSettings", "value": {"text_scale": scale}})
            }
            None => {
                serde_json::json!({"op": "spawn", "name": "ui_settings", "components": {"UiSettings": {"text_scale": scale}}})
            }
        };
        // Through ops, not a direct write: the setting is then in the recording and replays.
        match serde_json::from_value::<velay_core::Op>(op) {
            Ok(op) => {
                if let Err(e) = self.session.host_ops(&[op]) {
                    log::warn!("couldn't apply the text size: {e:#}");
                }
            }
            Err(e) => log::warn!("couldn't build the text size op: {e}"),
        }
    }

    /// Turns a scrolling page for a screen reader (`velay_ui::page_scroll`). False when nothing on
    /// screen can move that way.
    pub fn accessibility_scroll(&mut self, toward: [f32; 2]) -> bool {
        self.woken();
        let screen = self.input.screen;
        let layout = velay_sim::ui_layout(&mut self.session.world, [screen.0, screen.1]);
        let Some((e, to)) = velay_ui::page_scroll(&self.session.world, &layout, toward) else { return false };
        // Through ops, as the text size is, so a recording replays it.
        let op = serde_json::json!({"op": "patch", "entity": e, "component": "UiScroll", "value": {"offset": to}});
        match serde_json::from_value::<velay_core::Op>(op).map(|op| self.session.host_ops(&[op])) {
            Ok(Ok(_)) => true,
            Ok(Err(err)) => {
                log::warn!("couldn't turn the page: {err:#}");
                false
            }
            Err(err) => {
                log::warn!("couldn't build the page turn's op: {err}");
                false
            }
        }
    }

    /// The player chose `action` from a button's screen reader actions (`UiButton::choices`). The
    /// button is found by what it offers now: the reader may hold one from before the screen was
    /// last rebuilt. False when nothing on screen offers it any more.
    pub fn accessibility_choose(&mut self, action: &str) -> bool {
        self.woken();
        let Some(entity) = offering(&self.session.world, action) else { return false };
        // Through ops, so a recording replays it.
        let op =
            serde_json::json!({"op": "patch", "entity": entity, "component": "UiButton", "value": {"chosen": action}});
        match serde_json::from_value::<velay_core::Op>(op).map(|op| self.session.host_ops(&[op])) {
            Ok(Ok(())) => return true,
            Ok(Err(err)) => log::warn!("couldn't take the screen reader's choice: {err:#}"),
            Err(err) => log::warn!("couldn't build the screen reader's choice: {err}"),
        }
        false
    }

    /// The VoiceOver tree of the screen UI as JSON:
    /// `[{entity, label, role, frame, enabled, selected, choices: [{label, action}]}]` in points
    /// (pixels divided by `scale`).
    pub fn accessibility(&mut self, scale: f32) -> *const c_char {
        let screen = self.input.screen;
        let layout = velay_sim::ui_layout(&mut self.session.world, [screen.0, screen.1]);
        let s = scale.max(1.0);
        let tree: Vec<serde_json::Value> = velay_ui::accessibility(&self.session.world, &layout)
            .into_iter()
            .map(|a| {
                serde_json::json!({"entity": a.entity, "label": a.label, "role": a.role, "enabled": a.enabled,
                "selected": a.selected, "choices": a.choices,
                "frame": [a.frame[0] / s, a.frame[1] / s, a.frame[2] / s, a.frame[3] / s]})
            })
            .collect();
        self.a11y_out = std::ffi::CString::new(serde_json::Value::Array(tree).to_string()).unwrap_or_default();
        self.a11y_out.as_ptr()
    }

    /// The drawable is now `width`×`height` pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.input.screen = (width as f32, height as f32);
        self.screen.resize(width, height);
    }

    /// A touch in pixels.
    pub fn touch(&mut self, phase: TouchPhase, id: u64, x: f32, y: f32) {
        self.woken();
        self.input.touch(phase, id, x, y);
    }

    /// The player did something: the full rate comes back now, before the frame that answers
    /// it, and rest waits its time again.
    fn woken(&mut self) {
        let now = self.clock.elapsed().as_secs_f64();
        self.rest.input(now);
        let changed = self.pacer.set_rest(None, now);
        self.apply_rate(changed);
    }

    /// Advances the game by wall-clock time without drawing the window (the immersive space
    /// draws the eyes itself).
    pub fn tick(&mut self) {
        let input = &mut self.input;
        self.session.advance_with(|| input.next_tick());
    }

    /// Draws one eye of the immersive space into the compositor's texture. `eye` is the eye's
    /// pose in the headset's tracking space (column-major, device anchor × view transform);
    /// `tangents` are the frustum's left, right, top and bottom tangents as visionOS gives them
    /// (all positive).
    ///
    /// # Safety
    /// `texture` is the drawable's live `MTLTexture` of `w`×`h` in `pixel_format`.
    pub unsafe fn render_eye(
        &mut self,
        texture: *mut c_void,
        eye: [f32; 16],
        tangents: [f32; 4],
        size: (u32, u32),
        pixel_format: u32,
    ) -> Result<()> {
        let format = super::metal_eye::format_from_mtl(pixel_format)
            .with_context(|| format!("unsupported compositor colour format {pixel_format}"))?;
        let world = &self.session.world;
        let (origin, yaw) = *self.rig.get_or_insert_with(|| {
            let cam = velay_render::View::for_world(world);
            let fwd = cam.rotation * glam::Vec3::NEG_Z;
            (cam.eye, (-fwd.x).atan2(-fwd.z))
        });
        let m = glam::Mat4::from_cols_array(&eye);
        let (_, rot, pos) = m.to_scale_rotation_translation();
        let r = glam::Quat::from_rotation_y(yaw);
        let cam = velay_render::View::for_world(world);
        let view = velay_render::View::from_tangents(
            origin + r * pos,
            r * rot,
            [-tangents[0], tangents[1], tangents[2], -tangents[3]],
            cam.near.max(0.01),
            cam.far,
        );
        // SAFETY: forwarded caller guarantee.
        unsafe {
            super::metal_eye::render_into(
                &self.screen.gpu,
                &mut self.screen.renderer,
                world,
                &view,
                texture,
                size.0,
                size.1,
                format,
            )?;
        }
        Ok(())
    }

    /// The game's store and cloud save requests since the last call, as JSON for the host.
    pub fn store_take(&mut self) -> *const c_char {
        let json = self.session.store_channel().map(|c| c.take_requests()).unwrap_or_else(|| "[]".into());
        self.store_out = std::ffi::CString::new(json).unwrap_or_default();
        self.store_out.as_ptr()
    }

    /// Results from the host's store (StoreKit) or cloud (iCloud), as JSON.
    pub fn store_result(&mut self, json: &str) {
        if let Some(c) = self.session.store_channel() {
            c.push_json(json);
        }
    }
}

/// The button that offers `action` to a screen reader now.
fn offering(world: &velay_core::World, action: &str) -> Option<velay_core::EntityId> {
    let buttons = world.view::<velay_core::UiButton>();
    buttons.iter().find(|(_, b)| b.enabled && b.choices.iter().any(|c| c.action == action)).map(|(e, _)| e)
}

/// The host's requests for events after `since` (with `buttons`, a `ui_click` taps lightly; the game's own
/// `haptic` events carry a style), the words to say to a player with a screen reader (`announce {text}`),
/// the store's own request for a rating (`request_review {}`) and the pages the game asks to open (`open_url`),
/// what it copies and shares (`copy_text`, `share`), and the last
/// tick seen. An event already stamped with a tick after `now` (`emit_next`) waits for it, as others
/// may still happen on that tick.
pub fn haptic_requests(ev: &velay_sim::Events, since: u64, now: u64, buttons: bool) -> (Vec<serde_json::Value>, u64) {
    let mut taps = Vec::new();
    let mut last = since;
    for e in ev.since(since + 1).filter(|e| e.tick <= now) {
        last = last.max(e.tick);
        match e.kind.as_str() {
            "ui_click" if buttons => taps.push(serde_json::json!({"type": "haptic", "style": "light"})),
            "haptic" => {
                let mut tap =
                    serde_json::json!({"type": "haptic", "style": e.data["style"].as_str().unwrap_or("medium")});
                if let Some(intensity) = e.data["intensity"].as_f64() {
                    tap["intensity"] = serde_json::json!(intensity.clamp(0.0, 1.0));
                }
                taps.push(tap);
            }
            "announce" => {
                if let Some(text) = e.data["text"].as_str().filter(|t| !t.is_empty()) {
                    taps.push(serde_json::json!({"type": "announce", "text": text}));
                }
            }
            "request_review" => taps.push(serde_json::json!({"type": "request_review"})),
            "open_url" => {
                if let Some(velay_core::HostRequest::OpenUrl(url)) =
                    velay_core::HostRequest::from_event(&e.kind, &e.data)
                    && velay_core::is_web_url(&url)
                {
                    taps.push(serde_json::json!({"type": "open_url", "url": url}));
                }
            }
            "copy_text" | "share" | "invite" => match velay_core::HostRequest::from_event(&e.kind, &e.data) {
                Some(velay_core::HostRequest::CopyText(text)) => {
                    taps.push(serde_json::json!({"type": "copy_text", "text": text}));
                }
                // An invite goes by the system's share sheet, where the player's friends are.
                Some(
                    velay_core::HostRequest::Share { text, url } | velay_core::HostRequest::Invite { text, url, .. },
                ) => {
                    taps.push(serde_json::json!({"type": "share", "text": text, "url": url}));
                }
                _ => {}
            },
            _ => {}
        }
    }
    (taps, last)
}

/// Makes a panic in the host's calls say what it was. A panic can't unwind out of a C entry, so
/// it aborted at the entry with its message on stderr, which an iOS app has nowhere to show: a
/// crash report then named only `velay_embed_frame`. Now the message, where it was raised and a
/// backtrace are written to `Library/Caches/velay-panic.txt` in the app's container (read it
/// with `xcrun devicectl device copy from --domain-type appDataContainer`) and to the log, and
/// the hook aborts there, so the crash report's stack is the one that raised it.
fn keep_panics() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let what = info
                .payload()
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| info.payload().downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "(no message)".into());
            let at = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
            let when =
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let trace = std::backtrace::Backtrace::force_capture();
            let text = format!("panic at {at} (unix time {when}): {what}\n{trace}\n\n");
            log::error!("panic at {at}: {what}");
            if let Ok(home) = std::env::var("HOME") {
                let path = Path::new(&home).join("Library/Caches/velay-panic.txt");
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                    let _ = f.write_all(text.as_bytes());
                    let _ = f.sync_all();
                }
            }
            default(info);
            std::process::abort();
        }));
    });
}

/// C entry: see [`Embedded::create`]. Returns null (and logs) on failure.
///
/// # Safety
/// `bundle_dir` is NUL-terminated UTF-8; `layer` is a live `CAMetalLayer`.
pub unsafe fn create_raw(
    game: Game,
    bundle_dir: *const c_char,
    layer: *mut c_void,
    width: u32,
    height: u32,
) -> *mut c_void {
    super::init_logging();
    keep_panics();
    if bundle_dir.is_null() || layer.is_null() {
        log::error!("velay_embed_create: null bundle_dir or layer");
        return std::ptr::null_mut();
    }
    // SAFETY: checked non-null; the caller passes a NUL-terminated string.
    let dir = unsafe { CStr::from_ptr(bundle_dir) }.to_string_lossy().into_owned();
    // SAFETY: forwarded caller guarantee.
    match unsafe { Embedded::create(game, Path::new(&dir), layer, width, height) } {
        Ok(e) => Box::into_raw(Box::new(e)).cast(),
        Err(e) => {
            log::error!("velay_embed_create: {e:#}");
            velay_core::stderr_line(format_args!("velay: {e:#}"));
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `h` is null or a live handle from [`create_raw`].
unsafe fn with<F: FnOnce(&mut Embedded)>(h: *mut c_void, f: F) {
    // SAFETY: caller guarantee; null is ignored.
    if let Some(e) = unsafe { h.cast::<Embedded>().as_mut() } {
        f(e)
    }
}

/// C entry: [`Embedded::frame`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn frame_raw(h: *mut c_void) {
    unsafe { with(h, |e| e.frame()) }
}

/// C entry: [`Embedded::resize`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn resize_raw(h: *mut c_void, width: u32, height: u32) {
    unsafe { with(h, |e| e.resize(width, height)) }
}

/// C entry: [`Embedded::touch`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn touch_raw(h: *mut c_void, phase: u32, id: u64, x: f32, y: f32) {
    unsafe { with(h, |e| e.touch(TouchPhase::from_u32(phase), id, x, y)) }
}

/// C entry: [`Embedded::hover`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn hover_raw(h: *mut c_void, kind: u32, phase: i32, x: f32, y: f32) {
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| e.hover(kind, phase, x, y)) }
}

/// C entry: [`Embedded::scroll`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn scroll_raw(h: *mut c_void, kind: u32, at: [f32; 2], by: [f32; 2]) {
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| e.scroll(kind, at, by)) }
}

/// C entry: [`Embedded::key`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn key_raw(h: *mut c_void, usage: u32, down: bool) {
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| e.key(usage, down)) }
}

/// C entry: [`Embedded::set_active`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn set_active_raw(h: *mut c_void, active: bool) {
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| e.set_active(active)) }
}

/// C entry: [`Embedded::set_accessibility`].
///
/// # Safety
/// As for [`frame_raw`].
pub unsafe fn set_accessibility_raw(h: *mut c_void, reduce_motion: bool, screen_reader: bool) {
    unsafe { with(h, |e| e.set_accessibility(reduce_motion, screen_reader)) }
}

/// C entry: [`Embedded::pen_tap`].
///
/// # Safety
/// As for [`frame_raw`].
pub unsafe fn pen_tap_raw(h: *mut c_void) {
    unsafe { with(h, |e| e.pen_tap()) }
}

/// C entry: [`Embedded::set_fold`].
///
/// # Safety
/// As for [`frame_raw`].
pub unsafe fn set_fold_raw(h: *mut c_void, x: f32, y: f32, width: f32, height: f32) {
    unsafe { with(h, |e| e.set_fold(x, y, width, height)) }
}

/// C entry: [`Embedded::set_points`].
///
/// # Safety
/// As for [`frame_raw`].
pub unsafe fn set_points_raw(h: *mut c_void, width: f32, height: f32) {
    unsafe { with(h, |e| e.set_points(width, height)) }
}

/// C entry: [`Embedded::set_safe_area`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn set_safe_area_raw(h: *mut c_void, top: f32, right: f32, bottom: f32, left: f32) {
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| e.set_safe_area(top, right, bottom, left)) }
}

/// C entry: [`Embedded::set_max_fps`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn set_max_fps_raw(h: *mut c_void, hz: f32) {
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| e.set_max_fps(hz)) }
}

/// C entry: [`Embedded::set_thermal`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn set_thermal_raw(h: *mut c_void, state: u32) {
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| e.set_thermal(state)) }
}

/// C entry: [`Embedded::frame_rate`]; 60 for a null handle.
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn frame_rate_raw(h: *mut c_void) -> f32 {
    if h.is_null() {
        return super::pace::BASE_HZ;
    }
    // SAFETY: caller guarantee.
    unsafe { (*(h as *mut Embedded)).frame_rate() }
}

/// C entry: [`Embedded::set_text_scale`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn set_text_scale_raw(h: *mut c_void, scale: f32) {
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| e.set_text_scale(scale)) }
}

/// C entry: [`Embedded::accessibility_scroll`]. 1 when a page turned.
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn accessibility_scroll_raw(h: *mut c_void, x: f32, y: f32) -> u32 {
    // SAFETY: caller guarantee; null is ignored.
    match unsafe { h.cast::<Embedded>().as_mut() } {
        Some(e) => e.accessibility_scroll([x, y]) as u32,
        None => 0,
    }
}

/// C entry: [`Embedded::accessibility_choose`].
///
/// # Safety
/// `h` is null or a live handle; `action` is null or a NUL-terminated string.
pub unsafe fn accessibility_choose_raw(h: *mut c_void, action: *const c_char) -> u32 {
    if action.is_null() {
        return 0;
    }
    // SAFETY: caller guarantee.
    let action = unsafe { std::ffi::CStr::from_ptr(action) }.to_string_lossy();
    let mut took = false;
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| took = e.accessibility_choose(&action)) };
    took as u32
}

/// C entry: [`Embedded::accessibility`]. The string stays valid until the next call.
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn accessibility_raw(h: *mut c_void, scale: f32) -> *const c_char {
    // SAFETY: caller guarantee; null is ignored.
    match unsafe { h.cast::<Embedded>().as_mut() } {
        Some(e) => e.accessibility(scale),
        None => c"[]".as_ptr(),
    }
}

/// C entry: [`Embedded::tick`].
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn tick_raw(h: *mut c_void) {
    // SAFETY: caller guarantee; null is ignored.
    unsafe { with(h, |e| e.tick()) }
}

/// C entry: [`Embedded::render_eye`]. Returns 0, or -1 (and logs) on failure.
///
/// # Safety
/// `h` is null or a live handle; `eye` points at 16 floats; `texture` as for `render_eye`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn render_eye_raw(
    h: *mut c_void,
    texture: *mut c_void,
    eye: *const f32,
    tangents: [f32; 4],
    width: u32,
    height: u32,
    pixel_format: u32,
) -> i32 {
    if eye.is_null() || texture.is_null() {
        return -1;
    }
    // SAFETY: the caller passes 16 floats.
    let m: [f32; 16] = unsafe { std::ptr::read(eye.cast::<[f32; 16]>()) };
    let mut code = -1;
    // SAFETY: forwarded caller guarantee.
    unsafe {
        with(h, |e| match e.render_eye(texture, m, tangents, (width, height), pixel_format) {
            Ok(()) => code = 0,
            Err(err) => log::error!("velay_embed_render_eye: {err:#}"),
        })
    };
    code
}

/// C entry: [`Embedded::store_take`]. The string stays valid until the next call.
///
/// # Safety
/// `h` is null or a live handle.
pub unsafe fn store_take_raw(h: *mut c_void) -> *const c_char {
    // SAFETY: caller guarantee; null is ignored.
    match unsafe { h.cast::<Embedded>().as_mut() } {
        Some(e) => e.store_take(),
        None => c"[]".as_ptr(),
    }
}

/// C entry: [`Embedded::store_result`].
///
/// # Safety
/// `h` is null or a live handle; `json` is null or NUL-terminated.
pub unsafe fn store_result_raw(h: *mut c_void, json: *const c_char) {
    if json.is_null() {
        return;
    }
    // SAFETY: checked non-null; the caller passes a NUL-terminated string.
    let text = unsafe { CStr::from_ptr(json) }.to_string_lossy().into_owned();
    // SAFETY: forwarded caller guarantee.
    unsafe { with(h, |e| e.store_result(&text)) }
}

/// C entry: frees the game.
///
/// # Safety
/// `h` is null or a live handle, not used afterwards.
pub unsafe fn destroy_raw(h: *mut c_void) {
    if !h.is_null() {
        // SAFETY: caller guarantee; the box came from `create_raw`.
        drop(unsafe { Box::from_raw(h.cast::<Embedded>()) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_screen_readers_choice_finds_its_button_after_a_rebuild() {
        use velay_core::{UiButton, UiChoice, World};
        let copy = UiChoice { label: "Copy".into(), action: "copy:3".into() };
        let button = |enabled| UiButton { enabled, choices: vec![copy.clone()], ..Default::default() };
        let mut w = World::new();
        let old = w.spawn();
        w.insert(old, button(true));
        assert_eq!(offering(&w, "copy:3"), Some(old));
        // The screen was built again: another button offers it now.
        w.despawn(old);
        let new = w.spawn();
        w.insert(new, button(true));
        assert_eq!(offering(&w, "copy:3"), Some(new));
        assert_eq!(offering(&w, "copy:4"), None);
        w.insert(new, button(false));
        assert_eq!(offering(&w, "copy:3"), None, "not while it is off");
    }

    #[test]
    fn clicks_tap_the_haptics_once() {
        let mut ev = velay_sim::Events::default();
        let at = |tick, kind: &str, data| velay_sim::Event { tick, kind: kind.into(), entity: None, name: None, data };
        ev.events.push_back(at(3, "ui_click", serde_json::json!({"action": "play"})));
        ev.events.push_back(at(4, "tap", serde_json::Value::Null));
        ev.events.push_back(at(5, "haptic", serde_json::json!({"style": "heavy"})));
        ev.events.push_back(at(5, "haptic", serde_json::json!({"style": "soft", "intensity": 0.7})));
        ev.events.push_back(at(5, "announce", serde_json::json!({"text": "Level complete"})));
        ev.events.push_back(at(5, "announce", serde_json::json!({"text": ""})));
        ev.events.push_back(at(5, "request_review", serde_json::json!({})));
        ev.events.push_back(at(5, "open_url", serde_json::json!({"url": "https://velay.dev"})));
        ev.events.push_back(at(5, "open_url", serde_json::json!({"url": "file:///etc/passwd"})));
        ev.events.push_back(at(5, "copy_text", serde_json::json!({"text": "K7QM"})));
        ev.events.push_back(at(5, "share", serde_json::json!({"text": "Join me:", "url": "https://velay.dev"})));
        let (taps, last) = haptic_requests(&ev, 0, 5, true);
        assert_eq!(
            taps,
            vec![
                serde_json::json!({"type": "haptic", "style": "light"}),
                serde_json::json!({"type": "haptic", "style": "heavy"}),
                serde_json::json!({"type": "haptic", "style": "soft", "intensity": 0.7}),
                serde_json::json!({"type": "announce", "text": "Level complete"}),
                serde_json::json!({"type": "request_review"}),
                serde_json::json!({"type": "open_url", "url": "https://velay.dev"}),
                serde_json::json!({"type": "copy_text", "text": "K7QM"}),
                serde_json::json!({"type": "share", "text": "Join me:", "url": "https://velay.dev"})
            ]
        );
        assert_eq!(last, 5);
        assert!(haptic_requests(&ev, last, 5, true).0.is_empty(), "each event taps once");
        // One stamped for the next tick waits for it, and what else happens on that tick isn't missed.
        ev.events.push_back(at(6, "ui_click", serde_json::json!({"action": "reward"})));
        let (none, last) = haptic_requests(&ev, last, 5, true);
        assert!(none.is_empty());
        ev.events.push_back(at(6, "announce", serde_json::json!({"text": "Badge earned"})));
        let (both, _) = haptic_requests(&ev, last, 6, true);
        assert_eq!(both.len(), 2, "{both:?}");
        ev.events.truncate(ev.events.len() - 2);
        assert_eq!(haptic_requests(&ev, 0, 5, false).0, taps[1..], "without the buttons' taps, only the game's own");
    }
}
