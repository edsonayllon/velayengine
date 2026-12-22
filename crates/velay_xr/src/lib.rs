//! Velay XR: runs a game in an OpenXR session (Meta Quest, PC VR) on Vulkan.
//!
//! The session is set up the way OpenXR's Vulkan path requires — the runtime creates the
//! Vulkan instance and device (`XR_KHR_vulkan_enable2`) — and those raw handles are wrapped
//! into a wgpu device through wgpu-hal, so the ordinary [`velay_render::Renderer`] draws
//! each eye into the OpenXR swapchain with `Renderer::render`. Nothing XR-specific leaks into
//! the renderer or the game.
//!
//! Per frame: wait → begin → sync actions → [`XrApp::update`] (the game ticks with controller
//! [`Input`]) → locate views → render left and right eye into array layers 0 and 1 →
//! release → end with a projection layer.
//!
//! The rig: the player stands where the world's active camera is (yaw only, so the horizon
//! stays level), in the `LOCAL` reference space, so head tracking moves the view from there.
//!
//! visionOS immersive rendering is a different path (CompositorServices from Swift); see
//! `docs/export.md`.

pub mod controls;
pub mod rig;

#[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
mod hands;
#[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
mod models;
#[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
mod room_blur;
#[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
mod session;

use velay_core::{Input, World};

/// What the XR loop needs from the game.
pub trait XrApp {
    /// Advance the game with this frame's controller input (called once per XR frame). Run
    /// exactly one tick here: the input's pointer edges (a trigger's `down` and `up`) are set for
    /// this frame only, so a frame that ran no tick would lose them and one that ran two would
    /// press twice.
    fn update(&mut self, input: Input);
    /// The display's refresh rate (Hz), when the session starts and whenever it changes:
    /// frames, and so ticks, come this often. Does nothing by default.
    fn refresh_rate(&mut self, _hz: f32) {}
    /// The headset came off or the app is leaving, after the last tick (`true`), or the player is
    /// back (`false`). No tick runs in between, so what plays by itself, sound above all, is
    /// stopped here. Does nothing by default.
    fn away(&mut self, _away: bool) {}
    /// What the game asked of its host on the tick `update` just ran (`HostRequest`). The XR
    /// loop answers `rumble` on the controllers (its `hand`, or both). None by default.
    fn host_requests(&mut self) -> Vec<velay_core::HostRequest> {
        Vec::new()
    }
    /// The world to draw.
    fn world(&self) -> &World;
    /// Called after each frame is drawn (both eyes), with the renderer that drew it: dev builds
    /// log its CPU and GPU times. Does nothing by default.
    fn rendered(&mut self, _renderer: &mut velay_render::Renderer) {}
    /// Handles the platform's own events, once every turn of the loop, also while the session
    /// waits to start. On Android this must drain the activity's lifecycle events: the Java side
    /// waits for the app thread to take each one (start, resume, window created), so until it
    /// does the activity never becomes ready and the runtime holds the session at `IDLE`.
    /// Returns false when the platform is closing the app, which ends the session.
    fn pump(&mut self) -> bool {
        true
    }
}

/// Session settings.
pub struct XrOptions {
    /// Shown by the runtime (≤ 127 bytes).
    pub app_name: String,
    /// Folder project asset paths resolve against.
    pub asset_root: Option<std::path::PathBuf>,
    /// Android only: the `JavaVM*` (from `AndroidApp::vm_as_ptr`); null elsewhere.
    pub android_vm: *mut std::ffi::c_void,
    /// Android only: the activity `jobject` (from `AndroidApp::activity_as_ptr`); null elsewhere.
    pub android_activity: *mut std::ffi::c_void,
    /// Android API level (wgpu applies driver workarounds by it); 0 elsewhere.
    pub android_sdk_version: u32,
    /// The display refresh rate to ask for, in Hz (Quest offers 72, 80, 90 and 120); the
    /// fastest offered rate up to it is used. Default 90.
    pub refresh_hz: Option<f32>,
    /// Whether the game's files can change while it runs (`Renderer::set_watch_files`): on for
    /// a development build's hot reload, off for a shipped one. Default on.
    pub watch_files: bool,
}

impl XrOptions {
    /// Options for a desktop OpenXR runtime (SteamVR, Monado, Oculus PC).
    pub fn desktop(app_name: impl Into<String>) -> XrOptions {
        XrOptions {
            app_name: app_name.into(),
            asset_root: None,
            android_vm: std::ptr::null_mut(),
            android_activity: std::ptr::null_mut(),
            android_sdk_version: 0,
            refresh_hz: None,
            watch_files: true,
        }
    }
}

/// Runs `app` in an OpenXR session until the runtime ends it (the user quits from the
/// system menu) or an error occurs.
pub fn run(app: &mut dyn XrApp, opts: XrOptions) -> anyhow::Result<()> {
    #[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
    {
        session::run(app, opts)
    }
    #[cfg(not(any(target_os = "android", target_os = "linux", target_os = "windows")))]
    {
        let _ = (app, opts);
        anyhow::bail!("OpenXR needs Vulkan (Android/Quest, Linux or Windows); this platform has neither")
    }
}
