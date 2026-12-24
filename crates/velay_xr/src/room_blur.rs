//! The room out of focus ([`velay_core::RoomBlur`]): the headset's passthrough camera, stitched
//! into a panorama around the head, blurred, and laid between the room and the game as an
//! equirect composition layer whose alpha is 0 around the point of focus and rises away from it.
//!
//! The runtime composites the real room itself, so its pixels never reach the game; the blur is
//! drawn from the Passthrough Camera API instead (Quest 3 and 3S, Horizon OS 74+, the
//! `horizonos.permission.HEADSET_CAMERA` permission). The camera's frames are late (tens of
//! milliseconds) and come at 30 Hz from a lens a few centimetres from the eyes, none of which a
//! heavy blur shows: each frame is placed with the head's pose at the moment it was taken, and
//! the runtime keeps the layer locked to the world at the display's rate.
//!
//! The work (reading the camera, stitching, blurring) runs on a thread of its own; the session
//! only copies a finished panorama into the layer's swapchain when one is ready.
//!
//! Tuning while it is a prototype: `room_blur.json` in the app's external files folder
//! (`/sdcard/Android/data/<package>/files/`), read again every second; see [`Tuning`].

use glam::{Quat, Vec3};
use openxr as xr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use velay_render::Gpu;
use velay_render::wgpu::{self, hal};

/// The panorama's size: 360° by 180°, about 0.7° a texel, fine enough that the blur can start
/// from almost sharp next to the focus (the runtime filters it up).
const W: usize = 512;
const H: usize = 256;
/// The camera stream. The smallest square one, so the lens's intrinsics (given for the full
/// 1728² sensor) scale without guessing at a crop.
const CAM_SIZE: i32 = 1280;
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
const SENSOR_SIZE: f32 = 1728.0;
/// The room is taken to stand this far from the head: where a texel's ray meets it is what the
/// camera, a few centimetres off, is asked for. The layer has the same radius.
const ROOM_RADIUS: f32 = 2.0;
/// The panorama starts again when the head has moved this far from its centre.
const RECENTRE: f32 = 0.35;

/// Knobs for trying the look on the headset, read from `room_blur.json`.
#[derive(Clone, Debug)]
pub struct Tuning {
    /// How opaque the blurred room is at its most, 0..1.
    pub strength: f32,
    /// The blur at its strongest, far from the focus: the standard deviation, in degrees.
    pub blur_deg: f32,
    /// Sharp this far beyond the focus radius, in degrees (negative: nearer than its edge).
    pub margin_deg: f32,
    /// How far out the blur keeps growing, from none to `blur_deg`, in degrees.
    pub soft_deg: f32,
    /// The blurred room fades in over this many degrees where the blur starts.
    pub fade_deg: f32,
    /// Bright spots grow into discs, as out-of-focus lights do in a photo (0 off).
    pub bokeh: f32,
    /// The lens pose read as head-to-camera rather than camera-to-head.
    pub invert_pose: bool,
    /// The camera: "50" (left) or "51" (right).
    pub camera: String,
    /// How much of a new frame replaces the panorama, 0..1 (less is calmer, and slower).
    pub fresh: f32,
    /// Brightness and saturation of the blurred room, to match the runtime's passthrough.
    pub gain: f32,
    pub saturation: f32,
    /// Off: the layer isn't shown (the camera keeps running).
    pub off: bool,
    /// "wallpaper": the whole room blurred alike into a wash of its colours (`blur_deg`), clear
    /// only around the focus. "gradient": the blur grows with the angle from the focus.
    pub mode: String,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            strength: 1.0,
            blur_deg: 2.5,
            margin_deg: -90.0,
            soft_deg: 40.0,
            fade_deg: 6.0,
            bokeh: 0.0,
            invert_pose: false,
            camera: "50".into(),
            fresh: 0.7,
            gain: 1.0,
            saturation: 1.0,
            off: false,
            mode: "wallpaper".into(),
        }
    }
}

impl Tuning {
    fn path() -> Option<std::path::PathBuf> {
        let cmdline = std::fs::read("/proc/self/cmdline").ok()?;
        let package = String::from_utf8_lossy(cmdline.split(|b| *b == 0).next()?).into_owned();
        Some(format!("/sdcard/Android/data/{package}/files/room_blur.json").into())
    }

    fn load() -> Tuning {
        let mut t = Tuning::default();
        let Some(text) = Tuning::path().and_then(|p| std::fs::read_to_string(p).ok()) else { return t };
        let Ok(v) = serde_json_lite::parse(&text) else {
            log::warn!("room_blur.json: not JSON");
            return t;
        };
        let num =
            |k: &str, d: f32| v.iter().find(|(n, _)| n == k).and_then(|(_, x)| x.parse::<f32>().ok()).unwrap_or(d);
        let flag = |k: &str, d: bool| v.iter().find(|(n, _)| n == k).map(|(_, x)| x == "true").unwrap_or(d);
        t.strength = num("strength", t.strength);
        t.blur_deg = num("blur_deg", t.blur_deg);
        t.margin_deg = num("margin_deg", t.margin_deg);
        t.soft_deg = num("soft_deg", t.soft_deg);
        t.fade_deg = num("fade_deg", t.fade_deg);
        t.bokeh = num("bokeh", t.bokeh);
        t.fresh = num("fresh", t.fresh).clamp(0.05, 1.0);
        t.gain = num("gain", t.gain);
        t.saturation = num("saturation", t.saturation);
        t.invert_pose = flag("invert_pose", t.invert_pose);
        t.off = flag("off", t.off);
        if let Some((_, c)) = v.iter().find(|(n, _)| n == "camera") {
            t.camera = c.trim_matches('"').to_string();
        }
        if let Some((_, m)) = v.iter().find(|(n, _)| n == "mode") {
            t.mode = m.trim_matches('"').to_string();
        }
        t
    }
}

/// A flat JSON object of numbers, booleans and strings: all `room_blur.json` holds (velay_xr
/// has no JSON dependency of its own).
mod serde_json_lite {
    pub fn parse(text: &str) -> Result<Vec<(String, String)>, ()> {
        let body = text.trim().strip_prefix('{').and_then(|s| s.strip_suffix('}')).ok_or(())?;
        let mut out = Vec::new();
        for pair in body.split(',') {
            if pair.trim().is_empty() {
                continue;
            }
            let (k, v) = pair.split_once(':').ok_or(())?;
            out.push((k.trim().trim_matches('"').to_string(), v.trim().to_string()));
        }
        Ok(out)
    }
}

/// What the session and the worker share.
#[derive(Default)]
struct Shared {
    /// The point of focus in the tracking space and the radius kept sharp; `None`: no blur.
    focus: Option<(Vec3, f32)>,
    /// A finished panorama not yet copied into the layer, and the centre it was made around.
    ready: Option<(Vec<u8>, Vec3)>,
    /// The worker gave up (no camera, no permission): the session stops asking.
    failed: bool,
    off: bool,
}

/// The layer's swapchain: one RGBA8 image the size of the panorama.
struct Layer {
    handle: xr::Swapchain<xr::Vulkan>,
    textures: Vec<wgpu::Texture>,
    format: wgpu::TextureFormat,
    /// An image has been released, so the layer can be shown.
    has_image: bool,
}

/// The session's side of the room blur.
pub struct RoomBlur {
    /// The Android VM and activity, for the camera permission (null off Android).
    vm: *mut std::ffi::c_void,
    activity: *mut std::ffi::c_void,
    shared: Arc<Mutex<Shared>>,
    stop: Arc<AtomicBool>,
    started: bool,
    layer: Option<Layer>,
    /// The centre of the panorama the layer shows (tracking space).
    centre: Vec3,
    shown: bool,
}

impl Drop for RoomBlur {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl RoomBlur {
    pub fn new(vm: *mut std::ffi::c_void, activity: *mut std::ffi::c_void) -> RoomBlur {
        RoomBlur {
            vm,
            activity,
            shared: Arc::default(),
            stop: Arc::default(),
            started: false,
            layer: None,
            centre: Vec3::ZERO,
            shown: false,
        }
    }

    /// One frame: tells the worker where the focus is (`None` hides the blur), starts it the
    /// first time, and copies a finished panorama into the layer.
    pub fn frame(
        &mut self,
        focus: Option<(Vec3, f32)>,
        instance: &xr::Instance,
        session: &xr::Session<xr::Vulkan>,
        gpu: &Gpu,
        format: (u32, wgpu::TextureFormat),
    ) {
        let ready = {
            let mut s = self.shared.lock().unwrap();
            s.focus = focus;
            if s.failed {
                self.shown = false;
                return;
            }
            self.shown = focus.is_some() && !s.off;
            s.ready.take()
        };
        if focus.is_some() && !self.started {
            self.started = true;
            let android = permission::Android { vm: self.vm, activity: self.activity };
            start(instance.clone(), session.clone(), self.shared.clone(), self.stop.clone(), android);
        }
        let Some((rgba, centre)) = ready else { return };
        if self.layer.is_none() {
            match make_layer(session, gpu, format) {
                Ok(l) => self.layer = Some(l),
                Err(e) => {
                    log::warn!("room blur: no layer ({e})");
                    self.shared.lock().unwrap().failed = true;
                    return;
                }
            }
        }
        let layer = self.layer.as_mut().unwrap();
        if let Err(e) = upload(layer, gpu, &rgba) {
            log::warn!("room blur: upload failed ({e})");
            return;
        }
        layer.has_image = true;
        self.centre = centre;
    }

    /// The session isn't running (the headset is off, the app is in the background): the camera
    /// closes until frames come again.
    pub fn idle(&mut self) {
        self.shared.lock().unwrap().focus = None;
        self.shown = false;
    }

    /// The layer to put between the room and the game, when there is one to show.
    pub fn layer<'a>(&'a self, space: &'a xr::Space) -> Option<xr::CompositionLayerEquirect2KHR<'a, xr::Vulkan>> {
        let layer = self.layer.as_ref().filter(|l| l.has_image && self.shown)?;
        let rect = xr::Rect2Di {
            offset: xr::Offset2Di { x: 0, y: 0 },
            extent: xr::Extent2Di { width: W as i32, height: H as i32 },
        };
        let c = self.centre;
        Some(
            xr::CompositionLayerEquirect2KHR::new()
                .layer_flags(
                    xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA
                        | xr::CompositionLayerFlags::UNPREMULTIPLIED_ALPHA,
                )
                .space(space)
                .eye_visibility(xr::EyeVisibility::BOTH)
                .sub_image(xr::SwapchainSubImage::new().swapchain(&layer.handle).image_array_index(0).image_rect(rect))
                .pose(xr::Posef {
                    orientation: xr::Quaternionf { x: 0.0, y: 0.0, z: 0.0, w: 1.0 },
                    position: xr::Vector3f { x: c.x, y: c.y, z: c.z },
                })
                .radius(ROOM_RADIUS)
                .central_horizontal_angle(std::f32::consts::TAU)
                .upper_vertical_angle(std::f32::consts::FRAC_PI_2)
                .lower_vertical_angle(-std::f32::consts::FRAC_PI_2),
        )
    }
}

fn make_layer(
    session: &xr::Session<xr::Vulkan>,
    gpu: &Gpu,
    (vk_format, format): (u32, wgpu::TextureFormat),
) -> anyhow::Result<Layer> {
    use ash::vk::{self, Handle};
    let handle = session
        .create_swapchain(&xr::SwapchainCreateInfo {
            create_flags: xr::SwapchainCreateFlags::EMPTY,
            usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT | xr::SwapchainUsageFlags::TRANSFER_DST,
            format: vk_format,
            sample_count: 1,
            width: W as u32,
            height: H as u32,
            face_count: 1,
            array_size: 1,
            mip_count: 1,
        })
        .map_err(|e| anyhow::anyhow!("create swapchain: {e}"))?;
    let images = handle.enumerate_images().map_err(|e| anyhow::anyhow!("swapchain images: {e}"))?;
    let size = wgpu::Extent3d { width: W as u32, height: H as u32, depth_or_array_layers: 1 };
    let hal_device = unsafe { gpu.device.as_hal::<hal::api::Vulkan>() }.ok_or_else(|| anyhow::anyhow!("not Vulkan"))?;
    let mut textures = Vec::new();
    for raw in images {
        let hal_tex = unsafe {
            hal_device.texture_from_raw(
                vk::Image::from_raw(raw),
                &hal::TextureDescriptor {
                    label: Some("room blur"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUses::COLOR_TARGET | wgpu::TextureUses::COPY_DST,
                    memory_flags: hal::MemoryFlags::empty(),
                    view_formats: vec![],
                },
                None,
                hal::vulkan::TextureMemory::External,
            )
        };
        textures.push(unsafe {
            gpu.device.create_texture_from_hal::<hal::api::Vulkan>(
                hal_tex,
                &wgpu::TextureDescriptor {
                    label: Some("room blur"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::TextureUses::UNINITIALIZED,
            )
        });
    }
    let bgra = format == wgpu::TextureFormat::Bgra8UnormSrgb;
    log::info!("room blur: layer {W}x{H} {}", if bgra { "BGRA" } else { "RGBA" });
    Ok(Layer { handle, textures, format, has_image: false })
}

/// Copies `rgba` (in RGBA order) into the next swapchain image and hands it to the runtime. The
/// copy is followed by an empty render pass so the image is left as a colour attachment, the
/// layout OpenXR expects back.
fn upload(layer: &mut Layer, gpu: &Gpu, rgba: &[u8]) -> anyhow::Result<()> {
    let i = layer.handle.acquire_image().map_err(|e| anyhow::anyhow!("acquire: {e}"))? as usize;
    layer.handle.wait_image(xr::Duration::INFINITE).map_err(|e| anyhow::anyhow!("wait: {e}"))?;
    let texture = &layer.textures[i];
    let swapped;
    let bytes = if layer.format == wgpu::TextureFormat::Bgra8UnormSrgb {
        swapped = rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0], p[3]]).collect::<Vec<u8>>();
        &swapped[..]
    } else {
        rgba
    };
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W as u32 * 4), rows_per_image: Some(H as u32) },
        wgpu::Extent3d { width: W as u32, height: H as u32, depth_or_array_layers: 1 },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("room blur") });
    drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("room blur"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    }));
    gpu.queue.submit([enc.finish()]);
    layer.handle.release_image().map_err(|e| anyhow::anyhow!("release: {e}"))?;
    Ok(())
}

/// The worker: reads the camera, stitches each frame into the panorama, blurs it and hands it
/// over, until `stop`.
fn start(
    instance: xr::Instance,
    session: xr::Session<xr::Vulkan>,
    shared: Arc<Mutex<Shared>>,
    stop: Arc<AtomicBool>,
    android: permission::Android,
) {
    let spawned = std::thread::Builder::new().name("room blur".into()).spawn(move || {
        // The thread is made from the render thread's, and would share its high priority.
        permission::normal_priority();
        if let Err(e) = work(&instance, &session, &shared, &stop, &android) {
            log::warn!("room blur: off ({e})");
            shared.lock().unwrap().failed = true;
        }
    });
    if let Err(e) = spawned {
        log::warn!("room blur: no thread ({e})");
    }
}

/// The permissions the cameras need: Horizon OS's headset camera, and Android's camera.
const PERMISSIONS: [&str; 2] = ["horizonos.permission.HEADSET_CAMERA", "android.permission.CAMERA"];

fn work(
    instance: &xr::Instance,
    session: &xr::Session<xr::Vulkan>,
    shared: &Mutex<Shared>,
    stop: &AtomicBool,
    android: &permission::Android,
) -> anyhow::Result<()> {
    if instance.exts().khr_convert_timespec_time.is_none() {
        anyhow::bail!("the runtime has no XR_KHR_convert_timespec_time");
    }
    let local = session
        .create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY)
        .map_err(|e| anyhow::anyhow!("space: {e}"))?;
    let head = session
        .create_reference_space(xr::ReferenceSpaceType::VIEW, xr::Posef::IDENTITY)
        .map_err(|e| anyhow::anyhow!("space: {e}"))?;
    let mut tuning = Tuning::load();
    log::info!("room blur: {tuning:?}");
    let mut tuned = std::time::Instant::now();
    // Open only while a world wants the blur: the camera is closed again the moment it doesn't.
    let mut camera: Option<camera::Camera> = None;
    // The permission was asked for since the blur was last wanted (asked once each time).
    let mut asked = false;
    let mut retry = std::time::Instant::now();
    let mut pano = Pano::new();
    let mut logged_age = false;
    while !stop.load(Ordering::Relaxed) {
        if tuned.elapsed().as_secs_f32() > 1.0 {
            tuned = std::time::Instant::now();
            let t = Tuning::load();
            if t.camera != tuning.camera {
                camera = None;
                pano = Pano::new();
            }
            if format!("{t:?}") != format!("{tuning:?}") {
                log::info!("room blur: {t:?}");
            }
            tuning = t;
            shared.lock().unwrap().off = tuning.off;
        }
        let Some(focus) = shared.lock().unwrap().focus else {
            if camera.take().is_some() {
                log::info!("room blur: camera closed");
            }
            asked = false;
            std::thread::sleep(std::time::Duration::from_millis(50));
            continue;
        };
        if camera.is_none() {
            if retry > std::time::Instant::now() {
                std::thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }
            if !PERMISSIONS.iter().all(|p| android.granted(p)) {
                if !asked {
                    asked = true;
                    log::info!("room blur: asking for the headset's cameras");
                    android.request(&PERMISSIONS);
                }
                retry = std::time::Instant::now() + std::time::Duration::from_millis(500);
                continue;
            }
            match camera::Camera::open(&tuning.camera, CAM_SIZE) {
                Ok(c) => camera = Some(c),
                Err(e) => {
                    log::warn!("room blur: {e}");
                    retry = std::time::Instant::now() + std::time::Duration::from_secs(3);
                    continue;
                }
            }
        }
        let Some(frame) = camera.as_mut().unwrap().latest() else {
            std::thread::sleep(std::time::Duration::from_millis(4));
            continue;
        };
        // The head's pose when the frame was taken.
        let age_ns = camera::monotonic_ns() - frame.timestamp_ns;
        if !logged_age {
            logged_age = true;
            log::info!("room blur: frames arrive {:.1} ms after they're taken", age_ns as f64 * 1e-6);
        }
        let now = instance.now().map_err(|e| anyhow::anyhow!("now: {e}"))?;
        let age_ns = if (0..300_000_000).contains(&age_ns) { age_ns } else { 40_000_000 };
        let taken = xr::Time::from_nanos(now.as_nanos() - age_ns);
        let Ok(at) = head.locate(&local, taken) else { continue };
        if !at
            .location_flags
            .contains(xr::SpaceLocationFlags::ORIENTATION_VALID | xr::SpaceLocationFlags::POSITION_VALID)
        {
            continue;
        }
        let head_pos = Vec3::new(at.pose.position.x, at.pose.position.y, at.pose.position.z);
        let o = at.pose.orientation;
        let head_rot = Quat::from_xyzw(o.x, o.y, o.z, o.w);
        let lens_rot = if tuning.invert_pose { frame.lens_rotation.inverse() } else { frame.lens_rotation };
        let cam_pos = head_pos + head_rot * frame.lens_translation;
        let cam_rot = head_rot * lens_rot;
        pano.stitch(&frame, cam_pos, cam_rot, head_pos, &tuning);
        // (Off Android a frame has nothing to give back.)
        #[cfg_attr(not(target_os = "android"), allow(clippy::drop_non_drop))]
        drop(frame);
        let centre = pano.centre;
        let rgba = pano.finish(focus, &tuning);
        shared.lock().unwrap().ready = Some((rgba, centre));
    }
    Ok(())
}

#[cfg(target_os = "android")]
mod permission {
    //! Runtime permissions through the activity (JNI): whether one is granted, and asking for
    //! some (Horizon OS shows its prompt; the answer is read back by asking again).

    use jni_sys::{JNIEnv, JavaVM, jobject, jvalue};
    use std::ffi::{CString, c_int, c_void};

    unsafe extern "C" {
        fn setpriority(which: c_int, who: u32, prio: c_int) -> c_int;
        fn gettid() -> c_int;
    }

    /// This thread at the normal priority.
    pub fn normal_priority() {
        unsafe { setpriority(0, gettid() as u32, 0) };
    }

    pub struct Android {
        pub vm: *mut c_void,
        pub activity: *mut c_void,
    }
    // SAFETY: the VM pointer and the activity's global ref are valid on any thread that attaches.
    unsafe impl Send for Android {}

    impl Android {
        fn env(&self) -> Option<*mut JNIEnv> {
            if self.vm.is_null() || self.activity.is_null() {
                return None;
            }
            let vm: *mut JavaVM = self.vm.cast();
            let mut env: *mut c_void = std::ptr::null_mut();
            let f = unsafe { &**vm };
            let ok = unsafe { (f.AttachCurrentThread.unwrap())(vm, &mut env, std::ptr::null_mut()) } == 0;
            (ok && !env.is_null()).then_some(env.cast())
        }

        /// Whether `name` is granted (`Activity.checkSelfPermission`).
        pub fn granted(&self, name: &str) -> bool {
            let Some(env) = self.env() else { return false };
            let activity: jobject = self.activity.cast();
            unsafe {
                let f = &**env;
                let class = (f.GetObjectClass.unwrap())(env, activity);
                let (n, sig) =
                    (CString::new("checkSelfPermission").unwrap(), CString::new("(Ljava/lang/String;)I").unwrap());
                let check = (f.GetMethodID.unwrap())(env, class, n.as_ptr(), sig.as_ptr());
                let s = CString::new(name).unwrap();
                let arg = [jvalue { l: (f.NewStringUTF.unwrap())(env, s.as_ptr()) }];
                let r = (f.CallIntMethodA.unwrap())(env, activity, check, arg.as_ptr());
                if (f.ExceptionCheck.unwrap())(env) != 0 {
                    (f.ExceptionClear.unwrap())(env);
                    return false;
                }
                (f.DeleteLocalRef.unwrap())(env, arg[0].l);
                (f.DeleteLocalRef.unwrap())(env, class);
                r == 0
            }
        }

        /// Asks for `names` (`Activity.requestPermissions`): the system's prompt.
        pub fn request(&self, names: &[&str]) {
            let Some(env) = self.env() else { return };
            let activity: jobject = self.activity.cast();
            unsafe {
                let f = &**env;
                let string_class = (f.FindClass.unwrap())(env, CString::new("java/lang/String").unwrap().as_ptr());
                let array = (f.NewObjectArray.unwrap())(env, names.len() as i32, string_class, std::ptr::null_mut());
                for (i, name) in names.iter().enumerate() {
                    let s = CString::new(*name).unwrap();
                    let js = (f.NewStringUTF.unwrap())(env, s.as_ptr());
                    (f.SetObjectArrayElement.unwrap())(env, array, i as i32, js);
                    (f.DeleteLocalRef.unwrap())(env, js);
                }
                let class = (f.GetObjectClass.unwrap())(env, activity);
                let (n, sig) =
                    (CString::new("requestPermissions").unwrap(), CString::new("([Ljava/lang/String;I)V").unwrap());
                let request = (f.GetMethodID.unwrap())(env, class, n.as_ptr(), sig.as_ptr());
                let args = [jvalue { l: array }, jvalue { i: 7001 }];
                (f.CallVoidMethodA.unwrap())(env, activity, request, args.as_ptr());
                if (f.ExceptionCheck.unwrap())(env) != 0 {
                    (f.ExceptionDescribe.unwrap())(env);
                    (f.ExceptionClear.unwrap())(env);
                    log::warn!("room blur: couldn't ask for the cameras");
                }
                (f.DeleteLocalRef.unwrap())(env, array);
                (f.DeleteLocalRef.unwrap())(env, class);
            }
        }
    }
}

#[cfg(not(target_os = "android"))]
mod permission {
    //! Off Android there are no passthrough cameras to ask for.
    use std::ffi::c_void;

    pub fn normal_priority() {}

    #[allow(dead_code)]
    pub struct Android {
        pub vm: *mut c_void,
        pub activity: *mut c_void,
    }
    // SAFETY: never dereferenced off Android.
    unsafe impl Send for Android {}

    impl Android {
        pub fn granted(&self, _name: &str) -> bool {
            false
        }
        pub fn request(&self, _names: &[&str]) {}
    }
}

/// The room around the head, as the camera has seen it: linear colour and how sure each texel is.
struct Pano {
    centre: Vec3,
    started: bool,
    colour: Vec<[f32; 3]>,
    seen: Vec<f32>,
    /// Each texel's direction from the centre.
    dirs: Vec<Vec3>,
    to_linear: [f32; 256],
}

impl Pano {
    fn new() -> Pano {
        let mut dirs = Vec::with_capacity(W * H);
        for j in 0..H {
            for i in 0..W {
                dirs.push(texel_dir(i, j));
            }
        }
        let mut to_linear = [0.0; 256];
        for (i, v) in to_linear.iter_mut().enumerate() {
            *v = srgb_to_linear(i as f32 / 255.0);
        }
        Pano {
            centre: Vec3::ZERO,
            started: false,
            colour: vec![[0.0; 3]; W * H],
            seen: vec![0.0; W * H],
            dirs,
            to_linear,
        }
    }

    fn stitch(&mut self, frame: &camera::Frame, cam_pos: Vec3, cam_rot: Quat, head: Vec3, tuning: &Tuning) {
        if !self.started || head.distance(self.centre) > RECENTRE {
            self.started = true;
            self.centre = head;
            self.seen.iter_mut().for_each(|s| *s = 0.0);
        }
        let inv = cam_rot.inverse();
        let size = frame.width as f32;
        let edge = size * 0.06;
        // A texel covers about this many camera pixels: sample a small grid across it.
        let step = (frame.fx * (std::f32::consts::TAU / W as f32) / 3.0).max(1.0);
        for k in 0..W * H {
            let p = self.centre + self.dirs[k] * ROOM_RADIUS;
            let q = inv * (p - cam_pos);
            if q.z < 0.05 {
                continue;
            }
            let x = frame.fx * q.x / q.z + frame.cx;
            let y = frame.fy * q.y / q.z + frame.cy;
            if x < step || y < step || x >= size - step - 1.0 || y >= size - step - 1.0 {
                continue;
            }
            // Fade in from the frame's border, so frames meet without a seam.
            let border = x.min(y).min(size - x).min(size - y);
            let w = ((border - step) / edge).clamp(0.0, 1.0);
            if w <= 0.0 {
                continue;
            }
            let mut sum = [0.0f32; 3];
            for dy in [-1.0, 0.0, 1.0] {
                for dx in [-1.0, 0.0, 1.0] {
                    let c = frame.rgb((x + dx * step) as usize, (y + dy * step) as usize);
                    sum[0] += self.to_linear[c[0] as usize];
                    sum[1] += self.to_linear[c[1] as usize];
                    sum[2] += self.to_linear[c[2] as usize];
                }
            }
            let a = (tuning.fresh * w).max(if self.seen[k] < 0.01 { 1.0 } else { 0.0 });
            let c = &mut self.colour[k];
            for ch in 0..3 {
                c[ch] += (sum[ch] / 9.0 - c[ch]) * a;
            }
            self.seen[k] = self.seen[k].max(w);
        }
    }

    /// The blurred panorama with its alpha: clear around `focus`, opaque away from it.
    fn finish(&self, (focus, radius): (Vec3, f32), tuning: &Tuning) -> Vec<u8> {
        // Premultiplied by how sure each texel is, so unseen ones don't darken their neighbours.
        let mut buf: Vec<[f32; 4]> = (0..W * H)
            .map(|k| {
                let s = self.seen[k];
                let mut c = self.colour[k];
                if tuning.bokeh > 0.0 {
                    // Lights stand out from what's around them before the blur spreads them.
                    let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                    let boost = 1.0 + tuning.bokeh * ((l - 0.6).max(0.0) * 8.0);
                    c = c.map(|v| v * boost);
                }
                [c[0] * s, c[1] * s, c[2] * s, s]
            })
            .collect();
        // What the camera hasn't seen yet takes the colour of what's around it, so no part of
        // the room is left sharp until the head has turned that way.
        fill(&mut buf, W, H);
        let wallpaper = tuning.mode == "wallpaper";
        let texel_deg = 180.0 / H as f32;
        // Blur levels, each a box pass more than the last, so the blur can grow with the angle
        // from the focus: a texel mixes the two levels either side of the blur it wants.
        let mut levels: Vec<(f32, Vec<[f32; 4]>)> = vec![(0.0, if wallpaper { Vec::new() } else { buf.clone() })];
        let mut variance = 0.0f32;
        let mut r = 1usize;
        while levels.last().unwrap().0 < tuning.blur_deg && levels.len() < 8 {
            blur_rows(&mut buf, r);
            blur_cols(&mut buf, r);
            variance += (r * (r + 1)) as f32 / 3.0;
            let sigma = variance.sqrt() * texel_deg;
            if wallpaper {
                levels.last_mut().unwrap().0 = sigma;
            } else {
                levels.push((sigma, buf.clone()));
            }
            r = (r as f32 * 1.6).ceil() as usize;
        }
        if wallpaper {
            // One level, the whole blur: every texel takes it.
            levels[0].1 = buf;
        }
        let to_focus = focus - self.centre;
        let dist = to_focus.length().max(0.05);
        let axis = to_focus / dist;
        let clear = (radius / dist).min(1.0).asin() + tuning.margin_deg.to_radians();
        let soft = tuning.soft_deg.to_radians().max(1e-3);
        let fade = tuning.fade_deg.to_radians().max(1e-3);
        let mut out = vec![0u8; W * H * 4];
        for k in 0..W * H {
            let angle = self.dirs[k].dot(axis).clamp(-1.0, 1.0).acos();
            let t = ((angle - clear) / soft).clamp(0.0, 1.0);
            let want = tuning.blur_deg * t;
            let mut i = 0;
            while i + 2 < levels.len() && levels[i + 1].0 < want {
                i += 1;
            }
            let (lo, hi) = (&levels[i], &levels[(i + 1).min(levels.len() - 1)]);
            let f = if hi.0 > lo.0 { ((want - lo.0) / (hi.0 - lo.0)).clamp(0.0, 1.0) } else { 0.0 };
            let p: [f32; 4] = std::array::from_fn(|c| lo.1[k][c] + (hi.1[k][c] - lo.1[k][c]) * f);
            let [r, g, b, s] = p;
            let (mut rgb, cover) = if s > 1e-4 { ([r / s, g / s, b / s], s) } else { ([0.0; 3], 0.0) };
            let l = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            rgb = rgb.map(|v| ((l + (v - l) * tuning.saturation) * tuning.gain).max(0.0));
            let ramp = smoothstep(clear, clear + fade, angle);
            let alpha = tuning.strength * ramp * smoothstep(0.0, 0.5, cover);
            let o = &mut out[k * 4..k * 4 + 4];
            o[0] = (linear_to_srgb(rgb[0]) * 255.0 + 0.5) as u8;
            o[1] = (linear_to_srgb(rgb[1]) * 255.0 + 0.5) as u8;
            o[2] = (linear_to_srgb(rgb[2]) * 255.0 + 0.5) as u8;
            o[3] = (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        out
    }
}

/// Fills the texels the camera hasn't seen (weight below 1) from the coarser picture around
/// them (push-pull): `buf` is premultiplied by weight, and comes back with every weight 1.
fn fill(buf: &mut [[f32; 4]], w: usize, h: usize) {
    if w < 2 || h < 2 {
        let total = buf.iter().fold([0.0f32; 4], |a, p| std::array::from_fn(|c| a[c] + p[c]));
        let mean =
            if total[3] > 1e-6 { [total[0] / total[3], total[1] / total[3], total[2] / total[3]] } else { [0.05; 3] };
        for p in buf.iter_mut() {
            let a = (1.0 - p[3]).clamp(0.0, 1.0);
            *p = [p[0] + mean[0] * a, p[1] + mean[1] * a, p[2] + mean[2] * a, 1.0];
        }
        return;
    }
    let (w2, h2) = (w / 2, h / 2);
    let mut coarse = vec![[0.0f32; 4]; w2 * h2];
    for j in 0..h2 {
        for i in 0..w2 {
            let mut acc = [0.0f32; 4];
            for (dj, di) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let p = buf[(2 * j + dj) * w + 2 * i + di];
                for c in 0..4 {
                    acc[c] += p[c] * 0.25;
                }
            }
            coarse[j * w2 + i] = acc;
        }
    }
    fill(&mut coarse, w2, h2);
    for j in 0..h {
        for i in 0..w {
            let c = coarse[(j / 2).min(h2 - 1) * w2 + (i / 2).min(w2 - 1)];
            let p = &mut buf[j * w + i];
            let a = (1.0 - p[3]).clamp(0.0, 1.0);
            *p = [p[0] + c[0] * a, p[1] + c[1] * a, p[2] + c[2] * a, p[3] + a];
        }
    }
}

/// The direction a texel faces from the panorama's centre: the image's middle is straight ahead
/// (−Z), its left quarter −X, its top straight up (OpenXR's equirect layout).
fn texel_dir(i: usize, j: usize) -> Vec3 {
    let u = (i as f32 + 0.5) / W as f32;
    let v = (j as f32 + 0.5) / H as f32;
    let phi = (u - 0.5) * std::f32::consts::TAU;
    let e = (0.5 - v) * std::f32::consts::PI;
    Vec3::new(e.cos() * phi.sin(), e.sin(), -e.cos() * phi.cos())
}

/// A box blur along each row, wrapping around (the panorama is a full circle). Rows near the
/// poles are narrower in angle per texel, so their box widens to cover the same angle.
fn blur_rows(buf: &mut [[f32; 4]], r: usize) {
    let mut row = vec![[0.0f32; 4]; W];
    for j in 0..H {
        let e = (0.5 - (j as f32 + 0.5) / H as f32) * std::f32::consts::PI;
        let rx = ((r as f32 / e.cos().max(0.1)).round() as usize).min(W / 2 - 1);
        let line = &mut buf[j * W..(j + 1) * W];
        row.copy_from_slice(line);
        let n = (2 * rx + 1) as f32;
        let mut acc = [0.0f32; 4];
        for d in 0..=2 * rx {
            let p = row[(d + W - rx) % W];
            for c in 0..4 {
                acc[c] += p[c];
            }
        }
        for i in 0..W {
            line[i] = acc.map(|v| v / n);
            let add = row[(i + rx + 1) % W];
            let sub = row[(i + W - rx) % W];
            for c in 0..4 {
                acc[c] += add[c] - sub[c];
            }
        }
    }
}

/// A box blur down each column, the ends held (nothing is past the poles).
fn blur_cols(buf: &mut [[f32; 4]], r: usize) {
    let mut col = vec![[0.0f32; 4]; H];
    let n = (2 * r + 1) as f32;
    for i in 0..W {
        for j in 0..H {
            col[j] = buf[j * W + i];
        }
        let at = |j: isize| col[j.clamp(0, H as isize - 1) as usize];
        let mut acc = [0.0f32; 4];
        for d in -(r as isize)..=(r as isize) {
            let p = at(d);
            for c in 0..4 {
                acc[c] += p[c];
            }
        }
        for j in 0..H as isize {
            buf[j as usize * W + i] = acc.map(|v| v / n);
            let add = at(j + r as isize + 1);
            let sub = at(j - r as isize);
            for c in 0..4 {
                acc[c] += add[c] - sub[c];
            }
        }
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

#[cfg(target_os = "android")]
mod camera {
    //! The headset's passthrough cameras through the NDK's Camera2 and media APIs, loaded with
    //! `dlopen` so nothing links them when the room blur isn't used.

    use glam::{Quat, Vec3};
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::ptr::null_mut;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn clock_gettime(clock: c_int, ts: *mut [i64; 2]) -> c_int;
    }

    pub fn monotonic_ns() -> i64 {
        let mut ts = [0i64; 2];
        unsafe { clock_gettime(1, &mut ts) };
        ts[0] * 1_000_000_000 + ts[1]
    }

    type P = *mut c_void;

    #[repr(C)]
    struct DeviceCallbacks {
        context: P,
        on_disconnected: extern "C" fn(P, P),
        on_error: extern "C" fn(P, P, c_int),
    }
    #[repr(C)]
    struct SessionCallbacks {
        context: P,
        on_closed: extern "C" fn(P, P),
        on_ready: extern "C" fn(P, P),
        on_active: extern "C" fn(P, P),
    }
    #[repr(C)]
    struct ConstEntry {
        tag: u32,
        ty: u8,
        count: u32,
        data: *const c_void,
    }
    extern "C" fn on_disconnected(_: P, _: P) {
        log::warn!("room blur: camera disconnected");
    }
    extern "C" fn on_error(_: P, _: P, e: c_int) {
        log::warn!("room blur: camera error {e}");
    }
    extern "C" fn on_session(_: P, _: P) {}

    static DEVICE_CB: DeviceCallbacks = DeviceCallbacks { context: null_mut(), on_disconnected, on_error };
    static SESSION_CB: SessionCallbacks =
        SessionCallbacks { context: null_mut(), on_closed: on_session, on_ready: on_session, on_active: on_session };
    unsafe impl Sync for DeviceCallbacks {}
    unsafe impl Sync for SessionCallbacks {}

    struct Api {
        manager_create: unsafe extern "C" fn() -> P,
        manager_delete: unsafe extern "C" fn(P),
        manager_open: unsafe extern "C" fn(P, *const c_char, *const DeviceCallbacks, *mut P) -> c_int,
        manager_chars: unsafe extern "C" fn(P, *const c_char, *mut P) -> c_int,
        meta_entry: unsafe extern "C" fn(P, u32, *mut ConstEntry) -> c_int,
        meta_free: unsafe extern "C" fn(P),
        device_close: unsafe extern "C" fn(P) -> c_int,
        device_request: unsafe extern "C" fn(P, c_int, *mut P) -> c_int,
        device_session: unsafe extern "C" fn(P, P, *const SessionCallbacks, *mut P) -> c_int,
        container_create: unsafe extern "C" fn(*mut P) -> c_int,
        container_add: unsafe extern "C" fn(P, P) -> c_int,
        output_create: unsafe extern "C" fn(P, *mut P) -> c_int,
        target_create: unsafe extern "C" fn(P, *mut P) -> c_int,
        request_add_target: unsafe extern "C" fn(P, P) -> c_int,
        request_set_i32: unsafe extern "C" fn(P, u32, u32, *const i32) -> c_int,
        session_repeat: unsafe extern "C" fn(P, P, c_int, *mut P, *mut c_int) -> c_int,
        session_close: unsafe extern "C" fn(P),
        reader_new: unsafe extern "C" fn(i32, i32, i32, i32, *mut P) -> c_int,
        reader_window: unsafe extern "C" fn(P, *mut P) -> c_int,
        reader_latest: unsafe extern "C" fn(P, *mut P) -> c_int,
        reader_delete: unsafe extern "C" fn(P),
        image_timestamp: unsafe extern "C" fn(P, *mut i64) -> c_int,
        image_plane: unsafe extern "C" fn(P, c_int, *mut *mut u8, *mut c_int) -> c_int,
        image_row_stride: unsafe extern "C" fn(P, c_int, *mut i32) -> c_int,
        image_pixel_stride: unsafe extern "C" fn(P, c_int, *mut i32) -> c_int,
        image_delete: unsafe extern "C" fn(P),
    }

    #[allow(clippy::missing_transmute_annotations)]
    fn load() -> anyhow::Result<Api> {
        let open = |name: &str| {
            let c = CString::new(name).unwrap();
            let h = unsafe { dlopen(c.as_ptr(), 2) };
            if h.is_null() { Err(anyhow::anyhow!("can't load {name}")) } else { Ok(h) }
        };
        let cam = open("libcamera2ndk.so")?;
        let media = open("libmediandk.so")?;
        macro_rules! sym {
            ($lib:expr, $n:literal) => {{
                let s = CString::new($n).unwrap();
                let p = unsafe { dlsym($lib, s.as_ptr()) };
                anyhow::ensure!(!p.is_null(), "no {}", $n);
                unsafe { std::mem::transmute(p) }
            }};
        }
        Ok(Api {
            manager_create: sym!(cam, "ACameraManager_create"),
            manager_delete: sym!(cam, "ACameraManager_delete"),
            manager_open: sym!(cam, "ACameraManager_openCamera"),
            manager_chars: sym!(cam, "ACameraManager_getCameraCharacteristics"),
            meta_entry: sym!(cam, "ACameraMetadata_getConstEntry"),
            meta_free: sym!(cam, "ACameraMetadata_free"),
            device_close: sym!(cam, "ACameraDevice_close"),
            device_request: sym!(cam, "ACameraDevice_createCaptureRequest"),
            device_session: sym!(cam, "ACameraDevice_createCaptureSession"),
            container_create: sym!(cam, "ACaptureSessionOutputContainer_create"),
            container_add: sym!(cam, "ACaptureSessionOutputContainer_add"),
            output_create: sym!(cam, "ACaptureSessionOutput_create"),
            target_create: sym!(cam, "ACameraOutputTarget_create"),
            request_add_target: sym!(cam, "ACaptureRequest_addTarget"),
            request_set_i32: sym!(cam, "ACaptureRequest_setEntry_i32"),
            session_repeat: sym!(cam, "ACameraCaptureSession_setRepeatingRequest"),
            session_close: sym!(cam, "ACameraCaptureSession_close"),
            reader_new: sym!(media, "AImageReader_new"),
            reader_window: sym!(media, "AImageReader_getWindow"),
            reader_latest: sym!(media, "AImageReader_acquireLatestImage"),
            reader_delete: sym!(media, "AImageReader_delete"),
            image_timestamp: sym!(media, "AImage_getTimestamp"),
            image_plane: sym!(media, "AImage_getPlaneData"),
            image_row_stride: sym!(media, "AImage_getPlaneRowStride"),
            image_pixel_stride: sym!(media, "AImage_getPlanePixelStride"),
            image_delete: sym!(media, "AImage_delete"),
        })
    }

    const YUV_420_888: i32 = 0x23;
    const TEMPLATE_PREVIEW: c_int = 1;
    const LENS_POSE_ROTATION: u32 = 0x80006;
    const LENS_POSE_TRANSLATION: u32 = 0x80007;
    const LENS_INTRINSIC_CALIBRATION: u32 = 0x8000a;
    const CONTROL_AE_TARGET_FPS_RANGE: u32 = 0x10005;

    /// An open camera streaming YUV frames into an image reader.
    pub struct Camera {
        api: Api,
        manager: P,
        device: P,
        session: P,
        reader: P,
        size: i32,
        intrinsics: [f32; 4],
        rotation: Quat,
        translation: Vec3,
    }

    // The NDK objects are used from the one thread that owns the camera.
    unsafe impl Send for Camera {}

    impl Drop for Camera {
        fn drop(&mut self) {
            unsafe {
                if !self.session.is_null() {
                    (self.api.session_close)(self.session);
                }
                if !self.device.is_null() {
                    (self.api.device_close)(self.device);
                }
                if !self.reader.is_null() {
                    (self.api.reader_delete)(self.reader);
                }
                (self.api.manager_delete)(self.manager);
            }
        }
    }

    fn floats(api: &Api, meta: P, tag: u32, n: usize) -> Option<Vec<f32>> {
        let mut e = ConstEntry { tag: 0, ty: 0, count: 0, data: std::ptr::null() };
        if unsafe { (api.meta_entry)(meta, tag, &mut e) } != 0 || (e.count as usize) < n || e.data.is_null() {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(e.data as *const f32, n) }.to_vec())
    }

    impl Camera {
        pub fn open(id: &str, size: i32) -> anyhow::Result<Camera> {
            let api = load()?;
            let manager = unsafe { (api.manager_create)() };
            let mut cam = Camera {
                api,
                manager,
                device: null_mut(),
                session: null_mut(),
                reader: null_mut(),
                size,
                intrinsics: [0.0; 4],
                rotation: Quat::IDENTITY,
                translation: Vec3::ZERO,
            };
            let cid = CString::new(id).unwrap();
            let a = &cam.api;
            let mut meta = null_mut();
            let st = unsafe { (a.manager_chars)(manager, cid.as_ptr(), &mut meta) };
            anyhow::ensure!(st == 0, "camera {id}: no characteristics ({st})");
            let rot = floats(a, meta, LENS_POSE_ROTATION, 4);
            let tr = floats(a, meta, LENS_POSE_TRANSLATION, 3);
            let k = floats(a, meta, LENS_INTRINSIC_CALIBRATION, 4);
            unsafe { (a.meta_free)(meta) };
            let (Some(rot), Some(tr), Some(k)) = (rot, tr, k) else {
                anyhow::bail!("camera {id} has no lens pose or intrinsics (not a passthrough camera?)")
            };
            let scale = size as f32 / super::SENSOR_SIZE;
            cam.intrinsics = [k[0] * scale, k[1] * scale, k[2] * scale, k[3] * scale];
            // Android gives (x, y, z, w); the camera looks down its +Z with +Y down.
            cam.rotation = Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]).normalize();
            cam.translation = Vec3::new(tr[0], tr[1], tr[2]);
            log::info!(
                "room blur: camera {id} at {:?}, rotation {:?}, intrinsics {:?}",
                cam.translation,
                cam.rotation,
                cam.intrinsics
            );
            unsafe {
                let st = (a.manager_open)(manager, cid.as_ptr(), &DEVICE_CB, &mut cam.device);
                anyhow::ensure!(
                    st == 0,
                    "camera {id} won't open ({st}); the app needs horizonos.permission.HEADSET_CAMERA and android.permission.CAMERA granted"
                );
                let st = (a.reader_new)(size, size, YUV_420_888, 3, &mut cam.reader);
                anyhow::ensure!(st == 0, "image reader ({st})");
                let mut window = null_mut();
                (a.reader_window)(cam.reader, &mut window);
                let mut container = null_mut();
                (a.container_create)(&mut container);
                let mut output = null_mut();
                (a.output_create)(window, &mut output);
                (a.container_add)(container, output);
                let mut request = null_mut();
                let st = (a.device_request)(cam.device, TEMPLATE_PREVIEW, &mut request);
                anyhow::ensure!(st == 0, "capture request ({st})");
                let mut target = null_mut();
                (a.target_create)(window, &mut target);
                (a.request_add_target)(request, target);
                let fps = [30i32, 30];
                (a.request_set_i32)(request, CONTROL_AE_TARGET_FPS_RANGE, 2, fps.as_ptr());
                let st = (a.device_session)(cam.device, container, &SESSION_CB, &mut cam.session);
                anyhow::ensure!(st == 0, "capture session ({st})");
                let mut requests = [request];
                let st = (a.session_repeat)(cam.session, null_mut(), 1, requests.as_mut_ptr(), null_mut());
                anyhow::ensure!(st == 0, "repeating request ({st})");
            }
            log::info!("room blur: camera {id} streaming {size}x{size}");
            Ok(cam)
        }

        /// The newest frame, if one came since the last call.
        pub fn latest(&mut self) -> Option<Frame<'_>> {
            let mut image = null_mut();
            let st = unsafe { (self.api.reader_latest)(self.reader, &mut image) };
            if st != 0 || image.is_null() {
                return None;
            }
            let a = &self.api;
            let mut ts = 0i64;
            let mut planes = [(std::ptr::null_mut::<u8>(), 0i32, 0i32, 0i32); 3];
            unsafe {
                (a.image_timestamp)(image, &mut ts);
                for (i, p) in planes.iter_mut().enumerate() {
                    let mut len = 0;
                    (a.image_plane)(image, i as c_int, &mut p.0, &mut len);
                    p.3 = len;
                    (a.image_row_stride)(image, i as c_int, &mut p.1);
                    (a.image_pixel_stride)(image, i as c_int, &mut p.2);
                }
            }
            let [fx, fy, cx, cy] = self.intrinsics;
            Some(Frame {
                camera: self,
                image,
                timestamp_ns: ts,
                planes,
                width: self.size as usize,
                fx,
                fy,
                cx,
                cy,
                lens_rotation: self.rotation,
                lens_translation: self.translation,
            })
        }
    }

    /// A frame held from the reader until dropped.
    pub struct Frame<'a> {
        camera: &'a Camera,
        image: P,
        pub timestamp_ns: i64,
        /// Y, U and V: data, row stride, pixel stride, length.
        planes: [(*mut u8, i32, i32, i32); 3],
        pub width: usize,
        pub fx: f32,
        pub fy: f32,
        pub cx: f32,
        pub cy: f32,
        pub lens_rotation: Quat,
        pub lens_translation: Vec3,
    }

    impl Frame<'_> {
        /// The pixel at (x, y) as sRGB bytes (full-range BT.601, as the camera's JPEG-style YUV).
        pub fn rgb(&self, x: usize, y: usize) -> [u8; 3] {
            let at = |p: usize, x: usize, y: usize| -> f32 {
                let (data, row, px, len) = self.planes[p];
                let i = y * row as usize + x * px as usize;
                if data.is_null() || i >= len as usize { 128.0 } else { unsafe { *data.add(i) as f32 } }
            };
            let yy = at(0, x, y);
            let u = at(1, x / 2, y / 2) - 128.0;
            let v = at(2, x / 2, y / 2) - 128.0;
            let r = yy + 1.402 * v;
            let g = yy - 0.344_136 * u - 0.714_136 * v;
            let b = yy + 1.772 * u;
            [r.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]
        }
    }

    impl Drop for Frame<'_> {
        fn drop(&mut self) {
            unsafe { (self.camera.api.image_delete)(self.image) };
        }
    }

    #[allow(dead_code)]
    fn name(p: *const c_char) -> String {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

#[cfg(not(target_os = "android"))]
mod camera {
    //! No passthrough cameras off Android: the room blur reports itself unavailable.
    use glam::{Quat, Vec3};

    pub fn monotonic_ns() -> i64 {
        0
    }

    pub struct Camera;

    impl Camera {
        pub fn open(_id: &str, _size: i32) -> anyhow::Result<Camera> {
            anyhow::bail!("passthrough cameras are only read on Android")
        }
        pub fn latest(&mut self) -> Option<Frame<'_>> {
            None
        }
    }

    pub struct Frame<'a> {
        _camera: &'a Camera,
        pub timestamp_ns: i64,
        pub width: usize,
        pub fx: f32,
        pub fy: f32,
        pub cx: f32,
        pub cy: f32,
        pub lens_rotation: Quat,
        pub lens_translation: Vec3,
    }

    impl Frame<'_> {
        pub fn rgb(&self, _x: usize, _y: usize) -> [u8; 3] {
            [0; 3]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_middle_of_the_panorama_is_ahead_and_its_left_quarter_is_left() {
        assert!(texel_dir(W / 2, H / 2).dot(Vec3::NEG_Z) > 0.99);
        assert!(texel_dir(W / 4, H / 2).dot(Vec3::NEG_X) > 0.99);
        assert!(texel_dir(W / 2, 0).dot(Vec3::Y) > 0.99);
    }

    #[test]
    fn blurring_keeps_a_flat_field_flat() {
        let mut buf = vec![[0.5f32, 0.25, 0.75, 1.0]; W * H];
        blur_rows(&mut buf, 3);
        blur_cols(&mut buf, 3);
        assert!(buf.iter().all(|p| (p[0] - 0.5).abs() < 1e-4 && (p[3] - 1.0).abs() < 1e-4));
    }
}
