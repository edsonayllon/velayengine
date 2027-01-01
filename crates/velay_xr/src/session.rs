//! The OpenXR + Vulkan session (Android/Quest, Linux, Windows).

use crate::controls::{self, Controllers};
use crate::rig::{Fov, Pose, Rig};
use crate::{XrApp, XrOptions};
use anyhow::{Context, Result, anyhow, bail};
use ash::vk::{self, Handle};
use openxr as xr;
use std::ffi::CStr;
use velay_render::wgpu::{self, hal};
use velay_render::{Gpu, Renderer, View};

type Vulkan = hal::api::Vulkan;

const VIEW_TYPE: xr::ViewConfigurationType = xr::ViewConfigurationType::PRIMARY_STEREO;
/// Vulkan 1.1: multiview, and what every OpenXR runtime on Quest supports.
const VK_VERSION: u32 = vk::make_api_version(0, 1, 1, 0);

fn xr_err(what: &str) -> impl FnOnce(xr::sys::Result) -> anyhow::Error + '_ {
    move |e| anyhow!("OpenXR {what}: {e}")
}

/// The wgpu device built on the runtime's Vulkan device.
struct XrGpu {
    gpu: Gpu,
    vk_instance: u64,
    vk_physical: u64,
    vk_device: u64,
    queue_family: u32,
}

/// Creates the Vulkan instance and device through OpenXR (`XR_KHR_vulkan_enable2`) and wraps
/// them in wgpu. The runtime picks the GPU and adds the extensions it needs.
unsafe fn create_gpu(xr_instance: &xr::Instance, system: xr::SystemId, sdk_version: u32) -> Result<XrGpu> {
    let reqs = xr_instance.graphics_requirements::<xr::Vulkan>(system).map_err(xr_err("graphics requirements"))?;
    if xr::Version::new(1, 1, 0) < reqs.min_api_version_supported {
        bail!("the OpenXR runtime needs Vulkan {}+, Velay targets 1.1", reqs.min_api_version_supported);
    }
    unsafe {
        let entry = ash::Entry::load().context("no Vulkan loader")?;
        let flags = wgpu::InstanceFlags::empty();
        let extensions = <Vulkan as hal::Api>::Instance::desired_extensions(&entry, VK_VERSION, flags)
            .map_err(|e| anyhow!("Vulkan instance extensions: {e}"))?;
        let ext_ptrs: Vec<_> = extensions.iter().map(|e| e.as_ptr()).collect();
        let app = vk::ApplicationInfo::default().api_version(VK_VERSION);
        let info = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&ext_ptrs);
        #[allow(clippy::missing_transmute_annotations)]
        let raw_instance = xr_instance
            .create_vulkan_instance(
                system,
                std::mem::transmute(entry.static_fn().get_instance_proc_addr),
                &info as *const _ as *const _,
            )
            .map_err(xr_err("create Vulkan instance"))?
            .map_err(|r| anyhow!("Vulkan instance: {:?}", vk::Result::from_raw(r)))?;
        let ash_instance = ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(raw_instance as _));
        let hal_instance = <Vulkan as hal::Api>::Instance::from_raw(
            entry.clone(),
            ash_instance.clone(),
            VK_VERSION,
            sdk_version,
            None,
            extensions,
            flags,
            wgpu::MemoryBudgetThresholds::default(),
            false,
            None,
        )
        .map_err(|e| anyhow!("wgpu Vulkan instance: {e}"))?;

        let physical = vk::PhysicalDevice::from_raw(
            xr_instance.vulkan_graphics_device(system, raw_instance as _).map_err(xr_err("Vulkan graphics device"))?
                as _,
        );
        let exposed = hal_instance.expose_adapter(physical).context("the XR GPU is not usable by wgpu")?;
        let queue_family = ash_instance
            .get_physical_device_queue_family_properties(physical)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .context("the XR GPU has no graphics queue")? as u32;

        // Timestamp queries time each pass on the GPU (dev builds report them in `perf.stats`).
        // Adapter-specific format features let the renderer draw with 2 samples a pixel where
        // the GPU can (`Environment::edge_samples`): without them it falls back to 4, twice
        // the tile memory on a mobile headset GPU. Indirect draws with a first instance are what
        // `Environment::hide_covered` draws with.
        let features = exposed.features
            & (wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
                | wgpu::Features::INDIRECT_FIRST_INSTANCE);
        let dev_exts: Vec<&'static CStr> = exposed.adapter.required_device_extensions(features);
        let mut phd_features = exposed.adapter.physical_device_features(&dev_exts, features);
        let dev_ext_ptrs: Vec<_> = dev_exts.iter().map(|e| e.as_ptr()).collect();
        let priorities = [1.0f32];
        let queue_info =
            [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&priorities)];
        let dev_info = phd_features.add_to_device_create(
            vk::DeviceCreateInfo::default().queue_create_infos(&queue_info).enabled_extension_names(&dev_ext_ptrs),
        );
        #[allow(clippy::missing_transmute_annotations)]
        let raw_device = xr_instance
            .create_vulkan_device(
                system,
                std::mem::transmute(entry.static_fn().get_instance_proc_addr),
                physical.as_raw() as _,
                &dev_info as *const _ as *const _,
            )
            .map_err(xr_err("create Vulkan device"))?
            .map_err(|r| anyhow!("Vulkan device: {:?}", vk::Result::from_raw(r)))?;
        let ash_device = ash::Device::load(ash_instance.fp_v1_0(), vk::Device::from_raw(raw_device as _));
        let limits = exposed.capabilities.limits.clone();
        let open = exposed
            .adapter
            .device_from_raw(
                ash_device,
                None,
                &dev_exts,
                features,
                &limits,
                &wgpu::MemoryHints::Performance,
                queue_family,
                0,
            )
            .map_err(|e| anyhow!("wgpu Vulkan device: {e}"))?;

        let instance = wgpu::Instance::from_hal::<Vulkan>(hal_instance);
        let adapter = instance.create_adapter_from_hal(exposed);
        let (device, queue) = adapter
            .create_device_from_hal(
                open,
                &wgpu::DeviceDescriptor {
                    label: Some("velay-xr"),
                    required_features: features,
                    required_limits: limits,
                    ..Default::default()
                },
            )
            .context("wgpu device on the XR GPU")?;
        Ok(XrGpu {
            gpu: Gpu { instance, adapter, device, queue },
            vk_instance: raw_instance as u64,
            vk_physical: physical.as_raw(),
            vk_device: raw_device as u64,
            queue_family,
        })
    }
}

/// The OpenXR swapchain (one image array with a layer per eye) wrapped as wgpu textures.
struct Swapchain {
    handle: xr::Swapchain<xr::Vulkan>,
    /// Per swapchain image, one view per eye (array layer 0 = left, 1 = right).
    eye_views: Vec<[wgpu::TextureView; 2]>,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
}

/// sRGB formats the renderer can target, as (Vulkan format, wgpu format), best first.
const FORMATS: [(vk::Format, wgpu::TextureFormat); 2] = [
    (vk::Format::R8G8B8A8_SRGB, wgpu::TextureFormat::Rgba8UnormSrgb),
    (vk::Format::B8G8R8A8_SRGB, wgpu::TextureFormat::Bgra8UnormSrgb),
];

fn create_swapchain(
    session: &xr::Session<xr::Vulkan>,
    instance: &xr::Instance,
    system: xr::SystemId,
    gpu: &Gpu,
) -> Result<Swapchain> {
    let views = instance.enumerate_view_configuration_views(system, VIEW_TYPE).map_err(xr_err("view configuration"))?;
    anyhow::ensure!(views.len() == 2, "expected a stereo headset, got {} views", views.len());
    let (width, height) = (views[0].recommended_image_rect_width, views[0].recommended_image_rect_height);
    log::info!(
        "XR eye images {width}x{height} (max {}x{})",
        views[0].max_image_rect_width,
        views[0].max_image_rect_height
    );
    let offered = session.enumerate_swapchain_formats().map_err(xr_err("swapchain formats"))?;
    let (vk_format, format) = FORMATS
        .iter()
        .copied()
        .find(|(vf, _)| offered.contains(&(vf.as_raw() as u32)))
        .context("the runtime offers no sRGB RGBA8/BGRA8 swapchain format")?;
    let handle = session
        .create_swapchain(&xr::SwapchainCreateInfo {
            create_flags: xr::SwapchainCreateFlags::EMPTY,
            usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT | xr::SwapchainUsageFlags::SAMPLED,
            format: vk_format.as_raw() as u32,
            sample_count: 1,
            width,
            height,
            face_count: 1,
            array_size: 2,
            mip_count: 1,
        })
        .map_err(xr_err("create swapchain"))?;
    let images = handle.enumerate_images().map_err(xr_err("swapchain images"))?;
    let size = wgpu::Extent3d { width, height, depth_or_array_layers: 2 };
    let hal_device = unsafe { gpu.device.as_hal::<Vulkan>() }.context("not a Vulkan device")?;
    let mut eye_views = Vec::with_capacity(images.len());
    for raw in images {
        let hal_tex = unsafe {
            hal_device.texture_from_raw(
                vk::Image::from_raw(raw),
                &hal::TextureDescriptor {
                    label: Some("xr swapchain"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUses::COLOR_TARGET,
                    memory_flags: hal::MemoryFlags::empty(),
                    view_formats: vec![],
                },
                None,
                hal::vulkan::TextureMemory::External,
            )
        };
        let tex = unsafe {
            gpu.device.create_texture_from_hal::<Vulkan>(
                hal_tex,
                &wgpu::TextureDescriptor {
                    label: Some("xr swapchain"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                },
                wgpu::TextureUses::UNINITIALIZED,
            )
        };
        let eye = |layer: u32| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        eye_views.push([eye(0), eye(1)]);
    }
    Ok(Swapchain { handle, eye_views, format, width, height })
}

/// Controller actions bound for the Touch profile (and whatever the runtime remaps it to).
struct Actions {
    set: xr::ActionSet,
    stick: xr::Action<xr::Vector2f>,
    jump: xr::Action<bool>,
    interact: xr::Action<bool>,
    run: xr::Action<bool>,
    confirm: xr::Action<bool>,
    /// Each hand's aim pose and select (trigger, or a pinch with hand tracking).
    aim: xr::Action<xr::Posef>,
    select: xr::Action<f32>,
    /// Each hand whole (`Input::xr_hands`): where it's held, the grip, the face buttons, the
    /// menu, the stick, and its motor.
    grip: xr::Action<xr::Posef>,
    squeeze: xr::Action<f32>,
    primary: xr::Action<bool>,
    secondary: xr::Action<bool>,
    menu: xr::Action<bool>,
    hand_stick: xr::Action<xr::Vector2f>,
    stick_click: xr::Action<bool>,
    haptic: xr::Action<xr::Haptic>,
    hands: [xr::Path; 2],
    /// The simple profile's path: a hand the runtime reports it for is a bare hand.
    simple: xr::Path,
}

/// Where the hands and head are each frame: spaces made once per session.
struct Tracking {
    aim: [xr::Space; 2],
    grip: [xr::Space; 2],
    head: xr::Space,
}

impl Actions {
    fn new(instance: &xr::Instance) -> Result<Actions> {
        let set = instance.create_action_set("gameplay", "Gameplay", 0).map_err(xr_err("action set"))?;
        let hands = [
            instance.string_to_path("/user/hand/left").map_err(xr_err("path"))?,
            instance.string_to_path("/user/hand/right").map_err(xr_err("path"))?,
        ];
        let a = Actions {
            aim: set.create_action("aim", "Aim", &hands).map_err(xr_err("action"))?,
            select: set.create_action("select", "Select", &hands).map_err(xr_err("action"))?,
            grip: set.create_action("grip_pose", "Grip pose", &hands).map_err(xr_err("action"))?,
            squeeze: set.create_action("squeeze", "Squeeze", &hands).map_err(xr_err("action"))?,
            primary: set.create_action("primary", "A or X", &hands).map_err(xr_err("action"))?,
            secondary: set.create_action("secondary", "B or Y", &hands).map_err(xr_err("action"))?,
            menu: set.create_action("menu", "Menu", &hands).map_err(xr_err("action"))?,
            hand_stick: set.create_action("hand_stick", "Thumbstick", &hands).map_err(xr_err("action"))?,
            stick_click: set.create_action("stick_click", "Thumbstick click", &hands).map_err(xr_err("action"))?,
            haptic: set.create_action("haptic", "Haptic", &hands).map_err(xr_err("action"))?,
            hands,
            simple: instance.string_to_path(controls::SIMPLE_PROFILE).map_err(xr_err("path"))?,
            stick: set.create_action("move", "Move", &[]).map_err(xr_err("action"))?,
            jump: set.create_action("jump", "Jump", &[]).map_err(xr_err("action"))?,
            interact: set.create_action("interact", "Interact", &[]).map_err(xr_err("action"))?,
            run: set.create_action("run", "Run", &[]).map_err(xr_err("action"))?,
            confirm: set.create_action("confirm", "Confirm", &[]).map_err(xr_err("action"))?,
            set,
        };
        let p = |s: &str| instance.string_to_path(s).map_err(xr_err("path"));
        instance
            .suggest_interaction_profile_bindings(
                p(controls::TOUCH_PROFILE)?,
                &[
                    xr::Binding::new(&a.stick, p(controls::MOVE)?),
                    xr::Binding::new(&a.jump, p(controls::JUMP)?),
                    xr::Binding::new(&a.interact, p(controls::INTERACT)?),
                    xr::Binding::new(&a.run, p(controls::RUN)?),
                    xr::Binding::new(&a.confirm, p(controls::CONFIRM)?),
                    xr::Binding::new(&a.aim, p(controls::AIM[0])?),
                    xr::Binding::new(&a.aim, p(controls::AIM[1])?),
                    xr::Binding::new(&a.select, p(controls::SELECT_TOUCH[0])?),
                    xr::Binding::new(&a.select, p(controls::SELECT_TOUCH[1])?),
                    xr::Binding::new(&a.grip, p(controls::GRIP[0])?),
                    xr::Binding::new(&a.grip, p(controls::GRIP[1])?),
                    xr::Binding::new(&a.squeeze, p(controls::SQUEEZE[0])?),
                    xr::Binding::new(&a.squeeze, p(controls::SQUEEZE[1])?),
                    xr::Binding::new(&a.primary, p(controls::PRIMARY[0])?),
                    xr::Binding::new(&a.primary, p(controls::PRIMARY[1])?),
                    xr::Binding::new(&a.secondary, p(controls::SECONDARY[0])?),
                    xr::Binding::new(&a.secondary, p(controls::SECONDARY[1])?),
                    xr::Binding::new(&a.menu, p(controls::MENU_TOUCH)?),
                    xr::Binding::new(&a.hand_stick, p(controls::STICK[0])?),
                    xr::Binding::new(&a.hand_stick, p(controls::STICK[1])?),
                    xr::Binding::new(&a.stick_click, p(controls::STICK_CLICK[0])?),
                    xr::Binding::new(&a.stick_click, p(controls::STICK_CLICK[1])?),
                    xr::Binding::new(&a.haptic, p(controls::HAPTIC[0])?),
                    xr::Binding::new(&a.haptic, p(controls::HAPTIC[1])?),
                ],
            )
            .map_err(xr_err("bindings"))?;
        // Hand tracking on Quest shows up as the simple profile: aim pose plus pinch-to-select.
        instance
            .suggest_interaction_profile_bindings(
                p(controls::SIMPLE_PROFILE)?,
                &[
                    xr::Binding::new(&a.aim, p(controls::AIM[0])?),
                    xr::Binding::new(&a.aim, p(controls::AIM[1])?),
                    xr::Binding::new(&a.select, p(controls::SELECT_SIMPLE[0])?),
                    xr::Binding::new(&a.select, p(controls::SELECT_SIMPLE[1])?),
                    xr::Binding::new(&a.grip, p(controls::GRIP[0])?),
                    xr::Binding::new(&a.grip, p(controls::GRIP[1])?),
                    xr::Binding::new(&a.menu, p(controls::MENU_SIMPLE[0])?),
                    xr::Binding::new(&a.menu, p(controls::MENU_SIMPLE[1])?),
                    xr::Binding::new(&a.haptic, p(controls::HAPTIC[0])?),
                    xr::Binding::new(&a.haptic, p(controls::HAPTIC[1])?),
                ],
            )
            .map_err(xr_err("simple profile bindings"))?;
        Ok(a)
    }

    fn tracking(&self, session: &xr::Session<xr::Vulkan>) -> Result<Tracking> {
        let space =
            |h: usize| self.aim.create_space(session, self.hands[h], xr::Posef::IDENTITY).map_err(xr_err("aim space"));
        let grip = |h: usize| {
            self.grip.create_space(session, self.hands[h], xr::Posef::IDENTITY).map_err(xr_err("grip space"))
        };
        Ok(Tracking {
            aim: [space(0)?, space(1)?],
            grip: [grip(0)?, grip(1)?],
            head: session
                .create_reference_space(xr::ReferenceSpaceType::VIEW, xr::Posef::IDENTITY)
                .map_err(xr_err("head space"))?,
        })
    }

    /// Which hands are bare: the runtime reports the simple profile for a tracked hand.
    fn bare(&self, session: &xr::Session<xr::Vulkan>) -> [bool; 2] {
        [0, 1].map(|h| session.current_interaction_profile(self.hands[h]).is_ok_and(|p| p == self.simple))
    }

    /// Buzzes `hand`'s controller (both with `None`) at `strength` 0..1 for `seconds`.
    fn buzz(&self, session: &xr::Session<xr::Vulkan>, hand: Option<u8>, strength: f32, seconds: f32) {
        let vibration = xr::HapticVibration::new()
            .amplitude(strength.clamp(0.0, 1.0))
            .duration(xr::Duration::from_nanos((seconds.max(0.0) * 1e9) as i64))
            .frequency(xr::FREQUENCY_UNSPECIFIED);
        for h in 0..2 {
            if hand.is_none_or(|w| w as usize == h)
                && let Err(e) = self.haptic.apply_feedback(session, self.hands[h], &vibration)
            {
                log::warn!("XR haptics on hand {h}: {e}");
            }
        }
    }

    fn read(
        &self,
        session: &xr::Session<xr::Vulkan>,
        tracking: &Tracking,
        base: &xr::Space,
        time: xr::Time,
        bare: [bool; 2],
    ) -> Controllers {
        let b = |a: &xr::Action<bool>| a.state(session, xr::Path::NULL).map(|s| s.current_state).unwrap_or(false);
        let stick = self.stick.state(session, xr::Path::NULL).map(|s| s.current_state).unwrap_or_default();
        let locate = |space: &xr::Space| -> Option<Pose> {
            let l = space.locate(base, time).ok()?;
            let valid = xr::SpaceLocationFlags::POSITION_VALID | xr::SpaceLocationFlags::ORIENTATION_VALID;
            l.location_flags.contains(valid).then(|| pose(l.pose))
        };
        let value =
            |a: &xr::Action<f32>, h: usize| a.state(session, self.hands[h]).map(|s| s.current_state).unwrap_or(0.0);
        let button =
            |a: &xr::Action<bool>, h: usize| a.state(session, self.hands[h]).map(|s| s.current_state).unwrap_or(false);
        let select = |h: usize| value(&self.select, h) > 0.5;
        let hand = |h: usize| {
            let stick = self.hand_stick.state(session, self.hands[h]).map(|s| s.current_state).unwrap_or_default();
            controls::HandState {
                bare: bare[h],
                grip: locate(&tracking.grip[h]),
                select: value(&self.select, h),
                squeeze: value(&self.squeeze, h),
                primary: button(&self.primary, h),
                secondary: button(&self.secondary, h),
                menu: button(&self.menu, h),
                stick: glam::Vec2::new(stick.x, stick.y),
                stick_click: button(&self.stick_click, h),
                model: false,
                joints: None,
            }
        };
        Controllers {
            stick: glam::Vec2::new(stick.x, stick.y),
            jump: b(&self.jump),
            interact: b(&self.interact),
            run: b(&self.run),
            confirm: b(&self.confirm),
            aim: [locate(&tracking.aim[0]), locate(&tracking.aim[1])],
            select: [select(0), select(1)],
            head: locate(&tracking.head),
            hands: [hand(0), hand(1)],
            frame_seconds: 0.0,
        }
    }
}

fn kind(bare: bool) -> &'static str {
    if bare { "bare hand" } else { "controller" }
}

pub(crate) fn pose(p: xr::Posef) -> Pose {
    Pose {
        position: glam::Vec3::new(p.position.x, p.position.y, p.position.z),
        orientation: glam::Quat::from_xyzw(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w),
    }
}

impl Actions {}

pub fn run(app: &mut dyn XrApp, opts: XrOptions) -> Result<()> {
    #[cfg(target_os = "android")]
    let platform = unsafe { xr::AndroidPlatformInfo::new(opts.android_vm, opts.android_activity) };
    #[cfg(not(target_os = "android"))]
    let platform = ();
    let entry = unsafe { xr::Entry::load(&platform) }
        .map_err(|e| anyhow!("no OpenXR loader ({e}); on Quest it ships in the APK as libopenxr_loader.so"))?;
    let available = entry.enumerate_extensions().map_err(xr_err("extensions"))?;
    anyhow::ensure!(available.khr_vulkan_enable2, "the OpenXR runtime has no XR_KHR_vulkan_enable2");
    let mut exts = xr::ExtensionSet::default();
    exts.khr_vulkan_enable2 = true;
    // Quest: ask for a faster display than the 72 Hz default when the runtime offers it.
    exts.fb_display_refresh_rate = available.fb_display_refresh_rate;
    // Mixed reality: the room behind the game when a world sets `Environment.passthrough`.
    exts.fb_passthrough = available.fb_passthrough;
    // The runtime's own controller models, for a game to draw (`XrHand::model`).
    exts.fb_render_model = available.fb_render_model;
    // Bare hands' joints, and the runtime's hand mesh to draw them with.
    exts.ext_hand_tracking = available.ext_hand_tracking;
    exts.fb_hand_tracking_mesh = available.ext_hand_tracking && available.fb_hand_tracking_mesh;
    // The room out of focus (`Environment::room_blur`): a panorama layer, placed in time.
    exts.khr_composition_layer_equirect2 = available.khr_composition_layer_equirect2;
    exts.khr_convert_timespec_time = available.khr_convert_timespec_time;
    let can_blur = available.khr_composition_layer_equirect2 && available.khr_convert_timespec_time;
    log::info!(
        "XR room blur {}",
        if can_blur { "possible" } else { "unavailable (no equirect2 layer or timespec conversion)" }
    );
    #[cfg(target_os = "android")]
    {
        exts.khr_android_create_instance = true;
    }
    let name: String = opts.app_name.chars().take(100).collect();
    let instance = entry
        .create_instance(
            &xr::ApplicationInfo {
                application_name: &name,
                application_version: 0,
                engine_name: "Velay",
                engine_version: 0,
                api_version: xr::Version::new(1, 0, 0),
            },
            &exts,
            &[],
            &platform,
        )
        .map_err(xr_err("create instance"))?;
    let system = instance.system(xr::FormFactor::HEAD_MOUNTED_DISPLAY).map_err(xr_err("no headset"))?;
    let blend = instance
        .enumerate_environment_blend_modes(system, VIEW_TYPE)
        .map_err(xr_err("blend modes"))?
        .first()
        .copied()
        .unwrap_or(xr::EnvironmentBlendMode::OPAQUE);

    let xg = unsafe { create_gpu(&instance, system, opts.android_sdk_version)? };
    log::info!("XR on {}", xg.gpu.adapter_name());
    let mut renderer = Renderer::new(&xg.gpu);
    renderer.set_watch_files(opts.watch_files);
    // A frame spends at most about a quarter of a 120 Hz frame drawing panels again.
    renderer.set_panel_budget(Some(2.0));
    renderer.set_stream_in_background(true);
    if let Some(root) = opts.asset_root.clone() {
        renderer.set_asset_root(root);
    }
    let (session, mut waiter, mut stream) = unsafe {
        instance.create_session::<xr::Vulkan>(
            system,
            &xr::vulkan::SessionCreateInfo {
                instance: xg.vk_instance as _,
                physical_device: xg.vk_physical as _,
                device: xg.vk_device as _,
                queue_family_index: xg.queue_family,
                queue_index: 0,
            },
        )
    }
    .map_err(xr_err("create session"))?;
    let actions = Actions::new(&instance)?;
    session.attach_action_sets(&[&actions.set]).map_err(xr_err("attach actions"))?;
    let space = session
        .create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY)
        .map_err(xr_err("reference space"))?;
    let tracking = actions.tracking(&session)?;
    // Passthrough is made on first use (only worlds that ask for it pay for the camera feed).
    let mut passthrough: Option<(xr::Passthrough, xr::PassthroughLayerFB)> = None;
    let mut passthrough_failed = false;
    let mut room_blur = crate::room_blur::RoomBlur::new(opts.android_vm, opts.android_activity);
    let mut was_selected = [false; 2];
    // Which hands are bare, asked again whenever the runtime says a profile changed (a controller
    // put down for hand tracking, or picked up).
    let mut bare = [false; 2];
    let mut models = crate::models::Models::new(opts.asset_root.clone());
    let mut hands = crate::hands::Hands::new(
        &session,
        available.ext_hand_tracking,
        available.fb_hand_tracking_mesh,
        opts.asset_root.clone(),
    );
    // The rate frames come at, as the app was last told (`XrApp::refresh_rate`).
    let mut told_hz = 0.0f32;
    // The CPU's share of each frame, for the slow-frame log (`SlowFrames`).
    let mut slow = SlowFrames::default();
    // The last heavy GPU frame logged, so each is told once.
    let mut heavy_gpu: Option<velay_render::GpuTimes> = None;
    let mut models_now = true;
    if available.fb_display_refresh_rate {
        match session.enumerate_display_refresh_rates() {
            Ok(rates) => {
                // The fastest rate up to the game's request (default 90 Hz: smooth, and cheaper than 120).
                let want = opts.refresh_hz.unwrap_or(90.0);
                let best = rates.iter().copied().filter(|r| *r <= want + 0.5).fold(0.0f32, f32::max);
                if best > 0.0 {
                    match session.request_display_refresh_rate(best) {
                        Ok(()) => log::info!("XR display at {best} Hz (offered {rates:?})"),
                        Err(e) => log::warn!("XR refresh rate {best} Hz refused: {e}"),
                    }
                }
            }
            Err(e) => log::warn!("XR refresh rates unavailable: {e}"),
        }
    }

    let mut swapchain: Option<Swapchain> = None;
    let mut events = xr::EventDataBuffer::new();
    let mut running = false;
    // The session has input focus (FOCUSED); only VISIBLE while the system menu or a dialog is
    // over the game, whose input is then withheld (`HostState::unfocused`).
    let mut focused = false;
    // The last tick's input, for the last tick a stopping session gives the game.
    let mut last_input = velay_core::Input::default();
    // The rig is placed once (and on recenter) from the world's camera, not every frame, so a
    // moving game camera doesn't drag the player's head around.
    let mut rig: Option<Rig> = None;
    loop {
        if !app.pump() {
            log::info!("XR: the platform is closing the app");
            if running {
                app.update(crate::controls::leaving(&last_input));
            }
            return Ok(());
        }
        while let Some(event) = instance.poll_event(&mut events).map_err(xr_err("poll"))? {
            match event {
                xr::Event::SessionStateChanged(e) => {
                    log::info!("XR session {:?}", e.state());
                    focused = e.state() == xr::SessionState::FOCUSED;
                    match e.state() {
                        xr::SessionState::READY => {
                            session.begin(VIEW_TYPE).map_err(xr_err("begin"))?;
                            running = true;
                            app.away(false);
                        }
                        xr::SessionState::STOPPING => {
                            // The headset is off or the app is going away: one last tick to
                            // save in (`HostState::backgrounded`), then no more until it's back.
                            if running {
                                app.update(crate::controls::leaving(&last_input));
                                app.away(true);
                            }
                            session.end().map_err(xr_err("end"))?;
                            running = false;
                        }
                        xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => {
                            if running {
                                app.update(crate::controls::leaving(&last_input));
                            }
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                xr::Event::InstanceLossPending(_) => return Ok(()),
                xr::Event::ReferenceSpaceChangePending(_) => rig = None,
                xr::Event::InteractionProfileChanged(_) => {
                    bare = actions.bare(&session);
                    models_now = true;
                    log::info!("XR hands: left {}, right {}", kind(bare[0]), kind(bare[1]));
                }
                _ => {}
            }
        }
        if !running {
            room_blur.idle();
            std::thread::sleep(std::time::Duration::from_millis(50));
            continue;
        }

        slow.frame_done(told_hz);
        let frame = waiter.wait().map_err(xr_err("wait frame"))?;
        slow.start();
        stream.begin().map_err(xr_err("begin frame"))?;
        session.sync_actions(&[(&actions.set).into()]).map_err(xr_err("sync actions"))?;
        let input_rig = *rig.get_or_insert_with(|| Rig::from_view(&View::for_world(app.world())));
        let mut controllers = actions.read(&session, &tracking, &space, frame.predicted_display_time, bare);
        controllers.frame_seconds = frame.predicted_display_period.as_nanos() as f32 * 1e-9;
        let joints = hands.locate(&instance, &space, frame.predicted_display_time, bare);
        for (h, j) in joints.into_iter().enumerate() {
            controllers.hands[h].joints = j;
        }
        // Ticks follow frames: tell the app the rate whenever the display's changes (the rate it
        // asked for, a runtime that drops to 72 Hz under load, or one that offers no choice).
        if controllers.frame_seconds > 0.0 {
            let hz = (1.0 / controllers.frame_seconds).round();
            if (hz - told_hz).abs() >= 1.0 {
                log::info!("XR: frames come {hz} times a second");
                app.refresh_rate(hz);
                told_hz = hz;
            }
        }
        models.update(&instance, &session, controllers.frame_seconds, std::mem::take(&mut models_now));
        for (h, loaded) in models.loaded().into_iter().enumerate() {
            controllers.hands[h].model = loaded && !bare[h];
        }
        let mut input = controllers.input_with(&input_rig, was_selected);
        if !focused {
            crate::controls::withhold(&mut input);
            controllers.select = [false; 2];
        }
        last_input = input.clone();
        app.update(input);
        slow.mark(Stage::Update);
        for request in app.host_requests() {
            match request {
                velay_core::HostRequest::Rumble { strength, seconds, hand } => {
                    actions.buzz(&session, hand, strength, seconds);
                }
                // The session stops (a last tick to save in), then exits, and the app with it.
                velay_core::HostRequest::Quit => {
                    log::info!("XR: the game asked to quit");
                    if let Err(e) = session.request_exit() {
                        log::warn!("XR: request_exit: {e}");
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
        was_selected = controllers.select;
        if !frame.should_render {
            log::info!("XR: the runtime asked for no frame (should_render false): an empty one goes");
            stream.end(frame.predicted_display_time, blend, &[]).map_err(xr_err("end frame"))?;
            continue;
        }
        if swapchain.is_none() {
            swapchain = Some(create_swapchain(&session, &instance, system, &xg.gpu)?);
        }
        let sc = swapchain.as_mut().unwrap();
        let (_, views) =
            session.locate_views(VIEW_TYPE, frame.predicted_display_time, &space).map_err(xr_err("locate views"))?;
        let world = app.world();
        let rig = *rig.get_or_insert_with(|| Rig::from_view(&View::for_world(world)));
        let cam = View::for_world(world);
        let image = sc.handle.acquire_image().map_err(xr_err("acquire"))? as usize;
        sc.handle.wait_image(xr::Duration::INFINITE).map_err(xr_err("wait image"))?;
        let mut eyes = Vec::with_capacity(2);
        for v in views.iter().take(2) {
            let pose = Pose {
                position: glam::Vec3::new(v.pose.position.x, v.pose.position.y, v.pose.position.z),
                orientation: glam::Quat::from_xyzw(
                    v.pose.orientation.x,
                    v.pose.orientation.y,
                    v.pose.orientation.z,
                    v.pose.orientation.w,
                ),
            };
            let fov =
                Fov { left: v.fov.angle_left, right: v.fov.angle_right, up: v.fov.angle_up, down: v.fov.angle_down };
            let mut eye = rig.eye_view(pose, fov, cam.near.max(0.01), cam.far);
            eye.depth_of_field = cam.depth_of_field;
            eye.exposure = cam.exposure;
            eyes.push(eye);
        }
        let drawn = if let [left, right] = eyes.as_slice() {
            let targets = [&sc.eye_views[image][0], &sc.eye_views[image][1]];
            slow.mark(Stage::Acquire);
            renderer.render_stereo(&xg.gpu, world, [left, right], targets, sc.format, sc.width, sc.height);
            slow.mark(Stage::Render);
            let st = &renderer.stats;
            slow.panels = (st.panel_ms, st.panels_redrawn, st.ui_layouts);
            slow.panel_split = [st.panel_layout_ms, st.panel_paint_ms, st.panel_mips_ms];
            slow.slowest_panel = st
                .slowest_panel
                .map(|(e, ms, part)| (world.name(e).map_or_else(|| format!("#{}", e.0), str::to_string), ms, part));
            true
        } else {
            false
        };
        // Read from the world before `app` is borrowed again to log the frame.
        let wants_room = world.view::<velay_core::Environment>().values().first().is_some_and(|e| e.passthrough);
        // The point of focus, from the world into the tracking space the layer stands in.
        let blur_focus = world
            .view::<velay_core::Environment>()
            .values()
            .first()
            .and_then(|e| e.room_blur.clone().filter(|_| e.passthrough && can_blur))
            .map(|b| {
                let back = glam::Quat::from_rotation_y(-rig.yaw);
                (back * (glam::Vec3::from(b.focus) - rig.origin), b.radius)
            });
        // A frame whose GPU work runs long leaves the compositor too little of the refresh: it
        // misses, the display tears, and the whole view flickers. Each is told with its stages.
        if let Some(g) = renderer.gpu_times().filter(|g| g.frame_ms > GPU_HEAVY_MS)
            && heavy_gpu.as_ref() != Some(g)
        {
            let stages: Vec<String> =
                g.stages.iter().map(|s| format!("{} {:.1} ms ({} passes)", s.name, s.ms, s.passes)).collect();
            log::info!("XR heavy GPU frame: {:.1} ms: {}", g.frame_ms, stages.join(", "));
            heavy_gpu = Some(g.clone());
        }
        if drawn {
            app.rendered(&mut renderer);
        }
        sc.handle.release_image().map_err(xr_err("release"))?;
        let rect = xr::Rect2Di {
            offset: xr::Offset2Di { x: 0, y: 0 },
            extent: xr::Extent2Di { width: sc.width as i32, height: sc.height as i32 },
        };
        let proj = |i: usize| {
            xr::CompositionLayerProjectionView::new().pose(views[i].pose).fov(views[i].fov).sub_image(
                xr::SwapchainSubImage::new().swapchain(&sc.handle).image_array_index(i as u32).image_rect(rect),
            )
        };
        let layer_views = [proj(0), proj(1)];
        let vk_format = FORMATS.iter().find(|(_, f)| *f == sc.format).map(|(v, _)| v.as_raw() as u32).unwrap_or(0);
        room_blur.frame(
            blur_focus.filter(|_| passthrough.is_some()),
            &instance,
            &session,
            &xg.gpu,
            (vk_format, sc.format),
        );
        if wants_room && passthrough.is_none() && !passthrough_failed {
            if available.fb_passthrough {
                let made = session.create_passthrough(xr::PassthroughFlagsFB::IS_RUNNING_AT_CREATION).and_then(|pt| {
                    session
                        .create_passthrough_layer(
                            &pt,
                            xr::PassthroughFlagsFB::IS_RUNNING_AT_CREATION,
                            xr::PassthroughLayerPurposeFB::RECONSTRUCTION,
                        )
                        .map(|l| (pt, l))
                });
                match made {
                    Ok(p) => {
                        log::info!("XR passthrough on");
                        passthrough = Some(p);
                    }
                    Err(e) => {
                        log::warn!("XR passthrough unavailable: {e}");
                        passthrough_failed = true;
                    }
                }
            } else {
                log::warn!("the world asks for passthrough, but this runtime has no XR_FB_passthrough");
                passthrough_failed = true;
            }
        }
        match (&passthrough, wants_room) {
            (Some((_, room)), true) => {
                // The room first; the game over it, its alpha (0 where nothing is drawn, see the
                // renderer's passthrough mode) letting the room through.
                // openxr 0.22 doesn't export the passthrough layer's builder, so the struct is
                // built raw and viewed as a layer the way that builder's own Deref does it.
                let raw = xr::sys::CompositionLayerPassthroughFB {
                    ty: xr::sys::CompositionLayerPassthroughFB::TYPE,
                    next: std::ptr::null(),
                    flags: xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA,
                    space: <xr::sys::Space as xr::sys::Handle>::NULL,
                    layer_handle: room.as_raw(),
                };
                // SAFETY: every OpenXR composition layer struct begins with the base header
                // (type, next, flags, space), and `CompositionLayerBase` is a transparent wrapper
                // of that header; `raw` outlives the `end` call below.
                let under: &xr::CompositionLayerBase<'_, xr::Vulkan> =
                    unsafe { &*(&raw as *const xr::sys::CompositionLayerPassthroughFB).cast() };
                // Premultiplied: what the frame holds wherever it is see-through, since a resolved
                // edge averages colour with the cleared (0, 0, 0, 0) and blended surfaces (a
                // see-through hand) lay their colour scaled by their alpha.
                let layer = xr::CompositionLayerProjection::new()
                    .layer_flags(xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA)
                    .space(&space)
                    .views(&layer_views);
                // The room blurred away from the focus, between the two.
                if let Some(blur) = room_blur.layer(&space) {
                    stream
                        .end(frame.predicted_display_time, blend, &[under, &*blur, &layer])
                        .map_err(xr_err("end frame"))?;
                } else {
                    stream.end(frame.predicted_display_time, blend, &[under, &layer]).map_err(xr_err("end frame"))?;
                }
            }
            _ => {
                let layer = xr::CompositionLayerProjection::new().space(&space).views(&layer_views);
                stream.end(frame.predicted_display_time, blend, &[&layer]).map_err(xr_err("end frame"))?;
            }
        }
    }
}

/// The parts of a frame's CPU time the slow-frame log tells apart.
#[derive(Clone, Copy)]
enum Stage {
    /// Input and the game's tick (`XrApp::update`).
    Update,
    /// Locating the eyes and waiting for the swapchain image.
    Acquire,
    /// Recording and submitting both eyes (`Renderer::render_stereo`).
    Render,
}

/// A frame's GPU work past this (milliseconds) is logged: at 120 Hz the game and the compositor
/// share 8.3 ms a refresh.
const GPU_HEAVY_MS: f32 = 6.0;

/// Logs a frame whose CPU work (from the runtime letting it start to the next wait) took
/// longer than the display allows, split by [`Stage`]: at most once a second, but every one
/// that runs several refreshes long. A game that
/// drops frames on a headset says where on the CPU the time went, in any build.
#[derive(Default)]
struct SlowFrames {
    start: Option<std::time::Instant>,
    last: Option<std::time::Instant>,
    /// Milliseconds spent in each stage this frame.
    ms: [f32; 3],
    logged: Option<std::time::Instant>,
    /// Of the render: milliseconds spent on world-space panels, how many were drawn again, and
    /// the UI layouts built.
    panels: (f32, u32, u32),
    /// Of the panels' time: laying out, painting, and making the smaller levels.
    panel_split: [f32; 3],
    /// The panel drawn again that took longest: its name, milliseconds and the part drawn.
    slowest_panel: Option<(String, f32, [u32; 4])>,
}

impl SlowFrames {
    fn start(&mut self) {
        let now = std::time::Instant::now();
        self.start = Some(now);
        self.last = Some(now);
        self.ms = [0.0; 3];
        self.panels = (0.0, 0, 0);
        self.panel_split = [0.0; 3];
        self.slowest_panel = None;
    }

    fn mark(&mut self, stage: Stage) {
        let now = std::time::Instant::now();
        if let Some(last) = self.last {
            self.ms[stage as usize] += (now - last).as_secs_f32() * 1000.0;
        }
        self.last = Some(now);
    }

    fn frame_done(&mut self, hz: f32) {
        let Some(start) = self.start.take() else { return };
        if hz <= 0.0 {
            return;
        }
        let total = start.elapsed().as_secs_f32() * 1000.0;
        let budget = 1000.0 / hz;
        // A frame several refreshes late is always told (the headset shows a stale one for each
        // refresh it misses); a merely slow one at most once a second.
        let long = total > budget * 3.0;
        if total <= budget || (!long && self.logged.is_some_and(|t| t.elapsed().as_secs_f32() < 1.0)) {
            return;
        }
        self.logged = Some(std::time::Instant::now());
        let [update, acquire, render] = self.ms;
        let rest = total - update - acquire - render;
        let (panel_ms, redrawn, layouts) = self.panels;
        let [laying, painting, mipping] = self.panel_split;
        let slowest = self.slowest_panel.as_ref().map_or_else(String::new, |(name, ms, [x, y, w, h])| {
            format!(", slowest {name} {ms:.1} ms over {w}x{h} at {x},{y}")
        });
        log::info!(
            "XR slow frame: {total:.1} ms of {budget:.1} (update {update:.1}, acquire {acquire:.1}, render {render:.1} \
             of which panels {panel_ms:.1} with {redrawn} redrawn and {layouts} laid out: layout {laying:.1}, paint \
             {painting:.1}, mips {mipping:.1}{slowest}; rest {rest:.1})"
        );
    }
}
