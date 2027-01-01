use anyhow::{Context, Result};

/// A wgpu device and queue, shared by every renderer on it.
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl Gpu {
    /// A device with no window, for offscreen rendering (agent captures, tests, servers).
    pub fn headless() -> Result<Gpu> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        Self::with_instance(instance, None)
    }

    /// A device that can present to `surface`, created from the same `instance`.
    pub fn with_instance(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Gpu> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: surface,
            apply_limit_buckets: false,
        }))
        .context("no GPU adapter found")?;
        let (ray_features, experimental) = Gpu::ray_query(&adapter);
        let ray_query = !ray_features.is_empty();
        // TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES lets the scene be drawn with 2 samples a pixel
        // where the GPU can (`Environment::edge_samples`); 1 and 4 need nothing.
        let mut wanted = wgpu::Features::PRIMITIVE_INDEX
            | wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::INDIRECT_FIRST_INSTANCE
            | wgpu::Features::PIPELINE_CACHE
            | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        // The usual limits, lowered to what this adapter has: a simulator's GPU offers less
        // than the defaults in places (15 inter-stage variables, not 16), and asking for more
        // than it has fails the whole device.
        let mut limits =
            wgpu::Limits::default().or_worse_values_from(&adapter.limits()).using_resolution(adapter.limits());
        if ray_query {
            wanted |= ray_features;
            limits = limits.using_acceleration_structure_values(adapter.limits());
        }
        // The traced light and its depth, and the fog before clear things, come on top of the 16 textures
        // every GPU can read at once.
        limits.max_sampled_textures_per_shader_stage = adapter.limits().max_sampled_textures_per_shader_stage.min(32);
        // And large pictures one list more than the usual 8.
        let lists = limits.max_storage_buffers_per_shader_stage;
        limits.max_storage_buffers_per_shader_stage =
            adapter.limits().max_storage_buffers_per_shader_stage.min(10).max(lists);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("velay"),
            // Optional, and free to enable. PRIMITIVE_INDEX lets the ID buffer report which
            // triangle is under a pixel (else `IdBuffer::primitives` is `None`); TIMESTAMP_QUERY
            // times each pass on the GPU (else `FrameStats::gpu_ms` is `None`).
            required_features: adapter.features() & wanted,
            required_limits: limits,
            experimental_features: experimental,
            ..Default::default()
        }))
        .context("could not open the GPU device")?;
        Ok(Gpu { instance, adapter, device, queue })
    }

    /// Keeps what is compiled for this device in `folder` from now on, and starts from what an earlier run left
    /// there: a game's second start doesn't compile again, and doesn't stop to when something new comes into view.
    /// Call it before [`Renderer::new`](crate::Renderer::new). Any folder will do that is the game's own; what
    /// can't be read or written there is done without.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn keep_compiled(&self, folder: &std::path::Path) {
        crate::kept::keep(self, folder);
    }

    /// What to ask a device on `adapter` for so it can trace rays (traced shadows and
    /// occlusion): the feature to add to `required_features` and the token for
    /// `experimental_features`. Both are empty where the adapter has no ray queries. wgpu still
    /// marks them experimental, so they are asked for by name; `VELAY_RAY_TRACING=0` leaves them
    /// off (to see or test the fallback on a machine that has them).
    ///
    /// On a phone or a headset they are off unless the build asks (`export.ray_tracing`, which
    /// sets `VELAY_BUILD_RAY_TRACING`): once a device has them on, its driver keeps memory for
    /// them whether or not a ray is ever cast, over 100 MB on an iPhone 17 Pro.
    pub fn ray_query(adapter: &wgpu::Adapter) -> (wgpu::Features, wgpu::ExperimentalFeatures) {
        let mobile = cfg!(any(target_os = "ios", target_os = "visionos", target_os = "android"));
        let asked = !mobile || option_env!("VELAY_BUILD_RAY_TRACING") == Some("1");
        let has = adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
            && std::env::var("VELAY_RAY_TRACING").map_or(asked, |v| v != "0");
        if has {
            // SAFETY: the only experimental feature used is ray queries, through wgpu's validated
            // API; this accepts that the API itself may still have bugs.
            (wgpu::Features::EXPERIMENTAL_RAY_QUERY, unsafe { wgpu::ExperimentalFeatures::enabled() })
        } else {
            (wgpu::Features::empty(), wgpu::ExperimentalFeatures::disabled())
        }
    }

    /// Whether this device traces rays ([`velay_core::RayTracing`]): it has ray queries.
    pub fn ray_tracing(&self) -> bool {
        self.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    }

    pub fn adapter_name(&self) -> String {
        let info = self.adapter.get_info();
        format!("{} ({:?})", info.name, info.backend)
    }
}
