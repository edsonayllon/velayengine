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
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("velay"),
            // Optional, and free to enable. PRIMITIVE_INDEX lets the ID buffer report which
            // triangle is under a pixel (else `IdBuffer::primitives` is `None`); TIMESTAMP_QUERY
            // times each pass on the GPU (else `FrameStats::gpu_ms` is `None`).
            required_features: adapter.features() & (wgpu::Features::PRIMITIVE_INDEX | wgpu::Features::TIMESTAMP_QUERY),
            // The usual limits, lowered to what this adapter has: a simulator's GPU offers less
            // than the defaults in places (15 inter-stage variables, not 16), and asking for more
            // than it has fails the whole device.
            required_limits:
                wgpu::Limits::default().or_worse_values_from(&adapter.limits()).using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .context("could not open the GPU device")?;
        Ok(Gpu { instance, adapter, device, queue })
    }

    pub fn adapter_name(&self) -> String {
        let info = self.adapter.get_info();
        format!("{} ({:?})", info.name, info.backend)
    }
}
