//! The device the player opens on a phone, tablet or Vision Pro, with a command queue of a sensible
//! size. wgpu asks Metal for a queue of 4096 command buffers, where Metal's own default is 64, and
//! the driver sets memory aside for each as loading runs through them: on an iPhone 17 Pro a game's
//! peak while it loads was 837 MB with wgpu's queue and 587 MB with one of 64 (2026-12-22). The
//! system closes the app that peaks highest first, and a launch is when it peaks.

use objc2::Message as _;
use objc2_metal::MTLDevice as _;
use velay_render::wgpu::{self, hal};

type Metal = hal::api::Metal;

/// Command buffers the queue holds that haven't finished. Metal waits for one to finish when they
/// are all taken; the renderer submits each as it is recorded and has a few open at most.
const COMMAND_BUFFERS: usize = 64;

/// Opens `adapter`'s device as `request_device` does, on a queue of [`COMMAND_BUFFERS`]. `None`
/// where that can't be done, for the caller to ask wgpu for its own.
pub fn open(adapter: &wgpu::Adapter, desc: &wgpu::DeviceDescriptor<'_>) -> Option<(wgpu::Device, wgpu::Queue)> {
    // SAFETY: the raw device is only read, and kept alive by what is made from it.
    let raw = unsafe { adapter.as_hal::<Metal>() }?.raw_device().retain();
    let queue = raw.newCommandQueueWithMaxCommandBufferCount(COMMAND_BUFFERS)?;
    // SAFETY: the queue belongs to the device it is opened with, the features and limits are the
    // ones asked of wgpu, and an Apple GPU's timestamps are in nanoseconds (wgpu's own figure).
    let opened = unsafe {
        hal::OpenDevice::<Metal> {
            device: hal::metal::Device::device_from_raw(raw, desc.required_features, &desc.required_limits),
            queue: hal::metal::Queue::queue_from_raw(queue, 1.0),
        }
    };
    // SAFETY: `opened` was made from this adapter's own device just above.
    unsafe { adapter.create_device_from_hal(opened, desc) }
        .inspect_err(|e| log::warn!("the player's own Metal queue was refused ({e}); using wgpu's"))
        .ok()
}
