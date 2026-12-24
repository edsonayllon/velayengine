//! Rendering into a texture someone else owns on Metal: the visionOS compositor's drawable (the
//! immersive space, `docs/export.md`), wrapped for wgpu the way `velay_xr` wraps OpenXR swapchain
//! images on Vulkan.

use anyhow::{Context, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLTexture, MTLTextureType};
use std::ffi::c_void;
use velay_core::World;
use velay_render::wgpu::{self, hal};
use velay_render::{Gpu, Renderer, View};

type Metal = hal::api::Metal;

/// The wgpu format for a Metal pixel format the compositor hands out (`MTLPixelFormat` raw value).
pub fn format_from_mtl(raw: u32) -> Option<wgpu::TextureFormat> {
    Some(match raw {
        70 => wgpu::TextureFormat::Rgba8Unorm,
        71 => wgpu::TextureFormat::Rgba8UnormSrgb,
        80 => wgpu::TextureFormat::Bgra8Unorm,
        81 => wgpu::TextureFormat::Bgra8UnormSrgb,
        115 => wgpu::TextureFormat::Rgba16Float,
        _ => return None,
    })
}

/// Renders `world` from `view` into the raw `id<MTLTexture>` at `texture` and waits for the GPU,
/// so the caller can present it straight after. Returns wgpu's handle on the texture (read it back
/// through this one: wgpu would zero-fill a texture it thinks was never written).
///
/// # Safety
/// `texture` is a live `MTLTexture` of `width`×`height` in `format`, created on `gpu`'s Metal
/// device, with render-target usage.
#[allow(clippy::too_many_arguments)]
pub unsafe fn render_into(
    gpu: &Gpu,
    renderer: &mut Renderer,
    world: &World,
    view: &View,
    texture: *mut c_void,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> Result<wgpu::Texture> {
    // SAFETY: the caller guarantees a live MTLTexture; retaining keeps it alive while wgpu uses it.
    let raw: Retained<ProtocolObject<dyn MTLTexture>> =
        unsafe { Retained::retain(texture.cast()) }.context("no texture (null)")?;
    let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
    // SAFETY: the raw texture matches the description passed with it.
    let hal_tex = unsafe {
        hal::metal::Device::texture_from_raw(
            raw,
            format,
            MTLTextureType::Type2D,
            1,
            1,
            hal::CopyExtent { width, height, depth: 1 },
            None,
        )
    };
    // SAFETY: the hal texture was made for this device's backend.
    let tex = unsafe {
        gpu.device.create_texture_from_hal::<Metal>(
            hal_tex,
            &wgpu::TextureDescriptor {
                label: Some("compositor eye"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
            wgpu::TextureUses::UNINITIALIZED,
        )
    };
    let target = tex.create_view(&Default::default());
    renderer.render_eye(gpu, world, view, &target, format, width, height);
    gpu.device
        .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(5)) })?;
    Ok(tex)
}

/// The raw `id<MTLTexture>` behind a wgpu texture (tests and host tooling).
///
/// # Safety
/// The pointer is valid while `tex` lives.
pub unsafe fn raw_texture(tex: &wgpu::Texture) -> Option<*mut c_void> {
    // SAFETY: as_hal on a Metal device returns its texture; the pointer is borrowed.
    let hal_tex = unsafe { tex.as_hal::<Metal>() }?;
    let p: *const ProtocolObject<dyn MTLTexture> = hal_tex.raw_handle();
    Some(p as *mut c_void)
}
