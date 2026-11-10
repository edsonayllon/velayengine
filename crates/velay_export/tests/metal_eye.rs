//! The visionOS immersive path's render step, on this Mac's Metal: a raw `MTLTexture` (as the
//! compositor hands out) is wrapped and rendered into, and matches a normal capture exactly.

#![cfg(target_vendor = "apple")]

use serde_json::json;
use velay_core::{Op, World, ops::apply_batch};
use velay_export::player::metal_eye::{format_from_mtl, raw_texture, render_into};
use velay_render::{Gpu, Renderer, View, wgpu};

#[test]
fn rendering_into_a_raw_metal_texture_matches_a_capture() {
    let Ok(gpu) = Gpu::headless() else { return };
    let mut w = World::new();
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3}, "Transform": {"rotation": [-40, 30, 0]}}},
        {"op": "spawn", "name": "cube", "components": {"Transform": {}, "MeshRenderer": {"material": {"base_color": [0.8, 0.3, 0.2, 1]}}}}
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    // An eye's asymmetric frustum, as the compositor reports it.
    let view =
        View::from_tangents(glam::Vec3::new(0.3, 0.4, 3.0), glam::Quat::IDENTITY, [-0.9, 0.7, 0.8, -0.8], 0.05, 100.0);
    let (wd, ht) = (320u32, 320u32);
    let format = format_from_mtl(81).unwrap(); // bgra8Unorm_srgb, the compositor's default colour format
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stand-in drawable"),
        size: wgpu::Extent3d { width: wd, height: ht, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut r = Renderer::new(&gpu);
    // SAFETY: `tex` lives across the call and matches the size and format given.
    let eye = unsafe {
        let raw = raw_texture(&tex).expect("a Metal texture");
        render_into(&gpu, &mut r, &w, &view, raw, wd, ht, format).unwrap()
    };
    // Read it back.
    let row = wd * 4;
    let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * ht) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        eye.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(ht) },
        },
        wgpu::Extent3d { width: wd, height: ht, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([enc.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
    let bgra = buf.slice(..).get_mapped_range().unwrap().to_vec();
    let capture = r.capture(&gpu, &w, &view, wd, ht).unwrap();
    let mut differ = 0;
    for (i, px) in capture.pixels().enumerate() {
        let b = &bgra[i * 4..i * 4 + 4];
        let same = (px[0] as i32 - b[2] as i32).abs() <= 1
            && (px[1] as i32 - b[1] as i32).abs() <= 1
            && (px[2] as i32 - b[0] as i32).abs() <= 1;
        if !same {
            differ += 1;
        }
    }
    assert_eq!(differ, 0, "the eye render matches a capture");
    let centre = capture.get_pixel(wd / 2 - 30, ht / 2).0;
    assert!(centre[0] > centre[2], "the cube is in view: {centre:?}");
}
