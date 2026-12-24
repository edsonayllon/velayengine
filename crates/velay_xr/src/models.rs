//! The runtime's own controller models (`XR_FB_render_model`): Meta's glTF of each Touch
//! controller, loaded once the runtime has one for a hand and served to the renderer from memory
//! at [`velay_core::XrHand::MODEL_ASSETS`], so a game draws the real controller at its grip pose.
//!
//! A runtime offers a model only once the controller is known (connected, its profile reported),
//! so loading is tried again when the profiles change and every couple of seconds until both
//! are in. Meta's models use `KHR_texture_basisu` (KTX2) textures; the renderer draws the
//! geometry with its materials' own colours.

use openxr as xr;
use std::path::PathBuf;
use velay_core::XrHand;

/// The runtime's model paths, left and right.
const PATHS: [&str; 2] = ["/model_fb/controller/left", "/model_fb/controller/right"];
/// Seconds between tries while a model is missing.
const RETRY: f32 = 2.0;

pub(crate) struct Models {
    root: Option<PathBuf>,
    loaded: [bool; 2],
    wait: f32,
    logged: bool,
    /// The runtime's paths were listed: it refuses a model's properties until they are.
    enumerated: bool,
}

impl Models {
    pub fn new(root: Option<PathBuf>) -> Models {
        Models { root, loaded: [false; 2], wait: 0.0, logged: false, enumerated: false }
    }

    /// Which sides' models are loaded.
    pub fn loaded(&self) -> [bool; 2] {
        self.loaded
    }

    /// Tries the missing models now (`now`) or once `RETRY` has passed since the last try.
    pub fn update(&mut self, instance: &xr::Instance, session: &xr::Session<xr::Vulkan>, dt: f32, now: bool) {
        if self.loaded == [true; 2] {
            return;
        }
        self.wait -= dt;
        if !now && self.wait > 0.0 {
            return;
        }
        self.wait = RETRY;
        let Some(fns) = instance.exts().fb_render_model else { return };
        if !self.enumerated {
            match enumerate(session, &fns) {
                Ok(n) => {
                    log::info!("XR: the runtime has {n} render models");
                    self.enumerated = true;
                }
                Err(e) => {
                    log::warn!("XR render models: {e}");
                    return;
                }
            }
        }
        for (side, path) in PATHS.into_iter().enumerate() {
            if self.loaded[side] {
                continue;
            }
            match load(instance, session, &fns, path) {
                Ok((name, bytes)) => {
                    log::info!("XR controller model {side}: {name}, {} KB", bytes.len() / 1024);
                    if !self.logged {
                        self.logged = true;
                        log_gltf(&bytes);
                    }
                    let key = XrHand::MODEL_ASSETS[side];
                    velay_assets::put(velay_assets::resolve(self.root.as_deref(), key), bytes);
                    self.loaded[side] = true;
                }
                Err(e) => log::debug!("XR controller model {side}: {e}"),
            }
        }
    }
}

/// Lists the runtime's model paths (the two-call idiom), as it requires before any model's
/// properties are asked for. Returns how many there are.
fn enumerate(session: &xr::Session<xr::Vulkan>, fns: &xr::raw::RenderModelFB) -> Result<usize, String> {
    let mut count = 0u32;
    // SAFETY: a size query with no buffer.
    let r = unsafe { (fns.enumerate_render_model_paths)(session.as_raw(), 0, &mut count, std::ptr::null_mut()) };
    if r.into_raw() < 0 {
        return Err(format!("paths: {r}"));
    }
    let empty = xr::sys::RenderModelPathInfoFB {
        ty: xr::sys::RenderModelPathInfoFB::TYPE,
        next: std::ptr::null_mut(),
        path: xr::sys::Path::NULL,
    };
    let mut paths = vec![empty; count as usize];
    // SAFETY: `paths` holds `count` initialised entries.
    let r = unsafe { (fns.enumerate_render_model_paths)(session.as_raw(), count, &mut count, paths.as_mut_ptr()) };
    if r.into_raw() < 0 {
        return Err(format!("paths: {r}"));
    }
    Ok(count as usize)
}

/// The model at `path`: its name and glTF binary.
fn load(
    instance: &xr::Instance,
    session: &xr::Session<xr::Vulkan>,
    fns: &xr::raw::RenderModelFB,
    path: &str,
) -> Result<(String, Vec<u8>), String> {
    let path = instance.string_to_path(path).map_err(|e| format!("path: {e}"))?;
    let check = |r: xr::sys::Result, what: &str| if r.into_raw() < 0 { Err(format!("{what}: {r}")) } else { Ok(()) };
    // Several meshes and textures, as the Quest's own shell draws them.
    let mut caps = xr::sys::RenderModelCapabilitiesRequestFB {
        ty: xr::sys::RenderModelCapabilitiesRequestFB::TYPE,
        next: std::ptr::null_mut(),
        flags: xr::sys::RenderModelFlagsFB::SUPPORTS_GLTF_2_0_SUBSET_2,
    };
    let mut props = xr::sys::RenderModelPropertiesFB {
        ty: xr::sys::RenderModelPropertiesFB::TYPE,
        next: &mut caps as *mut _ as *mut std::ffi::c_void,
        vendor_id: 0,
        model_name: [0; xr::sys::MAX_RENDER_MODEL_NAME_SIZE_FB],
        model_key: xr::sys::RenderModelKeyFB::NULL,
        model_version: 0,
        flags: xr::sys::RenderModelFlagsFB::EMPTY,
    };
    // SAFETY: the session is live and `props` (with `caps` chained) outlives the call.
    check(unsafe { (fns.get_render_model_properties)(session.as_raw(), path, &mut props) }, "properties")?;
    if props.model_key == xr::sys::RenderModelKeyFB::NULL {
        return Err("no model yet".into());
    }
    let name = props.model_name.iter().take_while(|c| **c != 0).map(|c| *c as u8 as char).collect::<String>();
    let info = xr::sys::RenderModelLoadInfoFB {
        ty: xr::sys::RenderModelLoadInfoFB::TYPE,
        next: std::ptr::null_mut(),
        model_key: props.model_key,
    };
    let mut buffer = xr::sys::RenderModelBufferFB {
        ty: xr::sys::RenderModelBufferFB::TYPE,
        next: std::ptr::null_mut(),
        buffer_capacity_input: 0,
        buffer_count_output: 0,
        buffer: std::ptr::null_mut(),
    };
    // SAFETY: the two-call idiom: first the size, then into a buffer that large.
    check(unsafe { (fns.load_render_model)(session.as_raw(), &info, &mut buffer) }, "size")?;
    let mut bytes = vec![0u8; buffer.buffer_count_output as usize];
    buffer.buffer_capacity_input = bytes.len() as u32;
    buffer.buffer = bytes.as_mut_ptr();
    check(unsafe { (fns.load_render_model)(session.as_raw(), &info, &mut buffer) }, "load")?;
    bytes.truncate(buffer.buffer_count_output as usize);
    Ok((name, bytes))
}

/// Logs the glTF's JSON once in debug builds, so what a runtime's model holds can be read off a device.
fn log_gltf(bytes: &[u8]) {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return;
    }
    let len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let Some(json) = bytes.get(20..20 + len).and_then(|j| std::str::from_utf8(j).ok()) else { return };
    if !cfg!(debug_assertions) {
        return;
    }
    for (i, chunk) in json.as_bytes().chunks(800).enumerate() {
        log::info!("XR controller model json {i}: {}", String::from_utf8_lossy(chunk));
    }
}
