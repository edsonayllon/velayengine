//! KTX2 textures whose payload is Basis Universal (`KHR_texture_basisu` in glTF), decoded to
//! RGBA8 with Binomial's transcoder (feature `ktx2`). An XR runtime's controller models carry
//! their textures this way (UASTC with Zstandard supercompression on a Quest).

/// The KTX2 file signature.
const SIGNATURE: [u8; 12] = [0xAB, b'K', b'T', b'X', b' ', b'2', b'0', 0xBB, b'\r', b'\n', 0x1A, b'\n'];

/// Whether `bytes` are a KTX2 file.
pub(crate) fn is_ktx2(bytes: &[u8]) -> bool {
    bytes.starts_with(&SIGNATURE)
}

/// The top level of a KTX2 file's first image, as RGBA8.
#[cfg(feature = "ktx2")]
pub(crate) fn decode(bytes: &[u8]) -> anyhow::Result<image::RgbaImage> {
    use anyhow::{Context, bail};
    use basisu_c_sys::transcoder as bt;
    /// `TF_RGBA32` in the transcoder's C API.
    const RGBA32: u32 = 13;
    static INIT: std::sync::Once = std::sync::Once::new();
    // SAFETY: the transcoder's one-time global setup.
    INIT.call_once(|| unsafe { bt::bt_init() });
    let len = u32::try_from(bytes.len()).context("KTX2 file too large")?;
    // SAFETY: on native targets the C API takes plain addresses; `bytes` outlives the handle,
    // which is closed before returning.
    let handle = unsafe { bt::bt_ktx2_open(bytes.as_ptr() as u64, len) };
    if handle == 0 {
        bail!("not a KTX2 file the Basis transcoder can open");
    }
    struct Close(u64);
    impl Drop for Close {
        fn drop(&mut self) {
            // SAFETY: an open handle, closed once.
            unsafe { bt::bt_ktx2_close(self.0) };
        }
    }
    let _close = Close(handle);
    // SAFETY: an open handle; the output buffer holds width × height pixels.
    unsafe {
        if bt::bt_ktx2_start_transcoding(handle).is_err() {
            bail!("the KTX2 file's Basis data is unreadable");
        }
        let (w, h) = (bt::bt_ktx2_get_width(handle), bt::bt_ktx2_get_height(handle));
        if w == 0 || h == 0 || w > 16384 || h > 16384 {
            bail!("a {w}x{h} KTX2 image");
        }
        let mut pixels = vec![0u8; w as usize * h as usize * 4];
        let ok = bt::bt_ktx2_transcode_image_level(
            handle,
            0,
            0,
            0,
            pixels.as_mut_ptr() as u64,
            w * h,
            RGBA32,
            0,
            0,
            0,
            -1,
            -1,
            0,
        );
        if ok.is_err() {
            bail!("the Basis transcoder can't decode this KTX2 image (only UASTC is built in)");
        }
        image::RgbaImage::from_raw(w, h, pixels).context("KTX2 pixels")
    }
}

/// Without the `ktx2` feature, KTX2 images aren't decoded.
#[cfg(not(feature = "ktx2"))]
pub(crate) fn decode(_bytes: &[u8]) -> anyhow::Result<image::RgbaImage> {
    anyhow::bail!("KTX2 textures need velay_render's `ktx2` feature")
}

#[cfg(all(test, feature = "ktx2"))]
mod tests {
    #[test]
    fn a_controller_models_uastc_texture_decodes() {
        // An XR runtime's model isn't in the repo (it's the runtime's); set VELAY_KTX2_SAMPLE
        // to a .ktx2 file to run this.
        let Ok(path) = std::env::var("VELAY_KTX2_SAMPLE") else { return };
        let bytes = std::fs::read(path).unwrap();
        assert!(super::is_ktx2(&bytes));
        let img = super::decode(&bytes).unwrap();
        let first = *img.get_pixel(0, 0);
        assert!(img.width() > 0 && img.pixels().any(|p| *p != first), "a picture, not one flat colour");
    }
}
