//! Pictures the person attaches to a request: pasted, or dropped on the window. Each is made ready
//! for the agent as it comes in, and kept in memory only. It is the person's screen or their
//! reference, not a file of the game, so nothing of it is written to the project.

use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use base64::Engine as _;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Rgba, RgbaImage};
use serde_json::{Value, json};

/// The most pictures one request carries: as many as stay in a row over the bar's words.
pub const MOST: usize = 6;

/// The longest edge sent, in pixels. Claude reads no more detail than this, and a conversation with
/// more than 20 pictures refuses any over 3000, so one big screenshot would stop every later turn.
const LONGEST: u32 = 2576;

/// A PNG over this many bytes goes as a JPEG. Screens and drawings compress well under it and stay
/// exact; photographs don't, and every turn sends the conversation's pictures again.
const HEAVY: usize = 1 << 20;

/// The thumbnail's edge, in pixels: the bar's tile at the densest display's scale.
const THUMB: u32 = 160;

/// A picture ready to send, and its thumbnail.
#[derive(Clone, Debug)]
pub struct Picture {
    /// Where the studio's renderer finds the thumbnail (a name in memory, not a file).
    pub thumb: String,
    media_type: &'static str,
    data: Arc<str>,
}

impl Picture {
    /// From an image file's bytes (PNG, JPEG, GIF, WebP or TIFF), turned the way its camera says.
    /// `root` is the project the studio shows, which the thumbnail's name is under.
    pub fn from_bytes(root: &Path, bytes: &[u8]) -> Result<Picture> {
        let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
        let mut decoder = reader.into_decoder().context("not a picture Velay can read")?;
        let turned = decoder.orientation()?;
        let mut img = DynamicImage::from_decoder(decoder).context("the picture is damaged")?;
        img.apply_orientation(turned);
        Picture::from_image(root, img)
    }

    /// From a file, by [`Picture::from_bytes`].
    pub fn from_file(root: &Path, file: &Path) -> Result<Picture> {
        Picture::from_bytes(root, &std::fs::read(file).with_context(|| format!("reading {}", file.display()))?)
    }

    /// From pixels (the clipboard's).
    pub fn from_image(root: &Path, img: DynamicImage) -> Result<Picture> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let img = if img.width().max(img.height()) > LONGEST {
            img.resize(LONGEST, LONGEST, FilterType::CatmullRom)
        } else {
            img
        };
        let img = img.into_rgba8();
        let thumb = format!("velay/pictures/{}.png", NEXT.fetch_add(1, Ordering::Relaxed));
        let small = DynamicImage::from(img.clone()).resize_to_fill(THUMB, THUMB, FilterType::Triangle);
        velay_assets::put(root.join(&thumb), png(&small)?);
        let whole = DynamicImage::from(img);
        let (mut media_type, mut bytes) = ("image/png", png(&whole)?);
        if bytes.len() > HEAVY {
            let mut out = Vec::new();
            on_white(whole.into_rgba8()).write_with_encoder(JpegEncoder::new_with_quality(&mut out, 90))?;
            if out.len() < bytes.len() {
                (media_type, bytes) = ("image/jpeg", out);
            }
        }
        let data = base64::engine::general_purpose::STANDARD.encode(bytes).into();
        Ok(Picture { thumb, media_type, data })
    }

    /// The image block a message to Claude carries it in.
    fn block(&self) -> Value {
        json!({"type": "image", "source": {"type": "base64", "media_type": self.media_type, "data": &*self.data}})
    }
}

/// A person's message to Claude: the pictures, then the words, which is the order it reads them
/// best in. A message of pictures alone has no text block (an empty one is refused).
pub fn content(text: &str, pictures: &[Picture]) -> Value {
    let mut blocks: Vec<Value> = pictures.iter().map(Picture::block).collect();
    if !text.is_empty() || blocks.is_empty() {
        blocks.push(json!({"type": "text", "text": text}));
    }
    Value::Array(blocks)
}

/// Whether a file's name says it's a picture. One of a kind that can't be read (HEIC) counts, so
/// the person hears why nothing was attached.
pub fn is_picture(file: &Path) -> bool {
    let ext = file.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    ["png", "jpg", "jpeg", "gif", "webp", "tif", "tiff", "bmp", "heic", "heif", "avif"].contains(&ext.as_str())
}

/// Whether `text` is one link and nothing else: what a browser leaves beside a copied picture.
pub fn is_link(text: &str) -> bool {
    let t = text.trim();
    ["http://", "https://", "data:", "file:"].iter().any(|s| t.starts_with(s)) && !t.contains(char::is_whitespace)
}

fn png(img: &DynamicImage) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// Laid over white, as a page would show it: a JPEG has no transparency.
fn on_white(mut img: RgbaImage) -> image::RgbImage {
    for Rgba([r, g, b, a]) in img.pixels_mut() {
        for c in [r, g, b] {
            *c = ((*c as u32 * *a as u32 + 255 * (255 - *a as u32)) / 255) as u8;
        }
    }
    DynamicImage::from(img).into_rgb8()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sent(p: &Picture) -> DynamicImage {
        let bytes = base64::engine::general_purpose::STANDARD.decode(&*p.data).unwrap();
        let format = if p.media_type == "image/png" { ImageFormat::Png } else { ImageFormat::Jpeg };
        image::load_from_memory_with_format(&bytes, format).unwrap()
    }

    #[test]
    fn a_picture_is_sent_no_larger_than_claude_reads() {
        let root = std::env::temp_dir();
        let screen = RgbaImage::from_fn(5120, 2880, |x, y| Rgba([(x / 200) as u8, (y / 200) as u8, 90, 255]));
        let p = Picture::from_image(&root, screen.into()).unwrap();
        assert_eq!((sent(&p).width(), sent(&p).height(), p.media_type), (2576, 1449, "image/png"));
        assert_eq!(velay_assets::image_size(&root.join(&p.thumb)), Some((THUMB, THUMB)), "its thumbnail is in memory");
        // Small ones go as they are, to the pixel.
        let dot = RgbaImage::from_pixel(3, 2, Rgba([10, 20, 30, 40]));
        assert_eq!(sent(&Picture::from_image(&root, dot.clone().into()).unwrap()).into_rgba8(), dot);
    }

    #[test]
    fn a_photograph_goes_as_a_jpeg() {
        let mut n = 1u32;
        let noise = RgbaImage::from_fn(1200, 900, |_, _| {
            n = n.wrapping_mul(1664525).wrapping_add(1013904223);
            Rgba([(n >> 24) as u8, (n >> 16) as u8, (n >> 8) as u8, 255])
        });
        let p = Picture::from_image(&std::env::temp_dir(), noise.into()).unwrap();
        assert_eq!((p.media_type, sent(&p).width()), ("image/jpeg", 1200));
    }

    #[test]
    fn every_kind_people_copy_can_be_read_and_the_rest_say_so() {
        let root = std::env::temp_dir();
        let img = DynamicImage::from(image::RgbImage::from_pixel(8, 8, image::Rgb([200, 30, 30])));
        for f in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::Gif, ImageFormat::WebP, ImageFormat::Tiff] {
            let mut out = Cursor::new(Vec::new());
            img.write_to(&mut out, f).unwrap();
            Picture::from_bytes(&root, out.get_ref()).unwrap_or_else(|e| panic!("{f:?}: {e:#}"));
        }
        assert!(Picture::from_bytes(&root, b"not a picture").is_err());
        assert!(
            is_picture(Path::new("a/Shot.PNG")) && is_picture(Path::new("b.heic")) && !is_picture(Path::new("c.rs"))
        );
        assert!(is_link("https://a.b/c.png\n") && !is_link("see https://a.b") && !is_link("hello"));
    }

    #[test]
    fn pictures_come_before_the_words_and_need_none() {
        let dot = RgbaImage::from_pixel(1, 1, Rgba([0; 4]));
        let p = [Picture::from_image(&std::env::temp_dir(), dot.into()).unwrap()];
        let kinds = |v: Value| v.as_array().unwrap().iter().map(|b| b["type"].clone()).collect::<Vec<_>>();
        assert_eq!(kinds(content("like this", &p)), ["image", "text"]);
        assert_eq!(kinds(content("", &p)), ["image"]);
        assert_eq!(kinds(content("make it red", &[])), ["text"]);
    }
}
