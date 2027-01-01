//! Pictures of any size on the disk, in pieces that can be read by themselves (`picture.cut`): a map of an island at a
//! texel a hand, a painted ceiling.
//!
//! `island.mosaic` says how large the picture is; beside it, `island.mosaic.parts` holds `overview.png`, the whole
//! picture at no more than [`OVERVIEW`] texels, and the finer levels (0 is the picture itself, each next half as wide) in
//! chunks of [`CHUNK`] squares each way. A square is [`INNER`] texels wide and is kept with [`EDGE`] more of what is
//! around it on every side, as a picture of its own: JPEG, or PNG where something in the chunk is see-through.

use anyhow::{Context, Result, ensure};
use image::RgbaImage;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Texels of a square that are its own, and those on each side that are its neighbours'.
pub(crate) const INNER: u32 = 128;
pub(crate) const EDGE: u32 = 4;
pub(crate) const WIDE: u32 = INNER + 2 * EDGE;
/// Squares of a chunk, each way.
const CHUNK: u32 = 8;
/// The longest side of the overview, and of the finest level that isn't in chunks.
pub(crate) const OVERVIEW: u32 = 1024;
/// The longest side of a picture there is room for.
pub const LARGEST: u32 = 65536;
const MARK: &[u8; 8] = b"VELAYMO1";
/// The extension of such a picture.
pub const MOSAIC: &str = "mosaic";

/// What the file says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Mosaic {
    version: u32,
    /// Texels, across and down.
    pub size: [u32; 2],
    /// How many levels are in chunks.
    pub levels: u32,
}

/// A level's size in texels.
pub(crate) fn level_size(size: [u32; 2], level: u32) -> [u32; 2] {
    size.map(|s| (s >> level).max(1))
}

/// How many squares it has each way.
pub(crate) fn squares(size: [u32; 2], level: u32) -> [u32; 2] {
    level_size(size, level).map(|s| s.div_ceil(INNER))
}

pub(crate) fn is_mosaic(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == MOSAIC)
}

fn parts_of(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".parts");
    path.with_file_name(name)
}

fn chunk_path(path: &Path, level: u32, at: [u32; 2]) -> PathBuf {
    parts_of(path).join(format!("{level}")).join(format!("{}_{}.part", at[0], at[1]))
}

impl Mosaic {
    /// Reads what the file says of its picture.
    pub fn open(path: &Path) -> Result<Mosaic> {
        let bytes = velay_assets::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        let m: Mosaic =
            serde_json::from_slice(&bytes).with_context(|| format!("{} isn't a cut picture", path.display()))?;
        ensure!(m.version == 1, "{} was cut by a newer Velay", path.display());
        let [w, h] = m.size;
        ensure!(
            w > 0 && h > 0 && w.max(h) <= LARGEST && m.levels == levels_of(m.size),
            "{} is damaged: cut it again with picture.cut",
            path.display()
        );
        Ok(m)
    }

    /// The whole of it, small.
    pub(crate) fn overview(path: &Path) -> Result<RgbaImage> {
        let file = parts_of(path).join("overview.png");
        let bytes = velay_assets::read(&file).with_context(|| format!("cannot read {}", file.display()))?;
        Ok(image::load_from_memory(&bytes).with_context(|| format!("cannot decode {}", file.display()))?.to_rgba8())
    }
}

fn levels_of(size: [u32; 2]) -> u32 {
    (0..).find(|l| level_size(size, *l).iter().all(|s| *s <= OVERVIEW)).unwrap_or(0)
}

/// The chunk that holds a square.
pub(crate) fn chunk_of(square: [u32; 2]) -> [u32; 2] {
    square.map(|s| s / CHUNK)
}

/// A chunk's file.
pub(crate) fn read_chunk(path: &Path, level: u32, chunk: [u32; 2]) -> Result<Vec<u8>> {
    let file = chunk_path(path, level, chunk);
    velay_assets::read(&file).with_context(|| format!("cannot read {}", file.display()))
}

/// One square out of its chunk, [`WIDE`] texels each way.
pub(crate) fn square_in(chunk: &[u8], square: [u32; 2]) -> Result<RgbaImage> {
    let [x, y] = square.map(|s| (s % CHUNK) as usize);
    let k = x + y * CHUNK as usize;
    ensure!(chunk.starts_with(MARK), "not a part of a cut picture");
    let word = |k: usize| {
        let at = MARK.len() + k * 4;
        chunk.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")) as usize)
    };
    let (from, to) = word(k).zip(word(k + 1)).context("a part of a cut picture is cut short")?;
    let bytes = chunk.get(from..to).filter(|b| !b.is_empty()).context("a part of a cut picture lacks a square")?;
    let img = image::load_from_memory(bytes).context("a square of a cut picture is damaged")?.into_rgba8();
    ensure!(img.dimensions() == (WIDE, WIDE), "a square of a cut picture has the wrong size");
    Ok(img)
}

/// Where the whole picture comes from: one file, or sheets that lie side by side.
#[derive(Clone, Debug)]
pub enum Sheets {
    One(PathBuf),
    /// Files by column and row, all of one size.
    Grid(Vec<Vec<PathBuf>>),
}

impl Sheets {
    /// `from` as a path, or with `{x}` and `{y}` in its name for sheets counted from 0 or from 1, rightward and down.
    pub fn find(from: &Path) -> Result<Sheets> {
        let text = from.to_string_lossy();
        if !text.contains("{x}") && !text.contains("{y}") {
            return Ok(Sheets::One(from.to_path_buf()));
        }
        ensure!(text.contains("{x}") && text.contains("{y}"), "sheets need both {{x}} and {{y}} in their name");
        let at = |x: u32, y: u32| PathBuf::from(text.replace("{x}", &x.to_string()).replace("{y}", &y.to_string()));
        let first = (0..=1).find(|k| at(*k, *k).exists());
        let first = first.with_context(|| format!("no sheet {} nor {}", at(0, 0).display(), at(1, 1).display()))?;
        let count = |f: &dyn Fn(u32) -> PathBuf| (first..).take_while(|k| f(*k).exists()).count() as u32;
        let (across, down) = (count(&|x| at(x, first)), count(&|y| at(first, y)));
        let rows: Vec<Vec<PathBuf>> =
            (0..down).map(|y| (0..across).map(|x| at(x + first, y + first)).collect()).collect();
        if let Some(gone) = rows.iter().flatten().find(|p| !p.exists()) {
            anyhow::bail!("{across} by {down} sheets, but {} isn't there", gone.display());
        }
        Ok(Sheets::Grid(rows))
    }

    fn size(&self) -> Result<[u32; 2]> {
        let of = |p: &Path| image::image_dimensions(p).with_context(|| format!("cannot read {}", p.display()));
        match self {
            Sheets::One(p) => of(p).map(|(w, h)| [w, h]),
            Sheets::Grid(rows) => {
                let (w, h) = of(&rows[0][0])?;
                for p in rows.iter().flatten() {
                    let own = of(p)?;
                    ensure!(own == (w, h), "{} is {own:?}, and the first sheet ({w}, {h})", p.display());
                }
                let whole = |n: usize, s: u32| (n as u32).saturating_mul(s);
                Ok([whole(rows[0].len(), w), whole(rows.len(), h)])
            }
        }
    }

    /// Writes it all, row after row.
    fn lay(&self, to: &mut impl Write) -> Result<()> {
        let open = |p: &Path| -> Result<RgbaImage> {
            let mut reader = image::ImageReader::open(p)?.with_guessed_format()?;
            // (It is the person's own file, and may well be larger than the usual limits allow.)
            reader.no_limits();
            Ok(reader.decode().with_context(|| format!("cannot decode {}", p.display()))?.into_rgba8())
        };
        match self {
            Sheets::One(p) => to.write_all(open(p)?.as_raw())?,
            Sheets::Grid(rows) => {
                for row in rows {
                    let sheets = row.iter().map(|p| open(p)).collect::<Result<Vec<_>>>()?;
                    for y in 0..sheets[0].height() {
                        for s in &sheets {
                            let line = s.width() as usize * 4;
                            to.write_all(&s.as_raw()[y as usize * line..][..line])?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// A level of the picture while it is cut: its rows in a file, so that none of it need fit in memory.
struct Rows {
    file: std::fs::File,
    size: [u32; 2],
}

impl Rows {
    /// Rows `from..from + count`, as if the picture went on and on.
    fn read(&mut self, from: i64, count: u32) -> Result<Vec<u8>> {
        let line = self.size[0] as usize * 4;
        let mut out = vec![0; line * count as usize];
        let (mut k, high) = (0, self.size[1] as i64);
        while k < count as i64 {
            let y = (from + k).rem_euclid(high);
            let run = (high - y).min(count as i64 - k);
            self.file.seek(SeekFrom::Start(y as u64 * line as u64))?;
            self.file.read_exact(&mut out[k as usize * line..][..run as usize * line])?;
            k += run;
        }
        Ok(out)
    }
}

/// Cuts a picture into `to` (`something.mosaic` and a folder beside it). Takes room on the disk for the picture as it
/// is, four bytes a texel and a third more, until it is done.
pub fn cut(from: &Sheets, to: &Path) -> Result<Mosaic> {
    ensure!(is_mosaic(to), "{} has to end in .{MOSAIC}", to.display());
    let size = from.size()?;
    let [w, h] = size;
    ensure!(w.max(h) <= LARGEST, "the picture is {w} by {h}: {LARGEST} either way is the most");
    let levels = levels_of(size);
    ensure!(levels > 0, "the picture is only {w} by {h}: use it as it is");
    let parts = parts_of(to);
    // (Made beside what is there, which serves until this one is whole.)
    let making = parts.with_extension("making");
    if making.exists() {
        std::fs::remove_dir_all(&making)?;
    }
    std::fs::create_dir_all(&making).with_context(|| format!("cannot write to {}", making.display()))?;
    let made = cut_into(from, size, levels, &making);
    if made.is_err() {
        let _ = std::fs::remove_dir_all(&making);
    }
    made?;
    if parts.exists() {
        std::fs::remove_dir_all(&parts)?;
    }
    std::fs::rename(&making, &parts)?;
    let m = Mosaic { version: 1, size, levels };
    std::fs::write(to, serde_json::to_vec_pretty(&m)?)?;
    Ok(m)
}

fn cut_into(from: &Sheets, size: [u32; 2], levels: u32, dir: &Path) -> Result<()> {
    let open = |level: u32| -> Result<std::fs::File> {
        let at = dir.join(format!("{level}.rows"));
        Ok(std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(at)?)
    };
    let mut rows = Rows { file: open(0)?, size };
    {
        let mut to = std::io::BufWriter::with_capacity(1 << 20, &mut rows.file);
        from.lay(&mut to)?;
        to.flush()?;
    }
    let long = size[0] as u64 * size[1] as u64 * 4;
    ensure!(rows.file.metadata()?.len() == long, "the picture isn't as large as its file says");
    for level in 0..levels {
        let folder = dir.join(format!("{level}"));
        std::fs::create_dir_all(&folder)?;
        let [across, down] = squares(rows.size, 0).map(|s| s.div_ceil(CHUNK));
        for y in 0..down {
            let from = y as i64 * (CHUNK * INNER) as i64 - EDGE as i64;
            let band = rows.read(from, CHUNK * INNER + 2 * EDGE)?;
            cut_band(&band, rows.size, y, across, &folder)?;
        }
        // The next, half as wide.
        let next = level_size(size, level + 1);
        let mut to = std::io::BufWriter::with_capacity(1 << 20, open(level + 1)?);
        let mut y = 0;
        while y < next[1] {
            let n = (next[1] - y).min(256);
            let high = (n * 2).min(rows.size[1]);
            let band = RgbaImage::from_raw(rows.size[0], high, rows.read(y as i64 * 2, high)?).expect("its own size");
            let half = crate::resources::halve(&band, false);
            ensure!(half.dimensions() == (next[0], n), "a band of {:?} halved to {:?}", next, half.dimensions());
            to.write_all(half.as_raw())?;
            y += n;
        }
        rows = Rows { file: to.into_inner().map_err(|e| e.into_error())?, size: next };
        std::fs::remove_file(dir.join(format!("{level}.rows")))?;
    }
    let [w, h] = rows.size;
    let all = rows.read(0, h)?;
    RgbaImage::from_raw(w, h, all).expect("its own size").save(dir.join("overview.png"))?;
    std::fs::remove_file(dir.join(format!("{levels}.rows")))?;
    Ok(())
}

/// Cuts the chunks of row `y` out of the rows they and their edges lie in.
fn cut_band(band: &[u8], [w, h]: [u32; 2], y: u32, across: u32, folder: &Path) -> Result<()> {
    let next = std::sync::atomic::AtomicU32::new(0);
    let work = || -> Result<()> {
        loop {
            let x = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if x >= across {
                return Ok(());
            }
            let mut offsets = Vec::new();
            let mut blobs = Vec::new();
            let head = MARK.len() + ((CHUNK * CHUNK + 1) * 4) as usize;
            for k in 0..CHUNK * CHUNK {
                offsets.push((head + blobs.len()) as u32);
                let at = [x * CHUNK + k % CHUNK, y * CHUNK + k / CHUNK];
                if at[0] * INNER >= w || at[1] * INNER >= h {
                    continue;
                }
                let img = RgbaImage::from_fn(WIDE, WIDE, |i, j| {
                    let u = (at[0] as i64 * INNER as i64 + i as i64 - EDGE as i64).rem_euclid(w as i64) as usize;
                    let v = (k / CHUNK * INNER + j) as usize;
                    let t = (v * w as usize + u) * 4;
                    image::Rgba([band[t], band[t + 1], band[t + 2], band[t + 3]])
                });
                let mut out = std::io::Cursor::new(Vec::new());
                if img.pixels().all(|p| p.0[3] == 255) {
                    let solid = image::DynamicImage::ImageRgba8(img).into_rgb8();
                    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92).encode_image(&solid)?;
                } else {
                    img.write_to(&mut out, image::ImageFormat::Png)?;
                }
                blobs.extend(out.into_inner());
            }
            offsets.push((head + blobs.len()) as u32);
            let mut all = MARK.to_vec();
            all.extend(offsets.iter().flat_map(|o| o.to_le_bytes()));
            all.extend(blobs);
            std::fs::write(folder.join(format!("{x}_{y}.part")), all)?;
        }
    };
    let hands = std::thread::available_parallelism().map_or(1, |n| n.get()).min(across as usize);
    std::thread::scope(|s| {
        let all: Vec<_> = (0..hands).map(|_| s.spawn(work)).collect();
        all.into_iter().try_for_each(|t| t.join().expect("a hand that cuts"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose every texel tells where it is, in colours that change slowly.
    fn picture(w: u32, h: u32, clear: bool) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| {
            let a = if clear && x < 200 { 90 } else { 255 };
            image::Rgba([(x * 255 / w) as u8, (y * 255 / h) as u8, ((x + y) / 16 % 256) as u8, a])
        })
    }

    fn near(a: image::Rgba<u8>, b: image::Rgba<u8>, by: u8) -> bool {
        a.0.iter().zip(b.0).all(|(a, b)| a.abs_diff(b) <= by)
    }

    #[test]
    fn a_cut_picture_is_the_picture() {
        let dir = std::env::temp_dir().join("velay_mosaic_cut");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // (Odd on purpose, and more than two chunks each way.)
        let img = picture(2501, 2200, true);
        img.save(dir.join("whole.png")).unwrap();
        for y in 0..2 {
            for x in 0..2 {
                let (w, h) = (1250, 1100);
                let sheet = image::imageops::crop_imm(&img, x * w, y * h, w, h).to_image();
                sheet.save(dir.join(format!("sheet_{}_{}.png", x + 1, y + 1))).unwrap();
            }
        }
        for (from, name, w) in [("whole.png", "a.mosaic", 2501), ("sheet_{x}_{y}.png", "b.mosaic", 2500)] {
            let to = dir.join(name);
            let m = cut(&Sheets::find(&dir.join(from)).unwrap(), &to).unwrap();
            assert_eq!((m.size, m.levels), ([w, 2200], 2));
            assert_eq!(Mosaic::open(&to).unwrap(), m);
            for square in [[0, 0], [1, 3], [7, 8], [8, 7], [19, 17]] {
                let s = square_in(&read_chunk(&to, 0, chunk_of(square)).unwrap(), square).unwrap();
                for (i, j) in [(0, 0), (4, 4), (70, 9), (131, 131), (135, 2)] {
                    let of = |k: u32, i: u32, n: u32| (k as i64 * 128 + i as i64 - 4).rem_euclid(n as i64) as u32;
                    let want = img.get_pixel(of(square[0], i, w), of(square[1], j, 2200));
                    // (At the far side the last texels lie beside the first, which JPEG smears.)
                    let edge = square[0] == 19 || square == [0, 0] || square[1] == 17;
                    if !edge {
                        assert!(near(*s.get_pixel(i, j), *want, 8), "{square:?} {i} {j}: {want:?}");
                    }
                }
            }
            let half = square_in(&read_chunk(&to, 1, [0, 0]).unwrap(), [3, 2]).unwrap();
            assert!(near(*half.get_pixel(50, 60), *img.get_pixel((3 * 128 + 46) * 2, (2 * 128 + 56) * 2), 8));
            assert_eq!(Mosaic::overview(&to).unwrap().dimensions(), (625, 550));
            let left: Vec<_> = std::fs::read_dir(parts_of(&to)).unwrap().map(|f| f.unwrap().file_name()).collect();
            assert_eq!(left.len(), 3, "two levels and the overview: {left:?}");
        }
        let small = dir.join("small.png");
        picture(300, 200, false).save(&small).unwrap();
        let why = cut(&Sheets::One(small), &dir.join("c.mosaic")).unwrap_err().to_string();
        assert!(why.contains("use it as it is"), "{why}");
        assert!(Sheets::find(&dir.join("none_{x}_{y}.png")).is_err());
        assert!(square_in(b"junk", [0, 0]).is_err());
    }
}
