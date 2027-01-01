//! A ground's heights kept in a file (`Terrain.heights`): one square of a land too wide to work out at once,
//! which `level.partition {ground}` cut from the whole.

use std::path::Path;
use std::sync::{Arc, OnceLock};

/// What a height file begins with.
const MARK: &[u8; 8] = b"VELAYHT1";
/// The layer number under which a file keeps how firmly roads hold the ground.
const FIRM: u32 = u32::MAX;

/// What a height file holds: `cols` by `rows` samples, and one more all round of the ground beside it, so that
/// two squares side by side are lit alike where they meet.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Heights {
    pub cols: usize,
    pub rows: usize,
    /// Metres, row by row, `cols + 2` by `rows + 2` of them.
    pub around: Vec<f32>,
    /// For each of the terrain's `paint` that was laid on by hand, which and how much at each of the `cols` by
    /// `rows` samples, 0 to 1.
    pub painted: Vec<(usize, Vec<f32>)>,
    /// How firmly roads hold each sample; empty without any.
    pub firm: Vec<f32>,
}

impl Heights {
    /// The heights without those round about.
    pub fn own(&self) -> Vec<f32> {
        let wide = self.cols + 2;
        (1..=self.rows).flat_map(|r| &self.around[r * wide + 1..r * wide + 1 + self.cols]).copied().collect()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MARK.to_vec();
        let number = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
        let layers: Vec<(u32, &Vec<f32>)> = (self.painted.iter().map(|(i, v)| (*i as u32, v)))
            .chain((!self.firm.is_empty()).then_some((FIRM, &self.firm)))
            .collect();
        for v in [self.cols as u32, self.rows as u32, layers.len() as u32] {
            number(&mut out, v);
        }
        self.around.iter().for_each(|h| out.extend(h.to_le_bytes()));
        for (i, layer) in layers {
            number(&mut out, i);
            out.extend(layer.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8));
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Heights, String> {
        let mut rest = bytes.strip_prefix(MARK).ok_or("it is no height file (level.partition makes them)")?;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let (a, b) = rest.split_at_checked(n).ok_or("the height file ends too early")?;
            rest = b;
            Ok(a)
        };
        let number = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let [cols, rows, layers] = [number(take(4)?), number(take(4)?), number(take(4)?)];
        // (A file is only data: what it says of its own size is checked before it is believed.)
        if !(2..=8193).contains(&cols) || !(2..=8193).contains(&rows) || layers > 64 {
            return Err(format!("the height file says it is {cols} by {rows} with {layers} layers, which none is"));
        }
        let (cols, rows) = (cols as usize, rows as usize);
        let around: Vec<f32> = take((cols + 2) * (rows + 2) * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .map(|h| if h.is_finite() { h } else { 0.0 })
            .collect();
        let mut out = Heights { cols, rows, around, ..Default::default() };
        for _ in 0..layers {
            let i = number(take(4)?);
            let layer: Vec<f32> = take(cols * rows)?.iter().map(|v| *v as f32 / 255.0).collect();
            if i == FIRM {
                out.firm = layer;
            } else {
                out.painted.push((i as usize, layer));
            }
        }
        Ok(out)
    }
}

type Reader = fn(Option<&Path>, &str) -> Option<Arc<Heights>>;
static READER: OnceLock<Reader> = OnceLock::new();

/// Says how a height file is read from a project path: this crate reads no files itself. Only the first counts.
pub fn set_reader(read: Reader) {
    let _ = READER.set(read);
}

/// The heights at `key` in the project at `root`, or `None` where they can't be read (yet).
pub(crate) fn read(root: Option<&Path>, key: &str) -> Option<Arc<Heights>> {
    READER.get()?(root, key)
}
