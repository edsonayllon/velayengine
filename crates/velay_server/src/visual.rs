//! Image tools for agents: contact sheets (many frames in one image, labelled, so a vision model
//! sees motion at a glance) and golden-image comparison with a diff picture.

use image::{Rgba, RgbaImage};

/// 5×7 glyphs for labels: digits, capitals and the few characters labels use. Each row is 5 bits, MSB left.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        's' => [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        _ => [0; 7],
    }
}

/// Draws `text` at (x, y) in white on a dark box, `scale` pixels per glyph dot.
pub fn draw_label(img: &mut RgbaImage, x: u32, y: u32, text: &str, scale: u32) {
    let n = text.chars().count() as u32;
    let (bw, bh) = (n * 6 * scale + 2 * scale, 9 * scale);
    for py in y..(y + bh).min(img.height()) {
        for px in x..(x + bw).min(img.width()) {
            let p = img.get_pixel_mut(px, py);
            for c in p.0.iter_mut().take(3) {
                *c = (*c as u32 * 3 / 10) as u8;
            }
        }
    }
    for (i, ch) in text.chars().enumerate() {
        let g = glyph(ch);
        let gx = x + scale + i as u32 * 6 * scale;
        for (row, bits) in g.iter().enumerate() {
            for col in 0..5 {
                if bits & (0x10 >> col) == 0 {
                    continue;
                }
                for dy in 0..scale {
                    for dx in 0..scale {
                        let (px, py) = (gx + col * scale + dx, y + scale + row as u32 * scale + dy);
                        if px < img.width() && py < img.height() {
                            img.put_pixel(px, py, Rgba([255, 255, 255, 255]));
                        }
                    }
                }
            }
        }
    }
}

/// Lays frames out in a grid (`columns` wide, or roughly square), each with its label.
pub fn contact_sheet(frames: &[(RgbaImage, String)], columns: Option<u32>) -> RgbaImage {
    let n = frames.len().max(1) as u32;
    let cols = columns.unwrap_or_else(|| (n as f64).sqrt().ceil() as u32).clamp(1, n);
    let rows = n.div_ceil(cols);
    let (fw, fh) = frames.first().map(|(f, _)| f.dimensions()).unwrap_or((16, 16));
    let gap = 4;
    let mut sheet =
        RgbaImage::from_pixel(cols * fw + (cols + 1) * gap, rows * fh + (rows + 1) * gap, Rgba([24, 24, 28, 255]));
    let scale = (fh / 60).clamp(1, 4);
    for (i, (frame, label)) in frames.iter().enumerate() {
        let (cx, cy) = (i as u32 % cols, i as u32 / cols);
        let (x0, y0) = (gap + cx * (fw + gap), gap + cy * (fh + gap));
        image::imageops::replace(&mut sheet, frame, x0 as i64, y0 as i64);
        draw_label(&mut sheet, x0 + 2, y0 + 2, label, scale);
    }
    sheet
}

/// The result of comparing a capture with a golden image.
pub struct Comparison {
    /// 1 minus the mean absolute RGB difference (0..1; 1 is identical).
    pub similarity: f64,
    /// Fraction of pixels whose largest channel difference exceeds the threshold.
    pub changed_fraction: f64,
    /// The capture dimmed to grey, with changed pixels in red.
    pub diff: RgbaImage,
}

/// Compares two images of the same size. `threshold` is the per-channel difference (0..255)
/// above which a pixel counts as changed.
pub fn compare(actual: &RgbaImage, golden: &RgbaImage, threshold: u8) -> Comparison {
    let (w, h) = actual.dimensions();
    let mut diff = RgbaImage::new(w, h);
    let (mut sum, mut changed) = (0u64, 0u64);
    for ((a, g), d) in actual.pixels().zip(golden.pixels()).zip(diff.pixels_mut()) {
        let mut maxd = 0u8;
        for c in 0..3 {
            let delta = a.0[c].abs_diff(g.0[c]);
            sum += delta as u64;
            maxd = maxd.max(delta);
        }
        if maxd > threshold {
            changed += 1;
            *d = Rgba([255, (255 - maxd) / 3, (255 - maxd) / 3, 255]);
        } else {
            let grey = ((a.0[0] as u32 + a.0[1] as u32 + a.0[2] as u32) / 3 / 3 + 20) as u8;
            *d = Rgba([grey, grey, grey, 255]);
        }
    }
    let px = (w as u64 * h as u64).max(1);
    Comparison {
        similarity: 1.0 - sum as f64 / (px as f64 * 3.0 * 255.0),
        changed_fraction: changed as f64 / px as f64,
        diff,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_images_are_similar() {
        let a = RgbaImage::from_pixel(8, 8, Rgba([10, 200, 30, 255]));
        let c = compare(&a, &a, 8);
        assert_eq!(c.similarity, 1.0);
        assert_eq!(c.changed_fraction, 0.0);
        let mut b = a.clone();
        b.put_pixel(0, 0, Rgba([255, 0, 0, 255]));
        let c = compare(&b, &a, 8);
        assert!(c.similarity < 1.0 && (c.changed_fraction - 1.0 / 64.0).abs() < 1e-9);
    }

    #[test]
    fn sheet_has_a_cell_per_frame() {
        let f = RgbaImage::from_pixel(32, 18, Rgba([0, 0, 0, 255]));
        let frames: Vec<_> = (0..5).map(|i| (f.clone(), format!("t={i}"))).collect();
        let s = contact_sheet(&frames, None);
        assert_eq!(s.dimensions(), (3 * 32 + 4 * 4, 2 * 18 + 3 * 4));
    }
}
