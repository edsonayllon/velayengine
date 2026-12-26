//! Text in the world's scripts: letters that join (Arabic) or stack (Hindi, Thai), run right to
//! left (Hebrew), or have no spaces to break lines at (Chinese, Japanese, Thai).
//!
//! Plain Latin, Greek and Cyrillic keep to [`crate::layout`], which sets one glyph after another.
//! Anything else comes here, and goes through what a browser does:
//!
//! 1. each character finds a font that has it: the element's own, then `Language.fonts`;
//! 2. the bidirectional algorithm (UAX 9) says which way each stretch runs;
//! 3. HarfBuzz's shaper (`harfrust`) turns each stretch of one font and script into glyphs;
//! 4. lines break where the script allows (UAX 14, with a dictionary model for Thai, Khmer, Lao
//!    and Burmese), Chinese and Japanese by their own rules for what may start a line, and Korean
//!    at its spaces.
//!
//! Widths are worked out once for one em and scaled, so trying many wrap widths costs little.

use crate::{Fonts, Glyph, Line};
use ab_glyph::{Font as _, GlyphId};
use icu_segmenter::options::{LineBreakOptions, LineBreakWordOption};
use icu_segmenter::{GraphemeClusterSegmenter, LineSegmenter, LineSegmenterBorrowed};
use std::ops::Range;
use std::sync::OnceLock;
use unicode_bidi::{Level, ParagraphBidiInfo};
use unicode_script::{Script, UnicodeScript};

/// Whether `text` holds a character that must be shaped (or may break a line where there is no
/// space): anything but the plain letters, digits and signs of Latin, Greek and Cyrillic.
pub(crate) fn needed(text: &str) -> bool {
    !text.is_ascii() && text.chars().any(|c| !plain(c))
}

fn plain(c: char) -> bool {
    matches!(u32::from(c),
        0..=0x2ff          // Latin and its spacing modifiers
        | 0x370..=0x482    // Greek, Cyrillic (up to its combining marks)
        | 0x48a..=0x52f    // Cyrillic
        | 0x1e00..=0x1fff  // Latin and Greek with accents
        | 0x2010..=0x2029  // dashes, quotes, the ellipsis
        | 0x202f..=0x205f  // more punctuation and spaces
        | 0x2070..=0x2e7f  // currency, arrows, mathematics, boxes, shapes
        | 0xe000..=0xf8ff  // private use: an icon font's
        | 0xfb00..=0xfb06  // Latin ligatures
        | 0xfffd
    )
}

/// Characters that say how text runs or joins and are never drawn.
fn unseen(c: char) -> bool {
    matches!(u32::from(c), 0xad | 0x61c | 0x200b..=0x200f | 0x202a..=0x202e | 0x2060..=0x206f | 0xfe00..=0xfe0f | 0xfeff)
}

/// Whether a font is judged by whether it has `c` (a space or an unseen character is no reason
/// to change font).
pub(crate) fn wants_glyph(c: char) -> bool {
    !c.is_whitespace() && !c.is_control() && !unseen(c)
}

/// Scripts whose letters touch along a line, where a seam shows if each glyph is moved to a whole
/// pixel: the cursive ones, and those hung from a headline.
fn touches(s: Script) -> bool {
    use Script::*;
    matches!(
        s,
        Arabic
            | Syriac
            | Mongolian
            | Nko
            | Mandaic
            | Adlam
            | Hanifi_Rohingya
            | Devanagari
            | Bengali
            | Gurmukhi
            | Tibetan
    )
}

/// A character of a paragraph: where it is, and the font and script it is set in.
#[derive(Clone, Copy)]
struct Char {
    at: usize,
    font: u32,
    script: Script,
}

/// A stretch of a paragraph that no line break falls inside.
struct Piece {
    range: Range<usize>,
    /// Its width at one em, and without the spaces it ends in.
    width: f32,
    ink: f32,
}

struct Paragraph {
    text: String,
    chars: Vec<Char>,
    rtl: bool,
    /// Something in it runs right to left, so stretches may be drawn in another order.
    mixed: bool,
    pieces: Vec<Piece>,
}

/// A text measured and ready to be broken into lines.
pub(crate) struct Shaped {
    paragraphs: Vec<Paragraph>,
    /// Characters no font here has.
    pub missing: String,
}

/// A line of a [`Shaped`] text: its paragraph, its characters, and its width at one em.
pub(crate) type Span = (usize, Range<usize>, f32);

impl Shaped {
    pub fn new(fonts: &mut Fonts, base: u32, text: &str) -> Shaped {
        let mut missing = String::new();
        let paragraphs =
            text.split('\n').map(|t| Paragraph::new(fonts, base, t.trim_end_matches('\r').to_string(), &mut missing));
        Shaped { paragraphs: paragraphs.collect(), missing }
    }

    /// Greedy wrap at `width` ems (0 = never).
    pub fn wrap(&self, width: f32) -> Vec<Span> {
        let mut out = Vec::new();
        for (p, para) in self.paragraphs.iter().enumerate() {
            let mut line = 0..0;
            // The line's width with the spaces it ends in, and without.
            let (mut full, mut ink) = (0.0f32, 0.0f32);
            for piece in &para.pieces {
                if width > 0.0 && !line.is_empty() && full + piece.ink > width {
                    out.push((p, trimmed(&para.text, line), ink));
                    (line, full) = (piece.range.start..piece.range.start, 0.0);
                }
                line.end = piece.range.end;
                ink = full + piece.ink;
                full += piece.width;
            }
            out.push((p, trimmed(&para.text, line), ink));
        }
        out
    }

    /// [`Shaped::wrap`] into even lines: the narrowest width that takes no more of them.
    pub fn wrap_even(&self, width: f32) -> Vec<Span> {
        let mut best = self.wrap(width);
        if width <= 0.0 || best.len() < 2 {
            return best;
        }
        let (mut lo, mut hi) = (width * 0.3, width);
        for _ in 0..10 {
            let mid = (lo + hi) * 0.5;
            let lines = self.wrap(mid);
            // Narrower must not push a long word past the edge it had.
            let widest = |l: &[Span]| l.iter().map(|s| s.2).fold(0.0, f32::max);
            if lines.len() <= best.len() && widest(&lines) <= width.max(widest(&best)) {
                (hi, best) = (mid, lines);
            } else {
                lo = mid;
            }
        }
        best
    }

    /// Sets a line in glyphs at `px` pixels an em.
    pub fn set(&self, fonts: &Fonts, span: &Span, px: f32) -> Line {
        self.paragraphs[span.0].set(fonts, span.1.clone(), px)
    }

    /// Sets a line that was cut short, ending in "…" and within `width` ems (0 = no limit).
    pub fn set_cut(&self, fonts: &mut Fonts, base: u32, span: &Span, px: f32, width: f32) -> Line {
        let para = &self.paragraphs[span.0];
        let text = &para.text[span.1.clone()];
        let ends: Vec<usize> = GraphemeClusterSegmenter::new().segment_str(text).collect();
        let cut = |fonts: &mut Fonts, end: usize| {
            // No dangling space or punctuation before the ellipsis.
            let kept = text[..end].trim_end_matches([' ', ',', '.', ';', ':', '、', '。', '，', '،', '؛']);
            let mut p = Paragraph::new(fonts, base, format!("{kept}…"), &mut String::new());
            // It reads the way the whole did, whichever part is left.
            p.rtl = para.rtl;
            p.set(fonts, 0..p.text.len(), px)
        };
        // The most of it that fits: the first `lo` ends do, the `hi`th doesn't.
        let (mut lo, mut hi) = (0, ends.len());
        while width > 0.0 && lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if cut(fonts, ends[mid]).width <= width * px { lo = mid } else { hi = mid }
        }
        let last = if width > 0.0 { ends.get(lo) } else { ends.last() };
        cut(fonts, last.copied().unwrap_or(0))
    }
}

/// `range` without the spaces it ends in.
fn trimmed(text: &str, range: Range<usize>) -> Range<usize> {
    range.start..range.start + text[range.clone()].trim_end().len()
}

/// Where lines may break in the language showing.
fn segmenter(language: &str) -> LineSegmenterBorrowed<'static> {
    static ANY: OnceLock<LineSegmenterBorrowed<'static>> = OnceLock::new();
    static KOREAN: OnceLock<LineSegmenterBorrowed<'static>> = OnceLock::new();
    if language.split('-').next() == Some("ko") {
        *KOREAN.get_or_init(|| {
            let mut o = LineBreakOptions::default();
            o.word_option = Some(LineBreakWordOption::KeepAll);
            LineSegmenter::new_auto(o)
        })
    } else {
        *ANY.get_or_init(|| LineSegmenter::new_auto(LineBreakOptions::default()))
    }
}

impl Paragraph {
    fn new(fonts: &mut Fonts, base: u32, text: String, missing: &mut String) -> Paragraph {
        let mut chars: Vec<Char> = Vec::new();
        for (at, c) in text.char_indices() {
            let before = chars.last().copied();
            let own = c.script();
            let common = matches!(own, Script::Common | Script::Inherited | Script::Unknown);
            let script = if common { before.map_or(Script::Common, |b| b.script) } else { own };
            let font = match before {
                // Spaces, joiners and marks stay with the letter they follow.
                Some(b) if !wants_glyph(c) => b.font,
                Some(b) if own == Script::Inherited && fonts.has(b.font, c) => b.font,
                None if !wants_glyph(c) => base,
                _ => fonts.font_for(base, c).unwrap_or_else(|| {
                    if !missing.contains(c) {
                        missing.push(c);
                    }
                    base
                }),
            };
            chars.push(Char { at, font, script });
        }
        // What comes before the first letter (a quote, a number) is set with it.
        if let Some(first) = chars.iter().map(|c| c.script).find(|s| *s != Script::Common) {
            chars.iter_mut().take_while(|c| c.script == Script::Common).for_each(|c| c.script = first);
        }
        // A language read from the right starts there even when a line begins with a foreign word;
        // text with nothing of that script in it runs its own way.
        let has_rtl = ParagraphBidiInfo::new(&text, None).has_rtl();
        let rtl = has_rtl
            && (velay_core::language::is_rtl(fonts.language())
                || unicode_bidi::get_base_direction(text.as_str()) == unicode_bidi::Direction::Rtl);
        let mut para = Paragraph { text, chars, rtl, mixed: has_rtl, pieces: Vec::new() };
        let mut start = 0;
        let ends: Vec<usize> = segmenter(fonts.language()).segment_str(&para.text).filter(|e| *e > 0).collect();
        let directions = if has_rtl { para.directions().levels } else { Vec::new() };
        for end in ends {
            let width = para.measure(fonts, start..end, &directions);
            let inked = trimmed(&para.text, start..end);
            let ink = if inked.end == end { width } else { para.measure(fonts, inked, &directions) };
            para.pieces.push(Piece { range: start..end, width, ink });
            start = end;
        }
        para
    }

    /// Which way each stretch of it runs. This reads the whole paragraph: ask once, not for each
    /// place a line may break (in Chinese, each character).
    fn directions(&self) -> ParagraphBidiInfo<'_> {
        ParagraphBidiInfo::new(&self.text, Some(if self.rtl { Level::rtl() } else { Level::ltr() }))
    }

    /// How wide `range` is at one em, given the level of each byte of the paragraph (none when
    /// all of it runs left to right). The order its stretches are drawn in makes no difference.
    fn measure(&self, fonts: &Fonts, range: Range<usize>, levels: &[Level]) -> f32 {
        let mut runs: Vec<(Range<usize>, bool)> = Vec::new();
        for at in range {
            let rtl = levels.get(at).is_some_and(Level::is_rtl);
            match runs.last_mut() {
                Some((r, was)) if *was == rtl => r.end = at + 1,
                _ => runs.push((at..at + 1, rtl)),
            }
        }
        self.lay(fonts, runs, 1.0).width
    }

    /// The glyphs of `range` at `px` pixels an em, from left to right on the screen.
    fn set(&self, fonts: &Fonts, range: Range<usize>, px: f32) -> Line {
        if range.is_empty() || !self.mixed {
            return self.lay(fonts, vec![(range, false)], px);
        }
        let (levels, runs) = self.directions().visual_runs(range);
        self.lay(fonts, runs.into_iter().map(|r| (r.clone(), levels[r.start].is_rtl())).collect(), px)
    }

    /// Sets stretches one after another, each with whether it runs right to left.
    fn lay(&self, fonts: &Fonts, runs: Vec<(Range<usize>, bool)>, px: f32) -> Line {
        let mut line = Line { glyphs: Vec::new(), width: 0.0 };
        for (run, rtl) in runs {
            // The run's stretches of one font and script, in reading order.
            let from = self.chars.partition_point(|c| c.at < run.start);
            let to = self.chars.partition_point(|c| c.at < run.end);
            let end_of = |i: usize| self.chars.get(i).map_or(self.text.len(), |c| c.at);
            let mut items: Vec<(Range<usize>, u32, Script)> = Vec::new();
            for (i, c) in self.chars[from..to].iter().enumerate() {
                match items.last_mut() {
                    Some((r, f, s)) if *f == c.font && *s == c.script => r.end = end_of(from + i + 1),
                    _ => items.push((c.at..end_of(from + i + 1), c.font, c.script)),
                }
            }
            if rtl {
                items.reverse();
            }
            for (r, font, script) in items {
                self.shape(fonts, r, font, script, rtl, px, &mut line);
            }
        }
        line
    }

    /// Shapes one stretch and sets it at the end of `line`.
    #[allow(clippy::too_many_arguments)]
    fn shape(&self, fonts: &Fonts, r: Range<usize>, font: u32, script: Script, rtl: bool, px: f32, line: &mut Line) {
        let Some(face) = fonts.shaper(font) else {
            // The shaper can't read the font: one glyph after another, as plain text is set.
            let f = fonts.get(font);
            let em = f.units_per_em().unwrap_or(1000.0);
            let mut set: Vec<char> = self.text[r].chars().filter(|c| !unseen(*c)).collect();
            if rtl {
                set.reverse();
            }
            for c in set {
                let id = f.glyph_id(c);
                line.glyphs.push(Glyph { id, font, x: line.width, y: 0.0, touches: false });
                line.width += f.h_advance_unscaled(id) * px / em;
            }
            return;
        };
        let k = px / f32::from(face.units_per_em()).max(1.0);
        let mut buffer = harfrust::Buffer::new();
        buffer.push_str(&self.text[r.clone()]);
        // The letters either side decide how the ones at the ends join.
        buffer.set_pre_context(&self.text[..r.start]);
        buffer.set_post_context(&self.text[r.end..]);
        buffer.set_direction(if rtl { harfrust::Direction::RightToLeft } else { harfrust::Direction::LeftToRight });
        let tag = harfrust::Tag::new(&script.as_iso15924_tag().to_be_bytes());
        buffer.set_script(harfrust::Script::from_iso15924_tag(tag));
        buffer.set_language(harfrust::Language::new(fonts.language()));
        if harfrust::shape(&harfrust::ShaperFont::new(face), &mut buffer, harfrust::ShapeOptions::new()).is_err() {
            return;
        }
        let touches = touches(script);
        for (info, at) in buffer.glyph_infos().iter().zip(buffer.glyph_positions()) {
            line.glyphs.push(Glyph {
                id: GlyphId(info.glyph_id as u16),
                font,
                x: line.width + at.x_offset as f32 * k,
                // Fonts measure up from the baseline, the screen down.
                y: -at.y_offset as f32 * k,
                touches,
            });
            line.width += at.x_advance as f32 * k;
        }
    }
}
