//! Text in the scripts the built-in fonts don't have, through small cuts of Noto Sans
//! (`tests/fonts`, SIL Open Font License).

use serde_json::json;
use std::path::PathBuf;
use velay_core::{Language, Op, UiAlign, UiText, World, ops::apply_batch};
use velay_ui::{CheckOptions, Fonts, TextBlock, check, layout_world, text_block};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fonts")
}

fn language(tag: &str) -> Language {
    let fonts = [("ar", "Arabic"), ("he", "Hebrew"), ("hi", "Devanagari"), ("ja", "JP"), ("th", "Thai")];
    Language {
        current: tag.into(),
        fonts: fonts.iter().map(|(t, f)| (t.to_string(), vec![format!("{f}.ttf")])).collect(),
        ..Default::default()
    }
}

fn set(tag: &str, t: UiText) -> TextBlock {
    let mut fonts = Fonts::new(Some(root()));
    fonts.speak(Some(&language(tag)));
    let b = text_block(&mut fonts, &t, 1.0);
    assert!(fonts.errors().is_empty(), "{:?}", fonts.errors());
    b
}

fn text(s: &str) -> UiText {
    UiText { text: s.into(), font_size: 40.0, ..Default::default() }
}

/// The glyph a font has for a character standing alone.
fn alone(font: &str, c: char) -> u16 {
    let mut fonts = Fonts::new(Some(root()));
    let i = fonts.index(&format!("{font}.ttf"));
    velay_ui::ab_glyph::Font::glyph_id(fonts.get(i), c).0
}

#[test]
fn arabic_letters_join_and_run_right_to_left() {
    let b = set("ar", text("مرحبا"));
    let line = &b.lines[0];
    assert_eq!(b.missing, "");
    assert!(line.glyphs.iter().all(|g| g.id.0 != 0 && g.touches), "{line:?}");
    // Its first letter is the rightmost, in the form that joins the next.
    let first = line.glyphs.iter().max_by(|a, b| a.x.total_cmp(&b.x)).unwrap();
    assert_ne!(first.id.0, alone("Arabic", 'م'), "a letter that starts a word isn't drawn as it stands alone");
}

#[test]
fn a_sentence_mixes_directions() {
    // "Level 12" keeps its own order inside a right-to-left line, on the left of the first word.
    let b = set("he", text("שלום Level 12"));
    let latin: Vec<_> = b.lines[0].glyphs.iter().filter(|g| g.font == b.font).collect();
    let hebrew: Vec<_> = b.lines[0].glyphs.iter().filter(|g| g.font != b.font).collect();
    assert_eq!(latin.first().map(|g| g.id.0), {
        let mut fonts = Fonts::new(None);
        let i = fonts.index("sans");
        Some(velay_ui::ab_glyph::Font::glyph_id(fonts.get(i), 'L').0)
    });
    assert!(latin.last().unwrap().x < hebrew[0].x, "the first word is at the right");
    // The same words in an English game start at the left.
    let b = set("en", text("Level 12 שלום"));
    assert_eq!(b.lines[0].glyphs[0].font, b.font);
}

#[test]
fn hindi_vowels_go_before_the_letter_they_follow() {
    // In "कि" the vowel sign is typed second and drawn first.
    let b = set("hi", text("कि"));
    let glyphs = &b.lines[0].glyphs;
    assert_eq!(glyphs.len(), 2, "{glyphs:?}");
    assert_eq!(glyphs[1].id.0, alone("Devanagari", 'क'), "{glyphs:?}");
    // Conjuncts become fewer glyphs than there are characters.
    let b = set("hi", text("क्ष"));
    assert!(b.lines[0].glyphs.len() < 3, "{:?}", b.lines[0].glyphs);
}

#[test]
fn lines_break_where_there_are_no_spaces() {
    let wrapped = |tag: &str, s: &str| set(tag, UiText { max_width: 220.0, align: UiAlign::Left, ..text(s) });
    let b = wrapped("ja", "こんにちは世界。「冒険」を始めましょう、日本語。");
    assert!(b.lines.len() > 2, "{}", b.lines.len());
    assert!(b.lines.iter().all(|l| l.width <= 220.5), "{:?}", b.lines.iter().map(|l| l.width).collect::<Vec<_>>());
    // A line doesn't start with what closes the one before.
    let closers = ['。', '、', '」'].map(|c| alone("JP", c));
    assert!(b.lines.iter().skip(1).all(|l| !closers.contains(&l.glyphs[0].id.0)));
    // Thai breaks between words, and its marks stay over their letters.
    let b = wrapped("th", "สวัสดีชาวโลกยินดีต้อนรับสู่เกม");
    assert!(b.lines.len() > 1 && b.lines.iter().all(|l| l.width <= 220.5));
}

#[test]
fn a_cut_line_ends_in_an_ellipsis_on_the_side_it_ends() {
    let cut = |tag: &str, s: &str| set(tag, UiText { max_width: 200.0, max_lines: 1, ..text(s) });
    let dots = {
        let mut fonts = Fonts::new(None);
        let i = fonts.index("sans");
        velay_ui::ab_glyph::Font::glyph_id(fonts.get(i), '…').0
    };
    let ar = cut("ar", "السلام عليكم مرحبا بالعالم");
    assert!(ar.lines.len() == 1 && ar.lines[0].width <= 200.5, "{}", ar.lines[0].width);
    assert_eq!(ar.lines[0].glyphs[0].id.0, dots, "Arabic ends at the left");
    let ja = cut("ja", "こんにちは世界。冒険を始めましょう");
    assert!(ja.lines[0].width <= 200.5);
    assert_eq!(ja.lines[0].glyphs.last().unwrap().id.0, dots);
}

#[test]
fn plain_text_is_set_as_it_was() {
    // The same glyphs in the same places whether or not a game names a language.
    let t = UiText {
        max_width: 300.0, ..text("Où est la clé? Größe, naïve, Ελλάδα, Привет: “ça va”…")
    };
    let plain = text_block(&mut Fonts::new(None), &t, 1.0);
    let spoken = set("fr", t);
    assert_eq!(plain.lines.len(), spoken.lines.len());
    for (a, b) in plain.lines.iter().zip(&spoken.lines) {
        assert_eq!((&a.glyphs, a.width), (&b.glyphs, b.width));
    }
    assert!(plain.lines.iter().flat_map(|l| &l.glyphs).all(|g| g.y == 0.0 && !g.touches));
}

#[test]
fn a_shrunk_headline_fits_in_any_script() {
    let t = UiText { max_width: 90.0, shrink: true, ..text("こんにちは世界") };
    let b = set("ja", t);
    assert!(b.lines.len() == 1 && b.px < 40.0 && b.size[0] <= 90.5, "{b:?}");
}

#[test]
fn the_check_names_what_no_font_has() {
    let mut w = World::new();
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "lang", "components": {"Language": {"current": "ja", "fonts": {"ja": ["JP.ttf"]}}}},
        {"op": "spawn", "name": "ok", "components": {"UiText": {"text": "こんにちは", "offset": [0, -200]}}},
        {"op": "spawn", "name": "bad", "components": {"UiText": {"text": "世界 ไทย"}}}
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    let l = layout_world(&w, &mut Fonts::new(Some(root())), 1280.0, 720.0, &mut |_| None);
    let found: Vec<_> =
        check(&w, &l, &CheckOptions::default()).into_iter().filter(|i| i.kind == "missing_glyph").collect();
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].name.as_deref() == Some("bad") && found[0].detail.contains('ไ'), "{found:?}");
}
