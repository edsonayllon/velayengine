//! The words in the text bar, with a caret and a selection that behave as they do in any text
//! field: click to place the caret, drag to select, Shift to extend. No layout here; where a
//! line begins, or what is under the pointer, comes from [`super::overlay::TextAt`].

use std::ops::Range;
use unicode_segmentation::UnicodeSegmentation;

/// Editable text. `caret` and `anchor` are byte offsets, always between two characters as a
/// person counts them (an accent or an emoji is never cut in half); what's between is selected.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Field {
    text: String,
    caret: usize,
    anchor: usize,
    /// The first line in view when there are more than the bar shows. The bar keeps it, so the
    /// view only moves when the caret would leave it.
    pub top: usize,
}

impl Field {
    pub fn as_str(&self) -> &str {
        &self.text
    }

    pub fn caret(&self) -> usize {
        self.caret
    }

    /// What's selected; empty when nothing is.
    pub fn selection(&self) -> Range<usize> {
        self.caret.min(self.anchor)..self.caret.max(self.anchor)
    }

    pub fn has_selection(&self) -> bool {
        self.caret != self.anchor
    }

    pub fn selected_text(&self) -> &str {
        &self.text[self.selection()]
    }

    pub fn clear(&mut self) {
        *self = Field::default();
    }

    pub fn select_all(&mut self) {
        (self.anchor, self.caret) = (0, self.text.len());
    }

    /// Lets go of the selection, leaving the caret where it is.
    pub fn deselect(&mut self) {
        self.anchor = self.caret;
    }

    /// Selects from `anchor` to `caret`.
    pub fn select(&mut self, anchor: usize, caret: usize) {
        (self.anchor, self.caret) = (self.snap(anchor), self.snap(caret));
    }

    /// Moves the caret to `at`; `extend` keeps the other end of the selection where it was.
    pub fn go(&mut self, at: usize, extend: bool) {
        self.caret = self.snap(at);
        if !extend {
            self.deselect();
        }
    }

    /// Puts `s` where the caret is, in place of what's selected.
    pub fn insert(&mut self, s: &str) {
        let range = self.selection();
        self.text.replace_range(range.clone(), s);
        self.go(range.start + s.len(), false);
    }

    /// Deletes what's selected or, with nothing selected, from the caret to `to`.
    pub fn delete(&mut self, to: usize) {
        if !self.has_selection() {
            self.go(to, true);
        }
        self.insert("");
    }

    /// The character boundary before (`back`) or after the caret.
    pub fn by_char(&self, back: bool) -> usize {
        if back {
            self.text[..self.caret].grapheme_indices(true).next_back().map_or(0, |(i, _)| i)
        } else {
            self.caret + self.text[self.caret..].graphemes(true).next().map_or(0, str::len)
        }
    }

    /// The start of the word before the caret (`back`), or the end of the one after it.
    pub fn by_word(&self, back: bool) -> usize {
        let words = self.text.unicode_word_indices();
        if back {
            words.take_while(|(i, _)| *i < self.caret).last().map_or(0, |(i, _)| i)
        } else {
            words.map(|(i, w)| i + w.len()).find(|end| *end > self.caret).unwrap_or(self.text.len())
        }
    }

    /// The word (or the run of spaces, or the mark) at `at`: what a double click selects.
    pub fn word_at(&self, at: usize) -> Range<usize> {
        let mut last = 0..0;
        for (i, w) in self.text.split_word_bound_indices() {
            last = i..i + w.len();
            if at < last.end {
                break;
            }
        }
        last
    }

    /// `at`, moved back to a character boundary.
    fn snap(&self, at: usize) -> usize {
        if at >= self.text.len() {
            return self.text.len();
        }
        self.text.grapheme_indices(true).map(|(i, _)| i).take_while(|i| *i <= at).last().unwrap_or(0)
    }
}

impl std::ops::Deref for Field {
    type Target = str;
    fn deref(&self) -> &str {
        &self.text
    }
}

/// The text with the caret at its end, as if it had just been typed.
impl From<String> for Field {
    fn from(text: String) -> Field {
        Field { caret: text.len(), anchor: text.len(), text, top: 0 }
    }
}

impl From<&str> for Field {
    fn from(text: &str) -> Field {
        text.to_string().into()
    }
}

impl PartialEq<&str> for Field {
    fn eq(&self, other: &&str) -> bool {
        self.text == *other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typing_and_deleting_happen_at_the_caret_or_on_the_selection() {
        let mut f = Field::from("a red barn");
        f.select(2, 5);
        assert_eq!(f.selected_text(), "red");
        f.insert("blue");
        assert_eq!((f.as_str(), f.caret()), ("a blue barn", 6));
        f.delete(f.by_char(true));
        assert_eq!(f, "a blu barn");
        f.delete(f.by_char(false));
        assert_eq!(f, "a blubarn");
        // Selected backwards is selected all the same.
        f.select(9, 1);
        f.delete(f.by_char(true));
        assert_eq!((f.as_str(), f.caret()), ("a", 1));
        // At either end there is nothing further to take.
        f.delete(f.by_char(false));
        f.go(0, false);
        f.delete(f.by_char(true));
        assert_eq!(f, "a");
    }

    #[test]
    fn words_are_stepped_over_and_picked_whole() {
        let mut f = Field::from("make the tower, taller");
        assert_eq!(f.by_word(true), 16);
        f.go(16, false);
        assert_eq!(f.by_word(true), 9);
        f.go(4, false);
        assert_eq!(f.by_word(false), 8);
        assert_eq!(f.word_at(11), 9..14);
        assert_eq!(f.word_at(22), 16..22, "past the end, the last word");
        assert_eq!(Field::default().word_at(0), 0..0);
    }

    #[test]
    fn a_character_is_never_cut_in_half() {
        // One flag, one family and one accented letter: each is several characters to a computer.
        let mut f = Field::from("🇨🇴👨‍👩‍👧e\u{301}");
        for left in ["🇨🇴👨‍👩‍👧", "🇨🇴", ""] {
            f.delete(f.by_char(true));
            assert_eq!(f, left);
        }
        let mut f = Field::from("🇨🇴");
        f.go(3, false);
        assert_eq!(f.caret(), 0);
    }
}
