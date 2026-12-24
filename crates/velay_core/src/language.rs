//! The language a game is shown in: what the player reads ([`Language`]), which words an element
//! shows ([`UiTranslate`]) and what the host says the player's device is set to ([`LanguageTag`]).
//!
//! These are only the data. `velay_lang` reads the language files and writes the words; the UI
//! layout reads [`Language::fonts`] for scripts the built-in fonts don't have.

use crate::component::Component;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Which language the game shows, on one entity. Its words are in `assets/lang/<tag>.json`, one
/// file for each language: `{"menu": {"play": "Play"}}`, whose key is `menu.play`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Language {
    /// The language to show, as a tag (`fr`, `pt-BR`, `zh-Hant`): what the player chose. `""` is
    /// the device's own language when the game has it, else `source`. `en-XA` is a test language:
    /// the source words, accented and a third longer, to find text that isn't translated or
    /// doesn't fit.
    pub current: String,
    /// The language the game is written in. Its words stand in for any a translation lacks.
    pub source: String,
    /// Where the language files are.
    pub folder: String,
    /// Fonts for the scripts the built-in ones don't have, by language, as in `UiText.font`:
    /// `{"ja": ["assets/fonts/NotoSansJP.ttf#wght=400"], "ar": [..]}`. An element's own font is
    /// used for every character it has; the rest come from the showing language's fonts, then
    /// the other languages' (so a list of languages can name each one in its own script).
    pub fonts: BTreeMap<String, Vec<String>>,
    /// The language showing now: the file chosen for `current` (written by the sim).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub showing: String,
}

impl Component for Language {
    const NAME: &'static str = "Language";
}

impl Default for Language {
    fn default() -> Self {
        Language {
            current: String::new(),
            source: "en".into(),
            folder: "assets/lang".into(),
            fonts: BTreeMap::new(),
            showing: String::new(),
        }
    }
}

impl Language {
    /// The language to lay text out for: the one showing, or before the sim has chosen it, the
    /// one asked for, or the source.
    pub fn tag(&self) -> &str {
        [&self.showing, &self.current, &self.source].into_iter().find(|t| !t.is_empty()).map_or("en", |t| t)
    }
}

/// Whether a language is written right to left.
pub fn is_rtl(tag: &str) -> bool {
    let mut parts = tag.split(['-', '_']);
    let language = parts.next().unwrap_or("").to_ascii_lowercase();
    // A script named in the tag decides (`az-Arab`, `ks-Deva`).
    if let Some(script) = parts.find(|p| p.len() == 4 && p.chars().all(|c| c.is_ascii_alphabetic())) {
        return ["arab", "hebr", "thaa", "syrc", "nkoo", "adlm", "rohg", "aran"]
            .contains(&script.to_ascii_lowercase().as_str());
    }
    ["ar", "he", "iw", "fa", "ur", "ps", "sd", "ug", "yi", "dv", "ckb", "syr", "nqo", "ks"].contains(&language.as_str())
}

/// The words an element shows, by their key in the language files. The sim writes them into the
/// element's `UiText.text`, `UiButton.label` and `UiTextField.placeholder` in the language
/// showing, whenever the language, a value or the file changes. Give `UiText.text` the source
/// words too: they show before the game runs, and wherever no file has the key.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiTranslate {
    /// The key of `UiText.text` (`""` leaves the text alone).
    pub key: String,
    /// The key of `UiButton.label`, what a screen reader says.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// The key of `UiTextField.placeholder`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub placeholder: String,
    /// What the words mention: `{"count": 3, "name": "Mira"}` fills `{count}` and `{name}`.
    /// Numbers are written as the language writes them and choose its plurals; a number that is
    /// a name (a year, a room) goes in as a string.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, Value>,
}

impl Component for UiTranslate {
    const NAME: &'static str = "UiTranslate";
}

/// A language tag held in place (`pt-BR`), so [`crate::HostState`] stays plain data. Empty when
/// the host doesn't say.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct LanguageTag([u8; 16]);

impl LanguageTag {
    /// A tag from what a system reports: `en_GB.UTF-8` is `en-GB`. Empty for no language (`C`,
    /// `POSIX`), and cut to its whole parts when it is very long.
    pub fn new(tag: &str) -> LanguageTag {
        let tag = tag.split(['.', '@']).next().unwrap_or("").trim();
        let mut out = String::new();
        for (i, part) in tag.split(['-', '_']).enumerate() {
            let fits = out.len() + part.len() < 16;
            let right = !part.is_empty() && part.len() <= 8 && part.bytes().all(|b| b.is_ascii_alphanumeric());
            // A language is two or three letters.
            if !fits || !right || (i == 0 && !(2..=3).contains(&part.len())) {
                break;
            }
            if i > 0 {
                out.push('-');
            }
            out.push_str(part);
        }
        let mut bytes = [0; 16];
        bytes[..out.len()].copy_from_slice(out.as_bytes());
        LanguageTag(bytes)
    }

    pub fn as_str(&self) -> &str {
        let end = self.0.iter().position(|b| *b == 0).unwrap_or(self.0.len());
        std::str::from_utf8(&self.0[..end]).unwrap_or("")
    }
}

impl std::fmt::Debug for LanguageTag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.as_str())
    }
}

impl Serialize for LanguageTag {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for LanguageTag {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(LanguageTag::new(&String::deserialize(d)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tag_is_read_from_what_a_system_reports() {
        for (said, tag) in [
            ("en_GB.UTF-8", "en-GB"),
            ("pt-BR", "pt-BR"),
            ("zh-Hant-TW", "zh-Hant-TW"),
            ("C", ""),
            ("POSIX", ""),
            ("", ""),
            ("sr_RS@latin", "sr-RS"),
            ("de-DE-1996-x-longer", "de-DE-1996-x"),
        ] {
            assert_eq!(LanguageTag::new(said).as_str(), tag, "{said}");
        }
        let t: LanguageTag = serde_json::from_str("\"fr-CA\"").unwrap();
        assert_eq!(serde_json::to_string(&t).unwrap(), "\"fr-CA\"");
    }

    #[test]
    fn a_script_in_the_tag_decides_which_way_it_reads() {
        assert!(is_rtl("ar") && is_rtl("he-IL") && is_rtl("fa_IR") && is_rtl("az-Arab"));
        assert!(!is_rtl("en") && !is_rtl("az") && !is_rtl("ks-Deva") && !is_rtl(""));
    }
}
