//! The language files: `assets/lang/<tag>.json`, one for each language.
//!
//! ```json
//! {
//!   "@name": "Français",
//!   "menu": {"play": "Jouer", "quit": "Quitter"},
//!   "keys": "{count, plural, one {# clé} other {# clés}}"
//! }
//! ```
//!
//! Groups nest, and a message's key is its path (`menu.play`). Names that begin with `@` are
//! notes: `@name` is what the language calls itself, for a menu of languages, and any other
//! (`"@menu.play": "On the title screen, up to 8 letters"`) is for the translator.

use crate::message::{Message, Speaker};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

/// The test language: the source's words, accented and a third longer.
pub const TEST_LANGUAGE: &str = "en-XA";

/// One language's words.
pub struct Catalog {
    pub tag: String,
    /// What the language calls itself (`@name`), else its tag.
    pub name: String,
    pub messages: BTreeMap<String, Message>,
    /// Messages that couldn't be read, by key, and why. `""` is the file itself.
    pub errors: Vec<(String, String)>,
    pub speaker: Speaker,
}

impl Catalog {
    /// Reads a language file.
    pub fn parse(tag: &str, text: &str) -> Catalog {
        let mut c = Catalog {
            tag: tag.into(),
            name: tag.into(),
            messages: BTreeMap::new(),
            errors: Vec::new(),
            speaker: Speaker::new(tag),
        };
        match serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')) {
            Ok(Value::Object(m)) => {
                if let Some(n) = m.get("@name").and_then(Value::as_str) {
                    c.name = n.into();
                }
                c.group("", m);
            }
            Ok(_) => c.errors.push((String::new(), "the file isn't an object of {key: words}".into())),
            Err(e) => c.errors.push((String::new(), format!("the file isn't JSON: {e}"))),
        }
        c
    }

    /// Every character it may show, the language's own digits included: what fonts must have.
    pub fn letters(&self) -> String {
        let mut out = self.speaker.digits();
        out.push_str(&self.name);
        self.messages.values().for_each(|m| out.push_str(&m.words()));
        out
    }

    fn group(&mut self, path: &str, group: serde_json::Map<String, Value>) {
        for (k, v) in group {
            if k.starts_with('@') {
                continue;
            }
            let key = if path.is_empty() { k } else { format!("{path}.{k}") };
            match v {
                Value::Object(m) => self.group(&key, m),
                Value::String(s) => match Message::parse(&s) {
                    Ok(m) => {
                        if self.messages.insert(key.clone(), m).is_some() {
                            self.errors.push((key, "is there twice".into()));
                        }
                    }
                    Err(e) => self.errors.push((key, e)),
                },
                _ => self.errors.push((key, "isn't words (a string) or a group".into())),
            }
        }
    }

    /// The test language made from this one's words.
    fn stretched(&self) -> Catalog {
        let messages = self.messages.iter().map(|(k, m)| {
            let mut letters = 0;
            let mut m = m.clone().each_text(&mut |t| {
                letters += t.chars().filter(|c| c.is_alphabetic()).count();
                *t = t.chars().map(accented).collect();
            });
            // Translations of short English words are often much longer, of long ones a third.
            let more = if letters < 10 { letters.div_ceil(2) } else { letters.div_ceil(3) };
            m.0.insert(0, crate::message::Part::Text("[".into()));
            m.0.push(crate::message::Part::Text(format!("{}]", "~".repeat(more))));
            (k.clone(), m)
        });
        Catalog {
            tag: TEST_LANGUAGE.into(),
            name: "[Ţéšţ]".into(),
            messages: messages.collect(),
            errors: Vec::new(),
            speaker: Speaker::new(&self.tag),
        }
    }
}

/// A letter with an accent, to tell translated words from ones typed into the game.
fn accented(c: char) -> char {
    const PLAIN: &str = "ACDEGIKLNORSTUYZacdegiklnorstuyz";
    const ACCENTED: &str = "ÅÇĐÉĜÎĶĻÑÖŔŠŢÛÝŽåçđéĝîķļñöŕšţûýž";
    PLAIN.chars().position(|p| p == c).and_then(|i| ACCENTED.chars().nth(i)).unwrap_or(c)
}

/// A game's words in every language it has: the files of its language folder.
#[derive(Default)]
pub struct Words {
    root: Option<PathBuf>,
    folder: String,
    source: String,
    catalogs: BTreeMap<String, Arc<Catalog>>,
    /// When each file read was last changed.
    stamps: BTreeMap<String, Option<SystemTime>>,
    /// Goes up whenever the words change.
    pub(crate) version: u64,
}

impl Words {
    /// Reads every language in `folder` (a project path) of the project at `root`.
    pub fn load(root: Option<PathBuf>, folder: &str, source: &str) -> Words {
        let mut w = Words { root, folder: folder.into(), source: source.into(), ..Default::default() };
        w.refresh();
        w
    }

    /// Whether these are the words of that folder.
    pub(crate) fn is(&self, root: Option<&PathBuf>, folder: &str, source: &str) -> bool {
        self.root.as_ref() == root && self.folder == folder && self.source == source
    }

    /// Whether every file listed has been read (on the web they arrive one by one).
    pub(crate) fn complete(&self) -> bool {
        self.stamps.keys().all(|t| self.catalogs.contains_key(t))
    }

    /// Reads the files that are new or have changed, and lets go of those that are gone.
    pub(crate) fn refresh(&mut self) {
        let mut found = Vec::new();
        for (file, is_dir) in velay_assets::list_dir(self.root.as_deref(), &self.folder) {
            if let Some(tag) = file.strip_suffix(".json").filter(|t| !is_dir && !t.is_empty() && !t.starts_with('.')) {
                found.push((tag.to_string(), format!("{}/{file}", self.folder.trim_end_matches('/'))));
            }
        }
        let had = self.stamps.len();
        self.stamps.retain(|t, _| found.iter().any(|(f, _)| f == t));
        let mut changed = self.stamps.len() != had;
        for (tag, file) in &found {
            let path = velay_assets::resolve(self.root.as_deref(), file);
            let stamp = velay_assets::file_stamp(&path);
            if self.catalogs.contains_key(tag) && self.stamps.get(tag) == Some(&stamp) {
                continue;
            }
            let catalog = match velay_assets::read(&path) {
                // On its way (the web): asked again next time.
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    self.stamps.insert(tag.clone(), None);
                    continue;
                }
                Ok(bytes) => Catalog::parse(tag, &String::from_utf8_lossy(&bytes)),
                Err(e) => {
                    let mut c = Catalog::parse(tag, "{}");
                    c.errors.push((String::new(), format!("the file can't be read: {e}")));
                    c
                }
            };
            for (key, why) in &catalog.errors {
                log::warn!("{file}: {key}{} {why}", if key.is_empty() { "" } else { ":" });
            }
            // A file caught half written keeps the words it had.
            let broken = catalog.errors.iter().any(|(k, _)| k.is_empty());
            if !(broken && self.catalogs.get(tag).is_some_and(|c| !c.messages.is_empty())) {
                self.catalogs.insert(tag.clone(), Arc::new(catalog));
                changed = true;
            }
            self.stamps.insert(tag.clone(), stamp);
        }
        if changed {
            let stamps = &self.stamps;
            self.catalogs.retain(|t, _| stamps.contains_key(t));
            if !self.stamps.contains_key(TEST_LANGUAGE)
                && let Some(c) = self.catalogs.get(&self.source).map(|c| c.stretched())
            {
                self.catalogs.insert(TEST_LANGUAGE.into(), Arc::new(c));
            }
            self.version += 1;
        }
    }

    /// The languages the game has files for, by tag.
    pub fn languages(&self) -> impl Iterator<Item = &Catalog> {
        self.catalogs
            .values()
            .filter(|c| c.tag != TEST_LANGUAGE || self.stamps.contains_key(TEST_LANGUAGE))
            .map(|c| &**c)
    }

    /// The tags on disk, read or still on their way.
    fn has(&self, tag: &str) -> Option<&str> {
        let known = self.stamps.keys().chain(self.catalogs.keys());
        known.map(String::as_str).find(|t| t.eq_ignore_ascii_case(tag))
    }

    pub fn get(&self, tag: &str) -> Option<&Catalog> {
        self.catalogs.get(self.has(tag)?).map(|c| &**c)
    }

    /// The language the game is written in.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The language to show someone who wants `tag`: the nearest the game has (`fr` for `fr-CA`;
    /// for `es-MX` with no `es`, another `es-..`), or `None`.
    pub fn nearest(&self, tag: &str) -> Option<&str> {
        let tag = tag.replace('_', "-");
        let wider = wider(&tag);
        if let Some(t) = wider.iter().find_map(|t| self.has(t)) {
            return Some(t);
        }
        // Another country's: the same language, in the same script.
        let script = |t: &str| self::wider(t).into_iter().rev().find(|t| t.contains('-') && script_of(t).is_some());
        self.stamps
            .keys()
            .find(|t| language_of(t) == language_of(&tag) && script(t) == script(&tag))
            .map(String::as_str)
    }

    /// The words of `key` in the language `tag`, filled in with `value`: from its file, a wider
    /// one's (`pt` for `pt-BR`), else the source's. `None` when none has the key.
    pub fn find<'v>(&self, tag: &str, key: &str, value: &dyn Fn(&str) -> Option<&'v Value>) -> Option<String> {
        let tags = wider(tag).into_iter().chain([self.source.clone()]);
        for t in tags {
            if let Some(c) = self.get(&t)
                && let Some(m) = c.messages.get(key)
            {
                return Some(m.fill(&c.speaker, value));
            }
        }
        None
    }
}

/// The language in a tag, by one name where it goes by several: devices say Bokmål (`nb`) where
/// files often say Norwegian (`no`), and older systems keep codes since replaced.
fn language_of(tag: &str) -> String {
    let language = tag.split('-').next().unwrap_or("").to_ascii_lowercase();
    match language.as_str() {
        "nb" | "nn" => "no".into(),
        "iw" => "he".into(),
        "in" => "id".into(),
        "tl" => "fil".into(),
        _ => language,
    }
}

fn script_of(tag: &str) -> Option<&str> {
    tag.split('-').skip(1).find(|p| p.len() == 4 && p.bytes().all(|b| b.is_ascii_alphabetic()))
}

/// Whether a Chinese tag is written in the traditional script: it says so, or the place does.
pub fn is_traditional(tag: &str) -> bool {
    match script_of(tag) {
        Some(s) => s.eq_ignore_ascii_case("Hant"),
        None => tag.split('-').any(|p| ["TW", "HK", "MO"].iter().any(|r| r.eq_ignore_ascii_case(p))),
    }
}

/// A tag and the wider ones it falls back to: `zh-TW` is `zh-TW`, `zh-Hant`; `pt-BR` is `pt-BR`,
/// `pt`. Chinese in one script never falls back to the other.
fn wider(tag: &str) -> Vec<String> {
    let mut out = vec![tag.to_string()];
    let mut t = tag;
    while let Some((shorter, _)) = t.rsplit_once('-') {
        t = shorter;
        out.push(t.to_string());
    }
    if t.eq_ignore_ascii_case("zh") {
        let traditional = is_traditional(tag);
        let script = if traditional { "zh-Hant" } else { "zh-Hans" };
        if !out.iter().any(|t| t.eq_ignore_ascii_case(script)) {
            out.insert(out.len() - 1, script.into());
        }
        // Plain `zh` is the simplified one.
        if traditional {
            out.pop();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(tags: &[&str]) -> Words {
        let mut w = Words { source: "en".into(), ..Default::default() };
        for t in tags {
            let text = format!(r#"{{"@name": "N{t}", "a": {{"b": "{t}"}}, "only_{t}": "x"}}"#);
            w.catalogs.insert(t.to_string(), Arc::new(Catalog::parse(t, &text)));
            w.stamps.insert(t.to_string(), None);
        }
        w
    }

    #[test]
    fn the_nearest_language_is_shown() {
        let w = words(&["en", "fr", "pt-BR", "zh-Hans", "zh-Hant", "sr-Latn"]);
        for (asked, shown) in [
            ("fr", Some("fr")),
            ("fr-CA", Some("fr")),
            ("FR_ca", Some("fr")),
            ("pt-PT", Some("pt-BR")),
            ("pt", Some("pt-BR")),
            ("zh-TW", Some("zh-Hant")),
            ("zh-Hant-HK", Some("zh-Hant")),
            ("zh-CN", Some("zh-Hans")),
            ("zh", Some("zh-Hans")),
            ("sr", None),
            ("ko", None),
            ("", None),
        ] {
            assert_eq!(w.nearest(asked), shown, "{asked}");
        }
        assert_eq!(words(&["en", "zh"]).nearest("zh-TW"), None, "simplified isn't traditional");
        assert_eq!(words(&["en", "zh"]).nearest("zh-SG"), Some("zh"));
        assert_eq!(words(&["en", "no"]).nearest("nb-NO"), Some("no"), "devices say Bokmål, files often Norwegian");
        assert_eq!(words(&["en", "nb"]).nearest("no"), Some("nb"));
        assert_eq!(words(&["en", "he", "id"]).nearest("iw-IL"), Some("he"), "an older code");
    }

    #[test]
    fn a_missing_message_comes_from_a_wider_language_then_the_source() {
        let w = words(&["en", "pt", "pt-BR"]);
        let find = |tag: &str, key: &str| w.find(tag, key, &|_| None);
        assert_eq!(find("pt-BR", "a.b").as_deref(), Some("pt-BR"));
        assert_eq!(find("pt-BR", "only_pt").as_deref(), Some("x"));
        assert_eq!(find("pt-BR", "only_en").as_deref(), Some("x"));
        assert_eq!(find("pt-BR", "nowhere"), None);
        assert_eq!(w.get("pt-BR").unwrap().name, "Npt-BR");
    }

    #[test]
    fn a_games_own_test_language_counts_as_read() {
        assert!(words(&["en", TEST_LANGUAGE]).complete());
    }

    #[test]
    fn a_file_says_what_is_wrong_with_it() {
        let c = Catalog::parse("fr", r#"{"ok": "Oui", "bad": "{n", "list": ["a"], "@bad": "a note"}"#);
        assert_eq!(c.messages.keys().collect::<Vec<_>>(), ["ok"]);
        let wrong: Vec<&str> = c.errors.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(wrong, ["bad", "list"]);
        assert!(Catalog::parse("fr", "{\"a\": ").errors[0].1.contains("isn't JSON"));
    }

    #[test]
    fn the_test_language_is_longer_and_keeps_the_values() {
        let c =
            Catalog::parse("en", r#"{"play": "Play", "keys": "{n, plural, one {# key} other {# keys}}"}"#).stretched();
        let n = serde_json::json!(3);
        assert_eq!(c.messages["play"].fill(&c.speaker, &|_| None), "[Pļåý~~]");
        assert_eq!(c.messages["keys"].fill(&c.speaker, &|_| Some(&n)), "[3 ķéýš~~~~]");
    }
}
