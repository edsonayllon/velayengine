//! One translated message, in the common part of ICU MessageFormat, which translators and
//! their tools already know:
//!
//! - `{name}`: a value. A number is written as the language writes it (`1,234`, `1.234`, `١٬٢٣٤`).
//! - `{n, number, integer}`, `{n, number, ::.00}`: a number rounded to a whole, or to two places.
//! - `{n, plural, =0 {No keys} one {# key} other {# keys}}`: by the language's own plurals. `#` is
//!   the number (less `offset:1` when there is one).
//! - `{n, selectordinal, one {#st} two {#nd} few {#rd} other {#th}}`: by its ordinals.
//! - `{who, select, knight {Sir} other {}}`: by a word.
//!
//! `'{'` is a brace as it stands, and `''` an apostrophe (one alone is an apostrophe too).

use fixed_decimal::{Decimal, Sign, SignedRoundingMode, UnsignedRoundingMode};
use icu_decimal::DecimalFormatter;
use icu_locale_core::Locale;
use icu_plurals::{PluralCategory, PluralRules};
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Part {
    Text(String),
    /// `{name}`
    Value(String),
    /// `{name, number, ..}` with how many places to round to (`None`: as it is).
    Number(String, Option<i16>),
    /// `#`, in the nearest plural.
    Count,
    Plural {
        name: String,
        ordinal: bool,
        offset: i64,
        cases: Vec<(Case, Vec<Part>)>,
    },
    Select {
        name: String,
        cases: Vec<(String, Vec<Part>)>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Case {
    Exactly(i64),
    Category(PluralCategory),
}

/// A parsed message.
#[derive(Clone, Debug, PartialEq)]
pub struct Message(pub(crate) Vec<Part>);

/// How deep messages may nest: a file from anywhere can't run the parser out of stack.
const DEEPEST: usize = 16;

impl Message {
    /// Parses a message, or says what is wrong with it and where.
    pub fn parse(text: &str) -> Result<Message, String> {
        let mut p = Parser { chars: text.chars().collect(), at: 0, depth: 0 };
        let parts = p.parts(false)?;
        if p.at < p.chars.len() {
            return Err(p.wrong("a } that closes nothing (write '}' for one that shows)"));
        }
        Ok(Message(parts))
    }

    /// The values it mentions, by name.
    pub fn names(&self) -> BTreeSet<&str> {
        fn walk<'a>(parts: &'a [Part], out: &mut BTreeSet<&'a str>) {
            for p in parts {
                match p {
                    Part::Text(_) | Part::Count => {}
                    Part::Value(n) | Part::Number(n, _) => {
                        out.insert(n);
                    }
                    Part::Plural { name, cases, .. } => {
                        out.insert(name);
                        cases.iter().for_each(|(_, c)| walk(c, out));
                    }
                    Part::Select { name, cases } => {
                        out.insert(name);
                        cases.iter().for_each(|(_, c)| walk(c, out));
                    }
                }
            }
        }
        let mut out = BTreeSet::new();
        walk(&self.0, &mut out);
        out
    }

    /// Every word in it, whichever case it is in: what a font must have.
    pub fn words(&self) -> String {
        let mut out = String::new();
        self.clone().each_text(&mut |t| {
            out.push_str(t);
            out.push(' ');
        });
        out
    }

    /// Runs `f` over every text in it.
    pub(crate) fn each_text(mut self, f: &mut impl FnMut(&mut String)) -> Message {
        fn walk(parts: &mut [Part], f: &mut impl FnMut(&mut String)) {
            for p in parts {
                match p {
                    Part::Text(t) => f(t),
                    Part::Plural { cases, .. } => cases.iter_mut().for_each(|(_, c)| walk(c, f)),
                    Part::Select { cases, .. } => cases.iter_mut().for_each(|(_, c)| walk(c, f)),
                    _ => {}
                }
            }
        }
        walk(&mut self.0, f);
        self
    }

    /// The plural categories each count's cases leave to `other` that `speaker`'s language
    /// tells apart, as `count: few, many`. Only what counts up to 200 come to: the `many` that
    /// French has for whole millions, and Czech for fractions, read well enough as `other`.
    pub(crate) fn plurals_left_out(&self, speaker: &Speaker) -> Vec<String> {
        fn walk(parts: &[Part], s: &Speaker, out: &mut Vec<String>) {
            for p in parts {
                match p {
                    Part::Plural { name, ordinal, offset, cases } => {
                        let rules = if *ordinal { &s.ordinals } else { &s.plurals };
                        let has = |c: Case| cases.iter().any(|(k, _)| *k == c);
                        let needed = |r: &PluralRules, c: PluralCategory| {
                            (0..=200i64).any(|n| {
                                !has(Case::Exactly(n)) && r.category_for(&Decimal::from(n.saturating_sub(*offset))) == c
                            })
                        };
                        let left: Vec<&str> = rules
                            .iter()
                            .flat_map(|r| r.categories().filter(|c| !has(Case::Category(*c)) && needed(r, *c)))
                            .map(category_name)
                            .collect();
                        if !left.is_empty() {
                            out.push(format!("{name}: {}", left.join(", ")));
                        }
                        cases.iter().for_each(|(_, c)| walk(c, s, out));
                    }
                    Part::Select { cases, .. } => cases.iter().for_each(|(_, c)| walk(c, s, out)),
                    _ => {}
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.0, speaker, &mut out);
        out
    }

    /// The message with its values filled in. A value that isn't given shows as `{name}`.
    pub fn fill<'v>(&self, speaker: &Speaker, value: &dyn Fn(&str) -> Option<&'v Value>) -> String {
        let mut out = String::new();
        fill(&self.0, speaker, value, None, &mut out);
        out
    }
}

/// A language's numbers and plurals.
pub struct Speaker {
    rtl: bool,
    numbers: Option<DecimalFormatter>,
    plurals: Option<PluralRules>,
    ordinals: Option<PluralRules>,
}

impl Speaker {
    pub fn new(tag: &str) -> Speaker {
        // A tag that isn't one speaks as no language in particular.
        let locale = Locale::try_from_str(tag).unwrap_or(Locale::UNKNOWN);
        Speaker {
            rtl: velay_core::language::is_rtl(tag),
            numbers: DecimalFormatter::try_new((&locale).into(), Default::default()).ok(),
            plurals: PluralRules::try_new_cardinal((&locale).into()).ok(),
            ordinals: PluralRules::try_new_ordinal((&locale).into()).ok(),
        }
    }

    /// The digits and signs its numbers are written with.
    pub(crate) fn digits(&self) -> String {
        self.write(&rounded(Decimal::from(-1_234_567_890i64), 1))
    }

    fn write(&self, n: &Decimal) -> String {
        match &self.numbers {
            Some(f) => f.format(n).to_string(),
            None => n.to_string(),
        }
    }

    /// Text put into a message, kept from being reordered with the words around it when it runs
    /// the other way (an English name in an Arabic sentence).
    fn place(&self, text: &str) -> String {
        let letter = text.chars().find(|c| c.is_alphabetic());
        let rtl = letter.is_some_and(|c| {
            matches!(u32::from(c), 0x590..=0x8ff | 0xfb1d..=0xfdff | 0xfe70..=0xfeff | 0x10800..=0x10fff | 0x1e800..=0x1efff)
        });
        if letter.is_some() && rtl != self.rtl { format!("\u{2068}{text}\u{2069}") } else { text.to_string() }
    }
}

pub(crate) fn category_name(c: PluralCategory) -> &'static str {
    match c {
        PluralCategory::Zero => "zero",
        PluralCategory::One => "one",
        PluralCategory::Two => "two",
        PluralCategory::Few => "few",
        PluralCategory::Many => "many",
        PluralCategory::Other => "other",
    }
}

/// A JSON number that is whole, however it was written: a script's `3` often arrives as `3.0`.
fn whole(v: &Value) -> Option<i64> {
    // Past 2^53 a float isn't exact, and is left as one.
    let exact = |f: &f64| f.fract() == 0.0 && f.abs() < 9.0e15;
    v.as_i64().or_else(|| v.as_f64().filter(exact).map(|f| f as i64))
}

/// A JSON number as a decimal, exactly as it is written.
fn decimal(v: &Value) -> Option<Decimal> {
    let n = match v {
        Value::Number(n) => n,
        _ => return None,
    };
    if let Some(i) = whole(v) {
        return Some(Decimal::from(i));
    }
    // `{}` never writes an exponent, which the parser wouldn't read either.
    format!("{}", n.as_f64()?).parse().ok()
}

/// `n` with exactly `places` digits after the point.
fn rounded(mut n: Decimal, places: i16) -> Decimal {
    n.round_with_mode(-places, SignedRoundingMode::Unsigned(UnsignedRoundingMode::HalfExpand));
    n.absolute.trim_end();
    n.absolute.pad_end(-places);
    if n.absolute.is_zero() {
        n.sign = Sign::None;
    }
    n
}

fn fill<'v>(
    parts: &[Part],
    s: &Speaker,
    value: &dyn Fn(&str) -> Option<&'v Value>,
    count: Option<&Decimal>,
    out: &mut String,
) {
    for p in parts {
        match p {
            Part::Text(t) => out.push_str(t),
            Part::Count => match count {
                Some(n) => out.push_str(&s.write(n)),
                None => out.push('#'),
            },
            Part::Value(name) => match value(name) {
                Some(Value::String(t)) => out.push_str(&s.place(t)),
                Some(v) => match decimal(v) {
                    Some(n) => out.push_str(&s.write(&n)),
                    None => out.push_str(&v.to_string()),
                },
                None => out.push_str(&format!("{{{name}}}")),
            },
            Part::Number(name, places) => match value(name).and_then(decimal) {
                Some(n) => out.push_str(&s.write(&places.map_or(n.clone(), |p| rounded(n, p)))),
                None => out.push_str(&format!("{{{name}}}")),
            },
            Part::Plural { name, ordinal, offset, cases } => {
                let n = value(name).and_then(decimal);
                let whole = value(name).and_then(whole);
                let left = match (whole, &n) {
                    (Some(w), _) => Some(Decimal::from(w.saturating_sub(*offset))),
                    (None, n) => n.clone(),
                };
                let rules = if *ordinal { &s.ordinals } else { &s.plurals };
                let category = match (&left, rules) {
                    (Some(n), Some(r)) => r.category_for(n),
                    _ => PluralCategory::Other,
                };
                let find = |k: Case| cases.iter().find(|(c, _)| *c == k).map(|(_, c)| c);
                let case = whole
                    .and_then(|w| find(Case::Exactly(w)))
                    .or_else(|| find(Case::Category(category)))
                    .or_else(|| find(Case::Category(PluralCategory::Other)));
                if let Some(c) = case {
                    fill(c, s, value, left.as_ref(), out);
                }
            }
            Part::Select { name, cases } => {
                let word = match value(name) {
                    Some(Value::String(t)) => t.clone(),
                    Some(v) => v.to_string(),
                    None => "other".into(),
                };
                let find = |k: &str| cases.iter().find(|(c, _)| c == k).map(|(_, c)| c);
                if let Some(c) = find(&word).or_else(|| find("other")) {
                    fill(c, s, value, count, out);
                }
            }
        }
    }
}

struct Parser {
    chars: Vec<char>,
    at: usize,
    depth: usize,
}

impl Parser {
    fn wrong(&self, what: &str) -> String {
        format!("{what}, at character {}", self.at + 1)
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    fn eat(&mut self, c: char) -> bool {
        let found = self.peek() == Some(c);
        self.at += usize::from(found);
        found
    }

    fn space(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.at += 1;
        }
    }

    /// A name or a keyword: up to a space, a comma or a brace.
    fn word(&mut self) -> String {
        self.space();
        let from = self.at;
        while self.peek().is_some_and(|c| !c.is_whitespace() && !matches!(c, ',' | '{' | '}')) {
            self.at += 1;
        }
        let word = self.chars[from..self.at].iter().collect();
        self.space();
        word
    }

    /// Text and values, up to the `}` that closes them (left for the caller) or the end.
    fn parts(&mut self, plural: bool) -> Result<Vec<Part>, String> {
        let mut out = Vec::new();
        let mut text = String::new();
        while let Some(c) = self.peek() {
            match c {
                '}' => break,
                '\'' => {
                    self.at += 1;
                    if self.eat('\'') {
                        text.push('\'');
                    } else if self.peek().is_some_and(|c| matches!(c, '{' | '}') || (plural && c == '#')) {
                        // Quoted, up to the next apostrophe that stands alone.
                        while let Some(c) = self.peek() {
                            self.at += 1;
                            if c == '\'' && !self.eat('\'') {
                                break;
                            }
                            text.push(c);
                        }
                    } else {
                        text.push('\'');
                    }
                }
                '#' if plural => {
                    self.at += 1;
                    flush(&mut text, &mut out);
                    out.push(Part::Count);
                }
                '{' => {
                    self.at += 1;
                    flush(&mut text, &mut out);
                    self.depth += 1;
                    if self.depth > DEEPEST {
                        return Err(self.wrong("nested too deep"));
                    }
                    out.push(self.value(plural)?);
                    self.depth -= 1;
                }
                _ => {
                    self.at += 1;
                    text.push(c);
                }
            }
        }
        flush(&mut text, &mut out);
        Ok(out)
    }

    /// What is inside `{..}`, its closing brace included.
    fn value(&mut self, plural: bool) -> Result<Part, String> {
        let name = self.word();
        if name.is_empty() {
            return Err(self.wrong("a { with no name after it (write '{' for one that shows)"));
        }
        if self.eat('}') {
            return Ok(Part::Value(name));
        }
        if !self.eat(',') {
            return Err(self.wrong(&format!("expected }} or , after {{{name}")));
        }
        let kind = self.word();
        match kind.as_str() {
            "number" => {
                let places = if self.eat(',') {
                    let style = self.word();
                    let zeros = style.strip_prefix("::.").filter(|z| !z.is_empty() && z.len() < 10);
                    match (style.as_str(), zeros) {
                        ("integer", _) => Some(0),
                        (_, Some(z)) if z.bytes().all(|b| b == b'0') => Some(z.len() as i16),
                        _ => {
                            return Err(self.wrong(&format!(
                                "number style {style:?} isn't known (integer, or ::.00 for two places)"
                            )));
                        }
                    }
                } else {
                    None
                };
                if !self.eat('}') {
                    return Err(self.wrong(&format!("{{{name}, number isn't closed with }}")));
                }
                Ok(Part::Number(name, places))
            }
            "plural" | "selectordinal" | "select" => {
                if !self.eat(',') {
                    return Err(self.wrong(&format!("expected , and the cases after {kind}")));
                }
                let mut offset = 0;
                let mut cases = Vec::new();
                loop {
                    let case = self.word();
                    if kind != "select"
                        && let Some(n) = case.strip_prefix("offset:")
                    {
                        offset = n.parse().map_err(|_| self.wrong(&format!("offset {n:?} isn't a whole number")))?;
                        continue;
                    }
                    if self.eat('}') {
                        if !case.is_empty() {
                            return Err(self.wrong(&format!("case {case:?} has no {{words}}")));
                        }
                        break;
                    }
                    if !self.eat('{') {
                        return Err(self.wrong(&format!("expected {{words}} after case {case:?}")));
                    }
                    self.depth += 1;
                    if self.depth > DEEPEST {
                        return Err(self.wrong("nested too deep"));
                    }
                    let words = self.parts(plural || kind != "select")?;
                    self.depth -= 1;
                    if !self.eat('}') {
                        return Err(self.wrong(&format!("case {case:?} isn't closed with }}")));
                    }
                    cases.push((case, words));
                }
                if !cases.iter().any(|(c, _)| c == "other") {
                    return Err(self.wrong(&format!("{{{name}, {kind} needs a case for other")));
                }
                if kind == "select" {
                    return Ok(Part::Select { name, cases });
                }
                let cases = cases.into_iter().map(|(c, words)| Ok((self.case(&c)?, words)));
                let cases = cases.collect::<Result<Vec<_>, String>>()?;
                Ok(Part::Plural { name, ordinal: kind == "selectordinal", offset, cases })
            }
            _ => Err(self.wrong(&format!("{{{name}, {kind}}} isn't known (number, plural, selectordinal or select)"))),
        }
    }

    fn case(&self, word: &str) -> Result<Case, String> {
        if let Some(n) = word.strip_prefix('=') {
            return n.parse().map(Case::Exactly).map_err(|_| self.wrong(&format!("={n} isn't a whole number")));
        }
        PluralCategory::get_for_cldr_string(word).map(Case::Category).ok_or_else(|| {
            self.wrong(&format!("{word:?} isn't a plural case (zero, one, two, few, many, other, or =3)"))
        })
    }
}

fn flush(text: &mut String, out: &mut Vec<Part>) {
    if !text.is_empty() {
        out.push(Part::Text(std::mem::take(text)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn say(tag: &str, message: &str, values: Value) -> String {
        Message::parse(message).unwrap().fill(&Speaker::new(tag), &|k| values.get(k))
    }

    #[test]
    fn plurals_follow_each_languages_rules() {
        let en = "{n, plural, =0 {no keys} one {# key} other {# keys}}";
        for (n, want) in [(0, "no keys"), (1, "1 key"), (2, "2 keys"), (1234, "1,234 keys")] {
            assert_eq!(say("en", en, json!({"n": n})), want);
        }
        let pl = "{n, plural, one {# klucz} few {# klucze} many {# kluczy} other {# klucza}}";
        for (n, want) in [(1, "1 klucz"), (3, "3 klucze"), (5, "5 kluczy"), (22, "22 klucze"), (112, "112 kluczy")] {
            assert_eq!(say("pl", pl, json!({"n": n})), want);
        }
        assert_eq!(say("pl", pl, json!({"n": 1.5})), "1,5 klucza");
        // French counts nought as one; Japanese doesn't tell numbers apart.
        assert_eq!(say("fr", "{n, plural, one {# clé} other {# clés}}", json!({"n": 0})), "0 clé");
        assert_eq!(say("ja", "{n, plural, other {鍵#個}}", json!({"n": 1})), "鍵1個");
        let place = "{n, selectordinal, one {#st} two {#nd} few {#rd} other {#th}}";
        assert_eq!(
            ["1st", "2nd", "3rd", "11th"],
            [1, 2, 3, 11].map(|n| say("en", place, json!({"n": n}))).each_ref().map(|s| s.as_str())
        );
        assert_eq!(
            say("en", "{n, plural, offset:1 =1 {You} one {You and # other} other {You and # others}}", json!({"n": 3})),
            "You and 2 others"
        );
    }

    #[test]
    fn numbers_are_written_as_the_language_writes_them() {
        let v = json!({"n": 1234567.5});
        assert_eq!(say("en", "{n}", v.clone()), "1,234,567.5");
        assert_eq!(say("de", "{n}", v.clone()), "1.234.567,5");
        assert_eq!(say("hi", "{n}", v.clone()), "12,34,567.5");
        assert_eq!(say("ar-EG", "{n, number, integer}", v.clone()), "١٬٢٣٤٬٥٦٨");
        assert_eq!(say("en", "{n, number, ::.00}", v), "1,234,567.50");
        assert_eq!(say("en", "{n, number, ::.00}", json!({"n": 3})), "3.00");
        assert_eq!(say("en", "{year}", json!({"year": "2026"})), "2026", "a string is left as it is");
        assert_eq!(say("en", "{n}", json!({"n": 1e21})), "1,000,000,000,000,000,000,000");
    }

    #[test]
    fn a_whole_number_is_one_however_json_writes_it() {
        let m = "{n, plural, offset:1 =1 {You} one {You and # other} other {You and # others}}";
        for n in [1, 2, 3] {
            assert_eq!(say("en", m, json!({"n": n as f64})), say("en", m, json!({"n": n})), "{n}.0");
        }
        assert_eq!(
            say("en", "{n, number, integer} {n, number, ::.0}", json!({"n": -0.04})),
            "0 0.0",
            "no minus nought"
        );
        assert_eq!(say("en", "{n}", json!({"n": -0.0})), "0");
    }

    #[test]
    fn words_are_chosen_and_nested() {
        let m = "{who, select, knight {Sir {name}} other {{name}}} has {n, plural, one {a sword} other {# swords}}";
        assert_eq!(say("en", m, json!({"who": "knight", "name": "Mira", "n": 1})), "Sir Mira has a sword");
        assert_eq!(say("en", m, json!({"who": "cook", "name": "Mira", "n": 2})), "Mira has 2 swords");
        assert_eq!(say("en", m, json!({"name": "Mira"})), "Mira has # swords");
        assert_eq!(Message::parse(m).unwrap().names().into_iter().collect::<Vec<_>>(), ["n", "name", "who"]);
    }

    #[test]
    fn apostrophes_and_braces_show() {
        assert_eq!(say("en", "Don't, it''s '{'here'}' #1", json!({})), "Don't, it's {here} #1");
        assert_eq!(say("en", "{n, plural, other {'#'# isn't it}}", json!({"n": 4})), "#4 isn't it");
        assert_eq!(say("en", "Hi {name}", json!({})), "Hi {name}", "a value that isn't given is plain to see");
    }

    #[test]
    fn a_name_from_the_other_direction_keeps_to_itself() {
        assert_eq!(say("ar", "مرحبا {name}!", json!({"name": "Mira"})), "مرحبا \u{2068}Mira\u{2069}!");
        assert_eq!(say("ar", "مرحبا {name}!", json!({"name": "ميرا"})), "مرحبا ميرا!");
        assert_eq!(say("en", "Hi {name}!", json!({"name": "Mira"})), "Hi Mira!");
    }

    #[test]
    fn only_plurals_a_count_can_need_are_asked_for() {
        let left = |tag: &str, m: &str| Message::parse(m).unwrap().plurals_left_out(&Speaker::new(tag)).join("; ");
        assert_eq!(left("en", "{n, plural, one {a} other {b}}"), "");
        assert_eq!(left("en", "{n, plural, =1 {a} other {b}}"), "", "=1 is all that English has for one");
        assert_eq!(left("en", "{n, plural, other {b}}"), "n: one");
        // French has `many` for whole millions alone, and Czech for fractions: `other` does.
        assert_eq!(left("fr", "{n, plural, one {a} other {b}}"), "");
        assert_eq!(left("cs", "{n, plural, one {a} few {b} other {c}}"), "");
        assert_eq!(left("ru", "{n, plural, =1 {a} other {b}}"), "n: one, few, many", "21 is one too");
        assert_eq!(left("en", "{n, selectordinal, one {a} other {b}}"), "n: two, few");
    }

    #[test]
    fn what_is_wrong_is_said() {
        for (m, why) in [
            ("{", "no name"),
            ("{n", "expected }"),
            ("a } b", "closes nothing"),
            ("{n, plural, one {x}}", "needs a case for other"),
            ("{n, plural, lots {x} other {y}}", "isn't a plural case"),
            ("{d, date}", "isn't known"),
            ("{n, number, percent}", "isn't known"),
            ("{n, plural, other {x}", "expected {words}"),
        ] {
            let e = Message::parse(m).unwrap_err();
            assert!(e.contains(why), "{m}: {e}");
        }
        assert!(Message::parse(&"{a, select, other {".repeat(5000)).unwrap_err().contains("too deep"));
    }
}
