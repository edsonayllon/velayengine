//! What a translation lacks or gets wrong, found by reading the files: no game needs to run.

use crate::words::{Catalog, Words};
use std::collections::BTreeSet;

/// One language held against the source.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub tag: String,
    pub name: String,
    pub messages: usize,
    /// Keys the source has and this language doesn't: the source's words show.
    pub missing: Vec<String>,
    /// Keys only this language has: left over, or misspelt.
    pub extra: Vec<String>,
    /// What is wrong with a message, by key (`""` is the whole file).
    pub wrong: Vec<(String, String)>,
}

/// Holds every language against the source.
pub fn check(words: &Words) -> Vec<Report> {
    let source = words.get(words.source());
    words.languages().map(|c| report(c, source)).collect()
}

fn report(c: &Catalog, source: Option<&Catalog>) -> Report {
    let mut r = Report {
        tag: c.tag.clone(),
        name: c.name.clone(),
        messages: c.messages.len(),
        wrong: c.errors.clone(),
        ..Default::default()
    };
    for (key, m) in &c.messages {
        for left in m.plurals_left_out(&c.speaker) {
            r.wrong.push((key.clone(), format!("this language has more plurals than it gives ({left})")));
        }
    }
    let Some(source) = source.filter(|s| s.tag != c.tag) else { return r };
    let broken: BTreeSet<&str> = c.errors.iter().map(|(k, _)| k.as_str()).collect();
    for (key, ours) in &source.messages {
        let Some(theirs) = c.messages.get(key) else {
            if !broken.contains(key.as_str()) {
                r.missing.push(key.clone());
            }
            continue;
        };
        let (ours, theirs) = (ours.names(), theirs.names());
        let list = |names: Vec<&&str>| names.iter().map(|n| format!("{{{n}}}")).collect::<Vec<_>>().join(", ");
        let unknown: Vec<_> = theirs.difference(&ours).collect();
        if !unknown.is_empty() {
            r.wrong.push((key.clone(), format!("{} isn't in the source's words, so nothing fills it", list(unknown))));
        }
        let dropped: Vec<_> = ours.difference(&theirs).collect();
        if !dropped.is_empty() {
            r.wrong.push((key.clone(), format!("leaves out {}", list(dropped))));
        }
    }
    r.extra = c.messages.keys().filter(|k| !source.messages.contains_key(*k)).cloned().collect();
    r
}
