//! `lang.check`: what a game's translations lack, and where a language breaks the screen.
//!
//! The first half reads the language files ([`velay_lang::check`]). The second sets the world's
//! screen in every language and runs the layout checks on each, so German that runs out of its
//! button is found without anyone reading German.

use crate::Engine;
use crate::engine::Target;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use velay_core::{EntityId, Language, UiText, UiTextField, UiTranslate, World};
use velay_lang::{TEST_LANGUAGE, Words};
use velay_ui::{CheckOptions, Fonts};

/// The most of one kind of thing listed: enough to work through, short enough to read.
const MOST: usize = 60;

#[derive(Deserialize)]
#[serde(default)]
struct Params {
    branch: Option<String>,
    session: Option<String>,
    /// Only these languages (default: all, and the test language).
    languages: Vec<String>,
    width: u32,
    height: u32,
}

impl Default for Params {
    fn default() -> Self {
        Params { branch: None, session: None, languages: Vec::new(), width: 1280, height: 720 }
    }
}

/// A list cut to [`MOST`], and how many there are in all.
fn listed<T: serde::Serialize>(all: &[T]) -> Value {
    if all.len() <= MOST { json!(all) } else { json!({"count": all.len(), "first": &all[..MOST]}) }
}

/// The world's language settings, turned to show `tag`.
fn turned(world: &mut World, language: &Language, tag: &str) -> Language {
    let to = Language { current: tag.into(), showing: tag.into(), ..language.clone() };
    let first = world.view::<Language>().entities().first().copied();
    let e = first.unwrap_or_else(|| world.spawn());
    world.insert(e, to.clone());
    to
}

impl Engine {
    pub(crate) fn lang_check(&self, p: Value) -> Result<Value> {
        let params: Params = serde_json::from_value(p)
            .context("lang.check params: {languages?: [tag], width?, height?, branch?, session?}")?;
        let root = self.project_root().context("lang.check needs a project")?;
        let world = self.clone_world(&Target { branch: params.branch.clone(), session: params.session.clone() })?;
        let language = world.view::<Language>().values().first().cloned().unwrap_or_default();
        let words = Words::load(Some(root.clone()), &language.folder, &language.source);
        if words.languages().next().is_none() {
            bail!(
                "no language files in {folder}: write the game's own words to {folder}/{source}.json \
                 ({{\"menu\": {{\"play\": \"Play\"}}}}), then one file like it for each language",
                folder = language.folder,
                source = language.source
            );
        }
        let source = words.get(&language.source).with_context(|| {
            format!(
                "no {}/{}.json: Language.source names the language the game is written in",
                language.folder, language.source
            )
        })?;
        for tag in &params.languages {
            if words.get(tag).is_none() {
                let have: Vec<&str> = words.languages().map(|c| c.tag.as_str()).collect();
                bail!("no {}/{tag}.json (there are {})", language.folder, have.join(", "));
            }
        }
        let asked =
            |tag: &str| params.languages.is_empty() || params.languages.iter().any(|l| l.eq_ignore_ascii_case(tag));

        // The screen in every language, each held against the source's.
        let (w, h) = (params.width.clamp(16, 8192) as f32, params.height.clamp(16, 8192) as f32);
        let mut fonts = Fonts::new(Some(root.clone()));
        let mut sizes: BTreeMap<String, Option<(u32, u32)>> = BTreeMap::new();
        let mut screen = |tag: &str| {
            let mut world = world.clone();
            turned(&mut world, &language, tag);
            velay_lang::write(&mut world, &words, tag);
            let layout = velay_ui::layout_world(&world, &mut fonts, w, h, &mut |path| {
                *sizes.entry(path.into()).or_insert_with(|| image::image_dimensions(root.join(path)).ok())
            });
            velay_ui::check(&world, &layout, &CheckOptions::default())
        };
        let usual: BTreeSet<(&str, EntityId, Option<EntityId>)> =
            screen(source.tag.as_str()).iter().map(|i| (i.kind, i.entity, i.other)).collect();
        let mut broken = |tag: &str| -> Vec<Value> {
            let new = screen(tag).into_iter().filter(|i| !usual.contains(&(i.kind, i.entity, i.other)));
            new.map(|i| json!(i)).collect()
        };

        let mut ok = true;
        let mut out = Vec::new();
        for r in velay_lang::check(&words).into_iter().filter(|r| asked(&r.tag)) {
            let catalog = words.get(&r.tag).expect("just listed");
            let mut said = json!({"tag": r.tag, "name": r.name, "messages": r.messages});
            let mut problem = |what: &str, v: Value, any: bool| {
                if any {
                    said[what] = v;
                    ok = false;
                }
            };
            problem("missing", listed(&r.missing), !r.missing.is_empty());
            problem("extra", listed(&r.extra), !r.extra.is_empty());
            let wrong: Vec<Value> = r.wrong.iter().map(|(k, why)| json!({"key": k, "why": why})).collect();
            problem("wrong", listed(&wrong), !wrong.is_empty());
            let mut fonts = Fonts::new(Some(root.clone()));
            fonts.speak(Some(&Language { current: r.tag.clone(), showing: r.tag.clone(), ..language.clone() }));
            let boxes = fonts.missing("sans", &catalog.letters());
            if !boxes.is_empty() {
                let shown: String = boxes.chars().take(40).collect();
                problem(
                    "no_font_for",
                    json!({"characters": shown, "count": boxes.chars().count(), "fix": fix(&boxes, &r.tag)}),
                    true,
                );
            }
            if !fonts.errors().is_empty() {
                problem("fonts", json!(fonts.errors()), true);
            }
            if r.tag != source.tag {
                let screen = broken(&r.tag);
                problem("screen", listed(&screen), !screen.is_empty());
            }
            out.push(said);
        }
        // The words of the longest language there could be.
        let mut r = json!({"source": source.tag, "folder": language.folder, "size": [w, h], "languages": out});
        if asked(TEST_LANGUAGE) && words.languages().all(|c| c.tag != TEST_LANGUAGE) {
            let screen = broken(TEST_LANGUAGE);
            if !screen.is_empty() {
                r["with_words_a_third_longer"] = listed(&screen);
            }
        }

        // What the world asks for that no file has, and words typed in with no key.
        let name = |e: EntityId| world.name(e).map_or_else(|| json!(e), |n| json!(n));
        let mut unknown = Vec::new();
        for (e, t) in world.view::<UiTranslate>().iter() {
            for key in [&t.key, &t.label, &t.placeholder] {
                if !key.is_empty() && !source.messages.contains_key(key) {
                    unknown.push(json!({"entity": name(e), "key": key}));
                }
            }
        }
        if !unknown.is_empty() {
            ok = false;
            r["unknown_keys"] = listed(&unknown);
        }
        let (keyed, fields) = (world.view::<UiTranslate>(), world.view::<UiTextField>());
        let typed: Vec<Value> = world
            .view::<UiText>()
            .iter()
            .filter(|(e, t)| {
                t.text.chars().any(char::is_alphabetic)
                    && keyed.get(*e).is_none_or(|k| k.key.is_empty())
                    && !fields.contains(*e)
            })
            .map(|(e, t)| json!({"entity": name(e), "text": t.text.chars().take(60).collect::<String>()}))
            .collect();
        if !typed.is_empty() {
            r["without_a_key"] = listed(&typed);
        }
        r["ok"] = json!(ok);
        Ok(r)
    }
}

/// Which font to add for characters none has.
fn fix(characters: &str, tag: &str) -> String {
    let language = tag.split('-').next().unwrap_or(tag);
    let family = characters.chars().find_map(|c| {
        let family = match u32::from(c) {
            0x3040..=0x30ff => "JP",
            0xac00..=0xd7af | 0x1100..=0x11ff => "KR",
            0x2e80..=0x9fff | 0xf900..=0xfaff | 0xff00..=0xffef | 0x20000..=0x3ffff => match language {
                "ja" => "JP",
                "ko" => "KR",
                _ if velay_lang::words::is_traditional(tag) => "TC",
                _ => "SC",
            },
            0x0530..=0x058f => "Armenian",
            0x0590..=0x05ff => "Hebrew",
            0x0600..=0x06ff | 0x0750..=0x077f => "Arabic",
            0x0700..=0x074f => "Syriac",
            0x0780..=0x07bf => "Thaana",
            0x0900..=0x097f => "Devanagari",
            0x0980..=0x09ff => "Bengali",
            0x0a00..=0x0a7f => "Gurmukhi",
            0x0a80..=0x0aff => "Gujarati",
            0x0b00..=0x0b7f => "Oriya",
            0x0b80..=0x0bff => "Tamil",
            0x0c00..=0x0c7f => "Telugu",
            0x0c80..=0x0cff => "Kannada",
            0x0d00..=0x0d7f => "Malayalam",
            0x0d80..=0x0dff => "Sinhala",
            0x0e00..=0x0e7f => "Thai",
            0x0e80..=0x0eff => "Lao",
            0x1000..=0x109f => "Myanmar",
            0x10a0..=0x10ff => "Georgian",
            0x1200..=0x137f => "Ethiopic",
            0x1780..=0x17ff => "Khmer",
            0x1800..=0x18af => "Mongolian",
            _ => return None,
        };
        Some(family)
    });
    match family {
        Some(f) => format!(
            "add Noto Sans {f} (free for games: github.com/google/fonts/tree/main/ofl/notosans{}) to assets/fonts, and \
             {{\"{language}\": [\"assets/fonts/NotoSans{f}.ttf#wght=400\"]}} to Language.fonts",
            f.to_lowercase()
        ),
        None => "add a font that has them to Language.fonts".into(),
    }
}
