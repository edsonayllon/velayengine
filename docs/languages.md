# A game in several languages

A game's words go in one file for each language, and what is on screen names them by key. The
player's device picks the language, or the player does.

## The files

`assets/lang/en.json`, `assets/lang/fr.json`, `assets/lang/pt-BR.json`: named by language tag.

```json
{
  "@name": "Français",
  "menu": {"play": "Jouer", "quit": "Quitter"},
  "@menu.play": "On the title screen, up to 8 letters",
  "keys": "{count, plural, one {# clé} many {# clés} other {# clés}}",
  "greeting": "Bonjour, {name}"
}
```

- Groups nest: the first word's key is `menu.play`.
- `@name` is what the language calls itself, for a menu of languages. Any other name that begins
  with `@` is a note for the translator.
- Messages are written in the common part of ICU MessageFormat, which translators' tools read:

| Written | Shows |
|---|---|
| `{name}` | A value. A number is written the language's way: `1,234`, `1.234`, `१,२३४` |
| `{n, number, integer}`, `{n, number, ::.00}` | A number rounded to a whole, or to two places |
| `{n, plural, =0 {none} one {# key} other {# keys}}` | By the language's own plurals; `#` is the number |
| `{n, selectordinal, one {#st} two {#nd} few {#rd} other {#th}}` | 1st, 2nd, 3rd |
| `{who, select, knight {Sir} other {}}` | By a word |
| `'{'` | A brace as it stands |

Dates, times and percentages aren't formatted: put the finished text in as a value.

## On screen

```json
[
  {"op": "spawn", "name": "language", "components": {"Language": {}}},
  {"op": "spawn", "name": "play", "components": {
    "UiText": {"text": "Play"}, "UiTranslate": {"key": "menu.play"}}},
  {"op": "spawn", "name": "keys", "components": {
    "UiText": {"text": "3 keys"}, "UiTranslate": {"key": "keys", "values": {"count": 3}}}}
]
```

`UiTranslate` writes the words into the `UiText` beside it as the game runs, and again whenever
the language, a value or the file changes. `label` and `placeholder` do the same for
`UiButton.label` (what a screen reader says) and `UiTextField.placeholder`. Keep the source words in
`UiText.text`: they show in the editor, where nothing is running.

`Language {current: ""}` shows the player's own language when the game has it (a close one will do:
`fr` for `fr-CA`), else `source` (`en`). A button with the action `language:fr` changes it, and
`language:` goes back to the device's. A message a translation lacks shows in the source language.

In code: `velay_lang::tr(world, "keys", &[("count", 3.into())])`, `velay_lang::set_language(world,
"fr")` and `velay_lang::languages(world)`, which gives each tag and name for a menu. Keeping the
player's choice between runs is up to the game: save `Language.current` with its other settings.

A game's logic goes by keys and ids, never by the words. The words are written into the world, so
two players reading different languages have different `World::hash()`es.

## Fonts

The built-in fonts have Latin, Greek and Cyrillic letters. For another script, add a font and name
it by language:

```json
{"Language": {"fonts": {
  "ja": ["assets/fonts/NotoSansJP.ttf#wght=400"],
  "ar": ["assets/fonts/NotoSansArabic.ttf#wght=400"]}}}
```

An element keeps its own font for every character it has, and takes the rest from these. Noto Sans
is free to ship in a game and covers nearly every script. A variable font needs its weight said
(`#wght=400`): Noto Sans JP's default is hairline thin.

Arabic and Hebrew run right to left, Arabic letters join, Hindi and Thai marks sit where they
belong, and Chinese, Japanese and Thai lines break without spaces. What isn't done:

- The screen isn't mirrored for right-to-left languages: anchors and `align` stay as written.
- Text isn't set vertically, and emoji have no colour.
- A Chinese, Japanese or Korean font is 10 to 18 MB. Cutting it down to the characters used
  (`pyftsubset`, from fonttools) makes a web game load sooner.
- The App Store reads its list of languages from the app's own settings, which the export doesn't
  fill in yet.

## Checking

`lang_check` (`velay call lang.check '{}'`) reads every file and sets the screen in every language:

- `missing`, `extra`: keys the translation lacks, or that only it has;
- `wrong`: a message that can't be read, that drops a `{value}`, or that lacks a plural the
  language needs for a count up to 200 (Polish has `few` and `many`);
- `no_font_for`: characters that would draw as boxes, and which font to add;
- `screen`: what the layout checks find in this language and not in the source, such as German
  too long for its button. Check a play session to see the screen it is on;
- `with_words_a_third_longer`: the same, for words longer than any you have yet;
- `without_a_key`: text on screen with no `UiTranslate`.

`Language {current: "en-XA"}` plays the game in a test language, `[Ţéšţ~~]`: anything still in plain
letters isn't translated.
