//! Screen-space UI layout without a GPU: `UiPanel`, `UiImage`, `UiText` and `UiScroll` laid out
//! into pixel rectangles, in draw order, with clipping and hit testing.
//!
//! The renderer draws from this layout, the sim hit-tests pointers against it, and `view.inspect`
//! reports from it, so all three agree on where every element is. Layout is in UI units of
//! 1/720 of the screen height: each element is placed in its container (the screen, or its UI
//! parent's rectangle). Two OFL fonts are built in: EB Garamond (`serif`) and Lato (`sans`); see
//! `fonts/*-OFL.txt`. Scripts they don't have come from the project's own fonts
//! (`Language.fonts`), shaped by [`shape`].

pub mod flow;
mod shape;

use ab_glyph::{Font, FontArc, GlyphId, PxScale, ScaleFont};
use rustc_hash::FxHashMap;
use serde::Serialize;
use std::path::PathBuf;
use velay_core::{
    EntityId, Parent, UiAlign, UiAnchor, UiButton, UiImage, UiPanel, UiPin, UiScroll, UiText, UiWorld, World,
};

pub use ab_glyph;

/// The built-in serif font (EB Garamond).
pub const SERIF: &[u8] = include_bytes!("../fonts/EBGaramond.ttf");
/// The built-in sans font (Lato).
pub const SANS: &[u8] = include_bytes!("../fonts/Lato-Regular.ttf");
/// Inter, the face Velay's own screens are set in: a neutral sans drawn for
/// reading interfaces on a screen. Regular, with a light and a medium weight.
pub const INTER: &[u8] = include_bytes!("../fonts/Inter-Regular.ttf");
/// Inter Light. Its strokes are thin, so set it at 20 units or more.
pub const INTER_LIGHT: &[u8] = include_bytes!("../fonts/Inter-Light.ttf");
/// Inter Medium.
pub const INTER_MEDIUM: &[u8] = include_bytes!("../fonts/Inter-Medium.ttf");

/// The built-in fonts by `UiText.font` name, in index order. `""` means the first.
const BUILTIN: [(&str, &[u8]); 5] =
    [("serif", SERIF), ("sans", SANS), ("inter", INTER), ("inter-light", INTER_LIGHT), ("inter-medium", INTER_MEDIUM)];

/// The index of a built-in font name.
fn builtin_index(name: &str) -> Option<usize> {
    if name.is_empty() { Some(0) } else { BUILTIN.iter().position(|(n, _)| *n == name) }
}
/// UI units per screen height.
pub const UI_HEIGHT: f32 = 720.0;

/// Loaded fonts: the built-ins, then project font files on first use.
#[derive(Clone)]
pub struct Fonts {
    fonts: Vec<FontArc>,
    /// Each font as the shaper reads it, parsed when it is first needed.
    shapers: Vec<std::sync::Arc<Shaper>>,
    /// The language text is laid out for, and the fonts to look in, in order, for characters an
    /// element's own font lacks ([`Fonts::speak`]).
    language: String,
    others: Vec<String>,
    files: FxHashMap<String, Option<u32>>,
    errors: Vec<String>,
    /// The folder project font paths resolve against.
    pub root: Option<PathBuf>,
}

/// What a variable font is set to: each axis and its value.
type Axes = Vec<([u8; 4], f32)>;

/// A font as the text shaper reads it.
struct Shaper {
    from: ShaperFrom,
    font: std::sync::OnceLock<Option<harfrust::Font>>,
}

enum ShaperFrom {
    Builtin(&'static [u8]),
    /// A project font file, set to its axes.
    File(PathBuf, Axes),
}

impl Shaper {
    fn new(from: ShaperFrom) -> std::sync::Arc<Shaper> {
        std::sync::Arc::new(Shaper { from, font: std::sync::OnceLock::new() })
    }

    fn font(&self) -> Option<&harfrust::Font> {
        self.font
            .get_or_init(|| match &self.from {
                ShaperFrom::Builtin(bytes) => harfrust::Font::new(*bytes, 0),
                ShaperFrom::File(path, axes) => {
                    let font = harfrust::Font::new(velay_assets::read(path).ok()?, 0)?;
                    if axes.is_empty() {
                        return Some(font);
                    }
                    let axes = axes.iter().map(|(tag, v)| (harfrust::Tag::new(tag), *v));
                    Some(font.instance_builder().variations(axes).build())
                }
            })
            .as_ref()
    }
}

impl Default for Fonts {
    fn default() -> Self {
        Fonts::new(None)
    }
}

impl Fonts {
    /// The built-in fonts, with project font paths resolved against `root`.
    pub fn new(root: Option<PathBuf>) -> Fonts {
        Fonts {
            fonts: BUILTIN.iter().filter_map(|(n, _)| builtin_font(n).cloned()).collect(),
            shapers: BUILTIN.iter().map(|(_, bytes)| Shaper::new(ShaperFrom::Builtin(bytes))).collect(),
            language: String::new(),
            others: Vec::new(),
            files: FxHashMap::default(),
            errors: Vec::new(),
            root,
        }
    }

    /// Loads a font, set to `axes` (`wght=500,opsz=36`) when it's a variable font. An axis the
    /// font doesn't have is an error naming it.
    fn with_axes(bytes: Vec<u8>, axes: &str) -> Result<(FontArc, Axes), String> {
        use ab_glyph::VariableFont;
        let mut font = ab_glyph::FontVec::try_from_vec(bytes).map_err(|e| format!("{e}"))?;
        let mut set = Vec::new();
        for part in axes.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (tag, value) = part.split_once('=').ok_or_else(|| format!("axis {part:?} isn't tag=value"))?;
            let value: f32 = value.trim().parse().map_err(|_| format!("axis {tag} value {value:?} isn't a number"))?;
            let tag = tag.trim().as_bytes();
            let Ok(tag) = <[u8; 4]>::try_from(tag) else {
                return Err(format!("axis tag {:?} isn't four letters", String::from_utf8_lossy(tag)));
            };
            if !font.set_variation(&tag, value) {
                let have: Vec<String> =
                    font.variations().iter().map(|v| String::from_utf8_lossy(&v.tag).into_owned()).collect();
                return Err(format!("no axis {} (it has {})", String::from_utf8_lossy(&tag), have.join(", ")));
            }
            set.push((tag, value));
        }
        Ok((FontArc::new(font), set))
    }

    /// The font index for a `UiText.font` name, loading a project font file on first use. A
    /// file that fails to load falls back to `sans` and is reported in [`Fonts::errors`].
    pub fn index(&mut self, name: &str) -> u32 {
        if let Some(i) = builtin_index(name) {
            return i as u32;
        }
        if let Some(i) = self.files.get(name) {
            return i.unwrap_or(1);
        }
        // A variable font's axes follow the path: `Jost.ttf#wght=500,opsz=36`.
        let (file, axes) = name.split_once('#').unwrap_or((name, ""));
        let path = match &self.root {
            Some(r) => r.join(file),
            None => PathBuf::from(file),
        };
        let loaded = match velay_assets::read(&path) {
            // On its way (the web): `sans` for now, asked again next time.
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return 1,
            r => r.map_err(|e| format!("{e}")).and_then(|bytes| Self::with_axes(bytes, axes)),
        };
        let idx = match loaded {
            Ok((f, axes)) => {
                self.fonts.push(f);
                self.shapers.push(Shaper::new(ShaperFrom::File(path, axes)));
                Some(self.fonts.len() as u32 - 1)
            }
            Err(e) => {
                let msg = format!("{name}: font failed to load from {} ({e}); using \"sans\"", path.display());
                log::warn!("{msg}");
                self.errors.push(msg);
                None
            }
        };
        self.files.insert(name.to_string(), idx);
        idx.unwrap_or(1)
    }

    /// A loaded font by index.
    pub fn get(&self, i: u32) -> &FontArc {
        &self.fonts[i as usize]
    }

    /// Fonts that failed to load, as `"<path>: <reason>"`.
    pub fn errors(&self) -> &[String] {
        &self.errors
    }

    /// Lays text out for the language showing: its rules for breaking lines and choosing letter
    /// forms, and its fonts for characters an element's own font lacks. [`layout_world`] calls
    /// this with the world's `Language`.
    pub fn speak(&mut self, language: Option<&velay_core::Language>) {
        let tag = language.map_or("", |l| l.tag());
        if self.language != tag {
            self.language = tag.to_string();
        }
        self.others.clear();
        let Some(l) = language else { return };
        // The nearest of the language's own (`pt-BR`, then `pt`), then everyone else's.
        let near = |k: &str| {
            let under = tag.len() > k.len() && tag.starts_with(k) && tag.as_bytes()[k.len()] == b'-';
            if k == tag { 0 } else { 1 + usize::from(!under) }
        };
        let mut lists: Vec<(&String, &Vec<String>)> = l.fonts.iter().collect();
        lists.sort_by_key(|(k, _)| near(k));
        for name in lists.into_iter().flat_map(|(_, names)| names) {
            if !self.others.contains(name) {
                self.others.push(name.clone());
            }
        }
    }

    /// The language text is laid out for (`""` when the world names none).
    pub fn language(&self) -> &str {
        &self.language
    }

    /// Whether a loaded font has a glyph for `c`.
    fn has(&self, font: u32, c: char) -> bool {
        self.get(font).glyph_id(c).0 != 0
    }

    /// The font to draw `c` with: `base` when it has it, else the first of the language's fonts
    /// that does, else a built-in one. `None` when none has. A font file is only read once a
    /// character needs it.
    pub fn font_for(&mut self, base: u32, c: char) -> Option<u32> {
        if self.has(base, c) {
            return Some(base);
        }
        for i in 0..self.others.len() {
            let name = self.others[i].clone();
            let font = self.index(&name);
            if self.has(font, c) {
                return Some(font);
            }
        }
        // A world that names no language is drawn as it always was, boxes and all, which the
        // layout check reports.
        if self.language.is_empty() {
            return None;
        }
        // Inter first: it has the most.
        [2, 1, 0].into_iter().find(|&f| self.has(f, c))
    }

    /// The characters of `text` that neither the font named `base` nor any other here has.
    pub fn missing(&mut self, base: &str, text: &str) -> String {
        let base = self.index(base);
        let mut out = String::new();
        for c in text.chars().filter(|c| shape::wants_glyph(*c)) {
            if !out.contains(c) && self.font_for(base, c).is_none() {
                out.push(c);
            }
        }
        out
    }

    /// A loaded font as the shaper reads it.
    fn shaper(&self, font: u32) -> Option<&harfrust::Font> {
        self.shapers[font as usize].font()
    }
}

/// One glyph of a laid-out line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    pub id: GlyphId,
    /// The font it is from ([`Fonts::get`]): the block's, or another that has the character.
    pub font: u32,
    /// Where the pen is along the line, in pixels.
    pub x: f32,
    /// How far below the baseline it is set, in pixels (an accent over a letter is above: negative).
    pub y: f32,
    /// It touches its neighbours (Arabic, Hindi): drawn where it is to a part of a pixel, or a
    /// seam shows between them.
    pub touches: bool,
}

/// A laid-out line: its glyphs from left to right, and its width in pixels.
#[derive(Clone, Debug)]
pub struct Line {
    pub glyphs: Vec<Glyph>,
    pub width: f32,
}

/// A text block laid out at its pixel size.
#[derive(Clone, Debug)]
pub struct TextBlock {
    pub font: u32,
    /// The em size in pixels: what "glyph size" means in layout checks.
    pub px: f32,
    pub lines: Vec<Line>,
    /// Width and height of the block in pixels.
    pub size: [f32; 2],
    /// The font's ascent at `px`: the first baseline sits this far below the block's top.
    pub ascent: f32,
    /// The wrap width in pixels (0 = no wrapping). A line wider than this holds a word that
    /// can't be broken.
    pub max_width: f32,
    /// The characters no font has, which draw as boxes.
    pub missing: String,
}

/// One laid-out UI entity.
#[derive(Clone, Debug)]
pub struct Element {
    pub entity: EntityId,
    /// Its UI parent, if any.
    pub parent: Option<EntityId>,
    /// The element's box in pixels `[x, y, w, h]`: the panel or image box, or the text block for
    /// text alone.
    pub rect: [f32; 4],
    /// Where its text is drawn, when it has text.
    pub text_rect: Option<[f32; 4]>,
    /// Where its image is drawn, when it has one.
    pub image_rect: Option<[f32; 4]>,
    pub text: Option<TextBlock>,
    pub has_panel: bool,
    pub has_image: bool,
    /// Opacity including every ancestor's.
    pub opacity: f32,
    /// Visible itself and through every ancestor.
    pub visible: bool,
    pub z: i32,
    /// The scrolling viewports above it, intersected, in pixels: nothing outside is drawn.
    pub clip: Option<[f32; 4]>,
    /// For a `UiScroll` panel: its content's extent below and right of the panel's top-left
    /// corner, in UI units, with the scroll offset removed. The furthest the offset can go is
    /// `content - viewport`.
    pub scroll_content: Option<[f32; 2]>,
}

impl Element {
    /// Whether anything of it is drawn (visible, with some opacity, not wholly clipped away).
    pub fn drawn(&self) -> bool {
        self.visible && self.opacity > 0.0 && self.clip.is_none_or(|c| intersect(c, self.rect).is_some())
    }
}

/// A frame's UI, in draw order (later draws on top).
#[derive(Clone, Debug, Default)]
pub struct Layout {
    pub width: f32,
    pub height: f32,
    /// Pixels per UI unit.
    pub unit: f32,
    pub elements: Vec<Element>,
    index: FxHashMap<EntityId, usize>,
}

impl Layout {
    /// The element for an entity.
    pub fn get(&self, e: EntityId) -> Option<&Element> {
        self.index.get(&e).map(|&i| &self.elements[i])
    }

    /// The topmost drawn element under a pixel, respecting clipping.
    pub fn hit(&self, x: f32, y: f32) -> Option<EntityId> {
        self.elements
            .iter()
            .rev()
            .find(|el| el.drawn() && contains(el.rect, x, y) && el.clip.is_none_or(|c| contains(c, x, y)))
            .map(|el| el.entity)
    }

    /// The first ancestor-or-self of `e` that satisfies `f` (UI parents only).
    pub fn up(&self, mut e: EntityId, mut f: impl FnMut(EntityId) -> bool) -> Option<EntityId> {
        for _ in 0..64 {
            if f(e) {
                return Some(e);
            }
            e = self.get(e)?.parent?;
        }
        None
    }
}

/// Whether a rect `[x, y, w, h]` contains a point.
pub fn contains(r: [f32; 4], x: f32, y: f32) -> bool {
    x >= r[0] && y >= r[1] && x < r[0] + r[2] && y < r[1] + r[3]
}

/// The overlap of two rects, if they overlap with positive area.
pub fn intersect(a: [f32; 4], b: [f32; 4]) -> Option<[f32; 4]> {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = (a[0] + a[2]).min(b[0] + b[2]);
    let y1 = (a[1] + a[3]).min(b[1] + b[3]);
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1 - x0, y1 - y0])
}

/// Places a `size` box in `container` at `anchor` plus `offset` (pixels).
pub fn place(container: [f32; 4], anchor: UiAnchor, offset: [f32; 2], size: [f32; 2]) -> [f32; 4] {
    let [fx, fy] = anchor.fraction();
    let x = container[0] + container[2] * fx - size[0] * fx + offset[0];
    let y = container[1] + container[3] * fy - size[1] * fy + offset[1];
    [x, y, size[0], size[1]]
}

/// The scale at which a font's em square is `px` pixels tall (ab_glyph scales by ascent-descent).
pub fn px_scale(f: &FontArc, px: f32) -> PxScale {
    let upem = f.units_per_em().unwrap_or(1000.0);
    PxScale::from(px * f.height_unscaled() / upem)
}

/// Lays a `UiText` out at a screen height of `h` pixels.
pub fn text_block(fonts: &mut Fonts, t: &UiText, unit: f32) -> TextBlock {
    text_block_scaled(fonts, t, unit, 1.0)
}

/// [`text_block`] with the player's text scale (`UiSettings.text_scale`).
pub fn text_block_scaled(fonts: &mut Fonts, t: &UiText, unit: f32, text_scale: f32) -> TextBlock {
    let font = fonts.index(&t.font);
    // Another script, or a character the font lacks and another has.
    if shape::needed(&t.text)
        || t.text.chars().any(|c| shape::wants_glyph(c) && !fonts.has(font, c) && fonts.font_for(font, c).is_some())
    {
        return shaped_block(fonts, font, t, unit, text_scale);
    }
    let f = fonts.get(font);
    let px = (t.font_size * unit * text_scale.clamp(0.5, 4.0)).max(1.0);
    let max_width = t.max_width * unit;
    // A headline that shrinks to its width instead of wrapping.
    let px = if t.shrink && max_width > 0.0 {
        let wide = layout(f, px, &t.text, 0.0).iter().map(|l| l.width).fold(0.0, f32::max);
        if wide > max_width { (px * max_width / wide).max(1.0) } else { px }
    } else {
        px
    };
    let max_width = if t.shrink { 0.0 } else { max_width };
    let mut lines = if t.align == UiAlign::Center && !t.fill_lines {
        layout_balanced(f, px, &t.text, max_width)
    } else {
        layout(f, px, &t.text, max_width)
    };
    if t.max_lines > 0 {
        // Cut to the lines allowed; the last ends in "…" if text was cut or a word too long to
        // break runs past the width.
        let cut = lines.len() > t.max_lines as usize;
        lines.truncate(t.max_lines as usize);
        if let Some(last) = lines.last_mut()
            && (cut || (max_width > 0.0 && last.width > max_width))
        {
            ellipsize(f, px, last, max_width);
        }
    }
    let sf = f.as_scaled(px_scale(f, px));
    let advance = t.line_height * px;
    let width = lines.iter().map(|l| l.width).fold(0.0, f32::max);
    let height = sf.ascent() - sf.descent() + advance * (lines.len().saturating_sub(1)) as f32;
    let mut missing = String::new();
    for g in lines.iter_mut().flat_map(|l| &mut l.glyphs) {
        g.font = font;
    }
    if lines.iter().any(|l| l.glyphs.iter().any(|g| g.id.0 == 0)) {
        for c in t.text.chars().filter(|&c| shape::wants_glyph(c) && f.glyph_id(c).0 == 0) {
            if !missing.contains(c) {
                missing.push(c);
            }
        }
    }
    TextBlock { font, px, lines, size: [width, height], ascent: sf.ascent(), max_width, missing }
}

/// [`text_block_scaled`] for text that must be shaped (`shape.rs`). The same rules throughout:
/// even lines when centred, `shrink`, `max_lines` and its ellipsis, and the element's own font
/// setting the block's height and its lines apart.
fn shaped_block(fonts: &mut Fonts, font: u32, t: &UiText, unit: f32, text_scale: f32) -> TextBlock {
    let shaped = shape::Shaped::new(fonts, font, &t.text);
    let mut px = (t.font_size * unit * text_scale.clamp(0.5, 4.0)).max(1.0);
    let mut max_width = t.max_width * unit;
    if t.shrink && max_width > 0.0 {
        let wide = shaped.wrap(0.0).iter().map(|l| l.2).fold(0.0, f32::max) * px;
        if wide > max_width {
            px = (px * max_width / wide).max(1.0);
        }
        max_width = 0.0;
    }
    let em_width = max_width / px;
    let mut spans =
        if t.align == UiAlign::Center && !t.fill_lines { shaped.wrap_even(em_width) } else { shaped.wrap(em_width) };
    let cut = t.max_lines > 0 && spans.len() > t.max_lines as usize;
    if cut {
        spans.truncate(t.max_lines as usize);
    }
    let mut lines: Vec<Line> = spans.iter().map(|s| shaped.set(fonts, s, px)).collect();
    if t.max_lines > 0
        && let (Some(last), Some(span)) = (lines.last_mut(), spans.last())
        && (cut || (max_width > 0.0 && last.width > max_width))
    {
        *last = shaped.set_cut(fonts, font, span, px, em_width);
    }
    let f = fonts.get(font);
    let sf = f.as_scaled(px_scale(f, px));
    let width = lines.iter().map(|l| l.width).fold(0.0, f32::max);
    let height = sf.ascent() - sf.descent() + t.line_height * px * (lines.len().saturating_sub(1)) as f32;
    TextBlock { font, px, lines, size: [width, height], ascent: sf.ascent(), max_width, missing: shaped.missing }
}

/// Lays out every UI entity in `world` on a `w` x `h` pixel screen. `image_size` gives a texture
/// path's pixel size (`None` when unknown, which lays the image out as 1x1).
pub fn layout_world(
    world: &World,
    fonts: &mut Fonts,
    w: f32,
    h: f32,
    image_size: &mut dyn FnMut(&str) -> Option<(u32, u32)>,
) -> Layout {
    layout_tree(world, None, fonts, w, h, image_size)
}

/// Lays out the UI of a world-space panel (`UiWorld` entity `root`) on its own pixel size.
pub fn layout_panel(
    world: &World,
    root: EntityId,
    fonts: &mut Fonts,
    image_size: &mut dyn FnMut(&str) -> Option<(u32, u32)>,
) -> Layout {
    let (w, h) = world.get::<UiWorld>(root).map(|p| p.pixels()).unwrap_or((16, 16));
    layout_tree(world, Some(root), fonts, w as f32, h as f32, image_size)
}

/// The world-space panel an entity's UI belongs to, if any (its nearest `UiWorld` ancestor).
pub fn panel_of(world: &World, e: EntityId) -> Option<EntityId> {
    let parents = world.view::<Parent>();
    let panels = world.view::<UiWorld>();
    let mut cur = e;
    for _ in 0..64 {
        if panels.contains(cur) {
            return Some(cur);
        }
        cur = parents.get(cur).map(|p| p.entity).filter(|p| *p != cur)?;
    }
    None
}

/// Whether `world` has a scene to show apart from its screen UI: anything visible drawn in 3D (a
/// mesh, or a world-space UI panel). A game made only of screen UI (cards, a board) has none: its
/// UI *is* the game, so a picture of it must keep the UI. Hidden ones don't count: a game that
/// opens on a full-screen menu and hides its 3D until play starts shows only the menu, and a
/// picture that took the menu off would be empty.
pub fn has_scene(world: &World) -> bool {
    world.entities().any(|e| {
        world.get::<velay_core::MeshRenderer>(e).is_some_and(|m| m.visible)
            || world.get::<UiWorld>(e).is_some_and(|w| w.visible)
    })
}

/// Takes the screen UI off `world`: every `UiPanel`, `UiText`, `UiImage`, `UiButton` and
/// `UiScroll` not inside a world-space panel loses those components, so a render shows the scene
/// alone. UI on `UiWorld` panels is part of the scene and stays, and so does screen art the game
/// tags `decor` (with what's under it): a fan of cards or drifting shapes is the picture, not
/// words over it. Used for pictures of a game (the hub's tiles), where the game's own words
/// would fight whatever is laid over the picture.
pub fn strip_screen_ui(world: &mut World) {
    let decor = |e: EntityId| {
        let tags = world.view::<velay_core::Tags>();
        let parents = world.view::<Parent>();
        let mut cur = e;
        for _ in 0..64 {
            if tags.get(cur).is_some_and(|t| t.0.iter().any(|x| x == "decor")) {
                return true;
            }
            match parents.get(cur).map(|p| p.entity).filter(|p| *p != cur) {
                Some(p) => cur = p,
                None => return false,
            }
        }
        false
    };
    let screen: Vec<EntityId> = world
        .entities()
        .filter(|&e| {
            (world.has::<UiPanel>(e)
                || world.has::<UiText>(e)
                || world.has::<UiImage>(e)
                || world.has::<UiButton>(e)
                || world.has::<UiScroll>(e))
                && panel_of(world, e).is_none()
                && !decor(e)
        })
        .collect();
    for e in screen {
        world.remove::<UiPanel>(e);
        world.remove::<UiText>(e);
        world.remove::<UiImage>(e);
        world.remove::<UiButton>(e);
        world.remove::<UiScroll>(e);
    }
}

/// Where a world point lands on a `w` x `h` screen through the world's active camera (pixels
/// from the top-left), or `None` behind it or without a camera. The renderer's projection
/// (right-handed, depth 0..1), so a pinned label sits exactly over what it labels.
pub fn project_point(world: &World, point: glam::Vec3, w: f32, h: f32) -> Option<[f32; 2]> {
    Projector::new(world, w, h)?.project(point)
}

/// The world's first active camera as a view-projection matrix for a `w` x `h` pixel screen:
/// what [`sprite_quads`] takes when there is no renderer's view to hand (hit testing).
pub fn camera_view_proj(world: &World, w: f32, h: f32) -> Option<glam::Mat4> {
    Projector::new(world, w, h).map(|p| p.vp)
}

/// One `Sprite` as it lands on screen.
#[derive(Clone, Debug, PartialEq)]
pub struct SpriteQuad {
    pub entity: EntityId,
    /// The middle of the picture, in pixels from the screen's top-left.
    pub centre: [f32; 2],
    /// Its width and height in pixels.
    pub size: [f32; 2],
    /// Its turn about `centre`, in radians clockwise on screen.
    pub angle: f32,
    /// The part of the texture shown, `[u0, v0, u1, v1]`, with flips and mirroring worked in
    /// (`u0 > u1` is a picture drawn right to left).
    pub uv: [f32; 4],
    pub layer: i32,
    /// Depth from the camera, 0 at its near plane to 1 at its far one.
    pub depth: f32,
}

impl SpriteQuad {
    /// Whether a pixel is inside the picture's (turned) box.
    pub fn contains(&self, x: f32, y: f32) -> bool {
        let (s, c) = self.angle.sin_cos();
        let (dx, dy) = (x - self.centre[0], y - self.centre[1]);
        // The point in the picture's own axes: turned back by the angle.
        let (lx, ly) = (dx * c + dy * s, dy * c - dx * s);
        lx.abs() <= self.size[0] * 0.5 && ly.abs() <= self.size[1] * 0.5
    }
}

/// Every visible `Sprite` in `world` as it lands on a `w` x `h` pixel screen seen through
/// `view_proj`, in draw order (later draws on top): by layer, then farthest first, then entity
/// id. The renderer draws these and pointers hit-test them, so a tap lands on what is drawn.
/// `image_size` gives a texture path's pixel size (`None` when unknown, taken as 1x1).
pub fn sprite_quads(
    world: &World,
    view_proj: glam::Mat4,
    w: f32,
    h: f32,
    image_size: &mut dyn FnMut(&str) -> Option<(u32, u32)>,
) -> Vec<SpriteQuad> {
    use glam::{Vec2, Vec3};
    let sprites = world.view::<velay_core::Sprite>();
    let mut out = Vec::with_capacity(sprites.len());
    if sprites.is_empty() {
        return out;
    }
    let globals = velay_core::global_transforms(world);
    let to_px = |p: Vec3| -> Option<(Vec2, f32)> {
        let c = view_proj * p.extend(1.0);
        if c.w <= 1e-6 {
            return None;
        }
        let n = c.truncate() / c.w;
        Some((Vec2::new((n.x * 0.5 + 0.5) * w, (0.5 - n.y * 0.5) * h), n.z))
    };
    for (e, sp) in sprites.iter() {
        if !sp.visible || sp.tint[3] <= 0.0 {
            continue;
        }
        let tex = if sp.texture.is_empty() { (1, 1) } else { image_size(&sp.texture).unwrap_or((1, 1)) };
        let [sw, sh] = sp.world_size(tex);
        let m = globals
            .get(&e)
            .copied()
            .unwrap_or_else(|| world.get::<velay_core::Transform>(e).unwrap_or_default().matrix());
        // The picture's middle and its half-width and half-height as world vectors.
        let mid = m.transform_point3(Vec3::new((0.5 - sp.pivot[0]) * sw, (0.5 - sp.pivot[1]) * sh, 0.0));
        let right = m.transform_vector3(Vec3::X * sw * 0.5);
        let up = m.transform_vector3(Vec3::Y * sh * 0.5);
        let (Some((c, depth)), Some((px, _)), Some((py, _))) = (to_px(mid), to_px(mid + right), to_px(mid + up)) else {
            continue;
        };
        if !(0.0..=1.0).contains(&depth) {
            continue; // nearer than the near plane or past the far one
        }
        let (rx, ry) = (px - c, py - c);
        let size = [rx.length() * 2.0, ry.length() * 2.0];
        if size[0] <= 0.0 || size[1] <= 0.0 {
            continue;
        }
        let [tx, ty, tw, th] = sp.texels(tex);
        let (tex_w, tex_h) = (tex.0.max(1) as f32, tex.1.max(1) as f32);
        let mut uv = [tx / tex_w, ty / tex_h, (tx + tw) / tex_w, (ty + th) / tex_h];
        // On screen +y is down, so an unmirrored picture's up is anticlockwise of its right.
        // A negative scale (or a turn to face away) mirrors it: it is drawn bottom up instead.
        let mirrored = rx.perp_dot(ry) > 0.0;
        if sp.flip[0] {
            uv.swap(0, 2);
        }
        if sp.flip[1] != mirrored {
            uv.swap(1, 3);
        }
        out.push(SpriteQuad { entity: e, centre: c.into(), size, angle: rx.y.atan2(rx.x), uv, layer: sp.layer, depth });
    }
    out.sort_by(|a, b| {
        (a.layer, std::cmp::Reverse(a.depth.to_bits()), a.entity).cmp(&(
            b.layer,
            std::cmp::Reverse(b.depth.to_bits()),
            b.entity,
        ))
    });
    out
}

struct Projector {
    vp: glam::Mat4,
    w: f32,
    h: f32,
}

impl Projector {
    fn new(world: &World, w: f32, h: f32) -> Option<Projector> {
        let cams = world.view::<velay_core::Camera>();
        let (e, cam) = cams.iter().find(|(_, c)| c.active)?;
        let m = velay_core::global_transforms(world)
            .get(&e)
            .copied()
            .unwrap_or_else(|| world.get::<velay_core::Transform>(e).unwrap_or_default().matrix());
        let (_, rot, pos) = m.to_scale_rotation_translation();
        let view = glam::Mat4::from_rotation_translation(rot, pos).inverse();
        // The camera's lens (its frame and shift), as the renderer applies it.
        let aspect = w.max(1.0) / h.max(1.0);
        Some(Projector { vp: cam.projection(aspect) * view, w, h })
    }

    fn project(&self, p: glam::Vec3) -> Option<[f32; 2]> {
        let c = self.vp * p.extend(1.0);
        if c.w <= 1e-6 {
            return None;
        }
        let n = c.truncate() / c.w;
        Some([(n.x * 0.5 + 0.5) * self.w, (0.5 - n.y * 0.5) * self.h])
    }
}

/// Screen UI (`root: None`, everything not inside a world-space panel) or one panel's UI.
/// The part of a `w` × `h` screen nothing of the device is in the way of, or `None` for all of it.
fn safe_rect(world: &World, w: f32, h: f32) -> Option<[f32; 4]> {
    let input = world.resource::<velay_core::Input>()?;
    let m = input.host.safe_area;
    if m == [0; 4] || input.screen[0] <= 0.0 || input.screen[1] <= 0.0 {
        return None;
    }
    // A picture of the game may be another size than the screen it plays on.
    let (x, y) = (w / input.screen[0], h / input.screen[1]);
    let [top, right, bottom, left] = [m[0] as f32 * y, m[1] as f32 * x, m[2] as f32 * y, m[3] as f32 * x];
    (left + right < w && top + bottom < h).then_some([left, top, w - left - right, h - top - bottom])
}

fn layout_tree(
    world: &World,
    root: Option<EntityId>,
    fonts: &mut Fonts,
    w: f32,
    h: f32,
    image_size: &mut dyn FnMut(&str) -> Option<(u32, u32)>,
) -> Layout {
    let texts = world.view::<UiText>();
    let panels = world.view::<UiPanel>();
    let images = world.view::<UiImage>();
    // Only the screen's own UI: a world panel is always `UI_HEIGHT` tall.
    let units = match root {
        None => world.view::<velay_core::UiSettings>().values().first().map_or(UI_HEIGHT, |s| s.ui_height),
        Some(_) => UI_HEIGHT,
    };
    let units = if units.is_finite() && units >= 1.0 { units } else { UI_HEIGHT };
    let mut out = Layout { width: w, height: h, unit: h / units, ..Default::default() };
    if texts.is_empty() && panels.is_empty() && images.is_empty() {
        return out;
    }
    let scrolls = world.view::<UiScroll>();
    let parents = world.view::<Parent>();
    let unit = out.unit;
    let screen = [0.0, 0.0, w, h];
    fonts.speak(world.view::<velay_core::Language>().values().first());

    // Pinned roots: their container is the point their world position lands on (screen UI only).
    let pins = world.view::<UiPin>();
    let mut pinned: FxHashMap<EntityId, Option<[f32; 4]>> = FxHashMap::default();
    // Pins that keep their element on screen, with the margin in pixels.
    let mut kept: FxHashMap<EntityId, f32> = FxHashMap::default();
    if root.is_none() && !pins.is_empty() {
        let projector = Projector::new(world, w, h);
        let globals = velay_core::global_transforms(world);
        for (e, pin) in pins.iter() {
            let base = match pin.entity {
                Some(t) => globals
                    .get(&t)
                    .map(|m| m.w_axis.truncate())
                    .or_else(|| world.get::<velay_core::Transform>(t).map(|t| t.translation)),
                None => Some(glam::Vec3::ZERO),
            };
            let at = base.zip(projector.as_ref()).and_then(|(b, pr)| pr.project(b + glam::Vec3::from(pin.point)));
            pinned.insert(e, at.map(|[x, y]| [x, y, 0.0, 0.0]));
            if pin.keep_on_screen >= 0.0 {
                kept.insert(e, pin.keep_on_screen * unit);
            }
        }
    }

    // Every entity with any UI component, in id order (deterministic draw order).
    let mut ids: Vec<EntityId> =
        texts.entities().iter().chain(panels.entities()).chain(images.entities()).copied().collect();
    ids.sort_unstable();
    ids.dedup();
    // World-space panels draw their own subtrees; the screen draws everything else.
    if root.is_some() || !world.view::<UiWorld>().is_empty() {
        ids.retain(|&e| panel_of(world, e) == root);
    }
    let is_ui = |e: EntityId| ids.binary_search(&e).is_ok();
    let ui_parent = |e: EntityId| parents.get(e).map(|p| p.entity).filter(|p| *p != e && is_ui(*p));

    // Dynamic Type: the player's text size, set by the host.
    let text_scale = world.view::<velay_core::UiSettings>().values().first().map(|s| s.text_scale).unwrap_or(1.0);
    // Only this tree's text and pictures are measured: a world with several panels lays each
    // one out in turn, and shaping every panel's text for each of them would cost panels squared.
    let mut blocks: FxHashMap<EntityId, TextBlock> = FxHashMap::default();
    let mut img_sizes: FxHashMap<EntityId, [f32; 2]> = FxHashMap::default();
    for &e in &ids {
        if let Some(t) = texts.get(e)
            && !t.text.is_empty()
        {
            blocks.insert(e, text_block_scaled(fonts, t, unit, text_scale));
        }
        if let Some(im) = images.get(e) {
            let px = if im.texture.is_empty() { None } else { image_size(&im.texture) };
            img_sizes.insert(e, image_box(im, px.unwrap_or((1, 1)), unit));
        }
    }

    // Stacks: each visible child moves down by what its earlier siblings take up (pixels), and
    // a fitted stack is as tall as its children (worked out innermost first).
    let stacks = world.view::<velay_core::UiStack>();
    let mut stacked: FxHashMap<EntityId, f32> = FxHashMap::default();
    let mut fitted: FxHashMap<EntityId, f32> = FxHashMap::default();
    if !stacks.is_empty() {
        // `ids` is in id order, so siblings stack in spawn order.
        let mut kids: FxHashMap<EntityId, Vec<EntityId>> = FxHashMap::default();
        for &e in &ids {
            if let Some(p) = ui_parent(e).filter(|p| stacks.contains(*p)) {
                kids.entry(p).or_default().push(e);
            }
        }
        let sizes =
            Sizes { panels: &panels, images: &images, texts: &texts, blocks: &blocks, img_sizes: &img_sizes, unit };
        let mut seen = rustc_hash::FxHashSet::default();
        for &e in kids.keys() {
            stack_height(e, &sizes, &stacks, &kids, &mut stacked, &mut fitted, &mut seen, 0);
        }
    }

    #[derive(Clone, Copy)]
    struct Placed {
        rect: [f32; 4],
        opacity: f32,
        visible: bool,
        clip: Option<[f32; 4]>,
    }
    // What the device leaves clear of the screen (`UiPanel::safe_area`); all of a world panel is.
    let safe = root.is_none().then(|| safe_rect(world, w, h)).flatten();
    let own = |e: EntityId, container: [f32; 4]| -> ([f32; 4], f32, bool) {
        let container = match safe {
            Some(s) if ui_parent(e).and_then(|p| panels.get(p)).is_some_and(|p| p.safe_area) => {
                intersect(container, s).unwrap_or(container)
            }
            _ => container,
        };
        let px2 = |v: [f32; 2]| [v[0] * unit, v[1] * unit];
        // In a stack, the container's top is below the siblings before it.
        let container = match stacked.get(&e) {
            Some(&dy) => [container[0], container[1] + dy, container[2], container[3]],
            None => container,
        };
        if let Some(p) = panels.get(e) {
            let size = [
                if p.size[0] <= 0.0 { container[2] } else { p.size[0] * unit },
                match fitted.get(&e) {
                    Some(&h) => h,
                    None if p.size[1] <= 0.0 => container[3],
                    None => p.size[1] * unit,
                },
            ];
            return (place(container, p.anchor, px2(p.offset), size), p.opacity, p.visible);
        }
        if let Some(im) = images.get(e) {
            return (place(container, im.anchor, px2(im.offset), img_sizes[&e]), im.opacity, im.visible);
        }
        if let Some(t) = texts.get(e) {
            let size = blocks.get(&e).map(|b| b.size).unwrap_or([0.0, 0.0]);
            return (place(container, t.anchor, px2(t.offset), size), t.opacity, t.visible);
        }
        (container, 1.0, true)
    };
    // Rectangles, resolved parent first (memoized; parent chains are short). A scrolling parent
    // shifts its children by its offset and clips them to itself.
    let mut placed: FxHashMap<EntityId, Placed> = FxHashMap::default();
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        e: EntityId,
        depth: u32,
        parent_of: &dyn Fn(EntityId) -> Option<EntityId>,
        own: &dyn Fn(EntityId, [f32; 4]) -> ([f32; 4], f32, bool),
        scroll: &dyn Fn(EntityId) -> Option<[f32; 2]>,
        pinned_of: &dyn Fn(EntityId) -> Option<Option<[f32; 4]>>,
        kept_of: &dyn Fn(EntityId) -> Option<f32>,
        placed: &mut FxHashMap<EntityId, Placed>,
        screen: [f32; 4],
    ) -> Placed {
        if let Some(p) = placed.get(&e) {
            return *p;
        }
        let parent = if depth < 32 { parent_of(e) } else { None };
        let (container, opacity, visible, clip) = match parent {
            Some(p) => {
                let c = resolve(p, depth + 1, parent_of, own, scroll, pinned_of, kept_of, placed, screen);
                match scroll(p) {
                    Some([sx, sy]) => {
                        let clip = match c.clip {
                            Some(outer) => intersect(outer, c.rect).unwrap_or([c.rect[0], c.rect[1], 0.0, 0.0]),
                            None => c.rect,
                        };
                        ([c.rect[0] - sx, c.rect[1] - sy, c.rect[2], c.rect[3]], c.opacity, c.visible, Some(clip))
                    }
                    None => (c.rect, c.opacity, c.visible, c.clip),
                }
            }
            None => match pinned_of(e) {
                Some(Some(at)) => (at, 1.0, true, None),
                Some(None) => (screen, 1.0, false, None),
                None => (screen, 1.0, true, None),
            },
        };
        let (mut rect, o, v) = own(e, container);
        if parent.is_none()
            && let Some(m) = kept_of(e)
        {
            // Slide back inside the screen, keeping the margin (centred if it can't fit).
            for k in 0..2 {
                let (lo, hi) = (screen[k] + m, screen[k] + screen[k + 2] - m);
                if rect[k + 2] > hi - lo {
                    rect[k] = (lo + hi - rect[k + 2]) / 2.0;
                } else {
                    rect[k] = rect[k].clamp(lo, hi - rect[k + 2]);
                }
            }
        }
        let me = Placed { rect, opacity: o * opacity, visible: v && visible, clip };
        placed.insert(e, me);
        me
    }
    let scroll_px = |e: EntityId| {
        scrolls.get(e).filter(|_| panels.contains(e)).map(|s| {
            [if s.horizontal { s.offset[0] * unit } else { 0.0 }, if s.vertical { s.offset[1] * unit } else { 0.0 }]
        })
    };
    let pinned_of = |e: EntityId| pinned.get(&e).copied();
    let kept_of = |e: EntityId| kept.get(&e).copied();
    for &e in &ids {
        resolve(e, 0, &ui_parent, &own, &scroll_px, &pinned_of, &kept_of, &mut placed, screen);
    }

    // Draw order: roots by (z, id), then each element's children by (z, id), depth first.
    let z_of = |e: EntityId| {
        panels
            .get(e)
            .map(|p| p.z)
            .or_else(|| images.get(e).map(|i| i.z))
            .or_else(|| texts.get(e).map(|t| t.z))
            .unwrap_or(0)
    };
    let mut children: FxHashMap<EntityId, Vec<EntityId>> = FxHashMap::default();
    let mut roots = Vec::new();
    for &e in &ids {
        match ui_parent(e) {
            Some(p) => children.entry(p).or_default().push(e),
            None => roots.push(e),
        }
    }
    roots.sort_by_key(|&e| (z_of(e), e));
    for list in children.values_mut() {
        list.sort_by_key(|&e| (z_of(e), e));
    }
    let mut order = Vec::with_capacity(ids.len());
    let mut stack: Vec<EntityId> = roots.into_iter().rev().collect();
    let mut seen = rustc_hash::FxHashSet::default();
    while let Some(e) = stack.pop() {
        if !seen.insert(e) {
            continue; // a parent cycle
        }
        order.push(e);
        if let Some(c) = children.get(&e) {
            stack.extend(c.iter().rev());
        }
    }
    // Members of a parent cycle have no root; draw them last, in id order.
    for &e in &ids {
        if !seen.contains(&e) {
            order.push(e);
        }
    }

    for e in order {
        let p = placed[&e];
        let has_panel = panels.contains(e);
        let has_image = images.contains(e);
        let has_box = has_panel || has_image;
        let image_rect = images
            .get(e)
            .filter(|im| !im.texture.is_empty())
            .map(|im| if has_panel { place(p.rect, im.anchor, [0.0; 2], img_sizes[&e]) } else { p.rect });
        let text = blocks.remove(&e);
        let text_rect = text.as_ref().zip(texts.get(e)).map(|(b, t)| {
            if has_box { place(p.rect, t.anchor, [t.offset[0] * unit, t.offset[1] * unit], b.size) } else { p.rect }
        });
        out.index.insert(e, out.elements.len());
        out.elements.push(Element {
            entity: e,
            parent: ui_parent(e),
            rect: p.rect,
            text_rect,
            image_rect,
            text,
            has_panel,
            has_image,
            opacity: p.opacity,
            visible: p.visible,
            z: z_of(e),
            clip: p.clip,
            scroll_content: None,
        });
    }

    // Scroll extents: every descendant's box, measured from the viewport's top-left with the
    // offset added back, so the extent doesn't change as the content scrolls.
    for (e, s) in scrolls.iter() {
        let Some(&vi) = out.index.get(&e) else { continue };
        if !panels.contains(e) {
            continue;
        }
        let view = out.elements[vi].rect;
        let shift = [if s.horizontal { s.offset[0] } else { 0.0 }, if s.vertical { s.offset[1] } else { 0.0 }];
        let mut ext = [0.0f32, 0.0f32];
        for el in &out.elements {
            if el.entity == e || !el.visible || out.up(el.entity, |a| a == e).is_none() {
                continue;
            }
            ext[0] = ext[0].max((el.rect[0] + el.rect[2] - view[0]) / unit + shift[0]);
            ext[1] = ext[1].max((el.rect[1] + el.rect[3] - view[1]) / unit + shift[1]);
        }
        out.elements[vi].scroll_content = Some(ext);
    }
    out
}

/// Thresholds for [`check`].
#[derive(Clone, Debug)]
pub struct CheckOptions {
    /// Text whose em size is under this many pixels is too small to read (default 9).
    pub min_glyph_px: f32,
}

impl Default for CheckOptions {
    fn default() -> Self {
        CheckOptions { min_glyph_px: 9.0 }
    }
}

/// One layout problem, stated so an agent can act on it without looking at a picture.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Issue {
    /// `off_screen`, `clipped_by_screen`, `overflows_parent`, `overflows_width`, `small_glyphs`,
    /// `missing_glyph`, `text_overlap`, `panel_overlap`, `focus_ring_clipped` or
    /// `clipped_by_viewport`.
    pub kind: &'static str,
    pub entity: EntityId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The other element, for overlaps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub other: Option<EntityId>,
    /// What was measured, in pixels, e.g. "text 412 px wide in a 300 px card".
    pub detail: String,
}

/// The geometric layout checks: everything a person would otherwise find by eye that the layout
/// already knows. Content inside scroll viewports is exempt from screen clipping (scrolling is
/// how it gets on screen), but not from overflowing its own card.
pub fn check(world: &World, layout: &Layout, opts: &CheckOptions) -> Vec<Issue> {
    let texts = world.view::<UiText>();
    let panels = world.view::<UiPanel>();
    let buttons = world.view::<UiButton>();
    let screen = [0.0, 0.0, layout.width, layout.height];
    let name = |e: EntityId| world.name(e).map(String::from);
    let mut out = Vec::new();
    let mut issue = |kind, e: EntityId, other: Option<EntityId>, detail: String| {
        out.push(Issue { kind, entity: e, name: name(e), other, detail })
    };
    let r = |v: f32| v.round() as i64;
    // Which box holds an element's text: its own panel/image, else its nearest UI ancestor panel.
    let scrolls = world.view::<UiScroll>();
    let card = |el: &Element| -> Option<(EntityId, [f32; 4])> {
        if el.has_panel || el.has_image {
            return Some((el.entity, el.rect));
        }
        let p = layout.up(el.parent?, |a| panels.contains(a))?;
        // A scrolling viewport's content runs past it by design (it's clipped and scrolled).
        if scrolls.contains(p) {
            return None;
        }
        Some((p, layout.get(p)?.rect))
    };
    let inside = |a: [f32; 4], b: [f32; 4]| {
        a[0] >= b[0] - 0.5 && a[1] >= b[1] - 0.5 && a[0] + a[2] <= b[0] + b[2] + 0.5 && a[1] + a[3] <= b[1] + b[3] + 0.5
    };
    // Tags a game sets on purpose: `decor` (moving background art that may drift past the
    // edges) skips every check for it and what's under it; `overlap_ok` (the parts of a
    // lockup set tight on purpose, like a wordmark) skips only the overlap checks.
    let tags = world.view::<velay_core::Tags>();
    let tagged = |e: EntityId, tag: &str| {
        layout.up(e, |a| tags.get(a).is_some_and(|t| t.0.iter().any(|x| x == tag))).is_some()
            || tags.get(e).is_some_and(|t| t.0.iter().any(|x| x == tag))
    };
    let mut drawn_text: Vec<(EntityId, [f32; 4])> = Vec::new();
    for el in &layout.elements {
        // Hidden, transparent or scrolled wholly out of its viewport: nothing to look at.
        if !el.drawn() || tagged(el.entity, "decor") {
            continue;
        }
        let e = el.entity;
        let scrolled = el.clip.is_some();
        let shown = el.text_rect.unwrap_or(el.rect);
        if !scrolled && intersect(shown, screen).is_none() && shown[2] > 0.0 && shown[3] > 0.0 {
            issue(
                "off_screen",
                e,
                None,
                format!(
                    "at [{}, {}] size {}x{} on a {}x{} screen",
                    r(shown[0]),
                    r(shown[1]),
                    r(shown[2]),
                    r(shown[3]),
                    r(layout.width),
                    r(layout.height)
                ),
            );
            continue;
        }
        // In a viewport that scrolls only one way, running past it the other way is a cut, not
        // something scrolling reaches (a headline past the edge of an upright page).
        if scrolled
            && el.text.is_some()
            && let Some(v) = layout.up(e, |a| scrolls.contains(a)).filter(|&v| v != e)
            && let (Some(view), Some(s)) = (layout.get(v), scrolls.get(v))
        {
            let vr = view.rect;
            let past_x = !s.horizontal && (shown[0] < vr[0] - 0.5 || shown[0] + shown[2] > vr[0] + vr[2] + 0.5);
            let past_y = !s.vertical && (shown[1] < vr[1] - 0.5 || shown[1] + shown[3] > vr[1] + vr[3] + 0.5);
            if past_x || past_y {
                issue(
                    "clipped_by_viewport",
                    e,
                    Some(v),
                    format!(
                        "[{}, {}, {}, {}] runs past its viewport [{}, {}, {}, {}], which doesn't scroll that way",
                        r(shown[0]),
                        r(shown[1]),
                        r(shown[2]),
                        r(shown[3]),
                        r(vr[0]),
                        r(vr[1]),
                        r(vr[2]),
                        r(vr[3])
                    ),
                );
            }
        }
        if !scrolled && !inside(shown, screen) {
            issue(
                "clipped_by_screen",
                e,
                None,
                format!(
                    "[{}, {}, {}, {}] runs past the {}x{} screen",
                    r(shown[0]),
                    r(shown[1]),
                    r(shown[2]),
                    r(shown[3]),
                    r(layout.width),
                    r(layout.height)
                ),
            );
        }
        if let (Some(block), Some(tr), Some(t)) = (&el.text, el.text_rect, texts.get(e)) {
            if !t.visible {
                continue;
            }
            if block.px < opts.min_glyph_px {
                issue("small_glyphs", e, None, format!("{:.1} px glyphs (minimum {})", block.px, opts.min_glyph_px));
            }
            // Glyph 0 is the font's "missing" box: a character the font doesn't have.
            if !block.missing.is_empty() {
                let missing = &block.missing;
                issue("missing_glyph", e, None, format!("the font has no glyph for {missing:?}; it draws as a box"));
            }
            if block.max_width > 0.0 {
                let widest = block.lines.iter().map(|l| l.width).fold(0.0, f32::max);
                if widest > block.max_width + 0.5 {
                    issue(
                        "overflows_width",
                        e,
                        None,
                        format!(
                            "a line {} px wide in a {} px wrap width (a word too long to break)",
                            r(widest),
                            r(block.max_width)
                        ),
                    );
                }
            }
            if let Some((c, cr)) = card(el)
                && !inside(tr, cr)
            {
                issue(
                    "overflows_parent",
                    e,
                    Some(c).filter(|c| *c != e),
                    format!(
                        "text [{}, {}, {}x{}] in a [{}, {}, {}x{}] box",
                        r(tr[0]),
                        r(tr[1]),
                        r(tr[2]),
                        r(tr[3]),
                        r(cr[0]),
                        r(cr[1]),
                        r(cr[2]),
                        r(cr[3])
                    ),
                );
            }
            let visible = match el.clip {
                Some(c) => intersect(tr, c),
                None => Some(tr),
            };
            if let Some(v) = visible
                && !tagged(e, "overlap_ok")
            {
                drawn_text.push((e, v));
            }
        }
        if let Some(b) = buttons.get(e)
            && b.enabled
            && b.focusable
        {
            // Would the ring show whole when this button has focus? (A clipped focus ring is
            // one of the bugs people found by eye.)
            let g = b.focus_width * layout.unit;
            let ring = [el.rect[0] - g, el.rect[1] - g, el.rect[2] + 2.0 * g, el.rect[3] + 2.0 * g];
            let bound = match el.clip {
                Some(c) => {
                    // In a viewport the button scrolls into view, so only the sideways fit counts.
                    [c[0], ring[1], c[2], ring[3]]
                }
                None => screen,
            };
            if g > 0.0 && b.focus_color[3] > 0.0 && !inside(ring, bound) {
                issue(
                    "focus_ring_clipped",
                    e,
                    None,
                    format!(
                        "ring [{}, {}, {}x{}] doesn't fit in [{}, {}, {}x{}]",
                        r(ring[0]),
                        r(ring[1]),
                        r(ring[2]),
                        r(ring[3]),
                        r(bound[0]),
                        r(bound[1]),
                        r(bound[2]),
                        r(bound[3])
                    ),
                );
            }
        }
    }
    for (i, (a, ra)) in drawn_text.iter().enumerate() {
        for (b, rb) in &drawn_text[i + 1..] {
            if let Some(o) = intersect(*ra, *rb)
                && o[2] * o[3] > 1.0
                && layout.up(*a, |x| x == *b).is_none()
                && layout.up(*b, |x| x == *a).is_none()
            {
                issue("text_overlap", *a, Some(*b), format!("{}x{} px of text overlap", r(o[2]), r(o[3])));
            }
        }
    }
    // Opaque panels that share a parent (or are both on the screen itself) and a `z`, drawn
    // over each other: two cards side by side that ran into each other on a narrower screen.
    // Different `z`s are layers on purpose (a dialog over the table).
    let opaque: Vec<&Element> = layout
        .elements
        .iter()
        .filter(|el| {
            el.drawn()
                && el.has_panel
                && panels.get(el.entity).is_some_and(|p| p.color[3] * el.opacity >= 0.5)
                && !tagged(el.entity, "decor")
                && !tagged(el.entity, "overlap_ok")
        })
        .collect();
    for (i, a) in opaque.iter().enumerate() {
        for b in &opaque[i + 1..] {
            if a.parent != b.parent || a.z != b.z {
                continue;
            }
            if let Some(o) = intersect(a.rect, b.rect)
                && o[2] > 1.0
                && o[3] > 1.0
            {
                issue(
                    "panel_overlap",
                    a.entity,
                    Some(b.entity),
                    format!("{}x{} px of one panel over another", r(o[2]), r(o[3])),
                );
            }
        }
    }
    out
}

/// A built-in font by `UiText.font` name, parsed once.
fn builtin_font(name: &str) -> Option<&'static FontArc> {
    static PARSED: [std::sync::OnceLock<FontArc>; BUILTIN.len()] =
        [const { std::sync::OnceLock::new() }; BUILTIN.len()];
    let i = builtin_index(name)?;
    Some(PARSED[i].get_or_init(|| FontArc::try_from_slice(BUILTIN[i].1).expect("built-in font")))
}

/// One element of the accessibility tree a screen reader walks (VoiceOver on Apple).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AccessibleElement {
    pub entity: EntityId,
    /// What it says: a button's `label`, else its own text (or its action), or a text element's words.
    pub label: String,
    /// `button` or `text`.
    pub role: &'static str,
    /// Where it is on screen, in pixels `[x, y, w, h]`; activating it taps the centre.
    pub frame: [f32; 4],
    /// False for a button that can't be pressed now: it is read out as dimmed, so a listener knows
    /// it is there.
    pub enabled: bool,
    /// The chosen one of its kind (`UiButton::selected`).
    pub selected: bool,
    /// What else it can do (`UiButton::choices`).
    pub choices: Vec<velay_core::UiChoice>,
}

/// The screen's accessibility tree, in reading order (top to bottom, then left to right): every
/// drawn button (by its `label`, else the text inside it) and every text that isn't part of one.
pub fn accessibility(world: &World, layout: &Layout) -> Vec<AccessibleElement> {
    let buttons = world.view::<UiButton>();
    let texts = world.view::<UiText>();
    let shown = |el: &Element| el.drawn() && el.clip.is_none_or(|c| intersect(c, el.rect).is_some());
    let mut out = Vec::new();
    for el in layout.elements.iter().filter(|el| shown(el)) {
        let e = el.entity;
        if let Some(b) = buttons.get(e) {
            // The button's words: its label, its own text, else the first text inside it, else its
            // action.
            let inner = layout
                .elements
                .iter()
                .filter(|c| c.entity != e && layout.up(c.entity, |a| a == e).is_some())
                .find_map(|c| texts.get(c.entity).filter(|t| !t.text.is_empty()).map(|t| t.text.clone()));
            let words = Some(b.label.clone())
                .filter(|l| !l.is_empty())
                .or_else(|| texts.get(e).filter(|t| !t.text.is_empty()).map(|t| t.text.clone()))
                .or(inner);
            // One that can't be pressed is told only in words: its action is a name for the code.
            if !b.enabled && words.is_none() {
                continue;
            }
            // The part that is on screen: a tap at the middle of a row cut off by its page's edge
            // could land past the page, on something else.
            let frame = el.clip.and_then(|c| intersect(c, el.rect)).unwrap_or(el.rect);
            let label = words.unwrap_or_else(|| b.action.clone());
            out.push(AccessibleElement {
                entity: e,
                label,
                role: "button",
                frame,
                enabled: b.enabled,
                selected: b.selected,
                choices: b.choices.clone(),
            });
        } else if let Some(t) = texts.get(e)
            && !t.text.is_empty()
            && layout.up(e, |a| a != e && buttons.contains(a)).is_none()
        {
            out.push(AccessibleElement {
                entity: e,
                label: t.text.replace('\n', " "),
                role: "text",
                frame: el.text_rect.unwrap_or(el.rect),
                enabled: true,
                selected: false,
                choices: Vec::new(),
            });
        }
    }
    out.sort_by(|a, b| {
        let row = |r: [f32; 4]| (r[1] / 8.0).floor() as i64;
        (row(a.frame), a.frame[0] as i64, a.entity).cmp(&(row(b.frame), b.frame[0] as i64, b.entity))
    });
    out
}

/// Where a screen reader's request to scroll by a page leads: the viewport it moves and that
/// viewport's new `UiScroll::offset`. `toward` is `[1, 0]` for content further right, `[0, 1]` for
/// content further down, and the opposites. The topmost drawn viewport that can still move that
/// way answers; `None` when none can. A little of the page before stays in view.
pub fn page_scroll(world: &World, layout: &Layout, toward: [f32; 2]) -> Option<(EntityId, [f32; 2])> {
    let scrolls = world.view::<velay_core::UiScroll>();
    layout.elements.iter().rev().filter(|el| el.drawn()).find_map(|el| {
        let s = scrolls.get(el.entity)?;
        let limit = scroll_limit(el, layout.unit);
        // From where the page is drawn: an offset set past the end shows as the end.
        let from = [s.offset[0].clamp(0.0, limit[0]), s.offset[1].clamp(0.0, limit[1])];
        let mut to = from;
        for (axis, on) in [(0, s.horizontal), (1, s.vertical)] {
            if on {
                let page = el.rect[2 + axis] / layout.unit * 0.85;
                to[axis] = (from[axis] + toward[axis] * page).clamp(0.0, limit[axis]);
            }
        }
        let moved = (to[0] - from[0]).abs().max((to[1] - from[1]).abs());
        (moved > 0.5).then_some((el.entity, to))
    })
}

/// The furthest a scroll viewport's offset can go on each axis, in UI units.
pub fn scroll_limit(el: &Element, unit: f32) -> [f32; 2] {
    let c = el.scroll_content.unwrap_or([0.0, 0.0]);
    [(c[0] - el.rect[2] / unit).max(0.0), (c[1] - el.rect[3] / unit).max(0.0)]
}

/// The focus ring around a focused button, in pixels, if it should be drawn.
pub fn focus_ring(el: &Element, b: &UiButton, unit: f32) -> Option<[f32; 4]> {
    if !b.focused || b.focus_color[3] <= 0.0 || b.focus_width <= 0.0 {
        return None;
    }
    let g = b.focus_width * unit;
    Some([el.rect[0] - g, el.rect[1] - g, el.rect[2] + 2.0 * g, el.rect[3] + 2.0 * g])
}

fn image_box(im: &UiImage, (tw, th): (u32, u32), unit: f32) -> [f32; 2] {
    // A region is its own picture: its pixels decide the aspect and the natural size.
    let [u0, v0, u1, v1] = im.uv();
    let (tw, th) = ((tw as f32 * (u1 - u0)).round().max(1.0) as u32, (th as f32 * (v1 - v0)).round().max(1.0) as u32);
    let aspect = tw as f32 / th.max(1) as f32;
    let [sw, sh] = im.size;
    let (w, h) = match (sw > 0.0, sh > 0.0) {
        (true, true) => (sw, sh),
        (true, false) => (sw, sw / aspect),
        (false, true) => (sh * aspect, sh),
        (false, false) => (tw as f32, th as f32),
    };
    [w * unit, h * unit]
}

/// Word wrap for centred text (subtitles, cards): the narrowest width that needs no more lines
/// than greedy wrapping at `max_width`, so lines come out even instead of leaving one word alone.
pub fn layout_balanced(f: &FontArc, px: f32, text: &str, max_width: f32) -> Vec<Line> {
    let greedy = layout(f, px, text, max_width);
    if max_width <= 0.0 || greedy.len() < 2 {
        return greedy;
    }
    let (mut lo, mut hi) = (max_width * 0.3, max_width);
    let mut best = greedy;
    for _ in 0..10 {
        let mid = (lo + hi) * 0.5;
        let lines = layout(f, px, text, mid);
        if lines.len() <= best.len() {
            hi = mid;
            best = lines;
        } else {
            lo = mid;
        }
    }
    best
}

/// What a stack needs to measure its children.
struct Sizes<'a> {
    panels: &'a velay_core::storage::SparseSet<UiPanel>,
    images: &'a velay_core::storage::SparseSet<UiImage>,
    texts: &'a velay_core::storage::SparseSet<UiText>,
    blocks: &'a FxHashMap<EntityId, TextBlock>,
    img_sizes: &'a FxHashMap<EntityId, [f32; 2]>,
    unit: f32,
}

/// The height `e` takes in a stack (pixels), placing its own children if it stacks them:
/// a fitted stack's is its children's, anything else's its own size. `None` when it isn't drawn.
#[allow(clippy::too_many_arguments)]
fn stack_height(
    e: EntityId,
    s: &Sizes,
    stacks: &velay_core::storage::SparseSet<velay_core::UiStack>,
    kids: &FxHashMap<EntityId, Vec<EntityId>>,
    stacked: &mut FxHashMap<EntityId, f32>,
    fitted: &mut FxHashMap<EntityId, f32>,
    seen: &mut rustc_hash::FxHashSet<EntityId>,
    depth: u32,
) -> Option<(f32, f32)> {
    let (offset_y, own, visible) = if let Some(p) = s.panels.get(e) {
        (p.offset[1], p.size[1].max(0.0) * s.unit, p.visible)
    } else if let Some(im) = s.images.get(e) {
        (im.offset[1], s.img_sizes.get(&e).map(|z| z[1]).unwrap_or(0.0), im.visible)
    } else {
        let t = s.texts.get(e)?;
        (t.offset[1], s.blocks.get(&e).map(|b| b.size[1]).unwrap_or(0.0), t.visible)
    };
    let mut height = own;
    // Place this element's children once (a parent cycle or a very deep tree stops here).
    if let Some(stack) = stacks.get(e)
        && depth < 32
        && seen.insert(e)
    {
        let mut run: Option<f32> = None;
        for &c in kids.get(&e).map(Vec::as_slice).unwrap_or(&[]) {
            let Some((dy, h)) = stack_height(c, s, stacks, kids, stacked, fitted, seen, depth + 1) else { continue };
            let start = run.map_or(0.0, |r| r + stack.gap * s.unit);
            stacked.insert(c, start);
            run = Some(start + dy + h);
        }
        if stack.fit && s.panels.contains(e) {
            height = run.unwrap_or(0.0);
            fitted.insert(e, height);
        }
    } else if let Some(&h) = fitted.get(&e) {
        height = h;
    }
    visible.then_some((offset_y * s.unit, height))
}

/// Ends a line that was cut short with "…", dropping glyphs until it fits in `max_width`
/// (0 = no limit) with the ellipsis on.
fn ellipsize(f: &FontArc, px: f32, line: &mut Line, max_width: f32) {
    let sf = f.as_scaled(px_scale(f, px));
    let dots = f.glyph_id('…');
    let dots_w = sf.h_advance(dots);
    let end = |l: &Line| l.glyphs.last().map(|g| g.x + sf.h_advance(g.id)).unwrap_or(0.0);
    while max_width > 0.0 && !line.glyphs.is_empty() && end(line) + dots_w > max_width {
        line.glyphs.pop();
    }
    // No dangling space or punctuation before the ellipsis.
    while line.glyphs.last().is_some_and(|g| [' ', ',', '.', ';', ':'].iter().any(|&c| g.id == f.glyph_id(c))) {
        line.glyphs.pop();
    }
    let x = end(line);
    line.glyphs.push(plain_glyph(dots, x));
    line.width = x + dots_w;
}

/// A glyph of plain text: on the baseline, its font filled in by [`text_block`].
fn plain_glyph(id: GlyphId, x: f32) -> Glyph {
    Glyph { id, font: 0, x, y: 0.0, touches: false }
}

/// Greedy word wrap of plain text (Latin, Greek, Cyrillic): breaks at spaces once a line passes
/// `max_width` pixels (0 = never), and at every `\n`. Pen positions include kerning.
pub fn layout(f: &FontArc, px: f32, text: &str, max_width: f32) -> Vec<Line> {
    let sf = f.as_scaled(px_scale(f, px));
    let mut lines = Vec::new();
    for para in text.split('\n') {
        let mut line = Line { glyphs: Vec::new(), width: 0.0 };
        let mut pen = 0.0f32;
        let mut prev: Option<GlyphId> = None;
        let space = sf.h_advance(f.glyph_id(' '));
        for (wi, word) in para.split(' ').enumerate() {
            // Measure the word on its own.
            let mut glyphs = Vec::new();
            let mut wpen = 0.0f32;
            let mut wprev: Option<GlyphId> = None;
            for c in word.chars() {
                let id = f.glyph_id(c);
                if let Some(p) = wprev {
                    wpen += sf.kern(p, id);
                }
                glyphs.push((id, wpen));
                wpen += sf.h_advance(id);
                wprev = Some(id);
            }
            let lead = if wi == 0 { 0.0 } else { space };
            let kern = match (prev, glyphs.first()) {
                (Some(p), Some(&(g, _))) if lead == 0.0 => sf.kern(p, g),
                _ => 0.0,
            };
            if max_width > 0.0 && !line.glyphs.is_empty() && pen + lead + wpen > max_width {
                lines.push(std::mem::replace(&mut line, Line { glyphs: Vec::new(), width: 0.0 }));
                pen = 0.0;
            } else {
                pen += lead + kern;
            }
            for (id, x) in glyphs {
                line.glyphs.push(plain_glyph(id, pen + x));
            }
            pen += wpen;
            line.width = pen;
            prev = wprev.or(prev);
        }
        lines.push(line);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::{Op, ops::apply_batch};

    /// Tags a game sets on purpose: `decor` art may drift off the screen, `overlap_ok` text may
    /// be set tight; anything else is still checked.
    /// A stack puts each child below the last; a wrapped paragraph pushes the next one down,
    /// and a hidden child takes no room.
    #[test]
    fn a_stack_places_children_one_under_another() {
        let mut w = World::new();
        let page = w.spawn();
        w.insert(page, UiPanel { anchor: UiAnchor::TopLeft, size: [300.0, 600.0], ..Default::default() });
        w.insert(page, velay_core::UiStack { gap: 10.0, fit: false });
        let mut kids = Vec::new();
        for (i, text) in [
            "Heading",
            "A paragraph long enough that it wraps onto several lines in a narrow column.",
            "Hidden",
            "After",
        ]
        .iter()
        .enumerate()
        {
            let e = w.spawn();
            w.insert(e, velay_core::Parent { entity: page });
            w.insert(
                e,
                UiText {
                    text: (*text).into(),
                    font_size: 20.0,
                    max_width: 280.0,
                    align: UiAlign::Left,
                    anchor: UiAnchor::TopLeft,
                    visible: i != 2,
                    ..Default::default()
                },
            );
            kids.push(e);
        }
        let mut fonts = Fonts::new(None);
        let l = layout_world(&w, &mut fonts, 1280.0, 720.0, &mut |_| None);
        let r = |e| l.get(e).unwrap().rect;
        assert_eq!(r(kids[0])[1], 0.0);
        assert!((r(kids[1])[1] - (r(kids[0])[3] + 10.0)).abs() < 0.01, "below the heading, one gap down");
        assert!(r(kids[1])[3] > 50.0, "the paragraph wraps");
        assert!((r(kids[3])[1] - (r(kids[1])[1] + r(kids[1])[3] + 10.0)).abs() < 0.01, "the hidden one takes no room");
    }

    /// A fitted stack is as tall as its children, and fitted stacks nest: a plate holding a
    /// column of wrapped text and a button grows when the column is narrower.
    #[test]
    fn a_fitted_stack_is_as_tall_as_what_it_holds() {
        let plate_height = |width: f32| {
            let mut w = World::new();
            let plate = w.spawn();
            w.insert(plate, UiPanel { anchor: UiAnchor::TopLeft, size: [width, 999.0], ..Default::default() });
            w.insert(plate, velay_core::UiStack { gap: 0.0, fit: true });
            let col = w.spawn();
            w.insert(col, velay_core::Parent { entity: plate });
            w.insert(
                col,
                UiPanel {
                    anchor: UiAnchor::TopLeft,
                    offset: [20.0, 20.0],
                    size: [width - 40.0, 0.0],
                    ..Default::default()
                },
            );
            w.insert(col, velay_core::UiStack { gap: 8.0, fit: true });
            for _ in 0..3 {
                let t = w.spawn();
                w.insert(t, velay_core::Parent { entity: col });
                w.insert(
                    t,
                    UiText {
                        text: "Words enough to wrap onto more lines when the column is narrow.".into(),
                        font_size: 18.0,
                        max_width: width - 40.0,
                        align: UiAlign::Left,
                        anchor: UiAnchor::TopLeft,
                        ..Default::default()
                    },
                );
            }
            let button = w.spawn();
            w.insert(button, velay_core::Parent { entity: plate });
            w.insert(
                button,
                UiPanel { anchor: UiAnchor::Top, offset: [0.0, 16.0], size: [100.0, 40.0], ..Default::default() },
            );
            let mut fonts = Fonts::new(None);
            let l = layout_world(&w, &mut fonts, 1280.0, 720.0, &mut |_| None);
            let (p, c, b) = (l.get(plate).unwrap().rect, l.get(col).unwrap().rect, l.get(button).unwrap().rect);
            assert!((b[1] - (c[1] + c[3] + 16.0)).abs() < 0.01, "the button follows the column");
            assert!((p[3] - (20.0 + c[3] + 16.0 + 40.0)).abs() < 0.01, "the plate holds both: {p:?} {c:?}");
            p[3]
        };
        assert!(plate_height(300.0) > plate_height(700.0) + 30.0, "narrower wraps more, and the plate grows");
    }

    /// Centred text wraps into even lines unless `fill_lines` asks for a paragraph's wrap: the
    /// first line full, the last whatever is left. Text that isn't centred wraps that way already.
    #[test]
    fn centred_text_fills_its_lines_when_asked() {
        let mut fonts = Fonts::new(None);
        let text = "Drag anywhere to turn the cube and look at another of its faces";
        let centred = UiText { text: text.into(), font_size: 24.0, max_width: 420.0, ..Default::default() };
        let even = text_block(&mut fonts, &centred, 1.0);
        let filled = text_block(&mut fonts, &UiText { fill_lines: true, ..centred.clone() }, 1.0);
        let left = text_block(&mut fonts, &UiText { align: UiAlign::Left, ..centred.clone() }, 1.0);
        assert_eq!(even.lines.len(), 2);
        assert_eq!(filled.lines.len(), 2, "no more lines than even wrapping");
        assert!(filled.lines[0].width > even.lines[0].width + 40.0, "the first line takes all it can");
        assert!(filled.lines[0].width > filled.lines[1].width + 80.0, "and the last is what is left");
        assert!((even.lines[0].width - even.lines[1].width).abs() < 80.0, "unset, the lines stay even");
        let widths = |b: &TextBlock| b.lines.iter().map(|l| l.width).collect::<Vec<_>>();
        assert_eq!(widths(&filled), widths(&left), "the wrap of text that isn't centred");
        // Unset, it isn't written, and setting it changes nothing where there's nothing to wrap.
        assert!(serde_json::to_value(&centred).unwrap().get("fill_lines").is_none());
        let short = UiText { text: "Turn".into(), fill_lines: true, ..centred };
        assert_eq!(text_block(&mut fonts, &short, 1.0).lines.len(), 1);
    }

    /// `shrink` scales a headline down to its width instead of wrapping it; and a line past a
    /// viewport that scrolls only up and down is reported.
    #[test]
    fn a_headline_shrinks_to_fit_and_a_sideways_overflow_is_reported() {
        let mut fonts = Fonts::new(None);
        let t =
            UiText { text: "GAME OVER".into(), font_size: 80.0, max_width: 200.0, shrink: true, ..Default::default() };
        let b = text_block(&mut fonts, &t, 1.0);
        assert_eq!(b.lines.len(), 1, "one line");
        assert!(b.size[0] <= 200.5 && b.size[0] > 190.0, "as wide as it may be: {}", b.size[0]);
        let mut w = World::new();
        let page = w.spawn();
        w.insert(page, UiPanel { anchor: UiAnchor::TopLeft, size: [300.0, 400.0], ..Default::default() });
        w.insert(page, UiScroll::default());
        let wide = w.spawn();
        w.insert(wide, velay_core::Parent { entity: page });
        w.insert(
            wide,
            UiText {
                text: "A headline far too wide for its page".into(),
                font_size: 60.0,
                anchor: UiAnchor::TopLeft,
                ..Default::default()
            },
        );
        let _ = w.set_name(wide, Some("wide".into()));
        let l = layout_world(&w, &mut fonts, 1280.0, 720.0, &mut |_| None);
        let issues = check(&w, &l, &CheckOptions::default());
        assert!(
            issues.iter().any(|i| i.kind == "clipped_by_viewport" && i.name.as_deref() == Some("wide")),
            "{issues:#?}"
        );
    }

    /// `max_lines` cuts a long text to its lines, the last ending in an ellipsis that fits.
    #[test]
    fn max_lines_ends_the_last_line_with_an_ellipsis() {
        let mut fonts = Fonts::new(None);
        let t = UiText {
            text: "The lanterns were lit one by one along the harbour wall, and the boats came home.".into(),
            font_size: 20.0,
            max_width: 200.0,
            align: UiAlign::Left,
            ..Default::default()
        };
        let full = text_block(&mut fonts, &t, 1.0);
        assert!(full.lines.len() > 1);
        let one = text_block(&mut fonts, &UiText { max_lines: 1, ..t.clone() }, 1.0);
        assert_eq!(one.lines.len(), 1);
        assert!(one.size[0] <= 200.5, "fits: {}", one.size[0]);
        let f = fonts.get(one.font);
        assert_eq!(one.lines[0].glyphs.last().map(|g| g.id), Some(f.glyph_id('…')));
        // One word too long for the width is cut too.
        let word = text_block(
            &mut fonts,
            &UiText { text: "Supercalifragilisticexpialidocious".into(), max_width: 120.0, max_lines: 1, ..t },
            1.0,
        );
        assert!(word.size[0] <= 120.5, "fits: {}", word.size[0]);
    }

    #[test]
    fn decor_and_overlap_ok_are_exempt_from_the_checks() {
        let mut w = World::new();
        let ghost = w.spawn();
        w.insert(
            ghost,
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [-80.0, 10.0],
                size: [60.0, 60.0],
                color: [1.0; 4],
                ..Default::default()
            },
        );
        let stray = w.spawn();
        w.insert(
            stray,
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [-80.0, 200.0],
                size: [60.0, 60.0],
                color: [1.0; 4],
                ..Default::default()
            },
        );
        let a = w.spawn();
        w.insert(
            a,
            UiText {
                text: "Poker".into(),
                anchor: UiAnchor::TopLeft,
                offset: [100.0, 300.0],
                font_size: 40.0,
                ..Default::default()
            },
        );
        let b = w.spawn();
        w.insert(
            b,
            UiText {
                text: "Ranked".into(),
                anchor: UiAnchor::TopLeft,
                offset: [100.0, 320.0],
                font_size: 40.0,
                ..Default::default()
            },
        );
        let kinds = |w: &World| {
            let l = layout_world(w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
            check(w, &l, &CheckOptions::default()).into_iter().map(|i| (i.kind, i.entity)).collect::<Vec<_>>()
        };
        let before = kinds(&w);
        assert!(before.contains(&("off_screen", ghost)) && before.contains(&("off_screen", stray)));
        assert!(before.iter().any(|(k, _)| *k == "text_overlap"));
        w.insert(ghost, velay_core::Tags(vec!["decor".into()]));
        w.insert(a, velay_core::Tags(vec!["overlap_ok".into()]));
        let after = kinds(&w);
        assert!(!after.iter().any(|(_, e)| *e == ghost), "decor isn't checked");
        assert!(after.contains(&("off_screen", stray)), "untagged things still are");
        assert!(!after.iter().any(|(k, _)| *k == "text_overlap"), "a tight lockup isn't an overlap");
    }

    #[test]
    fn pinned_panels_follow_their_point_through_the_camera() {
        let mut w = World::new();
        let cam = w.spawn();
        w.insert(cam, velay_core::Camera::default());
        w.insert(cam, velay_core::Transform::default());
        let chip = w.spawn();
        w.insert(chip, velay_core::Transform { translation: glam::Vec3::new(0.0, 0.0, -5.0), ..Default::default() });
        let plate = w.spawn();
        w.insert(plate, UiPanel { anchor: UiAnchor::Center, size: [100.0, 40.0], ..Default::default() });
        w.insert(plate, UiPin { entity: Some(chip), ..Default::default() });
        let label = w.spawn();
        w.insert(label, UiText { text: "9,700".into(), ..Default::default() });
        w.insert(label, Parent { entity: plate });
        let behind = w.spawn();
        w.insert(behind, UiPanel { size: [10.0, 10.0], ..Default::default() });
        w.insert(behind, UiPin { point: [0.0, 0.0, 5.0], ..Default::default() });

        let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        let r = l.get(plate).unwrap().rect;
        assert!((r[0] + r[2] / 2.0 - 640.0).abs() < 0.5 && (r[1] + r[3] / 2.0 - 360.0).abs() < 0.5, "centred: {r:?}");
        assert_eq!(r[2], 100.0, "UI units at 720 px tall are pixels");
        let t = l.get(label).unwrap().rect;
        assert!(t[0] >= r[0] && t[0] + t[2] <= r[0] + r[2], "children lay out inside the pinned box");
        assert!(!l.get(behind).unwrap().visible, "behind the camera: hidden");

        // Up and to the right of the line of sight: up and right on screen.
        w.insert(plate, UiPin { entity: Some(chip), point: [1.0, 1.0, 0.0], ..Default::default() });
        let r = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None).get(plate).unwrap().rect;
        assert!(r[0] + r[2] / 2.0 > 700.0 && r[1] + r[3] / 2.0 < 300.0, "{r:?}");
        // Far off to the side: with keep_on_screen it slides back in, 10 units from the edge.
        w.insert(plate, UiPin { entity: Some(chip), point: [40.0, 0.0, 0.0], keep_on_screen: 10.0 });
        let r = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None).get(plate).unwrap().rect;
        assert!((r[0] + r[2] - 1270.0).abs() < 0.5 && r[1] > 0.0, "kept on screen: {r:?}");
        let p = project_point(&w, glam::Vec3::new(0.0, 0.0, -5.0), 1280.0, 720.0).unwrap();
        assert!((p[0] - 640.0).abs() < 0.01 && (p[1] - 360.0).abs() < 0.01);
    }

    #[test]
    fn wraps_words_at_max_width() {
        let f = FontArc::try_from_slice(SANS).unwrap();
        let one = layout(&f, 20.0, "And the man gave names to all cattle", 0.0);
        assert_eq!(one.len(), 1);
        let wrapped = layout(&f, 20.0, "And the man gave names to all cattle", 120.0);
        assert!(wrapped.len() >= 3, "{} lines", wrapped.len());
        assert!(wrapped.iter().all(|l| l.width <= 120.0 + 1e-3 || l.glyphs.len() <= 7));
        assert_eq!(layout(&f, 20.0, "a\nb", 0.0).len(), 2);
        // Balanced: same line count, no lonely last word.
        let text = "The one that follows comes close and looks at him. It speaks, as they all do.";
        let greedy = layout(&f, 20.0, text, 600.0);
        let even = layout_balanced(&f, 20.0, text, 600.0);
        assert_eq!(greedy.len(), even.len());
        let spread = |ls: &[Line]| {
            ls.iter().map(|l| l.width).fold(0.0, f32::max) - ls.iter().map(|l| l.width).fold(f32::MAX, f32::min)
        };
        assert!(spread(&even) < spread(&greedy) * 0.5, "{} vs {}", spread(&even), spread(&greedy));
    }

    #[test]
    fn anchors_place_boxes() {
        let screen = [0.0, 0.0, 1280.0, 720.0];
        assert_eq!(place(screen, UiAnchor::BottomRight, [0.0, 0.0], [100.0, 50.0]), [1180.0, 670.0, 100.0, 50.0]);
        assert_eq!(place(screen, UiAnchor::Center, [10.0, -10.0], [100.0, 50.0]), [600.0, 325.0, 100.0, 50.0]);
    }

    fn world(ops: serde_json::Value) -> World {
        let mut w = World::new();
        let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
        apply_batch(&mut w, &ops).unwrap();
        w
    }

    #[test]
    fn scrolled_content_is_not_an_overflow() {
        let mut w = World::new();
        let sheet = w.spawn();
        w.insert(sheet, UiPanel { size: [300.0, 100.0], color: [0.2, 0.2, 0.2, 1.0], ..Default::default() });
        w.insert(sheet, UiScroll::default());
        for i in 0..10 {
            let row = w.spawn();
            w.insert(
                row,
                UiText {
                    text: format!("row {i}"),
                    anchor: UiAnchor::TopLeft,
                    offset: [10.0, 10.0 + i as f32 * 40.0],
                    ..Default::default()
                },
            );
            w.insert(row, Parent { entity: sheet });
        }
        let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        let issues = check(&w, &l, &CheckOptions::default());
        assert!(issues.is_empty(), "{issues:?}");
    }

    #[test]
    fn checks_catch_the_bugs_people_found_by_eye() {
        let w = world(serde_json::json!([
            // A card whose label is wrapped at a width wider than the card itself.
            {"op": "spawn", "name": "card", "components": {"UiPanel": {"anchor": "top_left", "offset": [20, 20], "size": [200, 80]}}},
            {"op": "spawn", "name": "label", "components": {"UiText": {"text": "Restore purchases and unlock everything", "font_size": 24,
                "max_width": 600, "anchor": "top_left"}, "Parent": {"entity": "card"}}},
            // Tiny prompt glyphs.
            {"op": "spawn", "name": "prompt", "components": {"UiText": {"text": "press A", "font_size": 6, "anchor": "bottom", "offset": [0, -20]}}},
            // A button flush with the screen edge: its focus ring is cut off.
            {"op": "spawn", "name": "back", "components": {"UiPanel": {"anchor": "top_right", "size": [100, 40]}, "UiButton": {}}},
            // Two labels on top of each other, and one off the screen.
            {"op": "spawn", "name": "a", "components": {"UiText": {"text": "Score", "anchor": "center"}}},
            {"op": "spawn", "name": "b", "components": {"UiText": {"text": "Level", "anchor": "center", "offset": [10, 5]}}},
            {"op": "spawn", "name": "gone", "components": {"UiText": {"text": "hi", "anchor": "center", "offset": [2000, 0]}}},
            // A character the font doesn't have.
            {"op": "spawn", "name": "erase", "components": {"UiText": {"text": "⌫", "anchor": "top_right", "offset": [-60, 300]}}},
            // A word too long for its wrap width.
            {"op": "spawn", "name": "long", "components": {"UiText": {"text": "Supercalifragilistic", "max_width": 50, "anchor": "top", "offset": [0, 300]}}}
        ]));
        let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        let issues = check(&w, &l, &CheckOptions::default());
        let has = |kind: &str, who: &str| issues.iter().any(|i| i.kind == kind && i.name.as_deref() == Some(who));
        assert!(has("overflows_parent", "label"), "{issues:#?}");
        assert!(has("small_glyphs", "prompt"));
        assert!(has("focus_ring_clipped", "back"));
        assert!(has("text_overlap", "a"));
        assert!(has("off_screen", "gone"));
        assert!(has("overflows_width", "long"));
        assert!(has("missing_glyph", "erase"), "{issues:#?}");
        // Two cards that ran into each other.
        let cards = world(serde_json::json!([
            {"op": "spawn", "name": "left", "components": {"UiPanel": {"anchor": "top_left", "offset": [40, 100], "size": [600, 300], "color": [0.2, 0.2, 0.2, 1]}}},
            {"op": "spawn", "name": "right", "components": {"UiPanel": {"anchor": "top_right", "offset": [-40, 100], "size": [500, 300], "color": [0.2, 0.2, 0.2, 1]}}}
        ]));
        let narrow = layout_world(&cards, &mut Fonts::default(), 960.0, 720.0, &mut |_| None);
        let found = check(&cards, &narrow, &CheckOptions::default());
        assert!(found.iter().any(|i| i.kind == "panel_overlap"), "{found:#?}");
        let wide = layout_world(&cards, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        assert!(check(&cards, &wide, &CheckOptions::default()).is_empty(), "side by side when there's room");
        // Fixing each one clears it.
        let fixed = world(serde_json::json!([
            {"op": "spawn", "name": "card", "components": {"UiPanel": {"anchor": "top_left", "offset": [20, 20], "size": [200, 80]}}},
            {"op": "spawn", "name": "label", "components": {"UiText": {"text": "Restore purchases", "font_size": 24,
                "max_width": 190, "anchor": "top_left"}, "Parent": {"entity": "card"}}},
            {"op": "spawn", "name": "prompt", "components": {"UiText": {"text": "press A", "font_size": 14, "anchor": "bottom", "offset": [0, -20]}}},
            {"op": "spawn", "name": "back", "components": {"UiPanel": {"anchor": "top_right", "offset": [-10, 10], "size": [100, 40]}, "UiButton": {}}},
            {"op": "spawn", "name": "a", "components": {"UiText": {"text": "Score", "anchor": "center"}}},
            {"op": "spawn", "name": "b", "components": {"UiText": {"text": "Level", "anchor": "center", "offset": [0, 60]}}}
        ]));
        let l = layout_world(&fixed, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        assert_eq!(check(&fixed, &l, &CheckOptions::default()), vec![]);
    }

    #[test]
    fn dynamic_type_scales_text_and_the_checks_see_it() {
        let ops = |scale: f32| {
            serde_json::json!([
                {"op": "spawn", "name": "settings", "components": {"UiSettings": {"text_scale": scale}}},
                {"op": "spawn", "name": "card", "components": {"UiPanel": {"anchor": "top_left", "offset": [20, 20], "size": [300, 60]}}},
                {"op": "spawn", "name": "label", "components": {"UiText": {"text": "Restore", "font_size": 24, "anchor": "left", "offset": [10, 0]}, "Parent": {"entity": "card"}}},
                {"op": "spawn", "name": "play", "components": {"UiPanel": {"anchor": "center", "size": [200, 60]}, "UiButton": {"action": "play"}, "UiText": {"text": "Play"}}}
            ])
        };
        let w = world(ops(1.0));
        let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        assert!(check(&w, &l, &CheckOptions::default()).is_empty());
        let id = |w: &World, n: &str| w.resolve(&velay_core::EntityRef::Name(n.into())).unwrap();
        let px1 = l.get(id(&w, "label")).unwrap().text.as_ref().unwrap().px;
        // At the largest accessibility size the label outgrows its card, and the checks say so.
        let w3 = world(ops(3.1));
        let l3 = layout_world(&w3, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        assert!((l3.get(id(&w3, "label")).unwrap().text.as_ref().unwrap().px - px1 * 3.1).abs() < 0.01);
        let issues = check(&w3, &l3, &CheckOptions::default());
        assert!(
            issues.iter().any(|i| i.kind == "overflows_parent" && i.name.as_deref() == Some("label")),
            "{issues:#?}"
        );
        // VoiceOver reads the label, then the button by its own words, top to bottom.
        let tree = accessibility(&w, &l);
        assert_eq!(
            tree.iter().map(|a| (a.role, a.label.as_str())).collect::<Vec<_>>(),
            [("text", "Restore"), ("button", "Play")]
        );
    }

    #[test]
    fn a_page_keeps_clear_of_what_the_device_has_in_the_way() {
        let mut w = World::new();
        let page = w.spawn();
        w.insert(page, UiPanel { size: [0.0, 0.0], safe_area: true, ..Default::default() });
        let put = |w: &mut World, anchor, offset, size| {
            let e = w.spawn();
            w.insert(e, UiPanel { anchor, offset, size, ..Default::default() });
            w.insert(e, Parent { entity: page });
            e
        };
        let bar = put(&mut w, UiAnchor::TopLeft, [10.0, 5.0], [0.0, 40.0]);
        let corner = put(&mut w, UiAnchor::BottomRight, [0.0, 0.0], [50.0, 50.0]);
        let mut input = velay_core::Input { screen: [1440.0, 720.0], ..Default::default() };
        input.host.safe_area = [0, 60, 20, 100];
        let rects = |w: &World, k: f32| {
            let l = layout_world(w, &mut Fonts::default(), 1440.0 * k, 720.0 * k, &mut |_| None);
            [page, bar, corner].map(|e| l.get(e).unwrap().rect)
        };
        let whole = [0.0, 0.0, 1440.0, 720.0];
        assert_eq!(rects(&w, 1.0), [whole, [10.0, 5.0, 1440.0, 40.0], [1390.0, 670.0, 50.0, 50.0]]);
        w.insert_resource(input);
        assert_eq!(rects(&w, 1.0), [whole, [110.0, 5.0, 1280.0, 40.0], [1330.0, 650.0, 50.0, 50.0]]);
        assert_eq!(rects(&w, 2.0)[2], [2660.0, 1300.0, 100.0, 100.0], "a picture twice the size");
    }

    #[test]
    fn a_game_says_how_many_ui_units_tall_its_screen_is() {
        let lay = |ui_height: f32| {
            let w = world(serde_json::json!([
                {"op": "spawn", "name": "settings", "components": {"UiSettings": {"ui_height": ui_height}}},
                {"op": "spawn", "name": "card", "components": {"UiPanel": {"anchor": "top_left", "offset": [20, 20], "size": [300, 60]}}}
            ]));
            let card = w.resolve(&velay_core::EntityRef::Name("card".into())).unwrap();
            layout_world(&w, &mut Fonts::default(), 720.0, 1440.0, &mut |_| None).get(card).unwrap().rect
        };
        assert_eq!(lay(720.0), [40.0, 40.0, 600.0, 120.0], "two pixels a unit");
        assert_eq!(lay(1440.0), [20.0, 20.0, 300.0, 60.0], "one");
        assert_eq!(lay(0.0), lay(720.0), "no height at all is the usual one");
    }

    #[test]
    fn a_buttons_label_is_what_a_screen_reader_says() {
        let w = world(serde_json::json!([
            {"op": "spawn", "name": "picture", "components": {"UiPanel": {"anchor": "top", "size": [60, 60]}, "UiButton": {"action": "item:3", "label": "Item 4, locked"}}},
            {"op": "spawn", "name": "numbered", "components": {"UiPanel": {"anchor": "center", "size": [60, 60]}, "UiButton": {"action": "item:4", "label": "Item 5"}, "UiText": {"text": "5"}}},
            {"op": "spawn", "name": "worded", "components": {"UiPanel": {"anchor": "bottom", "size": [60, 60]}, "UiButton": {"action": "play"}, "UiText": {"text": "Play"}}}
        ]));
        let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        let said: Vec<String> = accessibility(&w, &l).into_iter().map(|a| a.label).collect();
        assert_eq!(said, ["Item 4, locked", "Item 5", "Play"]);
    }

    #[test]
    fn a_screen_reader_hears_what_is_chosen_and_what_else_a_button_does() {
        let w = world(serde_json::json!([
            {"op": "spawn", "name": "red", "components": {"UiPanel": {"anchor": "top", "size": [60, 60]}, "UiButton": {"action": "red", "label": "Red", "selected": true, "choices": [{"label": "Copy the colour", "action": "copy:red"}]}}},
            {"op": "spawn", "name": "blue", "components": {"UiPanel": {"anchor": "bottom", "size": [60, 60]}, "UiButton": {"action": "blue", "label": "Blue"}}}
        ]));
        let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        let read = accessibility(&w, &l);
        assert_eq!(read.iter().map(|a| a.selected).collect::<Vec<_>>(), [true, false]);
        let copy = velay_core::UiChoice { label: "Copy the colour".into(), action: "copy:red".into() };
        assert_eq!((read[0].choices.as_slice(), read[1].choices.len()), ([copy].as_slice(), 0));
    }

    #[test]
    fn a_disabled_button_is_read_out_as_dimmed() {
        let w = world(serde_json::json!([
            {"op": "spawn", "name": "on", "components": {"UiPanel": {"anchor": "top", "size": [60, 60]}, "UiButton": {"action": "a", "label": "Open"}}},
            {"op": "spawn", "name": "off", "components": {"UiPanel": {"anchor": "center", "size": [60, 60]}, "UiButton": {"action": "b", "label": "Not yet", "enabled": false}}},
            {"op": "spawn", "name": "blank", "components": {"UiPanel": {"anchor": "bottom", "size": [60, 60]}, "UiButton": {"action": "code:3", "enabled": false}}}
        ]));
        let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        let said: Vec<_> = accessibility(&w, &l).into_iter().map(|a| (a.label, a.enabled)).collect();
        assert_eq!(said, [("Open".to_string(), true), ("Not yet".to_string(), false)]);
    }

    #[test]
    fn a_row_cut_off_by_its_page_is_tapped_where_it_shows() {
        let w = world(serde_json::json!([
            {"op": "spawn", "name": "list", "components": {"UiPanel": {"anchor": "top_left", "size": [200, 100]}, "UiScroll": {}}},
            {"op": "spawn", "name": "row", "components": {
                "UiPanel": {"anchor": "top_left", "offset": [0, 80], "size": [200, 60]}, "Parent": {"entity": "list"},
                "UiButton": {"action": "a", "label": "Row"}}}
        ]));
        let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        let f = accessibility(&w, &l)[0].frame;
        assert_eq!([f[1], f[3]], [80.0, 20.0]);
    }

    #[test]
    fn a_screen_reader_turns_a_scrolling_page() {
        let at = |offset: f32| {
            let w = world(serde_json::json!([
                {"op": "spawn", "name": "list", "components": {
                    "UiPanel": {"anchor": "top_left", "size": [200, 100]}, "UiScroll": {"offset": [0, offset]}}},
                {"op": "spawn", "name": "rows", "components": {
                    "UiPanel": {"anchor": "top_left", "size": [200, 250]}, "Parent": {"entity": "list"}}}
            ]));
            let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
            move |toward| page_scroll(&w, &l, toward).map(|(_, to)| to[1])
        };
        assert_eq!(at(0.0)([0.0, 1.0]), Some(85.0));
        assert_eq!(at(85.0)([0.0, 1.0]), Some(150.0), "the last page stops at the end");
        assert_eq!(at(150.0)([0.0, 1.0]), None, "and there is none after it");
        assert_eq!(at(150.0)([0.0, -1.0]), Some(65.0));
        assert_eq!(at(0.0)([0.0, -1.0]), None);
        assert_eq!(at(900.0)([0.0, 1.0]), None, "an offset past the end is the end");
        assert_eq!(at(900.0)([0.0, -1.0]), Some(65.0));
        assert_eq!(at(0.0)([1.0, 0.0]), None, "it doesn't scroll sideways");
    }

    #[test]
    fn scrolled_children_shift_and_clip() {
        let w = world(serde_json::json!([
            {"op": "spawn", "name": "list", "components": {
                "UiPanel": {"anchor": "top_left", "size": [200, 100]},
                "UiScroll": {"offset": [0, 30]}}},
            {"op": "spawn", "name": "row0", "components": {
                "UiPanel": {"anchor": "top_left", "size": [200, 40]}, "Parent": {"entity": "list"}}},
            {"op": "spawn", "name": "row3", "components": {
                "UiPanel": {"anchor": "top_left", "offset": [0, 150], "size": [200, 40]}, "Parent": {"entity": "list"}}}
        ]));
        let l = layout_world(&w, &mut Fonts::default(), 1280.0, 720.0, &mut |_| None);
        let id = |n: &str| w.resolve(&velay_core::EntityRef::Name(n.into())).unwrap();
        let row0 = l.get(id("row0")).unwrap();
        assert_eq!(row0.rect[1], -30.0, "scrolled up by the offset");
        assert_eq!(row0.clip, Some([0.0, 0.0, 200.0, 100.0]));
        assert!(row0.drawn(), "partly inside the viewport");
        let row3 = l.get(id("row3")).unwrap();
        assert!(!row3.drawn(), "below the viewport: clipped away");
        // Clicks at y=5 land on row0 (visible part); at y=95 on the list itself (row3 is clipped).
        assert_eq!(l.hit(10.0, 5.0), Some(id("row0")));
        assert_eq!(l.hit(10.0, 95.0), Some(id("list")));
        let list = l.get(id("list")).unwrap();
        assert_eq!(list.scroll_content, Some([200.0, 190.0]));
        assert_eq!(scroll_limit(list, l.unit), [0.0, 90.0]);
    }
}
