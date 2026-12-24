//! Path-traced stills: a slow, true picture of a scene to hold the quick one against, or to keep.
//!
//! Every pixel sends out paths that bounce about the scene as light does, on the CPU, through the same
//! scene the light bake uses (probes.rs) but with each surface as it is seen: how rough and metal it is,
//! its maps, glass that bends what is behind it. At each surface a path also asks the sun and the lamps
//! whether they reach it. What is left of the grain is cleaned away by an edge-aware filter that goes by
//! how much each pixel's samples disagreed (the spatial half of SVGF, Schied et al. 2017).
//!
//! It needs no GPU and comes out the same on every machine. The picture is then laid over the renderer's
//! own ([`crate::Renderer::capture_over`]), which draws what no path meets: the sky with its sun and stars,
//! particles, splats, water, weather, panels, the interface and the look of the lens.

use crate::View;
use crate::probes::{FIREFLY, Hit, Lamp, Scene, random};
use anyhow::{Result, bail};
use glam::{Mat3, Vec2, Vec3};
use std::collections::BTreeSet;
use std::f32::consts::{PI, TAU};
use std::path::Path;
use velay_core::{EntityId, Environment, World};

/// How a still is traced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceSettings {
    /// Paths from each pixel. The grain halves with four times as many.
    pub samples: u32,
    /// How many surfaces light may bounce off on its way to the eye. Glass and mirrors count too.
    pub bounces: u32,
    /// Whether the grain that is left is cleaned away.
    pub clean: bool,
    /// Above 0, no more paths are begun after so many seconds, and the picture has the grain of those it got.
    pub seconds: f32,
}

impl Default for TraceSettings {
    fn default() -> Self {
        TraceSettings { samples: 64, bounces: 6, clean: true, seconds: 0.0 }
    }
}

/// A traced picture, before the lens and the interface.
#[derive(Clone, Debug)]
pub struct Traced {
    pub width: u32,
    pub height: u32,
    /// The light at each pixel from the top left: linear RGB, and in the last how much of the pixel is
    /// anything but open sky (which the RGB is already multiplied by).
    pub light: Vec<[f32; 4]>,
    /// How many paths each pixel sent out.
    pub samples: u32,
    /// The entities that rays can meet, by the low 32 bits of their ids.
    pub(crate) met: BTreeSet<u32>,
    /// Entities whose material has parts that aren't traced (`Surface`, all but its glass; veins; a painted look).
    pub simplified: Vec<EntityId>,
}

/// The numbers a path is made by. The first few are spread evenly over a pixel's paths (a Halton sequence,
/// shifted for each pixel), which leaves far less grain than chance does; the rest are chance.
struct Dice {
    path: u32,
    asked: usize,
    pixel: u32,
    chance: u32,
}

const PRIMES: [u32; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

impl Dice {
    fn roll(&mut self) -> f32 {
        let k = self.asked;
        self.asked += 1;
        let Some(&base) = PRIMES.get(k) else { return random(&mut self.chance).min(0.999_999_9) };
        let (mut i, mut f, mut v) = (self.path + 1, 1.0f32, 0.0f32);
        while i > 0 {
            f /= base as f32;
            v += f * (i % base) as f32;
            i /= base;
        }
        let mut own = self.pixel ^ (k as u32 + 1).wrapping_mul(0x9E37_79B9);
        random(&mut own);
        (v + random(&mut own)).fract().min(0.999_999_9)
    }
}

/// A surface where a path met it.
struct Met {
    base: Vec3,
    metal: f32,
    rough: f32,
    glow: Vec3,
    /// How it lies for the light, and the way a ray leaves it on its own side.
    n: Vec3,
}

fn cross_frame(n: Vec3) -> Mat3 {
    let (t, b) = n.any_orthonormal_pair();
    Mat3::from_cols(t, b, n)
}

fn fresnel(f0: Vec3, c: f32) -> Vec3 {
    f0 + (1.0 - f0) * (1.0 - c).clamp(0.0, 1.0).powi(5)
}

/// How much a clear thing mirrors, seen at the cosine `c`, where light slows by `eta` going in.
fn mirrors(c: f32, eta: f32) -> f32 {
    let inside = 1.0 - (1.0 - c * c) / (eta * eta);
    if inside <= 0.0 {
        return 1.0;
    }
    let t = inside.sqrt();
    let (a, b) = ((c - eta * t) / (c + eta * t), (eta * c - t) / (eta * c + t));
    (a * a + b * b) * 0.5
}

/// Smith's masking of one side, for GGX of width `a`.
fn masked(c: f32, a: f32) -> f32 {
    2.0 * c / (c + (a * a + (1.0 - a * a) * c * c).sqrt()).max(1e-6)
}

/// A facet of a GGX surface of width `a` as `v` sees them, in the surface's own frame (Heitz 2018).
fn facet(v: Vec3, a: f32, u: Vec2) -> Vec3 {
    let h = Vec3::new(a * v.x, a * v.y, v.z).normalize();
    let t = if h.z < 0.9999 { Vec3::Z.cross(h).normalize() } else { Vec3::X };
    let b = h.cross(t);
    let r = u.x.sqrt();
    let (y, x) = (TAU * u.y).sin_cos();
    let (x, y) = (r * x, r * y);
    let s = 0.5 * (1.0 + h.z);
    let y = (1.0 - s) * (1.0 - x * x).max(0.0).sqrt() + s * y;
    let n = t * x + b * y + h * (1.0 - x * x - y * y).max(0.0).sqrt();
    Vec3::new(a * n.x, a * n.y, n.z.max(1e-6)).normalize()
}

impl Met {
    fn f0(&self) -> Vec3 {
        Vec3::splat(0.04).lerp(self.base, self.metal)
    }

    fn width(&self) -> f32 {
        (self.rough * self.rough).max(0.002)
    }

    /// The share of light from `l` it sends on to `v`, the slant of it counted in.
    fn sends(&self, v: Vec3, l: Vec3) -> Vec3 {
        let (nl, nv) = (self.n.dot(l), self.n.dot(v).max(1e-4));
        if nl <= 0.0 {
            return Vec3::ZERO;
        }
        let h = (v + l).normalize_or(self.n);
        let (nh, a) = (self.n.dot(h).max(0.0), self.width());
        let f = fresnel(self.f0(), v.dot(h).max(0.0));
        let d = nh * nh * (a * a - 1.0) + 1.0;
        let lobe = a * a / (PI * d * d) * masked(nl, a) * masked(nv, a) / (4.0 * nl * nv);
        ((1.0 - f) * (1.0 - self.metal) * self.base / PI + lobe * f) * nl
    }
}

impl Scene {
    /// The surface at `h`, met along `d`.
    fn met(&self, h: &Hit, d: Vec3) -> Met {
        let inst = &self.instances[h.instance];
        let part = &self.parts[inst.part];
        let model = &self.models[part.model];
        let mesh = &model.parts[part.part].mesh;
        let i = &inst.finish;
        let [a, b, c] = std::array::from_fn(|k| mesh.indices[h.triangle as usize * 3 + k] as usize);
        let uvs = [a, b, c].map(|k| Vec2::from(mesh.uvs.get(k).copied().unwrap_or([0.0; 2])));
        let uv = uvs[0] * (1.0 - h.u - h.v) + uvs[1] * h.u + uvs[2] * h.v;
        let map = |m: Option<usize>| m.map(|m| read(&model.images[m].pixels, uv));
        let orm = map(i.orm).unwrap_or([1.0; 4]);
        let mut glow = inst.look.emissive;
        if let Some(g) = map(i.glow) {
            glow = (glow - i.added) * Vec3::new(linear_of(g[0]), linear_of(g[1]), linear_of(g[2])) + i.added;
        }
        let mut n = h.normal;
        if let Some(t) = map(i.normal) {
            // The way the picture runs over this triangle. (glTF's v runs down it.)
            let p = [a, b, c].map(|k| Vec3::from(mesh.positions[k]));
            let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
            let (d1, d2) = (uvs[1] - uvs[0], uvs[2] - uvs[0]);
            let det = d1.x * d2.y - d2.x * d1.y;
            if det.abs() > 1e-12 {
                let world = |v: Vec3| inst.to_world.transform_vector3(v).normalize_or_zero();
                let along = world((e1 * d2.y - e2 * d1.y) / det);
                let against = -world((e2 * d1.x - e1 * d2.x) / det);
                let along = (along - n * n.dot(along)).normalize_or_zero();
                let against = (against - n * n.dot(against)).normalize_or_zero();
                let bent = Vec2::new(t[0] * 2.0 - 1.0, t[1] * 2.0 - 1.0) * i.normal_scale;
                let bent = along * bent.x + against * bent.y + n * (t[2] * 2.0 - 1.0).max(0.05);
                n = bent.normalize_or(n);
            }
        }
        // Bent so far that it looks away from the eye, it would be black: turned back to edge on.
        let away = n.dot(-d);
        if away < 0.02 {
            n = (n - d * (0.02 - away)).normalize_or(h.normal);
        }
        let base = match self.picture(inst) {
            Some(p) => {
                let t = read(p, uv);
                inst.look.color * Vec3::new(linear_of(t[0]), linear_of(t[1]), linear_of(t[2]))
            }
            None => inst.look.color,
        };
        Met {
            base: base.clamp(Vec3::ZERO, Vec3::ONE),
            metal: (i.metal * orm[2]).clamp(0.0, 1.0),
            rough: (i.rough * orm[1]).clamp(0.0, 1.0),
            glow,
            n,
        }
    }

    /// What is left of light on its way from `o` along `d` for `max` metres: glass tints it (and doesn't
    /// bend it: that would leave every lamp behind a window dark), what glows or is part see-through lets it by.
    fn left(&self, mut o: Vec3, d: Vec3, mut max: f32) -> Vec3 {
        let mut left = Vec3::ONE;
        for _ in 0..24 {
            let Some(h) = self.hit(o, d, max) else { return left };
            let inst = &self.instances[h.instance];
            let (l, f) = (&inst.look, &inst.finish);
            if let Some(g) = f.glass {
                left *= l.color.max(Vec3::ZERO).powf(f.each) * g.clear.clamp(0.0, 1.0);
            } else if f.casts && !l.unlit && l.emissive == Vec3::ZERO && f.opacity >= 1.0 {
                return Vec3::ZERO;
            }
            if left.max_element() < 1e-3 {
                return Vec3::ZERO;
            }
            let on = h.t + 1e-3;
            o += d * on;
            max -= on;
            if max <= 0.0 {
                return left;
            }
        }
        Vec3::ZERO
    }

    /// A point of a lamp and the light it would throw from there on `p`, with nothing between: its way, how far, and
    /// how much.
    fn throws(&self, l: &Lamp, p: Vec3, u: Vec2) -> Option<(Vec3, f32, Vec3)> {
        let spot = u - 0.5;
        let from = l.pos + (l.right * spot.x * l.face_size.x) + (l.right.cross(l.dir) * spot.y * l.face_size.y);
        let to = from - p;
        let d2 = to.length_squared();
        if d2 >= l.range * l.range {
            return None;
        }
        let d = d2.sqrt().max(1e-4);
        let dir = to / d;
        let q = d2 / (l.range * l.range);
        let mut k = (1.0 - q * q).powi(2) / (d2 + l.ease);
        if l.face {
            k *= (-dir.dot(l.dir)).max(0.0);
        }
        if l.cone > -1.5 {
            let edge = ((-dir.dot(l.dir) - l.cone) / ((1.0 - l.cone) * 0.2).max(1e-5)).clamp(0.0, 1.0);
            k *= edge * edge * (3.0 - 2.0 * edge);
        }
        (k > 1e-6).then(|| (dir, d, l.color * k * l.mask(-dir)))
    }

    /// The light `m` at `p` sends on to `v` that came straight from the sun and the lamps. Of many lamps it asks
    /// `ask`, drawn by how much each would give if nothing stood between.
    fn lit(&self, m: &Met, p: Vec3, v: Vec3, ask: usize, dice: &mut Dice) -> Vec3 {
        let mut sum = Vec3::ZERO;
        if let Some((dir, color)) = self.sun {
            // Somewhere on its disc.
            let u = Vec2::new(dice.roll(), dice.roll());
            let r = self.sun_wide * u.x.sqrt();
            let (s, c) = (TAU * u.y).sin_cos();
            let to = (cross_frame(-dir) * Vec3::new(r * c, r * s, 1.0)).normalize();
            let sent = m.sends(v, to);
            if sent != Vec3::ZERO {
                let mask = self.sun_mask.as_ref().map_or(Vec3::ONE, |s| s.at(p, dir));
                sum += sent * color * mask * self.left(p, to, 1e4);
            }
        }
        if self.lamps.is_empty() {
            return sum;
        }
        let u = Vec2::new(dice.roll(), dice.roll());
        let given = |l: &Lamp| self.throws(l, p, u).map(|(to, d, light)| (to, d, light * m.sends(v, to)));
        if self.lamps.len() <= ask {
            for (to, d, light) in self.lamps.iter().filter_map(given).filter(|g| g.2 != Vec3::ZERO) {
                sum += light * self.left(p, to, d - 4e-3);
            }
            return sum;
        }
        let each: Vec<_> = self.lamps.iter().filter_map(given).filter(|g| g.2 != Vec3::ZERO).collect();
        let all: f32 = each.iter().map(|g| g.2.max_element()).sum();
        if all <= 0.0 {
            return sum;
        }
        let first = dice.roll();
        for k in 0..ask {
            let mut at = (k as f32 + first) / ask as f32 * all;
            let (to, d, light) = *each
                .iter()
                .find(|g| {
                    at -= g.2.max_element();
                    at < 0.0
                })
                .unwrap_or(each.last().unwrap());
            sum += light * (all / (light.max_element() * ask as f32)) * self.left(p, to, d - 4e-3);
        }
        sum
    }

    /// One path from the eye. `bright` is as bright as light that came by a detour may be.
    fn path(&self, mut o: Vec3, mut d: Vec3, s: &TraceSettings, bright: f32, dice: &mut Dice) -> Seen {
        let mut seen = Seen { light: Vec3::ZERO, shown: 0.0, base: Vec3::ONE, n: Vec3::ZERO, far: 0.0 };
        let mut through = Vec3::ONE;
        // Straight from the eye; straight but for glass; and nothing on the way yet but what mirrors or is clear.
        let (mut straight, mut direct, mut clear, mut told) = (true, true, true, false);
        let (mut bounces, mut passes, mut gone) = (0, 0, 0.0);
        loop {
            let add = |seen: &mut Seen, light: Vec3, own: bool| {
                let top = light.max_element();
                seen.light += if !own && top > bright { light * (bright / top) } else { light };
            };
            let Some(h) = self.hit(o, d, 1e5) else {
                if !straight {
                    // (A thing mirrors as much of the sky as lights the scene, as the renderer has it.)
                    let sky = if direct { self.sky.at(d) } else { self.open(d) };
                    add(&mut seen, through * sky, clear);
                }
                break;
            };
            let inst = &self.instances[h.instance];
            let f = &inst.finish;
            let p = o + d * h.t;
            gone += h.t;
            // Part see-through, some paths go by.
            if f.opacity < 1.0 && dice.roll() >= f.opacity {
                passes += 1;
                if passes > 32 {
                    break;
                }
                o = p + d * 1e-3;
                continue;
            }
            if straight {
                (seen.shown, seen.far) = (1.0, gone);
            }
            straight = false;
            let m = self.met(&h, d);
            if inst.look.unlit {
                add(&mut seen, through * (m.base + m.glow), clear);
                if !told {
                    (seen.base, seen.n) = (Vec3::ONE, h.normal);
                }
                break;
            }
            add(&mut seen, through * m.glow, clear);
            bounces += 1;
            if let Some(g) = f.glass.filter(|g| g.clear >= 1.0 || dice.roll() < g.clear) {
                if bounces > s.bounces + 6 {
                    break;
                }
                let bend = g.bend.clamp(1.0001, 4.0);
                let a = (g.frost * g.frost).clamp(0.0, 1.0);
                // (What shows through frost has no edges to keep.)
                if !told && g.frost > 0.15 {
                    told = true;
                    (seen.base, seen.n) = ((through * inst.look.color).max(Vec3::splat(0.05)), m.n);
                }
                let own = cross_frame(m.n);
                let v = own.transpose() * -d;
                let u = Vec2::new(dice.roll(), dice.roll());
                let face = if a > 1e-4 { own * facet(v, a, u) } else { m.n };
                let c = face.dot(-d).clamp(1e-4, 1.0);
                // A pane sends back from both its faces, and what goes through goes straight on.
                let pane = g.thickness <= 0.02;
                let eta = if h.behind && !pane { 1.0 / bend } else { bend };
                let r = mirrors(c, eta);
                let r = if pane && f.each >= 1.0 { 2.0 * r / (1.0 + r) } else { r };
                if dice.roll() < r {
                    d = d.reflect(face).normalize();
                    o = p + h.normal * 2e-3;
                    direct = false;
                    continue;
                }
                through *= inst.look.color.max(Vec3::ZERO).powf(f.each);
                if pane {
                    if a > 1e-4 {
                        let (t, b) = d.any_orthonormal_pair();
                        let turned = own.transpose() * face;
                        d = (d + (t * turned.x + b * turned.y) * (bend - 1.0)).normalize();
                    }
                } else {
                    d = d.refract(face, 1.0 / eta).normalize_or(d);
                }
                o = p - h.normal * 2e-3;
                continue;
            }
            // What the filter goes by: the first thing that isn't a mirror, in the colour the mirrors before it leave.
            if !told && (m.metal < 0.5 || m.rough > 0.15 || bounces >= 4) {
                told = true;
                (seen.base, seen.n) = ((through * m.base).max(Vec3::splat(0.05)), m.n);
            }
            let start = p + h.normal * 2e-3;
            let lit = self.lit(&m, start, -d, if clear { 8 } else { 1 }, dice);
            add(&mut seen, through * lit, clear && bounces == 1);
            if bounces > s.bounces {
                break;
            }
            direct = false;
            // On, off its polish or spread by its body, as often as each counts.
            let v = -d;
            let nv = m.n.dot(v).max(1e-4);
            let polish = fresnel(m.f0(), nv).max_element();
            let body = m.base.max_element() * (1.0 - m.metal) * (1.0 - polish);
            let share = if body <= 0.0 { 1.0 } else { (polish / (polish + body)).clamp(0.1, 0.9) };
            let own = cross_frame(m.n);
            let which = dice.roll();
            let u = Vec2::new(dice.roll(), dice.roll());
            if which < share {
                let a = m.width();
                let face = own * facet(own.transpose() * v, a, u);
                d = (-v).reflect(face).normalize();
                let nl = m.n.dot(d);
                if nl <= 0.0 || h.normal.dot(d) <= 0.0 {
                    break;
                }
                through *= fresnel(m.f0(), v.dot(face).max(0.0)) * masked(nl, a) / share;
                clear &= m.rough < 0.15;
            } else {
                let r = u.x.sqrt();
                let (s, c) = (TAU * u.y).sin_cos();
                d = (own * Vec3::new(r * c, r * s, (1.0 - u.x).max(1e-6).sqrt())).normalize();
                if h.normal.dot(d) <= 0.0 {
                    break;
                }
                let f = fresnel(m.f0(), v.dot((v + d).normalize_or(m.n)).max(0.0));
                through *= (1.0 - f) * (1.0 - m.metal) * m.base / (1.0 - share);
                clear = false;
            }
            o = start;
            // Paths that carry little end early, and the ones that go on make up for them.
            if bounces > 3 {
                let keep = through.max_element().clamp(0.05, 1.0);
                if dice.roll() >= keep {
                    break;
                }
                through /= keep;
            }
        }
        if !seen.light.is_finite() {
            seen.light = Vec3::ZERO;
        }
        seen
    }
}

/// What a path brought back.
struct Seen {
    light: Vec3,
    /// 1 if it met anything before the open sky.
    shown: f32,
    /// The colour and the lie of what it showed, for the filter.
    base: Vec3,
    n: Vec3,
    far: f32,
}

/// A picture between its texels, as it is stored.
fn read(img: &image::RgbaImage, uv: Vec2) -> [f32; 4] {
    let (w, h) = img.dimensions();
    let at = Vec2::new(uv.x.rem_euclid(1.0) * w as f32, uv.y.rem_euclid(1.0) * h as f32) - 0.5;
    let (low, f) = (at.floor(), at - at.floor());
    let px = |x: f32, y: f32| {
        img.get_pixel((x as i64).rem_euclid(w as i64) as u32, (y as i64).rem_euclid(h as i64) as u32).0
    };
    let mut out = [0.0; 4];
    for (dx, dy, k) in [
        (0.0, 0.0, (1.0 - f.x) * (1.0 - f.y)),
        (1.0, 0.0, f.x * (1.0 - f.y)),
        (0.0, 1.0, (1.0 - f.x) * f.y),
        (1.0, 1.0, f.x * f.y),
    ] {
        let p = px(low.x + dx, low.y + dy);
        for (o, c) in out.iter_mut().zip(p) {
            *o += k * c as f32 / 255.0;
        }
    }
    out
}

fn linear_of(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// A pixel's paths, added up.
#[derive(Clone, Copy, Default)]
struct Sum {
    /// Light over the colour it fell on, and how much paths differed in it.
    light: Vec3,
    spread: f32,
    base: Vec3,
    n: Vec3,
    far: f32,
    shown: f32,
}

/// Does `work` for each row of `rows`, several at a time.
fn by_rows<T: Send>(rows: &mut [T], width: usize, work: impl Fn(usize, &mut [T]) + Sync) {
    #[cfg(target_arch = "wasm32")]
    for (y, row) in rows.chunks_mut(width).enumerate() {
        work(y, row);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let left = std::sync::Mutex::new(rows.chunks_mut(width).enumerate());
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                s.spawn(|| {
                    loop {
                        let next = left.lock().unwrap().next();
                        let Some((y, row)) = next else { break };
                        work(y, row);
                    }
                });
            }
        });
    }
}

/// Traces `world` as `view` sees it, `size` pixels large.
pub fn trace(world: &World, root: Option<&Path>, view: &View, size: (u32, u32), s: TraceSettings) -> Result<Traced> {
    let (width, height) = (size.0.max(1), size.1.max(1));
    if s.samples == 0 {
        bail!("samples is 0: how many paths each pixel sends out, 1 to 4096");
    }
    if s.bounces > 64 {
        bail!("bounces is {}: how many surfaces light may bounce off, 0 to 64", s.bounces);
    }
    let most = s.samples.min(4096);
    let started = web_time::Instant::now();
    let env = world.view::<Environment>().values().first().cloned().unwrap_or_default();
    let viewer = velay_core::Viewer { eye: view.eye, forward: view.rotation * Vec3::NEG_Z, ortho: view.is_ortho() };
    let scene = Scene::for_eye(world, root, viewer)?;
    let bright = FIREFLY / (env.exposure * view.exposure).max(1e-9);
    let from_screen = (view.proj_matrix(width as f32 / height as f32) * view.view_matrix()).inverse();
    let mut sums = vec![Sum::default(); (width * height) as usize];
    let by_pixel = |from: u32, to: u32| {
        let (scene, s) = (&scene, &s);
        move |y: usize, row: &mut [Sum]| {
            for (x, out) in row.iter_mut().enumerate() {
                let pixel = (y as u32 * width + x as u32).wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
                for path in from..to {
                    let chance = pixel.wrapping_add(path.wrapping_mul(0x85EB_CA6B)) ^ (path << 16);
                    let mut dice = Dice { path, asked: 0, pixel, chance };
                    let at = Vec2::new(x as f32 + dice.roll(), y as f32 + dice.roll());
                    let at = Vec2::new(at.x / width as f32 * 2.0 - 1.0, 1.0 - at.y / height as f32 * 2.0);
                    let (near, on) =
                        (from_screen.project_point3(at.extend(0.0)), from_screen.project_point3(at.extend(1.0)));
                    let seen = scene.path(near, (on - near).normalize_or(viewer.forward), s, bright, &mut dice);
                    if seen.shown <= 0.0 {
                        continue;
                    }
                    out.light += seen.light;
                    out.base += seen.base;
                    out.n += seen.n;
                    out.far += seen.far;
                    out.shown += 1.0;
                    let l = seen.light.element_sum() / 3.0;
                    out.spread += l * l;
                }
            }
        }
    };
    // A few paths from every pixel at a time, so that it can stop anywhere.
    let mut samples = 0;
    while samples < most && !(s.seconds > 0.0 && samples > 0 && started.elapsed().as_secs_f32() > s.seconds) {
        let to = (samples + 8).min(most);
        by_rows(&mut sums, width as usize, by_pixel(samples, to));
        samples = to;
    }
    for out in sums.iter_mut().filter(|p| p.shown > 0.0) {
        let k = 1.0 / out.shown;
        out.light *= k;
        (out.base, out.far, out.n) = (out.base * k, out.far * k, out.n.normalize_or_zero());
        let (mean, bright) = (out.light.element_sum() / 3.0, out.base.element_sum() / 3.0);
        out.spread = (out.spread * k - mean * mean).max(0.0) * k / (bright * bright);
        // (Its colour is laid back over it once it is clean, so patterns stay sharp.)
        out.light /= out.base;
        out.shown /= samples as f32;
    }
    if s.clean {
        clean(&mut sums, width as usize);
    }
    let aerial = env.atmosphere.as_ref().filter(|_| !view.is_ortho()).map_or(0.0, |a| a.aerial.max(0.0));
    let mut light = vec![[0.0; 4]; sums.len()];
    by_rows(&mut light, width as usize, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let p = &sums[y * width as usize + x];
            if p.shown <= 0.0 {
                continue;
            }
            // The haze and the fog between, as `hazed` in scene.wgsl has them.
            let at =
                Vec2::new((x as f32 + 0.5) / width as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / height as f32 * 2.0);
            let near = from_screen.project_point3(at.extend(0.0));
            let way = (from_screen.project_point3(at.extend(1.0)) - near).normalize_or(viewer.forward);
            let mut c = p.light * p.base;
            if aerial > 0.0 {
                let seen = (-Vec3::new(1.02e-5, 1.8e-5, 3.75e-5) * p.far * aerial).exp();
                let air = scene.sky.at(way.with_y(way.y.max(0.03)).normalize());
                c = air + (c - air) * seen;
            }
            if env.fog_density > 0.0 {
                let to = near + way * p.far;
                let thick = fog_between(view.eye.y, to.y, view.eye.distance(to), env.fog_base, env.fog_falloff);
                let fog = Vec3::from_array(env.fog_color);
                c = fog + (c - fog) * (-env.fog_density * thick).exp();
            }
            // (No more than half a float holds.)
            let c = (c * p.shown).clamp(Vec3::ZERO, Vec3::splat(6e4));
            *out = [c.x, c.y, c.z, p.shown];
        }
    });
    let (met, simplified) = (scene.instances.iter().map(|i| i.finish.entity.0 as u32).collect(), scene.simplified);
    Ok(Traced { width, height, light, samples, met, simplified })
}

/// How many metres of full fog lie on a way of `len` metres from height `a` to `b` (as in scene.wgsl).
fn fog_between(a: f32, b: f32, len: f32, base: f32, falloff: f32) -> f32 {
    if falloff <= 0.0 {
        return len;
    }
    // Up to a height: whole below `base`, thinning above.
    let rise = |y: f32| if y <= base { y - base } else { falloff * (1.0 - (-(y - base) / falloff).exp()) };
    if (b - a).abs() < 0.01 {
        return len * (-((a + b) * 0.5 - base).max(0.0) / falloff).exp();
    }
    len * (rise(b) - rise(a)) / (b - a)
}

/// Evens the light out between neighbours that lie the same way at the same depth, wherever they differ by
/// no more than their own paths did: five rounds, each reaching twice as far as the last.
fn clean(sums: &mut Vec<Sum>, width: usize) {
    let height = sums.len() / width;
    const KERNEL: [f32; 3] = [0.375, 0.25, 0.0625];
    // One pixel's paths may have agreed by luck: what its neighbours differed by counts as well.
    let near = sums.clone();
    by_rows(sums, width, |y, row| {
        for (x, p) in row.iter_mut().enumerate() {
            let (mut sum, mut weight) = (0.0, 0.0);
            for j in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for i in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let q = &near[j * width + i];
                    if q.shown > 0.0 {
                        (sum, weight) = (sum + q.spread, weight + 1.0);
                    }
                }
            }
            p.spread = if weight > 0.0 { p.spread.max(sum / weight) } else { p.spread };
        }
    });
    for round in 0..5 {
        let step = 1i64 << round;
        let from = sums.clone();
        by_rows(sums, width, |y, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let p = &from[y * width + x];
                if p.shown <= 0.0 {
                    continue;
                }
                let own = p.light.element_sum() / 3.0;
                let differ = 4.0 * p.spread.sqrt() + 1e-4 * own + 1e-9;
                let (mut light, mut spread, mut weight) = (Vec3::ZERO, 0.0, 0.0);
                for dy in -2i64..=2 {
                    for dx in -2i64..=2 {
                        let (i, j) = (x as i64 + dx * step, y as i64 + dy * step);
                        if i < 0 || j < 0 || i >= width as i64 || j >= height as i64 {
                            continue;
                        }
                        let q = &from[j as usize * width + i as usize];
                        if q.shown <= 0.0 {
                            continue;
                        }
                        let faces = p.n.dot(q.n).max(0.0).powi(64);
                        // (A slope runs away by so much a pixel: a share of how far off it is.)
                        let deep = (-(p.far - q.far).abs()
                            / (p.far * 0.01 * (step * (dx.abs() + dy.abs())) as f32 + 1e-3))
                            .exp();
                        let alike = (-(own - q.light.element_sum() / 3.0).abs() / differ).exp();
                        let k = KERNEL[dx.unsigned_abs() as usize] * KERNEL[dy.unsigned_abs() as usize];
                        let k = if dx == 0 && dy == 0 { k } else { k * faces * deep * alike };
                        light += q.light * k;
                        spread += q.spread * k * k;
                        weight += k;
                    }
                }
                (out.light, out.spread) = (light / weight, spread / (weight * weight));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn world(ops: serde_json::Value) -> World {
        let ops: Vec<velay_core::Op> = serde_json::from_value(ops).unwrap();
        let mut w = World::new();
        velay_core::ops::apply_batch(&mut w, &ops).unwrap();
        w
    }

    fn at(t: &Traced, x: u32, y: u32) -> Vec3 {
        Vec3::from_slice(&t.light[(y * t.width + x) as usize][..3])
    }

    /// Under an even white sky a white thing gives back what it gets, whatever its shape and polish.
    #[test]
    fn nothing_is_lost_or_made() {
        for (rough, metal) in [(1.0, 0.0), (0.05, 0.0), (0.1, 1.0), (0.4, 1.0)] {
            let w = world(json!([
                {"op": "spawn", "components": {"Environment": {"ambient_color": [1, 1, 1], "ambient_sky_mix": 0, "ambient_intensity": 1}}},
                {"op": "spawn", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 1},
                    "material": {"base_color": [1, 1, 1, 1], "roughness": rough, "metallic": metal}}}}]));
            let view = View::look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, 40.0);
            let t = trace(
                &w,
                None,
                &view,
                (24, 24),
                TraceSettings { samples: 256, bounces: 8, clean: false, seconds: 0.0 },
            )
            .unwrap();
            // (Its own ambient is brighter from above: 1 straight up, 0.55 from below, 0.775 between.)
            let middle =
                [(11, 11), (12, 11), (11, 12), (12, 12)].map(|(x, y)| at(&t, x, y).y).iter().sum::<f32>() / 4.0;
            assert!((middle - 0.775).abs() < 0.04, "{rough} {metal}: {middle}");
        }
    }

    /// A floor under a lamp is as bright as it is on paper, and its shadow is dark.
    #[test]
    fn a_lamp_lights_a_floor_by_the_book() {
        let w = world(json!([
            {"op": "spawn", "components": {"Environment": {"ambient_color": [0, 0, 0], "ambient_sky_mix": 0}}},
            {"op": "spawn", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": {"base_color": [0.5, 0.5, 0.5, 1], "roughness": 1}}}},
            {"op": "spawn", "components": {"Transform": {"translation": [3, 1, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.5, 0.5, 0.5]}, "material": {"base_color": [0, 0, 0, 1]}}}},
            {"op": "spawn", "components": {"Transform": {"translation": [0, 2, 0]}, "Light": {"kind": "point", "intensity": 8, "range": 100}}}]));
        let mut view = View::look_at(Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, 0.0, -0.001), 60.0);
        view.near = 0.01;
        let s = TraceSettings { samples: 16, bounces: 1, clean: false, seconds: 0.0 };
        let t = trace(&w, None, &view, (41, 41), s).unwrap();
        // 8 / (2 * 2 + 1) on it, half of that sent back over pi, and a little polish.
        let paper = 8.0 / 5.0 * 0.5 / PI;
        assert!((at(&t, 20, 20).x / paper - 1.0).abs() < 0.12, "{} {paper}", at(&t, 20, 20));
        // (The cube's shadow lies from 4.4 to 7.3 m out, on the left as this view is turned; a pixel is 0.28 m.)
        let row: Vec<f32> = (0..41).map(|x| at(&t, x, 20).x).collect();
        assert!(row[20 - 17] < row[20 + 17] * 0.1, "{row:?}");
        assert_eq!((t.light[0][3], t.met.len()), (1.0, 2));
    }

    /// What is behind a solid ball of glass stands on its head in it, and behind a pane it doesn't.
    #[test]
    fn a_ball_of_glass_turns_the_picture_over() {
        let look = |mesh: serde_json::Value, thickness: f32| {
            let half = |y: f32, c: [f32; 4]| json!({"op": "spawn", "components": {"Transform": {"translation": [0, y, -4]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [30, 10, 0.1]}, "material": {"base_color": c, "unlit": true}}}});
            let w = world(json!([half(5.0, [1.0, 0.0, 0.0, 1.0]), half(-5.0, [0.0, 0.0, 1.0, 1.0]),
                {"op": "spawn", "components": {"Transform": {}, "MeshRenderer": {"mesh": mesh, "material": {"base_color": [1, 1, 1, 1], "surface": {"glass": {"thickness": thickness}}}}}}]));
            let view = View::look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, 30.0);
            let t =
                trace(&w, None, &view, (31, 31), TraceSettings { samples: 32, bounces: 6, clean: false, seconds: 0.0 })
                    .unwrap();
            // Above the middle, and under it.
            (at(&t, 15, 12), at(&t, 15, 18))
        };
        let (up, down) = look(json!({"shape": "sphere", "radius": 1}), 1.0);
        assert!(up.z > 0.6 && up.x < 0.2 && down.x > 0.6 && down.z < 0.2, "{up} {down}");
        let (up, down) = look(json!({"shape": "cube", "size": [2, 2, 0.02]}), 0.01);
        assert!(up.x > 0.8 && up.z < 0.1 && down.z > 0.8 && down.x < 0.1, "{up} {down}");
    }

    /// Of a hundred lamps, asked a few at a time, as much light comes as of all of them together.
    #[test]
    fn many_lamps_are_asked_a_few_at_a_time() {
        let mut ops = vec![
            json!({"op": "spawn", "components": {"Environment": {"ambient_color": [0, 0, 0], "ambient_sky_mix": 0}}}),
            json!({"op": "spawn", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [30, 30]}, "material": {"base_color": [0.5, 0.5, 0.5, 1], "roughness": 1}}}}),
        ];
        for i in 0..100 {
            let (x, z) = ((i % 10) as f32 - 4.5, (i / 10) as f32 - 4.5);
            ops.push(json!({"op": "spawn", "components": {"Transform": {"translation": [x, 1.5, z]}, "Light": {"kind": "point", "intensity": 0.1 + 0.01 * i as f32, "range": 50}}}));
        }
        let w = world(json!(ops));
        let scene =
            Scene::for_eye(&w, None, velay_core::Viewer { eye: Vec3::Y * 5.0, forward: Vec3::NEG_Y, ortho: false })
                .unwrap();
        let m = Met { base: Vec3::splat(0.5), metal: 0.0, rough: 1.0, glow: Vec3::ZERO, n: Vec3::Y };
        let mean = |ask: usize, n: u32| {
            let sum: f32 = (0..n)
                .map(|path| {
                    let mut dice = Dice { path, asked: 0, pixel: 7, chance: path };
                    scene.lit(&m, Vec3::Y * 0.002, Vec3::Y, ask, &mut dice).x
                })
                .sum();
            sum / n as f32
        };
        let (all, few) = (mean(100, 1), mean(2, 4000));
        assert!((few / all - 1.0).abs() < 0.02, "{few} of {all}");
    }

    /// Cleaned, a grainy picture is closer to the one that took far longer, and its edges stay.
    #[test]
    fn the_grain_goes_and_the_edges_stay() {
        let w = world(json!([
            {"op": "spawn", "components": {"Environment": {}}},
            {"op": "spawn", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [20, 20]}, "material": {"base_color": [0.7, 0.3, 0.2, 1]}}}},
            {"op": "spawn", "components": {"Transform": {"translation": [0, 1, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [2, 2, 2]}, "material": {"base_color": [0.2, 0.3, 0.7, 1]}}}}]));
        let view = View::look_at(Vec3::new(3.0, 3.0, 5.0), Vec3::new(0.0, 0.8, 0.0), 45.0);
        let take = |samples, clean| {
            trace(&w, None, &view, (64, 48), TraceSettings { samples, bounces: 3, clean, seconds: 0.0 }).unwrap()
        };
        let (truth, raw, cleaned) = (take(1024, false), take(8, false), take(8, true));
        let off = |t: &Traced| {
            let d = |(a, b): (&[f32; 4], &[f32; 4])| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>();
            t.light.iter().zip(&truth.light).map(d).sum::<f32>()
        };
        assert!(off(&cleaned) < off(&raw) * 0.4, "{} {}", off(&cleaned), off(&raw));
        // The same again, the same picture.
        assert_eq!(take(8, true).light, cleaned.light);
    }
}
