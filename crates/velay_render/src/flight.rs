//! Where a [`ParticleEmitter`]'s particles are, worked out here: for those drawn as solid things
//! (`ParticleEmitter::solid`), which go through the scene like any mesh. It is what `flight` in `particles.wgsl` does
//! for the ones drawn as cards, number for number; change the two together.

use glam::{Mat4, Quat, Vec3};
use std::f32::consts::{PI, TAU};
use velay_core::{EmitShape, EmitVelocity, ParticleEmitter};

/// Steps a life is flown in.
pub(crate) const STEPS: f32 = 32.0;
/// The most `ParticleEmitter::pulls` that count, and the most `over_life` keys.
pub(crate) const PULLS: usize = 4;
pub(crate) const KEYS: usize = 8;
/// The most particles of an emitter drawn as solid things.
pub(crate) const SOLIDS: u32 = 1024;

fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

/// The air's speed in eddies about a metre wide, at `p` in them.
fn eddies(p: Vec3, t: f32) -> Vec3 {
    let whirl = |q: Vec3| {
        Vec3::new(q.y.sin() + (q.z + 1.3).cos(), q.z.sin() + (q.x + 2.1).cos(), q.x.sin() + (q.y + 0.7).cos())
    };
    let a = p * PI + Vec3::new(t, 1.7 * t, 0.6 * t);
    let b = Vec3::new(p.y, p.z, p.x) * (PI * 1.83) - Vec3::splat(1.3 * t);
    let v = whirl(b);
    // (The second is the first with its axes changed about, and back, so that air still nowhere piles up.)
    whirl(a) * 0.45 + Vec3::new(v.z, v.x, v.y) * 0.25
}

/// What an emitter's particles go by, in the world's space.
pub(crate) struct Flight<'a> {
    pub p: &'a ParticleEmitter,
    pub model: Mat4,
    /// Places and normals its particles are born at in the world, with `ParticleEmitter::surface_of`.
    pub births: &'a [[f32; 4]],
    /// Each pull's place and strength, and the way round it with its whirl; its reach.
    pub pulls: &'a [([f32; 4], [f32; 4])],
    /// The axis they whirl about.
    pub up: Vec3,
}

impl Flight<'_> {
    fn rnd(&self, slot: u32, life: u32, k: u32) -> f32 {
        let seed = self.p.seed % 65_536;
        let slot = pcg(slot.wrapping_add(seed.wrapping_mul(7919)));
        pcg(pcg(slot.wrapping_add(life)).wrapping_add(k)) as f32 / 4294967295.0
    }

    /// Where particle `slot` stands, how it is turned and how large it is, and which of its lives it is in; `None`
    /// where it isn't in the air.
    pub fn stands(&self, slot: u32) -> Option<(Mat4, u32)> {
        let p = self.p;
        let count = p.max.min(SOLIDS) as f32;
        // What split together was one until then, and goes by the first of them.
        let into = p.split.map_or(1, |s| s.into.max(1));
        let lead = slot / into;
        if pcg(lead.wrapping_mul(2654435761).wrapping_add(17)) as f32 / 4294967295.0 > p.intensity {
            return None;
        }
        let whole = p.lifetime.max(1e-3) * (1.0 - p.lifetime_jitter.clamp(0.0, 0.95) * self.rnd(lead, 0, 9));
        let (mut age, mut life) = (p.age, 0);
        if !p.burst {
            let phase = (lead as f32 + self.rnd(lead, 0, 8)) / (count / into as f32).floor().max(1.0);
            let cycles = p.age / whole + phase;
            life = cycles.floor() as u32;
            age = cycles.fract() * whole;
        }
        if age > p.age || age > whole {
            return None;
        }
        let u = (age / whole).clamp(0.0, 1.0);

        // Its birth.
        let a = {
            let n = self.rnd(lead, life, 1);
            if p.jets >= 1 {
                ((lead % p.jets.min(count as u32)) as f32 + 0.5) / p.jets.min(count as u32) as f32
            } else {
                n
            }
        };
        let turn = a * TAU;
        let mut p0 = match p.shape {
            EmitShape::Point => Vec3::ZERO,
            EmitShape::Line => Vec3::X * (p.radius.max(0.0) * (a * 2.0 - 1.0)),
            EmitShape::Disc | EmitShape::Ring => {
                let inner = if p.shape == EmitShape::Ring { p.inner_radius.max(0.0) } else { 0.0 };
                let (i2, o2) = (inner * inner, p.radius * p.radius);
                let r = if p.jets >= 1 { p.radius } else { (i2 + (o2 - i2) * self.rnd(lead, life, 2)).sqrt() };
                Vec3::new(turn.cos() * r, 0.0, turn.sin() * r)
            }
        };
        let mut axis = Vec3::from_array(p.direction);
        if self.births.len() >= 2 {
            let at = (self.rnd(lead, life, 22) * (self.births.len() / 2) as f32) as usize;
            let [q, n] = [0, 1].map(|k| self.births[(at * 2 + k).min(self.births.len() - 1)]);
            (p0, axis) = (Vec3::new(q[0], q[1], q[2]), Vec3::new(n[0], n[1], n[2]));
        }
        let mix = |r: [f32; 2], k| r[0] + (r[1] - r[0]) * self.rnd(lead, life, k);
        let speed = mix(p.speed, 3);
        let v0 = if p.velocity == EmitVelocity::Radial && self.births.is_empty() {
            let stray = if p.jets >= 1 {
                (self.rnd(lead, life, 4) * 2.0 - 1.0) * p.spread_deg.clamp(0.0, 180.0).to_radians()
            } else {
                (self.rnd(lead, life, 4) - 0.5) * 0.6
            };
            Vec3::new((turn + stray).cos() * speed, mix(p.lift, 5), (turn + stray).sin() * speed)
        } else {
            let axis = (axis + Vec3::Y * 1e-6).normalize_or(Vec3::Y);
            let c = 1.0 + (p.spread_deg.clamp(0.0, 180.0).to_radians().cos() - 1.0) * self.rnd(lead, life, 4);
            let s = (1.0 - c * c).max(0.0).sqrt();
            let b = self.rnd(lead, life, 5) * TAU;
            let side = axis.cross(if axis.x.abs() > 0.9 { Vec3::Z } else { Vec3::X }).normalize();
            (axis * c + (side * b.cos() + axis.cross(side) * b.sin()) * s) * speed
        };
        let (at, going) = match self.births.len() {
            0..2 => (self.model.transform_point3(p0), self.model.transform_vector3(v0)),
            _ => (p0, v0),
        };
        let (at, rolled, parted) = self.fly(slot, life, at, going, age, whole)?;

        let turned = {
            // A way of its own to stand and an axis of its own to tumble about.
            let [x, y, z] = [23, 24, 25].map(|k| self.rnd(slot, life, k) * 2.0 - 1.0);
            let axis = (Vec3::new(x, y, z) + Vec3::Y * 1e-3).normalize();
            let rate = p.spin_deg.unwrap_or(240.0).to_radians() * (self.rnd(slot, 0, 10) * 2.0 - 1.0);
            let first = if p.spin_deg == Some(0.0) { 0.0 } else { self.rnd(slot, life, 7) * TAU };
            Quat::from_axis_angle(axis, first + rate * rolled)
        };
        let mut size =
            if p.over_life.is_empty() { p.size[0] + (p.size[1] - p.size[0]) * u } else { size_at(&p.over_life, u) };
        size *= (0.7 + 0.6 * self.rnd(slot, life, 6)) * if parted { p.split.map_or(1.0, |s| s.size) } else { 1.0 };
        // (A card fades away at its end; a thing shrinks.)
        let out = p.fade[1].clamp(0.0, 1.0);
        if out > 0.0 {
            size *= 1.0 - velay_core::noise::smoothstep(1.0 - out, 1.0, u);
        }
        // (On top of how large and which way round the thing itself is.)
        let (scale, own, _) = self.model.to_scale_rotation_translation();
        let own = if own.is_finite() { own } else { Quat::IDENTITY };
        (size > 1e-4).then(|| (Mat4::from_scale_rotation_translation(scale * size, turned * own, at), life))
    }

    /// Flies it from its birth to `age` in even steps of its life, so that every frame finds it on the same path.
    /// Gives where it is, how long it was in the air, and whether it has split; `None` for one that is still part of
    /// another.
    fn fly(&self, slot: u32, life: u32, at: Vec3, v: Vec3, age: f32, whole: f32) -> Option<(Vec3, f32, bool)> {
        let p = self.p;
        let (mut at, mut v) = (at, v);
        let step = whole / STEPS;
        let k = p.drag.max(0.0);
        let into = p.split.map_or(1, |s| s.into.max(1));
        let when = p.split.map_or(1e9, |s| (s.at.clamp(0.0, 1.0) * STEPS).round());
        let born = p.age - age;
        let (mut rolled, mut parted) = (0.0, false);
        for i in 0..STEPS as u32 {
            let t = i as f32 * step;
            if t >= age {
                break;
            }
            if i as f32 == when
                && let Some(s) = p.split
            {
                parted = true;
                let y = self.rnd(slot, life, 26) * 2.0 - 1.0;
                let a = self.rnd(slot, life, 27) * TAU;
                let r = (1.0 - y * y).max(0.0).sqrt();
                let fast = s.speed[0] + (s.speed[1] - s.speed[0]) * self.rnd(slot, life, 28);
                v = v * s.keep.clamp(0.0, 1.0) + Vec3::new(a.cos() * r, y, a.sin() * r) * fast;
            }
            let h = (age - t).min(step);
            let mut acc = Vec3::from_array(p.gravity);
            let mut air = Vec3::from_array(p.wind);
            if let Some(s) = p.swirl {
                air += eddies(at / s.size.max(1e-3), (born + t) * s.change) * s.speed;
            }
            for (place, round) in self.pulls {
                let to = Vec3::new(place[0], place[1], place[2]) - at;
                let far = to.length();
                let left = if round[3] > 0.0 { (1.0 - far / round[3]).max(0.0) } else { 1.0 };
                acc += to / (far + 0.1) * place[3] * left;
                let side = to.cross(self.up);
                air += side / (side.length() + 0.1) * round[0] * left;
            }
            let from = at;
            let was = v;
            if k > 1e-3 {
                let vt = air + acc / k;
                let ek = (-k * h).exp();
                at += (v - vt) * (1.0 - ek) / k + vt * h;
                v = (v - vt) * ek + vt;
            } else {
                at += (v + air) * h + acc * (0.5 * h * h);
                v += acc * h;
            }
            let mut flew = h;
            if let Some(f) = p.floor
                && at.y < f.height
            {
                let part = ((from.y - f.height) / (from.y - at.y).max(1e-6)).clamp(0.0, 1.0);
                let mut hit = was + (v - was) * part;
                let up = -hit.y.min(0.0) * f.bounce.clamp(0.0, 1.0);
                hit *= 1.0 - f.grip.clamp(0.0, 1.0);
                // One that would hardly leave the floor again lies still on it.
                hit.y = if up > 0.25 { up } else { 0.0 };
                let left = h * (1.0 - part);
                at = from + (at - from) * part + hit * left;
                at.y = at.y.max(f.height);
                v = hit;
                flew = if up > 0.25 { h } else { h * part };
            }
            rolled += flew;
        }
        (parted || slot.is_multiple_of(into)).then_some((at, rolled, parted))
    }
}

/// The width `over_life` gives at `u` of a life.
fn size_at(keys: &[velay_core::LifeKey], u: f32) -> f32 {
    let keys = &keys[..keys.len().min(KEYS)];
    let mut before = keys[0];
    for k in keys {
        if u < k.at {
            return before.size
                + (k.size - before.size) * ((u - before.at) / (k.at - before.at).max(1e-5)).clamp(0.0, 1.0);
        }
        before = *k;
    }
    before.size
}

/// `count` places and normals spread evenly over the triangles of `mesh`, for particles to be born at.
pub(crate) fn births(mesh: &velay_core::mesh::MeshData, count: usize) -> Vec<[f32; 4]> {
    let tris = mesh.indices.as_chunks::<3>().0;
    let corners = |t: &[u32; 3]| t.map(|i| mesh.positions.get(i as usize).map_or(Vec3::ZERO, |p| Vec3::from_array(*p)));
    let mut sum: f32 = 0.0;
    let up_to: Vec<f32> = (tris.iter())
        .map(|t| {
            let [a, b, c] = corners(t);
            sum += (b - a).cross(c - a).length();
            sum
        })
        .collect();
    if !(sum > 0.0 && sum.is_finite()) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        // Even along the whole of the surface, and scattered within each triangle.
        let r = |k| pcg(pcg(i as u32).wrapping_add(k)) as f32 / 4294967295.0;
        let t = up_to.partition_point(|s| *s < (i as f32 + r(1)) / count as f32 * sum).min(tris.len() - 1);
        let [a, b, c] = corners(&tris[t]);
        let (s, w) = (r(2).sqrt(), r(3));
        let at = a * (1.0 - s) + b * (s * (1.0 - w)) + c * (s * w);
        out.push(at.extend(0.0).to_array());
        out.push((b - a).cross(c - a).normalize_or(Vec3::Y).extend(0.0).to_array());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::mesh::MeshData;
    use velay_core::{ParticleFloor, Primitive, Pull, Split, Swirl};

    fn all(p: &ParticleEmitter, pulls: &[([f32; 4], [f32; 4])]) -> Vec<Option<Vec3>> {
        let f = Flight { p, model: Mat4::from_translation(Vec3::Y * 2.0), births: &[], pulls, up: Vec3::Y };
        (0..p.max).map(|i| f.stands(i).map(|m| m.0.w_axis.truncate())).collect()
    }

    fn still() -> ParticleEmitter {
        ParticleEmitter { burst: true, max: 200, lifetime: 2.0, lifetime_jitter: 0.0, ..Default::default() }
    }

    #[test]
    fn a_path_is_the_same_whenever_it_is_looked_at() {
        let mut p = ParticleEmitter {
            swirl: Some(Swirl::default()),
            floor: Some(ParticleFloor::default()),
            gravity: [0.0, -9.8, 0.0],
            drag: 0.0,
            ..still()
        };
        let mut before: Option<Vec<Option<Vec3>>> = None;
        for i in 1..110 {
            p.age = i as f32 / 60.0;
            let now = all(&p, &[]);
            if let Some(b) = before {
                // Nothing leaps: no more than the fastest it could go.
                let most = b
                    .iter()
                    .zip(&now)
                    .filter_map(|(a, b)| Some(a.as_ref()?.distance(*b.as_ref()?)))
                    .fold(0.0, f32::max);
                assert!(most < 9.0 / 60.0, "{most} at {i}");
            }
            assert!(now.iter().flatten().all(|q| q.y >= -1e-4));
            before = Some(now);
        }
        // By the end they lie on the floor, or nearly.
        let low = before.unwrap().iter().flatten().filter(|q| q.y < 0.3).count();
        assert!(low > 150, "{low}");
    }

    #[test]
    fn pulls_gather_and_whirl() {
        let p = ParticleEmitter { age: 1.5, gravity: [0.0; 3], ..still() };
        let spread = |v: Vec<Option<Vec3>>| v.iter().flatten().map(|q| q.distance(Vec3::Y * 2.0)).sum::<f32>();
        let pull = Pull { strength: 12.0, ..Default::default() };
        let to = [0.0, 2.0, 0.0, pull.strength];
        assert!(spread(all(&p, &[(to, [0.0; 4])])) < spread(all(&p, &[])) * 0.6);
        assert!(spread(all(&p, &[([0.0, 2.0, 0.0, -12.0], [0.0; 4])])) > spread(all(&p, &[])) * 1.5);
        // Round it the way a right hand's fingers curl about its axis.
        let q = ParticleEmitter { age: 1.0, ..p.clone() };
        let (a, b) = (all(&p, &[([0.0; 4], [2.0, 0.0, 0.0, 0.0])]), all(&q, &[([0.0; 4], [2.0, 0.0, 0.0, 0.0])]));
        let round = b.iter().zip(&a).filter_map(|(a, b)| Some(a.as_ref()?.cross(*b.as_ref()?).y)).sum::<f32>();
        assert!(round > 1.0, "{round}");
    }

    #[test]
    fn one_becomes_many() {
        let split = Split { at: 0.5, into: 50, speed: [3.0, 3.0], ..Default::default() };
        let mut p = ParticleEmitter { split: Some(split), age: 0.8, ..still() };
        assert_eq!(all(&p, &[]).iter().flatten().count(), 4);
        p.age = 1.2;
        let after = all(&p, &[]);
        assert_eq!(after.iter().flatten().count(), 200);
        let first: Vec<Vec3> = after[..50].iter().flatten().copied().collect();
        let middle = first.iter().sum::<Vec3>() / 50.0;
        assert!(first.iter().map(|q| q.distance(middle)).sum::<f32>() / 50.0 > 0.3);
    }

    #[test]
    fn births_lie_on_the_surface() {
        let b = births(&MeshData::from_primitive(&Primitive::Sphere { radius: 2.0 }), 500);
        let of = |v: &[f32; 4]| Vec3::new(v[0], v[1], v[2]);
        assert_eq!(b.len(), 1000);
        for [at, n] in b.as_chunks::<2>().0 {
            assert!((of(at).length() - 2.0).abs() < 0.1 && of(at).dot(of(n)) > 1.5);
        }
        let over = b.as_chunks::<2>().0.iter().filter(|[at, _]| at[1] > 0.0).count();
        assert!((200..300).contains(&over), "{over}");
        assert!(births(&MeshData::default(), 10).is_empty());
    }
}
