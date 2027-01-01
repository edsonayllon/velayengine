//! Keeping out of each other's way: every walker picks, near the velocity it wants, one that
//! touches nobody for the next while, trusting each other walker to do its share. (Optimal
//! reciprocal collision avoidance, van den Berg et al. 2011.)

use glam::Vec2;

/// Someone moving on the ground.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mover {
    pub at: Vec2,
    pub velocity: Vec2,
    pub radius: f32,
}

/// A half-plane of allowed velocities: those to the left of `dir` through `point`.
#[derive(Clone, Copy, Debug)]
struct Line {
    point: Vec2,
    dir: Vec2,
}

/// How far ahead (seconds) walkers look for each other.
const AHEAD: f32 = 1.2;

/// The velocity nearest `want`, no faster than `max`, that keeps `me` clear of `others`. Each
/// other comes with the share of the dodging that is `me`'s to do, 0 to 1.
pub(crate) fn dodge(me: &Mover, others: &[(Mover, f32)], want: Vec2, max: f32, dt: f32) -> Vec2 {
    let lines: Vec<Line> = others.iter().map(|(o, share)| line(me, o, *share, dt)).collect();
    match nearest(&lines, max, want, false) {
        Ok(v) => v,
        // No velocity suits everyone: the one that intrudes least.
        Err((failed, v)) => least_bad(&lines, failed, max, v),
    }
}

fn line(me: &Mover, o: &Mover, share: f32, dt: f32) -> Line {
    let away = o.at - me.at;
    let rel = me.velocity - o.velocity;
    let d2 = away.length_squared();
    let r = me.radius + o.radius;
    let (dir, u);
    if d2 > r * r {
        let w = rel - away / AHEAD;
        let w2 = w.length_squared();
        let along = w.dot(away);
        if along < 0.0 && along * along > r * r * w2 {
            // Past the end of the cone: leave by its rounded tip.
            let len = w2.sqrt();
            let n = w / len;
            dir = Vec2::new(n.y, -n.x);
            u = n * (r / AHEAD - len);
        } else {
            let leg = (d2 - r * r).sqrt();
            dir = if away.perp_dot(w) > 0.0 {
                Vec2::new(away.x * leg - away.y * r, away.x * r + away.y * leg) / d2
            } else {
                -Vec2::new(away.x * leg + away.y * r, -away.x * r + away.y * leg) / d2
            };
            u = dir * rel.dot(dir) - rel;
        }
    } else {
        // Touching already: apart, but over a few ticks rather than with a jerk.
        let soon = (dt * 6.0).max(1e-3);
        let w = rel - away / soon;
        let len = w.length();
        // (Two in one spot part along x; whoever is asked first goes the other way.)
        let n = if len > 1e-5 { w / len } else { Vec2::X };
        dir = Vec2::new(n.y, -n.x);
        u = n * (r / soon - len);
    }
    Line { point: me.velocity + u * share, dir }
}

/// The best velocity on line `i` that the lines before it allow.
fn on_line(lines: &[Line], i: usize, max: f32, want: Vec2, by_direction: bool) -> Option<Vec2> {
    let l = lines[i];
    let dot = l.point.dot(l.dir);
    let disc = dot * dot + max * max - l.point.length_squared();
    if disc < 0.0 {
        return None;
    }
    let root = disc.sqrt();
    let (mut lo, mut hi) = (-dot - root, -dot + root);
    for o in &lines[..i] {
        let den = l.dir.perp_dot(o.dir);
        let num = o.dir.perp_dot(l.point - o.point);
        if den.abs() <= 1e-5 {
            if num < 0.0 {
                return None;
            }
            continue;
        }
        let t = num / den;
        if den >= 0.0 {
            hi = hi.min(t);
        } else {
            lo = lo.max(t);
        }
        if lo > hi {
            return None;
        }
    }
    let t = if by_direction {
        if want.dot(l.dir) > 0.0 { hi } else { lo }
    } else {
        l.dir.dot(want - l.point).clamp(lo, hi)
    };
    Some(l.point + l.dir * t)
}

/// The velocity nearest `want` that all lines allow, or the first line that can't be met and
/// the best found before it.
fn nearest(lines: &[Line], max: f32, want: Vec2, by_direction: bool) -> Result<Vec2, (usize, Vec2)> {
    let mut v = if by_direction { want * max } else { want.clamp_length_max(max) };
    for (i, l) in lines.iter().enumerate() {
        if l.dir.perp_dot(l.point - v) > 0.0 {
            match on_line(lines, i, max, want, by_direction) {
                Some(better) => v = better,
                None => return Err((i, v)),
            }
        }
    }
    Ok(v)
}

fn least_bad(lines: &[Line], from: usize, max: f32, mut v: Vec2) -> Vec2 {
    let mut worst = 0.0;
    for i in from..lines.len() {
        let l = lines[i];
        if l.dir.perp_dot(l.point - v) <= worst {
            continue;
        }
        let mut shared = Vec::with_capacity(i);
        for o in &lines[..i] {
            let det = l.dir.perp_dot(o.dir);
            let point = if det.abs() <= 1e-5 {
                if l.dir.dot(o.dir) > 0.0 {
                    continue;
                }
                (l.point + o.point) * 0.5
            } else {
                l.point + l.dir * (o.dir.perp_dot(l.point - o.point) / det)
            };
            shared.push(Line { point, dir: (o.dir - l.dir).normalize_or(l.dir) });
        }
        if let Ok(better) = nearest(&shared, max, Vec2::new(-l.dir.y, l.dir.x), true) {
            v = better;
        }
        worst = l.dir.perp_dot(l.point - v);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_walkers_pass_without_touching() {
        let mut a = Mover { at: Vec2::new(-5.0, 0.0), velocity: Vec2::ZERO, radius: 0.4 };
        let mut b = Mover { at: Vec2::new(5.0, 0.05), velocity: Vec2::ZERO, radius: 0.4 };
        let dt = 1.0 / 60.0;
        for _ in 0..400 {
            let want = |m: &Mover, to: Vec2| (to - m.at).clamp_length_max(3.0);
            let (wa, wb) = (want(&a, Vec2::new(5.0, 0.0)), want(&b, Vec2::new(-5.0, 0.0)));
            let (va, vb) = (dodge(&a, &[(b, 0.5)], wa, 3.0, dt), dodge(&b, &[(a, 0.5)], wb, 3.0, dt));
            (a.velocity, b.velocity) = (va, vb);
            a.at += va * dt;
            b.at += vb * dt;
            assert!(a.at.distance(b.at) > 0.79, "touched at {} {}", a.at, b.at);
        }
        assert!(a.at.x > 4.5 && b.at.x < -4.5, "{} {}", a.at, b.at);
    }
}
