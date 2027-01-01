//! A planting in plots: what a `Scatter` sets out is sorted by where it stands, so that a plot too far off to be
//! drawn is passed over in one look, however many things stand on it. A meadow of a hundred thousand tufts seen sixty
//! metres far then costs what those sixty metres hold.

use glam::{Mat4, Vec3};

/// Fewer things than this are looked at one by one, and about so many share a plot.
const FEW: usize = 256;
const SHARE: usize = 64;

struct Plot {
    center: Vec3,
    radius: f32,
    /// Which of the planting's things stand here.
    things: Vec<u32>,
}

/// One planting's.
pub(crate) struct Plots {
    plots: Vec<Plot>,
}

impl Plots {
    /// `None` for what is too little to sort.
    pub fn new(places: &[Mat4]) -> Option<Plots> {
        let there =
            || places.iter().enumerate().filter(|(_, m)| **m != Mat4::ZERO).map(|(i, m)| (i, m.w_axis.truncate()));
        let count = there().count();
        if count < FEW {
            return None;
        }
        let (lo, hi) = there().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), (_, at)| (lo.min(at), hi.max(at)));
        let (wide, deep) = ((hi.x - lo.x).max(1e-3), (hi.z - lo.z).max(1e-3));
        let wanted = (count / SHARE) as f32;
        let side = (wide * deep / wanted).sqrt().max(wide.max(deep) / 1024.0);
        let (across, down) = ((wide / side) as usize + 1, (deep / side) as usize + 1);
        let mut things: Vec<Vec<u32>> = vec![Vec::new(); across * down];
        for (i, at) in there() {
            let (x, z) = (((at.x - lo.x) / side) as usize, ((at.z - lo.z) / side) as usize);
            things[z.min(down - 1) * across + x.min(across - 1)].push(i as u32);
        }
        let plot = |things: Vec<u32>| {
            let all = || things.iter().map(|i| places[*i as usize].w_axis.truncate());
            let (lo, hi) = all().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), at| (lo.min(at), hi.max(at)));
            let center = (lo + hi) * 0.5;
            let radius = all().map(|at| at.distance(center)).fold(0.0, f32::max);
            Plot { center, radius, things }
        };
        let plots = things.into_iter().filter(|t| !t.is_empty()).map(plot).collect();
        Some(Plots { plots })
    }

    /// Puts in `out`, in their own order, the things on every plot but those that are `gone`: asked with the
    /// least and the most metres from `eye` that anything on the plot stands, the planting itself being at `whole`.
    pub fn within(&self, whole: &Mat4, eye: Vec3, gone: impl Fn(f32, f32) -> bool, out: &mut Vec<u32>) {
        out.clear();
        let [x, y, z] = [whole.x_axis, whole.y_axis, whole.z_axis].map(|a| a.truncate().length_squared());
        // (No way is anything stretched further than by all three together.)
        let scale = (x + y + z).sqrt();
        for p in &self.plots {
            let off = whole.transform_point3(p.center).distance(eye);
            let reach = p.radius * scale * 1.001 + 1e-3;
            if !gone((off - reach).max(0.0), off + reach) {
                out.extend_from_slice(&p.things);
            }
        }
        out.sort_unstable();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn a_plot_goes_only_when_all_of_it_does() {
        let mut seed = 5u32;
        let mut any = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut places: Vec<Mat4> =
            (0..4000).map(|_| Mat4::from_translation(Vec3::new(any() * 200.0, any() * 9.0, any() * 90.0))).collect();
        places[17] = Mat4::ZERO;
        let plots = Plots::new(&places).unwrap();
        let whole = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 2.0, 0.5),
            Quat::from_rotation_y(0.7),
            Vec3::new(5.0, 0.0, 9.0),
        );
        let (eye, reach) = (whole.transform_point3(Vec3::new(60.0, 2.0, 40.0)), 30.0);
        let off = |i: usize| (whole * places[i]).w_axis.truncate().distance(eye);
        let mut out = Vec::new();
        plots.within(&whole, eye, |least, _| least >= reach, &mut out);
        assert!(out.is_sorted() && !out.contains(&17));
        for i in (0..places.len()).filter(|i| *i != 17) {
            assert!(off(i) >= reach || out.contains(&(i as u32)), "{i} is {} off", off(i));
        }
        let near = (0..places.len()).filter(|i| *i != 17 && off(*i) < reach).count();
        assert!(near > 100 && out.len() < near * 4, "{} looked at for {near}", out.len());
        // And the other way: what begins further off.
        plots.within(&whole, eye, |_, most| most <= reach, &mut out);
        for i in (0..places.len()).filter(|i| *i != 17) {
            assert!(off(i) <= reach || out.contains(&(i as u32)));
        }
        assert!(Plots::new(&places[..100]).is_none());
    }
}
