//! The sky as light: an atmosphere worked out from how air scatters sunlight ([`Atmosphere`]), a
//! photographed sky ([`Hdri`]), and the hour that moves the sun across either ([`TimeOfDay`]).
//!
//! The physics is Hillaire's "A Scalable and Production Ready Sky and Atmosphere Rendering
//! Technique" (EGSR 2020), worked out on the CPU: the renderer draws the sky it gives, and the
//! simulation colours the sunlight that has come through it, so the two always agree.

use crate::component::Component;
use crate::exact;
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_one(v: &f32) -> bool {
    *v == 1.0
}

/// A real sky (`Environment::atmosphere`): blue overhead and pale at the horizon by day, red at
/// sunset, dark at night, from where the sun stands. It takes the place of `sky_zenith`,
/// `sky_horizon` and `sky_band`, lights the scene from every side (`ambient_intensity` 1 is the
/// true balance with the sun), shows in reflections, and tints what is far away.
/// `Environment::ground` is the colour of the land below the horizon.
///
/// The sun is the world's directional light. Put a [`TimeOfDay`] on that light and it takes its
/// place, colour and strength from the hour; without one the sky follows wherever the light points.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Atmosphere {
    /// The sunlight above the air, in the units of `Light::intensity`: the whole sky's brightness
    /// goes with it. 4 suits an exposure of 1; the real one is 128 (thousand lux).
    pub sun: f32,
    /// How hazy the air is: 0 mountain-clear, 1 (default) a fine day, 5 a milky one.
    #[serde(skip_serializing_if = "is_one")]
    pub haze: f32,
    /// How much air there is: 1 the Earth's. Less gives a dark thin sky, more a thick one.
    #[serde(skip_serializing_if = "is_one")]
    pub air: f32,
    /// How high the scene lies, in metres above the sea.
    #[serde(skip_serializing_if = "is_zero")]
    pub altitude: f32,
    /// How strongly distance fades into the sky's colour (aerial perspective): 1 is real air,
    /// where hills begin to pale after a few kilometres. A small world wants 5 to 30 to look large.
    #[serde(skip_serializing_if = "is_one")]
    pub aerial: f32,
    /// How bright the stars are, 0 to about 1. They show once the sky is dark enough.
    #[serde(skip_serializing_if = "is_zero")]
    pub stars: f32,
    /// Toward the sun, when the world's directional light isn't it: a moonlit night whose sun has
    /// just set. ([`TimeOfDay`] sees to its own.)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sun_dir: Option<[f32; 3]>,
}

impl Default for Atmosphere {
    fn default() -> Self {
        Atmosphere { sun: 4.0, haze: 1.0, air: 1.0, altitude: 0.0, aerial: 1.0, stars: 0.0, sun_dir: None }
    }
}

/// A photographed sky (`Environment::hdri`): the whole surroundings in one picture that keeps its
/// full brightness. It is the backdrop, the ambient light from every side and the reflections. The
/// sun in it lights nothing sharply, so for crisp shadows add a directional light from the same
/// side and set its `disc` to 0.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Hdri {
    /// A `.hdr` panorama (equirectangular, project path).
    pub asset: String,
    /// Turns the sky about the vertical, in degrees.
    #[serde(skip_serializing_if = "is_zero")]
    pub turn_deg: f32,
    /// Multiplies its light.
    pub intensity: f32,
}

impl Default for Hdri {
    fn default() -> Self {
        Hdri { asset: String::new(), turn_deg: 0.0, intensity: 1.0 }
    }
}

/// The hour of the day, on the world's directional light. The simulation turns the light to where
/// the sun stands at that hour, day and latitude, and gives it the colour and strength of
/// sunlight that has come through the `Environment::atmosphere` (or a clear one, if there is
/// none): white at noon, orange on the horizon. Once the sun has set the same light becomes a full
/// moon, across the sky from it.
///
/// Set `hours_per_second` to let the day pass, or patch `hour` for a scene that stands still.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct TimeOfDay {
    /// 0 to 24, by the sun: it is highest at 12.
    pub hour: f32,
    /// How many hours pass in a second of play. 0 stands still; 0.02 is a day in 20 minutes.
    pub hours_per_second: f32,
    /// What of the hour is too fine for `hour` to hold (written by the sim), so that a day as slow
    /// as the real one still passes.
    #[serde(skip_serializing_if = "is_zero")]
    pub carry: f32,
    /// Degrees north of the equator (negative south).
    pub latitude_deg: f32,
    /// The day of the year, 1 to 365: 172 midsummer in the north, 355 midwinter.
    pub day: f32,
    /// Which way north is, in degrees about y from -Z.
    #[serde(skip_serializing_if = "is_zero")]
    pub north_deg: f32,
    /// The moon's strength, in the units of `Light::intensity`. The real one is about
    /// 1/400000 of the sun; this is a night one can see by.
    pub moonlight: f32,
}

/// What a [`TimeOfDay`] makes of its light at its hour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Daylight {
    /// Toward the sun, above the horizon or below it.
    pub to_sun: Vec3,
    /// Toward what shines: the sun, or once it has set the moon.
    pub to_light: Vec3,
    pub color: Vec3,
    /// How strongly the moon shines above the air (0 by day): it lights the sky as the sun does.
    pub moon: f32,
    /// In the units of `Light::intensity`. Never quite 0: between the sun's setting and the
    /// moon's coming out it is still the world's sun.
    pub intensity: f32,
}

impl Component for TimeOfDay {
    const NAME: &'static str = "TimeOfDay";
}

impl Default for TimeOfDay {
    fn default() -> Self {
        TimeOfDay {
            hour: 10.0,
            hours_per_second: 0.0,
            carry: 0.0,
            latitude_deg: 45.0,
            day: 172.0,
            north_deg: 0.0,
            moonlight: 0.3,
        }
    }
}

impl TimeOfDay {
    /// Moves the clock on by `dt` seconds of play.
    pub fn pass(&mut self, dt: f32) {
        let step = self.hours_per_second as f64 * dt as f64;
        let now = (self.hour as f64 + self.carry as f64 + step).rem_euclid(24.0);
        self.hour = now as f32;
        self.carry = (now - self.hour as f64) as f32;
    }

    /// The light at this hour, for a sun of strength `sun` above the air `air`.
    pub fn light(&self, sun: f32, air: &Air) -> Daylight {
        let to_sun = self.sun_dir();
        let day = air.sunlight(to_sun) * sun;
        // The moon comes out as the last of the dusk goes.
        let dark = ((-to_sun.y - 0.03) / 0.1).clamp(0.0, 1.0);
        let night = air.sunlight(-to_sun) * Vec3::new(0.78, 0.88, 1.0) * self.moonlight * dark;
        let (to_light, c) = if dark > 0.0 { (-to_sun, night) } else { (to_sun, day) };
        let intensity = c.max_element().max(1e-4);
        Daylight {
            to_sun,
            to_light,
            color: (c / intensity).max(Vec3::splat(1e-3)),
            intensity,
            moon: self.moonlight * dark,
        }
    }

    /// Which way a light that shines from `to_light` is turned.
    pub fn rotation(to_light: Vec3) -> Quat {
        crate::look_rotation(-to_light, if to_light.y.abs() > 0.999 { Vec3::Z } else { Vec3::Y })
    }

    /// Toward the sun.
    pub fn sun_dir(&self) -> Vec3 {
        let tilt = -23.44f32.to_radians() * exact::cos(TAU * (self.day + 10.0) / 365.0);
        let turn = (self.hour - 12.0) * PI / 12.0;
        let lat = self.latitude_deg.to_radians();
        let up = exact::sin(lat) * exact::sin(tilt) + exact::cos(lat) * exact::cos(tilt) * exact::cos(turn);
        let north = exact::cos(lat) * exact::sin(tilt) - exact::sin(lat) * exact::cos(tilt) * exact::cos(turn);
        let east = -exact::cos(tilt) * exact::sin(turn);
        Quat::from_rotation_y(self.north_deg.to_radians()) * Vec3::new(east, up, -north).normalize()
    }
}

/// Metres from the Earth's centre to its surface and to the top of the air.
const GROUND: f32 = 6_360_000.0;
const TOP: f32 = 6_460_000.0;
/// Scattering a metre at sea level: by air (Rayleigh) and by haze (Mie), and what ozone takes.
const AIR: Vec3 = Vec3::new(5.802e-6, 13.558e-6, 33.1e-6);
const HAZE: f32 = 3.996e-6;
const HAZE_LOSS: f32 = 4.44e-6;
const OZONE: Vec3 = Vec3::new(0.650e-6, 1.881e-6, 0.085e-6);
/// How far forward haze throws light.
const HAZE_G: f32 = 0.8;

const T_MU: usize = 128;
const T_H: usize = 24;
const M_MU: usize = 24;
const M_H: usize = 8;

/// An [`Atmosphere`] worked out: how much sunlight reaches each height, and how much light has
/// already bounced about there. Made once for a set of `haze`, `air` and `altitude`; the sun may
/// then stand anywhere.
pub struct Air {
    haze: f32,
    air: f32,
    eye: f32,
    through: Vec<Vec3>,
    bounced: Vec<Vec3>,
}

/// How far a ray from radius `r` with the cosine `mu` to the vertical goes to a sphere of radius
/// `to`, from inside it.
fn out_of(r: f32, mu: f32, to: f32) -> f32 {
    (-r * mu + (r * r * (mu * mu - 1.0) + to * to).max(0.0).sqrt()).max(0.0)
}

/// Where such a ray meets the ground, if it does.
fn to_ground(r: f32, mu: f32) -> Option<f32> {
    let d = r * r * (mu * mu - 1.0) + GROUND * GROUND;
    (mu < 0.0 && d >= 0.0).then(|| (-r * mu - d.sqrt()).max(0.0))
}

/// Reads a table of `w` by `h` smoothly at (x, y), each 0..1.
fn table(t: &[Vec3], w: usize, h: usize, x: f32, y: f32) -> Vec3 {
    let (x, y) = (x.clamp(0.0, 1.0) * (w - 1) as f32, y.clamp(0.0, 1.0) * (h - 1) as f32);
    let (i, j) = ((x as usize).min(w - 2), (y as usize).min(h - 2));
    let (fx, fy) = (x - i as f32, y - j as f32);
    let at = |i: usize, j: usize| t[j * w + i];
    at(i, j).lerp(at(i + 1, j), fx).lerp(at(i, j + 1).lerp(at(i + 1, j + 1), fx), fy)
}

/// Tables hold more of the sky near the horizon, where it changes fastest.
fn mu_to_x(mu: f32) -> f32 {
    0.5 + 0.5 * mu.signum() * mu.abs().sqrt()
}
fn x_to_mu(x: f32) -> f32 {
    let s = x * 2.0 - 1.0;
    s.signum() * s * s
}

impl Air {
    pub fn new(a: &Atmosphere) -> Air {
        let mut air = Air {
            haze: a.haze.max(0.0),
            air: a.air.max(0.0),
            eye: GROUND + a.altitude.clamp(0.0, 60_000.0) + 2.0,
            through: Vec::new(),
            bounced: Vec::new(),
        };
        let height = |j: usize, n: usize| GROUND + (TOP - GROUND) * (j as f32 / (n - 1) as f32).powi(2);
        let mut through = Vec::with_capacity(T_MU * T_H);
        for j in 0..T_H {
            for i in 0..T_MU {
                through.push(air.march_through(height(j, T_H), x_to_mu(i as f32 / (T_MU - 1) as f32)));
            }
        }
        air.through = through;
        let mut bounced = Vec::with_capacity(M_MU * M_H);
        for j in 0..M_H {
            for i in 0..M_MU {
                bounced.push(air.march_bounced(height(j, M_H).min(TOP - 1.0), x_to_mu(i as f32 / (M_MU - 1) as f32)));
            }
        }
        air.bounced = bounced;
        air
    }

    /// What the air at radius `r` does over a metre: scatters (by air, by haze) and takes away.
    fn at(&self, r: f32) -> (Vec3, f32, Vec3) {
        let h = (r - GROUND).max(0.0);
        let rayleigh = AIR * self.air * exact::exp(-h / 8000.0);
        let thick = self.haze * exact::exp(-h / 1200.0);
        let ozone = OZONE * self.air * (1.0 - (h - 25_000.0).abs() / 15_000.0).max(0.0);
        (rayleigh, HAZE * thick, rayleigh + HAZE_LOSS * thick + ozone)
    }

    fn march_through(&self, r: f32, mu: f32) -> Vec3 {
        if to_ground(r, mu).is_some() {
            return Vec3::ZERO;
        }
        const STEPS: usize = 40;
        let len = out_of(r, mu, TOP);
        let mut depth = Vec3::ZERO;
        let mut from = 0.0;
        for k in 0..STEPS {
            // Finer near the start, where the air is thickest.
            let to = len * ((k + 1) as f32 / STEPS as f32).powi(2);
            let t = (from + to) * 0.5;
            depth += self.at((r * r + t * t + 2.0 * r * mu * t).sqrt()).2 * (to - from);
            from = to;
        }
        (-depth).exp()
    }

    /// The share of sunlight that reaches radius `r` with the sun at cosine `mu` to the vertical.
    fn sun_at(&self, r: f32, mu: f32) -> Vec3 {
        table(&self.through, T_MU, T_H, mu_to_x(mu), ((r - GROUND).max(0.0) / (TOP - GROUND)).sqrt())
    }

    /// The share of each colour of sunlight that comes through the air to the scene, from a sun
    /// toward `to_sun`. Its edge sinks smoothly as it sets.
    pub fn sunlight(&self, to_sun: Vec3) -> Vec3 {
        let mu = to_sun.y;
        // Half a degree of sun, seen edge on as it sets.
        let up = ((mu + 0.0046) / 0.0092).clamp(0.0, 1.0);
        self.sun_at(self.eye, mu.max(0.0005)) * up
    }

    /// Light that has bounced more than once, for a sun of 1 (Hillaire's psi).
    fn march_bounced(&self, r: f32, mu_sun: f32) -> Vec3 {
        const DIRS: usize = 48;
        const STEPS: usize = 16;
        let to_sun = Vec3::new((1.0 - mu_sun * mu_sun).max(0.0).sqrt(), mu_sun, 0.0);
        let (mut light, mut share) = (Vec3::ZERO, Vec3::ZERO);
        for i in 0..DIRS {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / DIRS as f32;
            let turn = i as f32 * 2.399_963;
            let flat = (1.0 - y * y).sqrt();
            let d = Vec3::new(flat * exact::cos(turn), y, flat * exact::sin(turn));
            let ground = to_ground(r, d.y);
            let len = ground.unwrap_or_else(|| out_of(r, d.y, TOP));
            let step = len / STEPS as f32;
            let mut seen = Vec3::ONE;
            for k in 0..STEPS {
                let p = Vec3::Y * r + d * step * (k as f32 + 0.5);
                let rp = p.length();
                let (rayleigh, mie, loss) = self.at(rp);
                let scatter = rayleigh + mie;
                let dim = (-loss * step).exp();
                let gathered = (Vec3::ONE - dim) / loss.max(Vec3::splat(1e-12)) * seen;
                light += scatter * gathered * self.sun_at(rp, p.dot(to_sun) / rp) / (4.0 * PI);
                share += scatter * gathered;
                seen *= dim;
            }
            if ground.is_some() {
                let p = Vec3::Y * r + d * len;
                let mu = p.normalize().dot(to_sun);
                light += seen * self.sun_at(GROUND, mu) * mu.max(0.0) * 0.3 / PI;
            }
        }
        let n = DIRS as f32;
        (light / n) / (Vec3::ONE - (share / n).min(Vec3::splat(0.95)))
    }

    /// The sky's light from direction `d` (at or above the horizon) for a sun of 1 toward `to_sun`.
    pub fn sky(&self, d: Vec3, to_sun: Vec3) -> Vec3 {
        const STEPS: usize = 24;
        let mu = d.y.max(0.0);
        let len = out_of(self.eye, mu, TOP);
        let c = d.dot(to_sun);
        let by_air = 3.0 / (16.0 * PI) * (1.0 + c * c);
        let g = HAZE_G;
        // Cornette and Shanks's phase, which keeps some light coming back toward the sun.
        let by_haze = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + c * c)
            / ((2.0 + g * g) * exact::powf((1.0 + g * g - 2.0 * g * c).max(1e-4), 1.5));
        let d = Vec3::new(d.x, mu, d.z).normalize_or(Vec3::Y);
        let (mut light, mut seen, mut from) = (Vec3::ZERO, Vec3::ONE, 0.0);
        for k in 0..STEPS {
            let to = len * ((k + 1) as f32 / STEPS as f32).powi(2);
            let (t, step) = ((from + to) * 0.5, to - from);
            from = to;
            let p = Vec3::Y * self.eye + d * t;
            let r = p.length();
            let (rayleigh, mie, loss) = self.at(r);
            let mu_sun = p.dot(to_sun) / r;
            let more =
                table(&self.bounced, M_MU, M_H, mu_to_x(mu_sun), ((r - GROUND).max(0.0) / (TOP - GROUND)).sqrt());
            let source = self.sun_at(r, mu_sun) * (rayleigh * by_air + mie * by_haze) + more * (rayleigh + mie);
            let dim = (-loss * step).exp();
            light += seen * source * (Vec3::ONE - dim) / loss.max(Vec3::splat(1e-12));
            seen *= dim;
        }
        light
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sun(deg: f32) -> Vec3 {
        let r = deg.to_radians();
        Vec3::new(r.cos(), r.sin(), 0.0)
    }

    #[test]
    fn the_sky_is_blue_by_day_red_at_sunset_and_dark_at_night() {
        let air = Air::new(&Atmosphere::default());
        let noon = air.sky(Vec3::Y, sun(60.0));
        assert!(noon.z > noon.y && noon.y > noon.x && noon.z > 2.0 * noon.x, "{noon}");
        // Toward the setting sun, low down.
        let west = air.sky(Vec3::new(1.0, 0.03, 0.0).normalize(), sun(0.5));
        assert!(west.x > west.y && west.y > west.z, "{west}");
        let night = air.sky(Vec3::Y, sun(-18.0));
        assert!(night.max_element() < noon.max_element() * 1e-3, "{night}");
        // The horizon is paler and brighter than overhead.
        let horizon = air.sky(Vec3::new(0.0, 0.05, 1.0).normalize(), sun(60.0));
        assert!(horizon.y > noon.y && horizon.z / horizon.x < noon.z / noon.x, "{horizon}");
    }

    #[test]
    fn a_low_sun_reddens_and_a_set_one_gives_nothing() {
        let air = Air::new(&Atmosphere::default());
        let (high, low) = (air.sunlight(sun(70.0)), air.sunlight(sun(3.0)));
        assert!(high.x > 0.8 && high.z > 0.6, "{high}");
        assert!(low.x > 2.0 * low.z && low.x < high.x, "{low}");
        assert_eq!(air.sunlight(sun(-1.0)), Vec3::ZERO);
    }

    #[test]
    fn a_day_as_slow_as_the_real_one_passes_at_its_own_speed() {
        for (from, speed) in [(17.0, 1.0 / 3600.0), (23.99, 1e-5), (3.0, 0.5)] {
            let mut day = TimeOfDay { hour: from, hours_per_second: speed, ..Default::default() };
            for _ in 0..60 * 600 {
                day.pass(1.0 / 60.0);
            }
            let want = (from as f64 + speed as f64 * 600.0).rem_euclid(24.0);
            assert!((day.hour as f64 - want).abs() < 1e-3, "{} for {want}", day.hour);
        }
    }

    #[test]
    fn the_sun_rises_in_the_east_and_is_highest_at_noon_in_the_south() {
        let at = |hour| TimeOfDay { hour, ..Default::default() }.sun_dir();
        // -Z is north and +X east.
        assert!(at(6.0).x > 0.5 && at(18.0).x < -0.5);
        let noon = at(12.0);
        assert!(noon.z > 0.0 && noon.x.abs() < 1e-3);
        // 45 degrees north at midsummer: 68.4 degrees high.
        assert!((noon.y.asin().to_degrees() - 68.4).abs() < 0.2, "{}", noon.y.asin().to_degrees());
        assert!(at(0.0).y < 0.0);
    }
}
