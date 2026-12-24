//! The camera's film and glass: how a finished frame's light becomes a picture ([`Film`]), and a
//! camera described the way a photographer would ([`Cine`]).

use serde::{Deserialize, Serialize};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_one(v: &f32) -> bool {
    *v == 1.0
}

/// How scene light, which has no upper limit, is brought into what a screen can show.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToneCurve {
    /// Khronos PBR Neutral: colours stay as they were painted up to the highlights.
    #[default]
    Neutral,
    /// The film industry's ACES fit: strong contrast, saturated, highlights burn to white.
    Aces,
    /// AgX: gentle contrast, and very bright colours pale out the way they do on film instead of
    /// clipping to a flat primary. The safest with strong coloured lights.
    Agx,
    /// A classic filmic curve (Hejl and Burgess-Dawson): lifted toe, soft shoulder.
    Filmic,
    /// No curve: light above 1 clips. For flat graphics that must keep their exact colours.
    Linear,
}

/// Sets the exposure from how bright the picture is, as an eye or a camera does: walk out of a
/// cave and the daylight is blinding for a moment, then settles. It multiplies
/// `Environment::exposure`, which then says how bright the result should be.
///
/// It adapts over the world's clock, so a captured frame of a world that isn't running is shown
/// already adapted.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AutoExposure {
    /// The least and most it multiplies the light by. Narrow it to keep a night dark.
    pub min: f32,
    /// See `min`.
    pub max: f32,
    /// How quickly it adapts: about how many times over in a second.
    pub speed: f32,
    /// The brightness (linear, 0 to 1) the picture's average is brought to.
    pub key: f32,
}

impl Default for AutoExposure {
    fn default() -> Self {
        AutoExposure { min: 0.1, max: 8.0, speed: 1.5, key: 0.18 }
    }
}

/// The film a frame is shot on and the lens it is shot through (`Environment::film`). Each part
/// is off by default, and a frame that uses none of them costs nothing for having them.
///
/// Everything here works on the finished image, so meshes, splats, particles and the sky all get
/// it; sprites and screen UI are drawn after it and stay exact. In a headset the lens parts
/// (`fringe`, `distortion`, `flare`, `streak`) are left out: they'd fight the headset's own lenses.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Film {
    pub tone: ToneCurve,
    /// A colour lookup table, a `.cube` file (project path) as colour grading programs export
    /// them. It is applied to the display colour, after the tone curve and before `grade`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub lut: String,
    /// How much of `lut` shows, 0 to 1.
    #[serde(skip_serializing_if = "is_one")]
    pub lut_amount: f32,
    /// Exposure that adapts to the picture. None (the default): `Environment::exposure` alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_exposure: Option<AutoExposure>,
    /// Exposes each part of the picture a little for itself, 0 to 1, as a painter or a developed raw photo
    /// does: a dark room keeps its corners and the street outside its window isn't burnt out. It evens
    /// out broad light and shade and leaves fine detail its contrast. 0.3 to 0.5 looks natural.
    #[serde(skip_serializing_if = "is_zero")]
    pub local_exposure: f32,
    /// Film grain, 0 to 1, strongest in the midtones. 0.15 is a fine stock, 0.5 a gritty one. It
    /// changes with the world's clock.
    #[serde(skip_serializing_if = "is_zero")]
    pub grain: f32,
    /// Sharpens fine detail, 0 to 1, without halos on hard edges. 0.3 to 0.5 brings back what
    /// `render_scale` below 1 softens.
    #[serde(skip_serializing_if = "is_zero")]
    pub sharpen: f32,
    /// Colour fringes toward the corners (chromatic aberration), as a share of the picture's
    /// height at the corner: 0.002 is a good lens, 0.01 a cheap or broken one.
    #[serde(skip_serializing_if = "is_zero")]
    pub fringe: f32,
    /// Bends straight lines: above 0 bulges them outward (barrel, a wide lens), below 0 pinches
    /// them in (pincushion, a long one). 0.05 to 0.2; the picture is scaled to fill the frame.
    /// Picking and pinned UI don't follow it, so keep it small where people point at things.
    #[serde(skip_serializing_if = "is_zero")]
    pub distortion: f32,
    /// Ghosts and a halo that a bright light throws across the lens, 0 to 1.
    #[serde(skip_serializing_if = "is_zero")]
    pub flare: f32,
    /// Horizontal streaks from bright lights, as an anamorphic lens gives, 0 to 1.
    #[serde(skip_serializing_if = "is_zero")]
    pub streak: f32,
    /// The streaks' colour, linear RGB.
    #[serde(skip_serializing_if = "is_streak_blue")]
    pub streak_color: [f32; 3],
    /// How bright (linear, before exposure) light has to be to flare or streak.
    #[serde(skip_serializing_if = "is_flare_from")]
    pub flare_from: f32,
}

const STREAK_BLUE: [f32; 3] = [0.35, 0.6, 1.0];
const FLARE_FROM: f32 = 2.0;

fn is_streak_blue(c: &[f32; 3]) -> bool {
    *c == STREAK_BLUE
}
fn is_flare_from(v: &f32) -> bool {
    *v == FLARE_FROM
}

impl Default for Film {
    fn default() -> Self {
        Film {
            tone: ToneCurve::Neutral,
            lut: String::new(),
            lut_amount: 1.0,
            auto_exposure: None,
            local_exposure: 0.0,
            grain: 0.0,
            sharpen: 0.0,
            fringe: 0.0,
            distortion: 0.0,
            flare: 0.0,
            streak: 0.0,
            streak_color: STREAK_BLUE,
            flare_from: FLARE_FROM,
        }
    }
}

impl Film {
    /// Whether this film changes nothing, so a frame can take the plain path.
    pub fn is_plain(&self) -> bool {
        self.tone == ToneCurve::Neutral
            && (self.lut.is_empty() || self.lut_amount <= 0.0)
            && self.auto_exposure.is_none()
            && self.local_exposure <= 0.0
            && self.grain <= 0.0
            && self.sharpen <= 0.0
            && self.fringe <= 0.0
            && self.distortion == 0.0
            && self.flare <= 0.0
            && self.streak <= 0.0
    }

    pub(crate) fn is_default(&self) -> bool {
        *self == Film::default()
    }
}

/// How many nits (or lux) one unit of the engine's light stands for, where a light or a camera is
/// given in real units. An ordinary scene (a sun of 3, an exposure of 1) never needs it.
pub const UNIT_NITS: f32 = 1000.0;

/// A camera described as a photographer would (`Camera::cine`): its focal length and sensor give
/// the field of view, its aperture and focus the depth of field, and its aperture, shutter and
/// ISO the exposure. It then takes the place of `Camera::fov_y_deg`, of `depth_of_field`'s `blur`
/// and `distance`, and (with `expose`) of `Environment::exposure`'s absolute level.
///
/// With `expose` on, light the scene in real units (`Light::unit`): a noon sun is 100 000 lux and
/// wants about f/16, 1/125 s and ISO 100; a lit room is 100 to 500 lux and wants f/2.8, 1/50 s and
/// ISO 800.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Cine {
    /// Focal length in millimetres: 18 wide, 35 natural, 85 a portrait, 200 a telephoto.
    pub focal_mm: f32,
    /// The sensor's height in millimetres: 24 full frame, 18.7 Super 35, 13 Micro Four Thirds.
    pub sensor_mm: f32,
    /// The f-number: small opens the lens (more light, a shallower focus).
    pub aperture: f32,
    /// How long the shutter is open, in seconds.
    pub shutter: f32,
    pub iso: f32,
    /// How far away the lens is focused, in metres. 0 focuses nowhere: everything is sharp.
    pub focus: f32,
    /// Expose the picture by the aperture, shutter and ISO.
    pub expose: bool,
}

impl Default for Cine {
    fn default() -> Self {
        Cine {
            focal_mm: 35.0,
            sensor_mm: 24.0,
            aperture: 2.8,
            shutter: 1.0 / 50.0,
            iso: 100.0,
            focus: 0.0,
            expose: false,
        }
    }
}

impl Cine {
    /// The vertical field of view, in degrees.
    pub fn fov_y_deg(&self) -> f32 {
        (2.0 * (self.sensor_mm.max(0.1) * 0.5 / self.focal_mm.max(0.1)).atan()).to_degrees()
    }

    /// The exposure value at ISO 100 these settings are right for: 15 full sun, 7 a lit room.
    pub fn ev100(&self) -> f32 {
        let n = self.aperture.max(0.1);
        (n * n / self.shutter.max(1e-6) * 100.0 / self.iso.max(1.0)).log2()
    }

    /// What the scene's light is multiplied by before the tone curve.
    pub fn exposure(&self) -> f32 {
        exposure_from_ev100(self.ev100())
    }

    /// How wide the lens spreads a point at the horizon, as a share of the picture's height: the
    /// circle of confusion `f² / (N (s - f))`, which is what `DepthOfField::blur` measures.
    pub fn blur(&self) -> f32 {
        let (f, s) = (self.focal_mm.max(0.1), self.focus * 1000.0);
        if self.focus <= 0.0 || s <= f * 1.01 {
            return 0.0;
        }
        f * f / (self.aperture.max(0.1) * (s - f)) / self.sensor_mm.max(0.1)
    }
}

/// The multiplier for an exposure value at ISO 100, in the engine's units ([`UNIT_NITS`]): the
/// saturation-based speed, by which 1.2 x 2^EV nits just reaches white.
pub fn exposure_from_ev100(ev100: f32) -> f32 {
    UNIT_NITS / (1.2 * ev100.exp2())
}

/// The colour of a black body at `kelvin`, linear sRGB with a luminance of 1: 1900 a candle, 2700
/// a warm bulb, 4000 an office, 5500 noon, 6500 white, 10000 open shade. Colours outside sRGB are
/// clipped to it.
pub fn kelvin_rgb(kelvin: f32) -> [f32; 3] {
    // Krystek's fit (1985) for the Planckian locus in CIE 1960 (u, v), good from 1000 K to 15000 K.
    let t = kelvin.clamp(1000.0, 15000.0);
    let u =
        (0.860_117_76 + 1.541_182_5e-4 * t + 1.286_412e-7 * t * t) / (1.0 + 8.424_202e-4 * t + 7.081_451_6e-7 * t * t);
    let v = (0.317_398_73 + 4.228_062_5e-5 * t + 4.204_816_9e-8 * t * t)
        / (1.0 - 2.897_418_2e-5 * t + 1.614_560_5e-7 * t * t);
    let d = 2.0 * u - 8.0 * v + 4.0;
    let (x, y) = (3.0 * u / d, 2.0 * v / d);
    let (big_x, big_z) = (x / y, (1.0 - x - y) / y);
    let rgb = [
        3.240_454_2 * big_x - 1.537_138_5 - 0.498_531_4 * big_z,
        -0.969_266 * big_x + 1.876_010_8 + 0.041_556 * big_z,
        0.055_643_4 * big_x - 0.204_025_9 + 1.057_225_2 * big_z,
    ]
    .map(|c: f32| c.max(0.0));
    let lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    rgb.map(|c| c / lum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cine_camera_agrees_with_the_photographers_tables() {
        // Sunny 16: f/16 at 1/125 s and ISO 100 is EV 15.
        let sunny = Cine { aperture: 16.0, shutter: 1.0 / 125.0, ..Default::default() };
        assert!((sunny.ev100() - 15.0).abs() < 0.05, "{}", sunny.ev100());
        // A stop of ISO is a stop of exposure.
        let faster = Cine { iso: 200.0, ..sunny };
        assert!((faster.exposure() / sunny.exposure() - 2.0).abs() < 1e-3);
        // Full frame, 50 mm: 27 degrees tall.
        assert!((Cine { focal_mm: 50.0, ..Default::default() }.fov_y_deg() - 26.99).abs() < 0.02);
        // An 18 % grey card in noon sun comes out near middle grey.
        let grey = 100_000.0 / UNIT_NITS * 0.18 / std::f32::consts::PI * sunny.exposure();
        assert!((0.1..0.25).contains(&grey), "{grey}");
    }

    #[test]
    fn a_wide_open_long_lens_blurs_more() {
        let at = |focal_mm, aperture| Cine { focal_mm, aperture, focus: 3.0, ..Default::default() }.blur();
        assert!(at(85.0, 1.4) > at(85.0, 8.0) && at(85.0, 2.8) > at(35.0, 2.8));
        assert_eq!(Cine::default().blur(), 0.0, "an unfocused camera keeps everything sharp");
    }

    #[test]
    fn colour_temperature_runs_from_orange_through_white_to_blue() {
        let (warm, white, cool) = (kelvin_rgb(2700.0), kelvin_rgb(6500.0), kelvin_rgb(12000.0));
        assert!(warm[0] > warm[1] && warm[1] > warm[2], "{warm:?}");
        assert!(white.iter().all(|c| (c - 1.0).abs() < 0.06), "{white:?}");
        assert!(cool[2] > cool[0], "{cool:?}");
    }
}
