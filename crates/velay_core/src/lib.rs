//! Velay's world model.
//!
//! A game is data plus systems. The data is a [`World`] of entities and components. Every
//! change an agent makes goes through an [`Op`]: ops are typed, atomic, serializable and
//! appended to an [`OpLog`], so any world can be replayed, diffed, branched and merged.
//!
//! Components are either registered Rust types (fast, typed, with a JSON schema) or
//! dynamic JSON components (any name the engine hasn't seen, stored as JSON). Dynamic
//! components let an agent attach game data without writing or compiling Rust.

pub mod approve;
pub mod builtin;
pub mod cloth;
pub mod component;
pub mod decal;
pub mod effects;
pub mod entity;
pub mod exact;
pub mod ext;
pub mod film;
pub mod flow;
pub mod fog;
pub mod game;
pub mod hand;
pub mod heights;
pub mod history;
pub mod kept;
pub mod land;
pub mod layout;
pub mod mesh;
pub mod noise;
pub mod oplog;
pub mod ops;
pub mod raise;
pub mod scatter;
pub mod schedule;
mod seen;
pub mod sky;
pub mod spline;
pub mod storage;
pub mod surface;
pub mod time;
pub mod trim;
pub mod water;
pub mod weather;
pub mod world;

pub mod language;

pub use approve::{Approved, ApprovedLock, LockViolation, Override};
pub use builtin::*;
pub use cloth::{Cloth, Pinned, laid_out_at_first};
pub use component::{Component, ComponentInfo};
pub use decal::{Decal, DecalShape};
pub use effects::{LifeKey, ParticleFloor, ParticlePicture, Pull, Split, Swirl, Trail, throws_solids};
pub use entity::{EntityId, EntityRef};
pub use ext::{ExtContext, Extension, ToolDef};
pub use film::{AutoExposure, Cine, Film, ToneCurve, UNIT_NITS, exposure_from_ev100, kelvin_rgb};
pub use flow::{Liquid, LiquidState, Pour, Smoke, SmokeSource, SmokeState};
pub use fog::{FogShape, FogVolume, LitFog};
pub use game::{
    AssetRoot, Coming, Game, HeadPose, HostRequest, HostState, Input, Pointer, PointerKind, PointerPhase, PointerQueue,
    PointerRay, Scenario, XrHand, XrJoint, XrPose, input_runs, is_web_url,
};
pub use history::{CodeSnapshot, Step};
pub use land::{Ground, Hills, Paint, Stroke, StrokeTool, Terrain, ground, terrain_named};
pub use layout::{FromLayout, Layout, LayoutStep};
pub use oplog::{Branch, MergeConflict, MergeReport, OpLog};
pub use ops::{Op, OpError, OpOutcome};
pub use raise::Displace;
pub use scatter::{Scatter, scattered};
pub use schedule::{Schedule, Span, System, span};
pub use seen::{Billboard, Card, DrawDistance, Impostor, Shown, Viewer, draw_ranges};
pub use sky::{Air, Atmosphere, Daylight, Hdri, TimeOfDay};
pub use spline::{Line, MiddleLine, Road, RoadLines, Spline, place_of, road};
pub use surface::{Cover, Eye, Glass, Relief, Surface, Wear};
pub use time::Time;
pub use trim::Trim;
pub use water::{WaterBody, Waves};
pub use weather::{Conditions, Weather};
pub use world::{World, WorldSnapshot, stderr_line};

pub use language::{Language, LanguageTag, UiTranslate};

pub use glam;
pub use schemars;
pub use serde;
pub use serde_json;
