//! Velay's renderer, on wgpu (Metal, Vulkan, DX12 and WebGPU).
//!
//! The same [`Renderer`] draws into a window for people and into an offscreen texture for agents
//! ([`Renderer::capture`]), so what an agent sees is exactly what ships.

mod asked;
mod assets;
mod blue;
mod cast;
mod cull;
mod decals;
mod dof;
mod fields;
mod film;
mod fine;
mod fine_edges;
mod flight;
mod fog;
mod gas;
mod glance;
mod glass;
mod gpu;
mod hits;
mod ibl;
#[cfg_attr(target_arch = "wasm32", path = "kept_web.rs")]
pub mod kept;
mod ktx2;
mod land;
mod lightmap;
mod limbs;
mod live;
mod lod;
mod masks;
mod mirrors;
mod mist;
mod models;
mod mosaic;
mod mosaic_file;
mod motion;
mod near;
mod over;
mod pages;
mod particles;
mod path;
mod plots;
mod post;
mod probes;
mod renderer;
mod resources;
mod rt;
mod sea;
mod shadow;
mod shafts;
mod skin;
mod sky_image;
mod splat;
mod ssao;
mod streaming;
mod swing;
mod timing;
mod ui;
mod view;
mod water;
mod weather;

pub use gpu::Gpu;
pub use lightmap::{LightMapFile, bake_maps};
pub use mirrors::MirrorCube;
pub use mosaic_file::{MOSAIC, Mosaic, Sheets, cut as cut_picture};
pub use path::{TraceSettings, Traced, trace};
pub use probes::{BakeSettings, ProbeGrid, bake as bake_probes};
pub use renderer::{DebugView, FrameStats, IdBuffer, PixelStats, Renderer};
pub use timing::{GpuTimes, StageTime};
pub use ui::UI_HEIGHT;
pub use view::View;
pub use wgpu;
