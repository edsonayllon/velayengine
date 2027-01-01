//! What kept.rs does, in a browser: nothing. It keeps what it compiled by itself, and has no folder to hold a list.

/// The name of the list of pipelines in an exported game, which the web leaves aside.
pub const PIPELINES: &str = "pipelines.json";

pub(crate) fn store(_: &wgpu::Device) -> Option<wgpu::PipelineCache> {
    None
}
