//! What warm.rs does, in a browser: nothing. One thread does all its work, and the game's first picture would wait.

use super::{LeanKey, Renderer};
use crate::Gpu;

pub(super) struct Warming;
pub(super) struct Drawn;

impl Drawn {
    pub fn with(&mut self, _: LeanKey) {}
    pub fn write(&mut self, _: bool) {}
}

impl Renderer {
    /// Makes nothing ahead of time here: each pipeline is made when it is first drawn with.
    pub fn warm(&mut self, _: &Gpu, _: &std::path::Path, _: Option<wgpu::TextureFormat>) -> usize {
        0
    }

    /// How many pipelines are being made ahead of time: none here.
    pub fn warming(&self) -> usize {
        self.warming.iter().count()
    }

    pub(super) fn start_warm(&mut self, _: &Gpu) {}

    pub(super) fn take_warm(&mut self, _: &mut Vec<LeanKey>) {}
}
