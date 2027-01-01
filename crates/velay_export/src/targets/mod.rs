//! One builder per platform family.

pub(crate) mod android;
mod apple;
mod desktop;
mod play;
mod web;
mod xcode;

use crate::{Ctx, ExportReport, Target};
use anyhow::Result;

/// Builds `ctx.target`.
pub(crate) fn build(ctx: &Ctx) -> Result<ExportReport> {
    eprintln!("velay export {} → {}", ctx.target, ctx.out.display());
    match ctx.target {
        Target::MacOs => apple::macos(ctx),
        Target::Ios | Target::IosSim | Target::VisionOs | Target::VisionOsSim => apple::xcode(ctx),
        Target::Web => web::build(ctx),
        Target::Android | Target::Quest => android::build(ctx),
        Target::Windows | Target::Linux => desktop::build(ctx),
        Target::Steam => desktop::steam(ctx),
    }
}
