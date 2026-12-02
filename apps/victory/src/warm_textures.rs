//! Finish texture-store fills left for a later run.
//!
//! Writes only under the cache directory, which is outside the repository.
//! The game holds the store lock while it runs, so this command is for
//! before play.
//!
//! Progress steps: `detiling` (`done` of `total` pending fills; `ready`
//! converted, `already` found stored, `refused` left in place).

use anyhow::{Context, Result};

use crate::progress::{Count, Progress};

pub fn run(progress: &Progress) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let dir = cfg.cache_subdir("textures")?;
    progress.step("detiling");
    let stats = victory_gpu::warm_textures_with(&dir, &mut |done, total, stats, file| {
        progress.set(Count::Done, done as u64);
        progress.set(Count::Total, total as u64);
        progress.set(Count::Ready, stats.converted);
        progress.set(Count::Already, stats.ready);
        progress.set(Count::Refused, stats.failed);
        if let Some(name) = file.and_then(|f| f.file_name()) {
            progress.item(&name.to_string_lossy());
        }
    })
    .context("warming the texture store")?;
    println!(
        "texture store {}: {} converted, {} already stored, {} failed",
        dir.display(),
        stats.converted,
        stats.ready,
        stats.failed
    );
    Ok(())
}
