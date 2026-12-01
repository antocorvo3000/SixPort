//! Finish texture-store fills left for a later run.
//!
//! Writes only under the cache directory, which is outside the repository.
//! The game holds the store lock while it runs, so this command is for
//! before play.

use anyhow::{Context, Result};

pub fn run() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let dir = cfg.cache_subdir("textures")?;
    let stats = victory_gpu::warm_textures(&dir).context("warming the texture store")?;
    println!(
        "texture store {}: {} converted, {} already stored, {} failed",
        dir.display(),
        stats.converted,
        stats.ready,
        stats.failed
    );
    Ok(())
}
