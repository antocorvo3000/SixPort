//! Offline pipeline measurement, recipe export and local book generation.

mod catalog;
mod patterns;
mod registry;
mod seed;

use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use victory_gpu::pipeline::known::{self, Entry, ShaderRef};

#[derive(clap::Subcommand)]
pub enum Action {
    /// Analyse a recorded book and generate candidate recipes without using the GPU.
    Generate {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        recipes: PathBuf,
        #[arg(long)]
        book: Option<PathBuf>,
        #[arg(long)]
        mapping: Option<PathBuf>,
    },
    /// Export exact new recipes from a recorded book.
    Export {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        recipes: PathBuf,
        #[arg(long)]
        against: Option<PathBuf>,
    },
    /// Materialize a registry as a separate book using the local shader pack.
    Rebuild {
        #[arg(long)]
        recipes: Option<PathBuf>,
        #[arg(long)]
        book: PathBuf,
    },
    /// Combine registries for publication, assigning a fresh pattern dictionary.
    Merge {
        #[arg(long, required = true)]
        from: Vec<PathBuf>,
        #[arg(long)]
        recipes: PathBuf,
    },
}

pub fn run(action: Action, paths: Vec<PathBuf>) -> Result<()> {
    let paths = if matches!(action, Action::Merge { .. }) {
        paths
    } else {
        catalog::default_sources(paths)?
    };
    match action {
        Action::Generate {
            source,
            recipes,
            book,
            mapping,
        } => {
            let entries = read_book(&source)?;
            let catalog = catalog::load(&paths, &entries)?;
            let generated = patterns::generate(&catalog, &entries, &source, mapping.as_deref())?;
            registry::write(&recipes, &catalog.pack, &generated)?;
            if let Some(book) = book {
                registry::materialize(
                    &book,
                    &catalog,
                    &generated,
                    &entries.iter().map(|e| e.key).collect(),
                    false,
                )?;
            }
        }
        Action::Export {
            source,
            recipes,
            against,
        } => {
            let entries = read_book(&source)?;
            let catalog = catalog::load(&paths, &entries)?;
            let new = patterns::export(&catalog, &entries, &source)?;
            let existing = read_registry(against.as_deref())?;
            if against.is_some() {
                ensure!(
                    existing.as_ref().is_some_and(|r| r.pack == catalog.pack),
                    "the comparison registry is for a different shader pack"
                );
            }
            let new = if let Some(existing) = existing.filter(|r| r.pack == catalog.pack) {
                let known = registry::keys(&catalog, &existing.recipes)?;
                let mut missing = std::collections::BTreeSet::new();
                for recipe in new {
                    if !known.contains(&registry::key(&catalog, &recipe)?) {
                        missing.insert(recipe);
                    }
                }
                missing
            } else {
                new
            };
            registry::write(&recipes, &catalog.pack, &new)?;
            println!("{} previously unregistered recipes exported", new.len());
        }
        Action::Rebuild { recipes, book } => {
            let registry =
                read_registry(recipes.as_deref())?.context("no embedded recipe registry")?;
            let catalog = catalog::load(&paths, &[])?;
            ensure!(
                registry.pack == catalog.pack,
                "the recipes are for a different shader pack"
            );
            registry::materialize(&book, &catalog, &registry.recipes, &HashSet::new(), false)?;
        }
        Action::Merge { from, recipes } => {
            let mut merged: Option<registry::Registry> = None;
            for path in from {
                let next = read_registry(Some(&path))?.expect("explicit registry");
                if let Some(merged) = &mut merged {
                    ensure!(
                        merged.pack == next.pack,
                        "cannot merge registries for different packs"
                    );
                    merged.recipes.extend(next.recipes);
                } else {
                    merged = Some(next);
                }
            }
            let merged = merged.context("no registries to merge")?;
            registry::write(&recipes, &merged.pack, &merged.recipes)?;
        }
    }
    Ok(())
}

fn read_book(dir: &Path) -> Result<Vec<Entry>> {
    let entries = known::read_entries(dir)?;
    ensure!(
        !entries.is_empty(),
        "no pipeline entries at {}",
        dir.display()
    );
    Ok(entries)
}

fn read_registry(dir: Option<&Path>) -> Result<Option<registry::Registry>> {
    match dir {
        Some(dir) => {
            let files = registry::read_dir(dir)?;
            registry::parse(files.iter().map(String::as_str)).map(Some)
        }
        None if seed::FILES.is_empty() => Ok(None),
        None => registry::parse(seed::FILES.iter().copied()).map(Some),
    }
}

/// Cache a materialized registry beside the regular cache. Publish only a
/// complete book so an interrupted or concurrent rebuild is harmless.
pub fn warm_book(cfg: &victory_core::Config, dir: Option<&Path>) -> Result<Option<PathBuf>> {
    let files = match dir {
        Some(dir) => registry::read_dir(dir)?,
        None => seed::FILES.iter().map(|text| (*text).to_owned()).collect(),
    };
    if dir.is_none()
        && (files.is_empty()
            || cfg
                .game_dir
                .as_ref()
                .is_none_or(|p| !p.join("shaders.rpf").is_file()))
    {
        return Ok(None);
    }
    let paths = catalog::default_sources(Vec::new())?;
    let mut stamp = blake3::Hasher::new();
    stamp.update(include_bytes!("recipes/catalog.rs"));
    stamp.update(include_bytes!(
        "../../../crates/victory-game/src/pipelines.rs"
    ));
    stamp.update(include_bytes!(
        "../../../crates/victory-gpu/src/pipeline/known.rs"
    ));
    stamp.update(known::warm_fingerprint().as_bytes());
    for text in &files {
        stamp.update(blake3::hash(text.as_bytes()).as_bytes());
    }
    for path in &paths {
        let metadata = std::fs::metadata(path)?;
        stamp.update(path.as_os_str().as_encoded_bytes());
        stamp.update(&metadata.len().to_le_bytes());
        if let Ok(changed) = metadata.modified() {
            stamp.update(
                &changed
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
                    .to_le_bytes(),
            );
        }
    }
    let parent = cfg.cache_subdir("recipe-books")?;
    let output = parent.join(stamp.finalize().to_hex().as_str());
    if output.is_dir() {
        return Ok(Some(output));
    }
    let registry = registry::parse(files.iter().map(String::as_str))?;
    let catalog = catalog::load(&paths, &[])?;
    if registry.pack != catalog.pack {
        ensure!(dir.is_none(), "the recipes are for a different shader pack");
        eprintln!("No embedded pipeline recipes for this shader pack");
        return Ok(None);
    }
    let pending = output.with_extension(format!("pending-{}", std::process::id()));
    let result =
        registry::materialize(&pending, &catalog, &registry.recipes, &HashSet::new(), true)
            .and_then(|_| std::fs::rename(&pending, &output).map_err(Into::into));
    if let Err(error) = result {
        let _ = std::fs::remove_file(pending.join("known-pipelines.bin"));
        let _ = std::fs::remove_file(pending.join("known-shaders.bin"));
        let _ = std::fs::remove_dir(&pending);
        if !output.is_dir() {
            return Err(error);
        }
    }
    Ok(Some(output))
}

/// Optionally write pack attribution for each entry, outside the worktree.
fn write_mapping(
    out: Option<&Path>,
    mapping: &[Option<usize>],
    entries: &[Entry],
    candidates: &HashMap<Vec<ShaderRef>, Vec<usize>>,
) -> Result<()> {
    let Some(out) = out else { return Ok(()) };
    victory_core::ensure_outside_repo(out)?;
    let mut out = BufWriter::new(std::fs::File::create_new(out)?);
    writeln!(out, "book-key\tselected-record\tcandidate-records")?;
    for (entry, n) in entries.iter().zip(mapping) {
        for byte in entry.key {
            write!(out, "{byte:02x}")?;
        }
        write!(out, "\t")?;
        if let Some(n) = n {
            write!(out, "{n}")?;
        }
        write!(out, "\t")?;
        for (i, n) in candidates[&entry.shaders].iter().enumerate() {
            if i != 0 {
                write!(out, ",")?;
            }
            write!(out, "{n}")?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
