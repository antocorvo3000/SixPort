//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod inspect;
#[cfg(windows)]
mod launcher;
#[cfg(windows)]
mod prebuild;
#[cfg(windows)]
mod progress;
mod recipes;
mod run;
mod shader;
mod translate;
#[cfg(windows)]
mod warm;
#[cfg(windows)]
mod warm_textures;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "victory",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
    /// With `translate --cache`, `warm` and `warm-textures`: append what the
    /// command is doing to this file, one JSON object a line (for a window
    /// to show; see `progress.rs`).
    #[arg(long, global = true, value_name = "FILE")]
    progress: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Dump decoded GFX10 instructions and emitted DXIL text for one or more
    /// 16-hex shader hashes, without writing to any cache directory.
    ShaderDump {
        /// 16-hex shader hashes (or prefixes) to dump.
        #[arg(long = "hash", required = true)]
        hashes: Vec<String>,
        /// Files or directories to search (known-shaders.bin read-only,
        /// shaders.rpf, executables, or directories).
        #[arg(long = "source")]
        sources: Vec<PathBuf>,
        /// Write `<hash>.gfx10.txt`, `<hash>.dxil`, and `<hash>.dxil.ll` into
        /// this directory (default: print to stdout).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Validate emitted DXIL with dxil.dll.
        #[arg(long)]
        validate: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`VICTORY_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (on Windows, cache warm-up defaults to a CPU and RAM budget).
        #[arg(long)]
        jobs: Option<usize>,
        /// Warm the run's shader cache: a file of shader hashes (the 16
        /// hex digits a run's log names a shader by, anywhere in a line);
        /// the containers with those hashes are translated into the
        /// cache and nothing else is done. Set `VICTORY_HOST_WAVE` and
        /// `VICTORY_VIEW_LIMIT` to what the run's log says of the host.
        #[arg(long)]
        warm: Option<PathBuf>,
        /// With --pipelines: fill the shader cache and host pipeline
        /// library `run` reads with every pipeline of the title's shader
        /// pack (resumable; honours VICTORY_SKIP_PIPELINES).
        #[arg(long, requires = "pipelines", conflicts_with_all = ["validate", "list"])]
        cache: bool,
    },
    /// Make the pipeline book's pipelines before running the title.
    ///
    /// Set VICTORY_WARM_THREADS to override the CPU and RAM budget.
    #[cfg(windows)]
    Warm {
        /// Check at most this many pipelines.
        #[arg(long)]
        limit: Option<usize>,
        /// Retry previously warmed and quarantined keys. Shader skips still apply.
        #[arg(long)]
        again: bool,
        /// Check only keys an earlier run requested for draws or dispatches.
        #[arg(long)]
        used: bool,
        /// Read a separate book directory while saving to the configured host cache.
        #[arg(long, conflicts_with = "recipes")]
        book: Option<PathBuf>,
        /// Build a book from this recipe registry and the local shader pack.
        #[arg(long, conflicts_with = "used")]
        recipes: Option<PathBuf>,
        #[arg(long, hide = true)]
        these: Option<String>,
    },
    /// Inspect, generate, export or rebuild a pipeline recipe registry.
    #[cfg(windows)]
    PipelineRecipes {
        /// Local shader source files or directories. Defaults to the configured shader pack.
        #[arg(long, global = true)]
        shaders: Vec<PathBuf>,
        #[command(subcommand)]
        action: recipes::Action,
    },
    /// Detile texture-store fills left under the cache before running the title.
    ///
    /// Set VICTORY_WARM_THREADS to override the CPU and RAM budget.
    #[cfg(windows)]
    WarmTextures,
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the resolved configuration and check it.
    Config,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

fn main() -> Result<()> {
    // No arguments (VIPort.exe double-clicked): the launcher, see `launcher.rs`.
    #[cfg(windows)]
    if std::env::args_os().len() <= 1 {
        return launcher::start();
    }
    victory_core::logging::init("info");
    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if victory_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::ShaderDump {
            hashes,
            sources,
            out,
            validate,
        } => {
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_view_heap_limit(n);
            }
            let wave = std::env::var("VICTORY_HOST_WAVE")
                .ok()
                .and_then(|v| v.parse().ok())
                .or_else(|| std::env::var("VICTORY_HOST_MAX_WAVE").ok().and_then(|v| v.parse().ok()));
            if let Some(n) = wave {
                victory_shader::emit::set_host_max_wave(n);
            }
            let px_wave = std::env::var("VICTORY_HOST_PIXEL_WAVE")
                .ok()
                .and_then(|v| v.parse().ok())
                .or(wave);
            if let Some(n) = px_wave {
                victory_shader::emit::set_host_pixel_wave(n);
            }
            shader::dump(&hashes, sources, out.as_deref(), validate)
        }
        #[cfg(windows)]
        Command::Translate {
            paths,
            jobs,
            cache: true,
            ..
        } => prepare(cli.progress.as_deref(), "shaders", |p| prebuild::run(paths, jobs, p)),
        #[cfg(windows)]
        Command::Warm { limit, again, used, book, recipes, these } => prepare(cli.progress.as_deref(), "pipelines", |p| {
            warm::run(limit, again, used, book, recipes, these, p)
        }),
        #[cfg(windows)]
        Command::PipelineRecipes { action, shaders } => recipes::run(action, shaders),
        #[cfg(windows)]
        Command::WarmTextures => prepare(cli.progress.as_deref(), "textures", warm_textures::run),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            warm,
            ..
        } => {
            // `VICTORY_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_view_heap_limit(n);
            }
            // `VICTORY_HOST_WAVE=32`: translate as for a GPU whose waves are at most 32 lanes
            if let Some(n) = std::env::var("VICTORY_HOST_WAVE").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_host_max_wave(n);
            }
            if let Some(file) = warm {
                return translate::warm(paths, &file, jobs);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args: _,
        } => run::run(&exe, unimplemented, strict, execute, console),
        Command::Config => show_config(),
    }
}

/// A preparation command, its progress in `file` if given: the last line says
/// whether it ended well (and why not).
#[cfg(windows)]
fn prepare(
    file: Option<&std::path::Path>,
    phase: &'static str,
    command: impl FnOnce(&progress::Progress) -> Result<()>,
) -> Result<()> {
    let progress = progress::Progress::open(file, phase)?;
    let result = command(&progress);
    progress.finish(result.as_ref().err().map(|e| format!("{e:#}")).as_deref());
    result
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = victory_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = victory_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see victory.example.toml)"
    );
    Ok(all)
}
