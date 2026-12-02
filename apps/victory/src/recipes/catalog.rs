//! Resolve recipe record IDs against the user's own shader pack.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, anyhow};
use victory_game::pipelines::{self, Named};
use victory_game::{sgd5, shaderpack};
use victory_gpu::pipeline::{
    Prebuild,
    known::{Entry, ShaderRef, State},
};
use victory_shader::HwStage;

use crate::prebuild::{find_pack, program_ids, source_files};

type Program = [u8; 24];
pub type ProgramSet = Vec<(u8, Program)>;

pub struct Record {
    pub programs: ProgramSet,
    pub base: Option<Entry>,
    pub training: Option<State>,
    pub named: bool,
}

pub struct Catalog {
    pub pack: String,
    pub records: Vec<Record>,
    pub containers: HashMap<[u8; 32], Vec<u8>>,
    pub programs: HashMap<(u8, Program), Vec<ShaderRef>>,
}

pub fn default_sources(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    if let Some(dir) = victory_core::Config::load()?.game_dir {
        let pack = dir.join("shaders.rpf");
        if pack.is_file() {
            let mut paths = vec![pack];
            let mut executables: Vec<_> = std::fs::read_dir(dir)?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe"))
                        && p.file_name()
                            .is_none_or(|e| !e.eq_ignore_ascii_case("victory.exe"))
                })
                .collect();
            executables.sort_unstable();
            paths.extend(executables);
            return Ok(paths);
        }
    }
    crate::default_paths(paths)
}

pub fn load(paths: &[PathBuf], book: &[Entry]) -> Result<Catalog> {
    let files = source_files(paths);
    let (pack_source, bytes) =
        find_pack(&files).context("no pipeline pack in the local shader files")?;
    let pack_id = blake3::hash(&bytes).to_hex().to_string();
    let pack = shaderpack::Pack::parse(&bytes).map_err(anyhow::Error::msg)?;
    let databases: Vec<_> = files
        .iter()
        .flat_map(|(_, data)| sgd5::databases(data))
        .collect();
    let mut named = Named::find(&pack, &databases);
    let mut catalog = Catalog {
        pack: pack_id,
        records: Vec::new(),
        containers: HashMap::new(),
        programs: HashMap::new(),
    };
    let mut ordered: Vec<_> = files.iter().collect();
    ordered.sort_by_key(|(path, _)| (path.as_path() != pack_source, path.as_path()));
    for (_, data) in ordered {
        let sources = crate::shader::sources(data);
        let cursor = AtomicUsize::new(0);
        let workers = std::thread::available_parallelism().map_or(2, |n| n.get().min(4));
        let found = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut found = Vec::new();
                        while let Some(source) = sources.get(cursor.fetch_add(1, Ordering::Relaxed))
                        {
                            let Some(bytes) = source.bytes().and_then(|b| {
                                let size = u32::from_le_bytes(b.get(0x18..0x1c)?.try_into().ok()?)
                                    as usize;
                                Some(b.get(..size)?.to_vec())
                            }) else {
                                continue;
                            };
                            let ids = program_ids(&bytes);
                            if !ids.is_empty() {
                                found.push((bytes, ids));
                            }
                        }
                        found
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("shader index worker"))
                .collect::<Vec<_>>()
        });
        let mut found: Vec<_> = found
            .into_iter()
            .map(|(bytes, ids)| (*blake3::hash(&bytes).as_bytes(), bytes, ids))
            .collect();
        found.sort_unstable_by_key(|(hash, _, _)| *hash);
        for (hash, bytes, ids) in found {
            for (id, hw) in ids {
                if let Some(stage) = stage_number(hw) {
                    let choices = catalog.programs.entry((stage, id)).or_default();
                    let shader = ShaderRef { stage, hash };
                    if !choices.contains(&shader) {
                        choices.push(shader);
                    }
                }
            }
            catalog.containers.entry(hash).or_insert(bytes);
        }
    }
    let graphics: Vec<_> = pack.graphics().collect();
    let missing_before = missing(&graphics, &named);
    let mut failures = BTreeMap::new();
    for g in &graphics {
        let programs = graphics_programs(g, &catalog);
        let result = graphics_entry(g, &named, &catalog, &programs);
        let base = match result {
            Ok(base) => Some(base),
            Err(error) => {
                *failures.entry(error).or_insert(0) += 1;
                None
            }
        };
        catalog.records.push(Record {
            programs,
            base,
            training: None,
            named: is_named(g, &named),
        });
    }
    if !book.is_empty() {
        let (depth, raster, blend) = super::patterns::compact_candidates(book);
        named.recover(&pack, &depth, &raster, &blend);
        let missing_after = missing(&graphics, &named);
        eprintln!(
            "state candidates from book: {} depth, {} raster, {} blend",
            depth.len(),
            raster.len(),
            blend.len()
        );
        eprintln!(
            "unnamed before: {missing_before:?}; after: {missing_after:?} (records, depth, raster, blend)"
        );
        let mut sources = BTreeMap::new();
        for source in named.source.values() {
            *sources.entry(source).or_insert(0) += 1;
        }
        eprintln!("named distinct states by source: {sources:?}");
        let trained: Vec<_> = graphics
            .iter()
            .zip(&catalog.records)
            .map(|(g, record)| {
                let now_named = is_named(g, &named);
                let training = if now_named && !record.named {
                    graphics_entry(g, &named, &catalog, &record.programs)
                        .ok()
                        .and_then(|e| e.state)
                } else {
                    None
                };
                (now_named, training)
            })
            .collect();
        for (record, (now_named, training)) in catalog.records.iter_mut().zip(trained) {
            record.named = now_named;
            record.training = training;
        }
    }
    for c in pack.compute() {
        let programs: ProgramSet = shaderpack::program_id(c.stage.program)
            .map(|p| vec![(5, p)])
            .unwrap_or_default();
        let base = programs
            .first()
            .and_then(|p| catalog.programs.get(p))
            .and_then(|shaders| catalog.containers.get(&shaders[0].hash))
            .map(|bytes| Prebuild::compute(bytes).book_entry());
        if base.is_none() {
            *failures.entry("compute shader not found").or_insert(0) += 1;
        }
        catalog.records.push(Record {
            programs,
            base,
            training: None,
            named: true,
        });
    }
    eprintln!(
        "{} pack records ({} graphics, {} compute); unavailable baselines: {failures:?}",
        catalog.records.len(),
        graphics.len(),
        catalog.records.len() - graphics.len()
    );
    Ok(catalog)
}

fn missing(graphics: &[shaderpack::Graphics<'_>], named: &Named) -> [usize; 4] {
    let mut result = [0; 4];
    for g in graphics {
        let checks = [
            !named.depth.contains_key(&g.depth_stencil_hash),
            !named.raster.contains_key(&g.rasterizer_hash),
            !named.blend.contains_key(&g.blend_hash),
        ];
        result[0] += usize::from(checks.iter().any(|&missing| missing));
        for (count, &missing) in result[1..].iter_mut().zip(&checks) {
            *count += usize::from(missing);
        }
    }
    result
}

fn is_named(g: &shaderpack::Graphics<'_>, named: &Named) -> bool {
    named.depth.contains_key(&g.depth_stencil_hash)
        && named.raster.contains_key(&g.rasterizer_hash)
        && named.blend.contains_key(&g.blend_hash)
}

fn stage_number(hw: HwStage) -> Option<u8> {
    match hw {
        HwStage::Vs => Some(0),
        HwStage::Ps => Some(1),
        HwStage::Hs => Some(3),
        HwStage::Gs => Some(4),
        HwStage::Cs => Some(5),
        HwStage::Ms => Some(7),
        _ => None,
    }
}

fn graphics_programs(g: &shaderpack::Graphics<'_>, catalog: &Catalog) -> ProgramSet {
    let [ps, vs, gs, ..] = g.stages;
    let mut programs = Vec::new();
    if let Some(id) = vs.or(gs).and_then(|s| shaderpack::program_id(s.program)) {
        let preferred = if vs.is_some() { [0, 7, 4] } else { [7, 0, 4] };
        let stage = preferred
            .iter()
            .copied()
            .find(|&stage| catalog.programs.contains_key(&(stage, id)))
            .unwrap_or(preferred[0]);
        programs.push((stage, id));
    }
    if let Some(id) = ps.and_then(|s| shaderpack::program_id(s.program)) {
        programs.push((1, id));
    }
    programs
}

fn graphics_entry(
    g: &shaderpack::Graphics<'_>,
    named: &Named,
    catalog: &Catalog,
    programs: &ProgramSet,
) -> Result<Entry, &'static str> {
    if g.stages[3..].iter().any(Option::is_some) {
        return Err("unsupported pack stages");
    }
    let Some(&(stage @ (0 | 7), _)) = programs.first() else {
        return Err("first stage is not vertex or mesh");
    };
    let resolve = |key| {
        catalog
            .programs
            .get(key)
            .and_then(|choices| catalog.containers.get(&choices[0].hash))
    };
    let first = resolve(&programs[0]).ok_or("first shader not found")?;
    let pixel = if g.stages[0].is_some() {
        Some(
            programs
                .get(1)
                .and_then(resolve)
                .ok_or("pixel shader not found")?
                .as_slice(),
        )
    } else {
        None
    };
    let stream = pipelines::recipe_stream(g, named, first, stage == 7, pixel)
        .map_err(|_| "metadata not read")?;
    // SAFETY: the stream keeps the elements alive and the shaders are borrowed above.
    Ok(unsafe { Prebuild::recipe_graphics(stream.bytes()) }.book_entry())
}

impl Catalog {
    pub fn choices(&self, n: usize, hashes: &[(usize, [u8; 32])]) -> Result<Vec<ShaderRef>> {
        let record = self
            .records
            .get(n)
            .ok_or_else(|| anyhow!("unknown pack record {n}"))?;
        let mut shaders = record
            .base
            .as_ref()
            .with_context(|| format!("pack record {n} cannot be rebuilt"))?
            .shaders
            .clone();
        for &(i, hash) in hashes {
            let choices = record.programs.get(i).and_then(|p| self.programs.get(p));
            let shader = choices
                .and_then(|list| list.iter().find(|s| s.hash == hash))
                .with_context(|| format!("local alternate shader {i} for record {n} is missing"))?;
            *shaders
                .get_mut(i)
                .context("alternate shader index outside the pipeline")? = *shader;
        }
        Ok(shaders)
    }
}

/// Associates observed container hashes with the pack's native program IDs.
pub fn book_programs(dir: &Path) -> Result<HashMap<ShaderRef, Vec<Program>>> {
    let mut map: HashMap<_, Vec<_>> = HashMap::new();
    super::known::read_shaders(dir, |hash, bytes| {
        if *blake3::hash(&bytes).as_bytes() == hash {
            for (id, hw) in program_ids(&bytes) {
                if let Some(stage) = stage_number(hw) {
                    map.entry(ShaderRef { stage, hash }).or_default().push(id);
                }
            }
        }
    })?;
    Ok(map)
}

pub fn candidate_records(
    catalog: &Catalog,
) -> (
    HashMap<Vec<ShaderRef>, Vec<usize>>,
    HashMap<ProgramSet, Vec<usize>>,
) {
    let mut exact: HashMap<_, Vec<_>> = HashMap::new();
    let mut native: HashMap<_, Vec<_>> = HashMap::new();
    for (n, record) in catalog.records.iter().enumerate() {
        if let Some(base) = &record.base {
            exact.entry(base.shaders.clone()).or_default().push(n);
        }
        if !record.programs.is_empty() {
            native.entry(record.programs.clone()).or_default().push(n);
        }
    }
    (exact, native)
}

pub fn native_matches(
    shaders: &[ShaderRef],
    map: &HashMap<ShaderRef, Vec<Program>>,
    records: &HashMap<ProgramSet, Vec<usize>>,
) -> Vec<usize> {
    let mut sets = vec![ProgramSet::new()];
    for shader in shaders {
        let Some(ids) = map.get(shader) else {
            return Vec::new();
        };
        sets = sets
            .into_iter()
            .flat_map(|set| {
                ids.iter().map(move |&id| {
                    let mut next = set.clone();
                    next.push((shader.stage, id));
                    next
                })
            })
            .collect();
    }
    let mut out: Vec<_> = sets
        .iter()
        .filter_map(|s| records.get(s))
        .flatten()
        .copied()
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

pub fn shader_alternates(
    catalog: &Catalog,
    n: usize,
    entry: &Entry,
) -> Option<Vec<(usize, [u8; 32])>> {
    let record = &catalog.records[n];
    let base = record.base.as_ref()?;
    if base.shaders.len() != entry.shaders.len() {
        return None;
    }
    let mut alternates = Vec::new();
    for (i, (a, b)) in base.shaders.iter().zip(&entry.shaders).enumerate() {
        if a != b {
            if !catalog.programs.get(&record.programs[i])?.contains(b) {
                return None;
            }
            alternates.push((i, b.hash));
        }
    }
    Some(alternates)
}

pub fn all_native_matches<'a>(
    shaders: &[ShaderRef],
    exact: &'a HashMap<Vec<ShaderRef>, Vec<usize>>,
    native: &'a HashMap<ProgramSet, Vec<usize>>,
    book_programs: &HashMap<ShaderRef, Vec<Program>>,
) -> Vec<usize> {
    let mut candidates = native_matches(shaders, book_programs, native)
        .into_iter()
        .collect::<HashSet<_>>();
    candidates.extend(exact.get(shaders).into_iter().flatten().copied());
    let mut candidates: Vec<_> = candidates.into_iter().collect();
    candidates.sort_unstable();
    candidates
}
