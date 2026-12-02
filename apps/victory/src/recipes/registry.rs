//! Text registry of pack record ordinals and D3D12 field assignments.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use victory_gpu::pipeline::known::{self, StateWords};

use super::catalog::Catalog;

const SHARD_LIMIT: usize = 480 * 1024;
const VERSION: &str = "victory-recipes-v1";

pub type Patch = Vec<(u8, u32)>;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Recipe {
    pub record: usize,
    pub patch: Patch,
    pub alternates: Vec<(usize, [u8; 32])>,
}

pub struct Registry {
    pub pack: String,
    pub recipes: BTreeSet<Recipe>,
}

pub fn read_dir(path: &Path) -> Result<Vec<String>> {
    let mut files: Vec<_> = std::fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
    files.sort_unstable_by_key(|e| e.file_name());
    files
        .into_iter()
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "txt"))
        .map(|e| std::fs::read_to_string(e.path()).with_context(|| e.path().display().to_string()))
        .collect()
}

pub fn parse<'a>(texts: impl IntoIterator<Item = &'a str>) -> Result<Registry> {
    let mut pack = None;
    let mut patterns = HashMap::new();
    let mut refs = Vec::new();
    for text in texts {
        let mut lines = text.lines();
        let fingerprint = lines
            .next()
            .and_then(|line| line.strip_prefix(VERSION))
            .and_then(|s| s.strip_prefix(' '))
            .context("invalid recipe registry header")?;
        blake3::Hash::from_hex(fingerprint).context("invalid pack fingerprint")?;
        ensure!(
            pack.get_or_insert(fingerprint) == &fingerprint,
            "recipe shards have different packs"
        );
        for (i, line) in lines.enumerate() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split_ascii_whitespace();
            let result = (|| -> Result<()> {
                let kind = fields.next().context("missing row type")?;
                let id = fields.next().context("missing ID")?.parse::<usize>()?;
                match kind {
                    "p" => {
                        let mut patch = Vec::new();
                        for field in fields {
                            let (word, value) =
                                field.split_once('=').context("invalid field assignment")?;
                            let word = word.parse::<u8>()?;
                            let field_count: usize = std::mem::size_of::<StateWords>() / 4;
                            ensure!(
                                usize::from(word) < field_count,
                                "unknown state field {word}"
                            );
                            ensure!(
                                patch.last().is_none_or(|&(previous, _)| previous < word),
                                "state fields must be in order"
                            );
                            let value = u32::from_str_radix(value, 16)?;
                            ensure!(word != 0 || value <= 1, "invalid depth bounds flag");
                            ensure!(word != 111 || value <= 8, "invalid render target count");
                            patch.push((word, value));
                        }
                        ensure!(
                            patterns.insert(id, patch).is_none(),
                            "duplicate pattern ID {id}"
                        );
                    }
                    "r" => {
                        for patch in fields {
                            refs.push((id, patch.parse::<usize>()?, Vec::new()));
                        }
                    }
                    "a" => {
                        let patch = fields
                            .next()
                            .context("missing pattern ID")?
                            .parse::<usize>()?;
                        let mut alternates = Vec::new();
                        for entry in fields {
                            let (i, hash) =
                                entry.split_once('=').context("invalid alternate shader")?;
                            let i = i.parse::<usize>()?;
                            ensure!(
                                alternates.last().is_none_or(|&(previous, _)| previous < i),
                                "alternate stages must be in order"
                            );
                            alternates.push((i, *blake3::Hash::from_hex(hash)?.as_bytes()));
                        }
                        refs.push((id, patch, alternates));
                    }
                    _ => anyhow::bail!("unknown recipe row {kind}"),
                }
                Ok(())
            })();
            result.with_context(|| format!("registry line {}", i + 2))?;
        }
    }
    let pack = pack.context("no recipe shards")?.to_owned();
    let recipes = refs
        .into_iter()
        .map(|(record, id, alternates)| {
            let patch = patterns
                .get(&id)
                .with_context(|| format!("undefined pattern {id}"))?
                .clone();
            Ok(Recipe {
                record,
                patch,
                alternates,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Registry { pack, recipes })
}

pub fn write(dir: &Path, fingerprint: &str, recipes: &BTreeSet<Recipe>) -> Result<()> {
    victory_core::ensure_outside_repo(dir)?;
    std::fs::create_dir(dir).with_context(|| format!("creating {}", dir.display()))?;
    let header = format!("{VERSION} {fingerprint}\n");
    let mut pattern_ids = BTreeMap::new();
    for recipe in recipes {
        let n = pattern_ids.len();
        pattern_ids.entry(&recipe.patch).or_insert(n);
    }
    let mut out = Shards {
        dir,
        header: &header,
        index: 0,
        current: header.clone(),
    };
    for (&patch, id) in &pattern_ids {
        use std::fmt::Write as _;
        let mut row = format!("p {id}");
        for (index, value) in patch {
            write!(row, " {index}={value:x}")?;
        }
        out.line(&row)?;
    }
    let mut record = None;
    let mut row = String::new();
    for recipe in recipes {
        use std::fmt::Write as _;
        let id = pattern_ids[&recipe.patch];
        if !recipe.alternates.is_empty() {
            let mut alternate = format!("a {} {id}", recipe.record);
            for (i, hash) in &recipe.alternates {
                write!(alternate, " {i}={}", blake3::Hash::from(*hash).to_hex())?;
            }
            out.line(&alternate)?;
            continue;
        }
        if record != Some(recipe.record) {
            if !row.is_empty() {
                out.line(&row)?;
            }
            record = Some(recipe.record);
            row = format!("r {}", recipe.record);
        }
        write!(row, " {id}")?;
    }
    if !row.is_empty() {
        out.line(&row)?;
    }
    out.flush()
}

struct Shards<'a> {
    dir: &'a Path,
    header: &'a str,
    index: usize,
    current: String,
}

impl Shards<'_> {
    fn line(&mut self, line: &str) -> Result<()> {
        ensure!(
            self.header.len() + line.len() < SHARD_LIMIT,
            "recipe row is too long"
        );
        if self.current.len() + line.len() + 1 > SHARD_LIMIT {
            self.flush()?;
        }
        self.current.push_str(line);
        self.current.push('\n');
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let file =
            std::fs::File::create_new(self.dir.join(format!("recipes-{:03}.txt", self.index)))?;
        let mut file = BufWriter::new(file);
        file.write_all(self.current.as_bytes())?;
        file.flush()?;
        self.index += 1;
        self.current.clear();
        self.current.push_str(self.header);
        Ok(())
    }
}

pub fn materialize(
    out: &Path,
    catalog: &Catalog,
    recipes: &BTreeSet<Recipe>,
    observed: &HashSet<[u8; 16]>,
    adapt_targets: bool,
) -> Result<usize> {
    let mut writer = known::BookWriter::create(out)?;
    let mut keys = HashSet::new();
    let mut shaders_written = HashSet::new();
    let mut already_observed = 0;
    for recipe in recipes {
        let (shaders, key, bytes) = encoded(catalog, recipe, adapt_targets)?;
        if keys.insert(key) {
            already_observed += usize::from(observed.contains(&key));
            for shader in shaders {
                if shaders_written.insert(shader.hash) {
                    writer.shader(shader, &catalog.containers[&shader.hash])?;
                }
            }
            writer.pipeline(&bytes)?;
        }
    }
    writer.finish()?;
    println!(
        "{} recipes: {} unique keys, {already_observed} in input book, {} new",
        recipes.len(),
        keys.len(),
        keys.len() - already_observed
    );
    Ok(keys.len())
}

fn encoded(
    catalog: &Catalog,
    recipe: &Recipe,
    adapt_targets: bool,
) -> Result<(Vec<known::ShaderRef>, [u8; 16], Vec<u8>)> {
    let shaders = catalog.choices(recipe.record, &recipe.alternates)?;
    let base = catalog.records[recipe.record]
        .base
        .as_ref()
        .expect("verified by choices");
    let mut state = base.state.clone();
    if let Some(state) = &mut state {
        for &(i, value) in &recipe.patch {
            state.words[usize::from(i)] = value;
        }
        if adapt_targets {
            state.adapt_targets();
        }
    } else {
        ensure!(
            recipe.patch.is_empty(),
            "compute record {} has a graphics patch",
            recipe.record
        );
    }
    let (key, bytes) = known::encode_entry(&shaders, state.as_ref())?;
    Ok((shaders, key, bytes))
}

pub fn key(catalog: &Catalog, recipe: &Recipe) -> Result<[u8; 16]> {
    Ok(encoded(catalog, recipe, false)?.1)
}

pub fn keys(catalog: &Catalog, recipes: &BTreeSet<Recipe>) -> Result<HashSet<[u8; 16]>> {
    recipes.iter().map(|recipe| key(catalog, recipe)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_rejects_bad_fields_and_undeclared_patterns() {
        let header = format!("{VERSION} {}\n", "0".repeat(64));
        let bad = format!("{header}p 0 123=0\nr 1 0\n");
        assert!(parse([bad.as_str()]).is_err());
        let bad = format!("{header}r 1 0\n");
        assert!(parse([bad.as_str()]).is_err());
        let good = format!("{header}r 1 0 1\np 0\np 1 121=1\n");
        let registry = parse([good.as_str()]).unwrap();
        assert_eq!(registry.recipes.len(), 2);
        assert!(registry.recipes.contains(&Recipe {
            record: 1,
            patch: vec![(121, 1)],
            alternates: vec![]
        }));
    }
}
