//! Learn state substitutions from book pipelines that can be tied to a pack record.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::Result;
use victory_game::pipelines::{BLEND, DEPTH, RASTER};
use victory_gpu::pipeline::known::{Entry, State, StateWords};

use super::catalog::{self, Catalog};
use super::registry::{Patch, Recipe};

const TARGET_COUNT: usize = 111;
const TARGET_FORMATS: std::ops::Range<usize> = 112..120;

pub fn compact_candidates(
    book: &[Entry],
) -> (
    HashSet<[u8; DEPTH]>,
    HashSet<[u8; RASTER]>,
    HashSet<[u8; BLEND]>,
) {
    let (mut depth, mut raster, mut blend) = (HashSet::new(), HashSet::new(), HashSet::new());
    for w in book
        .iter()
        .filter_map(|e| e.state.as_ref().map(|s| &s.words))
    {
        let mut d = [0; DEPTH];
        for (byte, &word) in d.iter_mut().zip(&w[95..109]) {
            *byte = word as u8;
        }
        d[15] = w[0] as u8;
        for tail in [[0, 0], [1, 0], [0, 1], [1, 1]] {
            let mut candidate = d;
            candidate[22..].copy_from_slice(&tail);
            for write in [d[1], 1] {
                if write != d[1] && d[0] != 0 {
                    continue;
                }
                candidate[1] = write;
                for mask in [d[5], 255] {
                    if mask != d[5] && d[5] != 0 {
                        continue;
                    }
                    candidate[5] = mask;
                    depth.insert(candidate);
                }
            }
        }
        if let Ok(bias) = i8::try_from(w[89] as i32) {
            let mut r = [0; RASTER];
            r[..4].copy_from_slice(&[w[86] as u8, w[87] as u8, w[88] as u8, bias as u8]);
            r[4..8].copy_from_slice(&w[1].to_le_bytes());
            r[8..12].copy_from_slice(&w[2].to_le_bytes());
            r[12] = w[90] as u8;
            r[14] = w[91] as u8;
            r[15] = w[92] as u8 | ((w[94] as u8) << 1);
            raster.insert(r);
            r[13] = 1;
            raster.insert(r);
        }
        let mut b = [0; BLEND];
        b[0] = w[3] as u8;
        b[1] = w[4] as u8;
        for (t, words) in b[4..]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(w[5..85].as_chunks::<10>().0)
        {
            for (dst, src) in t.iter_mut().zip([0, 2, 3, 4, 5, 6, 7, 9]) {
                *dst = words[src] as u8;
            }
        }
        blend.insert(b);
    }
    (depth, raster, blend)
}

fn normalize(mut words: StateWords) -> StateWords {
    let first_unused = 5 + 10 * (words[TARGET_COUNT] as usize).min(8);
    words[first_unused..85].fill(0);
    words
}

type Change = (u8, u32, u32);
type Pattern = Vec<Change>;

pub fn patch(from: &State, to: &State) -> Patch {
    differences(&from.words, &to.words)
        .map(|(i, _, to)| (i, to))
        .collect()
}

fn differences<'a>(from: &'a StateWords, to: &'a StateWords) -> impl Iterator<Item = Change> + 'a {
    from.iter()
        .zip(to)
        .enumerate()
        .filter_map(|(i, (&a, &b))| (a != b).then_some((i as u8, a, b)))
}

fn fields(i: usize) -> String {
    const START: [&str; 5] = [
        "depthBounds",
        "biasClamp",
        "slopeBias",
        "alphaToCoverage",
        "independentBlend",
    ];
    const BLEND: [&str; 10] = [
        "enable",
        "logicEnable",
        "src",
        "dst",
        "op",
        "srcAlpha",
        "dstAlpha",
        "opAlpha",
        "logicOp",
        "writeMask",
    ];
    const FIXED: [&str; 27] = [
        "sampleMask",
        "fill",
        "cull",
        "frontCCW",
        "depthBias",
        "depthClip",
        "multisample",
        "aaLine",
        "forcedSamples",
        "conservative",
        "depthEnable",
        "depthWrite",
        "depthFunc",
        "stencilEnable",
        "stencilReadMask",
        "stencilWriteMask",
        "frontFail",
        "frontDepthFail",
        "frontPass",
        "frontFunc",
        "backFail",
        "backDepthFail",
        "backPass",
        "backFunc",
        "stripCut",
        "topology",
        "targetCount",
    ];
    match i {
        0..5 => START[i].into(),
        5..85 => format!("rt{}.{}", (i - 5) / 10, BLEND[(i - 5) % 10]),
        85..112 => FIXED[i - 85].into(),
        112..120 => format!("rt{}.format", i - 112),
        120 => "depthFormat".into(),
        121 => "sampleCount".into(),
        122 => "sampleQuality".into(),
        _ => unreachable!(),
    }
}

type Targets = [u32; 10];

fn target_class(w: &StateWords) -> Targets {
    w[111..121].try_into().unwrap()
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct Class {
    targets: Targets,
    stage: u8,
    pixel: bool,
    state: [u32; 4],
}

fn class(entry: &Entry, w: &StateWords) -> Class {
    Class {
        targets: target_class(w),
        stage: entry.shaders[0].stage,
        pixel: entry.shaders.iter().any(|s| s.stage == 1),
        state: [w[5], w[95], w[96], w[98]],
    }
}

#[derive(Default)]
struct Support {
    records: HashSet<usize>,
    targets: HashMap<Targets, usize>,
    classes: HashMap<Class, usize>,
}

fn base(record: &catalog::Record) -> Option<&State> {
    record
        .training
        .as_ref()
        .or_else(|| record.base.as_ref()?.state.as_ref())
}

struct Observed {
    variants: Vec<HashSet<StateWords>>,
    exact: BTreeSet<Recipe>,
}

fn match_book(
    catalog: &Catalog,
    entries: &[Entry],
    book: &std::path::Path,
    mapping_out: Option<&std::path::Path>,
) -> Result<Observed> {
    let (by_shader, by_program) = catalog::candidate_records(catalog);
    let native_ids = catalog::book_programs(book)?;
    let mut variants = vec![HashSet::new(); catalog.records.len()];
    let mut exact = BTreeSet::new();
    let mut coverage = vec![0usize; catalog.records.len()];
    let mut eligible = vec![false; catalog.records.len()];
    let mut runtime = HashSet::new();
    let mut early_records = HashSet::new();
    let mut frequency = [0usize; 123];
    let mut within = [0usize; 123];
    let mut first_state = vec![None; catalog.records.len()];
    let mut none = 0;
    let mut native_only = 0;
    let mut ambiguous = 0;
    let mut tied = 0;
    let mut unexportable = 0;
    let mut exact_baseline = 0;
    let mut rt_sets = HashSet::new();
    let mut depths = BTreeSet::new();
    let mut sample_counts = BTreeSet::new();
    let mut sample_qualities = BTreeSet::new();
    let mut per_entry = BTreeMap::<usize, usize>::new();
    let mut mapping = Vec::new();
    let mut candidate_cache = HashMap::new();
    let book_keys: HashSet<_> = entries.iter().map(|e| e.key).collect();
    let listed = read_key_list(&book.join("prebuilt-pipelines.txt"))?;
    let early = read_key_list(&book.join("early-pipelines.txt"))?;
    let mut layouts = HashMap::new();
    let mut differing_layouts = HashSet::new();
    let mut layout_differences = 0;
    for entry in entries {
        if let Some(state) = &entry.state {
            rt_sets.insert(state.words[TARGET_FORMATS].to_vec());
            depths.insert(state.words[120]);
            sample_counts.insert(state.words[121]);
            sample_qualities.insert(state.words[122]);
            let first = layouts.entry(entry.shaders.as_slice()).or_insert(state);
            if !first.same_layout(state) {
                differing_layouts.insert(entry.shaders.as_slice());
            }
        }
        let candidates = candidate_cache
            .entry(entry.shaders.clone())
            .or_insert_with(|| {
                catalog::all_native_matches(&entry.shaders, &by_shader, &by_program, &native_ids)
            });
        *per_entry.entry(candidates.len()).or_default() += 1;
        let Some(&first) = candidates.first() else {
            none += 1;
            mapping.push(None);
            continue;
        };
        native_only += usize::from(!by_shader.contains_key(&entry.shaders));
        ambiguous += usize::from(candidates.len() > 1);
        for &n in candidates.iter() {
            eligible[n] = true;
        }
        let target = entry.state.as_ref().map(|s| normalize(s.words));
        let rank = |n: usize| {
            let record = &catalog.records[n];
            let Some(orig) = &record.base else {
                return (true, true, true, usize::MAX);
            };
            let (same_layout, changes) = match (&entry.state, base(record), target.as_ref()) {
                (Some(observed), Some(base), Some(target)) => (
                    base.same_layout(observed),
                    differences(&normalize(base.words), target).count(),
                ),
                (None, None, None) => (true, 0),
                _ => (false, usize::MAX),
            };
            (
                orig.key != entry.key,
                orig.shaders != entry.shaders,
                !same_layout,
                changes,
            )
        };
        let mut selected = first;
        let mut best = rank(first);
        let mut ties = 1;
        for &n in &candidates[1..] {
            let score = rank(n);
            if score < best {
                selected = n;
                best = score;
                ties = 1;
            } else if score == best {
                ties += 1;
            }
        }
        tied += usize::from(ties > 1);
        mapping.push(Some(selected));
        coverage[selected] += 1;
        if !listed.contains(&entry.key) {
            runtime.insert(selected);
        }
        if early.contains(&entry.key) {
            early_records.insert(selected);
        }
        exact_baseline += usize::from(!best.0);
        let record = &catalog.records[selected];
        layout_differences += usize::from(
            entry
                .state
                .as_ref()
                .zip(base(record))
                .is_some_and(|(entry, base)| !entry.same_layout(base)),
        );
        let available = record
            .base
            .as_ref()
            .zip(catalog::shader_alternates(catalog, selected, entry));
        if let Some((orig, alternates)) = available {
            let changes = match (&orig.state, &entry.state) {
                (Some(orig), Some(actual)) if orig.same_layout(actual) => Some(patch(orig, actual)),
                (None, None) => Some(Vec::new()),
                _ => None,
            };
            if let Some(changes) = changes {
                exact.insert(Recipe {
                    record: selected,
                    patch: changes,
                    alternates,
                });
            } else {
                unexportable += 1;
            }
        } else {
            unexportable += 1;
        }
        if let (Some(observed), Some(target), Some(base)) = (&entry.state, target, base(record))
            && observed.same_layout(base)
        {
            for (count, (before, after)) in frequency
                .iter_mut()
                .zip(base.words.iter().zip(observed.words))
            {
                *count += usize::from(*before != after);
            }
            let first = first_state[selected].get_or_insert(observed.words);
            for (count, (before, after)) in within.iter_mut().zip(first.iter().zip(observed.words))
            {
                *count += usize::from(*before != after);
            }
            variants[selected].insert(target);
        }
    }
    let covered = coverage.iter().filter(|&&n| n > 0).count();
    let candidate_covered = eligible.iter().filter(|&&yes| yes).count();
    let mut distribution = BTreeMap::new();
    for n in coverage {
        let bucket = match n {
            0 => "0",
            1 => "1",
            2..=4 => "2–4",
            5..=9 => "5–9",
            10..=19 => "10–19",
            20..=49 => "20–49",
            50..=99 => "50–99",
            _ => "100+",
        };
        *distribution.entry(bucket).or_insert(0) += 1;
    }
    println!(
        "book entries: {}; matched: {}; unmatched: {none}; native ID only: {native_only}; ambiguous shader match: {ambiguous}; tied after ranking: {tied}",
        entries.len(),
        entries.len() - none
    );
    println!(
        "pack records: assigned {covered}, unassigned {}; shader candidates {candidate_covered}, no candidate {}; exact pack baseline keys {exact_baseline}",
        catalog.records.len() - covered,
        catalog.records.len() - candidate_covered
    );
    println!(
        "records with keys outside the recorded pack list: {}; records with a key in the early-use list: {}",
        runtime.len(),
        early_records.len()
    );
    println!(
        "exact recipes: {}; matched but cannot rebuild from the local pack: {unexportable}",
        exact.len()
    );
    println!("entries by candidate count: {per_entry:?}");
    println!("records by assigned variants: {distribution:?}");
    println!(
        "render target arrays: {}; depth formats: {depths:?}; sample counts: {sample_counts:?}; sample qualities: {sample_qualities:?}",
        rt_sets.len()
    );
    println!(
        "input layouts: {} shader sets have multiple layouts, {layout_differences} entries differ from selected baseline",
        differing_layouts.len()
    );
    println!(
        "{} listed pack keys, {} in this book; {} early keys, {} listed as pack keys",
        listed.len(),
        listed.intersection(&book_keys).count(),
        early.len(),
        early.intersection(&listed).count()
    );
    for (i, (&across, &within)) in frequency
        .iter()
        .zip(&within)
        .enumerate()
        .filter(|(_, (a, b))| **a > 0 || **b > 0)
    {
        println!(
            "state {}: {across} differ from baseline, {within} differ from first entry of record",
            fields(i)
        );
    }

    // Only the optional diagnostic report is allowed to hold the local book keys.
    super::write_mapping(mapping_out, &mapping, entries, &candidate_cache)?;
    Ok(Observed { variants, exact })
}

fn read_key_list(path: &std::path::Path) -> Result<HashSet<[u8; 16]>> {
    let text = match std::fs::read_to_string(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(HashSet::new()),
        other => other?,
    };
    Ok(text
        .lines()
        .filter_map(|line| {
            if line.len() != 32 || !line.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            Some(std::array::from_fn(|i| {
                u8::from_str_radix(&line[2 * i..2 * i + 2], 16).unwrap()
            }))
        })
        .collect())
}

#[derive(Clone, Copy, Debug)]
enum Condition {
    Global,
    Targets,
    Class,
    ClassRepeated,
}

impl Condition {
    fn accepts(self, support: &Support, class: Class) -> bool {
        match self {
            Self::Global => true,
            Self::Targets => support.targets.contains_key(&class.targets),
            Self::Class => support.classes.contains_key(&class),
            Self::ClassRepeated => support.classes.get(&class).copied().unwrap_or(0) >= 2,
        }
    }
}

fn held_out(record: &catalog::Record) -> bool {
    let Some((_, id)) = record.programs.first() else {
        return false;
    };
    blake3::hash(id).as_bytes()[0].is_multiple_of(5)
}

fn learn(
    catalog: &Catalog,
    real: &[HashSet<StateWords>],
    holdout: bool,
) -> BTreeMap<Pattern, Support> {
    let mut patterns = BTreeMap::<_, Support>::new();
    for (n, record) in catalog.records.iter().enumerate() {
        if holdout && held_out(record) {
            continue;
        }
        let Some((entry, baseline)) = record.base.as_ref().zip(base(record)) else {
            continue;
        };
        let w = normalize(baseline.words);
        let class = class(entry, &w);
        for actual in &real[n] {
            let pattern: Pattern = differences(&w, actual).collect();
            if pattern.is_empty() {
                continue;
            }
            let support = patterns.entry(pattern).or_default();
            if support.records.insert(n) {
                *support.classes.entry(class).or_default() += 1;
                *support.targets.entry(class.targets).or_default() += 1;
            }
        }
    }
    patterns
}

fn predictions(
    catalog: &Catalog,
    n: usize,
    patterns: &BTreeMap<Pattern, Support>,
    condition: Condition,
) -> Vec<(StateWords, StateWords)> {
    let record = &catalog.records[n];
    let Some((entry, original)) = record.base.as_ref().zip(base(record)) else {
        return Vec::new();
    };
    let w = normalize(original.words);
    let class = class(entry, &w);
    let mut candidates = Vec::new();
    for (pattern, support) in patterns {
        if !condition.accepts(support, class)
            || !pattern.iter().all(|&(i, a, _)| w[usize::from(i)] == a)
        {
            continue;
        }
        let mut words = original.words;
        for &(i, _, value) in pattern {
            words[usize::from(i)] = value;
        }
        let first_unused = 5 + 10 * (words[TARGET_COUNT] as usize).min(8);
        // Keep the baseline's actual tail for the book key. The model was
        // trained with this tail zeroed because it cannot affect output.
        words[first_unused..85].copy_from_slice(&original.words[first_unused..85]);
        candidates.push((normalize(words), words));
    }
    candidates
}

fn evaluate(
    catalog: &Catalog,
    real: &[HashSet<StateWords>],
    patterns: &BTreeMap<Pattern, Support>,
    holdout: bool,
) {
    for mode in [
        Condition::Global,
        Condition::Targets,
        Condition::Class,
        Condition::ClassRepeated,
    ] {
        let (mut actual, mut found, mut predicted, mut all) = (0, 0, 0, 0);
        for (n, record) in catalog.records.iter().enumerate() {
            if holdout && !held_out(record) || !holdout && real[n].is_empty() {
                continue;
            }
            let Some(base) = base(record) else { continue };
            let base = normalize(base.words);
            let options: HashSet<_> = predictions(catalog, n, patterns, mode)
                .into_iter()
                .map(|(normal, _)| normal)
                .filter(|w| *w != base)
                .collect();
            all += options.len();
            if !real[n].is_empty() {
                predicted += options.len();
                actual += real[n].len() - usize::from(real[n].contains(&base));
                found += options.intersection(&real[n]).count();
            }
        }
        println!(
            "{mode:?} {}: {found}/{actual} observed changes recalled, {found}/{predicted} predicted changes observed, {} extras on covered records, {all} predictions in evaluated split",
            if holdout { "held out" } else { "in sample" },
            predicted - found
        );
    }
}

pub fn generate(
    catalog: &Catalog,
    entries: &[Entry],
    book: &std::path::Path,
    mapping: Option<&std::path::Path>,
) -> Result<BTreeSet<Recipe>> {
    let Observed {
        variants,
        mut exact,
    } = match_book(catalog, entries, book, mapping)?;
    let validation = learn(catalog, &variants, true);
    println!(
        "{} patterns with held-out shader families",
        validation.len()
    );
    evaluate(catalog, &variants, &validation, true);
    let patterns = learn(catalog, &variants, false);
    println!("{} patterns with all shader families", patterns.len());
    evaluate(catalog, &variants, &patterns, false);
    let mut popular: Vec<_> = patterns.iter().collect();
    popular.sort_by_key(|(_, support)| std::cmp::Reverse(support.records.len()));
    for (pattern, support) in popular.into_iter().take(10) {
        let names: Vec<_> = pattern
            .iter()
            .map(|&(i, from, to)| format!("{} {from}->{to}", fields(usize::from(i))))
            .collect();
        println!(
            "pattern used by {} records: {}",
            support.records.len(),
            names.join(", ")
        );
    }

    let observed = exact.len();
    let mode = Condition::ClassRepeated;
    for (n, record) in catalog.records.iter().enumerate() {
        let Some(baseline) = &record.base else {
            continue;
        };
        let changes = baseline
            .state
            .as_ref()
            .zip(base(record))
            .map_or_else(Vec::new, |(a, b)| patch(a, b));
        exact.insert(Recipe {
            record: n,
            patch: changes,
            alternates: Vec::new(),
        });
        let Some(original) = &baseline.state else {
            continue;
        };
        for (normal, words) in predictions(catalog, n, &patterns, mode) {
            if variants[n].contains(&normal) {
                continue;
            }
            let changes = differences(&original.words, &words)
                .map(|(i, _, to)| (i, to))
                .collect();
            exact.insert(Recipe {
                record: n,
                patch: changes,
                alternates: Vec::new(),
            });
        }
    }
    println!(
        "{} observed recipes plus {} baseline and {mode:?} candidate recipes",
        observed,
        exact.len() - observed
    );
    Ok(exact)
}

pub fn export(
    catalog: &Catalog,
    entries: &[Entry],
    book: &std::path::Path,
) -> Result<BTreeSet<Recipe>> {
    Ok(match_book(catalog, entries, book, None)?.exact)
}
