//! Fold the deferred buffer steps once for the submitter's preparation passes.

use super::{FrontRefresh, HostList, PreparedStaleEntry, PtrHashMap, Step, card_steps, ranges_overlap};
use crate::record_timing::{self, Stage};
use crate::shadow::{PendingPrep, Shadow};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

type Span = (usize, usize);

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_REFRESH_PLAN").is_some_and(|v| v == "1"))
}

pub(super) fn asked_legacy(runs: &[&HostList]) -> Vec<Span> {
    let fold_started = record_timing::start();
    let mut spans = HashMap::new();
    let mut step_count = 0u64;
    for list in runs {
        let deferred = list.deferred();
        step_count += deferred.copies.len() as u64;
        for step in &deferred.copies {
            if let Step::Refresh(shadow, from, len) = step
                && !shadow.unwatched()
            {
                let to = from + len;
                let span = spans
                    .entry(Arc::as_ptr(shadow) as usize)
                    .or_insert((*from, to));
                *span = (span.0.min(*from), span.1.max(to));
            }
        }
    }
    record_timing::add_since(Stage::SubmitPlanFold, fold_started);
    let asked_started = record_timing::start();
    let copy_count = spans.len() as u64;
    let out: Vec<Span> = spans.into_values().collect();
    record_timing::add_since(Stage::SubmitPlanAsked, asked_started);
    record_timing::add_plan_stats(step_count, copy_count, out.len() as u64);
    out
}

/// Spans actually refreshed while `ask_once` stands (`VICTORY_ASK_ONCE_LEAN=1`):
/// splits per copy across intervening `Copy`/`GpuWrite`/`Run` flushes, excludes
/// refreshes after `Step::Run` (where `ask_once_end` has already cleared `ahead`)
/// unless `behind && shadow.writes_pending()` needs them for `stale_scan`.
pub(super) fn asked_lean(runs: &[&HostList], parts: &[usize], behind: bool) -> Vec<Span> {
    let fold_started = record_timing::start();
    let mut out = Vec::new();
    let has_parts = !parts.is_empty();
    let mut active: HashMap<usize, Span> = HashMap::new();
    let mut front: HashMap<usize, (Option<Span>, usize)> = HashMap::new();
    let mut stale: HashMap<usize, Span> = HashMap::new();
    let mut part = 1usize;
    let mut saw_run = false;
    let mut step_count = 0u64;

    for (i, &list) in runs.iter().enumerate() {
        if has_parts && parts.contains(&i) {
            part += 1;
        }
        let deferred = list.deferred();
        step_count += deferred.copies.len() as u64;
        for step in &deferred.copies {
            match step {
                Step::Refresh(shadow, from, len) => {
                    if *len == 0 || shadow.unwatched() {
                        continue;
                    }
                    let key = Arc::as_ptr(shadow) as usize;
                    let to = *from + *len;
                    if behind && shadow.writes_pending() {
                        stale
                            .entry(key)
                            .and_modify(|s| *s = (s.0.min(*from), s.1.max(to)))
                            .or_insert((*from, to));
                    }
                    if saw_run {
                        continue;
                    }
                    if has_parts {
                        let entry = front.entry(key).or_insert((None, 0));
                        if entry.1 != part {
                            extend(&mut entry.0, *from, to);
                            continue;
                        }
                        if let Some((fa, fb)) = entry.0
                            && fa <= *from
                            && to <= fb
                        {
                            continue;
                        }
                    }
                    active
                        .entry(key)
                        .and_modify(|s| *s = (s.0.min(*from), s.1.max(to)))
                        .or_insert((*from, to));
                }
                Step::GpuWrite(shadow, ..) => {
                    let key = Arc::as_ptr(shadow) as usize;
                    if has_parts {
                        front.entry(key).or_insert((None, 0)).1 = part;
                    }
                    if !saw_run && let Some(span) = active.remove(&key) {
                        out.push(span);
                    }
                }
                Step::Copy(..) => {
                    if !saw_run {
                        out.extend(active.drain().map(|(_, s)| s));
                    }
                }
                Step::Run(_) => {
                    if !saw_run {
                        out.extend(active.drain().map(|(_, s)| s));
                        saw_run = true;
                    }
                }
                _ => {}
            }
        }
    }
    record_timing::add_since(Stage::SubmitPlanFold, fold_started);
    let asked_started = record_timing::start();
    let copy_count = active.len().max(front.len()).max(stale.len()) as u64;
    out.extend(active.into_values());
    if has_parts {
        out.extend(front.into_values().filter_map(|(s, _)| s));
    }
    out.extend(stale.into_values());
    record_timing::add_since(Stage::SubmitPlanAsked, asked_started);
    record_timing::add_plan_stats(step_count, copy_count, out.len() as u64);
    out
}

/// Build the pre-Run CPU refresh batches, including the joined front and
/// only the intersections the stale scan can read behind a flight.
pub(super) fn asked_for_submit(
    runs: &[&HostList],
    parts: &[usize],
    behind: bool,
    join: bool,
    taken: Option<&card_steps::Taken>,
) -> Vec<Span> {
    struct Reads {
        shadow: Arc<Shadow>,
        watched: bool,
        active: Option<Span>,
        front: Option<Span>,
        stale: Option<Span>,
        part_written: usize,
    }

    let fold_started = record_timing::start();
    let mut indices = PtrHashMap::default();
    let mut reads: Vec<Reads> = Vec::new();
    let mut last = (0, 0);
    let mut out = Vec::new();
    let mut before_run = true;
    let mut front_stands = !parts.is_empty();
    let mut part = 1;
    let mut step_count = 0u64;
    for (n, list) in runs.iter().enumerate() {
        part += usize::from(parts.contains(&n));
        let title_list = behind && !card_steps::is_own(list);
        let deferred = list.deferred();
        step_count += deferred.copies.len() as u64;
        for (i, step) in deferred.copies.iter().enumerate() {
            let shadow = match step {
                Step::Refresh(shadow, ..) | Step::GpuWrite(shadow, ..) => shadow,
                Step::Copy(dst, _, len) if before_run && taken.is_none_or(|taken| !taken.takes(list, i)) => {
                    for r in &mut reads {
                        if r.active.is_some_and(|(from, to)| {
                            !join || (*len != 0 && ranges_overlap(from, to, *dst, dst.saturating_add(*len)))
                        }) {
                            out.extend(r.active.take());
                        }
                    }
                    front_stands = false;
                    continue;
                }
                Step::Run(_) if before_run => {
                    for r in &mut reads {
                        out.extend(r.active.take());
                    }
                    before_run = false;
                    continue;
                }
                _ => continue,
            };
            let key = Arc::as_ptr(shadow) as usize;
            if last.0 != key {
                let index = *indices.entry(key).or_insert_with(|| {
                    let index = reads.len();
                    reads.push(Reads {
                        shadow: shadow.clone(),
                        watched: !shadow.unwatched(),
                        active: None,
                        front: None,
                        stale: None,
                        part_written: 0,
                    });
                    index
                });
                last = (key, index);
            }
            let r = &mut reads[last.1];
            if !r.watched {
                continue;
            }
            match step {
                Step::Refresh(_, from, len) if *len != 0 => {
                    let to = from + len;
                    if title_list {
                        extend(&mut r.stale, *from, to);
                    }
                    if !parts.is_empty() && r.part_written != part {
                        extend(&mut r.front, *from, to);
                        if front_stands {
                            continue;
                        }
                    }
                    if before_run {
                        extend(&mut r.active, *from, to);
                    }
                }
                Step::GpuWrite(_, at, len) => {
                    r.part_written = part;
                    if r.active.is_some_and(|(from, to)| !join || ranges_overlap(from, to, *at, at.saturating_add(*len))) {
                        out.extend(r.active.take());
                    }
                }
                _ => {}
            }
        }
    }
    record_timing::add_since(Stage::SubmitPlanFold, fold_started);
    let asked_started = record_timing::start();
    let copy_count = reads.len() as u64;
    for r in reads {
        out.extend(r.active);
        out.extend(r.front);
        if let Some((from, to)) = r.stale
            && let Some(prep) = r.shadow.stale_scan_prepare(from, to - from)
        {
            out.extend(prep.busy);
        }
    }
    record_timing::add_since(Stage::SubmitPlanAsked, asked_started);
    record_timing::add_plan_stats(step_count, copy_count, out.len() as u64);
    out
}

struct Copy {
    shadow: Arc<Shadow>,
    asked: Option<Span>,
    title: Option<Span>,
    front: Option<Span>,
    written_in: usize,
}

impl Copy {
    fn new(shadow: &Arc<Shadow>) -> Self {
        Self {
            shadow: shadow.clone(),
            asked: None,
            title: None,
            front: None,
            written_in: 0,
        }
    }
}

#[derive(Default)]
pub(super) struct Plan<'a> {
    copies: Vec<Copy>,
    /// First refresh order, independent of any earlier GpuWrite or host list.
    title_order: Vec<usize>,
    own: Vec<&'a HostList>,
}

fn extend(span: &mut Option<Span>, from: usize, to: usize) {
    *span = Some(span.map_or((from, to), |(a, b)| (a.min(from), b.max(to))));
}

impl<'a> Plan<'a> {
    pub(super) fn new(
        runs: &[&'a HostList],
        parts: &[usize],
        ask: bool,
        stale: bool,
        front: bool,
    ) -> Self {
        let fold_started = record_timing::start();
        let mut plan = Self::default();
        let mut indices = HashMap::new();
        let mut last = (0, 0);
        let mut part = 1;
        let mut step_count = 0u64;
        for (i, &list) in runs.iter().enumerate() {
            if front && parts.contains(&i) {
                part += 1;
            }
            let own = stale && card_steps::is_own(list);
            if own {
                plan.own.push(list);
                if !ask && !front {
                    continue;
                }
            }
            let deferred = list.deferred();
            step_count += deferred.copies.len() as u64;
            for step in &deferred.copies {
                let shadow = match step {
                    Step::Refresh(shadow, ..) => shadow,
                    Step::GpuWrite(shadow, ..) if front => shadow,
                    _ => continue,
                };
                let key = Arc::as_ptr(shadow) as usize;
                if last.0 != key {
                    let index = *indices.entry(key).or_insert_with(|| {
                        let i = plan.copies.len();
                        plan.copies.push(Copy::new(shadow));
                        i
                    });
                    last = (key, index);
                }
                let copy = &mut plan.copies[last.1];
                match step {
                    Step::Refresh(_, from, len) => {
                        let to = from + len;
                        if ask {
                            extend(&mut copy.asked, *from, to);
                        }
                        if stale && !own {
                            if copy.title.is_none() {
                                plan.title_order.push(last.1);
                            }
                            extend(&mut copy.title, *from, to);
                        }
                        if front && copy.written_in != part {
                            extend(&mut copy.front, *from, to);
                        }
                    }
                    Step::GpuWrite(..) => copy.written_in = part,
                    _ => unreachable!(),
                }
            }
        }
        record_timing::add_since(Stage::SubmitPlanFold, fold_started);
        record_timing::add_plan_stats(step_count, plan.copies.len() as u64, 0);
        plan
    }

    pub(super) fn asked(&self) -> Vec<Span> {
        let asked_started = record_timing::start();
        let out: Vec<Span> = self
            .copies
            .iter()
            .filter(|copy| !copy.shadow.unwatched())
            .filter_map(|copy| copy.asked)
            .collect();
        record_timing::add_since(Stage::SubmitPlanAsked, asked_started);
        record_timing::add_plan_stats(0, 0, out.len() as u64);
        out
    }

    pub(super) fn pending(&self, own_stale: &mut Vec<Span>) -> Vec<(Arc<Shadow>, usize, usize)> {
        // Host-list reads merge in their original order. Title writers can
        // only land while the submission lock is held, so one check suffices.
        for list in &self.own {
            card_steps::merge_own(list, own_stale);
        }
        self.title_order
            .iter()
            .filter_map(|&i| {
                let copy = &self.copies[i];
                if !copy.shadow.writes_pending() {
                    return None;
                }
                copy.title.map(|(from, to)| (copy.shadow.clone(), from, to))
            })
            .collect()
    }

    pub(super) fn front(&self) -> FrontRefresh {
        let mut front = FrontRefresh {
            spans: Vec::new(),
            copies: HashMap::new(),
        };
        for copy in &self.copies {
            if let Some((from, to)) = copy.front
                && from < to
            {
                let key = Arc::as_ptr(&copy.shadow) as usize;
                front.spans.push((key, from, to));
                front.copies.insert(key, copy.shadow.clone());
            }
        }
        front
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AskMode {
    None,
    Legacy,
    Lean,
    ForSubmit { join: bool },
}

struct PlanEntry {
    shadow: Arc<Shadow>,
    key: usize,
    watched: bool,
    asked_legacy: Option<Span>,
    active: Option<Span>,
    in_active: bool,
    lean_front: Option<Span>,
    lean_written_in: usize,
    front: Option<Span>,
    front_written_in: usize,
    title: Option<Span>,
    stale_asked: Option<Span>,
}

impl PlanEntry {
    #[inline]
    fn new(shadow: &Arc<Shadow>, key: usize) -> Self {
        Self {
            shadow: shadow.clone(),
            key,
            watched: !shadow.unwatched(),
            asked_legacy: None,
            active: None,
            in_active: false,
            lean_front: None,
            lean_written_in: 0,
            front: None,
            front_written_in: 0,
            title: None,
            stale_asked: None,
        }
    }
}

#[derive(Default)]
struct PlanScratch {
    indices: PtrHashMap<usize, usize>,
    entries: Vec<PlanEntry>,
    active_list: Vec<usize>,
    title_order: Vec<usize>,
    own_indices: Vec<usize>,
}

impl PlanScratch {
    fn clear(&mut self) {
        self.indices.clear();
        self.entries.clear();
        self.active_list.clear();
        self.title_order.clear();
        self.own_indices.clear();
    }
}

static REUSED_PLAN: Mutex<Option<PlanScratch>> = Mutex::new(None);

/// Single-pass reusable fold of deferred buffer steps across `runs`
/// (`VICTORY_PLAN_LEAN=1`), feeding `asked`, `stale_scan`, and `front_refresh`
/// from one traversal while reusing per-submission buffers.
pub(super) struct LeanPlan {
    scratch: PlanScratch,
    asked_out: Option<Vec<Span>>,
    ask_mode: AskMode,
    has_parts: bool,
    step_count: u64,
}

impl Drop for LeanPlan {
    fn drop(&mut self) {
        self.scratch.clear();
        let mut slot = REUSED_PLAN.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = std::mem::take(&mut self.scratch);
        let replace = slot
            .as_ref()
            .is_none_or(|prev| scratch.entries.capacity() >= prev.entries.capacity());
        if replace {
            *slot = Some(scratch);
        }
    }
}

impl LeanPlan {
    pub(super) fn build(
        runs: &[&HostList],
        parts: &[usize],
        ask_mode: AskMode,
        stale: bool,
        front: bool,
        taken: Option<&card_steps::Taken>,
    ) -> Self {
        let fold_started = record_timing::start();
        let mut scratch = REUSED_PLAN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        scratch.clear();

        let has_parts = !parts.is_empty();
        let want_asked = ask_mode != AskMode::None;
        let mut asked_out = want_asked.then(|| Vec::with_capacity(64));
        let need_gpu_writes = front || matches!(ask_mode, AskMode::Lean | AskMode::ForSubmit { .. });
        let is_for_submit = matches!(ask_mode, AskMode::ForSubmit { .. });
        let is_lean = ask_mode == AskMode::Lean;
        let is_legacy = ask_mode == AskMode::Legacy;
        let join = matches!(ask_mode, AskMode::ForSubmit { join: true });

        let mut cache: [(usize, usize); 16] = [(0, usize::MAX); 16];
        let mut part = 1usize;
        let mut saw_run = false;
        let mut front_stands = has_parts;
        let mut step_count = 0u64;

        for (list_idx, &list) in runs.iter().enumerate() {
            if (front || is_lean || is_for_submit) && has_parts && parts.contains(&list_idx) {
                part += 1;
            }
            let own = stale && card_steps::is_own(list);
            if own {
                scratch.own_indices.push(list_idx);
                if !want_asked && !front {
                    continue;
                }
            }
            let deferred = list.deferred();
            let steps = &deferred.copies;
            step_count += steps.len() as u64;
            for (step_idx, step) in steps.iter().enumerate() {
                let shadow = match step {
                    Step::Refresh(shadow, ..) => shadow,
                    Step::GpuWrite(shadow, ..) if need_gpu_writes => shadow,
                    Step::Copy(dst, _, len) => {
                        if !saw_run {
                            if is_lean {
                                if let Some(out) = asked_out.as_mut() {
                                    for &idx in &scratch.active_list {
                                        let e = &mut scratch.entries[idx];
                                        if let Some(span) = e.active.take() {
                                            out.push(span);
                                        }
                                        e.in_active = false;
                                    }
                                    scratch.active_list.clear();
                                }
                            } else if is_for_submit && taken.is_none_or(|t| !t.takes(list, step_idx)) {
                                if let Some(out) = asked_out.as_mut() {
                                    let end = dst.saturating_add(*len);
                                    let entries = &mut scratch.entries;
                                    scratch.active_list.retain(|&idx| {
                                        let e = &mut entries[idx];
                                        if let Some((from, to)) = e.active {
                                            if !join || (*len != 0 && ranges_overlap(from, to, *dst, end)) {
                                                out.push((from, to));
                                                e.active = None;
                                                e.in_active = false;
                                                return false;
                                            }
                                            true
                                        } else {
                                            e.in_active = false;
                                            false
                                        }
                                    });
                                }
                                front_stands = false;
                            }
                        }
                        continue;
                    }
                    Step::Run(_) => {
                        if !saw_run && (is_lean || is_for_submit) {
                            if let Some(out) = asked_out.as_mut() {
                                for &idx in &scratch.active_list {
                                    let e = &mut scratch.entries[idx];
                                    if let Some(span) = e.active.take() {
                                        out.push(span);
                                    }
                                    e.in_active = false;
                                }
                                scratch.active_list.clear();
                            }
                            saw_run = true;
                        }
                        continue;
                    }
                    _ => continue,
                };

                let key = Arc::as_ptr(shadow) as usize;
                let slot = (key >> 6) & 15;
                let idx = if cache[slot].0 == key {
                    cache[slot].1
                } else {
                    let idx = *scratch.indices.entry(key).or_insert_with(|| {
                        let idx = scratch.entries.len();
                        scratch.entries.push(PlanEntry::new(shadow, key));
                        idx
                    });
                    cache[slot] = (key, idx);
                    idx
                };
                let e = &mut scratch.entries[idx];

                match step {
                    Step::Refresh(_, from, len) => {
                        let to = *from + *len;
                        if stale && !own {
                            if e.title.is_none() {
                                scratch.title_order.push(idx);
                            }
                            extend(&mut e.title, *from, to);
                        }
                        if front && e.front_written_in != part {
                            extend(&mut e.front, *from, to);
                        }
                        if is_legacy {
                            if e.watched {
                                extend(&mut e.asked_legacy, *from, to);
                            }
                        } else if *len != 0 && e.watched {
                            if is_lean {
                                if stale {
                                    extend(&mut e.stale_asked, *from, to);
                                }
                                if !saw_run {
                                    let mut add_active = true;
                                    if has_parts {
                                        if e.lean_written_in != part {
                                            extend(&mut e.lean_front, *from, to);
                                            add_active = false;
                                        } else if let Some((fa, fb)) = e.lean_front
                                            && fa <= *from
                                            && to <= fb
                                        {
                                            add_active = false;
                                        }
                                    }
                                    if add_active {
                                        if !e.in_active {
                                            e.in_active = true;
                                            scratch.active_list.push(idx);
                                        }
                                        extend(&mut e.active, *from, to);
                                    }
                                }
                            } else if is_for_submit {
                                if stale && !own {
                                    extend(&mut e.stale_asked, *from, to);
                                }
                                let mut add_active = !saw_run;
                                if has_parts && e.lean_written_in != part {
                                    extend(&mut e.lean_front, *from, to);
                                    if front_stands {
                                        add_active = false;
                                    }
                                }
                                if add_active {
                                    if !e.in_active {
                                        e.in_active = true;
                                        scratch.active_list.push(idx);
                                    }
                                    extend(&mut e.active, *from, to);
                                }
                            }
                        }
                    }
                    Step::GpuWrite(_, at, len) => {
                        if front {
                            e.front_written_in = part;
                        }
                        if is_lean {
                            if has_parts {
                                e.lean_written_in = part;
                            }
                            if !saw_run && let Some(span) = e.active.take() {
                                if let Some(out) = asked_out.as_mut() {
                                    out.push(span);
                                }
                            }
                        } else if is_for_submit && e.watched {
                            e.lean_written_in = part;
                            if let Some((from, to)) = e.active
                                && (!join || ranges_overlap(from, to, *at, at.saturating_add(*len)))
                            {
                                e.active = None;
                                if let Some(out) = asked_out.as_mut() {
                                    out.push((from, to));
                                }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }

        record_timing::add_since(Stage::SubmitPlanFold, fold_started);
        record_timing::add_plan_stats(step_count, scratch.entries.len() as u64, 0);

        Self {
            scratch,
            asked_out,
            ask_mode,
            has_parts,
            step_count,
        }
    }

    pub(super) fn take_asked(&mut self) -> Option<Vec<Span>> {
        let mut out = self.asked_out.take()?;
        let asked_started = record_timing::start();
        out.reserve(self.scratch.entries.len());
        match self.ask_mode {
            AskMode::None => {}
            AskMode::Legacy => {
                for e in &self.scratch.entries {
                    if let Some(span) = e.asked_legacy {
                        out.push(span);
                    }
                }
            }
            AskMode::Lean => {
                for e in &mut self.scratch.entries {
                    if let Some(span) = e.active.take() {
                        out.push(span);
                    }
                }
                if self.has_parts {
                    for e in &mut self.scratch.entries {
                        if let Some(span) = e.lean_front.take() {
                            out.push(span);
                        }
                    }
                }
                for e in &self.scratch.entries {
                    if let Some(span) = e.stale_asked
                        && e.shadow.writes_pending()
                    {
                        out.push(span);
                    }
                }
            }
            AskMode::ForSubmit { .. } => {
                for e in &mut self.scratch.entries {
                    if let Some(span) = e.active.take() {
                        out.push(span);
                    }
                    if let Some(span) = e.lean_front.take() {
                        out.push(span);
                    }
                    if let Some((from, to)) = e.stale_asked {
                        e.shadow.extend_pending_busy(from, to - from, &mut out);
                    }
                }
            }
        }
        record_timing::add_since(Stage::SubmitPlanAsked, asked_started);
        record_timing::add_plan_stats(0, 0, out.len() as u64);
        let _ = self.step_count;
        Some(out)
    }

    pub(super) fn pending(&self, runs: &[&HostList], own_stale: &mut Vec<Span>) -> Vec<(Arc<Shadow>, usize, usize)> {
        for &idx in &self.scratch.own_indices {
            card_steps::merge_own(runs[idx], own_stale);
        }
        self.scratch
            .title_order
            .iter()
            .filter_map(|&i| {
                let copy = &self.scratch.entries[i];
                if !copy.shadow.writes_pending() {
                    return None;
                }
                copy.title.map(|(from, to)| (copy.shadow.clone(), from, to))
            })
            .collect()
    }

    pub(super) fn prepare_stale(
        &self,
        runs: &[&HostList],
        in_air: &[usize],
        landing: &[usize],
        lean: bool,
        own_stale: &mut Vec<Span>,
    ) -> (Vec<PreparedStaleEntry>, u64) {
        for &idx in &self.scratch.own_indices {
            card_steps::merge_own(runs[idx], own_stale);
        }
        let mut no_flight_copies = 0u64;
        let mut prepared = Vec::new();
        for &i in &self.scratch.title_order {
            let copy = &self.scratch.entries[i];
            let Some((from, to)) = copy.title else {
                continue;
            };
            if from >= to {
                if !copy.shadow.writes_pending() {
                    continue;
                }
                prepared.push(PreparedStaleEntry {
                    shadow: copy.shadow.clone(),
                    from,
                    to,
                    skip_no_flight: false,
                    prep: None,
                });
                continue;
            }
            let has_in_air = in_air.binary_search(&copy.key).is_ok();
            let skip_no_flight = !has_in_air && lean && landing.binary_search(&copy.key).is_err();
            let prep = if skip_no_flight {
                if !copy.shadow.writes_pending() {
                    continue;
                }
                None
            } else {
                match copy.shadow.stale_scan_prepare_if_pending(from, to - from) {
                    PendingPrep::NotPending => continue,
                    PendingPrep::OutOfRange => None,
                    PendingPrep::Prepared(p) => Some(p),
                }
            };
            if !has_in_air {
                no_flight_copies += 1;
            }
            prepared.push(PreparedStaleEntry {
                shadow: copy.shadow.clone(),
                from,
                to,
                skip_no_flight,
                prep,
            });
        }
        (prepared, no_flight_copies)
    }

    pub(super) fn front(&self) -> FrontRefresh {
        let mut front = FrontRefresh {
            spans: Vec::new(),
            copies: HashMap::new(),
        };
        for copy in &self.scratch.entries {
            if let Some((from, to)) = copy.front
                && from < to
            {
                front.spans.push((copy.key, from, to));
                front.copies.insert(copy.key, copy.shadow.clone());
            }
        }
        front
    }

    pub(super) fn front_entries(&self) -> impl Iterator<Item = (usize, &Arc<Shadow>, usize, usize)> {
        self.scratch.entries.iter().filter_map(|copy| {
            copy.front
                .filter(|&(from, to)| from < to)
                .map(|(from, to)| (copy.key, &copy.shadow, from, to))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{Batch, host, pending_refresh_spans};
    use crate::shadow;
    use crate::watch::PAGE;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn one_refresh_plan_matches_separate_passes_across_joined_parts() {
        let Some(host) = host() else { return };
        let _turn = crate::watch::ask_once_turn();
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!title.is_null());
        let a = title as usize;
        let b = a + PAGE;
        shadow::register(1, a as u64, PAGE as u64);
        shadow::register(1, b as u64, PAGE as u64);
        let first = shadow::find(a as u64, PAGE as u64).unwrap();
        let second = shadow::find(b as u64, PAGE as u64).unwrap();

        let before = host.new_list().unwrap();
        before.defer_gpu_write(&first, a, PAGE);
        before.defer_refresh(&second, b + 16, 8);
        before.defer_refresh(&first, a + 32, 8);
        let after = host.new_list().unwrap();
        after.defer_refresh(&first, a + 64, 16);
        after.defer_gpu_write(&first, a, PAGE);
        after.defer_refresh(&first, a + 128, 4);
        after.defer_refresh(&second, b + 8, 4);
        let runs = [&before, &after, &after];
        let parts = [1];
        let plan = Plan::new(&runs, &parts, true, true, true);

        let mut expected = asked_legacy(&runs);
        let mut actual = plan.asked();
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(actual, expected);
        assert_eq!(actual, [(a + 32, a + 132), (b + 8, b + 24)]);
        let actual = plan.front();
        let legacy = Batch::plan_front(&runs, &parts);
        assert_eq!(actual.spans, legacy.spans);
        assert_eq!(
            actual.spans,
            [
                (Arc::as_ptr(&first) as usize, a + 64, a + 80),
                (Arc::as_ptr(&second) as usize, b + 8, b + 24),
            ]
        );

        first.writing(a, PAGE);
        second.writing(b, PAGE);
        let spans = |copies: Vec<(Arc<Shadow>, usize, usize)>| {
            copies
                .into_iter()
                .map(|(copy, from, to)| (copy.id(), from, to))
                .collect::<Vec<_>>()
        };
        let actual = spans(plan.pending(&mut Vec::new()));
        assert_eq!(actual, spans(pending_refresh_spans(&runs, &mut Vec::new())));
        assert_eq!(
            actual,
            [(second.id(), b + 8, b + 24), (first.id(), a + 32, a + 132)]
        );
        first.copy_back_done(&[(a, a + PAGE)]);
        assert_eq!(
            spans(plan.pending(&mut Vec::new())),
            [(second.id(), b + 8, b + 24)]
        );
        second.copy_back_done(&[(b, b + PAGE)]);

        shadow::unregister(1, a as u64);
        shadow::unregister(1, b as u64);
        assert_ne!(unsafe { VirtualFree(title, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn asked_lean_splits_across_flushes_and_drops_post_run_unless_pending() {
        let Some(host) = host() else { return };
        let _turn = crate::watch::ask_once_turn();
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!title.is_null());
        let a = title as usize;
        shadow::register(1, a as u64, (4 * PAGE) as u64);
        let s = shadow::find(a as u64, (4 * PAGE) as u64).unwrap();

        let l1 = host.new_list().unwrap();
        // Same batch: merged into [a, a + 2*PAGE)
        l1.defer_refresh(&s, a, 64);
        l1.defer_refresh(&s, a + PAGE, 64);
        // Copy flushes batch, so next refresh starts a new span instead of spanning the gap.
        l1.deferred().copies.push(Step::Copy(a, a, 0));
        l1.defer_refresh(&s, a + 3 * PAGE, 64);
        // GpuWrite flushes `s` (when no joined parts), separating pre-write and post-write spans.
        l1.defer_gpu_write(&s, a + 3 * PAGE, 64);
        l1.defer_refresh(&s, a + 2 * PAGE, 64);

        let l2 = host.new_list().unwrap();
        l2.deferred().copies.push(Step::Run(Box::new(|| {})));
        // After Step::Run (`ask_once_end`), only needed if `behind && writes_pending()`.
        l2.defer_refresh(&s, a + 2 * PAGE + 128, 64);

        let runs = [&l1, &l2];
        let mut got = asked_lean(&runs, &[], false);
        got.sort_unstable();
        assert_eq!(
            got,
            [
                (a, a + PAGE + 64),
                (a + 2 * PAGE, a + 2 * PAGE + 64),
                (a + 3 * PAGE, a + 3 * PAGE + 64),
            ]
        );

        // With `behind = true` and `writes_pending()`, `stale_scan` still queries the full pending span.
        s.writing(a + 2 * PAGE, 256);
        let mut got_pending = asked_lean(&runs, &[], true);
        got_pending.sort_unstable();
        assert!(got_pending.contains(&(a, a + 3 * PAGE + 64)));
        s.copy_back_done(&[(a + 2 * PAGE, a + 2 * PAGE + 256)]);

        shadow::unregister(1, a as u64);
        assert_ne!(unsafe { VirtualFree(title, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn plan_lean_switch_defaults_off_and_accepts_one() {
        assert!(!crate::host::plan_lean_from(None));
        assert!(!crate::host::plan_lean_from(Some("")));
        assert!(!crate::host::plan_lean_from(Some("0")));
        assert!(crate::host::plan_lean_from(Some("1")));
        assert!(crate::host::plan_lean_from(Some(" 1 ")));
    }

    #[test]
    fn lean_plan_matches_legacy_asked_pending_and_front_over_random_sequences() {
        let Some(host) = host() else { return };
        let _turn = crate::watch::ask_once_turn();
        const SHADOWS: usize = 5;
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SHADOWS * 4 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!title.is_null());
        let base = title as usize;
        let mut shadows = Vec::with_capacity(SHADOWS);
        for i in 0..SHADOWS {
            let addr = base + i * 4 * PAGE;
            shadow::register(1, addr as u64, (4 * PAGE) as u64);
            shadows.push(shadow::find(addr as u64, (4 * PAGE) as u64).unwrap());
        }
        // Make shadow 4 unwatched (by unregistering? no, keep registered and test watched + pending states).
        // Mark shadow 2 and 4 with pending shader writes for some seeds.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for case in 0..48 {
            let pending_mask = case % 4;
            for (idx, s) in shadows.iter().enumerate() {
                let addr = base + idx * 4 * PAGE;
                if (pending_mask & 1) != 0 && idx % 2 == 0 {
                    s.writing(addr, PAGE);
                }
            }

            let list_count = 1 + (next() % 5) as usize;
            let mut lists = Vec::with_capacity(list_count);
            for _ in 0..list_count {
                let l = host.new_list().unwrap();
                let step_count = 4 + (next() % 24) as usize;
                for _ in 0..step_count {
                    let s_idx = (next() % SHADOWS as u64) as usize;
                    let s = &shadows[s_idx];
                    let s_base = base + s_idx * 4 * PAGE;
                    match next() % 10 {
                        0..=5 => {
                            let off = ((next() % 32) as usize) * 64;
                            let len = if next() % 11 == 0 {
                                0
                            } else {
                                16 + ((next() % 16) as usize) * 16
                            };
                            l.defer_refresh(s, s_base + off, len);
                        }
                        6..=7 => {
                            let off = ((next() % 16) as usize) * 128;
                            let len = 64 + ((next() % 8) as usize) * 64;
                            l.defer_gpu_write(s, s_base + off, len);
                        }
                        8 => {
                            let dst = base + ((next() % 16) as usize) * 128;
                            let src = base + 4 * PAGE + ((next() % 16) as usize) * 128;
                            let len = if next() % 5 == 0 { 0 } else { 64 };
                            l.deferred().copies.push(Step::Copy(dst, src, len));
                        }
                        _ => {
                            if next() % 3 == 0 {
                                l.deferred().copies.push(Step::Run(Box::new(|| {})));
                            } else {
                                l.deferred().copies.push(Step::Host(Box::new(|| {}), (s_base, s_base + 64)));
                            }
                        }
                    }
                }
                lists.push(l);
            }
            let runs: Vec<&crate::host::HostList> = lists.iter().collect();
            let mut parts = Vec::new();
            for i in 1..list_count {
                if next() % 2 == 0 {
                    parts.push(i);
                }
            }

            let behind = (case % 2) == 0;
            let join = ((case / 2) % 2) == 0;
            let front_needed = !parts.is_empty();

            // 1) Legacy mode
            let mut legacy_lp = LeanPlan::build(&runs, &parts, AskMode::Legacy, behind, front_needed, None);
            let mut got_legacy = legacy_lp.take_asked().unwrap();
            let mut exp_legacy = asked_legacy(&runs);
            got_legacy.sort_unstable();
            exp_legacy.sort_unstable();
            assert_eq!(got_legacy, exp_legacy, "case {case} legacy asked");

            // 2) Lean mode
            let mut lean_lp = LeanPlan::build(&runs, &parts, AskMode::Lean, behind, front_needed, None);
            let mut got_lean = lean_lp.take_asked().unwrap();
            let mut exp_lean = asked_lean(&runs, &parts, behind);
            got_lean.sort_unstable();
            exp_lean.sort_unstable();
            assert_eq!(got_lean, exp_lean, "case {case} lean asked");

            // 3) ForSubmit mode
            let mut submit_lp = LeanPlan::build(&runs, &parts, AskMode::ForSubmit { join }, behind, front_needed, None);
            let mut got_submit = submit_lp.take_asked().unwrap();
            let mut exp_submit = asked_for_submit(&runs, &parts, behind, join, None);
            got_submit.sort_unstable();
            exp_submit.sort_unstable();
            assert_eq!(got_submit, exp_submit, "case {case} for_submit asked");

            // 4) Pending spans (exact order)
            if behind {
                let spans_ids = |v: Vec<(Arc<Shadow>, usize, usize)>| -> Vec<(u64, usize, usize)> {
                    v.into_iter().map(|(s, f, t)| (s.id(), f, t)).collect()
                };
                let mut own_lean = Vec::new();
                let mut own_legacy = Vec::new();
                let got_pending = spans_ids(submit_lp.pending(&runs, &mut own_lean));
                let exp_pending = spans_ids(pending_refresh_spans(&runs, &mut own_legacy));
                assert_eq!(got_pending, exp_pending, "case {case} pending spans");
                assert_eq!(own_lean, own_legacy, "case {case} own_stale");
            }

            // 5) Front spans (exact order)
            if front_needed {
                let got_front = submit_lp.front();
                let exp_front = Batch::plan_front(&runs, &parts);
                assert_eq!(got_front.spans, exp_front.spans, "case {case} front spans");
                for &(key, _, _) in &got_front.spans {
                    assert!(got_front.copies.contains_key(&key));
                    assert!(exp_front.copies.contains_key(&key));
                }
            }

            for (idx, s) in shadows.iter().enumerate() {
                let addr = base + idx * 4 * PAGE;
                if (pending_mask & 1) != 0 && idx % 2 == 0 {
                    s.copy_back_done(&[(addr, addr + PAGE)]);
                }
            }
        }

        for i in 0..SHADOWS {
            let addr = base + i * 4 * PAGE;
            shadow::unregister(1, addr as u64);
        }
        assert_ne!(unsafe { VirtualFree(title, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn front_refresh_and_deferred_refreshed_bytes_match_with_plan_lean_on_and_off() {
        let Some(host) = host() else { return };
        let _turn = crate::watch::ask_once_turn();
        const SHADOWS: usize = 3;
        const WRITE_WATCH: u32 = 0x20_0000;
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SHADOWS * 2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!title.is_null());
        let base = title as usize;
        let scratch_src = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!scratch_src.is_null());

        let (read_buf, read_ptr) = host.shared_buffer((SHADOWS * 2 * PAGE) as u64).unwrap();
        let read_addr = read_ptr as usize;

        let run_with = |plan_on: bool, parallel: bool, seed_init: u64| -> Vec<u8> {
            unsafe { std::ptr::write_bytes(read_addr as *mut u8, 0xaa, SHADOWS * 2 * PAGE) };
            let id_base: usize = if plan_on { 8100 } else { 8000 } + usize::from(parallel) * 200;
            let mut shadows = Vec::with_capacity(SHADOWS);
            for i in 0..SHADOWS {
                let addr = base + i * 2 * PAGE;
                shadow::register(id_base + i, addr as u64, (2 * PAGE) as u64);
                shadows.push(shadow::find(addr as u64, (2 * PAGE) as u64).unwrap());
            }

            // Reset title memory and shadow copies deterministically.
            for i in 0..(SHADOWS * 2 * PAGE) {
                unsafe { (base as *mut u8).add(i).write(((i * 31 + 7) & 0xff) as u8) };
            }
            for i in 0..PAGE {
                unsafe { (scratch_src as *mut u8).add(i).write(((i * 17 + 3) & 0xff) as u8) };
            }
            // Initial refresh so copies hold baseline before test submission.
            {
                let init_list = host.new_list().unwrap();
                for (i, s) in shadows.iter().enumerate() {
                    s.refresh(&init_list, (base + i * 2 * PAGE) as u64, (2 * PAGE) as u64);
                }
                init_list.close();
                host.execute(&[&init_list]);
            }

            let mut seed = seed_init;
            let mut next = || -> u64 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };

            // Mutate title memory deterministically before deferred steps.
            for (i, _) in shadows.iter().enumerate() {
                let addr = base + i * 2 * PAGE;
                for k in 0..16 {
                    let off = ((next() % 128) as usize) * 32;
                    let v = (next() & 0xff) as u8;
                    unsafe { (addr as *mut u8).add(off + k % 8).write(v) };
                }
            }

            let list_count = 3usize;
            let mut lists = Vec::with_capacity(list_count);
            for li in 0..list_count {
                let l = host.new_list().unwrap();
                for _ in 0..18 {
                    let s_idx = (next() % SHADOWS as u64) as usize;
                    let s = &shadows[s_idx];
                    let s_base = base + s_idx * 2 * PAGE;
                    match next() % 8 {
                        0..=4 => {
                            let off = ((next() % 64) as usize) * 64;
                            let len = 32 + ((next() % 4) as usize) * 32;
                            l.defer_refresh(s, s_base + off, len);
                        }
                        5 => {
                            let off = ((next() % 32) as usize) * 64;
                            l.defer_gpu_write(s, s_base + off, 64);
                        }
                        6 => {
                            let dst_s = (next() % SHADOWS as u64) as usize;
                            let dst_off = ((next() % 32) as usize) * 64;
                            let src_off = ((next() % 16) as usize) * 64;
                            l.deferred().copies.push(Step::Copy(
                                base + dst_s * 2 * PAGE + dst_off,
                                scratch_src as usize + src_off,
                                64,
                            ));
                        }
                        _ => {
                            let cap_addr = base + ((next() % SHADOWS as u64) as usize) * 2 * PAGE + 128;
                            l.deferred().copies.push(Step::Run(Box::new(move || unsafe {
                                (cap_addr as *mut u8).write(0x5a);
                            })));
                        }
                    }
                }
                if li + 1 == list_count {
                    // Copy all shadow buffers into read_buf after deferred refreshes run.
                    for (si, s) in shadows.iter().enumerate() {
                        l.buffer_state(&s.buffer, crate::host::BUFFER_READ);
                        unsafe {
                            l.list.CopyBufferRegion(
                                &read_buf,
                                (si * 2 * PAGE) as u64,
                                &s.buffer,
                                0,
                                (2 * PAGE) as u64,
                            );
                        }
                    }
                }
                l.close();
                lists.push(l);
            }

            let order = vec![0usize, 1usize, 2usize];
            let parts = [1usize, 2usize];
            let detached: Vec<_> = lists.into_iter().map(crate::list::Detached::ours).collect();
            crate::host::with_prep_stale_parallel(parallel, || {
                crate::host::with_plan_lean(plan_on, || {
                    host.execute_parts(detached, order, &parts);
                });
            });
            // `execute_parts` submits asynchronously (`late = true`); flush & wait for GPU completion.
            let sync = host.new_list().unwrap();
            sync.close();
            host.execute(&[&sync]);

            let bytes = unsafe { std::slice::from_raw_parts(read_ptr, SHADOWS * 2 * PAGE) }.to_vec();
            assert_ne!(bytes, vec![0xaa; SHADOWS * 2 * PAGE], "CopyBufferRegion must have executed");
            for i in 0..SHADOWS {
                let addr = base + i * 2 * PAGE;
                shadow::unregister(id_base + i, addr as u64);
            }
            bytes
        };

        for parallel in [false, true] {
            for seed in [0x1234_5678_9abc_def0u64, 0xfeed_face_cafe_beefu64, 0x0bad_c0de_1337_4242u64] {
                let on_bytes = run_with(true, parallel, seed);
                let off_bytes = run_with(false, parallel, seed);
                if on_bytes != off_bytes {
                    let first_diff = on_bytes.iter().zip(&off_bytes).position(|(a, b)| a != b).unwrap();
                    panic!(
                        "refreshed bytes mismatch at byte {first_diff} (shadow {}, off_in_shadow {}): on={} off={} (parallel={parallel}, seed {seed:#x})",
                        first_diff / (2 * PAGE),
                        first_diff % (2 * PAGE),
                        on_bytes[first_diff],
                        off_bytes[first_diff],
                    );
                }
            }
        }

        // Also verify parity with the game's lean submission switches enabled together.
        let run_lean_combo = |plan_on: bool, seed: u64| -> Vec<u8> {
            crate::watch::with_prep_watch_parallel_for_test(true, || {
                crate::host::with_steps_lean(true, || {
                    crate::host::with_prep_rest(true, || run_with(plan_on, true, seed))
                })
            })
        };
        assert_eq!(
            run_lean_combo(true, 0x1234_5678_9abc_def0),
            run_lean_combo(false, 0x1234_5678_9abc_def0),
            "refreshed bytes mismatch under combined lean switches"
        );

        assert_ne!(unsafe { VirtualFree(scratch_src, 0, MEM_RELEASE) }, 0);
        assert_ne!(unsafe { VirtualFree(title, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn stale_under_flights_matches_with_plan_lean_on_and_off() {
        let Some(host) = host() else { return };
        let _turn = crate::watch::ask_once_turn();
        const SHADOWS: usize = 6;
        const WRITE_WATCH: u32 = 0x20_0000;
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SHADOWS * 2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!title.is_null());
        let base = title as usize;
        let mut shadows = Vec::with_capacity(SHADOWS);
        for i in 0..SHADOWS {
            let addr = base + i * 2 * PAGE;
            shadow::register(1, addr as u64, (2 * PAGE) as u64);
            shadows.push(shadow::find(addr as u64, (2 * PAGE) as u64).unwrap());
        }

        let mut seed = 0xa5a5_5a5a_1234_5678u64;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for case in 0..24 {
            let mut pending_spans = Vec::new();
            for (idx, s) in shadows.iter().enumerate() {
                let addr = base + idx * 2 * PAGE;
                if (next() % 3) != 0 {
                    let span = (addr, addr + PAGE);
                    s.writing(span.0, PAGE);
                    pending_spans.push((idx, span));
                    // Touch half a page on some shadows so stale scan sees actual dirty pages.
                    if (next() % 2) == 0 {
                        unsafe { (addr as *mut u8).write((case & 0xff) as u8) };
                    }
                }
            }

            let list_count = 1 + (next() % 4) as usize;
            let mut lists = Vec::with_capacity(list_count);
            for _ in 0..list_count {
                let l = host.new_list().unwrap();
                for _ in 0..16 {
                    let s_idx = (next() % SHADOWS as u64) as usize;
                    let s = &shadows[s_idx];
                    let s_base = base + s_idx * 2 * PAGE;
                    let off = ((next() % 16) as usize) * 128;
                    let len = if next() % 9 == 0 {
                        0
                    } else {
                        64 + ((next() % 8) as usize) * 64
                    };
                    l.defer_refresh(s, s_base + off, len);
                }
                lists.push(l);
            }
            let runs: Vec<&crate::host::HostList> = lists.iter().collect();

            let mut in_air: Vec<usize> = shadows
                .iter()
                .filter(|_| (next() % 2) == 0)
                .map(|s| Arc::as_ptr(s) as usize)
                .collect();
            let mut landing: Vec<usize> = shadows
                .iter()
                .filter(|_| (next() % 3) == 0)
                .map(|s| Arc::as_ptr(s) as usize)
                .collect();
            in_air.sort_unstable();
            landing.sort_unstable();

            for parallel in [false, true] {
                for stale_lean in [false, true] {
                    let mut lp = LeanPlan::build(
                        &runs,
                        &[],
                        AskMode::ForSubmit { join: true },
                        true,
                        false,
                        None,
                    );
                    let _ = lp.take_asked();
                    let (lean_stale, lean_scan, lean_no_flight) = crate::host::with_prep_stale_parallel(parallel, || {
                        crate::host::with_plan_lean(true, || {
                            crate::host::stale_under_flights_inner(
                                &runs,
                                None,
                                crate::host::StalePlan::Lean(&lp),
                                &in_air,
                                &landing,
                                stale_lean,
                                None,
                            )
                        })
                    });
                    let legacy_plan = Plan::new(&runs, &[], false, true, false);
                    let (off_stale, off_scan, off_no_flight) = crate::host::with_prep_stale_parallel(parallel, || {
                        crate::host::with_plan_lean(false, || {
                            crate::host::stale_under_flights_inner(
                                &runs,
                                None,
                                crate::host::StalePlan::Legacy(&legacy_plan),
                                &in_air,
                                &landing,
                                stale_lean,
                                None,
                            )
                        })
                    });
                    assert_eq!(lean_stale, off_stale, "case {case} parallel={parallel} lean={stale_lean} stale");
                    assert_eq!(lean_no_flight, off_no_flight, "case {case} parallel={parallel} lean={stale_lean} no_flight");
                    assert_eq!(lean_scan.copies, off_scan.copies, "case {case} parallel={parallel} lean={stale_lean} copies");
                    assert_eq!(lean_scan.ranges, off_scan.ranges, "case {case} parallel={parallel} lean={stale_lean} ranges");
                    assert_eq!(lean_scan.busy, off_scan.busy, "case {case} parallel={parallel} lean={stale_lean} busy");
                    assert_eq!(lean_scan.pages, off_scan.pages, "case {case} parallel={parallel} lean={stale_lean} pages");
                }
            }

            for (idx, span) in pending_spans {
                shadows[idx].copy_back_done(&[span]);
            }
        }

        for i in 0..SHADOWS {
            let addr = base + i * 2 * PAGE;
            shadow::unregister(1, addr as u64);
        }
        assert_ne!(unsafe { VirtualFree(title, 0, MEM_RELEASE) }, 0);
    }
}
