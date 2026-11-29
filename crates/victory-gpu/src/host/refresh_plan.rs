//! Fold the deferred buffer steps once for the submitter's preparation passes.

use super::{FrontRefresh, HostList, Step, card_steps};
use crate::shadow::Shadow;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

type Span = (usize, usize);

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_REFRESH_PLAN").is_some_and(|v| v == "1"))
}

pub(super) fn asked_legacy(runs: &[&HostList]) -> Vec<Span> {
    let mut spans = HashMap::new();
    for list in runs {
        for step in &list.deferred().copies {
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
    spans.into_values().collect()
}

/// Spans actually refreshed while `ask_once` stands (`VICTORY_ASK_ONCE_LEAN=1`):
/// splits per copy across intervening `Copy`/`GpuWrite`/`Run` flushes, excludes
/// refreshes after `Step::Run` (where `ask_once_end` has already cleared `ahead`)
/// unless `behind && shadow.writes_pending()` needs them for `stale_scan`.
pub(super) fn asked_lean(runs: &[&HostList], parts: &[usize], behind: bool) -> Vec<Span> {
    let mut out = Vec::new();
    let has_parts = !parts.is_empty();
    let mut active: HashMap<usize, Span> = HashMap::new();
    let mut front: HashMap<usize, (Option<Span>, usize)> = HashMap::new();
    let mut stale: HashMap<usize, Span> = HashMap::new();
    let mut part = 1usize;
    let mut saw_run = false;

    for (i, &list) in runs.iter().enumerate() {
        if has_parts && parts.contains(&i) {
            part += 1;
        }
        for step in &list.deferred().copies {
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
    out.extend(active.into_values());
    if has_parts {
        out.extend(front.into_values().filter_map(|(s, _)| s));
    }
    out.extend(stale.into_values());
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
        let mut plan = Self::default();
        let mut indices = HashMap::new();
        let mut last = (0, 0);
        let mut part = 1;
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
            for step in &list.deferred().copies {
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
        plan
    }

    pub(super) fn asked(&self) -> Vec<Span> {
        self.copies
            .iter()
            .filter(|copy| !copy.shadow.unwatched())
            .filter_map(|copy| copy.asked)
            .collect()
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
}
