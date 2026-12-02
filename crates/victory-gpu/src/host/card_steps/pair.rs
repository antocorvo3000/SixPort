//! Which two host copies a refused mirror is between (diagnostics only,
//! nothing is changed): when [`plan_mirrors`] refuses because "the other
//! host copy can itself write title memory", the pending card copy's host
//! copy and the one a refresh of the submission names over the same title
//! bytes, what each is, which of the planner's conditions refused, and what
//! title buffers are registered over the bytes. The first 32 refusals are
//! told, then one in 1,024.

use super::*;

static TOLD: AtomicU64 = AtomicU64::new(0);

/// The refusal text this looks into.
const OTHER_WRITES: &str = "the other host copy can itself write title memory";

pub(super) fn refused(why: &str, runs: &[&HostList], copies: &[Writer], writers: &[Writer]) {
    if why != OTHER_WRITES {
        return;
    }
    let n = TOLD.fetch_add(1, Ordering::Relaxed);
    if n >= 32 && !n.is_multiple_of(1024) {
        return;
    }
    let mut writes = HashSet::new();
    let mut targets: Vec<(Arc<Shadow>, (usize, usize))> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                Step::Refresh(shadow, at, len) => {
                    let range = (*at, *at + *len);
                    if copies.iter().any(|w| other_backing(w, shadow, range).is_some()) {
                        targets.push((shadow.clone(), range));
                    }
                }
                Step::GpuWrite(shadow, ..) => {
                    writes.insert(shadow.id());
                }
                _ => {}
            }
        }
    }
    for (to, range) in targets {
        let because = reasons(
            to.in_place(),
            to.card_sides().is_some_and(|(_, before, _)| before.is_some()),
            writes.contains(&to.id()),
            writers
                .iter()
                .any(|w| w.shadow.as_ref().is_some_and(|s| s.buffer.as_raw() == to.buffer.as_raw())),
        );
        if because.is_empty() {
            continue;
        }
        let Some((copy, (a, b))) = copies.iter().find_map(|w| other_backing(w, &to, range).map(|r| (w, r))) else {
            continue;
        };
        let pending = copy.shadow.as_deref();
        tracing::info!(
            title = format_args!("{a:#x}+{:#x}", b - a),
            refresh = format_args!("{:#x}+{:#x}", range.0, range.1 - range.0),
            pending = %pending.map_or_else(|| "none".to_string(), describe),
            refreshed = %describe(&to),
            relation = pending.map_or("no host copy", |p| relation(p.span(), to.span())),
            because = because.join(", "),
            registered = %crate::shadow::registered_over(a as u64, b as u64),
            refusal = n + 1,
            "two host copies of the same title bytes: a card copy in the air writes one, a refresh names the other"
        );
    }
}

/// Which of the planner's conditions hold, by name.
fn reasons(in_place: bool, card_hash: bool, shaders_write_here: bool, flights_write: bool) -> Vec<&'static str> {
    [
        (in_place, "in place"),
        (card_hash, "a card hash (shaders may write it)"),
        (shaders_write_here, "shaders of this submission write it"),
        (flights_write, "flights in the air write it"),
    ]
    .into_iter()
    .filter_map(|(holds, name)| holds.then_some(name))
    .collect()
}

fn describe(s: &Shadow) -> String {
    let (start, len) = s.span();
    format!(
        "copy {} of {start:#x}+{len:#x}{}{}{}",
        s.id(),
        if s.carded() { " on the card" } else { "" },
        if s.in_place() { " in place" } else { "" },
        if s.is_window() { " (a window)" } else { "" },
    )
}

/// How the two spans (start, length) lie.
fn relation(pending: (u64, u64), refreshed: (u64, u64)) -> &'static str {
    let (p, r) = ((pending.0, pending.0 + pending.1), (refreshed.0, refreshed.0 + refreshed.1));
    if p == r {
        "the same span"
    } else if r.0 <= p.0 && p.1 <= r.1 {
        "the pending one inside the refreshed one"
    } else if p.0 <= r.0 && r.1 <= p.1 {
        "the refreshed one inside the pending one"
    } else {
        "overlapping"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_are_told_apart() {
        assert_eq!(relation((0x100, 0x40), (0x100, 0x40)), "the same span");
        assert_eq!(relation((0x120, 0x10), (0x100, 0x40)), "the pending one inside the refreshed one");
        assert_eq!(relation((0x100, 0x40), (0x120, 0x10)), "the refreshed one inside the pending one");
        assert_eq!(relation((0x100, 0x40), (0x120, 0x40)), "overlapping");
    }

    #[test]
    fn reasons_name_what_holds() {
        assert!(reasons(false, false, false, false).is_empty());
        assert_eq!(reasons(true, false, false, true), ["in place", "flights in the air write it"]);
        assert_eq!(reasons(false, true, false, false), ["a card hash (shaders may write it)"]);
    }
}
