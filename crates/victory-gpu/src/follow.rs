//! The card keeps a host copy only while the title's memory is still that
//! texture (`VICTORY_FOLLOW_TITLE=1`, off by default).
//!
//! A console title streams a new texture into the same physical pages and
//! the old one is gone. Here a host copy is keyed by title address and
//! description, so it used to stay on the card until the LRU happened to
//! pick it, and the LRU then also dropped textures a shader was still
//! sampling. The decision of when a copy may go is pure, so it is tested
//! without a device. The call sites are the unmap and the newer-view paths
//! that already drop a descriptor (`texture_slot_gone`, `unmake_stale`).

/// What to do with a host copy once the title's memory under it has stopped
/// being that texture. `Stay`: a slot still names it, so it stays live and
/// keeps getting its uploads (clearing that slot left interior light
/// black). `Retire`: no slot names it but a list in flight can still read
/// it, so it is handed to [`crate::host::retire`] and dropped when that
/// fence passes. `DropNow`: nothing reads it, so the same retire drops it
/// at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fate {
    Stay,
    Retire,
    DropNow,
}

/// The facts the decision reads. `memory_left` is an unmap, or another
/// placed view taking the span. `slot_names` is a live descriptor that
/// still shows this same view. `list_in_flight` is a recorded list, or any
/// submission not yet finished, that can still sample it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Left {
    pub on: bool,
    pub memory_left: bool,
    pub slot_names: bool,
    pub list_in_flight: bool,
}

pub(crate) fn fate(left: Left) -> Fate {
    if !left.on || !left.memory_left {
        return Fate::Stay;
    }
    // A slot that still names the copy keeps it, in flight or not. Taking
    // the copy out of `made` while a slot holds it would leave that slot on
    // a texture no upload reaches any more (frozen or raw until the slot is
    // made again), and the next use would upload a second copy beside it.
    // The copy goes when the last slot naming it is unmade.
    if left.slot_names {
        return Fate::Stay;
    }
    if left.list_in_flight {
        return Fate::Retire;
    }
    Fate::DropNow
}

/// Whether the copy leaves `made` now (retire drops it at once when no
/// submission is open).
pub(crate) fn release_now(left: Left) -> bool {
    !matches!(fate(left), Fate::Stay)
}

/// `VICTORY_FOLLOW_TITLE=1`. Off unless that is set, so the paths below
/// are not taken.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FOLLOW_TITLE").is_some_and(|v| v == "1"))
}

/// How long, in wall-clock milliseconds, a texture that was bound or named
/// by a live slot is kept out of the emergency LRU
/// (`VICTORY_FOLLOW_IDLE_MS`, 5,000). Frames are the wrong unit: at 10 fps,
/// 60 frames is 6 seconds, and at 60 fps the same count is one second.
pub(crate) fn idle_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_FOLLOW_IDLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(5_000)
            .clamp(1_000, 60_000)
    })
}

/// Thousandths of `VICTORY_RENDER_SCALE` (500 is 0.5, 1000 is 1). Unset or
/// outside 0.5..=1 is 1, the size the title asked for.
pub(crate) fn scale_thousandths() -> u64 {
    static SCALE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SCALE.get_or_init(|| {
        let Some(spec) = std::env::var("VICTORY_RENDER_SCALE").ok() else {
            return 1000;
        };
        let Ok(scale) = spec.trim().parse::<f32>() else {
            return 1000;
        };
        if !(0.5..=1.0).contains(&scale) {
            return 1000;
        }
        (scale * 1000.0).round() as u64
    })
}

/// Whether the emergency LRU must leave `this` alone. Pinned (a live slot
/// names it) always. Otherwise the last use has to be at least `idle_ms`
/// of wall time ago, not a count of frames.
#[allow(dead_code)]
pub(crate) fn lru_keeps(pinned: bool, used_ms: u64, now_ms: u64, idle_ms: u64) -> bool {
    pinned || now_ms.saturating_sub(used_ms) < idle_ms
}

/// Bytes the texture queue still leaves free for render targets.
///
/// With the switch off, `fixed` less what targets hold now (the old rule:
/// 3,072 MiB, or `VICTORY_CARD_ROOM_FOR_TARGETS_MB`). With it on, the
/// ceiling is that fixed budget times the square of the render scale
/// (targets are a quarter of the texels at 0.5) until the high water of
/// bytes actually made passes it, and then the high water. A target that
/// is already made is in the card's `used` count; this only keeps the
/// hole for ones not made yet.
pub(crate) fn targets_room_bytes(fixed: u64, made: u64, high: u64, scale_thousandths: u64) -> u64 {
    let predicted = fixed.saturating_mul(scale_thousandths).saturating_mul(scale_thousandths) / 1_000_000;
    predicted.max(high).saturating_sub(made)
}

/// Bytes the texture queue still leaves free for card copies of title
/// buffers, once the switch is on.
///
/// Before any copy has been made, the whole cap is kept, so the burst at
/// the end of the load still has its hole. After that, the hole is the
/// high water of bytes actually made plus 512 MiB of runway for the next
/// copies, and never more than the cap. A 4,096 MiB cap with 1,134 MiB
/// made then reserves 512 MiB, not the 2,962 MiB the cap had left.
pub(crate) fn card_room_followed(limit: u64, used: u64, refused: u64, high: u64, cap: bool) -> u64 {
    const RUNWAY: u64 = 512 << 20;
    let capped = if cap { limit.min(1024 << 20) } else { limit };
    let ceiling = if high == 0 {
        capped
    } else {
        high.saturating_add(RUNWAY).min(capped)
    };
    ceiling.saturating_sub(used.saturating_add(refused))
}

/// Host copies past the first at one title address: the address now holds
/// another placed texture, and the smaller copies are the ones it replaced.
/// Address 0 is not a placed texture. Returns how many, and their bytes.
pub(crate) fn extra_at_address(copies: impl IntoIterator<Item = (u64, u64)>) -> (u64, u64) {
    let mut by: std::collections::BTreeMap<u64, Vec<u64>> = std::collections::BTreeMap::new();
    for (addr, bytes) in copies {
        if addr == 0 {
            continue;
        }
        by.entry(addr).or_default().push(bytes);
    }
    let mut n = 0u64;
    let mut bytes = 0u64;
    for sizes in by.values_mut() {
        if sizes.len() <= 1 {
            continue;
        }
        sizes.sort_unstable();
        n += (sizes.len() - 1) as u64;
        bytes += sizes[..sizes.len() - 1].iter().sum::<u64>();
    }
    (n, bytes)
}

/// A host copy and the title bytes it was filled from, for the tests of
/// the lifetime. The retired owner is what [`crate::host::retire`] keeps
/// until `finished` reaches the submission the copy waited on.
#[cfg(test)]
struct HeldCopy {
    id: u64,
    bytes: Vec<u8>,
    /// Submission the retire waits on. `None` while it is still the live copy.
    wait: Option<u64>,
}

#[cfg(test)]
struct TitleMem {
    memory: Vec<u8>,
    copy: Option<HeldCopy>,
    next_id: u64,
    finished: u64,
    /// Set when this code clears a slot. The decision never does.
    slot_cleared: bool,
}

#[cfg(test)]
impl TitleMem {
    fn new(memory: Vec<u8>) -> Self {
        Self { memory, copy: None, next_id: 1, finished: 0, slot_cleared: false }
    }

    fn map_fresh(&mut self) {
        let id = self.next_id;
        self.next_id += 1;
        self.copy = Some(HeldCopy { id, bytes: self.memory.clone(), wait: None });
    }

    fn leave(&mut self, on: bool, slot_names: bool, list_in_flight: bool, submission: u64) {
        if self.copy.is_none() {
            return;
        }
        match fate(Left { on, memory_left: true, slot_names, list_in_flight }) {
            Fate::Stay => {}
            Fate::DropNow => self.copy = None,
            Fate::Retire => {
                if submission <= self.finished {
                    self.copy = None;
                } else if let Some(copy) = self.copy.as_mut() {
                    copy.wait = Some(submission);
                }
            }
        }
    }

    fn finish(&mut self, up_to: u64) {
        self.finished = self.finished.max(up_to);
        if self.copy.as_ref().is_some_and(|c| c.wait.is_some_and(|at| at <= self.finished)) {
            self.copy = None;
        }
    }

    fn bytes(&self) -> Option<&[u8]> {
        self.copy.as_ref().map(|c| c.bytes.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn left(on: bool, slot: bool, flight: bool) -> Left {
        Left { on, memory_left: true, slot_names: slot, list_in_flight: flight }
    }

    #[test]
    fn unmap_with_nothing_naming_it_drops_the_copy() {
        let mut title = TitleMem::new(vec![1, 2, 3, 4]);
        title.map_fresh();
        title.leave(true, false, false, 1);
        assert!(title.bytes().is_none());
        assert!(!title.slot_cleared);
    }

    #[test]
    fn another_view_over_the_same_memory_drops_the_copy() {
        // The stale path has already unmade the old slot, so nothing names
        // the copy. That is the same decision as an unmap of a slot that
        // was made null.
        let mut title = TitleMem::new(vec![7, 7, 7, 7]);
        title.map_fresh();
        title.leave(true, false, false, 3);
        assert!(title.bytes().is_none());
        assert_eq!(fate(left(true, false, false)), Fate::DropNow);
    }

    #[test]
    fn list_in_flight_keeps_it_until_the_fence() {
        let mut title = TitleMem::new(vec![4, 5, 6]);
        title.map_fresh();
        title.leave(true, false, true, 8);
        assert_eq!(title.bytes(), Some(&[4, 5, 6][..]));
        assert!(title.copy.as_ref().unwrap().wait.is_some());
        assert!(!title.slot_cleared);
        title.finish(7);
        assert_eq!(title.bytes(), Some(&[4, 5, 6][..]));
        title.finish(8);
        assert!(title.bytes().is_none());
    }

    #[test]
    fn a_slot_naming_it_keeps_the_live_copy_even_in_flight() {
        let mut title = TitleMem::new(vec![4, 5, 6]);
        title.map_fresh();
        title.leave(true, true, true, 8);
        assert_eq!(title.bytes(), Some(&[4, 5, 6][..]));
        assert!(title.copy.as_ref().unwrap().wait.is_none());
        assert_eq!(fate(left(true, true, true)), Fate::Stay);
    }

    #[test]
    fn slot_without_a_flight_keeps_the_copy() {
        let mut title = TitleMem::new(vec![1, 1]);
        title.map_fresh();
        title.leave(true, true, false, 1);
        assert_eq!(title.bytes(), Some(&[1, 1][..]));
        assert!(title.copy.as_ref().unwrap().wait.is_none());
        assert_eq!(fate(left(true, true, false)), Fate::Stay);
    }

    #[test]
    fn mapped_back_makes_a_fresh_copy_of_the_title_bytes() {
        let mut title = TitleMem::new(vec![1, 2, 3, 4]);
        title.map_fresh();
        let old = title.copy.as_ref().unwrap().id;
        let old_bytes = title.bytes().unwrap().to_vec();
        title.leave(true, false, false, 1);
        assert!(title.bytes().is_none());
        title.memory = vec![9, 8, 7, 6];
        title.map_fresh();
        let fresh = title.copy.as_ref().unwrap();
        assert_ne!(fresh.id, old);
        assert_eq!(fresh.bytes, title.memory);
        assert_ne!(fresh.bytes, old_bytes);
    }

    #[test]
    fn switch_off_changes_nothing() {
        let mut title = TitleMem::new(vec![3, 3, 3]);
        title.map_fresh();
        title.leave(false, false, false, 1);
        assert_eq!(title.bytes(), Some(&[3, 3, 3][..]));
        assert_eq!(fate(left(false, false, true)), Fate::Stay);
        assert_eq!(fate(Left { on: true, memory_left: false, slot_names: false, list_in_flight: false }), Fate::Stay);
        assert!(!release_now(left(false, false, false)));
    }

    #[test]
    fn lru_uses_wall_time_and_never_a_pinned_slot() {
        assert!(lru_keeps(true, 0, 60_000, 5_000));
        assert!(lru_keeps(false, 10_000, 14_000, 5_000));
        assert!(!lru_keeps(false, 10_000, 15_000, 5_000));
        assert!(!lru_keeps(false, 0, 6_000, 5_000));
    }

    #[test]
    fn targets_follow_the_scale_and_then_what_was_made() {
        // 3,072 MiB at full scale, a quarter at 0.5, then the high water
        // once that passes the prediction.
        assert_eq!(targets_room_bytes(3072, 0, 0, 1000), 3072);
        assert_eq!(targets_room_bytes(3072, 0, 0, 500), 768);
        assert_eq!(targets_room_bytes(3072, 600, 600, 500), 168);
        assert_eq!(targets_room_bytes(3072, 900, 900, 500), 0);
        assert_eq!(targets_room_bytes(3072, 2000, 2000, 1000), 1072);
        // An explicit ceiling is passed with scale 1000, so it is not
        // scaled a second time. The high water still raises it.
        assert_eq!(targets_room_bytes(512, 0, 0, 1000), 512);
        assert_eq!(targets_room_bytes(512, 600, 600, 1000), 0);
    }

    #[test]
    fn card_room_shrinks_to_the_copies_made() {
        let m = 1u64 << 20;
        // Nothing made yet: the whole cap, as before.
        assert_eq!(card_room_followed(4096 * m, 1134 * m, 0, 0, false), (4096 - 1134) * m);
        // 1,134 MiB made: 512 MiB of runway, not the rest of the 4,096.
        assert_eq!(card_room_followed(4096 * m, 1134 * m, 0, 1134 * m, false), 512 * m);
        // The cap still binds the runway.
        assert_eq!(card_room_followed(4096 * m, 200 * m, 0, 4000 * m, false), (4096 - 200) * m);
        // Cap on, and high plus the runway is still under the 1,024 MiB cap:
        // the reserve is the runway, not the rest of that cap.
        assert_eq!(card_room_followed(4096 * m, 256 * m, 0, 256 * m, true), 512 * m);
        // Cap on, and the runway would pass 1,024 MiB: the cap binds.
        assert_eq!(card_room_followed(4096 * m, 800 * m, 0, 800 * m, true), (1024 - 800) * m);
        assert_eq!(card_room_followed(4096 * m, 1134 * m, 64 * m, 1134 * m, false), (512 - 64) * m);
    }

    #[test]
    fn extra_copies_are_the_ones_past_the_largest_at_an_address() {
        let (n, bytes) = extra_at_address([(0x1000, 100), (0x1000, 40), (0x2000, 8), (0, 50)]);
        assert_eq!((n, bytes), (1, 40));
        assert_eq!(extra_at_address([(0x1000, 5)]), (0, 0));
    }
}
