use super::*;

#[test]
fn diff_publishes_changed_dword_runs_and_keeps_title_bytes() {
    let mut held = [0; 24];
    let mut gpu = held;
    let mut title = [9; 24];
    for (at, byte) in [(1, 8), (5, 7), (8, 9), (15, 6), (19, 5), (22, 4)] {
        gpu[at] = byte;
    }
    let mut writes = Vec::new();
    dword_runs(0, &gpu, &mut held, &mut title, |at, bytes| {
        writes.push((at, bytes.to_vec()))
    });
    assert_eq!(
        writes,
        [
            (0, vec![9, 8, 9, 9, 9, 7, 9, 9]),
            (12, vec![9, 9, 9, 6, 9, 9, 9, 5, 9, 9, 4, 9]),
        ],
    );
    assert_eq!(held, gpu);
    dword_runs(0, &gpu, &mut held, &mut title, |_, _| {
        panic!("repeat landing wrote again")
    });
}

#[test]
fn diff_preserves_byte_merge_with_partial_words_and_excluded_uploads() {
    for address in 0..4 {
        for size in 0..50 {
            let mut held: Vec<_> = (0..size).map(|i| (i % 3) as u8).collect();
            let gpu: Vec<_> = (0..size).map(|i| (i % 5) as u8).collect();
            let mut title: Vec<_> = (0..size).map(|i| (i % 7) as u8).collect();
            let mut expected = title.clone();
            let mut expected_held = held.clone();
            let mut published = title.clone();
            let parts = [(0, size / 3), (size * 2 / 3, size)];
            for &(lo, hi) in &parts {
                for i in lo..hi {
                    if gpu[i] != held[i] {
                        expected[i] = gpu[i];
                        expected_held[i] = gpu[i];
                    }
                }
            }
            merge_parts(address, &gpu, &mut held, &parts, &mut title, |at, bytes| {
                let end = at + bytes.len();
                assert!(parts.iter().any(|&(lo, hi)| lo <= at && end <= hi));
                published[at..end].copy_from_slice(bytes);
            });
            assert_eq!(held, expected_held);
            assert_eq!(published, expected);
        }
    }
}

#[test]
fn overlapping_landings_follow_fetch_order_and_preserve_earlier_bytes() {
    // The second virtual address can be another view of the same bytes.
    let mut backing = [0; 8];
    let mut first_held = [0; 8];
    let mut second_held = [0; 8];
    for (address, gpu, held) in [
        (2 * PAGE, [1, 2, 0, 0, 4, 0, 0, 0], &mut first_held),
        (5 * PAGE, [0, 3, 0, 0, 0, 5, 0, 0], &mut second_held),
    ] {
        let mut title = backing;
        merge_parts(address, &gpu, held, &[(0, 8)], &mut title, |at, bytes| {
            backing[at..at + bytes.len()].copy_from_slice(bytes);
        });
        assert_eq!(*held, gpu);
    }
    assert_eq!(backing, [1, 3, 0, 0, 4, 5, 0, 0]);
}
