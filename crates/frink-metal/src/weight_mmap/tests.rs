//! What gets wrapped, and that a lookup lands on the file's own bytes.

// The plans here are lists of ranges, some of them one long.
#![allow(clippy::single_range_in_vec_init)]

use super::*;
use crate::gpu::{resident_weight_buffer, shared_metal};

const P: usize = VM_PAGE;
const NO_LIMIT: usize = usize::MAX;

#[test]
fn a_file_with_nothing_streamed_is_one_buffer_over_all_of_it() {
    let (r, long) = plan_regions(5 * P + 3, &[P..P + 10, 3 * P..4 * P], &[], NO_LIMIT);
    assert_eq!((r, long), (vec![0..6 * P], vec![]));
}

/// The defect this module replaces: the streamed range was under the one
/// buffer, so binding any weight made it resident.
#[test]
fn a_streamed_tensor_is_left_out_but_for_the_pages_it_shares() {
    // Resident, streamed, resident, back to back and off page boundaries.
    let tensors = [100..2 * P + 5, 7 * P - 9..8 * P];
    let streamed = [2 * P + 5..7 * P - 9];
    let (r, long) = plan_regions(8 * P, &tensors, &streamed, NO_LIMIT);
    assert_eq!((r.clone(), long), (vec![0..3 * P, 6 * P..8 * P], vec![]));
    let s = stats_of(&r, &streamed);
    assert_eq!((s.buffers, s.mapped_bytes, s.shared_pages), (2, 5 * P, 2));
}

#[test]
fn touching_tensors_share_a_buffer_in_any_order_and_a_gap_splits_them() {
    let tensors = [P + 9..2 * P, 10..P + 9, 4 * P..4 * P + 1, 10..P];
    let streamed = [3 * P..3 * P + 1];
    let (r, _) = plan_regions(9 * P, &tensors, &streamed, NO_LIMIT);
    assert_eq!(r, vec![0..2 * P, 4 * P..5 * P]);
}

/// A file over `maxBufferLength` used to be left out whole. Now every
/// tensor that fits one buffer lies inside one, none over the limit.
#[test]
fn a_file_over_the_limit_is_split_between_tensors_never_through_one() {
    let tensors: Vec<_> = (0..9).map(|i| i * (P + 77)..(i + 1) * (P + 77)).collect();
    let len = 9 * (P + 77);
    let (r, long) = plan_regions(len, &tensors, &[], 3 * P);
    assert!(long.is_empty());
    assert!(r.len() > 1);
    assert!(r
        .iter()
        .all(|b| b.len() <= 3 * P && b.start % P == 0 && b.end % P == 0));
    for t in &tensors {
        assert!(
            r.iter().any(|b| b.start <= t.start && t.end <= b.end),
            "{t:?} is in no buffer of {r:?}"
        );
    }
    // One tensor longer than the limit is named, and the rest still map.
    let (r, long) = plan_regions(9 * P, &[0..4 * P, 5 * P..6 * P], &[], 3 * P);
    assert_eq!((r, long), (vec![5 * P..6 * P], vec![0..4 * P]));
}

/// A read-only mapping of a fresh file of `len` patterned bytes.
fn mapped(tag: &str, len: usize) -> Arc<Mmap> {
    let path = std::env::temp_dir().join(format!("frink-mmap-{tag}-{}", std::process::id()));
    let bytes: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect();
    std::fs::write(&path, bytes).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    // SAFETY: a read-only mapping of a file only this test wrote, whose
    // pages stay valid after the unlink below.
    let map = unsafe { Mmap::map(&file) }.unwrap();
    std::fs::remove_file(&path).unwrap();
    Arc::new(map)
}

/// A registered tensor binds the file in place at the right offset; a
/// streamed one is under no buffer, and says so by being copied. Naming
/// a tensor after the buffers were built rebuilds them. Every alias holds
/// the mapping, so it outlives the buffer.
///
/// Sabotage: return `0` from `AliasRegion::offset_of` and the bytes
/// differ; make `plan_regions` ignore `streamed` and the last tensor
/// aliases.
#[test]
#[ignore = "needs a Metal device"]
fn a_lookup_binds_the_files_bytes_and_a_streamed_tensor_is_under_no_buffer() {
    let shared = shared_metal().unwrap();
    let map = mapped("lookup", 12 * P + 5);
    let (first, late, streamed) = (64..P + 100, 10 * P + 32..12 * P + 5, 3 * P..9 * P);
    register_weight_tensor(&map, first.clone());
    note_streamed_tensor(&map, streamed.clone());
    assert_eq!(weight_mmap_stats(&map), None, "built before anyone asked");

    let check = |range: &Range<usize>| {
        let host = &map[range.clone()];
        let bound = resident_weight_buffer(&shared.device, host).unwrap();
        // SAFETY: the buffer holds `host.len()` bytes from
        // `weight_offset`, and nothing writes them.
        let seen = unsafe {
            let at = (bound.buffer.contents().as_ptr() as *const u8).add(bound.weight_offset);
            assert_eq!(at, host.as_ptr(), "{range:?} was copied");
            std::slice::from_raw_parts(at, host.len())
        };
        assert!(seen == host, "{range:?}: wrong bytes");
    };
    let holders = Arc::strong_count(&map);
    check(&first);
    assert!(Arc::strong_count(&map) > holders, "no alias holds the map");
    assert_eq!(weight_mmap_stats(&map).unwrap().mapped_bytes, 2 * P);

    register_weight_tensor(&map, late.clone());
    check(&late);
    check(&first);
    let s = weight_mmap_stats(&map).unwrap();
    assert_eq!((s.buffers, s.mapped_bytes, s.shared_pages), (2, 5 * P, 0));

    assert!(find_alias(
        &shared.device,
        map[streamed.clone()].as_ptr() as usize,
        streamed.len()
    )
    .is_none());
}
