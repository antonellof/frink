//! The choice of blocks a K/V head against the rule written out.

use super::*;
use crate::bind::testing::{buf, noise, read, run};

const BLOCK: usize = 4;
const KEPT: usize = 3;
const LISTS: usize = 2;

fn blocks() -> Blocks {
    Blocks {
        block: BLOCK,
        kept: KEPT,
        heads: 1,
        dim: 1,
        own: Own::Begun,
    }
}

/// What each token's K/V heads score and keep: the block a token is in has
/// the best of the cells it sees and nothing of the cells after it, which
/// would win, and the last two blocks are kept though they score least. With
/// no such block the 1e30 does not hide what the last one scored. The
/// history is longer than `block_top` has threads, so a block is not one
/// thread's.
#[test]
#[ignore = "needs Metal"]
fn each_kv_head_keeps_its_best_blocks_and_the_last_two() {
    for (start, n, local) in [(13usize, 6usize, 2usize), (1100, 9, 2), (1100, 9, 0)] {
        let held = start + n;
        let width = held.next_multiple_of(FIRST_CAPACITY);
        let mut cells = noise(n * LISTS * width, 31, 1.0);
        for (i, row) in cells.chunks_exact_mut(width).enumerate() {
            let sees = start + i / LISTS + 1;
            row[sees..].fill(99.0);
            // The last blocks score least, and some score is not 0 or more.
            row[sees - BLOCK..sees].fill(-2.0 - i as f32);
        }
        let scored = blocks().scored(held);
        assert_eq!(scored, held.div_ceil(BLOCK));
        let stride = score_stride(scored);
        let mut got = Vec::new();
        run(|enc, dev| {
            let every = buf(dev, &cells);
            let scores = buf(dev, &vec![9.0; n * LISTS * stride]);
            let ids = buf(dev, &vec![0.0; n * LISTS * KEPT]);
            let at = [At::of(&scores), At::of(&ids)];
            let consts = [width, stride, start + 1, LISTS];
            encode_best(enc, dev, At::of(&every), at[0], consts, (BLOCK, local), n).unwrap();
            let ties = TieOrder::LowestIndex;
            encode_top(enc, dev, at, stride, (n, start), (blocks(), LISTS), ties).unwrap();
            got = vec![scores, ids];
        });
        let scores = read(&got[0], n * LISTS * stride);
        let ids: Vec<u32> = crate::host_copy::read(&got[1], n * LISTS * KEPT);
        for (i, row) in cells.chunks_exact(width).enumerate() {
            let sees = start + i / LISTS + 1;
            let best = |cells: &[f32]| cells.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut want: Vec<f32> = row[..sees].chunks(BLOCK).map(best).collect();
            let first_local = want.len() - local;
            want[first_local..].iter_mut().for_each(|s| *s += 1e30);
            let what = format!(
                "head {} of token {} from {start}, {local} local",
                i % LISTS,
                i / LISTS
            );
            assert_eq!(scores[i * stride..][..want.len()], want, "{what}");
            let mut kept: Vec<usize> = (0..want.len()).collect();
            kept.sort_by(|&a, &b| want[b].total_cmp(&want[a]).then(a.cmp(&b)));
            kept.truncate(KEPT);
            kept.sort_unstable();
            let ids = ids[i * KEPT..][..KEPT].iter().map(|&b| b as usize);
            assert_eq!(ids.collect::<Vec<_>>(), kept, "{what}");
        }
    }
}

/// An index key has the bits that an f16 cache keeps.
#[test]
#[ignore = "needs Metal"]
fn an_index_key_is_stored_as_half_keeps_it() {
    let x = noise(300, 32, 3.0);
    let mut got = Vec::new();
    run(|enc, dev| {
        let (from, to) = (buf(dev, &x), buf(dev, &[9.0; 303]));
        encode_index_store(enc, dev, At::of(&from), At::row(&to, 1, 2), 300).unwrap();
        got = vec![to];
    });
    let got = read(&got[0], 303);
    let want: Vec<f32> = x.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
    assert_eq!(got[2..302], want);
    assert_eq!([got[0], got[1], got[302]], [9.0; 3]);
}
