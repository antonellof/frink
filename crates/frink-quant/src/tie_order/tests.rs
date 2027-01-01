use super::*;

/// The rows of `tools/oracle/argsort_ties.cpp`.
fn row(n: usize, kinds: u32) -> Vec<f32> {
    let mut x = (n as u32).wrapping_mul(2_654_435_761).wrapping_add(kinds);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % kinds) as f32 * 0.25 - 0.25
        })
        .collect()
}

/// `ggml_metal.txt` is ggml-metal's own argsort at the pin on an M5, whose
/// threadgroup of 1024 sorts the rows up to there in one block and merges
/// the longer ones.
///
/// Sabotage: take the lowest index of equals; swap on equals; start a
/// block of the merge from the last one; each red.
#[test]
fn equal_scores_come_as_ggml_metals_argsort_leaves_them() {
    let (mut lines, mut not_lowest) = (0, 0);
    for line in include_str!("ggml_metal.txt").lines() {
        let mut words = line.split(' ');
        let mut next = || words.next().expect("a width, the kinds and a hash");
        let n: usize = next().parse().unwrap();
        let kinds: u32 = next().parse().unwrap();
        let hash = u32::from_str_radix(next(), 16).unwrap();
        let first: Vec<usize> = words.map(|w| w.parse().unwrap()).collect();
        let scores = row(n, kinds);
        let order = TieOrder::MetalSort { threads: 1024 }.top_k(&scores, n);
        assert_eq!(order[..first.len()], first, "{n} scores of {kinds} kinds");
        let fnv = order
            .iter()
            .flat_map(|&id| (id as u32).to_le_bytes())
            .fold(2_166_136_261u32, |h, b| {
                (h ^ u32::from(b)).wrapping_mul(16_777_619)
            });
        assert_eq!(fnv, hash, "{n} scores of {kinds} kinds, past the first ids");
        // The rule is worth its code only where it differs.
        lines += 1;
        not_lowest += usize::from(order != TieOrder::LowestIndex.top_k(&scores, n));
    }
    assert_eq!(lines, 104);
    assert_eq!(not_lowest, 70);
}

/// A GPU with a smaller threadgroup sorts a row by more blocks, and that
/// moves equal scores. No such GPU ran: this holds the merge to sorting the
/// blocks alone and taking the earlier of two equal heads.
#[test]
fn a_smaller_threadgroup_merges_its_blocks() {
    assert_eq!(sort_block(6, 1024), 8);
    assert_eq!(sort_block(8, 1024), 8);
    assert_eq!(sort_block(900, 1024), 1024);
    assert_eq!(sort_block(900, 1000), 512);
    assert_eq!(sort_block(9, 4), 4);
    let scores = [1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0, 2.0];
    let blocks = TieOrder::MetalSort { threads: 4 };
    let alone = |from: usize| -> Vec<usize> {
        let row = &scores[from..(from + 4).min(scores.len())];
        let order = blocks.top_k(row, 4).into_iter();
        order.map(|id| id + from).collect()
    };
    let all = [alone(0), alone(4), alone(8)].concat();
    let of = |score: f32| all.iter().copied().filter(move |&id| scores[id] == score);
    let want: Vec<usize> = of(2.0).chain(of(1.0)).collect();
    assert_eq!(blocks.top_k(&scores, 9), want);
    assert_ne!(
        TieOrder::MetalSort { threads: 1024 }.top_k(&scores, 9),
        want
    );
    // One at a time, a merge alone: the lowest index.
    let one = TieOrder::MetalSort { threads: 1 };
    assert_eq!(
        one.top_k(&scores, 9),
        TieOrder::LowestIndex.top_k(&scores, 9)
    );
}

/// Sabotage: `total_cmp` in `descending`; red for the zeros.
#[test]
fn both_zeros_are_one_score() {
    let scores = [-0.0, 0.0, -0.0, 0.0, -1.0];
    let (lowest, sort) = (TieOrder::LowestIndex, TieOrder::MetalSort { threads: 1024 });
    assert_eq!(lowest.top_k(&scores, 3), [0, 1, 2]);
    assert_eq!(
        sort.top_k(&scores, 5),
        sort.top_k(&scores.map(|s| s + 0.0), 5)
    );
}

/// Sabotage: rank by `total_cmp`; red.
#[test]
fn a_nan_comes_first_whatever_its_sign() {
    for nan in [f32::NAN, -f32::NAN] {
        let scores = [0.5, 0.9, nan, 0.9];
        for ties in [TieOrder::LowestIndex, TieOrder::MetalSort { threads: 1024 }] {
            assert_eq!(ties.top_k(&scores, 1), [2], "{ties:?}");
        }
        assert_eq!(TieOrder::LowestIndex.top_k(&scores, 3), [2, 1, 3]);
    }
}

/// `ggml_metal_top_k.txt` is `ggml_top_k` on an M5 at the pin, over rows
/// whose last columns are masked (`tools/oracle/top_k_ties.cpp`).
///
/// The masked columns count for the kernel, and change nothing in the sort.
///
/// Sabotage: sort past 128 columns; the lowest index up to there; the
/// order of `seen` columns; each red.
#[test]
fn a_masked_row_is_cut_as_ggml_metals_top_k_cuts_it() {
    let (mut lines, mut not_lowest, mut not_by_seen) = (0, 0, 0);
    for line in include_str!("ggml_metal_top_k.txt").lines() {
        let words: Vec<usize> = line.split(' ').map(|w| w.parse().unwrap()).collect();
        let ([n, kinds, seen], want) = words.split_first_chunk().unwrap();
        let mut scores = row(*n, *kinds as u32);
        scores[*seen..].fill(f32::NEG_INFINITY);
        let kept = |ties: TieOrder, scores: &[f32]| {
            let mut ids = ties.top_k(scores, want.len());
            ids.sort_unstable();
            ids
        };
        let ties = TieOrder::of_metal_top_k(*n, 1024);
        assert_eq!(
            kept(ties, &scores),
            want,
            "{n} columns, {kinds} kinds, {seen} seen"
        );
        lines += 1;
        not_lowest += usize::from(kept(TieOrder::LowestIndex, &scores) != want);
        assert_eq!(
            kept(ties, &scores[..*seen]),
            want,
            "{n} columns, {seen} alone"
        );
        let by_seen = TieOrder::of_metal_top_k(*seen, 1024);
        not_by_seen += usize::from(kept(by_seen, &scores) != want);
    }
    assert_eq!(lines, 108);
    assert!(not_lowest > 0, "a rule that is the lowest index throughout");
    assert!(not_by_seen > 0, "no row tells the columns from those seen");
}

/// The counts libllama's Metal log shows for a cache of 256 cells, and where
/// each rule steps (`kpool_pad`, `get_n_kv`, `n_blk`).
#[test]
fn the_columns_are_those_the_graphs_make() {
    let pools = |held| Columns::Pools.count(held, 4);
    assert_eq!([pools(1), pools(255), pools(256)], [64, 64, 128]);
    assert_eq!([pools(511), pools(512)], [128, 192]);
    let cells = |held| Columns::CellPools.count(held, 3);
    assert_eq!([cells(1), cells(256), cells(257)], [86, 86, 171]);
    let runs = |held| Columns::Runs.count(held, 3);
    assert_eq!([runs(0), runs(256), runs(257)], [86, 86, 171]);
    assert_eq!(Columns::Cells.count(0, 1), 256);
    assert_eq!(Columns::Cells.count(257, 1), 512);
}
