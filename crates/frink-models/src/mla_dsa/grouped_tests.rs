//! The attention over chosen blocks against libggml's answers
//! (`grouped_vectors.txt`, written by `tools/oracle/msa_vectors.sh`). The
//! inputs are drawn as `tools/ggml_msa_vectors.c` draws them, in the same
//! order, so the parts are checked in one test.

use super::*;
use frink_core::tensor::Tensor;

const HD: usize = 32;
const KV: usize = 2;
const HEADS: usize = 2 * KV;
const BLOCK: usize = 2;
/// The blocks each K/V head keeps, in their order.
const KEPT: [[usize; 3]; KV] = [[2, 0, 1], [1, 3, 2]];
/// Where the host's ggml takes another kernel than the file's.
const OTHER_KERNEL_TOL: f32 = 2e-5;

struct Draw(u32);

impl Draw {
    fn next(&mut self) -> f32 {
        self.0 = (self.0.wrapping_mul(1_664_525)).wrapping_add(1_013_904_223);
        ((self.0 >> 16) as i32) as f32 / 32768.0 - 1.0
    }

    fn input(&mut self, n: usize, by: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * by).collect()
    }

    /// The heads of `n` tokens, then K and V of them and the `start` before.
    fn history(&mut self, n: usize, start: usize) -> (Vec<f32>, GroupedCache) {
        let q = self.input(n * HEADS * HD, 3.0);
        let mut cache = attn().new_cache(KvDtype::F32);
        let rows = (start + n) * KV * HD;
        cache.k.extend_from_f32(&self.input(rows, 2.0));
        cache.v.extend_from_f32(&self.input(rows, 1.0));
        (q, cache)
    }
}

fn golden(part: &str) -> Vec<u32> {
    let line = include_str!("grouped_vectors.txt")
        .lines()
        .find_map(|l| l.strip_prefix(part)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no {part} in the file"));
    let words = line.split(' ');
    words.map(|x| u32::from_str_radix(x, 16).unwrap()).collect()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn check(part: &str, got: &[f32]) {
    let want: Vec<f32> = golden(part).into_iter().map(f32::from_bits).collect();
    let worst = worst(got, &want);
    println!("{part}: worst {worst:e}");
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(got), bits(&want), "{part}: worst {worst:e}");
    } else {
        assert!(worst <= OTHER_KERNEL_TOL, "{part}: worst {worst:e}");
    }
}

/// The shape alone: what is under test starts after the projections.
fn attn() -> GroupedAttn {
    let none = || WeightMatrix::F32(Tensor::new(vec![0.0], vec![1, 1]));
    GroupedAttn {
        shape: GroupedShape {
            n_head: HEADS,
            n_head_kv: KV,
            head_dim: HD,
            rms_eps: 1e-5,
            rope: HeadRope::new(16, 10_000.0, super::super::Pairing::Neox, None),
        },
        q: none(),
        k: none(),
        v: none(),
        wo: none(),
        q_norm: Vec::new().into(),
        k_norm: Vec::new().into(),
        indexer: None,
    }
}

/// `KEPT` moved on by one block a token, and a token's own block.
fn kept(n: usize, start: usize) -> Vec<Vec<usize>> {
    let blocks = (start + n + 1) / BLOCK;
    let of = |i: usize| {
        KEPT.map(|kept| {
            let mut kept: Vec<usize> = kept.iter().map(|b| (b + i) % blocks).collect();
            kept.push((start + i) / BLOCK);
            kept
        })
    };
    (0..n).flat_map(of).collect()
}

/// An f32 K and V are read as they are, whichever kernel reads them.
#[test]
fn chosen_blocks_are_read_as_ggml_reads_them() {
    let (attn, mut draw) = (attn(), Draw(0x4D33));

    let (q, cache) = draw.history(1, 6);
    let blocks = KEPT.map(|k| k.to_vec());
    check("gathered", &attn.gathered(&cache, &q, BLOCK, &blocks));

    for (part, n, start) in [("masked", 5, 8), ("tiled", 70, 8)] {
        let (q, cache) = draw.history(n, start);
        assert_eq!(takes_tiled(n, HD), part == "tiled");
        let out = attn.masked(&cache, &q, BLOCK, &kept(n, start), start);
        check(part, &out[(n - 1) * HEADS * HD..]);
    }

    let scores = draw.input(11, 1.0);
    let rule = BlockRule {
        block: BLOCK,
        kept: 5,
        local: 0,
    };
    let order: Vec<u32> = rule.choose(&scores).iter().map(|&b| b as u32).collect();
    assert_eq!(order, golden("order"));
}

/// The last blocks come first whatever they score and count towards the kept
/// ones, by their place among themselves; a token with fewer keeps them all.
#[test]
fn the_last_blocks_are_kept_whatever_they_score() {
    let rule = BlockRule {
        block: 4,
        kept: 3,
        local: 2,
    };
    // By score 3, 4, 1 and then the swap of the first two.
    assert_eq!(rule.choose(&[0.5, 0.9, 0.7, -2.0, -1.0]), [4, 3, 1]);
    assert_eq!(rule.choose(&[0.5, -0.9]), [1, 0]);
    assert_eq!(rule.choose(&[0.5]), [0]);
}

/// The last blocks score the same, 1e30, and which comes first is up to
/// llama.cpp's C++ library. It is no other answer, only another sum.
#[test]
fn the_order_of_blocks_that_tie_changes_the_rounding_alone() {
    let (attn, mut draw) = (attn(), Draw(0x7135));
    let mut moved = 0.0f32;
    for _ in 0..50 {
        let (q, cache) = draw.history(1, 6);
        let of = |kept: [usize; 3]| {
            let kept = [kept.to_vec(), kept.to_vec()];
            attn.gathered(&cache, &q, BLOCK, &kept)
        };
        let (one, other) = (of([3, 2, 0]), of([2, 3, 0]));
        moved = moved.max(worst(&one, &other));
        assert!(worst(&one, &of([2, 1, 0])) > 1e-3, "another block shows");
    }
    println!("the order of two blocks: {moved:e}");
    assert!(0.0 < moved && moved < 1e-6, "{moved:e}");
}
