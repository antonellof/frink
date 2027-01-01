//! The GEMM's attention against the same function in f64, and against the
//! decode kernel that serves the batches it does not take.

use super::*;
use crate::attn::MetalKvDtype;
use crate::bind::testing::{buf, noise, read, run};
use crate::fa_vec_decode::{encode_gqa_fa_vec, FaRelBias};
use crate::gpu::shared_metal;

/// Eight heads over four of keys, the last extent of the table shorter
/// than the keys in use, so far keys share its last row.
const SHAPE: SlotShape = SlotShape {
    n_head: 8,
    n_head_kv: 4,
    head_dim: 128,
    extent: 24,
    window: None,
};

/// A batch of `rows` queries from position `pos` over random keys.
struct Case {
    shape: SlotShape,
    pos: usize,
    rows: usize,
    k: Vec<half::f16>,
    v: Vec<half::f16>,
    q: Vec<f32>,
    table: Vec<f32>,
}

impl Case {
    fn new(shape: SlotShape, pos: usize, rows: usize) -> Self {
        let kv = shape.n_head_kv * shape.head_dim * (pos + rows);
        let half = |seed| {
            let rows = noise(kv, seed, 1.0);
            rows.into_iter().map(half::f16::from_f32).collect()
        };
        Self {
            shape,
            pos,
            rows,
            k: half(1),
            v: half(2),
            q: noise(rows * shape.n_head * shape.head_dim, 3, 2.0),
            table: noise(rows * shape.n_head * (shape.extent + 1), 4, 1.0),
        }
    }

    fn kv(&self) -> MetalKvBuffers {
        let s = self.shape;
        // Room beyond the keys, holding what must not be read.
        let room = self.pos + self.rows + 9;
        let kv =
            MetalKvBuffers::with_capacity_dtype(s.n_head_kv, s.head_dim, room, MetalKvDtype::F16)
                .unwrap();
        for (store, rows) in [(&kv.k, &self.k), (&kv.v, &self.v)] {
            let n = room * s.n_head_kv * s.head_dim;
            // SAFETY: a fresh shared f16 store of `n` values, which no
            // command buffer has seen.
            let all = unsafe {
                std::slice::from_raw_parts_mut(store.contents().as_ptr() as *mut half::f16, n)
            };
            all.fill(half::f16::from_f32(1000.0));
            all[..rows.len()].copy_from_slice(rows);
        }
        kv
    }

    fn gemm(&self, cut: usize) -> Vec<f32> {
        let dev = &shared_metal().unwrap().device;
        let (q, table) = (buf(dev, &self.q), buf(dev, &self.table));
        let out = buf(dev, &vec![0.0; self.q.len()]);
        let mut need = floats(&[self.shape], self.pos, self.rows);
        need[0] *= cut.div_ceil(QUERIES);
        need[1] *= cut.div_ceil(QUERIES);
        let scratch = AttendScratch::new(dev, need).unwrap();
        let kv = self.kv();
        run(|enc, dev| {
            Attend {
                shape: self.shape,
                kv: &kv,
                pos: self.pos,
                rows: self.rows,
                q: At::of(&q),
                table: At::of(&table),
                out: At::of(&out),
            }
            .encode(enc, dev, &scratch, cut)
            .unwrap()
        });
        read(&out, self.q.len())
    }

    /// The decode kernel, a query at a time.
    fn by_query(&self) -> Vec<f32> {
        let dev = &shared_metal().unwrap().device;
        let s = self.shape;
        let (q, table) = (buf(dev, &self.q), buf(dev, &self.table));
        let out = buf(dev, &vec![0.0; self.q.len()]);
        let zero = buf(dev, &vec![0.0; s.n_head]);
        let kv = self.kv();
        run(|enc, dev| {
            for i in 0..self.rows {
                let seq_len = self.pos + i + 1;
                let at = i * s.n_head * s.head_dim;
                encode_gqa_fa_vec(
                    enc,
                    dev,
                    RowsAt::after_f32(&q, at),
                    &kv.k,
                    &kv.v,
                    RowsAt::after_f32(&out, at),
                    s.n_head as u32,
                    s.n_head_kv as u32,
                    s.head_dim as u32,
                    seq_len as u32,
                    s.window.map_or(0, |w| seq_len.saturating_sub(w)) as u32,
                    crate::attn::Score::per_head_width(None).args(s.head_dim as u32),
                    Some(&zero),
                    Some(FaRelBias {
                        table: RowsAt::after_f32(&table, i * s.n_head * (s.extent + 1)),
                        extent: s.extent as u32,
                    }),
                )
                .unwrap();
            }
        });
        read(&out, self.q.len())
    }

    /// What `query` of `head` attends to, in f64, its floats through `round`.
    fn softmax(&self, query: usize, head: usize, round: &impl Fn(f64) -> f64) -> Softmax {
        let s = self.shape;
        let (hd, kv_w) = (s.head_dim, s.n_head_kv * s.head_dim);
        let here = self.pos + query;
        let from = s.window.map_or(0, |w| (here + 1).saturating_sub(w));
        let of = head / (s.n_head / s.n_head_kv) * hd;
        let row = query * s.n_head + head;
        let q = &self.q[row * hd..][..hd];
        let bias = &self.table[row * (s.extent + 1)..][..s.extent + 1];
        let scale = 1.0 / (hd as f64).sqrt();
        let scores = (from..=here).map(|p| {
            let k = &self.k[p * kv_w + of..][..hd];
            let terms = k.iter().zip(q);
            let dot = Sum::of(terms.map(|(k, q)| f64::from(k.to_f32()) * round(f64::from(*q))));
            let score = dot.sum * scale + f64::from(bias[(here - p).min(s.extent)]);
            // The constant, its product and the bias's sum.
            (
                score,
                dot.off * scale + U * (2.0 * (dot.sum * scale).abs() + score.abs()),
            )
        });
        let scores: Vec<(f64, f64)> = scores.collect();
        Softmax::of(&scores, from * kv_w + of)
    }

    /// Every cell of the output and how far from it the kernel may be.
    /// `round` is what the queries and the probabilities go through before
    /// they are multiplied.
    fn exact(&self, round: impl Fn(f64) -> f64) -> Vec<(f64, f64)> {
        let s = self.shape;
        let mut out = Vec::new();
        for (query, head) in (0..self.rows).flat_map(|i| (0..s.n_head).map(move |h| (i, h))) {
            let seen = self.softmax(query, head, &round);
            out.extend((0..s.head_dim).map(|c| {
                let v = |j: usize| {
                    f64::from(self.v[seen.values + j * s.n_head_kv * s.head_dim + c].to_f32())
                };
                let probs = seen.probs.iter().enumerate();
                let sum = Sum::of(probs.clone().map(|(j, (p, _))| round(*p) * v(j)));
                // A probability rounds to one number all over its range, or
                // lies so near a tie that another sum may take the other.
                let sides =
                    probs.map(|(j, (p, off))| (round(p + off) - round(p - off)) * v(j).abs());
                (sum.sum, sum.off + sides.sum::<f64>())
            }));
        }
        out
    }
}

/// How far one f32 operation is from its result, as a part of it: half an
/// ulp to the nearest, a whole one towards zero, and the Metal Shading
/// Language Specification allows a GPU either (8.2).
const U: f64 = f32::EPSILON as f64;

/// A dot product in f32 as the GEMM takes it, eight terms in any order and
/// then their sum onto the tiles' before.
struct Sum {
    sum: f64,
    /// Each operation's [`U`] of the most it can hold: a product of its
    /// term, seven sums of the eight terms, one of the sum so far.
    off: f64,
}

impl Sum {
    fn of(terms: impl Iterator<Item = f64>) -> Self {
        let terms: Vec<f64> = terms.collect();
        let (mut sum, mut off) = (0.0f64, 0.0);
        for tile in terms.chunks(8) {
            sum += tile.iter().sum::<f64>();
            off += U * (8.0 * tile.iter().map(|t| t.abs()).sum::<f64>() + sum.abs());
        }
        Self { sum, off }
    }
}

struct Softmax {
    /// Where the first key's values start.
    values: usize,
    /// A key's probability, and how far `ink_probs` may be from it.
    probs: Vec<(f64, f64)>,
}

impl Softmax {
    /// `scores` are a key's score and how far the kernel's may be from it.
    fn of(scores: &[(f64, f64)], values: usize) -> Self {
        // The sink's score is 0. All are taken less the largest, whose own
        // error falls out of the quotient.
        let most = scores.iter().fold(0.0, |m: f64, s| m.max(s.0));
        let sink = (0.0, 0.0);
        let e = scores.iter().chain([&sink]).map(|(score, off)| {
            let x = score - most;
            // The difference, and `exp` with fast math (Table 8.2).
            let exp = f64::from(f32::EPSILON) * (3.0 + (2.0 * x.abs()).floor());
            (x.exp(), off + U * x.abs() + exp)
        });
        let e: Vec<(f64, f64)> = e.collect();
        let sum: f64 = e.iter().map(|e| e.0).sum();
        // No probability is under more than 64 sums: one of its thread's, 31
        // of a simdgroup's, 31 of the simdgroups' and the sink's.
        let sum_off = e.iter().map(|(e, off)| e / sum * off).sum::<f64>() + 64.0 * U;
        // `1 / sum` is within an ulp, and its product.
        let prob = |(e, off): &(f64, f64)| (e / sum, e / sum * (off + sum_off + 2.0 * U));
        Self {
            values,
            probs: e[..scores.len()].iter().map(prob).collect(),
        }
    }
}

fn furthest(got: &[f32], want: &[(f64, f64)]) -> f64 {
    let pairs = got.iter().zip(want);
    pairs
        .map(|(g, w)| (f64::from(*g) - w.0).abs())
        .fold(0.0, f64::max)
}

/// The cells further from `want` than the kernel may be.
fn beyond(got: &[f32], want: &[(f64, f64)]) -> usize {
    let far = |(g, w): &(&f32, &(f64, f64))| (f64::from(**g) - w.0).abs() > w.1 || g.is_nan();
    got.iter().zip(want).filter(far).count()
}

/// Batches after a cache and into an empty one, key counts that are no
/// whole number of 32, and a window that starts inside the batch.
fn cases() -> Vec<Case> {
    let sliding = SlotShape {
        window: Some(24),
        ..SHAPE
    };
    vec![
        Case::new(SHAPE, 0, 20),
        Case::new(SHAPE, 45, 40),
        Case::new(sliding, 0, 70),
        Case::new(sliding, 61, 40),
    ]
}

/// The queries and the probabilities rounded to half, everything else
/// exact. With half tiles a cell may be off by what the kernel's own f32
/// operations can add up to, 2.5e-6 at the most, and by a probability that they can
/// carry over a tie between two halves, which GPUs do differently: in the
/// last case query 14 of head 1 gives key 68 a probability of 3.44696e-2, half
/// an ulp from one, and the side it falls on moves a cell by 3.0e-5 (an
/// Apple7 takes the other than an M5). A tensor unit reads both as f32 and
/// rounds inside, in a precision Metal does not state: 7.3e-4 from either
/// function, half a step of its half output.
///
/// Sabotages, each red in all three modes: the bias one key late; `lo` left
/// out of `ink_values`; the window ignored in `ink_probs`.
/// Without tensor units each of the two roundings shows: against `exact`
/// with only the queries rounded, or only the probabilities, this is red.
#[test]
#[ignore = "needs Metal"]
fn a_batch_attends_as_the_rounded_function_does() {
    let half = |x: f64| f64::from(half::f16::from_f64(x).to_f32());
    for case in cases() {
        let got = case.gemm(QUERIES);
        let want = case.exact(half);
        let off = furthest(&got, &want);
        let at = format!("{} rows at {}", case.rows, case.pos);
        if crate::tensor_mm::has_tensor() {
            assert!(off < 1.5e-3, "{at}: {off}");
        } else {
            let (far, plain) = (beyond(&got, &want), beyond(&got, &case.exact(|x| x)));
            assert!(
                far == 0 && plain > 0,
                "{at}: {far} cells too far, {off} at the most; not rounded {plain}"
            );
        }
    }
}

/// Sabotage: choose a slice's kernel by its own rows (`encode_mul_mm_sg`
/// for `encode_gemm_tiles_at`); the last slice of eight goes to another.
#[test]
#[ignore = "needs Metal"]
fn the_slices_of_the_queries_change_no_bit() {
    for case in cases() {
        let sliced = case.gemm(QUERIES);
        assert_eq!(sliced, case.gemm(4 * QUERIES), "{} rows", case.rows);
    }
}

/// From 9 to 16 rows ggml-metal has a few-row kernel for F16, which rounds
/// nothing, and so must what runs here: the decode kernel, a query at a
/// time. Measured 1.8e-7.
#[test]
#[ignore = "needs Metal"]
fn the_batches_the_gemm_leaves_are_not_rounded() {
    for rows in [9, 12, 16] {
        for pos in [0, 11, 45] {
            assert!(!takes_gemm(128, pos + rows, rows).unwrap());
            let case = Case::new(SHAPE, pos, rows);
            let off = furthest(&case.by_query(), &case.exact(|x| x));
            assert!(off < 1e-6, "{rows} rows at {pos}: {off}");
        }
    }
}

/// The width of P·V is the padded number of keys. By the number in use, 20
/// keys are too narrow for the GEMM at any row count, and 40, no whole
/// number of 64, take it from 9 rows.
///
/// Sabotage: leave out `next_multiple_of(KEYS_PAD)`.
#[test]
fn the_kernel_goes_by_the_padded_keys() {
    let by_keys_in_use = |keys, rows| plane_takes_gemm("F16", keys, rows);
    assert!(!by_keys_in_use(20, 17) && takes_gemm(128, 20, 17).unwrap());
    assert!(by_keys_in_use(40, 12) && !takes_gemm(128, 40, 12).unwrap());
    for hd in [128, 256, 512] {
        for rows in 1..=512 {
            assert_eq!(takes_gemm(hd, rows, rows).unwrap(), rows > 16);
        }
    }
}

/// The buffers follow the keys the batch reads: a window's, not the
/// cache's.
#[test]
fn the_scratch_is_sized_by_the_keys_in_use() {
    let sliding = SlotShape {
        window: Some(24),
        ..SHAPE
    };
    let [q, scores, values] = floats(&[SHAPE], 1000, 40);
    assert_eq!(q, 8 * 32 * 128);
    assert_eq!(scores, 8 * 32 * 1040);
    assert_eq!(values, 4 * 128 * 1040 / 2);
    // 24 back from the first query, and the batch.
    assert_eq!(floats(&[sliding], 1000, 40)[1], 8 * 32 * (23 + 40));
    assert_eq!(floats(&[sliding, SHAPE], 1000, 40)[1], scores);
}
