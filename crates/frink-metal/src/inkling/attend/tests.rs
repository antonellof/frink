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

    /// `round` is what the queries and the probabilities go through before
    /// they are multiplied.
    fn exact(&self, round: impl Fn(f64) -> f64) -> Vec<f64> {
        let s = self.shape;
        let (hd, kv_w) = (s.head_dim, s.n_head_kv * s.head_dim);
        let mut out = Vec::new();
        for i in 0..self.rows {
            let here = self.pos + i;
            let from = s.window.map_or(0, |w| (here + 1).saturating_sub(w));
            for h in 0..s.n_head {
                let of = h / (s.n_head / s.n_head_kv) * hd;
                let q = &self.q[(i * s.n_head + h) * hd..][..hd];
                let bias = &self.table[(i * s.n_head + h) * (s.extent + 1)..][..s.extent + 1];
                let e: Vec<f64> = (from..=here)
                    .map(|p| {
                        let k = &self.k[p * kv_w + of..][..hd];
                        let dot: f64 = k
                            .iter()
                            .zip(q)
                            .map(|(k, q)| f64::from(k.to_f32()) * round(f64::from(*q)))
                            .sum();
                        let bias = f64::from(bias[(here - p).min(s.extent)]);
                        (dot / (hd as f64).sqrt() + bias).exp()
                    })
                    .collect();
                let sum = 1.0 + e.iter().sum::<f64>();
                out.extend((0..hd).map(|c| {
                    let v = |j: usize| self.v[(from + j) * kv_w + of + c].to_f32();
                    let terms = e.iter().enumerate();
                    terms
                        .map(|(j, e)| round(e / sum) * f64::from(v(j)))
                        .sum::<f64>()
                }));
            }
        }
        out
    }
}

fn furthest(got: &[f32], want: &[f64]) -> f64 {
    let pairs = got.iter().zip(want);
    pairs
        .map(|(g, w)| (f64::from(*g) - w).abs())
        .fold(0.0, f64::max)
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
/// exact. Measured with half tiles: 1.5e-5 at the most, a probability on a
/// tie, where the function without the rounding is 1.2e-4 off at the
/// least. A tensor unit reads both as f32 and rounds inside, in a precision
/// Metal does not state: 7.3e-4 from either function, half a step of its
/// half output.
///
/// Sabotages, each red in all three modes: the bias one key late; `lo` left
/// out of `ink_values`; the window ignored in `ink_probs`.
/// Without tensor units each of the two roundings shows: against `exact`
/// with only the queries rounded, or only the probabilities, this is red
/// (2.8e-4 and 4.7e-4).
#[test]
#[ignore = "needs Metal"]
fn a_batch_attends_as_the_rounded_function_does() {
    let half = |x: f64| f64::from(half::f16::from_f64(x).to_f32());
    for case in cases() {
        let got = case.gemm(QUERIES);
        let off = furthest(&got, &case.exact(half));
        let at = format!("{} rows at {}", case.rows, case.pos);
        if crate::tensor_mm::has_tensor() {
            assert!(off < 1.5e-3, "{at}: {off}");
        } else {
            let plain = furthest(&got, &case.exact(|x| x));
            assert!(
                off < 3e-5 && plain > 3e-5,
                "{at}: {off}, not rounded {plain}"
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
