//! One query against the cache, a run of heads at a time: the rows, the
//! terms of a head's score, and the tasks.

use super::*;
use crate::cache::PagedKvStore;

/// Where [`attend_in_head_runs`] gets key/value row `t` of KV head `kv_h`,
/// as f32: borrowed from an f32 store, widened into the scratch from an
/// f16 one (`KvRows::read`).
pub(super) trait KvRowSource: Sync {
    fn rows<'s>(
        &'s self,
        t: usize,
        kv_h: usize,
        k_scratch: &'s mut Vec<f32>,
        v_scratch: &'s mut Vec<f32>,
    ) -> (&'s [f32], &'s [f32]);

    /// The same rows borrowed as the store holds them, each half at its
    /// own type: what ggml's one-chunk kernel reads ([`ggml_fa`]).
    fn rows_raw(&self, t: usize, kv_h: usize) -> (KvRows<'_>, KvRows<'_>);

    /// What the K and the V rows are stored as.
    fn types(&self) -> KvTypes;

    /// `(n_rot_k, n_rot_v)`: the rotation each half is stored under, 0
    /// for a half that is not q8_0 (`crate::kv_q8`). The kernel rotates
    /// Q by the first and its output back by the second.
    fn rotations(&self) -> (usize, usize);
}

/// `causal_gqa_attention_row`'s rows: `[seq_len, n_kv_heads, width]`.
/// V reads the first `v_head_dim` of each `v_stride`, which are equal but
/// where V is the head of the K row ([`super::causal_latent_attention`]).
pub(super) struct ContiguousRows<'a> {
    pub(super) k: KvRows<'a>,
    pub(super) v: KvRows<'a>,
    pub(super) n_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) v_head_dim: usize,
    pub(super) v_stride: usize,
}

/// The rotation a run of rows is stored under, 0 when it is not q8_0.
#[inline]
pub(super) fn rows_rotation(rows: KvRows<'_>) -> usize {
    match rows {
        KvRows::Q8_0(r) => r.rot(),
        KvRows::F32(_) | KvRows::F16(_) => 0,
    }
}

impl KvRowSource for ContiguousRows<'_> {
    #[inline]
    fn rows<'s>(
        &'s self,
        t: usize,
        kv_h: usize,
        k_scratch: &'s mut Vec<f32>,
        v_scratch: &'s mut Vec<f32>,
    ) -> (&'s [f32], &'s [f32]) {
        let row = t * self.n_kv_heads + kv_h;
        let (hd, vd) = (self.head_dim, self.v_head_dim);
        (
            self.k.read(row * hd..(row + 1) * hd, k_scratch),
            self.v
                .read(row * self.v_stride..row * self.v_stride + vd, v_scratch),
        )
    }

    #[inline]
    fn rows_raw(&self, t: usize, kv_h: usize) -> (KvRows<'_>, KvRows<'_>) {
        let row = t * self.n_kv_heads + kv_h;
        let (hd, vd) = (self.head_dim, self.v_head_dim);
        (
            self.k.slice(row * hd..(row + 1) * hd),
            self.v.slice(row * self.v_stride..row * self.v_stride + vd),
        )
    }

    fn types(&self) -> KvTypes {
        KvTypes {
            k: self.k.dtype(),
            v: self.v.dtype(),
        }
    }

    fn rotations(&self) -> (usize, usize) {
        (rows_rotation(self.k), rows_rotation(self.v))
    }
}

/// `causal_gqa_attention_paged_sinks`'s rows: position `t` lives at
/// offset `t % block_size` of page `block_table[t / block_size]`.
pub(super) struct PagedRows<'a> {
    pub(super) store: &'a PagedKvStore,
    pub(super) block_table: &'a [usize],
    pub(super) block_size: usize,
    pub(super) head_dim: usize,
    pub(super) v_head_dim: usize,
}

impl KvRowSource for PagedRows<'_> {
    #[inline]
    fn rows<'s>(
        &'s self,
        t: usize,
        kv_h: usize,
        k_scratch: &'s mut Vec<f32>,
        v_scratch: &'s mut Vec<f32>,
    ) -> (&'s [f32], &'s [f32]) {
        let block_id = self.block_table[t / self.block_size];
        let offset = t % self.block_size;
        let (hd, vd) = (self.head_dim, self.v_head_dim);
        (
            self.store
                .k_row(block_id, offset)
                .read(kv_h * hd..(kv_h + 1) * hd, k_scratch),
            self.store
                .v_row(block_id, offset)
                .read(kv_h * vd..(kv_h + 1) * vd, v_scratch),
        )
    }

    #[inline]
    fn rows_raw(&self, t: usize, kv_h: usize) -> (KvRows<'_>, KvRows<'_>) {
        let block_id = self.block_table[t / self.block_size];
        let offset = t % self.block_size;
        let (hd, vd) = (self.head_dim, self.v_head_dim);
        (
            self.store
                .k_row(block_id, offset)
                .slice(kv_h * hd..(kv_h + 1) * hd),
            self.store
                .v_row(block_id, offset)
                .slice(kv_h * vd..(kv_h + 1) * vd),
        )
    }

    fn types(&self) -> KvTypes {
        self.store.types()
    }

    fn rotations(&self) -> (usize, usize) {
        self.store.rotations()
    }
}

/// The per-query-head terms of one attention row.
pub(super) struct HeadTerms<'a> {
    /// `[n_heads, head_dim]`.
    pub(super) q: &'a [f32],
    pub(super) head_dim: usize,
    pub(super) scale: f32,
    pub(super) attn_softcap: Option<f32>,
    pub(super) sinks: Option<&'a [f32]>,
    pub(super) alibi: Option<&'a [f32]>,
    /// The query's position, for ALiBi's distance.
    pub(super) q_pos: f32,
    /// An additive term per query head and key, `[n_heads, n_keys]`
    /// indexed by the key's position in the cache: ggml's indexed
    /// attention bias (`ggml_flash_attn_ext_set_bias`), added to the
    /// mask cell before the score (`ggml-cpu/ops.cpp`, `mv +=
    /// bias_row[bins[ic]]`). [`causal_gqa_attention_biased`] is its one
    /// caller.
    pub(super) bias: Option<(&'a [f32], usize)>,
}

impl HeadTerms<'_> {
    /// The table bias of head `h` on key `t`, or zero.
    #[inline]
    pub(super) fn bias(&self, h: usize, t: usize) -> f32 {
        self.bias.map_or(0.0, |(b, n_keys)| b[h * n_keys + t])
    }

    /// Whether the table masks key `t` for head `h` (`-inf`): ggml's
    /// flash kernels step over such a cell (`if (mv == -INFINITY)
    /// continue`).
    #[inline]
    pub(super) fn excludes(&self, h: usize, t: usize) -> bool {
        self.bias(h, t) == f32::NEG_INFINITY
    }
}

/// Attends every query head over `keys`, writing `out`
/// (`[n_heads, v_head_dim]`).
///
/// One task per run of `per_task` query heads that share a KV head: the
/// task widens each K/V row ONCE and folds it into every head of its
/// run. Both kernels used to widen each row once per query head -- with
/// an f16 store that widening was the largest single cost of a decode
/// token at long context (Qwen3-8B, 32 heads over 8 KV heads, ~8k
/// tokens: more host time than the dot products and the V sums
/// together).
///
/// Each head still sees the same rows, in the same order, so the result
/// is bit-identical whatever `per_task` is (tests pin 1, 2 and 4).
///
/// [`AttnGraph::Flash`] and [`AttnGraph::FlashAsStored`] are ggml's
/// one-chunk flash attention ([`attend_in_head_runs_one_chunk`]), [`AttnGraph::MulMat`] its graph
/// without ([`ggml_kq`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_in_head_runs(
    rows: &impl KvRowSource,
    head: &HeadTerms<'_>,
    out: &mut [f32],
    group_size: usize,
    v_head_dim: usize,
    keys: std::ops::Range<usize>,
    per_task: usize,
    spread: Spread,
    graph: AttnGraph,
) {
    let group_size = group_size.max(1);
    assert!(
        per_task > 0 && group_size.is_multiple_of(per_task),
        "a run of {per_task} heads must not straddle a KV head (group of {group_size})"
    );
    let stored_f32 = rows.types() == KvTypes::same(KvDtype::F32);
    if let AttnGraph::MulMat {
        n_tokens,
        first_cell,
        packed_q,
    } = graph
    {
        assert!(
            stored_f32,
            "the mul_mat attention graph reads f32 K and V (FlashAttn::refusal)"
        );
        ggml_kq::attend(
            rows,
            head,
            out,
            group_size,
            v_head_dim,
            keys,
            (n_tokens, first_cell),
            packed_q,
            spread,
        );
        return;
    }
    attend_in_head_runs_one_chunk(
        rows,
        head,
        out,
        group_size,
        v_head_dim,
        keys,
        per_task,
        spread,
        graph == AttnGraph::FlashAsStored,
    );
}

/// [`attend_in_head_runs`] with flash attention, over any store: ggml's
/// one-chunk kernel ([`ggml_fa`]), each half read at its own type, as `ggml_compute_forward_flash_attn_ext_f16_one_chunk`
/// takes `kq_vec_dot` from the K type and `v_to_float` from the V type.
///
/// Per query head:
///
/// - K f16: the K·Q dot in the host ggml's `ggml_vec_dot_f16_f32` form,
///   Q in f32.
/// - K q8_0: Q rotated by the store's `n_rot_k` and rounded to q8_0
///   ([`ggml_fa::q8_query`]), each dot `ggml_vec_dot_q8_0_q8_0`.
/// - V f16: `ggml_vec_mad_f16_f32` into the f32 accumulator.
/// - V q8_0: each row dequantized once per run and accumulated with
///   `ggml_vec_mad_f32`, the head's output rotated back by `n_rot_v`,
///   as `build_attn` does after the flash op (`crate::kv_q8`).
/// - An f32 half: each row rounded to f16 as it is read, then read as an
///   f16 half, as llama.cpp casts an f32 K or V to f16 before flash
///   attention (`kv_store::KvTypes::attention`). With `as_stored` it is
///   read as it is: `ggml_vec_dot_f32` and `ggml_vec_mad_f32`.
///
/// llama.cpp's CPU runs this for an f16 store under
/// [`ggml_fa::GGML_FA_TILE_Q`] query rows, and at EVERY width for a
/// quantized K or for K and V of different types (an f32 half counted as
/// the f16 it is cast to): its tiled and split-KV paths take only
/// `k->type == v->type` in f32 or f16 (`ggml_compute_forward_flash_attn_ext_f16`).
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_in_head_runs_one_chunk(
    rows: &impl KvRowSource,
    head: &HeadTerms<'_>,
    out: &mut [f32],
    group_size: usize,
    v_head_dim: usize,
    keys: std::ops::Range<usize>,
    per_task: usize,
    spread: Spread,
    as_stored: bool,
) {
    use ggml_fa::{alibi_mask, dot_q8, kq_scale, q8_query, F16Head, F16Ops, VRow};
    let hd = head.head_dim;
    let ops = F16Ops::host();
    let (scale, softcap) = kq_scale(head.scale, head.attn_softcap);
    let k_is_q8 = rows.types().k == KvDtype::Q8_0;
    let (k_rot, v_rot) = rows.rotations();
    let attend_run = |task: usize, out_run: &mut [f32]| {
        let h0 = task * per_task;
        let kv_h = h0 / group_size;
        let n_run = out_run.len() / v_head_dim;
        let mut states: Vec<F16Head> = (0..n_run).map(|_| F16Head::new(v_head_dim)).collect();
        let q_h = |j: usize| &head.q[(h0 + j) * hd..(h0 + j + 1) * hd];
        // `q_to_vec_dot` once per head: q8_0 for a q8_0 K; an f32 or f16
        // K reads the query as it is (both types' `vec_dot_type` is F32
        // at the pin).
        let queries: Vec<frink_quant::Q8Activations> = if k_is_q8 {
            (0..n_run).map(|j| q8_query(q_h(j), k_rot)).collect()
        } else {
            Vec::new()
        };
        let mut v32 = vec![0f32; v_head_dim];
        // An f32 half's row cast to f16 (`ggml_cast` before the flash op).
        let mut k16 = vec![half::f16::ZERO; hd];
        let mut v16 = vec![half::f16::ZERO; v_head_dim];
        let to_f16 = |src: &[f32], dst: &mut [half::f16]| {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = half::f16::from_f32(s);
            }
        };
        for t in keys.clone() {
            let (k_t, v_t) = rows.rows_raw(t, kv_h);
            match v_t {
                KvRows::Q8_0(v) => v.dequantize_into(&mut v32),
                KvRows::F32(v) if !as_stored => to_f16(v, &mut v16),
                KvRows::F32(_) | KvRows::F16(_) => {}
            }
            if let (KvRows::F32(k), false) = (k_t, as_stored) {
                to_f16(k, &mut k16);
            }
            let v_row = match v_t {
                KvRows::F16(v) => VRow::F16(v),
                KvRows::F32(v) if as_stored => VRow::F32(v),
                KvRows::F32(_) => VRow::F16(&v16),
                KvRows::Q8_0(_) => VRow::F32(&v32),
            };
            for (j, state) in states.iter_mut().enumerate() {
                let h = h0 + j;
                if head.excludes(h, t) {
                    continue;
                }
                let dot = match k_t {
                    KvRows::F16(k) => ops.dot(k, q_h(j)),
                    KvRows::Q8_0(k) => dot_q8(k, &queries[j]),
                    KvRows::F32(k) if as_stored => crate::ggml_f32::vec_dot(k, q_h(j)),
                    KvRows::F32(_) => ops.dot(&k16, q_h(j)),
                };
                let mask = head
                    .alibi
                    .map_or(0.0, |s| alibi_mask(s[h], t as f32 - head.q_pos))
                    + head.bias(h, t);
                state.fold(ops, dot, scale, softcap, v_row, mask);
            }
        }
        for (j, (state, out_h)) in states
            .into_iter()
            .zip(out_run.chunks_mut(v_head_dim))
            .enumerate()
        {
            state.finish(ops, out_h, head.sinks.map(|s| s[h0 + j]));
            crate::kv_q8::fwht_rows(out_h, v_rot);
        }
    };
    match spread {
        Spread::Workers => crate::par::chunks_mut(out, per_task * v_head_dim, 1, attend_run),
        Spread::ThisThread => {
            for (task, out_run) in out.chunks_mut(per_task * v_head_dim).enumerate() {
                attend_run(task, out_run);
            }
        }
    }
}

/// Where [`attend_in_head_runs`] runs its tasks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Spread {
    /// Across the worker pool.
    Workers,
    /// On the calling thread. The paged kernel's: it runs under the
    /// store's read guard, inside a decode step that is itself a pool
    /// job (`par::decode_step`). A worker waiting on a nested join
    /// steals other jobs, and another request's decode step taking that
    /// layer's write guard on top of this guard deadlocks the worker.
    ThisThread,
}

/// How many query heads one task of [`attend_in_head_runs`] takes: a
/// divisor of `group_size`, so a task never spans two KV heads. The
/// whole group when that already makes enough tasks to keep every
/// worker busy, halved while it does not -- fewer heads per task means
/// more widening of the same rows, so it stops at about two tasks per
/// thread.
pub(super) fn heads_per_task(group_size: usize, n_kv_heads: usize, threads: usize) -> usize {
    let mut per_task = group_size.max(1);
    while per_task.is_multiple_of(2) && n_kv_heads * (group_size / per_task) < 2 * threads {
        per_task /= 2;
    }
    per_task
}
