//! Rotary position embedding (RoPE, both the split-half `apply_rope`
//! and interleaved `apply_rope_interleaved` conventions) and
//! grouped-query causal attention (GQA). This is the "vanilla"
//! attention path used as the correctness baseline.
//! `causal_mla_attention` adds DeepSeek-style latent attention over the
//! expanded K and V (`frink_models::mla`), and [`latent`] the absorbed form
//! over cached latents, with a choice of positions
//! (`frink_models::mla_dsa`).

use crate::kv_store::{KvDtype, KvRows, KvTypes};

pub mod ggml_fa;
pub mod ggml_kq;
mod graph;
mod head_runs;
mod latent;
mod mla;
mod paged;
mod ran;
mod rope;
mod score;
mod softmax;
mod tile;
mod vec_ops;
mod yarn;

pub use ggml_fa::tiled::takes_tiled;
pub use graph::{AttnGraph, FlashAttn};
use head_runs::{
    attend_in_head_runs, heads_per_task, ContiguousRows, HeadTerms, KvRowSource, Spread,
};
pub use latent::{causal_latent_attention, causal_latent_attention_tiled, LatentRows};
pub use mla::{causal_mla_attention, causal_mla_attention_scaled, causal_mla_attention_sinks};
pub use paged::{causal_gqa_attention_paged, causal_gqa_attention_paged_sinks};
pub(crate) use ran::note_host;
pub use ran::take_host_attention_ran;
pub(crate) use rope::rope_cache;
pub use rope::{
    apply_mrope, apply_rope, apply_rope_interleaved, apply_rope_interleaved_back,
    apply_rope_interleaved_with_freq_factors, apply_rope_interleaved_yarn,
    apply_rope_with_freq_factors, ggml_sin_cos, rope_rotate, Yarn,
};
pub use score::{per_width, Score};
#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) use softmax::expf_neon_lanes;
use softmax::softmax_row_exp_sum;
use tile::{pv_tile, qk_tile, KvTile};
use vec_ops::scale_inplace;
pub use yarn::{
    proportional_freq_factors, yarn_correction_range, yarn_freq_factors, YarnMix, YarnScaling,
};

/// Single-token causal attention for one query against all cached
/// key/value positions (0..=pos), grouped-query style: `n_kv_heads` may
/// be fewer than `n_heads`, with each KV head shared by
/// `n_heads / n_kv_heads` query heads.
///
/// `q` is [n_heads, head_dim]; `k_cache`/`v_cache` are
/// [seq_len, n_kv_heads, head_dim] flattened row-major. Returns
/// [n_heads, head_dim].
pub fn causal_gqa_attention<'a>(
    q: &[f32],
    k_cache: impl Into<KvRows<'a>>,
    v_cache: impl Into<KvRows<'a>>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Vec<f32> {
    causal_gqa_attention_softcap(
        q, k_cache, v_cache, n_heads, n_kv_heads, head_dim, seq_len, None,
    )
}

/// [`causal_gqa_attention`] with optional Gemma-2 attention logit softcap.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_softcap<'a>(
    q: &[f32],
    k_cache: impl Into<KvRows<'a>>,
    v_cache: impl Into<KvRows<'a>>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    attn_softcap: Option<f32>,
) -> Vec<f32> {
    causal_gqa_attention_row(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        head_dim,
        seq_len,
        None,
        None,
        Score::per_head_width(attn_softcap),
        None,
        AttnGraph::Flash,
    )
}

/// Sliding-window variant of [`causal_gqa_attention`]: the query (the
/// last cached position) sees only the most recent `window` positions,
/// including its own.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_windowed<'a>(
    q: &[f32],
    k_cache: impl Into<KvRows<'a>>,
    v_cache: impl Into<KvRows<'a>>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    window: usize,
) -> Vec<f32> {
    causal_gqa_attention_windowed_softcap(
        q, k_cache, v_cache, n_heads, n_kv_heads, head_dim, seq_len, window, None,
    )
}

/// [`causal_gqa_attention_windowed`] with optional attention logit softcap.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_windowed_softcap<'a>(
    q: &[f32],
    k_cache: impl Into<KvRows<'a>>,
    v_cache: impl Into<KvRows<'a>>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    window: usize,
    attn_softcap: Option<f32>,
) -> Vec<f32> {
    assert!(window > 0, "window must be positive");
    causal_gqa_attention_row(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        head_dim,
        seq_len,
        Some(window),
        None,
        Score::per_head_width(attn_softcap),
        None,
        AttnGraph::Flash,
    )
}

/// [`causal_gqa_attention`] with gpt-oss / MiMo-V2 attention sinks: one
/// learned logit per query head that joins the softmax and contributes
/// nothing to the output (`ggml_soft_max_add_sinks`). Carries no
/// softcap, as llama.cpp's sink arm carries none.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_sinks<'a>(
    q: &[f32],
    k_cache: impl Into<KvRows<'a>>,
    v_cache: impl Into<KvRows<'a>>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    window: Option<usize>,
    sinks: &[f32],
) -> Vec<f32> {
    causal_gqa_attention_row(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        head_dim,
        seq_len,
        window,
        Some(sinks),
        Score::per_head_width(None),
        None,
        AttnGraph::Flash,
    )
}

/// THE contiguous single-query GQA kernel: every arm the decode path
/// dispatches -- plain, softcapped, windowed, with sinks -- and the
/// contiguous twin of [`causal_gqa_attention_paged_sinks`].
///
/// One body rather than three, because the three it replaced were one
/// loop varied by a window bound and a sink term, and the V head width
/// would have been a fourth decoration to add to each of them. `q` is
/// `[n_heads, head_dim]`; `k_cache` is `[seq_len, n_kv_heads,
/// head_dim]`; `v_cache` is `[seq_len, n_kv_heads, v_head_dim]`; the
/// result is `[n_heads, v_head_dim]`. `v_head_dim == head_dim` for every
/// architecture but MiMo-V2 (`frink_models::kv_head_dims`), whose
/// `head_dim: 192, v_head_dim: 128` is why the two are two arguments:
/// the score is a dot over the K width and the accumulate is an axpy
/// over the V width, and nothing in between cares that they agree.
///
/// `graph` is [`FlashAttn::graph`]'s answer for the run and the batch the
/// query is part of.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_row<'a>(
    q: &[f32],
    k_cache: impl Into<KvRows<'a>>,
    v_cache: impl Into<KvRows<'a>>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    v_head_dim: usize,
    seq_len: usize,
    window: Option<usize>,
    sinks: Option<&[f32]>,
    score: Score,
    alibi: Option<&[f32]>,
    graph: AttnGraph,
) -> Vec<f32> {
    let (k_cache, v_cache) = (k_cache.into(), v_cache.into());
    assert_eq!(q.len(), n_heads * head_dim);
    assert_eq!(k_cache.len(), seq_len * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), seq_len * n_kv_heads * v_head_dim);
    if let Some(sinks) = sinks {
        assert_eq!(
            sinks.len(),
            n_heads,
            "attention sinks are per query head (llama.cpp `attn_sinks` is {{n_head}})"
        );
    }
    if let Some(slopes) = alibi {
        assert_eq!(slopes.len(), n_heads, "ALiBi slopes are per query head");
    }

    let group_size = n_heads / n_kv_heads.max(1);
    let scale = score.kq_scale(head_dim);
    let mut out = vec![0f32; n_heads * v_head_dim];
    // The query is the last cached position; a windowed layer sees only
    // the most recent `window` positions including its own.
    let start = match window {
        Some(w) => {
            assert!(w > 0, "window must be positive");
            seq_len.saturating_sub(w)
        }
        None => 0,
    };

    // ALiBi: the query is the last cached position, key `t` is
    // `(seq_len - 1) - t` behind it, and the bias is `-slope * distance`.
    let q_pos = seq_len as f32 - 1.0;
    // Over HEADS, because they share nothing: each reads its own slice
    // of `q` and its own KV group and writes its own slice of `out`.
    //
    // This loop was serial, and on a hybrid model it is the whole of
    // what a decode token still does on the host -- 6.8 ms of a 94 ms
    // Bonsai token across sixteen attention layers of twenty-four heads
    // each, while six cores sat idle
    // (`1ebda4fc:docs/plans/gdn-resident-state.md`).
    //
    // `min_len` is 1 because a head is already a real unit of work
    // (`seq_len` keys against `head_dim`), and the scheduler's own
    // published-work rule decides whether to fork at all: a short
    // prompt's tiny region stays on one core through
    // `crate::par::backend`, which is exactly the case a hard-coded
    // threshold here would have had to guess at.
    //
    // Heads that share a KV head now go to one task in runs
    // (`attend_in_head_runs`), so each f16 row is widened once per run
    // rather than once per head.
    let rows = ContiguousRows {
        k: k_cache,
        v: v_cache,
        n_kv_heads,
        head_dim,
        v_head_dim,
        v_stride: v_head_dim,
    };
    let head = HeadTerms {
        q,
        head_dim,
        scale,
        attn_softcap: score.softcap,
        sinks,
        alibi,
        q_pos,
        bias: None,
    };
    let group_size = group_size.max(1);
    let per_task = heads_per_task(group_size, n_kv_heads, crate::par::num_threads());
    attend_in_head_runs(
        &rows,
        &head,
        &mut out,
        group_size,
        v_head_dim,
        start..seq_len,
        per_task,
        Spread::Workers,
        graph,
    );
    out
}

/// [`causal_gqa_attention_row`] with an additive bias per query head and
/// key: llama.cpp's indexed attention bias (`build_attn` with `bias` and
/// `bias_idxs`, `llama-graph.cpp:3259,3288-3299`), already gathered into
/// a dense `[n_heads, seq_len]` table by the caller.
///
/// ggml adds the bias to the mask cell and the cell to the scaled score
/// (`s*scale + mv` in the one-chunk flash kernel, `soft_max_ext` off
/// it), so the bias is NOT multiplied by the score scale. A key outside
/// `window` is skipped whatever its bias says, and so is one whose bias
/// is `-inf`. Inkling 2's relative attention and the indexer masks of NemoChonk,
/// Qwen4 and GLM-5.3-Flash are the callers
/// (`frink_models::models::{inkling2, nemochonk, qwen4exp, glm5_next}`).
///
/// `graph` picks the arithmetic, as `cparams.flash_attn` does upstream.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_biased<'a>(
    q: &[f32],
    k_cache: impl Into<KvRows<'a>>,
    v_cache: impl Into<KvRows<'a>>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    window: Option<usize>,
    score: Score,
    bias: &[f32],
    sinks: Option<&[f32]>,
    graph: AttnGraph,
) -> Vec<f32> {
    let (k_cache, v_cache) = (k_cache.into(), v_cache.into());
    assert_eq!(q.len(), n_heads * head_dim);
    assert_eq!(k_cache.len(), seq_len * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), seq_len * n_kv_heads * head_dim);
    assert_eq!(
        bias.len(),
        n_heads * seq_len,
        "the bias is [n_heads, seq_len]"
    );
    if let Some(sinks) = sinks {
        assert_eq!(sinks.len(), n_heads, "attention sinks are per query head");
    }
    let start = match window {
        Some(w) => {
            assert!(w > 0, "window must be positive");
            seq_len.saturating_sub(w)
        }
        None => 0,
    };
    let rows = ContiguousRows {
        k: k_cache,
        v: v_cache,
        n_kv_heads,
        head_dim,
        v_head_dim: head_dim,
        v_stride: head_dim,
    };
    attend_biased(q, &rows, n_heads, start..seq_len, score, bias, sinks, graph)
}

/// One query's heads over `rows`, `bias` `[n_heads, keys.end]`: the body of
/// [`causal_gqa_attention_biased`] and [`causal_latent_attention`].
#[allow(clippy::too_many_arguments)]
fn attend_biased(
    q: &[f32],
    rows: &ContiguousRows<'_>,
    n_heads: usize,
    keys: std::ops::Range<usize>,
    score: Score,
    bias: &[f32],
    sinks: Option<&[f32]>,
    graph: AttnGraph,
) -> Vec<f32> {
    let seq_len = keys.end;
    let group_size = (n_heads / rows.n_kv_heads.max(1)).max(1);
    let mut out = vec![0f32; n_heads * rows.v_head_dim];
    let head = HeadTerms {
        q,
        head_dim: rows.head_dim,
        scale: score.kq_scale(rows.head_dim),
        attn_softcap: score.softcap,
        sinks,
        alibi: None,
        q_pos: seq_len as f32 - 1.0,
        bias: Some((bias, seq_len)),
    };
    let per_task = heads_per_task(group_size, rows.n_kv_heads, crate::par::num_threads());
    attend_in_head_runs(
        rows,
        &head,
        &mut out,
        group_size,
        rows.v_head_dim,
        keys,
        per_task,
        Spread::Workers,
        graph,
    );
    out
}

/// Prefill (multi-query) causal GQA: `q`/`k_cache`/`v_cache` are all length
/// `seq_len` in the time dimension. Query at position `t` attends only to
/// keys/values `0..=t` (same math as looping [`causal_gqa_attention`] per
/// token). Layout: q/out `[seq_len, n_heads, head_dim]`; k/v
/// `[seq_len, n_kv_heads, head_dim]`. Metal prefill kernels must match.
pub fn causal_gqa_attention_prefill(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Vec<f32> {
    assert_eq!(q.len(), seq_len * n_heads * head_dim);
    assert_eq!(k_cache.len(), seq_len * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), seq_len * n_kv_heads * head_dim);

    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let mut out = vec![0f32; seq_len * q_stride];
    for t in 0..seq_len {
        let q_t = &q[t * q_stride..(t + 1) * q_stride];
        let k_prefix = &k_cache[..(t + 1) * kv_stride];
        let v_prefix = &v_cache[..(t + 1) * kv_stride];
        let attn = causal_gqa_attention(
            q_t,
            k_prefix,
            v_prefix,
            n_heads,
            n_kv_heads,
            head_dim,
            t + 1,
        );
        out[t * q_stride..(t + 1) * q_stride].copy_from_slice(&attn);
    }
    out
}

/// Prefill attention parallelized over `(query, head)` slots. Same math as
/// calling [`causal_gqa_attention_softcap`] per query; used by the decoder
/// CPU pp path so Rayon owns the full `[n_q × n_heads]` grid instead of
/// only the query axis (better for large-head models like Phi-4).
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_prefill_shared_kv(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_q: usize,
    kv_prefix: usize,
    attn_softcap: Option<f32>,
) -> Vec<f32> {
    causal_gqa_attention_prefill_shared_kv_windowed(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        n_q,
        kv_prefix,
        attn_softcap,
        None,
    )
}

/// [`causal_gqa_attention_prefill_shared_kv`] with an optional sliding
/// window, so SWA models (Gemma-2/3, Mistral, Qwen2-MoE) get the same
/// blocked kernel instead of the per-query
/// [`causal_gqa_attention_windowed_softcap`] fallback.
///
/// `window = Some(w)` restricts the query at absolute position `p`
/// (`p = kv_prefix + b`) to keys `p + 1 - w ..= p`, matching
/// [`causal_gqa_attention_windowed_softcap`]'s
/// `window_start = seq_len.saturating_sub(window)` exactly — the
/// per-query function is called with `seq_len = p + 1`. `None` is
/// full causal.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_prefill_shared_kv_windowed(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_q: usize,
    kv_prefix: usize,
    attn_softcap: Option<f32>,
    window: Option<usize>,
) -> Vec<f32> {
    causal_gqa_attention_prefill_shared_kv_split(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        head_dim,
        n_q,
        kv_prefix,
        Score::per_head_width(attn_softcap),
        window,
        None,
    )
}

/// THE batched prefill kernel; [`causal_gqa_attention_prefill_shared_kv_windowed`]
/// is this with one head width. `v_cache` is `[kv_len, n_kv_heads,
/// v_head_dim]` and the result `[n_q, n_heads, v_head_dim]`; the
/// score tile is over the K width and the PV tile over the V width
/// (`frink_models::kv_head_dims`).
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_prefill_shared_kv_split(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    v_head_dim: usize,
    n_q: usize,
    kv_prefix: usize,
    score: Score,
    window: Option<usize>,
    alibi: Option<&[f32]>,
) -> Vec<f32> {
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let v_stride = n_kv_heads * v_head_dim;
    let out_stride = n_heads * v_head_dim;
    assert_eq!(q.len(), n_q * q_stride);
    if let Some(slopes) = alibi {
        assert_eq!(slopes.len(), n_heads, "ALiBi slopes are per query head");
    }
    let kv_len = kv_prefix + n_q;
    assert!(k_cache.len() >= kv_len * kv_stride);
    assert!(v_cache.len() >= kv_len * v_stride);

    let group_size = n_heads / n_kv_heads.max(1);
    let scale = score.kq_scale(head_dim);
    let mut out = vec![0f32; n_q * out_stride];

    // Blocked three-pass attention in llama.cpp's CPU shape: `KQ` as one
    // real `ggml_mul_mat`, one vectorized softmax over each score row,
    // then `KQV` as a second `ggml_mul_mat`. Tasks own a block of
    // queries for one head, so the K/V rows they stream stay hot across
    // the block; the raw pointer only bridges Send/Sync -- tasks write
    // disjoint `(query, head)` slices.
    struct OutPtr(*mut f32);
    // SAFETY: only carries the pointer into the tasks below, which write
    // disjoint slices of `out` and are done before it is returned.
    unsafe impl Send for OutPtr {}
    // SAFETY: as `Send`.
    unsafe impl Sync for OutPtr {}
    impl OutPtr {
        /// Safety: no two concurrent callers may overlap `[off, off+len)`.
        #[inline]
        unsafe fn write(&self, off: usize, src: &[f32]) {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.0.add(off), src.len());
        }
    }

    /// Per-worker scratch, reused across every task a Rayon worker
    /// runs: a packed Q tile, the `[Q_BLOCK, span]` score tile and the
    /// `[Q_BLOCK, head_dim]` output accumulator. Allocating these per
    /// task cost a malloc/free pair and a memset per `(query-block,
    /// head)`, of which a `pp512` layer has `n_q/8 * n_heads`.
    #[derive(Default)]
    struct Scratch {
        q_tile: Vec<f32>,
        scores: Vec<f32>,
        acc: Vec<f32>,
    }

    note_host();
    const Q_BLOCK: usize = 8;
    let n_blocks = n_q.div_ceil(Q_BLOCK);
    let out_w = OutPtr(out.as_mut_ptr());
    let softcap = score.softcap.filter(|&c| c > 0.0);

    crate::par::indices_init(n_blocks * n_heads, 1, Scratch::default, |scratch, task| {
        let Scratch {
            q_tile,
            scores,
            acc,
        } = scratch;
        let blk = task / n_heads;
        let h = task % n_heads;
        let kv_h = h / group_size.max(1);
        let b_start = blk * Q_BLOCK;
        let b_end = (b_start + Q_BLOCK).min(n_q);
        let n_b = b_end - b_start;

        // The block's visible KV span. `t_hi` is the widest causal
        // length in the block; `t_lo` is the earliest position its
        // first query can still see under the window.
        let t_hi = kv_prefix + b_end;
        let t_lo = match window {
            Some(w) => (kv_prefix + b_start + 1).saturating_sub(w),
            None => 0,
        };
        let span = t_hi - t_lo;
        let kv_off = t_lo * kv_stride + kv_h * head_dim;
        let v_off = t_lo * v_stride + kv_h * v_head_dim;

        // Pack the block's Q rows for this head contiguously. The
        // GEMM then reads them with `lda = head_dim` instead of
        // `n_heads * head_dim`, which for a 32-head model is the
        // difference between one tile living in L1 and touching 32
        // cache lines per step.
        q_tile.clear();
        for b in b_start..b_end {
            q_tile.extend_from_slice(&q[b * q_stride + h * head_dim..][..head_dim]);
        }

        // Pass 1: `scores[n_b, span] = scale * Q_tile * Kᵀ` as a
        // register-tiled GEMM, computed over the **full** rectangle
        // with no mask. Pass 2 zeroes every entry outside a query's
        // visible range before pass 3 reads it, so the masked-out
        // corners are dead values, never wrong ones: at most
        // `Q_BLOCK-1` extra columns per row (0.7% of a 512-wide
        // span) bought in exchange for a dense inner loop.
        scores.resize(n_b * span, 0.0);
        let k = KvTile::new(k_cache, kv_off, kv_stride, span, head_dim);
        qk_tile(q_tile, n_b, k, scale, scores);

        // Pass 2: softcap, then max-subtract softmax, over exactly
        // each query's visible range -- and an explicit zero
        // everywhere else, which is what turns pass 3 into a dense
        // GEMM (llama.cpp reaches the same state by adding a `-INF`
        // mask row before `ggml_soft_max_ext`).
        let mut norms = [0f32; Q_BLOCK];
        for b in b_start..b_end {
            let causal_len = kv_prefix + b + 1;
            // Same visible range as `causal_gqa_attention_windowed_softcap`
            // called with `seq_len = causal_len`.
            let t_start = match window {
                Some(w) => causal_len.saturating_sub(w),
                None => 0,
            };
            let row = &mut scores[(b - b_start) * span..][..span];
            let lo = t_start - t_lo;
            let hi = causal_len - t_lo;
            row[..lo].fill(0.0);
            row[hi..].fill(0.0);
            let live = &mut row[lo..hi];
            if let Some(sc) = softcap {
                for s in live.iter_mut() {
                    *s = sc * (*s / sc).tanh();
                }
            }
            // ALiBi (`crate::alibi`): `slope_h * (p_key - p_query)` on
            // every visible key, after the softcap, as
            // `ggml_soft_max_ext` adds `slope * mask`. Key `j` of the
            // live range is position `t_start + j`; the query is
            // `causal_len - 1`.
            if let Some(slopes) = alibi {
                let slope = slopes[h];
                let q_pos = (causal_len - 1) as f32;
                for (j, s) in live.iter_mut().enumerate() {
                    *s += slope * ((t_start + j) as f32 - q_pos);
                }
            }
            norms[b - b_start] = softmax_row_exp_sum(live);
        }

        // Pass 3: `acc[n_b, head_dim] += P * V`, the second GEMM.
        // Zero probabilities contribute `fma(v, 0, acc) == acc`
        // exactly, so dropping the mask here is bit-identical to
        // skipping those positions.
        acc.resize(n_b * v_head_dim, 0.0);
        acc.fill(0.0);
        let v = KvTile::new(v_cache, v_off, v_stride, span, v_head_dim);
        pv_tile(scores, n_b, v, acc);

        for b in b_start..b_end {
            let out_h = &mut acc[(b - b_start) * v_head_dim..][..v_head_dim];
            let l = norms[b - b_start];
            if l > 0.0 {
                scale_inplace(out_h, 1.0 / l);
            }
            // SAFETY: block and head are this task's alone, and `b < n_q`, `h < n_heads`.
            unsafe {
                out_w.write(b * out_stride + h * v_head_dim, out_h);
            }
        }
    });

    out
}

#[cfg(test)]
mod tests;
