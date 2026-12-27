//! Multi-head latent attention and its sparse (DSA) selection.

/// Single-token causal attention for DeepSeek/Kimi-style Multi-head
/// Latent Attention (MLA): every query head has its own key/value (no
/// GQA-style grouping -- verified directly against Kimi K3's real
/// `KimiMLAAttention.forward`, where `kv_b_proj` expands to the full
/// `num_heads` count and the `num_key_value_heads`/`num_key_value_groups`
/// fields computed in `__init__` go unused), but the key/query head
/// dimension (`qk_head_dim` = `qk_nope_head_dim + qk_rope_head_dim`) can
/// differ from the value head dimension (`v_head_dim`) -- unlike
/// `causal_gqa_attention`, which assumes one shared `head_dim` for both.
///
/// `q` is [n_heads, qk_head_dim]; `k_cache` is [seq_len, n_heads,
/// qk_head_dim]; `v_cache` is [seq_len, n_heads, v_head_dim]. Returns
/// [n_heads, v_head_dim].
pub fn causal_mla_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    seq_len: usize,
) -> Vec<f32> {
    mla_attention_inner(
        q,
        k_cache,
        v_cache,
        n_heads,
        qk_head_dim,
        v_head_dim,
        seq_len,
        None,
        None,
        1.0 / (qk_head_dim as f32).sqrt(),
    )
}

/// The one MLA attention body, shared by the dense, sparse and
/// sink-carrying entry points.
///
/// `visible` restricts which key positions participate (`None` is every
/// position through `seq_len`); `sinks` is one learned logit per query
/// head. Sharing the body is deliberate rather than tidy: the four
/// public forms differ only in those two options, and a second copy of
/// the softmax is how one of them quietly stops matching the others.
///
/// A sink joins the softmax denominator with a **zero** value vector,
/// so it takes probability mass away from the real keys without
/// contributing to the output -- the same semantics as
/// [`causal_gqa_attention_sinks`], and for the same reason: it lets a
/// head decline to attend to anything rather than being forced to
/// spread a full unit of weight over keys it does not want. The sink
/// logit is **not** scaled by `1/sqrt(qk_head_dim)`; it is a learned
/// logit already in score space.
///
/// A head whose sink dominates gets an output near zero, which is the
/// intended behaviour and not a bug to guard against -- clamping it
/// would remove the only thing the sink is for.
#[allow(clippy::too_many_arguments)]
pub(super) fn mla_attention_inner(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    seq_len: usize,
    visible: Option<&[usize]>,
    sinks: Option<&[f32]>,
    scale: f32,
) -> Vec<f32> {
    assert_eq!(q.len(), n_heads * qk_head_dim);
    assert_eq!(k_cache.len(), seq_len * n_heads * qk_head_dim);
    assert_eq!(v_cache.len(), seq_len * n_heads * v_head_dim);
    if let Some(visible) = visible {
        assert!(
            visible.iter().all(|&t| t < seq_len),
            "visible positions must be within seq_len"
        );
    }
    if let Some(sinks) = sinks {
        assert_eq!(
            sinks.len(),
            n_heads,
            "one sink logit per query head, or none at all"
        );
    }

    // Indexed rather than materialized: `None` means every position
    // through `seq_len`, and building that list would allocate one
    // `usize` per cached token on every decode step of every layer --
    // paid on the dense path, which is the common one.
    let n_positions = visible.map_or(seq_len, |v| v.len());
    let position_at = |i: usize| visible.map_or(i, |v| v[i]);

    let mut out = vec![0f32; n_heads * v_head_dim];

    for h in 0..n_heads {
        let q_h = &q[h * qk_head_dim..(h + 1) * qk_head_dim];

        let mut scores = vec![0f32; n_positions];
        for (i, score) in scores.iter_mut().enumerate() {
            let t = position_at(i);
            let k_t =
                &k_cache[(t * n_heads + h) * qk_head_dim..(t * n_heads + h + 1) * qk_head_dim];
            let mut dot = 0f32;
            for d in 0..qk_head_dim {
                dot += q_h[d] * k_t[d];
            }
            *score = dot * scale;
        }

        let sink = sinks.map(|s| s[h]);
        let mut max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if let Some(s) = sink {
            max = max.max(s);
        }
        let mut sum = 0f32;
        for s in scores.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        // The sink's mass lands in the denominator only: it has no value
        // vector, which is exactly how it removes weight from the real
        // keys instead of redistributing it among them.
        if let Some(s) = sink {
            sum += (s - max).exp();
        }
        if sum > 0.0 {
            for s in scores.iter_mut() {
                *s /= sum;
            }
        }

        let out_h = &mut out[h * v_head_dim..(h + 1) * v_head_dim];
        for (i, &w) in scores.iter().enumerate() {
            let t = position_at(i);
            let v_t = &v_cache[(t * n_heads + h) * v_head_dim..(t * n_heads + h + 1) * v_head_dim];
            for d in 0..v_head_dim {
                out_h[d] += w * v_t[d];
            }
        }
    }

    out
}

/// [`causal_mla_attention`] with the caller's softmax scale instead of
/// `1/sqrt(qk_head_dim)`: DeepSeek-2 under YaRN folds `mscale^2` into
/// it (`src/models/deepseek2.cpp:446-448`, `frink_models::mla_yarn`).
#[allow(clippy::too_many_arguments)]
pub fn causal_mla_attention_scaled(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    seq_len: usize,
    scale: f32,
) -> Vec<f32> {
    mla_attention_inner(
        q,
        k_cache,
        v_cache,
        n_heads,
        qk_head_dim,
        v_head_dim,
        seq_len,
        None,
        None,
        scale,
    )
}

/// [`causal_mla_attention`] with DeepSeek V4's per-head attention sinks.
///
/// `sinks` is one learned logit per query head. See
/// [`mla_attention_inner`] for what a sink does and why it is not
/// scaled.
#[allow(clippy::too_many_arguments)]
pub fn causal_mla_attention_sinks(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    seq_len: usize,
    sinks: Option<&[f32]>,
) -> Vec<f32> {
    mla_attention_inner(
        q,
        k_cache,
        v_cache,
        n_heads,
        qk_head_dim,
        v_head_dim,
        seq_len,
        None,
        sinks,
        1.0 / (qk_head_dim as f32).sqrt(),
    )
}

/// [`causal_mla_attention_sparse`] with per-head attention sinks.
///
/// The sink matters more here than on the dense path: a sparse query
/// sees only the positions the indexer selected, and without a sink its
/// softmax is forced to spend a full unit of weight on them however
/// poorly they match.
#[allow(clippy::too_many_arguments)]
pub fn causal_mla_attention_sparse_sinks(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    seq_len: usize,
    visible: &[usize],
    sinks: Option<&[f32]>,
) -> Vec<f32> {
    mla_attention_inner(
        q,
        k_cache,
        v_cache,
        n_heads,
        qk_head_dim,
        v_head_dim,
        seq_len,
        Some(visible),
        sinks,
        1.0 / (qk_head_dim as f32).sqrt(),
    )
}

/// The DeepSeek-V3.2 / GLM-5.2 "lightning indexer" (arXiv 2512.02556;
/// real, merged, tested reference implementations in llama.cpp PR
/// #23346 and PR #25407): scores every causally-visible key position
/// against the query using a cheap multi-head dot-product indexer, then
/// keeps only the `top_k` highest-scoring positions.
///
/// `indexer_q` is `[n_index_heads][index_head_dim]` for this query
/// position; `indexer_keys` is `[num_causal_positions][index_head_dim]`
/// (one MQA key per causal position, `0..=query_pos`); `indexer_weights`
/// is `[n_index_heads]`. Returns the kept key positions, ascending.
///
/// The real implementation additionally rotates `indexer_q`/`indexer_k`
/// through a fixed orthogonal Hadamard matrix before the dot product (to
/// spread values evenly for FP8 quantization on real hardware). An
/// orthogonal transform applied identically to both operands leaves
/// their dot product unchanged in exact arithmetic
/// (`(Hq)·(Hk) = q^T H^T H k = q^T k`), so this f32 CPU path omits it —
/// the score computed here is exact, not an approximation of the real
/// one.
pub fn lightning_indexer_topk(
    indexer_q: &[Vec<f32>],
    indexer_keys: &[Vec<f32>],
    indexer_weights: &[f32],
    top_k: usize,
) -> Vec<usize> {
    let n_heads = indexer_q.len();
    assert_eq!(indexer_weights.len(), n_heads);
    let index_head_dim = indexer_q.first().map_or(0, |q| q.len());
    let scale = 1.0 / ((index_head_dim * n_heads) as f32).sqrt();

    let mut scored: Vec<(usize, f32)> = indexer_keys
        .iter()
        .enumerate()
        .map(|(j, k)| {
            let score: f32 = indexer_q
                .iter()
                .zip(indexer_weights.iter())
                .map(|(q, w)| {
                    let dot: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
                    dot.max(0.0) * w * scale
                })
                .sum();
            (j, score)
        })
        .collect();

    let keep = top_k.min(scored.len());
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut kept: Vec<usize> = scored.into_iter().take(keep).map(|(j, _)| j).collect();
    kept.sort_unstable();
    kept
}

/// Same as [`causal_mla_attention`] for a single query position, but
/// attention is restricted to the explicit `visible` key positions
/// (ascending, a subset of `0..seq_len`) rather than the full causal
/// history — the sparse-attention half of GLM-5.2/DeepSeek-V3.2's DSA,
/// applied after [`lightning_indexer_topk`] selects `visible`.
#[allow(clippy::too_many_arguments)]
pub fn causal_mla_attention_sparse(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    seq_len: usize,
    visible: &[usize],
) -> Vec<f32> {
    mla_attention_inner(
        q,
        k_cache,
        v_cache,
        n_heads,
        qk_head_dim,
        v_head_dim,
        seq_len,
        Some(visible),
        None,
        1.0 / (qk_head_dim as f32).sqrt(),
    )
}
