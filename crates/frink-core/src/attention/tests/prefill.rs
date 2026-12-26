use super::super::vec_ops::{axpy, dot_f32};
use super::*;

#[test]
fn prefill_shared_kv_matches_per_query_reference() {
    // Shapes chosen to cross the query-block boundary (n_q > 2 blocks,
    // with a partial last block), with a nonzero decoded prefix and
    // grouped KV heads; softcap both off and on. The blocked
    // three-pass softmax must agree with the per-query online
    // accumulator within float noise.
    let n_heads = 6;
    let n_kv_heads = 2;
    let head_dim = 16;
    let n_q = 19;
    let kv_prefix = 5;
    let kv_len = kv_prefix + n_q;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;

    let q: Vec<f32> = (0..n_q * q_stride)
        .map(|i| ((i as f32) * 0.013 - 0.7).sin() * 1.3)
        .collect();
    let k_cache: Vec<f32> = at_f16(
        (0..kv_len * kv_stride)
            .map(|i| ((i as f32) * 0.017 - 0.3).cos() * 1.1)
            .collect(),
    );
    let v_cache: Vec<f32> = at_f16(
        (0..kv_len * kv_stride)
            .map(|i| ((i as f32) * 0.011 + 0.2).sin() * 0.9)
            .collect(),
    );

    for softcap in [None, Some(30.0)] {
        let got = super::causal_gqa_attention_prefill_shared_kv(
            &q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim, n_q, kv_prefix, softcap,
        );
        assert_eq!(got.len(), n_q * q_stride);
        for b in 0..n_q {
            let causal_len = kv_prefix + b + 1;
            let want = super::causal_gqa_attention_softcap(
                &q[b * q_stride..(b + 1) * q_stride],
                &k_cache[..causal_len * kv_stride],
                &v_cache[..causal_len * kv_stride],
                n_heads,
                n_kv_heads,
                head_dim,
                causal_len,
                softcap,
            );
            for (i, (g, w)) in got[b * q_stride..(b + 1) * q_stride]
                .iter()
                .zip(want.iter())
                .enumerate()
            {
                assert!(
                    (g - w).abs() < 1e-5,
                    "softcap {softcap:?} query {b} slot {i}: blocked {g} vs online {w}"
                );
            }
        }
    }
}

#[test]
fn windowed_prefill_shared_kv_matches_the_per_query_windowed_reference() {
    // Same shapes as `prefill_shared_kv_matches_per_query_reference`,
    // now against `causal_gqa_attention_windowed_softcap` — the
    // per-query path the decoder's SWA arm used to call. Windows are
    // chosen to sit below, across and above the causal prefix so the
    // `saturating_sub` boundary is exercised on both sides; the last
    // one degenerates to full causal and must match the unwindowed
    // kernel too.
    let n_heads = 6;
    let n_kv_heads = 2;
    let head_dim = 16;
    let n_q = 19;
    let kv_prefix = 5;
    let kv_len = kv_prefix + n_q;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;

    let q: Vec<f32> = (0..n_q * q_stride)
        .map(|i| ((i as f32) * 0.013 - 0.7).sin() * 1.3)
        .collect();
    let k_cache: Vec<f32> = at_f16(
        (0..kv_len * kv_stride)
            .map(|i| ((i as f32) * 0.017 - 0.3).cos() * 1.1)
            .collect(),
    );
    let v_cache: Vec<f32> = at_f16(
        (0..kv_len * kv_stride)
            .map(|i| ((i as f32) * 0.011 + 0.2).sin() * 0.9)
            .collect(),
    );

    for window in [1usize, 3, 7, kv_prefix, kv_len, kv_len + 8] {
        for softcap in [None, Some(30.0)] {
            let got = super::causal_gqa_attention_prefill_shared_kv_windowed(
                &q,
                &k_cache,
                &v_cache,
                n_heads,
                n_kv_heads,
                head_dim,
                n_q,
                kv_prefix,
                softcap,
                Some(window),
            );
            assert_eq!(got.len(), n_q * q_stride);
            for b in 0..n_q {
                let causal_len = kv_prefix + b + 1;
                let want = super::causal_gqa_attention_windowed_softcap(
                    &q[b * q_stride..(b + 1) * q_stride],
                    &k_cache[..causal_len * kv_stride],
                    &v_cache[..causal_len * kv_stride],
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    causal_len,
                    window,
                    softcap,
                );
                for (i, (g, w)) in got[b * q_stride..(b + 1) * q_stride]
                    .iter()
                    .zip(want.iter())
                    .enumerate()
                {
                    assert!(
                        (g - w).abs() < 1e-5,
                        "window {window} softcap {softcap:?} query {b} slot {i}: \
                         blocked {g} vs per-query {w}"
                    );
                }
            }
        }
    }

    // `window >= kv_len` is full causal: identical to `None`.
    let windowed = super::causal_gqa_attention_prefill_shared_kv_windowed(
        &q,
        &k_cache,
        &v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        n_q,
        kv_prefix,
        None,
        Some(kv_len + 8),
    );
    let full = super::causal_gqa_attention_prefill_shared_kv(
        &q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim, n_q, kv_prefix, None,
    );
    assert_eq!(windowed, full);
}

/// The query-outer form the blocked kernel had before the K/V rows
/// were hoisted to the outer loop: one query at a time, streaming
/// the whole visible K slab and then the whole visible V slab.
/// Built from the same `dot_f32` / `softmax_row_exp_sum` / `axpy` /
/// `scale_inplace` primitives, so the kernel must match it **bit for
/// bit**, not within a tolerance: reordering which rows are loaded
/// when must not reorder any arithmetic. What those primitives
/// compute is checked separately, `dot_f32` against a scalar sum and
/// `softmax_row_exp_sum` against libm's own `expf` in
/// `vectorised_softmax_row_matches_the_scalar_libm_form`.
#[allow(clippy::too_many_arguments)]
fn prefill_query_outer_reference(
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
    let q_stride = n_heads * head_dim;
    let group_size = n_heads / n_kv_heads.max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let softcap = attn_softcap.filter(|&c| c > 0.0);
    let mut out = vec![0f32; n_q * q_stride];
    let mut acc = vec![0f32; head_dim];
    for h in 0..n_heads {
        let kv_h = h / group_size.max(1);
        for b in 0..n_q {
            let causal_len = kv_prefix + b + 1;
            let t_start = match window {
                Some(w) => causal_len.saturating_sub(w),
                None => 0,
            };
            let q_h = &q[b * q_stride + h * head_dim..][..head_dim];
            let mut scores = vec![0f32; causal_len - t_start];
            for (i, s) in scores.iter_mut().enumerate() {
                let base = ((t_start + i) * n_kv_heads + kv_h) * head_dim;
                let mut v = dot_f32(q_h, &k_cache[base..base + head_dim]) * scale;
                if let Some(sc) = softcap {
                    v = sc * (v / sc).tanh();
                }
                *s = v;
            }
            let l = super::softmax_row_exp_sum(&mut scores);
            acc.fill(0.0);
            for (i, &p) in scores.iter().enumerate() {
                let base = ((t_start + i) * n_kv_heads + kv_h) * head_dim;
                axpy(&mut acc, &v_cache[base..base + head_dim], p);
            }
            if l > 0.0 {
                super::scale_inplace(&mut acc, 1.0 / l);
            }
            out[b * q_stride + h * head_dim..][..head_dim].copy_from_slice(&acc);
        }
    }
    out
}

#[test]
fn position_outer_prefill_is_bit_identical_to_the_query_outer_form() {
    // Shapes cross the query-block boundary with a partial last
    // block, a nonzero decoded prefix and grouped KV heads. Windows
    // are chosen so the visible span is narrower than, equal to and
    // wider than the block, plus the unwindowed case.
    let n_heads = 6;
    let n_kv_heads = 2;
    let head_dim = 16;
    let n_q = 19;
    let kv_prefix = 5;
    let kv_len = kv_prefix + n_q;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;

    let q: Vec<f32> = (0..n_q * q_stride)
        .map(|i| ((i as f32) * 0.013 - 0.7).sin() * 1.3)
        .collect();
    let k_cache: Vec<f32> = (0..kv_len * kv_stride)
        .map(|i| ((i as f32) * 0.017 - 0.3).cos() * 1.1)
        .collect();
    let v_cache: Vec<f32> = (0..kv_len * kv_stride)
        .map(|i| ((i as f32) * 0.011 + 0.2).sin() * 0.9)
        .collect();

    for window in [None, Some(1), Some(3), Some(8), Some(9), Some(kv_len + 4)] {
        for softcap in [None, Some(30.0)] {
            let got = super::causal_gqa_attention_prefill_shared_kv_windowed(
                &q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim, n_q, kv_prefix, softcap,
                window,
            );
            let want = prefill_query_outer_reference(
                &q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim, n_q, kv_prefix, softcap,
                window,
            );
            assert_eq!(got, want, "window {window:?} softcap {softcap:?}");
        }
    }
}

#[test]
fn tiled_prefill_gemm_is_bit_identical_across_awkward_shapes() {
    // `qk_tile` works a 4-query × 4-key register tile and `pv_tile`
    // an 8-query × 8-dim one, each with a row-at-a-time edge path
    // for what the tile does not cover. Every one of those edges,
    // and every `head_dim` width a real checkpoint uses, has to land
    // on the *same* arithmetic as the row-at-a-time form — so this
    // asserts bit equality against `prefill_query_outer_reference`,
    // not a tolerance.
    //
    // Swept: head_dim 64 (Llama/SmolLM2/Qwen3), 80 (Phi-4-mini), 128
    // (Qwen2.5/Mistral), 256 (Gemma-3); head counts that are not a
    // multiple of the tile; `n_q` below, on and off both tile
    // boundaries; GQA and MQA grouping; windows narrower than the
    // prompt (so the visible span is narrower than a query block);
    // and softcap on and off.
    let shapes = [
        (4usize, 4usize, 64usize),
        (6, 2, 64),
        (5, 1, 80),
        (3, 3, 128),
        (2, 1, 256),
    ];
    let batches = [(19usize, 5usize), (8, 0), (3, 7), (16, 1), (7, 0)];
    for &(n_heads, n_kv_heads, head_dim) in &shapes {
        let q_stride = n_heads * head_dim;
        let kv_stride = n_kv_heads * head_dim;
        for &(n_q, kv_prefix) in &batches {
            let kv_len = kv_prefix + n_q;
            let q: Vec<f32> = (0..n_q * q_stride)
                .map(|i| ((i as f32) * 0.013 - 0.7).sin() * 1.3)
                .collect();
            let k_cache: Vec<f32> = (0..kv_len * kv_stride)
                .map(|i| ((i as f32) * 0.017 - 0.3).cos() * 1.1)
                .collect();
            let v_cache: Vec<f32> = (0..kv_len * kv_stride)
                .map(|i| ((i as f32) * 0.011 + 0.2).sin() * 0.9)
                .collect();
            for window in [None, Some(2), Some(5), Some(9), Some(kv_len + 3)] {
                for softcap in [None, Some(30.0)] {
                    let got = super::causal_gqa_attention_prefill_shared_kv_windowed(
                        &q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim, n_q, kv_prefix,
                        softcap, window,
                    );
                    let want = prefill_query_outer_reference(
                        &q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim, n_q, kv_prefix,
                        softcap, window,
                    );
                    assert_eq!(
                        got, want,
                        "heads {n_heads}/{n_kv_heads} head_dim {head_dim} n_q {n_q} \
                         kv_prefix {kv_prefix} window {window:?} softcap {softcap:?}"
                    );
                }
            }
        }
    }
}
