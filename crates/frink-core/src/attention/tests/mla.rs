use super::*;

/// A sink takes probability mass away from the real keys without
/// contributing to the output, so the result shrinks toward zero
/// rather than being redistributed. Without a sink the softmax must
/// spend a full unit of weight on the keys it has, however poorly
/// they match; with one, a head can decline.
#[test]
fn an_mla_sink_removes_weight_from_the_real_keys_instead_of_moving_it() {
    let (n_heads, qk, vd, seq) = (2, 2, 2, 2);
    let q = vec![1.0, 0.0, 0.0, 1.0];
    let k = vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
    let v = vec![4.0, 8.0, 1.0, 2.0, 4.0, 8.0, 1.0, 2.0];

    let plain = super::causal_mla_attention(&q, &k, &v, n_heads, qk, vd, seq);
    let none = super::causal_mla_attention_sinks(&q, &k, &v, n_heads, qk, vd, seq, None);
    assert_eq!(plain, none, "no sink must be exactly the old path");

    // A sink far above every score takes nearly all the mass.
    let big =
        super::causal_mla_attention_sinks(&q, &k, &v, n_heads, qk, vd, seq, Some(&[40.0, 40.0]));
    for (b, p) in big.iter().zip(plain.iter()) {
        assert!(b.abs() < 1e-6, "a dominant sink leaves ~0, got {b} vs {p}");
    }

    // A sink far below every score changes almost nothing.
    let tiny =
        super::causal_mla_attention_sinks(&q, &k, &v, n_heads, qk, vd, seq, Some(&[-40.0, -40.0]));
    for (s, p) in tiny.iter().zip(plain.iter()) {
        assert!((s - p).abs() < 1e-5, "negligible sink: {s} vs {p}");
    }
}

/// The sink is per HEAD, so one head may decline while another
/// attends normally. A single shared sink would be a different
/// mechanism, and one that cannot express this.
#[test]
fn each_head_gets_its_own_mla_sink() {
    let (n_heads, qk, vd, seq) = (2, 1, 1, 1);
    let q = vec![1.0, 1.0];
    let k = vec![1.0, 1.0];
    let v = vec![5.0, 5.0];

    let out =
        super::causal_mla_attention_sinks(&q, &k, &v, n_heads, qk, vd, seq, Some(&[40.0, -40.0]));
    assert!(out[0].abs() < 1e-6, "head 0 declined: {}", out[0]);
    assert!(
        (out[1] - 5.0).abs() < 1e-5,
        "head 1 attended normally: {}",
        out[1]
    );
}

/// The sink logit is NOT multiplied by the `1/sqrt(qk_head_dim)`
/// score scale -- it is a learned logit already in score space. If
/// it were scaled, the same checkpoint would sink differently at
/// different head widths, which is what this pins down.
#[test]
fn the_mla_sink_logit_is_not_scaled_by_the_head_width() {
    // One key whose score is exactly 0 before and after scaling, so
    // the only thing the head width can affect is the sink.
    let sink = 0.0f32;
    let mut outs = Vec::new();
    for qk in [1usize, 4, 16] {
        let q = vec![0.0; qk];
        let k = vec![0.0; qk];
        let v = vec![10.0];
        outs.push(super::causal_mla_attention_sinks(&q, &k, &v, 1, qk, 1, 1, Some(&[sink]))[0]);
    }
    // score 0 and sink 0 split the mass evenly, at every width.
    for o in &outs {
        assert!((o - 5.0).abs() < 1e-5, "expected 5.0, got {o}");
    }
}

/// The sparse path takes a sink too, and it matters more there: a
/// query that sees only the indexer's selection would otherwise be
/// forced to spend a full unit of weight on it.
#[test]
fn the_sparse_mla_path_honours_a_sink_over_the_selected_positions() {
    let (n_heads, qk, vd, seq) = (1, 1, 1, 3);
    let q = vec![1.0];
    let k = vec![1.0, 1.0, 1.0];
    let v = vec![2.0, 4.0, 6.0];
    let visible = [0usize, 2];

    let plain = super::causal_mla_attention_sparse(&q, &k, &v, n_heads, qk, vd, seq, &visible);
    let none =
        super::causal_mla_attention_sparse_sinks(&q, &k, &v, n_heads, qk, vd, seq, &visible, None);
    assert_eq!(plain, none);
    assert!((plain[0] - 4.0).abs() < 1e-5, "mean of 2 and 6");

    let sunk = super::causal_mla_attention_sparse_sinks(
        &q,
        &k,
        &v,
        n_heads,
        qk,
        vd,
        seq,
        &visible,
        Some(&[40.0]),
    );
    assert!(sunk[0].abs() < 1e-6, "a dominant sink leaves ~0");
}
#[test]
fn mla_attention_with_single_position_returns_that_value() {
    // Same reasoning as `attention_with_single_position_returns_that_value`,
    // but with distinct qk/v head dims (5 vs 3) to exercise the one real
    // difference from `causal_gqa_attention`.
    let q = vec![1.0, 0.0, 0.0, 0.0, 0.0]; // 1 head, qk_head_dim=5
    let k_cache = vec![0.2, 0.2, 0.2, 0.2, 0.2]; // seq_len=1
    let v_cache = vec![9.0, -3.0, 1.0]; // v_head_dim=3
    let out = causal_mla_attention(&q, &k_cache, &v_cache, 1, 5, 3, 1);
    assert_eq!(out.len(), 3);
    assert!((out[0] - 9.0).abs() < 1e-4);
    assert!((out[1] - (-3.0)).abs() < 1e-4);
    assert!((out[2] - 1.0).abs() < 1e-4);
}

#[test]
fn mla_attention_every_head_gets_its_own_kv_no_grouping() {
    // Unlike GQA, MLA has no shared-kv-head grouping: with 2 heads and
    // 2 cached kv-head-slots, head 0 must only ever see kv slot 0 and
    // head 1 only kv slot 1.
    let qk_head_dim = 2;
    let v_head_dim = 2;
    let q = vec![1.0, 0.0, 1.0, 0.0]; // 2 heads
    let k_cache = vec![1.0, 0.0, 1.0, 0.0]; // seq_len=1, 2 heads
    let v_cache = vec![100.0, 100.0, 200.0, 200.0];
    let out = causal_mla_attention(&q, &k_cache, &v_cache, 2, qk_head_dim, v_head_dim, 1);
    assert_eq!(&out[0..2], &[100.0, 100.0][..]);
    assert_eq!(&out[2..4], &[200.0, 200.0][..]);
}

#[test]
fn lightning_indexer_topk_keeps_all_positions_when_top_k_covers_them() {
    let indexer_q = vec![vec![1.0, 0.0]];
    let indexer_keys = vec![vec![1.0, 0.0], vec![0.5, 0.5], vec![0.1, 0.9]];
    let indexer_weights = vec![1.0];
    let kept = lightning_indexer_topk(&indexer_q, &indexer_keys, &indexer_weights, 10);
    assert_eq!(kept, vec![0, 1, 2]);
}

#[test]
fn lightning_indexer_topk_selects_highest_scoring_positions() {
    // Query aligned with key 0 (dot=1.0), partially with key 2 (dot=0.9),
    // orthogonal to key 1 (dot=0.0, relu'd score 0). Top-2 must be {0, 2}.
    let indexer_q = vec![vec![1.0, 0.0]];
    let indexer_keys = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.9, 0.1]];
    let indexer_weights = vec![1.0];
    let kept = lightning_indexer_topk(&indexer_q, &indexer_keys, &indexer_weights, 2);
    assert_eq!(kept, vec![0, 2]);
}

#[test]
fn lightning_indexer_topk_relu_zeroes_negative_dot_products() {
    // Key 1's dot product with the query is negative; ReLU floors its
    // score at 0, so it must lose to key 0 (positive) even at top_k=1.
    let indexer_q = vec![vec![1.0, 0.0]];
    let indexer_keys = vec![vec![0.3, 0.0], vec![-1.0, 0.0]];
    let indexer_weights = vec![1.0];
    let kept = lightning_indexer_topk(&indexer_q, &indexer_keys, &indexer_weights, 1);
    assert_eq!(kept, vec![0]);
}

#[test]
fn mla_attention_sparse_with_all_positions_visible_matches_full_causal() {
    let qk_head_dim = 3;
    let v_head_dim = 2;
    let seq_len = 4;
    let n_heads = 2;
    let q: Vec<f32> = (0..n_heads * qk_head_dim).map(|i| i as f32 * 0.1).collect();
    let k_cache: Vec<f32> = (0..seq_len * n_heads * qk_head_dim)
        .map(|i| (i as f32 * 0.05).sin())
        .collect();
    let v_cache: Vec<f32> = (0..seq_len * n_heads * v_head_dim)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();

    let full = causal_mla_attention(
        &q,
        &k_cache,
        &v_cache,
        n_heads,
        qk_head_dim,
        v_head_dim,
        seq_len,
    );
    let visible: Vec<usize> = (0..seq_len).collect();
    let sparse = causal_mla_attention_sparse(
        &q,
        &k_cache,
        &v_cache,
        n_heads,
        qk_head_dim,
        v_head_dim,
        seq_len,
        &visible,
    );

    assert_eq!(full.len(), sparse.len());
    for (a, b) in full.iter().zip(sparse.iter()) {
        assert!((a - b).abs() < 1e-6, "full={a} sparse={b}");
    }
}

#[test]
fn mla_attention_sparse_ignores_positions_outside_visible_set() {
    // Only position 0 is visible; a wildly different value at position 1
    // must have zero influence on the output.
    let qk_head_dim = 2;
    let v_head_dim = 1;
    let q = vec![1.0, 0.0];
    let k_cache = vec![1.0, 0.0, 1.0, 0.0]; // seq_len=2, identical keys
    let v_cache = vec![5.0, 999.0]; // position 0 -> 5.0, position 1 -> 999.0
    let out =
        causal_mla_attention_sparse(&q, &k_cache, &v_cache, 1, qk_head_dim, v_head_dim, 2, &[0]);
    assert_eq!(out.len(), 1);
    assert!((out[0] - 5.0).abs() < 1e-6);
}
