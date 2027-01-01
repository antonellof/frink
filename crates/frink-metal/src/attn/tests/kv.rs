use super::*;

#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_prefill_empty_prefix_matches_per_token_decode() {
    // n_q positions with no prior KV must match running decode GQA
    // at each causal length (same math as forward_batch).
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 8;
    let n_q = 3;
    let q: Vec<f32> = (0..n_q * n_heads * head_dim)
        .map(|i| (i as f32 * 0.09).sin())
        .collect();
    let k: Vec<f32> = (0..n_q * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.04).cos())
        .collect();
    let v: Vec<f32> = (0..n_q * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.06).sin())
        .collect();
    let gpu = launch_gqa_prefill_host(&q, &k, &v, n_heads, n_kv_heads, head_dim, n_q, 0)
        .expect("metal gqa prefill");
    let q_width = n_heads * head_dim;
    for qi in 0..n_q {
        let causal = qi + 1;
        let kv_elems = causal * n_kv_heads * head_dim;
        let decode = launch_gqa_decode_host(
            &q[qi * q_width..(qi + 1) * q_width],
            &k[..kv_elems],
            &v[..kv_elems],
            n_heads,
            n_kv_heads,
            head_dim,
            causal,
        )
        .expect("metal gqa decode");
        for (i, (a, b)) in gpu[qi * q_width..(qi + 1) * q_width]
            .iter()
            .zip(decode.iter())
            .enumerate()
        {
            let tol = 1e-4 * a.abs().max(1.0);
            assert!(
                (a - b).abs() <= tol,
                "qi={qi} elem {i}: prefill={a} decode={b}"
            );
        }
    }
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn prefill_attn_block_matches_cpu_and_updates_kv() {
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 8;
    let n_q = 3;
    let start_pos = 0usize;
    let q: Vec<f32> = (0..n_q * n_heads * head_dim)
        .map(|i| (i as f32 * 0.08).sin())
        .collect();
    let k: Vec<f32> = (0..n_q * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();
    let v: Vec<f32> = (0..n_q * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.04).sin())
        .collect();
    let mut kv = MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 16).expect("alloc metal kv");
    let (attn, k_roped, v_roped) = launch_prefill_attn_block(
        &q,
        &k,
        &v,
        &mut kv,
        n_heads,
        n_q,
        MetalRope::new(MetalRopeLayout::Norm),
        LayerRope {
            theta: 10000.0,
            freq_factors: None,
            attn_factor: None,
        },
        RopePositions::Run(start_pos),
        None,
        None,
        BatchAttention::Causal,
        true,
    )
    .expect("prefill attn");
    assert_eq!(kv.seq_len, n_q);
    assert_eq!(attn.len(), n_q * n_heads * head_dim);
    assert_eq!(k_roped.len(), n_q * n_kv_heads * head_dim);

    // CPU reference: per-token RoPE + causal GQA over growing cache.
    let mut k_cpu = k.clone();
    let v_cpu = v.clone();
    let mut q_cpu = q.clone();
    for t in 0..n_q {
        let pos = start_pos + t;
        for h in 0..n_heads {
            let off = (t * n_heads + h) * head_dim;
            cpu_rope_norm(&mut q_cpu[off..off + head_dim], pos, 10000.0, None);
        }
        for h in 0..n_kv_heads {
            let off = (t * n_kv_heads + h) * head_dim;
            cpu_rope_norm(&mut k_cpu[off..off + head_dim], pos, 10000.0, None);
        }
    }
    for (a, b) in k_cpu.iter().zip(k_roped.iter()) {
        let tol = 1e-4 * a.abs().max(1.0);
        assert!((a - b).abs() <= tol);
    }
    for (a, b) in v_cpu.iter().zip(v_roped.iter()) {
        let tol = 1e-4 * a.abs().max(1.0);
        assert!((a - b).abs() <= tol);
    }
    let cpu_attn = cpu_gqa_prefill(
        &q_cpu, &k_cpu, &v_cpu, n_heads, n_kv_heads, head_dim, n_q, 0,
    );
    for (i, (a, b)) in cpu_attn.iter().zip(attn.iter()).enumerate() {
        let tol = 2e-3 * a.abs().max(1.0);
        assert!((a - b).abs() <= tol, "attn elem {i}: cpu={a} gpu={b}");
    }
    let (k_dl, v_dl) = kv.tokens_host(0, n_q);
    for (i, (a, b)) in k_roped.iter().zip(k_dl.iter()).enumerate() {
        let tol = 2e-3 * a.abs().max(1.0);
        assert!((a - b).abs() <= tol, "k dl elem {i}: host={a} metal={b}");
    }
    for (i, (a, b)) in v_roped.iter().zip(v_dl.iter()).enumerate() {
        let tol = 2e-3 * a.abs().max(1.0);
        assert!((a - b).abs() <= tol, "v dl elem {i}: host={a} metal={b}");
    }
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn q8_0_kv_prefill_matches_f16_path() {
    // elems/token = 2*64 = 128 (Q8_0 block-aligned).
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 64;
    let n_q = 2;
    let q: Vec<f32> = (0..n_q * n_heads * head_dim)
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let k: Vec<f32> = (0..n_q * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();
    let v: Vec<f32> = (0..n_q * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.04).sin())
        .collect();
    let mut kv_f16 =
        MetalKvBuffers::with_capacity_dtype(n_kv_heads, head_dim, 16, MetalKvDtype::F16)
            .expect("f16 kv");
    let mut kv_q8 =
        MetalKvBuffers::with_capacity_dtype(n_kv_heads, head_dim, 16, MetalKvDtype::Q8_0)
            .expect("q8 kv");
    assert_eq!(kv_q8.dtype(), MetalKvDtype::Q8_0);
    let (attn_f16, _, _) = launch_prefill_attn_block(
        &q,
        &k,
        &v,
        &mut kv_f16,
        n_heads,
        n_q,
        MetalRope::new(MetalRopeLayout::Norm),
        LayerRope {
            theta: 10000.0,
            freq_factors: None,
            attn_factor: None,
        },
        RopePositions::Run(0),
        None,
        None,
        BatchAttention::Causal,
        false,
    )
    .expect("f16 prefill");
    let (attn_q8, _, _) = launch_prefill_attn_block(
        &q,
        &k,
        &v,
        &mut kv_q8,
        n_heads,
        n_q,
        MetalRope::new(MetalRopeLayout::Norm),
        LayerRope {
            theta: 10000.0,
            freq_factors: None,
            attn_factor: None,
        },
        RopePositions::Run(0),
        None,
        None,
        BatchAttention::Causal,
        false,
    )
    .expect("q8 prefill");
    assert_eq!(attn_f16.len(), attn_q8.len());
    for (i, (a, b)) in attn_f16.iter().zip(attn_q8.iter()).enumerate() {
        // Q8_0 KV is lossy; keep a loose absolute+relative bound.
        let tol = 5e-2 * a.abs().max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "attn elem {i}: f16={a} q8={b} tol={tol}"
        );
    }
    let (k_dl, _) = kv_q8.tokens_host(0, n_q);
    assert_eq!(k_dl.len(), n_q * n_kv_heads * head_dim);
}

/// A rotated 4-bit store has to answer what an f16 store answers.
///
/// The rotation is invisible by construction: K is stored rotated
/// and Q is rotated to match, so the attention output is the same
/// up to the 4-bit quantization error. A rotation applied to one
/// side and not the other is not a small error, it is a different
/// model, which is what this test is for; it went red on the first
/// run and stayed red until the append and the query agreed about
/// which head's sign pattern to use.
#[test]
#[ignore = "needs a real Metal GPU"]
fn q4_kv_prefill_matches_f16_path() {
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 64;
    let n_q = 2;
    let q: Vec<f32> = (0..n_q * n_heads * head_dim)
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let k: Vec<f32> = (0..n_q * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();
    let v: Vec<f32> = (0..n_q * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.04).sin())
        .collect();
    let mut kv_f16 =
        MetalKvBuffers::with_capacity_dtype(n_kv_heads, head_dim, 16, MetalKvDtype::F16)
            .expect("f16 kv");
    let mut kv_t4 =
        MetalKvBuffers::with_capacity_dtype(n_kv_heads, head_dim, 16, MetalKvDtype::Q4_0)
            .expect("q4 kv");
    assert!(kv_t4.k_rotated, "head_dim 64 should rotate");
    let rope = MetalRope::new(MetalRopeLayout::Norm);
    let layer_rope = LayerRope {
        theta: 10000.0,
        freq_factors: None,
        attn_factor: None,
    };
    let (attn_f16, _, _) = launch_prefill_attn_block(
        &q,
        &k,
        &v,
        &mut kv_f16,
        n_heads,
        n_q,
        rope,
        layer_rope,
        RopePositions::Run(0),
        None,
        None,
        BatchAttention::Causal,
        false,
    )
    .expect("f16 prefill");
    let (attn_t4, _, _) = launch_prefill_attn_block(
        &q,
        &k,
        &v,
        &mut kv_t4,
        n_heads,
        n_q,
        rope,
        layer_rope,
        RopePositions::Run(0),
        None,
        None,
        BatchAttention::Causal,
        false,
    )
    .expect("q4 prefill");
    assert_eq!(attn_f16.len(), attn_t4.len());
    for (i, (a, b)) in attn_f16.iter().zip(attn_t4.iter()).enumerate() {
        let tol = 8e-2 * a.abs().max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "attn elem {i}: f16={a} q4={b} tol={tol}"
        );
    }

    // The host cache is filled from the device one when the dense
    // stack runs ahead of it, and the host attention does not rotate
    // its query, so what comes back here has to be plain K. Without
    // the unrotate in `tokens_host` these rows are the rotated ones,
    // which is a different vector entirely rather than a lossier one.
    //
    // Compared per head in L2, not per element: the quantization
    // error is introduced in the rotated basis and the inverse
    // rotation spreads it over the whole head, so a channel whose
    // own value is small can carry a large share of it. The norm is
    // what an orthogonal transform preserves, so the norm is what
    // has a bound.
    let (k_f16, v_f16) = kv_f16.tokens_host(0, n_q);
    let (k_t4, v_t4) = kv_t4.tokens_host(0, n_q);
    assert_eq!(k_f16.len(), k_t4.len());
    // 0.20 against a measured 0.15 worst head: 4-bit is 4-bit.
    // What this catches is the rotate/unrotate pair disagreeing,
    // which is off by more than 1, not by the quantization step.
    assert_head_l2_close(&k_f16, &k_t4, head_dim, 0.20, "k");
    assert_head_l2_close(&v_f16, &v_t4, head_dim, 0.20, "v");
}

/// Heads that are not whole 4-bit groups wide: a group then spans heads,
/// and the append has to pack it from all of them. It packed one head per
/// threadgroup, so a group read past its head's values into memory nobody
/// wrote, and each head of it overwrote the last.
///
/// V, which neither RoPE nor the rotation touches, against the host's
/// packing.
#[test]
#[ignore = "needs a real Metal GPU"]
fn q4_append_packs_groups_that_span_heads() {
    for (n_kv_heads, head_dim) in [(4, 8), (2, 48), (4, 40)] {
        let n_q = 3;
        let n = n_q * n_kv_heads * head_dim;
        // No ties: the shader and the host may round one apart.
        let rows = |step: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * step).sin()).collect() };
        let (k, v) = (rows(0.37), rows(0.53));
        let mut kv =
            MetalKvBuffers::with_capacity_dtype(n_kv_heads, head_dim, 16, MetalKvDtype::Q4_0)
                .expect("q4 kv");
        assert!(!kv.k_rotated);
        launch_prefill_attn_block(
            &k,
            &k,
            &v,
            &mut kv,
            n_kv_heads,
            n_q,
            MetalRope::new(MetalRopeLayout::Norm),
            LayerRope {
                theta: 10000.0,
                freq_factors: None,
                attn_factor: None,
            },
            RopePositions::Run(0),
            None,
            None,
            BatchAttention::Causal,
            false,
        )
        .expect("q4 prefill");
        let host = frink_quant::unpack_q4_kv_blocks(&frink_quant::pack_q4_kv_blocks(&v))
            .expect("whole groups");
        let (_, got) = kv.tokens_host(0, n_q);
        assert_eq!(got, host, "{n_kv_heads} heads of {head_dim}");
    }
}
