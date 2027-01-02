use super::*;

/// Q8_0 weights for one dense PREFILL layer, owned like
/// [`DenseLayerBytes`] so the `MulMmSgLaunch` views can borrow them.
struct PrefillLayerBytes {
    attn_norm: std::sync::Arc<[f32]>,
    ffn_norm: std::sync::Arc<[f32]>,
    q: Vec<u8>,
    k: Vec<u8>,
    v: Vec<u8>,
    o: Vec<u8>,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

fn q8_0_weight_bytes(rows: usize, cols: usize, seed: f32) -> Vec<u8> {
    let mut out = Vec::new();
    for r in 0..rows {
        let row: Vec<f32> = (0..cols)
            .map(|c| (((r * cols + c) as f32 + seed) * 0.017).sin() * 0.25)
            .collect();
        out.extend(frink_quant::quantize_q8_0(&row));
    }
    out
}

impl PrefillLayerBytes {
    pub(super) fn new(hidden: usize, n_q: usize, n_kv: usize, ffn: usize, seed: f32) -> Self {
        Self {
            attn_norm: (0..hidden)
                .map(|i| 1.0 + (i as f32 * 0.01 + seed).sin() * 0.1)
                .collect(),
            ffn_norm: (0..hidden)
                .map(|i| 1.0 + (i as f32 * 0.02 + seed).cos() * 0.1)
                .collect(),
            q: q8_0_weight_bytes(n_q, hidden, seed + 1.0),
            k: q8_0_weight_bytes(n_kv, hidden, seed + 2.0),
            v: q8_0_weight_bytes(n_kv, hidden, seed + 3.0),
            o: q8_0_weight_bytes(hidden, n_q, seed + 4.0),
            gate: q8_0_weight_bytes(ffn, hidden, seed + 5.0),
            up: q8_0_weight_bytes(ffn, hidden, seed + 6.0),
            down: q8_0_weight_bytes(hidden, ffn, seed + 7.0),
        }
    }
}

fn q8_0_mul_mm_sg(bytes: &[u8], rows: usize, cols: usize) -> MulMmSgLaunch<'_> {
    let (fn_name, block_bytes, block_elems) =
        crate::gpu::mul_mm_sg_meta("Q8_0").expect("Q8_0 mul_mm_sg kernel");
    assert!(cols.is_multiple_of(block_elems));
    MulMmSgLaunch {
        weights: bytes,
        rows,
        row_bytes: (cols / block_elems) * block_bytes,
        fn_name,
        block_bytes,
        block_elems,
        scale: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn prefill_layer_metal<'a>(
    w: &'a PrefillLayerBytes,
    slot: usize,
    rope: Option<LayerRope<'a>>,
    layer_idx: u32,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    ffn: usize,
) -> PrefillDenseLayerMetal<'a> {
    PrefillDenseLayerMetal {
        attn_norm_w: &w.attn_norm,
        ffn_norm_w: &w.ffn_norm,
        q: q8_0_mul_mm_sg(&w.q, n_q, hidden),
        kv: LayerKv::Own {
            k: q8_0_mul_mm_sg(&w.k, n_kv, hidden),
            v: q8_0_mul_mm_sg(&w.v, n_kv, hidden),
            slot,
        },
        o: q8_0_mul_mm_sg(&w.o, hidden, n_q),
        ffn: PrefillFfnMetal::Dense {
            gate: q8_0_mul_mm_sg(&w.gate, ffn, hidden),
            up: q8_0_mul_mm_sg(&w.up, ffn, hidden),
            down: q8_0_mul_mm_sg(&w.down, hidden, ffn),
        },
        post_attn_norm: None,
        post_ffn_norm: None,
        extras: AttnExtras::default(),
        rope,
        layer_idx,
        window: None,
        per_layer: None,
        out_scale: None,
        streams: None,
    }
}

/// The prefill twin of
/// `a_decode_stack_ropes_each_layer_with_its_own_freq_factors`, and
/// it matters as much: prefill is where a long Gemma-3 prompt spends
/// its time, and the wrong divisors get worse the longer the prompt.
///
/// Oracle and non-vacuity check are the same shape as the decode
/// test. The one-layer launch is the oracle because a run of one
/// cannot index the wrong layer's divisors.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_prefill_stack_ropes_each_layer_with_its_own_freq_factors() {
    let (hidden, n_heads, n_kv_heads, head_dim, ffn) = (32usize, 2usize, 2usize, 16usize, 64usize);
    let n_q = n_heads * head_dim;
    let n_kv = n_kv_heads * head_dim;
    let batch = 8usize;
    let rope = MetalRope::new(MetalRopeLayout::Norm);
    let eps = 1e-5f32;
    let full_ff: std::sync::Arc<[f32]> = vec![8.0f32; head_dim / 2].into();
    let swa_ff: std::sync::Arc<[f32]> = vec![1.0f32; head_dim / 2].into();
    let ropes = [
        LayerRope {
            theta: 10_000.0,
            freq_factors: Some(&swa_ff),
            attn_factor: None,
        },
        LayerRope {
            theta: 1_000_000.0,
            freq_factors: Some(&full_ff),
            attn_factor: None,
        },
    ];

    let w: Vec<PrefillLayerBytes> = (0..2)
        .map(|i| PrefillLayerBytes::new(hidden, n_q, n_kv, ffn, i as f32 * 11.0))
        .collect();
    let hidden0: Vec<f32> = (0..batch * hidden)
        .map(|i| (i as f32 * 0.031).sin())
        .collect();

    let mut kv_stack: Vec<MetalKvBuffers> = (0..2)
        .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
        .collect();
    let layers: Vec<PrefillDenseLayerMetal<'_>> = (0..2)
        .map(|i| prefill_layer_metal(&w[i], i, Some(ropes[i]), i as u32, hidden, n_q, n_kv, ffn))
        .collect();
    let h_stack = launch_prefill_dense_stack(
        &hidden0,
        &layers,
        &mut [StackLane {
            kvs: &mut kv_stack,
            rows: batch,
        }],
        n_heads,
        batch,
        rope,
        RopePositions::Run(0),
        eps,
        false,
        None::<f32>.into(),
        None,
        None,
        OutputRows::All,
    )
    .expect("prefill stack");

    let mut h_ref = hidden0.clone();
    for i in 0..2 {
        let mut kv = MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv");
        let layer = prefill_layer_metal(&w[i], 0, Some(ropes[i]), i as u32, hidden, n_q, n_kv, ffn);
        let input = std::mem::take(&mut h_ref);
        h_ref = launch_prefill_dense_layer(
            &input,
            &layer,
            &mut kv,
            n_heads,
            batch,
            rope,
            RopePositions::Run(0),
            eps,
            false,
            None::<f32>.into(),
            OutputRows::All,
        )
        .expect("prefill layer");
    }

    // The bug: layer 0's rope for the whole run.
    let mut kv_one: Vec<MetalKvBuffers> = (0..2)
        .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
        .collect();
    let one_set: Vec<PrefillDenseLayerMetal<'_>> = (0..2)
        .map(|i| prefill_layer_metal(&w[i], i, Some(ropes[0]), i as u32, hidden, n_q, n_kv, ffn))
        .collect();
    let h_one = launch_prefill_dense_stack(
        &hidden0,
        &one_set,
        &mut [StackLane {
            kvs: &mut kv_one,
            rows: batch,
        }],
        n_heads,
        batch,
        rope,
        RopePositions::Run(0),
        eps,
        false,
        None::<f32>.into(),
        None,
        None,
        OutputRows::All,
    )
    .expect("prefill stack, one set");

    assert_eq!(h_stack.len(), h_ref.len());
    for (i, (a, b)) in h_ref.iter().zip(h_stack.iter()).enumerate() {
        let tol = 1e-6 * a.abs().max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "elem {i}: per-layer={a} stack={b} tol={tol}"
        );
    }
    let drift = h_stack
        .iter()
        .zip(h_one.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        drift > 1e-3,
        "one shared rope for both layers answered the same as two: \
         this test proves nothing (max drift {drift})"
    );
}

/// The prefill twin of
/// `a_decode_stack_leaves_a_layer_with_no_rope_unrotated`. The two
/// stacks are two encoders (`encode_prefill_dense_layer` here,
/// `launch_decode_dense_stack` in `decode_dense.rs`), each with its
/// own `if let Some(..) = rope` around the dispatch, so each needs
/// its own proof that `None` means "unrotated" rather than "rotated
/// by whatever the buffer held".
///
/// Same oracle: divisors of `1e30` turn every angle to zero, so a
/// layer roped by the identity must agree with one not roped at
/// all, and a layer roped for real must not.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_prefill_stack_leaves_a_layer_with_no_rope_unrotated() {
    let (hidden, n_heads, n_kv_heads, head_dim, ffn) = (32usize, 2usize, 2usize, 16usize, 64usize);
    let n_q = n_heads * head_dim;
    let n_kv = n_kv_heads * head_dim;
    let batch = 8usize;
    let rope = MetalRope::new(MetalRopeLayout::Norm);
    let eps = 1e-5f32;
    let real = LayerRope {
        theta: 10_000.0,
        freq_factors: None,
        attn_factor: None,
    };
    let identity_ff: std::sync::Arc<[f32]> = vec![1e30f32; head_dim / 2].into();
    let identity = LayerRope {
        theta: 10_000.0,
        freq_factors: Some(&identity_ff),
        attn_factor: None,
    };
    let w: Vec<PrefillLayerBytes> = (0..2)
        .map(|i| PrefillLayerBytes::new(hidden, n_q, n_kv, ffn, i as f32 * 11.0))
        .collect();
    let hidden0: Vec<f32> = (0..batch * hidden)
        .map(|i| (i as f32 * 0.031).sin())
        .collect();

    let run = |ropes: [Option<LayerRope<'_>>; 2]| -> Vec<f32> {
        let mut kvs: Vec<MetalKvBuffers> = (0..2)
            .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
            .collect();
        let layers: Vec<PrefillDenseLayerMetal<'_>> = (0..2)
            .map(|i| prefill_layer_metal(&w[i], i, ropes[i], i as u32, hidden, n_q, n_kv, ffn))
            .collect();
        launch_prefill_dense_stack(
            &hidden0,
            &layers,
            &mut [StackLane {
                kvs: &mut kvs,
                rows: batch,
            }],
            n_heads,
            batch,
            rope,
            RopePositions::Run(0),
            eps,
            false,
            None::<f32>.into(),
            None,
            None,
            OutputRows::All,
        )
        .expect("prefill stack")
    };

    // Layer 0 rotates, layer 1 does not.
    let h_stack = run([Some(real), None]);
    let h_ref = run([Some(real), Some(identity)]);
    // The bug, run deliberately.
    let h_all = run([Some(real), Some(real)]);

    assert_eq!(h_stack.len(), h_ref.len());
    for (i, (a, b)) in h_ref.iter().zip(h_stack.iter()).enumerate() {
        let tol = 1e-5 * a.abs().max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "elem {i}: identity-roped={a} unroped={b} tol={tol}"
        );
    }
    let drift = h_stack
        .iter()
        .zip(h_all.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        drift > 1e-3,
        "rotating the no-rope layer answered the same as leaving it: \
         this test proves nothing (max drift {drift})"
    );
}

/// `wo` reads the attention width and writes the residual's, and
/// the per-layer decode attention block must take a layer where the
/// two differ, as GLM-4.5, ERNIE-4.5-MoE, Bailing and MiniMax-M2
/// all have. It asserted `wo`'s OUTPUT was the attention width and
/// panicked on every one of them (#630).
///
/// The oracle is the host, at position 0: attention over one key is
/// that key's V, so every query head of a group reads its KV head's
/// V and the block's output is `wo` over those V rows. The only
/// rounding is the f16 KV store.
#[test]
#[ignore = "needs a real Metal GPU"]
fn the_decode_attn_block_takes_an_attention_width_unlike_the_hidden() {
    let (hidden, n_heads, n_kv_heads, head_dim) = (48usize, 2usize, 1usize, 16usize);
    let (n_q, n_kv) = (n_heads * head_dim, n_kv_heads * head_dim);
    assert_ne!(n_q, hidden, "the shape under test");
    let w = DenseLayerBytes::new(hidden, n_q, n_kv, 8, 3.0);
    let x: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.21).cos()).collect();
    let mut kv = MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 8).expect("kv");
    let rope = LayerRope {
        theta: 10_000.0,
        freq_factors: None,
        attn_factor: None,
    };
    let got = launch_decode_attn_block(
        &x,
        &f32_matvec(&w.q, n_q, hidden),
        &f32_matvec(&w.k, n_kv, hidden),
        &f32_matvec(&w.v, n_kv, hidden),
        &f32_matvec(&w.o, hidden, n_q),
        &mut kv,
        n_heads,
        MetalRope::new(MetalRopeLayout::Norm),
        rope,
        0,
        &AttnExtras::default(),
        1e-5,
    )
    .expect("decode attn block");

    let f = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    let (wv, wo) = (f(&w.v), f(&w.o));
    let v: Vec<f32> = (0..n_kv)
        .map(|r| (0..hidden).map(|c| wv[r * hidden + c] * x[c]).sum())
        .collect();
    // Both query heads share the one KV head.
    let attn: Vec<f32> = (0..n_q).map(|i| v[i % head_dim]).collect();
    let want: Vec<f32> = (0..hidden)
        .map(|r| (0..n_q).map(|c| wo[r * n_q + c] * attn[c]).sum())
        .collect();
    assert_eq!(got.len(), hidden, "`wo` writes the residual's width");
    for (i, (g, h)) in got.iter().zip(&want).enumerate() {
        let tol = 2e-3 * h.abs().max(1.0);
        assert!((g - h).abs() <= tol, "out[{i}]: metal={g} host={h}");
    }
}

/// [`OutputRows`]: a layer that reads another's K/V runs on the row the
/// caller reads and no other, and so does the FFN of a last layer that has
/// its own. That row is the whole batch's but for the GEMM's rounding, which
/// one row does not take, and the caches are the same bytes whatever is read.
///
/// Sabotage: in `ends_in_the_last_layer`, return `false`; red on the second
/// and the third stack.
#[test]
#[ignore = "needs a real Metal GPU"]
fn the_end_of_a_stack_runs_on_the_output_row_alone() {
    for own_kv in [&[true, false][..], &[true, true], &[true]] {
        the_end_runs_on_the_output_row_alone(own_kv);
    }
}

/// A stack with a layer for each of `own_kv`, which says whether it has K/V
/// of its own or reads the first layer's.
fn the_end_runs_on_the_output_row_alone(own_kv: &[bool]) {
    let (hidden, n_heads, n_kv_heads, head_dim, ffn) = (32usize, 2usize, 2usize, 16usize, 64usize);
    let (n_q, n_kv) = (n_heads * head_dim, n_kv_heads * head_dim);
    let (before, batch) = (3usize, 12usize);
    let w: Vec<PrefillLayerBytes> = (0..own_kv.len())
        .map(|i| PrefillLayerBytes::new(hidden, n_q, n_kv, ffn, i as f32 * 11.0))
        .collect();
    let rope = Some(LayerRope {
        theta: 10_000.0,
        freq_factors: None,
        attn_factor: None,
    });
    let layers: Vec<PrefillDenseLayerMetal<'_>> = (own_kv.iter().zip(&w).enumerate())
        .map(|(i, (own, w))| {
            let layer = prefill_layer_metal(w, i, rope, i as u32, hidden, n_q, n_kv, ffn);
            match own {
                true => layer,
                false => PrefillDenseLayerMetal {
                    kv: LayerKv::Shared { slot: 0 },
                    ..layer
                },
            }
        })
        .collect();
    let rows: Vec<f32> = (0..(before + batch) * hidden)
        .map(|i| (i as f32 * 0.031).sin())
        .collect();
    let run = |outputs: OutputRows| {
        let mut kvs: Vec<MetalKvBuffers> = (own_kv.iter().filter(|own| **own))
            .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
            .collect();
        let mut launch = |rows: &[f32], at: usize, outputs| {
            let n = rows.len() / hidden;
            launch_prefill_dense_stack(
                rows,
                &layers,
                &mut [StackLane {
                    kvs: &mut kvs,
                    rows: n,
                }],
                n_heads,
                n,
                MetalRope::new(MetalRopeLayout::Norm),
                RopePositions::Run(at),
                1e-5,
                false,
                None::<f32>.into(),
                None,
                None,
                outputs,
            )
            .expect("prefill stack")
        };
        let (first, rest) = rows.split_at(before * hidden);
        launch(first, 0, OutputRows::All);
        let out = launch(rest, before, outputs);
        assert!(kvs.iter().all(|kv| kv.seq_len == before + batch));
        let caches: Vec<_> = kvs
            .iter()
            .map(|kv| kv.tokens_host(0, before + batch))
            .collect();
        (out, caches)
    };
    let (all, cache) = run(OutputRows::All);
    let (last, cache_of_last) = run(OutputRows::Last);
    let (none, cache_of_none) = run(OutputRows::None);
    assert_eq!((all.len(), last.len()), (batch * hidden, hidden));
    assert!(none.is_empty());
    assert!(cache == cache_of_last && cache == cache_of_none);

    let whole = &all[(batch - 1) * hidden..];
    let far = |a: &[f32], b: &[f32]| {
        let d = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        d.fold(0.0f32, f32::max)
    };
    let (moved, next) = (far(&last, whole), far(whole, &all[(batch - 2) * hidden..]));
    eprintln!("{own_kv:?}: the last row moves by {moved:e}, the one before it is {next:e} away");
    assert!(
        moved > 0.0,
        "{own_kv:?}: one row still took the batch's kernels"
    );
    assert!(
        moved * 20.0 < next,
        "{moved:e} is not the last row's rounding"
    );
}
