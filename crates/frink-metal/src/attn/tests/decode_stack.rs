use super::*;

/// Relative L2 error per head, the bound a rotated 4-bit store has.
pub(super) fn assert_head_l2_close(a: &[f32], b: &[f32], head_dim: usize, tol: f32, what: &str) {
    assert_eq!(a.len(), b.len());
    for (h, (ha, hb)) in a
        .chunks_exact(head_dim)
        .zip(b.chunks_exact(head_dim))
        .enumerate()
    {
        let num: f32 = ha.iter().zip(hb).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f32 = ha.iter().map(|x| x * x).sum::<f32>().max(1e-12);
        let rel = (num / den).sqrt();
        assert!(rel <= tol, "{what} head {h}: relative L2 {rel} > {tol}");
    }
}

/// The host upload and the host download have to agree about the
/// rotation, because a sequence can cross between the CPU path and
/// the Metal one in both directions: `upload_from_host` after a CPU
/// prefill, `tokens_host` when the dense stack runs ahead. Rotating
/// on one side only is silent, so it gets a round trip of its own.
#[test]
#[ignore = "needs a real Metal GPU"]
fn q4_host_round_trip_is_plain_k() {
    let n_kv_heads = 2;
    let head_dim = 64;
    let seq = 3;
    let per = n_kv_heads * head_dim;
    // Deliberately NOT a smooth sweep: a smooth vector is exactly
    // what a Hadamard transform concentrates into a few bands, so
    // its rotated absmax is far above its plain one and a 4-bit
    // store of it is much lossier than a real K row. This is a
    // scattered sequence for that reason.
    let k: Vec<f32> = (0..seq * per)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
        .collect();
    let v: Vec<f32> = (0..seq * per)
        .map(|i| ((i * 53 % 97) as f32 - 48.0) / 48.0)
        .collect();
    let mut kv = MetalKvBuffers::with_capacity_dtype(n_kv_heads, head_dim, 16, MetalKvDtype::Q4_0)
        .expect("q4 kv");
    assert!(kv.k_rotated);
    kv.upload_from_host(&k, &v, seq).expect("upload");
    let (k_back, v_back) = kv.tokens_host(0, seq);
    // Per head in L2, for the reason given on `assert_head_l2_close`.
    // Without the rotate/unrotate pair agreeing, K comes back as a
    // different vector and this is off by more than 1, not by the
    // 4-bit step.
    assert_head_l2_close(&k, &k_back, head_dim, 0.20, "k");
    assert_head_l2_close(&v, &v_back, head_dim, 0.20, "v");
}

/// Deterministic weights for one dense decode layer, owned so the
/// `MatvecLaunch` byte views below can borrow them.
pub(super) struct DenseLayerBytes {
    attn_norm: std::sync::Arc<[f32]>,
    ffn_norm: std::sync::Arc<[f32]>,
    pub(super) q: Vec<u8>,
    pub(super) k: Vec<u8>,
    pub(super) v: Vec<u8>,
    pub(super) o: Vec<u8>,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

fn f32_weight_bytes(rows: usize, cols: usize, seed: f32) -> Vec<u8> {
    (0..rows * cols)
        .flat_map(|i| (((i as f32 + seed) * 0.017).sin() * 0.25).to_le_bytes())
        .collect()
}

impl DenseLayerBytes {
    pub(super) fn new(hidden: usize, n_q: usize, n_kv: usize, ffn: usize, seed: f32) -> Self {
        Self {
            attn_norm: (0..hidden)
                .map(|i| 1.0 + (i as f32 * 0.01 + seed).sin() * 0.1)
                .collect(),
            ffn_norm: (0..hidden)
                .map(|i| 1.0 + (i as f32 * 0.02 + seed).cos() * 0.1)
                .collect(),
            q: f32_weight_bytes(n_q, hidden, seed + 1.0),
            k: f32_weight_bytes(n_kv, hidden, seed + 2.0),
            v: f32_weight_bytes(n_kv, hidden, seed + 3.0),
            o: f32_weight_bytes(hidden, n_q, seed + 4.0),
            gate: f32_weight_bytes(ffn, hidden, seed + 5.0),
            up: f32_weight_bytes(ffn, hidden, seed + 6.0),
            down: f32_weight_bytes(hidden, ffn, seed + 7.0),
        }
    }
}

pub(super) fn f32_matvec(bytes: &[u8], rows: usize, cols: usize) -> MatvecLaunch<'_> {
    let (kernel_src, fn_name, block_bytes, block_elems, rows_per_tg) =
        crate::gpu::matvec_launch_meta("F32").expect("F32 matvec kernel");
    MatvecLaunch {
        kernel_src,
        fn_name,
        block_bytes,
        block_elems,
        weights: bytes,
        rows,
        row_bytes: cols * 4,
        rows_per_tg,
        scale: None,
    }
}

fn dense_layer_metal<'a>(
    w: &'a DenseLayerBytes,
    slot: usize,
    rope: Option<LayerRope<'a>>,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    ffn: usize,
) -> DenseLayerMetal<'a> {
    DenseLayerMetal {
        attn_norm_w: &w.attn_norm,
        mixer: TokenMixer::Attention(AttnMixer {
            q: f32_matvec(&w.q, n_q, hidden),
            kv: LayerKv::Own {
                k: f32_matvec(&w.k, n_kv, hidden),
                v: f32_matvec(&w.v, n_kv, hidden),
                slot,
            },
            o: f32_matvec(&w.o, hidden, n_q),
            extras: AttnExtras::default(),
            rope,
            window: None,
            value_anchor: None,
        }),
        ffn: Some(DenseFfnMetal {
            norm_w: &w.ffn_norm,
            gate: f32_matvec(&w.gate, ffn, hidden),
            up: f32_matvec(&w.up, ffn, hidden),
            down: f32_matvec(&w.down, hidden, ffn),
        }),
        post_attn_norm: None,
        post_ffn_norm: None,
        per_layer: None,
        out_scale: None,
        streams: None,
        residual: Default::default(),
    }
}

/// The fused decode stack must rope EVERY layer with that layer's
/// own per-band divisors, not with the first layer's.
///
/// Gemma-3 4B/12B/27B are the model that needs this: `rope_scaling
/// {linear, factor 8}` folded into the full-attention layers'
/// divisors, nothing on the sliding ones (`gemma3.cpp` never assigns
/// `rope_freq_scale_train_swa`), five layers in six sliding. The
/// stack used to take ONE `freq_factors` slice for a whole run, so
/// `Decoder::metal_stack_needs_per_layer_rope_freqs` refused those
/// checkpoints off the fused path rather than rotate them wrongly
/// (issue #63). This test is what makes deleting that refusal safe.
///
/// The oracle is the per-layer launch, which has always taken its
/// own `freq_factors` per call. The last assertion is what stops the
/// test being vacuous: feed the stack ONE set for both layers --
/// exactly the old bug -- and it must answer differently.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_decode_stack_ropes_each_layer_with_its_own_freq_factors() {
    let (hidden, n_heads, n_kv_heads, head_dim, ffn) = (32usize, 2usize, 1usize, 16usize, 32usize);
    let n_q = n_heads * head_dim;
    let n_kv = n_kv_heads * head_dim;
    let rope = MetalRope::new(MetalRopeLayout::Norm);
    let eps = 1e-5f32;
    // Gemma-3's two sets: the full-attention layers divide every
    // band by the trained linear factor, the sliding ones do not.
    let full_ff: std::sync::Arc<[f32]> = vec![8.0f32; head_dim / 2].into();
    let swa_ff: std::sync::Arc<[f32]> = vec![1.0f32; head_dim / 2].into();
    // ... and its two bases, so the layers differ in BOTH halves of
    // `LayerRope` at once, as a real checkpoint does.
    let full_rope = LayerRope {
        theta: 1_000_000.0,
        freq_factors: Some(&full_ff),
        attn_factor: None,
    };
    let swa_rope = LayerRope {
        theta: 10_000.0,
        freq_factors: Some(&swa_ff),
        attn_factor: None,
    };

    let w: Vec<DenseLayerBytes> = (0..2)
        .map(|i| DenseLayerBytes::new(hidden, n_q, n_kv, ffn, i as f32 * 11.0))
        .collect();
    // Layer 0 slides, layer 1 attends in full: the alternating
    // pattern, in the smallest stack that can show it.
    let ropes = [swa_rope, full_rope];

    let steps = 6usize;
    let hidden0: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.13).sin()).collect();

    let mut kv_stack: Vec<MetalKvBuffers> = (0..2)
        .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
        .collect();
    let mut kv_ref: Vec<MetalKvBuffers> = (0..2)
        .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
        .collect();
    let mut kv_one: Vec<MetalKvBuffers> = (0..2)
        .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
        .collect();

    let mut h_stack = hidden0.clone();
    let mut h_ref = hidden0.clone();
    let mut h_one = hidden0.clone();

    for pos in 0..steps {
        let layers: Vec<DenseLayerMetal<'_>> = (0..2)
            .map(|i| dense_layer_metal(&w[i], i, Some(ropes[i]), hidden, n_q, n_kv, ffn))
            .collect();
        h_stack = launch_decode_dense_stack(
            &h_stack,
            &layers,
            &mut kv_stack,
            n_heads,
            rope,
            pos,
            eps,
            None,
            None,
            false,
            None,
            crate::glu::GluMetal::Swiglu,
            None,
            None,
        )
        .expect("decode stack");

        // Oracle: the same two layers, one command buffer each.
        for i in 0..2 {
            h_ref = launch_decode_dense_layer(
                &h_ref,
                &w[i].attn_norm,
                &f32_matvec(&w[i].q, n_q, hidden),
                &f32_matvec(&w[i].k, n_kv, hidden),
                &f32_matvec(&w[i].v, n_kv, hidden),
                &f32_matvec(&w[i].o, hidden, n_q),
                &mut kv_ref[i],
                &w[i].ffn_norm,
                &f32_matvec(&w[i].gate, ffn, hidden),
                &f32_matvec(&w[i].up, ffn, hidden),
                &f32_matvec(&w[i].down, hidden, ffn),
                n_heads,
                rope,
                ropes[i],
                pos,
                eps,
                &AttnExtras::default(),
            )
            .expect("decode layer");
        }

        // The bug, run deliberately: layer 0's rope for both layers.
        let one_set: Vec<DenseLayerMetal<'_>> = (0..2)
            .map(|i| dense_layer_metal(&w[i], i, Some(ropes[0]), hidden, n_q, n_kv, ffn))
            .collect();
        h_one = launch_decode_dense_stack(
            &h_one,
            &one_set,
            &mut kv_one,
            n_heads,
            rope,
            pos,
            eps,
            None,
            None,
            false,
            None,
            crate::glu::GluMetal::Swiglu,
            None,
            None,
        )
        .expect("decode stack, one set");
    }

    assert_eq!(h_stack.len(), h_ref.len());
    for (i, (a, b)) in h_ref.iter().zip(h_stack.iter()).enumerate() {
        // Same kernels and the same f16 KV; the stack only
        // reassociates the residual add into the next layer's norm,
        // and on this device that is bit-identical. The tolerance is
        // room for a future reassociation, not for a rope that
        // rotated at the wrong scale: sharing one set instead of two
        // moves the answer ~300x further than this (asserted below).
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

/// A layer whose `rope` is `None` must not be rotated by the fused
/// decode stack -- llama.cpp's per-layer `use_rope`, which EXAONE-4
/// 32B, `exaone-moe` and `smollm3` all gate (`frink_models::
/// rope_layers`). The stacks used to have the RoPE dispatch written
/// in unconditionally, the same way they had the final norm written
/// in for OLMo-1.
///
/// The oracle is the per-layer launch, which always rotates, fed
/// divisors so large that every angle rounds to zero: `angle /=
/// freq_factors[i]` (the kernel source above) with `1e30` is the
/// identity rotation to float precision, so "rotated by nothing"
/// and "not rotated" must agree. The last assertion is what keeps
/// it honest: the same stack with a REAL rope on that layer must
/// answer differently, or the test could not tell `None` from
/// `Some`.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_decode_stack_leaves_a_layer_with_no_rope_unrotated() {
    let (hidden, n_heads, n_kv_heads, head_dim, ffn) = (32usize, 2usize, 1usize, 16usize, 32usize);
    let n_q = n_heads * head_dim;
    let n_kv = n_kv_heads * head_dim;
    let rope = MetalRope::new(MetalRopeLayout::Norm);
    let eps = 1e-5f32;
    let real = LayerRope {
        theta: 10_000.0,
        freq_factors: None,
        attn_factor: None,
    };
    let identity_ff: std::sync::Arc<[f32]> = vec![1e30f32; head_dim / 2].into();
    // Rotation by an angle of zero on every band: the oracle's
    // spelling of "no rotation" through a kernel that always ropes.
    let identity = LayerRope {
        theta: 10_000.0,
        freq_factors: Some(&identity_ff),
        attn_factor: None,
    };

    let w: Vec<DenseLayerBytes> = (0..2)
        .map(|i| DenseLayerBytes::new(hidden, n_q, n_kv, ffn, i as f32 * 11.0))
        .collect();
    // Layer 0 rotates, layer 1 does not: EXAONE-4 32B's shape in
    // the smallest stack that can show it.
    let stack_ropes = [Some(real), None];
    let oracle_ropes = [real, identity];
    let all_rotate = [Some(real), Some(real)];

    let steps = 6usize;
    let hidden0: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.13).sin()).collect();
    let mut kv_stack: Vec<MetalKvBuffers> = (0..2)
        .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
        .collect();
    let mut kv_ref: Vec<MetalKvBuffers> = (0..2)
        .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
        .collect();
    let mut kv_all: Vec<MetalKvBuffers> = (0..2)
        .map(|_| MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 32).expect("kv"))
        .collect();
    let mut h_stack = hidden0.clone();
    let mut h_ref = hidden0.clone();
    let mut h_all = hidden0.clone();

    for pos in 0..steps {
        let layers: Vec<DenseLayerMetal<'_>> = (0..2)
            .map(|i| dense_layer_metal(&w[i], i, stack_ropes[i], hidden, n_q, n_kv, ffn))
            .collect();
        h_stack = launch_decode_dense_stack(
            &h_stack,
            &layers,
            &mut kv_stack,
            n_heads,
            rope,
            pos,
            eps,
            None,
            None,
            false,
            None,
            crate::glu::GluMetal::Swiglu,
            None,
            None,
        )
        .expect("decode stack");

        for i in 0..2 {
            h_ref = launch_decode_dense_layer(
                &h_ref,
                &w[i].attn_norm,
                &f32_matvec(&w[i].q, n_q, hidden),
                &f32_matvec(&w[i].k, n_kv, hidden),
                &f32_matvec(&w[i].v, n_kv, hidden),
                &f32_matvec(&w[i].o, hidden, n_q),
                &mut kv_ref[i],
                &w[i].ffn_norm,
                &f32_matvec(&w[i].gate, ffn, hidden),
                &f32_matvec(&w[i].up, ffn, hidden),
                &f32_matvec(&w[i].down, hidden, ffn),
                n_heads,
                rope,
                oracle_ropes[i],
                pos,
                eps,
                &AttnExtras::default(),
            )
            .expect("decode layer");
        }

        // The bug, run deliberately: rotate layer 1 too.
        let rotated: Vec<DenseLayerMetal<'_>> = (0..2)
            .map(|i| dense_layer_metal(&w[i], i, all_rotate[i], hidden, n_q, n_kv, ffn))
            .collect();
        h_all = launch_decode_dense_stack(
            &h_all,
            &rotated,
            &mut kv_all,
            n_heads,
            rope,
            pos,
            eps,
            None,
            None,
            false,
            None,
            crate::glu::GluMetal::Swiglu,
            None,
            None,
        )
        .expect("decode stack, everything rotated");
    }

    assert_eq!(h_stack.len(), h_ref.len());
    for (i, (a, b)) in h_ref.iter().zip(h_stack.iter()).enumerate() {
        // `1e30` divisors leave angles of ~1e-30 radians: cos is
        // exactly 1 and sin is ~1e-30 in f32, so the oracle's
        // rotation is the identity to well under this tolerance.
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
