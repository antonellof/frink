//! A caller that wants only the last row's logits runs the last layer's
//! FFN on that row alone, as llama.cpp's graphs do (#838).
//!
//! Every graph in `src/models/*.cpp` gathers the rows whose logits are
//! wanted (`inp_out_ids`) right after the last layer's attention, so
//! that layer's FFN matmuls see one row and take the one-row kernels.
//! frink used to run the whole prompt through it. Where a batch kernel
//! closes a block in another order than its one-row twin (a Q4_K row in
//! a full GEMM quad on ARM), the last row came out a last bit away from
//! libllama's: pure Q4_K Llama-3.2-1B read KL 2.2e-7 at an 8-token
//! prompt and pure Q4_1 3.5e-7 at 6, KL 0 with the trim.
//!
//! A test binary of its own because the integer tier the difference
//! lives in is read once per process (`FRINK_CPU_INT_DOT`, see
//! `streaming_int_dot.rs`): this file must hold exactly ONE test.
//!
//! Sabotage: make `OutputRowTrim::new` (`decoder/output_rows.rs`)
//! answer `Self(false)`. The 4-token arm goes red on an i8mm host; the
//! 5-token arm stays green, which is the half that says the trim
//! changes nothing else. On an aarch64 host without i8mm (an M1) the
//! batch takes the portable GEMM, which runs the GEMV once per
//! activation, so trimmed and untrimmed agree there and the 4-token arm
//! does not apply.

use frink_core::cache::KvCache;
use frink_core::weight_matrix::{cpu_int_dot_enabled, pin_host_backend};
use frink_core::weight_matrix::{QuantKind, WeightBytes, WeightMatrix};
use frink_models::decoder::ExpertBacking;
use frink_models::{glm_5_2, Decoder};
use frink_quant::Q4_K_BLOCK_BYTES;
use half::f16;

const HIDDEN: usize = 256;

/// Random Q4_K bytes with sane f16 scales: `rows x cols`.
fn q4_k(rows: usize, cols: usize, seed: u32) -> WeightMatrix {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s >> 8
    };
    let blocks = rows * cols / 256;
    let mut data = Vec::with_capacity(blocks * Q4_K_BLOCK_BYTES);
    for _ in 0..blocks {
        let mut b: Vec<u8> = (0..Q4_K_BLOCK_BYTES).map(|_| next() as u8).collect();
        // `dmin` near 7.5 `d` centres `d * sc * q - dmin * m` on zero
        // for codes and 6-bit scales drawn uniformly: unsigned codes
        // under a small `dmin` make every weight positive, every gate
        // pre-activation large and negative, and the FFN a zero.
        let d = 0.001 + (next() % 100) as f32 * 1e-5;
        b[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        b[2..4].copy_from_slice(&f16::from_f32(d * 7.5).to_le_bytes());
        data.extend_from_slice(&b);
    }
    WeightMatrix::Quantized {
        data: WeightBytes::Owned(data),
        rows,
        cols,
        kind: QuantKind::Q4K,
    }
}

/// Two dense layers, f32 everywhere but the FFNs, which are Q4_K.
fn decoder() -> Decoder {
    let mut cfg = glm_5_2();
    cfg.hidden_dim = HIDDEN;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.moe.hidden_dim = HIDDEN;
    cfg.moe.n_experts = 1;
    cfg.moe.n_experts_active = 1;
    cfg.moe.n_shared_experts = 0;
    cfg.moe.expert_ffn_dim = HIDDEN;
    // 31 tokens: ggml's F32 `tinyBLAS` takes a head of a multiple of 4 rows
    // from two columns on (`ggml_f32::takes_sgemm`, #918), and the trimmed
    // head sees one column. The FFN is what this file compares.
    let mut d = Decoder::new_random_small(cfg, 2, 31);
    for (l, layer) in d.layers.iter_mut().enumerate() {
        let ExpertBacking::Resident(experts) = &mut layer.moe.experts else {
            unreachable!("new_random_small keeps its experts resident")
        };
        let seed = 17 * l as u32;
        experts[0].gate = q4_k(HIDDEN, HIDDEN, seed + 1);
        experts[0].up = q4_k(HIDDEN, HIDDEN, seed + 2);
        experts[0].down = q4_k(HIDDEN, HIDDEN, seed + 3);
    }
    d
}

fn last_two_ways(tokens: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let d = decoder();
    let mut caches: Vec<KvCache> = d.config.new_kv_caches();
    let every = d.forward_batch(tokens, 0, &mut caches);
    let mut caches: Vec<KvCache> = d.config.new_kv_caches();
    let last = d.forward_batch_last(tokens, 0, &mut caches);
    (every.last().cloned().expect("one row per token"), last)
}

#[test]
fn only_the_last_row_reaches_the_last_layers_ffn_when_only_its_logits_are_wanted() {
    // Edition 2021: safe. Nothing in this process has read the switch
    // yet, because this is the binary's only test.
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    assert!(
        cpu_int_dot_enabled(),
        "the switch was observed before this test set it"
    );
    pin_host_backend();

    // Five tokens: the last row is past the only full quad, so it takes
    // the one-row kernel in the whole batch too. Trimmed or not, the
    // same bits.
    let (every, last) = last_two_ways(&[1, 4, 7, 2, 9]);
    for (i, (a, b)) in every.iter().zip(&last).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "5 tokens, logit {i}: {a:e} vs {b:e}"
        );
    }

    // Four tokens: in the whole batch the last row is in a GEMM quad,
    // whose Q4_K block close under i8mm or AVX2 is not the GEMV's. Only
    // a trimmed last layer gives it the GEMV, as libllama does. Without
    // either the GEMV runs per activation (`AccelX4`).
    if frink_quant::AccelX4::detect().is_simd() {
        let (every, last) = last_two_ways(&[1, 4, 7, 2]);
        assert!(
            every
                .iter()
                .zip(&last)
                .any(|(a, b)| a.to_bits() != b.to_bits()),
            "4 tokens: the last row went through the GEMM quad with its batch"
        );
    }
}
