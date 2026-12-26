use super::*;

#[test]
fn q4_kv_blocks_roundtrip_reasonable() {
    let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.17).sin() * 2.0).collect();
    let packed = pack_q4_kv_blocks(&x);
    assert_eq!(packed.len(), 2 * Q4_KV_BLOCK_BYTES);
    let y = unpack_q4_kv_blocks(&packed).unwrap();
    assert_eq!(y.len(), 64);
    let mut err = 0.0f32;
    for (a, b) in x.iter().zip(y.iter()) {
        err += (a - b).abs();
    }
    err /= x.len() as f32;
    assert!(err < 0.2, "mean abs err {err}");
}

#[test]
fn q8_0_roundtrip_is_within_quantization_error() {
    let original: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.37).collect();
    let packed = quantize_q8_0(&original);
    assert_eq!(packed.len(), Q8_0_BLOCK_BYTES);
    let restored = dequant_q8_0(&packed).unwrap();
    assert_eq!(restored.len(), 32);
    for (a, b) in original.iter().zip(restored.iter()) {
        assert!((a - b).abs() < 0.1, "a={a} b={b}");
    }
}

#[test]
fn dot_q4_k_q8_matches_scalar_and_tracks_float_dot() {
    let n_blocks = 3;
    let cols = n_blocks * Q4_K_BLOCK_ELEMS;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.017 - 2.1).sin() * 1.8)
        .collect();
    // Build a synthetic Q4_K row via quantize then re-pack? Use dequant
    // round-trip: quantize floats with a simple pattern into Q4_K by
    // packing known nibbles (same as other K-quant tests).
    let mut weights = Vec::with_capacity(n_blocks * Q4_K_BLOCK_BYTES);
    for b in 0..n_blocks {
        weights.extend_from_slice(&f16::from_f32(0.05 + b as f32 * 0.01).to_le_bytes());
        weights.extend_from_slice(&f16::from_f32(0.01 + b as f32 * 0.002).to_le_bytes());
        // 12 scale bytes: simple low-6-bit pattern
        for i in 0..12u8 {
            weights.push(20 + i.wrapping_mul(3));
        }
        for i in 0..128u8 {
            weights.push(i.wrapping_mul(17).wrapping_add(b as u8));
        }
    }
    let act = quantize_activations_q8_k(&x);
    let dispatched = dot_q4_k_q8(&weights, &act);
    // Off ARM the SIMD arm and the scalar body are two ggml orders,
    // each held to libggml in `kquant_vec_dot`.
    if cfg!(target_arch = "aarch64") {
        let scalar = dot_q4_k_q8_scalar(&weights, &act);
        assert_eq!(dispatched, scalar, "dispatch must match scalar");
    }
    let float_dot = dot_q4_k_f32(&weights, &x);
    let err = (dispatched - float_dot).abs();
    let scale = float_dot.abs().max(1.0);
    assert!(
        err / scale < 0.05,
        "int-dot vs f32 relative err {err}/{scale} too large (int={dispatched} f32={float_dot})"
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
fn dot_q4_k_q8_neon_bodies_match_scalar_when_available() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let n_blocks = 3;
    let cols = n_blocks * Q4_K_BLOCK_ELEMS;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.017 - 2.1).sin() * 1.8)
        .collect();
    let mut weights = Vec::with_capacity(n_blocks * Q4_K_BLOCK_BYTES);
    for b in 0..n_blocks {
        weights.extend_from_slice(&f16::from_f32(0.05 + b as f32 * 0.01).to_le_bytes());
        weights.extend_from_slice(&f16::from_f32(0.01 + b as f32 * 0.002).to_le_bytes());
        for i in 0..12u8 {
            weights.push(20 + i.wrapping_mul(3));
        }
        for i in 0..128u8 {
            weights.push(i.wrapping_mul(17).wrapping_add(b as u8));
        }
    }
    let act = quantize_activations_q8_k(&x);
    let want = dot_q4_k_q8_scalar(&weights, &act);
    // SAFETY: NEON is aarch64's baseline and DotProd was detected.
    let (widen, sdot) = unsafe {
        (
            simd_aarch64::dot_q4_k_q8_neon(&weights, &act),
            simd_aarch64::dot_q4_k_q8_neon_sdot(&weights, &act),
        )
    };
    assert_eq!(
        (widen.to_bits(), sdot.to_bits()),
        (want.to_bits(), want.to_bits())
    );
}

#[test]
fn dot_q5_k_q8_matches_scalar_and_tracks_float_dot() {
    let x: Vec<f32> = (0..Q5_K_BLOCK_ELEMS)
        .map(|i| ((i as f32) * 0.013 - 1.7).sin() * 1.5)
        .collect();
    let act = quantize_activations_q8_k(&x);
    let dispatched = dot_q5_k_q8(&Q5_K_TEST_BLOCK, &act);
    // Off ARM the SIMD arm and the scalar body are two ggml orders,
    // each held to libggml in `kquant_vec_dot`.
    if cfg!(target_arch = "aarch64") {
        let scalar = dot_q5_k_q8_scalar(&Q5_K_TEST_BLOCK, &act);
        assert_eq!(dispatched, scalar, "dispatch must match scalar");
    }
    let float_dot = dot_q5_k_f32(&Q5_K_TEST_BLOCK, &x);
    let err = (dispatched - float_dot).abs();
    let scale = float_dot.abs().max(1.0);
    assert!(
        err / scale < 0.05,
        "Q5_K int-dot vs f32 relative err {err}/{scale} (int={dispatched} f32={float_dot})"
    );
}

#[test]
fn gemm_q5_k_q8_row_matches_per_act_dots() {
    let acts: Vec<_> = (0..Q5_K_GEMM_NC)
        .map(|j| {
            let x: Vec<f32> = (0..Q5_K_BLOCK_ELEMS)
                .map(|i| ((i as f32) * 0.013 - 1.7 + j as f32).sin() * 1.5)
                .collect();
            quantize_activations_q8_k(&x)
        })
        .collect();
    let mut out = vec![0f32; acts.len()];
    gemm_q5_k_q8_row(&Q5_K_TEST_BLOCK, &acts, &mut out);
    for (j, act) in acts.iter().enumerate() {
        let want = dot_q5_k_q8(&Q5_K_TEST_BLOCK, act);
        assert_eq!(out[j].to_bits(), want.to_bits(), "act {j}");
    }
}

#[test]
fn gemm_q6_k_q8_row_matches_per_act_dots() {
    let acts: Vec<_> = (0..Q6_K_GEMM_NC)
        .map(|j| {
            let x: Vec<f32> = (0..Q6_K_BLOCK_ELEMS)
                .map(|i| ((i as f32) * 0.011 - 0.9 + j as f32).cos() * 1.9)
                .collect();
            quantize_activations_q8_k(&x)
        })
        .collect();
    let mut out = vec![0f32; acts.len()];
    gemm_q6_k_q8_row(&Q6_K_TEST_BLOCK, &acts, Q6KClose::Fused, &mut out);
    for (j, act) in acts.iter().enumerate() {
        let want = dot_q6_k_q8(&Q6_K_TEST_BLOCK, act);
        assert_eq!(out[j].to_bits(), want.to_bits(), "act {j}");
    }
}

#[test]
fn dot_q6_k_q8_matches_scalar_and_tracks_float_dot() {
    let x: Vec<f32> = (0..Q6_K_BLOCK_ELEMS)
        .map(|i| ((i as f32) * 0.011 - 0.9).cos() * 1.9)
        .collect();
    let act = quantize_activations_q8_k(&x);
    let dispatched = dot_q6_k_q8(&Q6_K_TEST_BLOCK, &act);
    // Off ARM the SIMD arm and the scalar body are two ggml orders,
    // each held to libggml in `kquant_vec_dot`.
    if cfg!(target_arch = "aarch64") {
        let scalar = dot_q6_k_q8_scalar(&Q6_K_TEST_BLOCK, &act);
        assert_eq!(dispatched, scalar, "dispatch must match scalar");
    }
    let float_dot = dot_q6_k_f32(&Q6_K_TEST_BLOCK, &x);
    let err = (dispatched - float_dot).abs();
    let scale = float_dot.abs().max(1.0);
    assert!(
        err / scale < 0.05,
        "Q6_K int-dot vs f32 relative err {err}/{scale} (int={dispatched} f32={float_dot})"
    );
}

#[test]
fn dot_q8_0_q8_dispatch_matches_scalar_and_float_dot() {
    // Random-ish Q8_0 weight row + activations; the integer dot must
    // equal its own scalar path exactly and the float dot closely.
    let n_blocks = 5;
    let cols = n_blocks * Q8_0_BLOCK_ELEMS;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.019 - 1.3).cos() * 2.7)
        .collect();

    let mut weights = Vec::with_capacity(n_blocks * Q8_0_BLOCK_BYTES);
    for b in 0..n_blocks {
        weights.extend_from_slice(&f16::from_f32(0.021 + b as f32 * 0.004).to_le_bytes());
        for i in 0..Q8_0_BLOCK_ELEMS {
            weights.push(((i as i32 * 7 + b as i32 * 3) % 255 - 127) as i8 as u8);
        }
    }

    let act = quantize_activations_q8(&x);
    let dispatched = dot_q8_0_q8(&weights, &act);
    // On x86 AVX2 + FMA the dot is ggml's eight-lane order (#759).
    #[cfg(target_arch = "x86_64")]
    let scalar = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        dot_q8_0_q8_avx2_order(&weights, &act)
    } else {
        dot_q8_0_q8_scalar(&weights, &act)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let scalar = dot_q8_0_q8_scalar(&weights, &act);
    assert_eq!(
        dispatched.to_bits(),
        scalar.to_bits(),
        "SIMD int dot must match scalar int dot bit-for-bit"
    );

    let float_dot = dot_q8_0_f32(&weights, &x);
    // Activation quant error is ~amax/127 per element; the aggregate
    // relative error stays small for this many terms.
    let rel = (dispatched - float_dot).abs() / float_dot.abs().max(1e-6);
    assert!(
        rel < 0.02,
        "int dot {dispatched} vs float {float_dot} rel={rel}"
    );
}

#[test]
fn dot_q4_0_q8_dispatch_matches_scalar_and_float_dot() {
    let n_blocks = 5;
    let cols = n_blocks * Q4_0_BLOCK_ELEMS;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.019 - 1.3).cos() * 2.7)
        .collect();

    let mut weights = Vec::with_capacity(n_blocks * Q4_0_BLOCK_BYTES);
    for b in 0..n_blocks {
        weights.extend_from_slice(&f16::from_f32(0.021 + b as f32 * 0.004).to_le_bytes());
        for i in 0..16 {
            weights.push(((i as u32 * 13 + b as u32 * 7) % 256) as u8);
        }
    }

    let act = quantize_activations_q8(&x);
    let dispatched = dot_q4_0_q8(&weights, &act);
    let scalar = dot_q4_0_q8_scalar(&weights, &act);
    // The SIMD bodies are ggml's (`ggml_vec_dot_q4_0_q8_0`): NEON's
    // keeps even and odd blocks in two 4-lane f32 sums and reduces
    // them at the end, so it equals the block-by-block scalar twin up
    // to f32 summation order, not bit for bit. The integer dots are
    // exact in both, so the bound is a few ulps of the block terms.
    let terms: f32 = (0..n_blocks)
        .map(|b| {
            let blk = &weights[b * Q4_0_BLOCK_BYTES..];
            let dw = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            dw.abs() * act.d[b] * 127.0 * 8.0 * Q4_0_BLOCK_ELEMS as f32
        })
        .sum();
    assert!(
        (dispatched - scalar).abs() <= 4.0 * f32::EPSILON * terms,
        "SIMD Q4_0 int dot {dispatched} vs scalar twin {scalar} (terms {terms})"
    );

    let float_dot = dot_q4_0_f32(&weights, &x);
    let rel = (dispatched - float_dot).abs() / float_dot.abs().max(1e-6);
    assert!(
        rel < 0.03,
        "Q4_0 int dot {dispatched} vs float {float_dot} rel={rel}"
    );
}

#[test]
fn q4_0_zero_nibble_maps_to_negative_bias() {
    // scale = 1.0, nibble 0 -> (0 - 8) * scale = -8.0
    let mut block = Vec::new();
    block.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    block.extend_from_slice(&[0u8; 16]); // all nibbles zero
    let out = dequant_q4_0(&block).unwrap();
    assert_eq!(out.len(), 32);
    assert!(out.iter().all(|&v| v == -8.0));
}

#[test]
fn rejects_misaligned_buffers() {
    let bad = vec![0u8; 5];
    assert!(dequant_q8_0(&bad).is_err());
    assert!(dequant_q4_0(&bad).is_err());
}

#[test]
fn q4_1_affine_nibble_maps_to_scale_plus_min() {
    // d=2.0, m=5.0, nibble=1 (both halves of every byte) ->
    // 1*2+5 = 7.0 for every element.
    let mut block = Vec::new();
    block.extend_from_slice(&f16::from_f32(2.0).to_le_bytes());
    block.extend_from_slice(&f16::from_f32(5.0).to_le_bytes());
    block.extend_from_slice(&[0x11u8; 16]); // lo=1, hi=1
    let out = dequant_q4_1(&block).unwrap();
    assert_eq!(out.len(), 32);
    assert!(out.iter().all(|&v| (v - 7.0).abs() < 1e-6));
}

#[test]
fn q5_0_fifth_bit_extends_range_past_a_plain_nibble() {
    // d=1.0, qs nibble=0, but qh sets bit 0 (affects element 0's
    // low nibble): x0 = (0 | 16) - 16 = 0 still (5th bit set
    // brings it back to the *middle* of the 5-bit range, unlike a
    // 4-bit nibble's max of 15 -8=7). Pick a qh bit that's
    // unambiguous: set bit 1 (element j=1's low nibble) instead,
    // -> x = (0|16)-16 = 0... use a clearer case: nibble=15,
    // qh bit set -> x = (15|16)-16 = 31-16 = 15 (16|15=31 since
    // bits don't overlap: nibble uses bits 0-3, 5th bit is bit 4).
    let mut block = Vec::new();
    block.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    let mut qh = [0u8; 4];
    qh[0] |= 1 << 0; // sets bit 0 of qh -> element j=0's 5th bit
    block.extend_from_slice(&qh);
    let mut qs = [0u8; 16];
    qs[0] = 0x0F; // low nibble = 15 for element 0
    block.extend_from_slice(&qs);
    let out = dequant_q5_0(&block).unwrap();
    assert_eq!(out.len(), 32);
    // element 0: nibble=15, 5th bit set -> q=15|16=31, x=31-16=15
    assert_eq!(out[0], 15.0);
    // every other element: nibble=0, no 5th bit -> q=0, x=0-16=-16
    assert_eq!(out[1], -16.0);
}

#[test]
fn q5_1_fifth_bit_without_bias_subtraction() {
    let mut block = Vec::new();
    block.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    block.extend_from_slice(&f16::from_f32(0.0).to_le_bytes());
    let mut qh = [0u8; 4];
    qh[0] |= 1 << 0;
    block.extend_from_slice(&qh);
    let mut qs = [0u8; 16];
    qs[0] = 0x0F;
    block.extend_from_slice(&qs);
    let out = dequant_q5_1(&block).unwrap();
    assert_eq!(out.len(), 32);
    // element 0: q = 15|16 = 31, x = 31*1+0 = 31 (no -16 bias)
    assert_eq!(out[0], 31.0);
    assert_eq!(out[1], 0.0);
}

#[test]
fn q8_1_matches_q8_0_math_ignoring_the_extra_sum_field() {
    let mut block = Vec::new();
    block.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
    block.extend_from_slice(&f16::from_f32(999.0).to_le_bytes()); // s: must be ignored
    let qs: Vec<i8> = (0..32).map(|i| i - 16).collect();
    block.extend_from_slice(&i8_to_u8_bytes(&qs));
    let out = dequant_q8_1(&block).unwrap();
    assert_eq!(out.len(), 32);
    for (i, &v) in out.iter().enumerate() {
        assert_eq!(v, (i as f32 - 16.0) * 0.5);
    }
}

/// Test-only `i8` -> `u8` byte reinterpretation; `i8`/`u8` share
/// layout, so this is just a bit-pattern-preserving cast per
/// element.
pub(super) fn i8_to_u8_bytes(src: &[i8]) -> Vec<u8> {
    src.iter().map(|&b| b as u8).collect()
}

#[test]
fn legacy_formats_fused_dot_matches_dequant_then_dot() {
    let x: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.07).sin()).collect();

    let mut q4_1 = Vec::new();
    q4_1.extend_from_slice(&f16::from_f32(0.3).to_le_bytes());
    q4_1.extend_from_slice(&f16::from_f32(-1.2).to_le_bytes());
    q4_1.extend_from_slice(
        &(0..16)
            .map(|i| (i as u8) | ((15 - i as u8) << 4))
            .collect::<Vec<u8>>(),
    );
    let expected: f32 = dequant_q4_1(&q4_1)
        .unwrap()
        .iter()
        .zip(x.iter())
        .map(|(a, b)| a * b)
        .sum();
    let fused = dot_q4_1_f32(&q4_1, &x);
    assert!(
        (fused - expected).abs() < 1e-3,
        "Q4_1: fused={fused} expected={expected}"
    );

    let mut q5_0 = Vec::new();
    q5_0.extend_from_slice(&f16::from_f32(0.4).to_le_bytes());
    q5_0.extend_from_slice(&[0xA5, 0x3C, 0x00, 0xFF]);
    q5_0.extend_from_slice(
        &(0..16)
            .map(|i| (i as u8) | ((15 - i as u8) << 4))
            .collect::<Vec<u8>>(),
    );
    let expected: f32 = dequant_q5_0(&q5_0)
        .unwrap()
        .iter()
        .zip(x.iter())
        .map(|(a, b)| a * b)
        .sum();
    let fused = dot_q5_0_f32(&q5_0, &x);
    assert!(
        (fused - expected).abs() < 1e-3,
        "Q5_0: fused={fused} expected={expected}"
    );

    let mut q5_1 = Vec::new();
    q5_1.extend_from_slice(&f16::from_f32(0.2).to_le_bytes());
    q5_1.extend_from_slice(&f16::from_f32(0.9).to_le_bytes());
    q5_1.extend_from_slice(&[0x12, 0x34, 0x56, 0x78]);
    q5_1.extend_from_slice(
        &(0..16)
            .map(|i| (i as u8) | ((15 - i as u8) << 4))
            .collect::<Vec<u8>>(),
    );
    let expected: f32 = dequant_q5_1(&q5_1)
        .unwrap()
        .iter()
        .zip(x.iter())
        .map(|(a, b)| a * b)
        .sum();
    let fused = dot_q5_1_f32(&q5_1, &x);
    assert!(
        (fused - expected).abs() < 1e-3,
        "Q5_1: fused={fused} expected={expected}"
    );

    let mut q8_1 = Vec::new();
    q8_1.extend_from_slice(&f16::from_f32(0.6).to_le_bytes());
    q8_1.extend_from_slice(&f16::from_f32(0.0).to_le_bytes());
    let qs: Vec<i8> = (0..32).map(|i| ((i * 7) % 61) as i8 - 30).collect();
    q8_1.extend_from_slice(&i8_to_u8_bytes(&qs));
    let expected: f32 = dequant_q8_1(&q8_1)
        .unwrap()
        .iter()
        .zip(x.iter())
        .map(|(a, b)| a * b)
        .sum();
    let fused = dot_q8_1_f32(&q8_1, &x);
    assert!(
        (fused - expected).abs() < 1e-3,
        "Q8_1: fused={fused} expected={expected}"
    );
}

#[test]
fn legacy_formats_reject_misaligned_buffers() {
    let bad = vec![0u8; 5];
    assert!(dequant_q4_1(&bad).is_err());
    assert!(dequant_q5_0(&bad).is_err());
    assert!(dequant_q5_1(&bad).is_err());
    assert!(dequant_q8_1(&bad).is_err());
}

#[test]
fn bf16_widening_is_exact_for_round_values() {
    // Values with zero low-mantissa bits round-trip through
    // f32->bf16 truncation exactly, so this is a real equality
    // check, not an approximate one.
    for v in [0.0f32, 1.0, -1.0, 2.5, -0.5, 100.0, -100.0] {
        let bf16_bits = (v.to_bits() >> 16) as u16;
        let bytes = bf16_bits.to_le_bytes();
        let restored = dequant_bf16(&bytes).unwrap();
        assert_eq!(restored, vec![v], "bf16 round-trip mismatch for {v}");
    }
}

#[test]
fn bf16_widening_matches_hand_computed_bits() {
    // 1.0f32 = 0x3F800000; its bf16 truncation is the top 16 bits,
    // 0x3F80. Widening back must reproduce exactly 0x3F800000.
    let bytes = 0x3F80u16.to_le_bytes();
    let out = dequant_bf16(&bytes).unwrap();
    assert_eq!(out, vec![1.0f32]);
    assert_eq!(out[0].to_bits(), 0x3F800000);
}

#[test]
fn bf16_rejects_odd_length_buffers() {
    let bad = vec![0u8; 3];
    assert!(dequant_bf16(&bad).is_err());
}

#[test]
fn f16_widening_is_exact_and_covers_the_special_values() {
    // Every f16 is exactly representable in f32, so equality holds
    // for all finite inputs -- including subnormals, which a naive
    // shift-based widening gets wrong.
    let subnormal = f16::from_bits(0x0001); // 2^-24, smallest f16 subnormal
    let cases: Vec<f16> = [0.0f32, -0.0, 1.0, -1.0, 2.5, -0.5, 65504.0, -65504.0]
        .iter()
        .map(|&v| f16::from_f32(v))
        .chain(std::iter::once(subnormal))
        .collect();
    let bytes: Vec<u8> = cases.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = dequant_f16(&bytes).unwrap();
    assert_eq!(out.len(), cases.len());
    for (got, want) in out.iter().zip(cases.iter()) {
        assert_eq!(got.to_bits(), want.to_f32().to_bits());
    }
    assert_eq!(out[8], 2f32.powi(-24));

    // Infinity survives; f16 max (65504) is not clamped.
    let inf = f16::INFINITY.to_le_bytes();
    assert!(dequant_f16(&inf).unwrap()[0].is_infinite());
}

#[test]
fn f16_rejects_odd_length_buffers() {
    let bad = vec![0u8; 5];
    assert!(dequant_f16(&bad).is_err());
}

#[test]
fn fused_q8_0_dot_matches_dequant_then_dot() {
    let original: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.37).collect();
    let packed = quantize_q8_0(&original);
    let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.01 - 0.16).collect();

    let dequanted = dequant_q8_0(&packed).unwrap();
    let expected: f32 = dequanted.iter().zip(x.iter()).map(|(a, b)| a * b).sum();

    let fused = dot_q8_0_f32(&packed, &x);
    assert!(
        (fused - expected).abs() < 1e-3,
        "fused={fused} expected={expected}"
    );
}

#[test]
fn dispatched_dot_matches_scalar_reference_across_many_blocks() {
    // 5 blocks (160 elements) so the test exercises multiple
    // AVX2 iterations, not just one, and uses varied values
    // (including negatives and zero) to catch sign-extension bugs
    // in the SIMD path specifically.
    let n_blocks = 5;
    let original: Vec<f32> = (0..n_blocks * 32)
        .map(|i| ((i as f32) - (n_blocks * 16) as f32) * 0.29)
        .collect();
    let packed = quantize_q8_0(&original);
    let x: Vec<f32> = (0..n_blocks * 32)
        .map(|i| ((i as f32) * 0.013).sin())
        .collect();

    let dispatched = dot_q8_0_f32(&packed, &x);
    let scalar = dot_q8_0_f32_scalar(&packed, &x);
    assert!(
        (dispatched - scalar).abs() < 1e-2,
        "dispatched={dispatched} scalar={scalar} (should match regardless of which SIMD path the host CPU takes)"
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_kernel_matches_scalar_directly_when_available() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        eprintln!("skipping: host CPU lacks AVX2/FMA");
        return;
    }
    let n_blocks = 8;
    let original: Vec<f32> = (0..n_blocks * 32)
        .map(|i| ((i % 37) as f32 - 18.0) * 0.11)
        .collect();
    let packed = quantize_q8_0(&original);
    let x: Vec<f32> = (0..n_blocks * 32)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();

    // SAFETY: the test checked for the features, and the inputs are
    // of the same number of blocks.
    let simd = unsafe { simd_x86::dot_q8_0_f32_avx2(&packed, &x) };
    let scalar = dot_q8_0_f32_scalar(&packed, &x);
    assert!(
        (simd - scalar).abs() < 1e-2,
        "AVX2 kernel diverged from scalar: simd={simd} scalar={scalar}"
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_q4_0_kernel_matches_scalar_directly_when_available() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        eprintln!("skipping: host CPU lacks AVX2/FMA");
        return;
    }
    // Build several Q4_0 blocks with varied nibble patterns
    // (including 0x0, 0xF, and mixed) to exercise both the low-
    // and high-nibble extraction paths and the -8 bias at both
    // extremes.
    let n_blocks = 6;
    let mut packed = Vec::new();
    for b in 0..n_blocks {
        packed.extend_from_slice(&half::f16::from_f32(0.05 + b as f32 * 0.01).to_le_bytes());
        for i in 0..16u8 {
            let lo = (i + b as u8) % 16;
            let hi = (15 - i + b as u8) % 16;
            packed.push(lo | (hi << 4));
        }
    }
    let x: Vec<f32> = (0..n_blocks * 32)
        .map(|i| ((i as f32) * 0.09).sin())
        .collect();

    // SAFETY: the test checked for the features, and the inputs are
    // of the same number of blocks.
    let simd = unsafe { simd_x86::dot_q4_0_f32_avx2(&packed, &x) };
    let scalar = dot_q4_0_f32_scalar(&packed, &x);
    assert!(
        (simd - scalar).abs() < 1e-2,
        "AVX2 Q4_0 kernel diverged from scalar: simd={simd} scalar={scalar}"
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_kernel_matches_scalar_directly_when_available() {
    if !std::arch::is_aarch64_feature_detected!("neon") {
        eprintln!("skipping: host CPU lacks NEON (unexpected on real aarch64 hardware)");
        return;
    }
    let n_blocks = 8;
    let original: Vec<f32> = (0..n_blocks * 32)
        .map(|i| ((i % 37) as f32 - 18.0) * 0.11)
        .collect();
    let packed = quantize_q8_0(&original);
    let x: Vec<f32> = (0..n_blocks * 32)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();

    // SAFETY: the test checked for the features, and the inputs are
    // of the same number of blocks.
    let simd = unsafe { simd_aarch64::dot_q8_0_f32_neon(&packed, &x) };
    let scalar = dot_q8_0_f32_scalar(&packed, &x);
    assert!(
        (simd - scalar).abs() < 1e-2,
        "NEON kernel diverged from scalar: simd={simd} scalar={scalar}"
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_q4_0_kernel_matches_scalar_directly_when_available() {
    if !std::arch::is_aarch64_feature_detected!("neon") {
        eprintln!("skipping: host CPU lacks NEON (unexpected on real aarch64 hardware)");
        return;
    }
    // Build several Q4_0 blocks with varied nibble patterns
    // (including 0x0, 0xF, and mixed) to exercise both the low-
    // and high-nibble extraction paths and the -8 bias at both
    // extremes.
    let n_blocks = 6;
    let mut packed = Vec::new();
    for b in 0..n_blocks {
        packed.extend_from_slice(&half::f16::from_f32(0.05 + b as f32 * 0.01).to_le_bytes());
        for i in 0..16u8 {
            let lo = (i + b as u8) % 16;
            let hi = (15 - i + b as u8) % 16;
            packed.push(lo | (hi << 4));
        }
    }
    let x: Vec<f32> = (0..n_blocks * 32)
        .map(|i| ((i as f32) * 0.09).sin())
        .collect();

    // SAFETY: the test checked for the features, and the inputs are
    // of the same number of blocks.
    let simd = unsafe { simd_aarch64::dot_q4_0_f32_neon(&packed, &x) };
    let scalar = dot_q4_0_f32_scalar(&packed, &x);
    assert!(
        (simd - scalar).abs() < 1e-2,
        "NEON Q4_0 kernel diverged from scalar: simd={simd} scalar={scalar}"
    );
}

#[test]
fn dispatched_q4_0_matches_scalar_reference() {
    let n_blocks = 4;
    let mut packed = Vec::new();
    for b in 0..n_blocks {
        packed.extend_from_slice(&half::f16::from_f32(0.2).to_le_bytes());
        for i in 0..16u8 {
            packed.push((i % 16) | (((15 - i + b as u8) % 16) << 4));
        }
    }
    let x: Vec<f32> = (0..n_blocks * 32)
        .map(|i| (i as f32) * 0.02 - 1.0)
        .collect();

    let dispatched = dot_q4_0_f32(&packed, &x);
    let scalar = dot_q4_0_f32_scalar(&packed, &x);
    assert!(
        (dispatched - scalar).abs() < 1e-2,
        "dispatched={dispatched} scalar={scalar}"
    );
}

#[test]
fn fused_q4_0_dot_matches_dequant_then_dot() {
    let mut block = Vec::new();
    block.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    block.extend_from_slice(&[0x12u8; 16]); // arbitrary nibble pattern
    let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1).collect();

    let dequanted = dequant_q4_0(&block).unwrap();
    let expected: f32 = dequanted.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let fused = dot_q4_0_f32(&block, &x);
    assert!(
        (fused - expected).abs() < 1e-3,
        "fused={fused} expected={expected}"
    );
}
