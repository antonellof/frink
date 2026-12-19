use super::*;
use crate::quantize_activations_q8;

fn lcg(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s >> 8
    }
}

/// `nb` random Q4_1 blocks with sane f16 `d` and `m`.
fn row(nb: usize, seed: u32) -> Vec<u8> {
    let mut next = lcg(seed);
    let mut out = Vec::with_capacity(nb * Q4_1_BLOCK_BYTES);
    for _ in 0..nb {
        let d = 0.001 + (next() % 1000) as f32 * 2e-5;
        let m = (next() % 2001) as f32 * 2e-5 - 0.02;
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(m).to_le_bytes());
        out.extend((0..16).map(|_| next() as u8));
    }
    out
}

fn acts(nb: usize, seed: u32) -> Q8Activations {
    let mut next = lcg(seed);
    let x: Vec<f32> = (0..nb * Q8_0_BLOCK_ELEMS)
        .map(|_| (next() % 20001) as f32 / 10000.0 - 1.0)
        .collect();
    quantize_activations_q8(&x)
}

/// The NEON body and its scalar twin give one Q4_1 row the same bits,
/// for an even block count (pairs only) and odd ones (the tail block).
/// The scalar twin is what was held to libllama's `vec_dot` on the
/// oracle's own rows; this keeps the NEON arm on it.
#[test]
fn the_neon_q4_1_dot_is_its_scalar_twin_bit_for_bit() {
    #[cfg(target_arch = "aarch64")]
    {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        for (i, nb) in [1usize, 2, 3, 8, 9, 64].into_iter().enumerate() {
            for seed in 0..4u32 {
                let (w, a) = (row(nb, seed * 31 + i as u32), acts(nb, seed * 7 + 1));
                // SAFETY: DotProd detected above; `w` is `nb` whole
                // blocks and `a` has `nb` Q8_1 blocks.
                let neon = unsafe { aarch64::dot_neon(&w, &a) };
                let twin = dot_q4_1_q8_1_scalar(&w, &a);
                assert_eq!(
                    neon.to_bits(),
                    twin.to_bits(),
                    "{nb} blocks, seed {seed}: NEON {neon:e}, twin {twin:e}"
                );
            }
        }
    }
}

/// ggml's four Q4_1 bodies are four answers: ARM's one-row and two-row,
/// AVX2's and the generic one. Without this a fixture too tame to round
/// differently would let any of them stand in for another.
#[test]
fn the_four_ggml_bodies_are_told_apart() {
    use crate::legacy_q8::Q4_1;
    use crate::q8_1_x86_order::{avx2_order, generic_order};
    let mut apart = [[false; 4]; 4];
    for seed in 0..16u32 {
        let (w, a) = (row(9, seed), acts(9, seed + 100));
        let bits = [
            dot_q4_1_q8_1_scalar(&w, &a),
            dot_q4_1_q8_1_pair_form(&w, &a),
            avx2_order::<Q4_1>(&w, &a),
            generic_order::<Q4_1>(&w, &a),
        ]
        .map(f32::to_bits);
        for i in 0..4 {
            for j in 0..4 {
                apart[i][j] |= bits[i] != bits[j];
            }
        }
    }
    for (i, row) in apart.iter().enumerate() {
        for (j, &seen) in row.iter().enumerate() {
            assert!(i == j || seen, "no fixture separates body {i} from {j}");
        }
    }
}

/// `block_q8_1.s` is `d * sum(q)` with the f32 `d`, rounded to f16 once
/// (`quantize_row_q8_1`). Rebuilding it from the f16-rounded `d`, as
/// frink's old Q4_1 close did, is a different number in most blocks.
#[test]
fn a_q8_1_sum_is_the_f32_scale_times_the_codes_rounded_once() {
    let nb = 64;
    let mut next = lcg(9);
    let x: Vec<f32> = (0..nb * Q8_0_BLOCK_ELEMS)
        .map(|_| (next() % 20001) as f32 / 7000.0 - 1.3)
        .collect();
    let a = quantize_activations_q8(&x);
    let mut from_rounded_d_differs = false;
    for b in 0..nb {
        let chunk = &x[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        let scale = chunk.iter().fold(0f32, |m, &v| m.max(v.abs())) / 127.0;
        let sum: i32 = a.q[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS]
            .iter()
            .map(|&v| v as i32)
            .sum();
        let want = f16::from_f32(scale * sum as f32).to_f32();
        assert_eq!(a.s[b].to_bits(), want.to_bits(), "block {b}");
        from_rounded_d_differs |= f16::from_f32(a.d[b] * sum as f32).to_f32() != want;
    }
    assert!(
        from_rounded_d_differs,
        "the fixture cannot tell the two sums apart"
    );
}

/// The batch takes ggml's two-row body exactly where
/// `ggml_compute_forward_mul_mat` would: an i8mm host, even rows, even
/// batch. Any other shape is the one-row body, as decode always is.
#[test]
fn the_two_row_body_runs_only_on_even_rows_and_an_even_batch_with_i8mm() {
    let pair: fn(&[u8], &Q8Activations) -> f32 = dot_q4_1_q8_1_pair_form;
    let one: fn(&[u8], &Q8Activations) -> f32 = dot_q4_1_q8;
    #[cfg(target_arch = "aarch64")]
    let i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
    #[cfg(not(target_arch = "aarch64"))]
    let i8mm = false;
    for (rows, batch) in [(64, 6), (64, 5), (63, 6), (63, 5), (2048, 1)] {
        let want = if i8mm && rows % 2 == 0 && batch % 2 == 0 {
            pair
        } else {
            one
        };
        assert!(
            std::ptr::fn_addr_eq(q4_1_q8_1_batch_dot(rows, batch), want),
            "rows {rows}, batch {batch}"
        );
    }
}
