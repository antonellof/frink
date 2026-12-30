use super::*;
use crate::act_quant::{quantize_q8_0_as, Q8_0Form};
use crate::ggml_vectors::{cases, Case, AARCH64, AARCH64_I8MM, X86_AVX2, X86_GENERIC};

const ALL: [LowBit; 3] = [LowBit::Q1_0, LowBit::Q2_0, LowBit::Tq2_0];

/// Hand-packed blocks: the bit order, the element order and where the
/// scale sits, each read off `ggml-common.h` and the dequantizers.
#[test]
fn a_hand_packed_block_decodes_in_ggmls_order() {
    let half = f16::from_f32(0.5).to_le_bytes();
    let mut q1 = vec![0u8; 18];
    q1[..2].copy_from_slice(&half);
    q1[2] = 0b0000_0010; // element 1
    q1[17] = 0b1000_0000; // element 127
    let v = dequant_codes(&q1, LowBit::Q1_0).unwrap();
    for (j, &v) in v.iter().enumerate() {
        assert_eq!(v, if j == 1 || j == 127 { 0.5 } else { -0.5 }, "q1_0 {j}");
    }

    let mut q2 = vec![0u8; 18];
    q2[..2].copy_from_slice(&half);
    q2[2] = 0b11_10_01_00;
    let v = dequant_codes(&q2, LowBit::Q2_0).unwrap();
    assert_eq!(v[..5], [-0.5, 0.0, 0.5, 1.0, -0.5]);

    let mut tq2 = vec![0u8; 66];
    tq2[64..].copy_from_slice(&half);
    tq2[3] = 0b10_00_01_00; // elements 3, 35, 67, 99
    tq2[33] = 0b00_00_00_10; // element 129
    let v = dequant_codes(&tq2, LowBit::Tq2_0).unwrap();
    for (j, &v) in v.iter().enumerate() {
        let want = match j {
            35 => 0.0,
            99 | 129 => 0.5,
            _ => -0.5,
        };
        assert_eq!(v, want, "tq2_0 {j}");
    }
}

/// Values a format holds exactly come back exactly, so the quantizer
/// and the decoder agree on every element's place.
#[test]
fn a_representable_row_round_trips() {
    for layout in ALL {
        let mut s = 7u32;
        let x: Vec<f32> = (0..512)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                match (layout, (s >> 24) % 3) {
                    (LowBit::Q1_0, r) => [-0.75, 0.75, 0.75][r as usize],
                    (_, r) => [-0.75, 0.0, 0.75][r as usize],
                }
            })
            .collect();
        let packed = quantize_low_bit(&x, layout);
        assert_eq!(dequant_codes(&packed, layout).unwrap(), x, "{layout:?}");
    }
}

#[test]
fn a_cut_row_is_refused() {
    for layout in ALL {
        let row = vec![0u8; layout.block_bytes() + 1];
        assert!(dequant_codes(&row, layout).is_err(), "{layout:?}");
    }
}

#[test]
fn the_f32_dot_is_the_dequantized_rows() {
    for layout in ALL {
        let w: Vec<f32> = (0..512).map(|i| (i as f32 * 1.7).sin()).collect();
        let x: Vec<f32> = (0..512).map(|i| (i as f32 * 0.37).cos()).collect();
        let row = quantize_low_bit(&w, layout);
        let back = dequant_codes(&row, layout).unwrap();
        let want: f64 = back.iter().zip(&x).map(|(&a, &b)| f64::from(a * b)).sum();
        let got = dot_codes_f32(&row, layout, &x);
        assert!(
            (f64::from(got) - want).abs() < 1e-4,
            "{layout:?}: {got} {want}"
        );
    }
}

type Dot<'a> = &'a dyn Fn(&[u8], &Q8Activations) -> f32;

/// Holds `dot` to libggml's answer for every cell of `kind` that `takes`
/// picks.
fn check(file: &str, form: Q8_0Form, kind: &str, takes: fn(&Case) -> bool, dot: Dot) {
    let mut seen = 0;
    for c in cases(file).iter().filter(|c| c.kind == kind && takes(c)) {
        for a in 0..c.n {
            let act = quantize_q8_0_as(c.act(a), form);
            for r in 0..c.rows {
                let got = dot(c.row(r), &act).to_bits();
                assert_eq!(got, c.out[a * c.rows + r], "{c}: row {r} act {a}");
                seen += 1;
            }
        }
    }
    assert!(seen > 50, "{kind}: {seen} cells");
}

fn any(_: &Case) -> bool {
    true
}
fn interleaved(c: &Case) -> bool {
    c.rows.is_multiple_of(4)
}
fn plain(c: &Case) -> bool {
    !interleaved(c)
}

/// Each portable order is libggml's answer for its build, bit for bit,
/// on every host.
#[test]
fn every_order_is_libggmls_answer_bit_for_bit() {
    let (q1, q2) = (LowBit::Q1_0, LowBit::Q2_0);
    for file in [AARCH64, AARCH64_I8MM] {
        let form = Q8_0Form::Neon;
        check(file, form, "q1_0", plain, &|r, a| neon_order(r, q1, a));
        check(file, form, "q1_0", interleaved, &repacked_order);
        check(file, form, "q2_0", any, &|r, a| neon_order(r, q2, a));
    }
    let form = Q8_0Form::Avx;
    check(X86_AVX2, form, "q1_0", any, &|r, a| avx2_order(r, q1, a));
    check(X86_AVX2, form, "q2_0", any, &|r, a| avx2_order(r, q2, a));
    let form = Q8_0Form::Scalar;
    check(X86_GENERIC, form, "q1_0", any, &q1_0_ssse3_order);
    check(X86_GENERIC, form, "q2_0", any, &|r, a| {
        dot_codes_q8(r, q2, a)
    });
}

/// The orders give different answers on these rows, so none can stand in
/// for another unseen.
#[test]
fn the_orders_are_told_apart() {
    let (q1, q2) = (LowBit::Q1_0, LowBit::Q2_0);
    let differ = |kind: &str, a: Dot, b: Dot| {
        cases(AARCH64).iter().filter(|c| c.kind == kind).any(|c| {
            let act = quantize_q8_0_as(c.act(0), Q8_0Form::Neon);
            (0..c.rows).any(|r| a(c.row(r), &act).to_bits() != b(c.row(r), &act).to_bits())
        })
    };
    let q1_orders: [Dot; 5] = [
        &|r, a| neon_order(r, q1, a),
        &repacked_order,
        &|r, a| avx2_order(r, q1, a),
        &q1_0_ssse3_order,
        &|r, a| dot_codes_q8(r, q1, a),
    ];
    let q2_orders: [Dot; 3] = [
        &|r, a| neon_order(r, q2, a),
        &|r, a| avx2_order(r, q2, a),
        &|r, a| dot_codes_q8(r, q2, a),
    ];
    for (kind, orders) in [("q1_0", &q1_orders[..]), ("q2_0", &q2_orders[..])] {
        for i in 0..orders.len() {
            for j in 0..i {
                assert!(differ(kind, orders[i], orders[j]), "{kind}: {i} and {j}");
            }
        }
    }
}

/// What this host dispatches to is its order's scalar twin, bit for bit.
#[test]
fn the_dispatched_arms_are_their_twins() {
    let twin = |row: &[u8], layout: LowBit, act: &Q8Activations| {
        #[cfg(target_arch = "aarch64")]
        return neon_order(row, layout, act);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return avx2_order(row, layout, act);
            }
            if layout == LowBit::Q1_0 {
                return q1_0_ssse3_order(row, act);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        dot_codes_q8(row, layout, act)
    };
    let mut seen = 0;
    for c in cases(AARCH64) {
        let (layout, dot): (_, fn(&[u8], &Q8Activations) -> f32) = match c.kind {
            "q1_0" => (LowBit::Q1_0, dot_q1_0_q8),
            "q2_0" => (LowBit::Q2_0, dot_q2_0_q8),
            _ => continue,
        };
        for a in 0..c.n {
            let act = crate::quantize_activations_q8(c.act(a));
            for r in 0..c.rows {
                let (got, want) = (dot(c.row(r), &act), twin(c.row(r), layout, &act));
                assert_eq!(got.to_bits(), want.to_bits(), "{c}: row {r} act {a}");
                if layout == LowBit::Q1_0 {
                    let got = dot_q1_0_q8_repacked(c.row(r), &act);
                    let want = repacked_order(c.row(r), &act);
                    assert_eq!(got.to_bits(), want.to_bits(), "{c}: repacked, row {r}");
                }
                seen += 1;
            }
        }
    }
    assert!(seen > 100, "{seen} cells");
}

/// Short activations are a panic, not a read past their end.
#[test]
#[should_panic(expected = "activations of fewer than")]
fn short_activations_are_refused() {
    let act = crate::quantize_activations_q8(&[0.5; 32]);
    dot_q2_0_q8(&[0; Q2_0_BLOCK_BYTES], &act);
}
