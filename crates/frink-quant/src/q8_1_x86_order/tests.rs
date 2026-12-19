use super::*;
use crate::act_quant::{quantize_q8_0_as, Q8_0Form};
use crate::ggml_vectors::{cases, X86_AVX2, X86_GENERIC};
use crate::legacy_q8::{Q4_1, Q5_1};

type Dot = fn(&[u8], &Q8Activations) -> f32;

/// Every `kind` cell of `file`, against `dot`.
fn check(file: &str, form: Q8_0Form, kind: &str, dot: Dot) {
    let mut seen = 0;
    for c in cases(file).iter().filter(|c| c.kind == kind) {
        for a in 0..c.n {
            let act = quantize_q8_0_as(c.act(a), form);
            for r in 0..c.rows {
                let got = dot(c.row(r), &act).to_bits();
                assert_eq!(got, c.out[a * c.rows + r], "{c}: row {r} act {a}");
                seen += 1;
            }
        }
    }
    assert!(seen > 100, "{kind}: {seen} cells");
}

/// The portable twins are libggml's own x86 answers, on every host.
#[test]
fn both_orders_are_libggmls_x86_answers_bit_for_bit() {
    check(X86_AVX2, Q8_0Form::Avx, "q4_1", avx2_order::<Q4_1>);
    check(X86_AVX2, Q8_0Form::Avx, "q5_1", avx2_order::<Q5_1>);
    check(X86_GENERIC, Q8_0Form::Scalar, "q4_1", generic_order::<Q4_1>);
    check(X86_GENERIC, Q8_0Form::Scalar, "q5_1", generic_order::<Q5_1>);
}

/// What an x86 host dispatches to is libggml's answer for that host:
/// the AVX2 arm with it (CI's test job), the generic order without (CI's
/// Nehalem job).
#[cfg(target_arch = "x86_64")]
#[test]
fn this_x86_hosts_dots_are_libggmls() {
    let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let (file, form) = if avx2 {
        (X86_AVX2, Q8_0Form::Avx)
    } else if !is_x86_feature_detected!("avx") {
        (X86_GENERIC, Q8_0Form::Scalar)
    } else {
        // ggml has a third body for AVX without AVX2; ADR 0009 lists it.
        return;
    };
    check(file, form, "q4_1", crate::q4_1_q8_1::dot_q4_1_q8);
    check(file, form, "q5_1", crate::dot_q5_1_q8);
    check(file, form, "q5_0", crate::dot_q5_0_q8);
}
