use super::*;
use crate::ggml_vectors::{cases, Case, X86_AVX2, X86_GENERIC};
use crate::quantize_activations_q8_k;

type Dot = fn(&[u8], &Q8KActivations) -> f32;

/// Whether ggml answers this case with `vec_dot`: all but Q4_K with a
/// row count eight divides, which the AVX2 build repacks.
fn takes_vec_dot(c: &Case) -> bool {
    c.kind != "q4_K" || !c.rows.is_multiple_of(8)
}

fn check(file: &str, kind: &str, takes: fn(&Case) -> bool, dot: Dot) {
    let mut seen = 0;
    for c in cases(file).iter().filter(|c| c.kind == kind && takes(c)) {
        for a in 0..c.n {
            let act = quantize_activations_q8_k(c.act(a));
            for r in 0..c.rows {
                let got = dot(c.row(r), &act).to_bits();
                assert_eq!(got, c.out[a * c.rows + r], "{c}: row {r} act {a}");
                seen += 1;
            }
        }
    }
    assert!(seen > 70, "{kind}: {seen} cells");
}

/// The twin of the AVX2 bodies is libggml's own answer, on every host.
#[test]
fn the_avx2_order_is_libggmls_answer_bit_for_bit() {
    check(X86_AVX2, "q2_K", takes_vec_dot, avx2_order::<Q2K>);
    check(X86_AVX2, "q3_K", takes_vec_dot, avx2_order::<Q3K>);
    check(X86_AVX2, "q4_K", takes_vec_dot, avx2_order::<Q4K>);
    check(X86_AVX2, "q5_K", takes_vec_dot, avx2_order::<Q5K>);
    check(X86_AVX2, "q6_K", takes_vec_dot, avx2_order::<Q6K>);
}

/// The generic order, which an x86 host without AVX2 runs, is libggml's
/// answer there for every row count: that build repacks nothing.
#[test]
fn the_generic_order_is_libggmls_answer_bit_for_bit() {
    let all = |_: &Case| true;
    check(X86_GENERIC, "q2_K", all, q2_k_generic);
    check(X86_GENERIC, "q3_K", all, q3_k_generic);
    check(X86_GENERIC, "q4_K", all, generic_order::<Q4K>);
    check(X86_GENERIC, "q5_K", all, generic_order::<Q5K>);
    check(X86_GENERIC, "q6_K", all, generic_order::<Q6K>);
}

/// What an x86 host dispatches to is libggml's answer for that host:
/// the AVX2 arms with it (CI's test job), the generic order without
/// (CI's Nehalem job).
#[cfg(target_arch = "x86_64")]
#[test]
fn this_x86_hosts_dots_are_libggmls() {
    let (file, takes): (_, fn(&Case) -> bool) =
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            (X86_AVX2, takes_vec_dot)
        } else if !is_x86_feature_detected!("avx") {
            (X86_GENERIC, |_| true)
        } else {
            // ggml has a third body for AVX without AVX2; ADR 0009 lists it.
            return;
        };
    check(file, "q2_K", takes, crate::dot_q2_k_q8_k);
    check(file, "q3_K", takes, crate::dot_q3_k_q8_k);
    check(file, "q4_K", takes, crate::dot_q4_k_q8);
    check(file, "q5_K", takes, crate::dot_q5_k_q8);
    check(file, "q6_K", takes, crate::dot_q6_k_q8);
}

/// The two orders are two answers for every kind, so a row cannot pass
/// for the wrong one.
#[test]
fn the_two_orders_are_told_apart_for_every_kind() {
    let pairs: [(&str, Dot, Dot); 5] = [
        ("q2_K", avx2_order::<Q2K>, q2_k_generic),
        ("q3_K", avx2_order::<Q3K>, q3_k_generic),
        ("q4_K", avx2_order::<Q4K>, generic_order::<Q4K>),
        ("q5_K", avx2_order::<Q5K>, generic_order::<Q5K>),
        ("q6_K", avx2_order::<Q6K>, generic_order::<Q6K>),
    ];
    for (kind, a, b) in pairs {
        let apart = cases(X86_AVX2).iter().filter(|c| c.kind == kind).any(|c| {
            let act = quantize_activations_q8_k(c.act(0));
            (0..c.rows).any(|r| a(c.row(r), &act).to_bits() != b(c.row(r), &act).to_bits())
        });
        assert!(apart, "{kind}: no row separates the orders");
    }
}
