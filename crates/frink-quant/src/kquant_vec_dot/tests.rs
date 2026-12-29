use super::*;
use crate::ggml_vectors::{cases, Case, AARCH64, AARCH64_I8MM, X86_AVX2, X86_GENERIC};
use crate::quantize_activations_q8_k;

type Dot = fn(&[u8], &Q8KActivations) -> f32;

/// Whether ggml answers this case with `vec_dot`: all but Q4_K with a
/// row count eight divides, which the AVX2 build repacks.
fn takes_vec_dot(c: &Case) -> bool {
    c.kind != "q4_K" || !c.rows.is_multiple_of(8)
}

fn check(file: &str, kind: &str, takes: fn(&Case) -> bool, dot: Dot) {
    check_cells(file, kind, takes, dot, 71);
}

/// [`check`] over at least `least` cells.
fn check_cells(file: &str, kind: &str, takes: fn(&Case) -> bool, dot: Dot, least: usize) {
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
    assert!(seen >= least, "{kind}: {seen} cells");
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

/// The NEON close is libggml's answer in both ARM builds, for the rows
/// neither repacks: one row at a time, and with i8mm two by two, which
/// closes Q4_K in the other order.
///
/// Sabotage: close the pair form with `close_q4_k`.
#[test]
fn the_neon_order_is_libggmls_answer_bit_for_bit() {
    let unpacked = |c: &Case| !c.rows.is_multiple_of(8);
    let pairs = |c: &Case| c.rows == 10 && c.n.is_multiple_of(2) && !c.routed;
    let singles = |c: &Case| !c.rows.is_multiple_of(8) && !c.rows.is_multiple_of(2);
    check(AARCH64, "q4_K", unpacked, neon_order::<Q4K>);
    check(AARCH64_I8MM, "q4_K", singles, neon_order::<Q4K>);
    check_cells(AARCH64_I8MM, "q4_K", pairs, dot_q4_k_q8_pair_form, 60);
    for file in [AARCH64, AARCH64_I8MM] {
        check(file, "q5_K", unpacked, neon_order::<Q5K>);
        check(file, "q6_K", unpacked, neon_order::<Q6K>);
        assert!(
            cases(file).iter().any(|c| c.rows == 10),
            "no even row count"
        );
    }
}

/// What an aarch64 host dispatches to, SIMD or not, is libggml's answer.
#[cfg(target_arch = "aarch64")]
#[test]
fn this_arm_hosts_dots_are_libggmls() {
    let unpacked = |c: &Case| !c.rows.is_multiple_of(8);
    for (kind, dot) in [
        ("q4_K", crate::dot_q4_k_q8 as Dot),
        ("q5_K", crate::dot_q5_k_q8),
        ("q6_K", crate::dot_q6_k_q8),
    ] {
        check(AARCH64, kind, unpacked, dot);
    }
}

/// The Q6_K row kernel stands in for ggml's `8x4` kernels on a host with
/// DotProd and no i8mm: rounded for a matvec, a batch's rest and a routed
/// token, fused for a full quad.
#[cfg(target_arch = "aarch64")]
#[test]
fn the_q6_k_row_kernel_closes_as_the_packed_kernels_do() {
    let mut told_apart = false;
    for c in cases(AARCH64) {
        if c.kind != "q6_K" || !c.rows.is_multiple_of(8) {
            continue;
        }
        let acts: Vec<_> = (0..c.n)
            .map(|a| quantize_activations_q8_k(c.act(a)))
            .collect();
        for (t, quad) in acts.chunks(crate::Q6_K_GEMM_NC).enumerate() {
            let full = quad.len() == crate::Q6_K_GEMM_NC && !c.routed;
            let (close, other) = if full {
                (Q6KClose::Fused, Q6KClose::Rounded)
            } else {
                (Q6KClose::Rounded, Q6KClose::Fused)
            };
            for r in 0..c.rows {
                let run = |close| {
                    let mut out = vec![0f32; quad.len()];
                    crate::gemm_q6_k_q8_row(c.row(r), quad, close, &mut out);
                    out
                };
                let (got, wrong) = (run(close), run(other));
                for (j, v) in got.iter().enumerate() {
                    let a = t * crate::Q6_K_GEMM_NC + j;
                    assert_eq!(v.to_bits(), c.out[a * c.rows + r], "{c}: row {r} act {a}");
                    told_apart |= v.to_bits() != wrong[j].to_bits();
                }
            }
        }
    }
    assert!(told_apart, "no cell separates the two closes");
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
