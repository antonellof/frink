//! A quantized `WeightMatrix` product is libggml's, bit for bit, through
//! every entry point a model takes: one column, a batch with a rest past
//! its last quad, a batch over shared activations, and a routed expert's
//! batch (#895). The kernels are held to the same vectors in
//! `frink-quant`; here it is the choice between them that is under test.

use super::tests::ForceIntDot;
use super::{HostScope, QuantKind, WeightBytes, WeightMatrix};

use crate::ggml_vectors::{self, cases, Case};

/// The kinds whose products are libggml's on this host, and the vectors
/// of the libggml build that answers for it. On aarch64 that is every
/// kind but Q5_0 (ADR 0009), each held to the build with this host's
/// repack: `8x8` with i8mm, `8x4` with DotProd alone. An x86 host with
/// AVX and no AVX2 runs a ggml body frink has not, and one with AVX-512
/// is held here to the AVX2 build's answers, which for Q2_K are not its
/// own ggml's (ADR 0009).
fn vectors_for_this_host() -> Option<(&'static str, &'static [QuantKind])> {
    const X86: &[QuantKind] = &[
        QuantKind::Q2K,
        QuantKind::Q3K,
        QuantKind::Q4K,
        QuantKind::Q5K,
        QuantKind::Q6K,
        QuantKind::Q4_1,
        QuantKind::Q5_0,
        QuantKind::Q5_1,
        QuantKind::Q1_0,
        QuantKind::Q2_0,
        QuantKind::Tq2_0,
        QuantKind::Nvfp4,
    ];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Some((ggml_vectors::X86_AVX2, X86));
        }
        (!is_x86_feature_detected!("avx")).then_some((ggml_vectors::X86_GENERIC, X86))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (X86, ggml_vectors::X86_AVX2, ggml_vectors::X86_GENERIC);
        #[cfg(target_arch = "aarch64")]
        {
            let arm: &[QuantKind] = &[
                QuantKind::Q2K,
                QuantKind::Q3K,
                QuantKind::Q4K,
                QuantKind::Q5K,
                QuantKind::Q6K,
                QuantKind::Q4_1,
                QuantKind::Q5_1,
                QuantKind::Q1_0,
                QuantKind::Q2_0,
                QuantKind::Tq2_0,
                QuantKind::Nvfp4,
            ];
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                return Some((ggml_vectors::AARCH64_I8MM, arm));
            }
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return Some((ggml_vectors::AARCH64, arm));
            }
        }
        None
    }
}

fn matrix(c: &Case, kind: QuantKind) -> WeightMatrix {
    let m = WeightMatrix::Quantized {
        data: WeightBytes::Owned(c.weight.clone()),
        rows: c.rows,
        cols: c.cols,
        kind,
    };
    // `nvfp4`, whose cases ran through `ggml_mul_mat_ext`.
    if c.scale != 1.0 {
        return m.scaled(c.scale);
    }
    m
}

fn check(c: &Case, how: &str, got: &[f32]) {
    assert_eq!(got.len(), c.out.len(), "{c} by {how}");
    for (i, (g, &want)) in got.iter().zip(&c.out).enumerate() {
        let (a, r) = (i / c.rows, i % c.rows);
        assert_eq!(g.to_bits(), want, "{c} by {how}: row {r} act {a}");
    }
}

#[test]
fn every_product_is_libggmls_answer_bit_for_bit() {
    let _int = ForceIntDot::new(true);
    // A GPU build sends a batch to the device, whose products are not
    // ggml-cpu's. Every call below is made on this thread.
    let _host = HostScope::new();
    let Some((file, kinds)) = vectors_for_this_host() else {
        return;
    };
    let all = cases(file);
    for &kind in kinds {
        let name = kind.name();
        let mut seen = [0usize; 3];
        for c in all.iter().filter(|c| c.kind.eq_ignore_ascii_case(name)) {
            let m = matrix(c, kind);
            if c.routed {
                check(c, "routed batch", &m.apply_batch_routed(&c.x, c.n, None));
                // Four tokens on one expert: a full quad, still no GEMM.
                let four = m.apply_batch_routed(&c.x[..4 * c.cols], 4, None);
                for (i, v) in four.iter().enumerate() {
                    assert_eq!(v.to_bits(), c.out[i], "{c}: routed quad, cell {i}");
                }
                seen[2] += 1;
            } else if c.n == 1 {
                check(c, "matvec", &m.apply_cpu(&c.x));
                check(c, "batch of one", &m.apply_batch(&c.x, 1));
                seen[0] += 1;
            } else {
                check(c, "batch", &m.apply_batch(&c.x, c.n));
                let shared = m.quantize_batch_acts(&c.x, c.n);
                let got = m.apply_batch_with_acts(&c.x, c.n, shared.as_ref());
                check(c, "shared activations", &got);
                seen[1] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n > 0), "{name}: {seen:?} cases");
    }
}
