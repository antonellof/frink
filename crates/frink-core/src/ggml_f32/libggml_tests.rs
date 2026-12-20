//! F32 products, softmaxes and LayerNorms held to libggml's own answers
//! at the pin, bit for bit (#918): what a MoE router computes before it picks.

use super::norm::portable_norm;
use super::*;
use crate::tensor::Tensor;
use crate::WeightMatrix;

use crate::ggml_vectors::{
    cases, norm_cases, silu_cases, soft_max_cases, Case, AARCH64, AARCH64_I8MM, X86_AVX2,
    X86_GENERIC,
};

/// The answers of the libggml build for this host's ISA, if there is one.
fn host_file() -> Option<&'static str> {
    match SoftMaxBody::host() {
        #[cfg(target_arch = "aarch64")]
        SoftMaxBody::Neon if std::arch::is_aarch64_feature_detected!("i8mm") => Some(AARCH64_I8MM),
        SoftMaxBody::Neon => Some(AARCH64),
        SoftMaxBody::Avx2 => Some(X86_AVX2),
        SoftMaxBody::Sse2 => Some(X86_GENERIC),
        SoftMaxBody::Avx { .. } | SoftMaxBody::Scalar => None,
    }
}

fn f32_cases(file: &str) -> Vec<Case> {
    let found: Vec<_> = cases(file)
        .into_iter()
        .filter(|c| c.kind == "f32")
        .collect();
    assert_eq!(found.len(), 14, "F32 cases");
    found
}

fn floats(c: &Case) -> Vec<f32> {
    let (words, _) = c.weight.as_chunks::<4>();
    words.iter().map(|w| f32::from_le_bytes(*w)).collect()
}

/// Every cell of `c` by `dot`.
fn check(c: &Case, how: &str, dot: impl Fn(&[f32], &[f32]) -> f32) {
    let w = floats(c);
    for (i, &want) in c.out.iter().enumerate() {
        let (a, r) = (i / c.rows, i % c.rows);
        let got = dot(&w[r * c.cols..(r + 1) * c.cols], c.act(a));
        assert_eq!(got.to_bits(), want, "{c} by {how}: row {r} act {a}");
    }
}

#[test]
fn every_f32_weight_product_is_libggmls_on_this_host() {
    let _host = crate::weight_matrix::HostScope::new();
    let Some(file) = host_file() else {
        return;
    };
    for c in f32_cases(file) {
        let m = WeightMatrix::F32(Tensor::new(floats(&c), vec![c.rows, c.cols]));
        let mut runs = vec![];
        if c.routed {
            runs.push(("routed batch", m.apply_batch_routed(&c.x, c.n, None)));
        } else {
            runs.push(("batch", m.apply_batch(&c.x, c.n)));
            if c.n == 1 {
                runs.push(("matvec", m.apply_cpu(&c.x)));
            }
            let w = floats(&c);
            let cols = c.x.chunks(c.cols);
            let by_column = cols.flat_map(|x| mul_mat_col(&w, c.cols, x, c.n));
            runs.push(("column by column", by_column.collect()));
        }
        for (how, got) in runs {
            let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, c.out, "{c} by {how}");
        }
    }
}

/// The two ARM builds differ: with i8mm ggml has no `tinyBLAS` and every
/// cell is `ggml_vec_dot_f32`; without, a batch of four columns or more
/// is `tinyBLAS` where the shape fits.
#[test]
fn an_arm_build_has_tinyblas_only_without_i8mm() {
    let mut told_apart = false;
    for (with, without) in f32_cases(AARCH64_I8MM).iter().zip(f32_cases(AARCH64)) {
        check(with, "vec_dot", vec_dot_neon);
        let fits = !without.routed
            && without.n >= 4
            && without.rows.is_multiple_of(4)
            && without.cols.is_multiple_of(4);
        if !fits {
            check(&without, "vec_dot", vec_dot_neon);
            continue;
        }
        told_apart |= with.out != without.out;
        if cfg!(target_arch = "aarch64") {
            check(&without, "tinyBLAS", sgemm_dot);
        }
    }
    assert!(told_apart, "no case separates the two kernels");
}

/// On x86 with AVX a row of a batch is not that row alone: `llamafile_sgemm`
/// refuses one column and takes two or more where the weight's rows are a
/// multiple of 4. So batched and row-by-row runs agree to the bit only on
/// other shapes, and on a build without AVX.
#[test]
fn an_avx_build_gives_a_batched_row_other_bits_only_where_tinyblas_fits() {
    for (file, has_avx) in [(X86_AVX2, true), (X86_GENERIC, false)] {
        let all = f32_cases(file);
        for one in all.iter().filter(|c| c.n == 1) {
            let batches = all
                .iter()
                .filter(|c| c.n > 1 && !c.routed && (c.rows, c.cols) == (one.rows, one.cols));
            let mut seen = 0;
            for batch in batches {
                assert_eq!((&batch.weight, batch.act(0)), (&one.weight, one.act(0)));
                let apart = batch.out[..one.rows] != one.out[..];
                let fits = has_avx && one.rows.is_multiple_of(4);
                assert_eq!(apart, fits, "{batch} against one row");
                seen += 1;
            }
            assert_eq!(seen, 2, "{one}: batches of 3 and 6");
        }
    }
}

/// Each ISA's softmax branch, on any host, over the scores its registers
/// cover; the ones left over go through the C library's `expf`, which is
/// the host's own.
#[test]
fn every_soft_max_body_is_its_builds_answer() {
    for (file, body, lanes) in [
        (AARCH64, SoftMaxBody::Neon, 4),
        (AARCH64_I8MM, SoftMaxBody::Neon, 4),
        (X86_AVX2, SoftMaxBody::Avx2, 8),
        (X86_GENERIC, SoftMaxBody::Sse2, 4),
    ] {
        let mut seen = 0;
        for (scores, want) in soft_max_cases(file) {
            if !scores.len().is_multiple_of(lanes) {
                continue;
            }
            let mut p = scores.clone();
            let max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let inv = (1.0 / vec_soft_max_as(body, &mut p, max)) as f32;
            let got: Vec<u32> = p.iter().map(|v| (v * inv).to_bits()).collect();
            assert_eq!(got, want, "{body:?}, {} scores", scores.len());
            seen += 1;
        }
        assert!(seen >= 3, "{body:?}: {seen} cases");
    }
}

#[test]
fn soft_max_is_libggmls_on_this_host() {
    let Some(file) = host_file() else {
        return;
    };
    for (mut scores, want) in soft_max_cases(file) {
        soft_max(&mut scores, 1.0);
        let got: Vec<u32> = scores.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "{} scores", want.len());
    }
}

/// Each ISA's `ggml_silu`, on any host, over the values its registers
/// cover.
#[test]
fn every_silu_body_is_its_builds_answer() {
    for (file, body, lanes) in [
        (AARCH64, SoftMaxBody::Neon, 4),
        (AARCH64_I8MM, SoftMaxBody::Neon, 4),
        (X86_AVX2, SoftMaxBody::Avx2, 8),
        (X86_GENERIC, SoftMaxBody::Sse2, 4),
    ] {
        let mut seen = 0;
        for (x, want) in silu_cases(file) {
            let mut got = x.clone();
            vec_silu_as(body, &mut got);
            let whole = x.len() / lanes * lanes;
            let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got[..whole], want[..whole], "{body:?}, {} values", x.len());
            seen += whole;
        }
        assert!(seen >= 256, "{body:?}: {seen} values");
    }
}

/// The whole row, the values past the last group too.
#[test]
fn silu_is_libggmls_on_this_host() {
    let Some(file) = host_file() else {
        return;
    };
    for (x, want) in silu_cases(file) {
        let got: Vec<u32> = silu_row(&x).iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "{} values", want.len());
    }
}

/// `ggml_norm` as each libggml build computes it: the portable forms on
/// any host, Accelerate's on a Mac.
#[test]
fn every_norm_is_its_builds_answer() {
    type Form = fn(&[f32]) -> Vec<f32>;
    let forms: &[(&str, &str, Form)] = &[
        #[cfg(target_os = "macos")]
        ("Accelerate", AARCH64, |x| norm(x, 1e-5)),
        ("NEON", AARCH64_I8MM, |x| {
            portable_norm(SoftMaxBody::Neon, x, 1e-5)
        }),
        ("AVX2", X86_AVX2, |x| {
            portable_norm(SoftMaxBody::Avx2, x, 1e-5)
        }),
        ("SSE2", X86_GENERIC, |x| {
            portable_norm(SoftMaxBody::Sse2, x, 1e-5)
        }),
    ];
    for (name, file, form) in forms {
        for (x, want) in norm_cases(file) {
            let got: Vec<u32> = form(&x).iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, want, "{name}, {} values", x.len());
        }
    }
}
