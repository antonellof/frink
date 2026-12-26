//! The row softmax of the blocked prefill, on `ggml_v_expf`.

#[cfg(target_arch = "x86_64")]
use super::vec_ops::hsum256_ps;

/// In-place row softmax for the blocked prefill kernel: `x[i]` becomes
/// `exp(x[i] - max(x))` and the sum of those exponentials is returned,
/// so the caller divides once at the end instead of normalising per
/// position.
///
/// This is the third pass of the blocked form, and on small models it
/// was the expensive one. `pass 1` and `pass 3` are register-tiled
/// GEMMs; this pass was a **scalar `f32::exp` per (query, KV position)**,
/// i.e. one libm `expf` call for every score the GEMM had just produced
/// four-at-a-time. At `pp512` a single layer of a 32-head model issues
/// `512 × 32 × ~256 ≈ 4.2 M` of them.
///
/// llama.cpp does not pay that: `ggml_vec_soft_max_f32`
/// (`ggml/src/ggml-cpu/vec.cpp`) exponentiates a whole row through
/// `ggml_v_expf` (`ggml/src/ggml-cpu/vec.h`), which is ARM's
/// optimized-routines `expf` rewritten over a vector register. This is
/// that same routine; see [`expf_neon`] for the derivation.
///
/// **This changes CPU prefill numerics**, and deliberately: the
/// polynomial is not libm's `expf` to the last bit, and the vector
/// accumulator reassociates the sum. On a near-tie that is enough to
/// move a greedy argmax, so a CPU generation is not token-identical to
/// what the scalar form produced. It is not *less* accurate -- the
/// probabilities land at the same handful of ulps and the normaliser
/// lands closer to the truth, which
/// `the_vectorised_softmax_is_no_less_accurate_than_the_scalar_one`
/// measures against an `f64` reference.
///
/// The reduction order of the max is irrelevant (max is associative and
/// the scores are finite). Both the kernel and the row-at-a-time
/// reference it is pinned against call this one function, which is what
/// keeps `position_outer_prefill_is_bit_identical_to_the_query_outer_form`
/// an equality test rather than a tolerance;
/// `vectorised_softmax_row_matches_the_scalar_libm_form` is what checks
/// this function against `f32::exp` itself.
#[inline]
pub(super) fn softmax_row_exp_sum(x: &mut [f32]) -> f32 {
    if x.is_empty() {
        // A zero-width visible range (`window == 0`) leaves the caller's
        // accumulator at zero and skips the normalisation, which is what
        // the scalar form did too: `l` never left `0.0`.
        return 0.0;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: the feature is present; it stays inside `x`.
            return unsafe { softmax_row_exp_sum_neon(x) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the features are present; it stays inside `x`.
            return unsafe { softmax_row_exp_sum_avx2(x) };
        }
    }
    softmax_row_exp_sum_scalar(x)
}

/// Scalar `softmax_row_exp_sum` for hosts with neither NEON nor AVX2 --
/// and the shape the SIMD arms are tested against.
pub(super) fn softmax_row_exp_sum_scalar(x: &mut [f32]) -> f32 {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &s| a.max(s));
    let mut l = 0f32;
    for s in x.iter_mut() {
        *s = (*s - m).exp();
        l += *s;
    }
    l
}

/// `exp(x)` for four lanes at once: ARM optimized-routines' `expf` in
/// the shape llama.cpp vendors as `ggml_v_expf`
/// (`ggml/src/ggml-cpu/vec.h`, the `__ARM_NEON` arm).
///
/// `z = fma(x, log2(e), 0x1.8p23)` rounds `x·log2(e)` to an integer `n`
/// by the round-to-nearest of the add itself, and leaves that integer in
/// the low mantissa bits of `z`, so `bits(z) << 23` is exactly the
/// exponent field of `2^n` -- one shift instead of a conversion and a
/// scalb. `b = x - n·ln2_hi - n·ln2_lo` is the reduced argument in
/// `[-ln2/2, ln2/2]` (split so the product is exact in `f32`), and the
/// degree-5 minimax polynomial evaluates `e^b - 1` there. The result is
/// `2^n · (1 + j)`, accurate to under an ulp.
///
/// **The overflow branch of the original is dropped, and the clamp is
/// what makes that sound.** llama.cpp keeps a slow path for `|n| > 126`
/// because `ggml_v_expf` is a general `expf`. Here every argument is
/// `score - row_max`, hence `<= 0`, and `exp` of anything below about
/// `-87.3` is already smaller than the smallest normal `f32` -- so
/// clamping the input at `-87` changes no representable output (the row
/// max itself contributes `exp(0) == 1.0` exactly, so a clamped term is
/// at most `1.6e-38` of the sum) while pinning `n` to `[-125.5, 0]`,
/// where the fast path is the only path.
/// [`expf_neon`] over a slice four lanes at a time, for the tests that
/// hold the tiled kernel's lane-by-lane `ggml_v_expf` to it.
///
/// # Safety
/// The CPU has NEON (baseline on aarch64); `x.len()` is a multiple of 4.
#[cfg(all(test, target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn expf_neon_lanes(x: &mut [f32]) {
    use std::arch::aarch64::*;
    assert!(x.len().is_multiple_of(4));
    for lanes in x.as_chunks_mut::<4>().0 {
        // SAFETY: `lanes` is four f32 wide.
        unsafe { vst1q_f32(lanes.as_mut_ptr(), expf_neon(vld1q_f32(lanes.as_ptr()))) };
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn expf_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let x = vmaxq_f32(x, vdupq_n_f32(EXP_MIN_ARG));
    let r = vdupq_n_f32(EXP_SHIFT);
    let z = vfmaq_f32(r, x, vdupq_n_f32(EXP_LOG2E));
    let n = vsubq_f32(z, r);
    // `b = x - n*ln2_hi - n*ln2_lo`; `vfmsq_f32(a, b, c) == a - b*c`.
    let b = vfmsq_f32(
        vfmsq_f32(x, n, vdupq_n_f32(EXP_LN2_HI)),
        n,
        vdupq_n_f32(EXP_LN2_LO),
    );
    // `2^n`, built by dropping `n` into the exponent field. The add
    // wraps for negative `n`, which is exactly the intended borrow.
    let e = vshlq_n_u32::<23>(vreinterpretq_u32_f32(z));
    let k = vreinterpretq_f32_u32(vaddq_u32(e, vreinterpretq_u32_f32(vdupq_n_f32(1.0))));
    let u = vmulq_f32(b, b);
    let j = vfmaq_f32(
        vmulq_f32(vdupq_n_f32(EXP_C0), b),
        vfmaq_f32(
            vfmaq_f32(vdupq_n_f32(EXP_C1), vdupq_n_f32(EXP_C2), b),
            vfmaq_f32(vdupq_n_f32(EXP_C3), vdupq_n_f32(EXP_C4), b),
            u,
        ),
        u,
    );
    vfmaq_f32(k, j, k)
}

/// AVX2 sibling of [`expf_neon`]: same constants, same polynomial, same
/// clamp, eight lanes (`ggml_v_expf`'s `__AVX2__ && __FMA__` arm).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn expf_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(x, _mm256_set1_ps(EXP_MIN_ARG));
    let r = _mm256_set1_ps(EXP_SHIFT);
    let z = _mm256_fmadd_ps(x, _mm256_set1_ps(EXP_LOG2E), r);
    let n = _mm256_sub_ps(z, r);
    let b = _mm256_fnmadd_ps(
        n,
        _mm256_set1_ps(EXP_LN2_LO),
        _mm256_fnmadd_ps(n, _mm256_set1_ps(EXP_LN2_HI), x),
    );
    let e = _mm256_slli_epi32::<23>(_mm256_castps_si256(z));
    let k = _mm256_castsi256_ps(_mm256_add_epi32(
        e,
        _mm256_castps_si256(_mm256_set1_ps(1.0)),
    ));
    let u = _mm256_mul_ps(b, b);
    let j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(
            _mm256_fmadd_ps(_mm256_set1_ps(EXP_C4), b, _mm256_set1_ps(EXP_C3)),
            u,
            _mm256_fmadd_ps(_mm256_set1_ps(EXP_C2), b, _mm256_set1_ps(EXP_C1)),
        ),
        u,
        _mm256_mul_ps(_mm256_set1_ps(EXP_C0), b),
    );
    _mm256_fmadd_ps(j, k, k)
}

// The `ggml_v_expf` constants, shared by both vector arms and used by
// neither scalar path -- gated so a host with no SIMD arm at all still
// compiles clean under `-D warnings`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod exp_consts {
    // Shared with `matmul`, which had a byte-identical copy of these
    // nine. Only EXP_MIN_ARG below is ours: a softmax argument is
    // always <= 0, so this clamps below only, where `matmul` must also
    // select zero above because its argument is an unbounded
    // denominator.
    pub use crate::vexp::*;

    /// Below this the exponential is smaller than `f32::MIN_POSITIVE`, so
    /// clamping here costs nothing and keeps `n` inside the fast path.
    pub const EXP_MIN_ARG: f32 = -87.0;
}
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use exp_consts::*;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn softmax_row_exp_sum_neon(x: &mut [f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    let p = x.as_mut_ptr();
    let nv = n & !3;

    let mut mv = vdupq_n_f32(f32::NEG_INFINITY);
    let mut i = 0;
    while i < nv {
        mv = vmaxq_f32(mv, vld1q_f32(p.add(i)));
        i += 4;
    }
    let mut m = if nv == 0 {
        f32::NEG_INFINITY
    } else {
        vmaxvq_f32(mv)
    };
    for j in nv..n {
        m = m.max(*p.add(j));
    }

    let mvec = vdupq_n_f32(m);
    let mut sv = vdupq_n_f32(0.0);
    let mut i = 0;
    while i < nv {
        let e = expf_neon(vsubq_f32(vld1q_f32(p.add(i)), mvec));
        vst1q_f32(p.add(i), e);
        sv = vaddq_f32(sv, e);
        i += 4;
    }
    let mut l = vaddvq_f32(sv);
    if nv < n {
        // The tail goes through the same approximation rather than
        // `f32::exp`, so a row's values do not change character at the
        // width boundary. Padding lanes hold `0.0`; they are exponentiated
        // and then simply not read.
        let mut buf = [0f32; 4];
        for (j, slot) in (nv..n).zip(buf.iter_mut()) {
            *slot = *p.add(j) - m;
        }
        vst1q_f32(buf.as_mut_ptr(), expf_neon(vld1q_f32(buf.as_ptr())));
        for (j, &e) in (nv..n).zip(buf.iter()) {
            *p.add(j) = e;
            l += e;
        }
    }
    l
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn softmax_row_exp_sum_avx2(x: &mut [f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let p = x.as_mut_ptr();
    let nv = n & !7;

    let mut mv = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0;
    while i < nv {
        mv = _mm256_max_ps(mv, _mm256_loadu_ps(p.add(i)));
        i += 8;
    }
    let mut m = if nv == 0 {
        f32::NEG_INFINITY
    } else {
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), mv);
        lanes.iter().fold(f32::NEG_INFINITY, |a, &s| a.max(s))
    };
    for j in nv..n {
        m = m.max(*p.add(j));
    }

    let mvec = _mm256_set1_ps(m);
    let mut sv = _mm256_setzero_ps();
    let mut i = 0;
    while i < nv {
        let e = expf_avx2(_mm256_sub_ps(_mm256_loadu_ps(p.add(i)), mvec));
        _mm256_storeu_ps(p.add(i), e);
        sv = _mm256_add_ps(sv, e);
        i += 8;
    }
    let mut l = hsum256_ps(sv);
    if nv < n {
        let mut buf = [0f32; 8];
        for (j, slot) in (nv..n).zip(buf.iter_mut()) {
            *slot = *p.add(j) - m;
        }
        _mm256_storeu_ps(buf.as_mut_ptr(), expf_avx2(_mm256_loadu_ps(buf.as_ptr())));
        for (j, &e) in (nv..n).zip(buf.iter()) {
            *p.add(j) = e;
            l += e;
        }
    }
    l
}
