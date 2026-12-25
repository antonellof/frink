//! The gated-activation kernels behind [`super::geglu`] and
//! [`super::swiglu`]: `gelu(gate) * up` from ggml's table, and
//! `silu(gate) * up` with one vector exponential per lane group.
//!
//! The SiLU has three vector arms, each the `ggml_v_expf` shape ggml uses on that
//! ISA (`ggml/src/ggml-cpu/vec.h`): NEON and AVX2 with FMA, and SSE2
//! with separate multiply and add, which is `MADD128` on a build without
//! `__FMA__` and the arm every x86_64 host without AVX2 runs. Each arm's
//! scalar tail is [`expf_scalar`] instantiated for the same rounding
//! (`FMA` or not), so a slice's answer does not depend on where it ends.

// The libm forms are the fallback only where no vector arm exists; every
// x86_64 host has at least SSE2.
#[cfg(not(target_arch = "x86_64"))]
use super::silu;
use crate::ggml_gelu::GeluTable;

/// `out[i] = gelu(gate[i]) * up[i]`, the GELU from ggml's f16 table
/// ([`crate::ggml_gelu`]) on every ISA, as `ggml_vec_geglu_f32` does.
pub(super) fn gelu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    GeluTable::host().map(gate, out);
    for (o, u) in out.iter_mut().zip(up) {
        *o *= u;
    }
}

/// `out[i] = silu(gate[i]) * up[i]`, same shape as [`gelu_mul`].
pub(super) fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON was detected on this CPU just above.
            unsafe { silu_mul_neon(gate, up, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were detected on this CPU just above.
            unsafe { silu_mul_avx2(gate, up, out) };
        } else {
            // SAFETY: SSE2 is part of the x86_64 baseline, so every
            // x86_64 CPU has it.
            unsafe { silu_mul_sse2(gate, up, out) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for ((o, g), u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        *o = silu(*g) * *u;
    }
}

// The `ggml_v_expf` constants (`ggml/src/ggml-cpu/vec.h`), used only by
// the vector arms below -- gated so a host with neither SIMD arm still
// compiles clean under `-D warnings`.
//
// `crate::attention` carries its own private copy of this kernel for the
// softmax. THEY ARE THE SAME ROUTINE AND SHOULD LIVE IN ONE MODULE; this
// copy exists only because that one is private to `attention` and this
// branch does not own that file. Whoever merges them: the two differ in
// exactly one way, the clamp, and the difference is load-bearing --
// see [`EXP_CLAMP`].
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod exp_consts {
    // The nine ggml_v_expf polynomial constants live in
    // `frink_core::vexp`, shared with `attention`, which had a
    // byte-identical copy. Only the clamp differs between the two, and
    // it differs on purpose: see EXP_CLAMP.
    pub use crate::vexp::*;

    /// **Clamped on BOTH sides, unlike the softmax copy in `attention`,
    /// and that is the whole difference between the two.**
    ///
    /// This kernel drops `ggml_v_expf`'s overflow branch, which is only
    /// sound while `|n| <= 126`. A softmax argument is `score - row_max`,
    /// hence never positive, so the softmax copy clamps from below alone.
    /// SiLU's argument is `-x` and can have either sign, so an upper clamp is required or a large negative
    /// input walks `bits(z) << 23` straight out of the exponent field and
    /// returns garbage rather than infinity.
    ///
    /// `87` is where clamping stops costing anything *below*: `exp(-87)`
    /// is already under `f32::MIN_POSITIVE`, and `87 · log2(e)` is
    /// `125.5`, which keeps `n` inside the fast path's range with room.
    ///
    /// Above it the clamp alone is NOT harmless, and this is the trap:
    /// the value appears as the denominator `x / (1 + exp(t))`, so a
    /// saturated `exp` divides a numerator that has no bound of its own.
    /// At `x = -1e30` the true `t` is infinite and the answer is `-0`,
    /// while `x / (1 + exp(87))` is `-1.6e-8` -- a real number where there
    /// should be nothing. So the vector arms do not merely clamp on the
    /// high side, they *select*: `t >= EXP_CLAMP` yields zero. That is
    /// exact to within `1.5e-37`, because `t >= 87` only happens where the
    /// activation itself has collapsed (`x <= -87`) and it collapses far faster than `|x|` grows.
    pub const EXP_CLAMP: f32 = 87.0;
}
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use exp_consts::*;

/// `exp(x)` for four lanes: ARM optimized-routines' `expf`, the shape
/// llama.cpp vendors as `ggml_v_expf`. Accurate to under an ulp.
///
/// `z = fma(x, log2(e), 0x1.8p23)` rounds `x·log2(e)` to an integer `n`
/// and leaves it in the low mantissa bits of `z`, so `bits(z) << 23` is
/// the exponent field of `2^n`. `b = x - n·ln2_hi - n·ln2_lo` is the
/// reduced argument in `[-ln2/2, ln2/2]`, and the degree-5 polynomial
/// evaluates `e^b - 1` there.
///
/// The input is clamped to `±EXP_CLAMP` first, which is what lets the
/// overflow branch of the original be dropped; read [`EXP_CLAMP`] before
/// widening it.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn expf_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let x = vminq_f32(
        vmaxq_f32(x, vdupq_n_f32(-EXP_CLAMP)),
        vdupq_n_f32(EXP_CLAMP),
    );
    let r = vdupq_n_f32(EXP_SHIFT);
    let z = vfmaq_f32(r, x, vdupq_n_f32(EXP_LOG2E));
    let n = vsubq_f32(z, r);
    // `b = x - n*ln2_hi - n*ln2_lo`; `vfmsq_f32(a, b, c) == a - b*c`.
    let b = vfmsq_f32(
        vfmsq_f32(x, n, vdupq_n_f32(EXP_LN2_HI)),
        n,
        vdupq_n_f32(EXP_LN2_LO),
    );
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

/// `a·b + c` rounded the way the vector arm it twins rounds it: once,
/// as the FMA that NEON and AVX2 use (`FMA = true`), or twice, as SSE2's
/// separate multiply and add (`FMA = false`, ggml's `MADD128` without
/// `__FMA__`).
///
/// One routine for both, so the two scalar twins cannot drift apart in
/// anything but the rounding the const names (ADR 0004). `mul_add` with
/// `FMA = false` would not be a choice of rounding but a libm call on a
/// CPU without FMA, which is the CPU the SSE2 arm is for.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
fn madd<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// One-lane [`expf_neon`] / [`expf_avx2`] (`FMA = true`) or
/// [`expf_sse2`] (`FMA = false`), op for op, so a kernel's scalar tail
/// computes the same bits as its vector body.
///
/// A libm `expf` here instead would make the answer depend on where the
/// slice happens to end, and prefill and decode do not end in the same
/// place. [`madd`] rounds as the vector arm's lane-wise multiply-add
/// does, so this is equality and not approximation --
/// `parallel_gated_activations_are_bit_identical_to_the_serial_form`
/// asserts it for the arm the host dispatches to, and
/// `the_sse2_arm_is_bit_identical_to_its_scalar_twin` for SSE2 on every
/// x86_64 host.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn expf_scalar<const FMA: bool>(x: f32) -> f32 {
    let x = x.clamp(-EXP_CLAMP, EXP_CLAMP);
    let z = madd::<FMA>(x, EXP_LOG2E, EXP_SHIFT);
    let n = z - EXP_SHIFT;
    // `x - n·ln2_hi - n·ln2_lo`, each step `c - a·b`: `fnmadd` on AVX2,
    // `vfmsq_f32` on NEON, `NMADD128` on SSE2. `-(n)·b` is exactly
    // `-(n·b)`, so `madd(-n, b, c)` is that in either rounding.
    let b = madd::<FMA>(-n, EXP_LN2_LO, madd::<FMA>(-n, EXP_LN2_HI, x));
    let k = f32::from_bits((z.to_bits() << 23).wrapping_add(1.0f32.to_bits()));
    let u = b * b;
    let j = madd::<FMA>(
        madd::<FMA>(
            madd::<FMA>(EXP_C4, b, EXP_C3),
            u,
            madd::<FMA>(EXP_C2, b, EXP_C1),
        ),
        u,
        EXP_C0 * b,
    );
    madd::<FMA>(j, k, k)
}

/// AVX2 sibling of [`expf_neon`]: same constants, same polynomial, same
/// two-sided clamp, eight lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn expf_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-EXP_CLAMP)),
        _mm256_set1_ps(EXP_CLAMP),
    );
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

/// `x / (1 + exp(t))`, with the saturating branch [`EXP_CLAMP`] describes:
/// once `t` reaches the clamp the true quotient is below `1.5e-37`, and
/// returning it rather than dividing by a saturated exponential is what
/// keeps a large negative input from producing a real number.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn gate_by_exp_scalar<const FMA: bool>(x: f32, t: f32) -> f32 {
    if t >= EXP_CLAMP {
        0.0
    } else {
        x / (1.0 + expf_scalar::<FMA>(t))
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silu_mul_neon(gate: &[f32], up: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = out.len();
    let nv = n & !3;
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    let sat = vdupq_n_f32(EXP_CLAMP);
    let mut i = 0;
    while i < nv {
        let g = vld1q_f32(gate.as_ptr().add(i));
        let t = vnegq_f32(g);
        let y = vdivq_f32(g, vaddq_f32(one, expf_neon(t)));
        let y = vbslq_f32(vcgeq_f32(t, sat), zero, y);
        vst1q_f32(
            out.as_mut_ptr().add(i),
            vmulq_f32(y, vld1q_f32(up.as_ptr().add(i))),
        );
        i += 4;
    }
    for j in nv..n {
        let g = *gate.get_unchecked(j);
        *out.get_unchecked_mut(j) = gate_by_exp_scalar::<true>(g, -g) * *up.get_unchecked(j);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let nv = n & !7;
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let neg = _mm256_set1_ps(-0.0);
    let sat = _mm256_set1_ps(EXP_CLAMP);
    let mut i = 0;
    while i < nv {
        let g = _mm256_loadu_ps(gate.as_ptr().add(i));
        // `-g` as a sign flip, so `-0.0` negates to `0.0` exactly as
        // NEON's `vnegq_f32` does and the two arms cannot disagree there.
        let t = _mm256_xor_ps(g, neg);
        let y = _mm256_div_ps(g, _mm256_add_ps(one, expf_avx2(t)));
        let y = _mm256_blendv_ps(y, zero, _mm256_cmp_ps::<_CMP_GE_OQ>(t, sat));
        _mm256_storeu_ps(
            out.as_mut_ptr().add(i),
            _mm256_mul_ps(y, _mm256_loadu_ps(up.as_ptr().add(i))),
        );
        i += 8;
    }
    for j in nv..n {
        let g = *gate.get_unchecked(j);
        *out.get_unchecked_mut(j) = gate_by_exp_scalar::<true>(g, -g) * *up.get_unchecked(j);
    }
}

/// SSE2 sibling of [`expf_avx2`], four lanes, and ggml's own x86 arm for
/// a build without AVX2 (`ggml_v_expf(__m128)`, `vec.h`): the same
/// constants and polynomial, with each multiply-add a separate multiply
/// and add as ggml's `MADD128` / `NMADD128` are when `__FMA__` is unset.
/// Its scalar twin is [`expf_scalar::<false>`](expf_scalar).
///
/// The one departure from ggml is the one every arm here makes: the
/// two-sided clamp in place of the overflow branch, for the reason
/// [`EXP_CLAMP`] gives.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn expf_sse2(x: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    // `a·b + c` and `c - a·b`, each rounded twice, as `MADD128` and
    // `NMADD128` are without `__FMA__`.
    let madd = |a, b, c| _mm_add_ps(_mm_mul_ps(a, b), c);
    let nmadd = |a, b, c| _mm_sub_ps(c, _mm_mul_ps(a, b));
    let x = _mm_min_ps(
        _mm_max_ps(x, _mm_set1_ps(-EXP_CLAMP)),
        _mm_set1_ps(EXP_CLAMP),
    );
    let r = _mm_set1_ps(EXP_SHIFT);
    let z = madd(x, _mm_set1_ps(EXP_LOG2E), r);
    let n = _mm_sub_ps(z, r);
    let b = nmadd(
        n,
        _mm_set1_ps(EXP_LN2_LO),
        nmadd(n, _mm_set1_ps(EXP_LN2_HI), x),
    );
    let e = _mm_slli_epi32::<23>(_mm_castps_si128(z));
    let k = _mm_castsi128_ps(_mm_add_epi32(e, _mm_castps_si128(_mm_set1_ps(1.0))));
    let u = _mm_mul_ps(b, b);
    let j = madd(
        madd(
            madd(_mm_set1_ps(EXP_C4), b, _mm_set1_ps(EXP_C3)),
            u,
            madd(_mm_set1_ps(EXP_C2), b, _mm_set1_ps(EXP_C1)),
        ),
        u,
        _mm_mul_ps(_mm_set1_ps(EXP_C0), b),
    );
    madd(j, k, k)
}

/// [`silu_mul_avx2`] for a CPU without AVX2; the SSE2 loop of ggml's
/// `ggml_vec_swiglu_f32`, with the clamp and the select of the other
/// arms here.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn silu_mul_sse2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let nv = n & !3;
    let one = _mm_set1_ps(1.0);
    let neg = _mm_set1_ps(-0.0);
    let sat = _mm_set1_ps(EXP_CLAMP);
    let mut i = 0;
    while i < nv {
        let g = _mm_loadu_ps(gate.as_ptr().add(i));
        // A sign flip, as in the AVX2 arm, so `-0.0` negates to `0.0`.
        let t = _mm_xor_ps(g, neg);
        let y = _mm_div_ps(g, _mm_add_ps(one, expf_sse2(t)));
        let y = _mm_andnot_ps(_mm_cmpge_ps(t, sat), y);
        _mm_storeu_ps(
            out.as_mut_ptr().add(i),
            _mm_mul_ps(y, _mm_loadu_ps(up.as_ptr().add(i))),
        );
        i += 4;
    }
    for j in nv..n {
        let g = *gate.get_unchecked(j);
        *out.get_unchecked_mut(j) = gate_by_exp_scalar::<false>(g, -g) * *up.get_unchecked(j);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{geglu, silu, swiglu, GATED_PAR_MIN};
    use super::*;

    /// `out = act(gate) * up` over a slice: one arm of [`silu_mul`].
    type Kernel = fn(&[f32], &[f32], &mut [f32]);

    /// Every SiLU arm this host can run: the dispatched one, and on x86_64
    /// the SSE2 one as well. SSE2 is in every x86_64 CPU, so an AVX2 CI
    /// runner still checks the arm a host without AVX2 dispatches to
    /// (#733), not only the one it would pick itself.
    fn arms() -> Vec<(&'static str, Kernel)> {
        #[allow(unused_mut)]
        let mut arms: Vec<(&'static str, Kernel)> = vec![("dispatched", silu_mul)];
        #[cfg(target_arch = "x86_64")]
        {
            fn silu_sse2(g: &[f32], u: &[f32], o: &mut [f32]) {
                // SAFETY: SSE2 is part of the x86_64 baseline.
                unsafe { silu_mul_sse2(g, u, o) }
            }
            arms.push(("sse2", silu_sse2));
        }
        arms
    }

    /// Each arm's vector body against its own scalar tail, bit for bit:
    /// the whole slice through the kernel, then every element alone, which
    /// puts each one through [`gate_by_exp_scalar`] with the arm's
    /// rounding. For SSE2 this is the `unsafe` kernel tested against its
    /// scalar twin ([`expf_scalar::<false>`](expf_scalar)), and it runs on
    /// every x86_64 host whatever it dispatches to.
    ///
    /// The inputs cross every branch: both saturating sides of the clamp,
    /// signed zeros, the `t >= EXP_CLAMP` select (`x <= -87`), and a
    /// smooth sweep in between, with a length that leaves a ragged tail.
    #[test]
    fn every_arm_is_bit_identical_to_its_scalar_twin() {
        let mut gate: Vec<f32> = vec![
            -1e30, -1e10, -1000.0, -120.0, -88.0, -87.0, -86.9, -12.0, -10.0, -9.99, -0.0, 0.0,
            1e-40, 9.99, 10.0, 20.0, 86.9, 87.0, 88.0, 1e30,
        ];
        gate.extend((0..4099).map(|i| ((i as f32) * 0.0037 - 4.0).sin() * 12.0));
        let up: Vec<f32> = (0..gate.len())
            .map(|i| ((i as f32) * 0.0041 + 1.0).cos() * 2.5)
            .collect();
        assert_ne!(gate.len() % 4, 0, "the sweep must leave a scalar tail");
        for (arm, k) in arms() {
            let mut whole = vec![0f32; gate.len()];
            k(&gate, &up, &mut whole);
            for (i, w) in whole.iter().enumerate() {
                let mut one = [0f32; 1];
                k(&gate[i..i + 1], &up[i..i + 1], &mut one);
                assert_eq!(
                    w.to_bits(),
                    one[0].to_bits(),
                    "{arm} at gate {}: vector {w:e} vs scalar twin {:e}",
                    gate[i],
                    one[0]
                );
            }
        }
    }

    /// Decode and prefill must compute the same bits from the same
    /// weights. Decode runs one row through the serial arm, prefill runs
    /// `batch x ffn_dim` through the Rayon arm, and the vector kernel sees
    /// a different tail split in each -- so the claim is not "chunking is
    /// elementwise, therefore fine", it is that the kernel's own vector
    /// and scalar-tail paths agree everywhere the split can fall.
    ///
    /// The reference is the kernel applied to one element at a time, which
    /// puts every lane through the scalar tail. It is deliberately NOT
    /// `silu(g) * u`: the scalar [`silu`] keeps libm and is
    /// still the reference for the CUDA and Metal ports and for `kda` /
    /// `gdn`, while this kernel runs the vector exponential. The distance
    /// between them is what the accuracy test below measures.
    #[test]
    fn parallel_gated_activations_are_bit_identical_to_the_serial_form() {
        // Straddle GATED_PAR_MIN so both arms are covered, and use a
        // length that is not a multiple of the chunk size or of a vector
        // width. Elementwise with no reduction, so "close enough" is not
        // the bar: every bit must match, or prefill and decode disagree
        // on the same model.
        for n in [7usize, GATED_PAR_MIN - 1, GATED_PAR_MIN, 300_007] {
            let gate: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.0037 - 4.0).sin() * 6.0)
                .collect();
            let up: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.0041 + 1.0).cos() * 2.5)
                .collect();

            let one_at_a_time = |f: fn(&[f32], &[f32], &mut [f32])| -> Vec<f32> {
                let mut out = vec![0f32; n];
                for i in 0..n {
                    f(&gate[i..i + 1], &up[i..i + 1], &mut out[i..i + 1]);
                }
                out
            };
            assert_eq!(
                swiglu(&gate, &up),
                one_at_a_time(silu_mul),
                "swiglu at n = {n}"
            );
            assert_eq!(
                geglu(&gate, &up),
                one_at_a_time(gelu_mul),
                "geglu at n = {n}"
            );
        }
    }

    /// The bar for replacing a libm call in a hot loop is not "the output
    /// did not change" -- it did change -- but "the output is no less
    /// accurate than what it replaced", against an `f64` reference.
    ///
    /// Two metrics: the error scaled by `|x|`, which is what it adds to the
    /// sum it feeds, and the error scaled by `|silu(x)|`, which says whether
    /// the number itself is right. No arm may lose more than 0.1% of a
    /// value, and the first may not slip by more than a quarter. (GELU was
    /// held to this too until #969; it is ggml's table now, whose accuracy
    /// is f16's by design.)
    #[test]
    fn swiglu_is_no_less_accurate_than_the_libm_form_it_replaces() {
        let xs: Vec<f32> = (-120_000i32..=120_000).map(|i| i as f32 * 0.001).collect();
        for (arm, kernel) in arms() {
            // The whole sweep at once, so every sample but the ragged last
            // one goes through the vector body.
            let mut vector = vec![0f32; xs.len()];
            kernel(&xs, &vec![1.0; xs.len()], &mut vector);
            let (mut v_abs, mut l_abs) = (0f64, 0f64);
            for (&x, &y) in xs.iter().zip(&vector) {
                let want = silu_f64(x);
                let (v, l) = (f64::from(y) - want, f64::from(silu(x)) - want);
                let scale = f64::from(x).abs().max(1e-30);
                v_abs = v_abs.max(v.abs() / scale);
                l_abs = l_abs.max(l.abs() / scale);
                // Below 1e-30 the value cannot change any f32 sum.
                assert!(
                    want.abs() < 1e-30 || v.abs() / want.abs() <= 1e-3,
                    "{arm} silu({x}) = {y:e}, want {want:e}"
                );
            }
            assert!(
                v_abs <= l_abs * 1.25,
                "{arm} contributes more absolute error than the form it \
                 replaces: {v_abs:e} vs {l_abs:e}"
            );
        }
    }

    fn silu_f64(x: f32) -> f64 {
        let x = f64::from(x);
        x / (1.0 + (-x).exp())
    }

    /// The clamp is only free where [`EXP_CLAMP`] says it is, and the
    /// saturating select is what makes the high side true.
    ///
    /// Without it a large negative input walks `bits(z) << 23` out of the
    /// exponent field, or -- worse, because it looks like an answer --
    /// divides an unbounded numerator by a saturated exponential and
    /// returns `-1.6e-8` for `silu(-1e30)`, which should be `-0`. The
    /// tolerance is absolute rather than relative because everything here
    /// is either exactly the input or smaller than any `f32` sum can
    /// notice.
    #[test]
    fn the_two_sided_clamp_leaves_the_saturating_tails_correct() {
        for x in [
            -1e30f32, -1e10, -1000.0, -120.0, -88.0, -12.0, -10.0, 10.0, 12.0, 20.0, 120.0, 1000.0,
            1e30,
        ] {
            for (arm, kernel) in arms() {
                // Nine copies, so element 0 goes through the vector body of
                // every arm (eight lanes on AVX2); a single element would
                // only ever reach the scalar tail.
                let mut s = [0f32; 9];
                kernel(&[x; 9], &[1.0; 9], &mut s);
                let want = silu_f64(x);
                assert!(
                    (f64::from(s[0]) - want).abs() <= 1e-30 + 1e-6 * want.abs(),
                    "{arm} silu({x}) = {} want {want:e}",
                    s[0]
                );
                if x >= 20.0 {
                    assert_eq!(s[0], x, "{arm} silu should saturate to the identity at {x}");
                }
            }
        }
    }
}
