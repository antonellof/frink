//! `erff`, and the erf GELU ggml builds on it.
//!
//! ggml's CPU `geglu_erf` is `0.5f * x * (1.0f + erff(x * SQRT_2_INV)) *
//! g` (`ggml-cpu/vec.h:1644-1649`), calling the C library's `erff`, and
//! Rust's standard library has no `erf`. This is musl's `erff`
//! (`src/math/erff.c`), itself FreeBSD's `s_erff.c`, transcribed
//! operation for operation in `f32`: the same rational approximations
//! over the same four ranges, so it agrees with a libm `erff` to the
//! last bit or two (glibc's and Apple's are within an ulp of the true
//! value too). The polynomial coefficients are the C source's
//! literals.
//!
//! ```text
//! Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//!
//! Developed at SunPro, a Sun Microsystems, Inc. business.
//! Permission to use, copy, modify, and distribute this
//! software is freely granted, provided that this notice
//! is preserved.
//! ```
//!
//! (Conversion to float by Ian Lance Taylor, Cygnus Support.) The notice
//! is repeated in `docs/THIRD_PARTY_NOTICES.md`.

#![allow(clippy::excessive_precision)]

const ERX: f32 = 8.4506291151e-01;
// erf on [0, 0.84375]
const EFX8: f32 = 1.0270333290e+00;
const PP0: f32 = 1.2837916613e-01;
const PP1: f32 = -3.2504209876e-01;
const PP2: f32 = -2.8481749818e-02;
const PP3: f32 = -5.7702702470e-03;
const PP4: f32 = -2.3763017452e-05;
const QQ1: f32 = 3.9791721106e-01;
const QQ2: f32 = 6.5022252500e-02;
const QQ3: f32 = 5.0813062117e-03;
const QQ4: f32 = 1.3249473704e-04;
const QQ5: f32 = -3.9602282413e-06;
// erf on [0.84375, 1.25]
const PA0: f32 = -2.3621185683e-03;
const PA1: f32 = 4.1485610604e-01;
const PA2: f32 = -3.7220788002e-01;
const PA3: f32 = 3.1834661961e-01;
const PA4: f32 = -1.1089469492e-01;
const PA5: f32 = 3.5478305072e-02;
const PA6: f32 = -2.1663755178e-03;
const QA1: f32 = 1.0642088205e-01;
const QA2: f32 = 5.4039794207e-01;
const QA3: f32 = 7.1828655899e-02;
const QA4: f32 = 1.2617121637e-01;
const QA5: f32 = 1.3637083583e-02;
const QA6: f32 = 1.1984500103e-02;
// erfc on [1.25, 1/0.35]
const RA0: f32 = -9.8649440333e-03;
const RA1: f32 = -6.9385856390e-01;
const RA2: f32 = -1.0558626175e+01;
const RA3: f32 = -6.2375331879e+01;
const RA4: f32 = -1.6239666748e+02;
const RA5: f32 = -1.8460508728e+02;
const RA6: f32 = -8.1287437439e+01;
const RA7: f32 = -9.8143291473e+00;
const SA1: f32 = 1.9651271820e+01;
const SA2: f32 = 1.3765776062e+02;
const SA3: f32 = 4.3456588745e+02;
const SA4: f32 = 6.4538726807e+02;
const SA5: f32 = 4.2900814819e+02;
const SA6: f32 = 1.0863500214e+02;
const SA7: f32 = 6.5702495575e+00;
const SA8: f32 = -6.0424413532e-02;
// erfc on [1/0.35, 28]
const RB0: f32 = -9.8649431020e-03;
const RB1: f32 = -7.9928326607e-01;
const RB2: f32 = -1.7757955551e+01;
const RB3: f32 = -1.6063638306e+02;
const RB4: f32 = -6.3756646729e+02;
const RB5: f32 = -1.0250950928e+03;
const RB6: f32 = -4.8351919556e+02;
const SB1: f32 = 3.0338060379e+01;
const SB2: f32 = 3.2579251099e+02;
const SB3: f32 = 1.5367296143e+03;
const SB4: f32 = 3.1998581543e+03;
const SB5: f32 = 2.5530502930e+03;
const SB6: f32 = 4.7452853394e+02;
const SB7: f32 = -2.2440952301e+01;

/// `erfc1`: erfc on `|x|` in [0.84375, 1.25].
fn erfc1(x: f32) -> f32 {
    let s = x.abs() - 1.0;
    let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
    let q = 1.0 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
    1.0 - ERX - p / q
}

/// `erfc2`: erfc on `|x|` in [0.84375, 28), `ix` the magnitude's bits.
fn erfc2(ix: u32, x: f32) -> f32 {
    if ix < 0x3fa0_0000 {
        return erfc1(x);
    }
    let x = x.abs();
    let s = 1.0 / (x * x);
    let (r, big_s) = if ix < 0x4036_db6d {
        (
            RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7)))))),
            1.0 + s
                * (SA1
                    + s * (SA2
                        + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8))))))),
        )
    } else {
        (
            RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6))))),
            1.0 + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7)))))),
        )
    };
    // The high bits of `x` alone, so `z * z` is exact.
    let z = f32::from_bits(x.to_bits() & 0xffff_e000);
    (-z * z - 0.5625).exp() * ((z - x) * (z + x) + r / big_s).exp() / x
}

/// musl's `erff`.
pub fn erff(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = bits >> 31 != 0;
    let ix = bits & 0x7fff_ffff;
    if ix >= 0x7f80_0000 {
        // erf(nan) = nan, erf(+-inf) = +-1.
        return (1 - 2 * sign as i32) as f32 + 1.0 / x;
    }
    if ix < 0x3f58_0000 {
        // |x| < 0.84375
        if ix < 0x3180_0000 {
            // |x| < 2**-28: avoid underflow.
            return 0.125 * (8.0 * x + EFX8 * x);
        }
        let z = x * x;
        let r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        let s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        return x + x * (r / s);
    }
    let y = if ix < 0x40c0_0000 {
        // |x| < 6
        1.0 - erfc2(ix, x)
    } else {
        1.0 - f32::from_bits(0x0380_0000) // 0x1p-120f
    };
    if sign {
        -y
    } else {
        y
    }
}

/// musl's `erfcf`, for the positive arguments [`gelu_erf`] has.
fn erfcf_positive(x: f32) -> f32 {
    debug_assert!(x >= 0.84375 || x.is_nan());
    let ix = x.to_bits();
    if ix >= 0x7f80_0000 {
        // erfc(nan) = nan, erfc(inf) = 0.
        return 1.0 / x;
    }
    if ix < 0x41e0_0000 {
        // x < 28
        return erfc2(ix, x);
    }
    0.0
}

/// ggml's erf GELU (`ggml_gelu_erf_f32`, `ggml-cpu/vec.h:1014-1019`):
/// `0.5 x (1 + erff(x / sqrt 2))`, with the multiplication by
/// `SQRT_2_INV` ggml writes, and below -5.5, where that sum cancels to 0,
/// `0.5 x erfcf(-x / sqrt 2)`.
#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    const SQRT_2_INV: f32 = std::f32::consts::FRAC_1_SQRT_2;
    if x < -5.5 {
        return 0.5 * x * erfcf_positive(-x * SQRT_2_INV);
    }
    0.5 * x * (1.0 + erff(x * SQRT_2_INV))
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        // The platform libm's, which ggml calls. Present on every host
        // Rust's std links against.
        #[link_name = "erff"]
        fn libm_erff(x: f32) -> f32;
        #[link_name = "erfcf"]
        fn libm_erfcf(x: f32) -> f32;
    }

    /// The tail ggml takes from `erfcf`, against the platform's, out to
    /// where it underflows. The sum it replaces is 0 from about -5.54.
    ///
    /// Sabotage: drop the `x < -5.5` branch.
    #[test]
    fn gelu_erf_keeps_its_far_tail() {
        let mut x = -5.6f32;
        while x > -13.0 {
            // SAFETY: `erfcf` is a pure libm function of one f32.
            let want = 0.5 * x * unsafe { libm_erfcf(-x * std::f32::consts::FRAC_1_SQRT_2) };
            let got = gelu_erf(x);
            assert!(got < 0.0, "gelu_erf({x}) = {got}");
            assert!(
                (got - want).abs() <= want.abs() * 1e-6,
                "{x}: {got} vs {want}"
            );
            x -= 0.0137;
        }
        assert_eq!(gelu_erf(-60.0), 0.0);
    }

    /// Against the platform's `erff` over every range the
    /// approximation splits, both signs, the tiny-argument shortcut
    /// and the saturated tail: within one ulp everywhere, and bit for
    /// bit on most points (musl, glibc and Apple are each within an ulp
    /// of the true value). A range transcribed with a wrong coefficient
    /// is off by far more.
    #[test]
    fn erff_is_the_platform_libm_s_to_an_ulp() {
        let mut exact = 0usize;
        let mut n = 0usize;
        let mut x = -7.0f32;
        while x <= 7.0 {
            for v in [x, x * 1e-3, x * 1e-9] {
                // SAFETY: `erff` is a pure libm function of one f32,
                // with no preconditions; `erff` above is its scalar twin.
                let want = unsafe { libm_erff(v) };
                let got = erff(v);
                let ulps = (got.to_bits() as i64 - want.to_bits() as i64).abs();
                assert!(ulps <= 1, "erff({v}): {got} vs libm {want}");
                exact += (ulps == 0) as usize;
                n += 1;
            }
            x += 0.0137;
        }
        assert!(exact * 10 >= n * 9, "{exact} of {n} bit-exact");
        assert!(erff(f32::NAN).is_nan());
        assert_eq!(erff(f32::INFINITY), 1.0);
        assert_eq!(erff(f32::NEG_INFINITY), -1.0);
    }

    /// The erf GELU is not the tanh one: they part by ~1e-4 near
    /// `|x| = 2`, which is what moved `spark2_5`'s logits when
    /// llama.cpp `752103e9` switched it to `LLM_FFN_GELU_ERF`.
    #[test]
    fn gelu_erf_is_not_the_tanh_form() {
        let tanh = crate::matmul::gelu;
        assert!((gelu_erf(2.0) - tanh(2.0)).abs() > 5e-5);
        assert_eq!(gelu_erf(0.0), 0.0);
        assert!((gelu_erf(1.0) - 0.841_344_7).abs() < 1e-6);
    }
}
