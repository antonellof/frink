//! `ggml_norm`, the LayerNorm before its weight and bias.

use super::{hsum8, vaddvq, SoftMaxBody};

/// `ggml_compute_forward_norm_f32` over one row: the mean
/// (`ggml_vec_sum_f32`), the deviations `x - mean`, their mean square,
/// `scale = 1.0f / sqrtf(var + eps)`, each deviation times `scale`.
///
/// ggml takes two forms. Built with Accelerate (every macOS build: the
/// default `GGML_ACCELERATE`) the sum is `vDSP_sve`, the deviations
/// `vDSP_vsadd` of `-mean` and the variance `vDSP_measqv`, whose
/// summation order Apple does not publish; frink calls the same three
/// routines there ([`accelerate_norm`]). Elsewhere the sum is in f64 and
/// the variance is `ggml_vec_cvar_f32` ([`portable_norm`]).
pub fn norm(x: &[f32], eps: f32) -> Vec<f32> {
    #[cfg(target_os = "macos")]
    {
        accelerate_norm(x, eps)
    }
    #[cfg(not(target_os = "macos"))]
    {
        portable_norm(SoftMaxBody::host(), x, eps)
    }
}

/// The tail shared by both forms: `1/sqrtf(var + eps)` times each
/// deviation (`ggml_vec_scale_f32`, one product per element).
fn scaled(mut y: Vec<f32>, variance: f32, eps: f32) -> Vec<f32> {
    let scale = 1.0 / (variance + eps).sqrt();
    for v in &mut y {
        *v *= scale;
    }
    y
}

/// `ggml_norm` with Accelerate, its routines called by name. The scalar
/// twin is [`portable_norm`]
/// (`accelerate_norm_is_the_portable_norm_up_to_summation_order`).
#[cfg(target_os = "macos")]
fn accelerate_norm(x: &[f32], eps: f32) -> Vec<f32> {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn vDSP_vsadd(a: *const f32, ia: isize, b: *const f32, c: *mut f32, ic: isize, n: usize);
        fn vDSP_measqv(a: *const f32, ia: isize, c: *mut f32, n: usize);
    }
    let n = x.len();
    let neg_mean = -(super::vec_sum(x) / n as f32);
    let mut y = vec![0f32; n];
    // SAFETY: `x` and `y` each hold `n` floats at stride 1, `neg_mean`
    // is one float; vDSP_vsadd writes `y` only.
    unsafe { vDSP_vsadd(x.as_ptr(), 1, &neg_mean, y.as_mut_ptr(), 1, n) };
    let mut variance = 0f32;
    // SAFETY: `y` holds `n` floats at stride 1, `variance` is one float.
    unsafe { vDSP_measqv(y.as_ptr(), 1, &mut variance, n) };
    scaled(y, variance, eps)
}

/// `ggml_norm` without Accelerate: the mean from an f64 sum, the
/// variance through `ggml_vec_cvar_f32`. That function branches on the
/// ISA as `ggml_vec_soft_max_f32` does, and closes its registers alike
/// ([`SoftMaxBody`]).
#[cfg_attr(all(target_os = "macos", not(test)), allow(dead_code))]
pub(super) fn portable_norm(body: SoftMaxBody, x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let sum = x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
    let mean = sum / n as f32;
    let y: Vec<f32> = x.iter().map(|v| v - mean).collect();
    let squares = match body {
        SoftMaxBody::Avx2 => squares(&y, hsum8),
        SoftMaxBody::Avx { .. } => squares(&y, |g: [f32; 4]| (g[0] + g[2]) + (g[1] + g[3])),
        SoftMaxBody::Neon | SoftMaxBody::Sse2 => squares(&y, vaddvq),
        SoftMaxBody::Scalar => squares(&y, |g: [f32; 1]| g[0]),
    };
    scaled(y, (squares / n as f64) as f32, eps)
}

/// The f64 sum of `y`'s squares: each whole group of `N` closed in f32
/// by `close`, the rest one by one.
fn squares<const N: usize>(y: &[f32], close: impl Fn([f32; N]) -> f32) -> f64 {
    let (groups, rest) = y.as_chunks::<N>();
    let sum = groups
        .iter()
        .fold(0f64, |sum, g| sum + f64::from(close(g.map(|v| v * v))));
    rest.iter().fold(sum, |sum, v| sum + f64::from(v * v))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Accelerate norm and its scalar twin compute the same
    /// function: they may differ only in summation order, so by a few
    /// f32 ulps of the normalised values.
    #[cfg(target_os = "macos")]
    #[test]
    fn accelerate_norm_is_the_portable_norm_up_to_summation_order() {
        for n in [1usize, 3, 4, 7, 32, 33, 1280] {
            let x: Vec<f32> = (0..n)
                .map(|i| (i as f32 * 0.913).sin() * 7.0 + 3.0)
                .collect();
            let a = accelerate_norm(&x, 1e-6);
            let p = portable_norm(SoftMaxBody::host(), &x, 1e-6);
            for (u, v) in a.iter().zip(&p) {
                assert!(
                    (u - v).abs() <= 4.0 * f32::EPSILON * v.abs().max(1.0),
                    "n={n}: {u} {v}"
                );
            }
        }
    }
}
