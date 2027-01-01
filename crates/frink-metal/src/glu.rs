//! The activation of a gated linear unit over its gate and up products:
//! SwiGLU, plain or clamped, and SiTU.

use std::ptr::NonNull;

use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};

use crate::bind::{elementwise, Dev, Enc};
use crate::gpu::{ensure_pipeline, MetalError};

type Buffer = objc2::runtime::ProtocolObject<dyn MTLBuffer>;

/// What a gated linear unit makes of its gate and up products.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum GluMetal {
    /// `silu(gate) * up`.
    #[default]
    Swiglu,
    /// `silu(min(gate, limit)) * clamp(up, -limit, limit)`
    /// (`ggml_swiglu_clamp`).
    Clamped(f32),
    /// `min(silu(gate), limit) * clamp(up, -limit, limit)`: the nodes other
    /// graphs build.
    ClampedAfterSilu(f32),
    /// `beta tanh(gate / beta) sigmoid(gate) * lb tanh(up / lb)`, `up` as it
    /// is where `lb`, the linear beta, is not above 0 (`LLM_FFN_SITU`).
    Situ { beta: f32, linear_beta: f32 },
    /// gpt-oss's: the gate bounded above, `gate sigmoid(alpha gate)` times one
    /// more than `up` bounded on both sides (`ggml_swiglu_oai`).
    SwigluOai { alpha: f32, limit: f32 },
    /// `gelu(gate) * up`, the tanh approximation (`crate::elem`).
    Geglu,
    /// `relu(gate)^2 * up` (`LLM_FFN_RELU_SQR` under `LLM_FFN_PAR`).
    RegluSqr,
}

impl GluMetal {
    /// The activation of a launch that has a flag for GeGLU.
    pub fn gelu_or_silu(gelu: bool) -> Self {
        match gelu {
            true => Self::Geglu,
            false => Self::Swiglu,
        }
    }
}

/// `(1/beta, beta, 1/lb, lb)`, as `situ` in the kernels reads them.
pub(crate) fn situ_betas(beta: f32, linear_beta: f32) -> [f32; 4] {
    let inverse = match linear_beta > 0.0 {
        true => 1.0 / linear_beta,
        false => 0.0,
    };
    [1.0 / beta, beta, inverse, linear_beta]
}

/// The head of a kernel source that takes a SiTU: each scale multiplies by
/// the reciprocal, as `ggml_scale` applies it.
macro_rules! situ_msl {
    () => {
        r#"
#include <metal_stdlib>
using namespace metal;

// betas: (1/beta, beta, 1/lb, lb)
static inline float situ(float g, float u, float4 betas) {
    const float a = (precise::tanh(g * betas.x) * betas.y) * (1.0f / (1.0f + exp(-g)));
    return a * (betas.w > 0.0f ? precise::tanh(u * betas.z) * betas.w : u);
}
"#
    };
}
pub(crate) use situ_msl;

const GLU_KERNEL_SRC: &str = concat!(
    situ_msl!(),
    r#"
static inline float silu_mul(float g, float u) {
    return (g / (1.0f + exp(-g))) * u;
}

// `bound.x` is the limit. `ggml_swiglu_clamp` has the gate's bound in front
// of the SiLU; with `bound.y` it is behind.
static inline float silu_mul_clamped(float g, float u, float2 bound) {
    const float limit = bound.x;
    u = clamp(u, -limit, limit);
    return bound.y != 0.0f ? min(silu_mul(g, 1.0f), limit) * u : silu_mul(min(g, limit), u);
}

kernel void silu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = silu_mul(gate[i], up[i]);
    }
}

kernel void silu_mul_clamped_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant float2& bound [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = silu_mul_clamped(gate[i], up[i], bound);
    }
}

kernel void silu_mul_clamped_f32_to_f16(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant float2& bound [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = half(silu_mul_clamped(gate[i], up[i], bound));
    }
}

// Same activation, half store — folds the f32→f16 staging convert that
// used to sit between SwiGLU and the down `mul_mm_sg_f16`. The product is
// still formed in f32 and rounded once, exactly as the two-dispatch pair
// did, so this is bit-identical to silu_mul_f32 + f32_to_f16.
kernel void silu_mul_f32_to_f16(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = half(silu_mul(gate[i], up[i]));
    }
}

// `at` is alpha and the limit, in `kernel_swiglu_oai`'s order.
static inline float swiglu_oai(float g, float u, float2 at) {
    g = min(g, at.y);
    u = max(min(u, at.y), -at.y);
    return (g / (1.0f + exp(-g * at.x))) * (1.0f + u);
}

kernel void swiglu_oai_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant float2& at [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = swiglu_oai(gate[i], up[i], at);
    }
}

kernel void swiglu_oai_f32_to_f16(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant float2& at [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = half(swiglu_oai(gate[i], up[i], at));
    }
}

static inline float reglu_sqr(float g, float u) {
    g = fmax(0.0f, g);
    return g * g * u;
}

kernel void reglu_sqr_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = reglu_sqr(gate[i], up[i]);
    }
}

kernel void reglu_sqr_f32_to_f16(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = half(reglu_sqr(gate[i], up[i]));
    }
}

kernel void situ_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant float4& betas [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = situ(gate[i], up[i], betas);
    }
}

kernel void situ_mul_f32_to_f16(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant float4& betas [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        out[i] = half(situ(gate[i], up[i], betas));
    }
}
"#
);

/// The pipelines of a prefill's first batch.
pub(crate) fn warm(device: &Dev) -> Result<(), MetalError> {
    for name in ["silu_mul_f32", "silu_mul_f32_to_f16"] {
        ensure_pipeline(device, GLU_KERNEL_SRC, name)?;
    }
    Ok(())
}

pub(crate) fn encode_silu_mul(
    encoder: &Enc,
    device: &Dev,
    gate: &Buffer,
    up: &Buffer,
    out: &Buffer,
    n: u32,
) -> Result<(), MetalError> {
    encode_glu_act(encoder, device, gate, up, out, n, GluMetal::Swiglu, false)
}

/// `out = act(gate, up)`, stored as half with `half`. `out` may be `gate`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_glu_act(
    encoder: &Enc,
    device: &Dev,
    gate: &Buffer,
    up: &Buffer,
    out: &Buffer,
    n: u32,
    act: GluMetal,
    half: bool,
) -> Result<(), MetalError> {
    let name = match (act, half) {
        (GluMetal::Swiglu, false) => "silu_mul_f32",
        (GluMetal::Swiglu, true) => "silu_mul_f32_to_f16",
        (GluMetal::Clamped(_) | GluMetal::ClampedAfterSilu(_), false) => "silu_mul_clamped_f32",
        (GluMetal::Clamped(_) | GluMetal::ClampedAfterSilu(_), true) => {
            "silu_mul_clamped_f32_to_f16"
        }
        (GluMetal::Situ { .. }, false) => "situ_mul_f32",
        (GluMetal::Situ { .. }, true) => "situ_mul_f32_to_f16",
        (GluMetal::SwigluOai { .. }, false) => "swiglu_oai_f32",
        (GluMetal::SwigluOai { .. }, true) => "swiglu_oai_f32_to_f16",
        (GluMetal::RegluSqr, false) => "reglu_sqr_f32",
        (GluMetal::RegluSqr, true) => "reglu_sqr_f32_to_f16",
        (GluMetal::Geglu, false) => {
            return crate::elem::encode_gelu_mul(encoder, device, gate, up, out, n)
        }
        (GluMetal::Geglu, true) => {
            return crate::elem::encode_act_mul_f32_to_f16(encoder, device, gate, up, out, n, true)
        }
    };
    let pipe = ensure_pipeline(device, GLU_KERNEL_SRC, name)?;
    encoder.setComputePipelineState(&pipe.0);
    let (betas, bound);
    let consts: &[f32] = match act {
        GluMetal::Swiglu | GluMetal::Geglu | GluMetal::RegluSqr => &[],
        GluMetal::Clamped(limit) => {
            bound = [limit, 0.0];
            &bound
        }
        GluMetal::ClampedAfterSilu(limit) => {
            bound = [limit, 1.0];
            &bound
        }
        GluMetal::Situ { beta, linear_beta } => {
            betas = situ_betas(beta, linear_beta);
            &betas
        }
        GluMetal::SwigluOai { alpha, limit } => {
            bound = [alpha, limit];
            &bound
        }
    };
    // SAFETY: arguments bound as `crate::host_copy` says; `n` and `consts`
    // are live locals `setBytes` copies before returning.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(gate), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(up), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(out), 0, 2);
        encoder.setBytes_length_atIndex(NonNull::from(&n).cast(), 4, 3);
        if let Some(first) = consts.first() {
            let bytes = std::mem::size_of_val(consts);
            encoder.setBytes_length_atIndex(NonNull::from(first).cast(), bytes, 4);
        }
    }
    elementwise(encoder, n as usize);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, close, noise, read, run, within, EPS};

    /// `up` between both ends, and the gate's bound in front of the SiLU or
    /// behind it, in f32 and stored as half.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_clamped_swiglu_clamps_on_its_side_of_the_silu() {
        let (gate, up) = (noise(300, 23, 8.0), noise(300, 24, 8.0));
        let limit = 3.0f32;
        let silu = |g: f32| g / (1.0 + (-g).exp());
        for act in [GluMetal::Clamped(limit), GluMetal::ClampedAfterSilu(limit)] {
            let want: Vec<f32> = std::iter::zip(&gate, &up)
                .map(|(&g, u)| {
                    let g = match act {
                        GluMetal::Clamped(_) => silu(g.min(limit)),
                        _ => silu(g).min(limit),
                    };
                    g * u.clamp(-limit, limit)
                })
                .collect();
            let mut got = Vec::new();
            run(|enc, dev| {
                let (g, u) = (buf(dev, &gate), buf(dev, &up));
                let (full, half) = (buf(dev, &[9.0; 300]), buf(dev, &[9.0; 300]));
                for (out, as_half) in [(&full, false), (&half, true)] {
                    encode_glu_act(enc, dev, &g, &u, out, 300, act, as_half).unwrap();
                }
                got = vec![full, half];
            });
            close(&read(&got[0], 300), &want, 2e-6, "f32");
            let half: Vec<half::f16> = crate::host_copy::read(&got[1], 300);
            let half: Vec<f32> = half.into_iter().map(half::f16::to_f32).collect();
            close(&half, &want, 1e-3, "half");
        }
    }

    /// Inputs past the limit on both sides, which binds the gate above only.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_swiglu_oai_bounds_the_gate_above_and_up_on_both_sides() {
        let (gate, up) = (noise(300, 23, 9.0), noise(300, 24, 9.0));
        let (alpha, limit) = (1.702f32, 3.0f32);
        let want: Vec<f32> = std::iter::zip(&gate, &up)
            .map(|(g, u)| {
                let g = g.min(limit);
                g / (1.0 + (-g * alpha).exp()) * (1.0 + u.clamp(-limit, limit))
            })
            .collect();
        let mut got = Vec::new();
        run(|enc, dev| {
            let (g, u) = (buf(dev, &gate), buf(dev, &up));
            let (full, half) = (buf(dev, &[9.0; 300]), buf(dev, &[9.0; 300]));
            let act = GluMetal::SwigluOai { alpha, limit };
            for (out, as_half) in [(&full, false), (&half, true)] {
                encode_glu_act(enc, dev, &g, &u, out, 300, act, as_half).unwrap();
            }
            got = vec![full, half];
        });
        close(&read(&got[0], 300), &want, 2e-6, "f32");
        let half: Vec<half::f16> = crate::host_copy::read(&got[1], 300);
        let half: Vec<f32> = half.into_iter().map(half::f16::to_f32).collect();
        close(&half, &want, 1e-3, "half");
    }

    /// Gates on both sides of zero. Two products, each half an ulp, and for
    /// the other store one more rounding to eleven bits, or to half a step
    /// of 2^-24 below the normal numbers.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_reglu_sqr_squares_the_gate_alone() {
        let (gate, up) = (noise(300, 23, 6.0), noise(300, 24, 6.0));
        let exact: Vec<f64> = std::iter::zip(&gate, &up)
            .map(|(&g, &u)| f64::from(g).max(0.0).powi(2) * f64::from(u))
            .collect();
        let mut got = Vec::new();
        run(|enc, dev| {
            let (g, u) = (buf(dev, &gate), buf(dev, &up));
            let (full, half) = (buf(dev, &[9.0; 300]), buf(dev, &[9.0; 300]));
            for (out, as_half) in [(&full, false), (&half, true)] {
                encode_glu_act(enc, dev, &g, &u, out, 300, GluMetal::RegluSqr, as_half).unwrap();
            }
            got = vec![full, half];
        });
        let by = |off: fn(f64) -> f64| -> Vec<(f64, f64)> {
            exact.iter().map(|&w| (w, off(w.abs()))).collect()
        };
        within(&read(&got[0], 300), &by(|w| 2.01 * EPS * w), "f32");
        let half: Vec<half::f16> = crate::host_copy::read(&got[1], 300);
        let half: Vec<f32> = half.into_iter().map(half::f16::to_f32).collect();
        let off = |w: f64| 2.01 * EPS * w + (w * 2f64.powi(-11)).max(2f64.powi(-25));
        within(&half, &by(off), "half");
    }

    /// Both stores, and a linear beta of 0, which leaves `up` as it is.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_situ_bounds_both_branches() {
        let (gate, up) = (noise(300, 23, 6.0), noise(300, 24, 6.0));
        let beta = 1.5f32;
        for linear_beta in [2.0f32, 0.0] {
            let want: Vec<f32> = std::iter::zip(&gate, &up)
                .map(|(g, u)| {
                    let u = match linear_beta > 0.0 {
                        true => linear_beta * (u / linear_beta).tanh(),
                        false => *u,
                    };
                    beta * (g / beta).tanh() / (1.0 + (-g).exp()) * u
                })
                .collect();
            let mut got = Vec::new();
            run(|enc, dev| {
                let (g, u) = (buf(dev, &gate), buf(dev, &up));
                let (full, half) = (buf(dev, &[9.0; 300]), buf(dev, &[9.0; 300]));
                let act = GluMetal::Situ { beta, linear_beta };
                for (out, as_half) in [(&full, false), (&half, true)] {
                    encode_glu_act(enc, dev, &g, &u, out, 300, act, as_half).unwrap();
                }
                got = vec![full, half];
            });
            close(&read(&got[0], 300), &want, 5e-6, "f32");
            let half: Vec<half::f16> = crate::host_copy::read(&got[1], 300);
            let half: Vec<f32> = half.into_iter().map(half::f16::to_f32).collect();
            close(&half, &want, 5e-3, "half");
        }
    }
}
