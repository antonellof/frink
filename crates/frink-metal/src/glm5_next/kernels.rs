//! The GLM-5.3-Flash ops no other Metal kernel in this crate computes.
//!
//! Each names the `glm5-next.cpp` lines it stands for (at the pin,
//! `447c7e64`). The residual streams are `crate::streams`, a block's pooled
//! key `crate::block_pool`. The host twin is
//! `frink_models::models::glm5_next`'s body, restated as a scalar
//! reference in `super::tests`.
//!
//! | kernel        | upstream                                                  |
//! |---------------|-----------------------------------------------------------|
//! | `g5n_decay`   | `build_kda_layer`: the log decay of each key channel      |
//! | `g5n_sigmoid` | `build_kda_layer`: `beta`                                 |

use crate::bind::{bind, elementwise, f, u, At, Dev, Enc};
use crate::gpu::{ensure_pipeline, MetalError};
use objc2_metal::MTLComputeCommandEncoder;

const GLM5_NEXT_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

static inline float g5n_sigmoid_of(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// In place over `[n][heads * dim]`: a channel's gate plus its bias, and
// the log decay of that with its head's `a`, bounded or free.
kernel void g5n_decay(
    device float* g [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* a [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& bounded [[buffer(6)]],
    constant float& bound [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * width) return;
    const uint c = i % width;
    const float v = g[i] + bias[c];
    const float scale = a[c / dim];
    if (bounded != 0u) {
        g[i] = g5n_sigmoid_of(-(v * scale)) * bound;
    } else {
        g[i] = (v > 20.0f ? v : log(1.0f + exp(v))) * scale;
    }
}

kernel void g5n_sigmoid(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) x[i] = g5n_sigmoid_of(x[i]);
}
"#;

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, GLM5_NEXT_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// `g` is `[n][heads * dim]`, `bias` `[heads * dim]`, `a` `[heads]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_decay(
    enc: &Enc,
    dev: &Dev,
    g: At<'_>,
    bias: At<'_>,
    a: At<'_>,
    n: usize,
    (heads, dim): (usize, usize),
    lower_bound: Option<f32>,
) -> Result<(), MetalError> {
    pipe(enc, dev, "g5n_decay")?;
    let consts = [
        u(n),
        u(heads * dim),
        u(dim),
        u(usize::from(lower_bound.is_some())),
        f(lower_bound.unwrap_or(0.0)),
    ];
    bind(enc, &[g, bias, a], &consts);
    elementwise(enc, n * heads * dim);
    Ok(())
}

pub(crate) fn encode_sigmoid(enc: &Enc, dev: &Dev, x: At<'_>, n: usize) -> Result<(), MetalError> {
    pipe(enc, dev, "g5n_sigmoid")?;
    bind(enc, &[x], &[u(n)]);
    elementwise(enc, n);
    Ok(())
}
