//! A range of layers that runs twice (`frink_models::mla_dsa::looped`): the
//! gate that a pass ends with. What its second attention reads is
//! `crate::latent_attn`'s ([`crate::latent_attn::Twice`]).

use std::ops::Range;
use std::sync::Arc;

use objc2_metal::MTLComputeCommandEncoder;

use crate::bind::{bind, elementwise, f, u, At, Dev, Enc};
use crate::gdn_prefill::cols_of;
use crate::gpu::{ensure_pipeline, MetalError, MulMmSgLaunch};

const LOOP_GATE_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `x[t] = began[t] + (x[t] - began[t]) * sigmoid(g[t] + bias)`, a gate a
// token.
kernel void loop_gate(
    device float* x [[buffer(0)]],
    device const float* began [[buffer(1)]],
    device const float* g [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    constant float& bias [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dim * tokens) return;
    const float open = 1.0f / (1.0f + exp(-(g[i / dim] + bias)));
    x[i] = began[i] + (x[i] - began[i]) * open;
}
"#;

/// A pass' gate.
pub struct LoopGateMetal<'a> {
    /// `[1][n_embd]`, of the normed row the pass began with.
    pub w: MulMmSgLaunch<'a>,
    pub bias: f32,
}

pub struct LoopMetal<'a> {
    pub layers: Range<usize>,
    /// The second pass' own positions a token reads.
    pub window: usize,
    /// A pass each.
    pub gates: [LoopGateMetal<'a>; 2],
    /// `[n_embd]` ones: the gates' norm has no weight.
    pub ones: &'a Arc<[f32]>,
    pub eps: f32,
}

impl LoopMetal<'_> {
    pub(super) fn fits(&self, d: usize) -> bool {
        let gate = |g: &LoopGateMetal<'_>| g.w.rows == 1 && cols_of(&g.w) == d;
        self.window > 0 && self.ones.len() == d && self.gates.iter().all(gate)
    }
}

/// The scratch of a pass: its gates before the sigmoid, and the rows it
/// began with.
pub(super) mod slot {
    pub const GATE: usize = 0;
    pub const BEGAN: usize = 1;
}

/// `x`, `[tokens][dim]`, from `began` towards itself as far as `g`, a number
/// a token, and `bias` say.
pub(super) fn encode_loop_gate(
    encoder: &Enc,
    device: &Dev,
    [x, began, g]: [At<'_>; 3],
    bias: f32,
    (tokens, dim): (usize, usize),
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(device, LOOP_GATE_KERNEL_SRC, "loop_gate")?;
    encoder.setComputePipelineState(&pipe.0);
    bind(encoder, &[x, began, g], &[u(dim), u(tokens), f(bias)]);
    elementwise(encoder, dim * tokens);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, close, noise, read, run};

    /// Every channel of a token meets that token's gate, and what lies after
    /// the last token stays.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_token_moves_as_far_as_its_own_gate_says() {
        let (tokens, dim, bias) = (5, 67, 0.4f32);
        let x = noise(tokens * dim + 3, 1, 4.0);
        let began = noise(tokens * dim + 3, 2, 4.0);
        let g = noise(tokens, 3, 3.0);
        let mut want = x.clone();
        for (i, v) in want.iter_mut().enumerate().take(tokens * dim) {
            let open = 1.0 / (1.0 + (-(g[i / dim] + bias)).exp());
            *v = began[i] + (*v - began[i]) * open;
        }
        let mut got = Vec::new();
        run(|enc, dev| {
            let bufs = [&x, &began, &g].map(|v| buf(dev, v));
            let at = [&bufs[0], &bufs[1], &bufs[2]].map(|b| At::of(b));
            encode_loop_gate(enc, dev, at, bias, (tokens, dim)).unwrap();
            got.push(bufs);
        });
        close(&read(&got[0][0], want.len()), &want, 1e-6, "x");
    }
}
