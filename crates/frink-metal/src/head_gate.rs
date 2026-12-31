//! A sigmoid a head on what the head answers (`attn_gate`).

use objc2_metal::MTLComputeCommandEncoder;

use crate::bind::{bind, elementwise, u, At, Dev, Enc};
use crate::gpu::{ensure_pipeline, MetalError};

const HEAD_GATE_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `x[h][c] *= sigmoid(g[h])` for `c < dim`, over `heads` heads.
kernel void head_gate(
    device float* x [[buffer(0)]],
    device const float* g [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    constant uint& heads [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dim * heads) return;
    x[i] *= 1.0f / (1.0f + exp(-g[i / dim]));
}
"#;

/// `x`, `[heads][dim]`, each head times the sigmoid of its own of `g`.
pub(crate) fn encode_head_gate(
    encoder: &Enc,
    device: &Dev,
    x: At<'_>,
    g: At<'_>,
    dim: usize,
    heads: usize,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(device, HEAD_GATE_KERNEL_SRC, "head_gate")?;
    encoder.setComputePipelineState(&pipe.0);
    bind(encoder, &[x, g], &[u(dim), u(heads)]);
    elementwise(encoder, dim * heads);
    Ok(())
}

#[cfg(test)]
mod tests {
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

    use super::*;
    use crate::elem::tests::{read_f32, upload};
    use crate::gpu::shared_metal;

    /// Every channel of a head meets that head's gate, and what lies after
    /// the last head stays.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_head_is_multiplied_by_its_own_gate() {
        let shared = shared_metal().expect("metal");
        let (dim, heads) = (3, 5);
        let x: Vec<f32> = (0..dim * heads + 2).map(|i| i as f32 + 0.5).collect();
        let g: Vec<f32> = (0..heads).map(|h| h as f32 * 1.5 - 3.0).collect();
        let mut want = x.clone();
        for (head, g) in want.chunks_exact_mut(dim).zip(&g) {
            head.iter_mut().for_each(|v| *v *= 1.0 / (1.0 + (-g).exp()));
        }
        let (x, g) = (
            upload(&shared.device, &x).unwrap(),
            upload(&shared.device, &g).unwrap(),
        );
        let cmd = shared.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        encode_head_gate(&enc, &shared.device, At::of(&x), At::of(&g), dim, heads).unwrap();
        enc.endEncoding();
        cmd.commit();
        crate::dispatch::wait_counted(&cmd);
        for (got, want) in read_f32(&x, want.len()).iter().zip(&want) {
            assert!((got - want).abs() <= 2e-6 * want.abs(), "{got} {want}");
        }
    }
}
