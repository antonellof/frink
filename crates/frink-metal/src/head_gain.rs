//! SSMax: a head's query times `s * log(pos + 1) + b`, an `s` and a `b` a
//! head (`frink_models::mla_dsa::gain`).

use std::sync::Arc;

use objc2_metal::MTLComputeCommandEncoder;

use crate::bind::{bind, elementwise, u, At, Dev, Enc};
use crate::gpu::{ensure_pipeline, resident_f32_shared, MetalError};

const HEAD_GAIN_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `x[t][h][c] *= at[t] * s[h] + b[h]` for `c < dim`, over `tokens` tokens of
// `heads` heads.
kernel void head_gain(
    device float* x [[buffer(0)]],
    device const float* at [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device const float* b [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& tokens [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dim * heads * tokens) return;
    const uint row = i / dim;
    const uint h = row % heads;
    x[i] *= at[row / heads] * s[h] + b[h];
}
"#;

/// `[heads]` each.
#[derive(Clone, Copy)]
pub struct GainMetal<'a> {
    pub s: &'a Arc<[f32]>,
    pub b: &'a Arc<[f32]>,
    /// The host's logarithm of a position plus one.
    pub log_position: fn(usize) -> f32,
}

impl GainMetal<'_> {
    pub(crate) fn fits(&self, heads: usize) -> bool {
        self.s.len() == heads && self.b.len() == heads
    }
}

/// `x`, `[tokens][heads][dim]`, by its heads' gains, `at` the logarithm of
/// each token's position plus one.
pub(crate) fn encode_head_gain(
    encoder: &Enc,
    device: &Dev,
    x: At<'_>,
    at: At<'_>,
    gain: GainMetal<'_>,
    dim: usize,
    tokens: usize,
) -> Result<(), MetalError> {
    let heads = gain.s.len();
    let [s, b] = [gain.s, gain.b].map(|w| resident_f32_shared(device, w));
    let (s, b) = (s?, b?);
    let pipe = ensure_pipeline(device, HEAD_GAIN_KERNEL_SRC, "head_gain")?;
    encoder.setComputePipelineState(&pipe.0);
    let bufs = [x, at, At::of(&s.buffer), At::of(&b.buffer)];
    bind(encoder, &bufs, &[u(dim), u(heads), u(tokens)]);
    elementwise(encoder, dim * heads * tokens);
    Ok(())
}

#[cfg(test)]
mod tests {
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

    use super::*;
    use crate::elem::tests::{read_f32, upload};
    use crate::gpu::shared_metal;

    /// Every channel meets its own head's gain at its own token's position,
    /// and what lies after the last head stays.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_head_is_multiplied_by_its_gain_at_its_position() {
        let shared = shared_metal().expect("metal");
        let (dim, tokens) = (3, 4);
        let s: Arc<[f32]> = [0.5, -2.0, 1.25].into();
        let b: Arc<[f32]> = [1.0, 3.0, -0.75].into();
        let heads = s.len();
        let log_position = |p: usize| (p as f32 + 1.0).ln();
        let at: Vec<f32> = (4..4 + tokens).map(log_position).collect();
        let x: Vec<f32> = (0..dim * heads * tokens + 2)
            .map(|i| i as f32 * 0.25 + 0.5)
            .collect();
        let mut want = x.clone();
        for (t, token) in want.chunks_exact_mut(dim * heads).enumerate() {
            for (h, head) in token.chunks_exact_mut(dim).enumerate() {
                head.iter_mut().for_each(|v| *v *= at[t] * s[h] + b[h]);
            }
        }
        let [x, at] = [&x, &at].map(|v| upload(&shared.device, v).unwrap());
        let cmd = shared.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        let gain = GainMetal {
            s: &s,
            b: &b,
            log_position,
        };
        let (dev, bufs) = (&shared.device, (At::of(&x), At::of(&at)));
        encode_head_gain(&enc, dev, bufs.0, bufs.1, gain, dim, tokens).unwrap();
        enc.endEncoding();
        cmd.commit();
        crate::dispatch::wait_counted(&cmd);
        for (got, want) in read_f32(&x, want.len()).iter().zip(&want) {
            assert!(
                (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                "{got} {want}"
            );
        }
    }
}
