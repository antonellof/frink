//! Joining a block that runs beside attention to it, channel by channel
//! (`quark.cpp:207-213`): `y = block + (attention - block) * mix`, in ggml's
//! steps. `frink_models::beside_attention::join` is the host's.

use crate::bind::{bind, elementwise, u, At, Dev, Enc};
use crate::gpu::{ensure_pipeline, MetalError};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};

const LERP_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void channel_lerp(
    device float* y [[buffer(0)]],
    device const float* block [[buffer(1)]],
    device const float* mix [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        const float s = block[i];
        y[i] = s + (y[i] - s) * mix[i % width];
    }
}
"#;

/// `rows` rows of attention's output in `y`, `width` channels each, moved
/// toward `block`'s by one weight a channel.
pub(crate) fn encode_channel_lerp(
    enc: &Enc,
    dev: &Dev,
    y: &ProtocolObject<dyn MTLBuffer>,
    block: &ProtocolObject<dyn MTLBuffer>,
    mix: &ProtocolObject<dyn MTLBuffer>,
    width: usize,
    rows: usize,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(dev, LERP_SRC, "channel_lerp")?;
    enc.setComputePipelineState(&pipe.0);
    bind(
        enc,
        &[At::of(y), At::of(block), At::of(mix)],
        &[u(width), u(rows * width)],
    );
    elementwise(enc, rows * width);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, noise, read, run, within, EPS};

    /// Every row mixes with the same weights, below 0 and above 1 too. The
    /// bound is for a difference, a product and a sum of half an ulp each, in
    /// whichever order the compiler puts them.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn every_channel_has_its_own_weight_on_every_row() {
        let (width, rows) = (300usize, 3usize);
        let n = width * rows;
        let (attention, block) = (noise(n, 3, 5.0), noise(n, 4, 5.0));
        let mix: Vec<f32> = noise(width, 5, 0.8).iter().map(|m| m + 0.5).collect();
        let mut got = None;
        run(|enc, dev| {
            let y = buf(dev, &attention);
            encode_channel_lerp(
                enc,
                dev,
                &y,
                &buf(dev, &block),
                &buf(dev, &mix),
                width,
                rows,
            )
            .unwrap();
            got = Some(y);
        });
        let want: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let [a, s, m] = [attention[i], block[i], mix[i % width]].map(f64::from);
                let size = s.abs() * (1.0 + m.abs()) + (a * m).abs();
                (s + (a - s) * m, 3.01 * EPS * size)
            })
            .collect();
        within(&read(&got.unwrap(), n), &want, "y");
    }
}
