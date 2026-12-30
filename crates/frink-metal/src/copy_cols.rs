//! A band of a batch's columns, copied from one row width to another.

use objc2_metal::MTLComputeCommandEncoder;

use crate::bind::{bind, elementwise, u, At, Dev, Enc};
use crate::gpu::{ensure_pipeline, MetalError};

const COPY_COLS_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `out[r][c] = x[r][c]` for `c < n`: a band of a batch's columns, each
// side's rows a stride of its own apart. Mamba-1's `dt_proj` reads the
// first `dt_rank` of each `x_proj` row, and a rotated head is its latent
// channels beside its rotated ones.
kernel void copy_cols(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& x_stride [[buffer(4)]],
    constant uint& out_stride [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * rows) return;
    const uint r = i / n;
    const uint c = i - r * n;
    out[(size_t)r * out_stride + c] = x[(size_t)r * x_stride + c];
}
"#;

/// `n` columns of `rows` rows from `x` to `out`, each with its rows' stride
/// in floats.
pub(crate) fn encode_copy_cols(
    encoder: &Enc,
    device: &Dev,
    (x, x_stride): (At<'_>, usize),
    (out, out_stride): (At<'_>, usize),
    n: usize,
    rows: usize,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(device, COPY_COLS_KERNEL_SRC, "copy_cols")?;
    encoder.setComputePipelineState(&pipe.0);
    bind(
        encoder,
        &[x, out],
        &[u(n), u(rows), u(x_stride), u(out_stride)],
    );
    elementwise(encoder, n * rows);
    Ok(())
}

#[cfg(test)]
mod tests {
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

    use super::*;
    use crate::elem::tests::{read_f32, upload};
    use crate::gpu::shared_metal;

    /// Both strides wider than the band, from a channel that is not the
    /// first to another: the band lands, and its neighbours stay.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_band_lands_in_rows_of_another_width() {
        let shared = shared_metal().expect("metal");
        let (rows, n) = (5, 3);
        let ((from, wide), (to, wider)) = ((2, 7), (4, 9));
        let x: Vec<f32> = (0..rows * wide).map(|i| i as f32 + 0.5).collect();
        let held: Vec<f32> = (0..rows * wider).map(|i| -(i as f32)).collect();
        let mut want = held.clone();
        for r in 0..rows {
            let band = &x[r * wide + from..][..n];
            want[r * wider + to..][..n].copy_from_slice(band);
        }
        let (x, out) = (
            upload(&shared.device, &x).unwrap(),
            upload(&shared.device, &held).unwrap(),
        );
        let cmd = shared.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        let (x_at, out_at) = (At::row(&x, from, 1), At::row(&out, to, 1));
        encode_copy_cols(&enc, &shared.device, (x_at, wide), (out_at, wider), n, rows).unwrap();
        enc.endEncoding();
        cmd.commit();
        crate::dispatch::wait_counted(&cmd);
        assert_eq!(read_f32(&out, want.len()), want);
    }
}
