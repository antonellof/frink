//! The key of a block of positions, pooled channel by channel from its
//! members' rows by a softmax over their gates (`block_pool`):
//! GLM-5.3-Flash's `build_kpool_select`, and DeepSeek-V4's
//! `build_hca_compressed_kv_from_state` and
//! `build_overlap_compressed_kv_from_state`. The host twin is
//! `frink_models::models::deepseek4::compress`.

use crate::bind::{bind, elementwise, u, At, Dev, Enc};
use crate::gpu::{ensure_pipeline, MetalError};
use objc2_metal::MTLComputeCommandEncoder;

const BLOCK_POOL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Block `first + b`, channel by channel: its members' rows weighed by a
// softmax over the block of their gates plus the place's bias. With
// `overlap` a row is `[given | kept]`: a block pools what the rows of the
// block before it give, and then what its own keep. Block 0 has none
// before it. The stores' row 0 is position `base`.
template <typename T>
kernel void block_pool(
    device const T* rows [[buffer(0)]],
    device const T* gates [[buffer(1)]],
    device const float* ape [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& blocks [[buffer(4)]],
    constant uint& first [[buffer(5)]],
    constant uint& block [[buffer(6)]],
    constant uint& dim [[buffer(7)]],
    constant uint& overlap [[buffer(8)]],
    constant uint& base [[buffer(9)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= blocks * dim) return;
    const uint c = i % dim;
    const uint b = first + i / dim;
    const uint width = overlap != 0u ? 2u * dim : dim;
    // Members `[from, to)`: the predecessor's `block` rows, then its own.
    const uint before = overlap != 0u ? block : 0u;
    const uint from = b == 0u ? before : 0u;
    const uint to = before + block;
    const size_t row0 = (size_t)b * block - (b == 0u ? 0u : before) - base;
    float top = -MAXFLOAT;
    for (uint m = from; m < to; ++m) {
        const uint ch = m < before || overlap == 0u ? c : dim + c;
        const size_t at = (row0 + m - from) * width + ch;
        top = max(top, float(gates[at]) + ape[(m % block) * width + ch]);
    }
    float sum = 0.0f;
    float key = 0.0f;
    for (uint m = from; m < to; ++m) {
        const uint ch = m < before || overlap == 0u ? c : dim + c;
        const size_t at = (row0 + m - from) * width + ch;
        const float w = exp(float(gates[at]) + ape[(m % block) * width + ch] - top);
        sum += w;
        key += w * float(rows[at]);
    }
    out[i] = key / sum;
}

template [[host_name("block_pool_half")]] kernel void block_pool<half>(
    device const half*, device const half*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, uint);
template [[host_name("block_pool_f32")]] kernel void block_pool<float>(
    device const float*, device const float*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, uint);
"#;

/// Which blocks, of which rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pool {
    /// The first block and how many.
    pub first: usize,
    pub blocks: usize,
    /// Positions a block holds.
    pub block: usize,
    /// Channels of a key. A row has twice as many with `overlap`.
    pub dim: usize,
    /// Whether a block also pools the one before it.
    pub overlap: bool,
    /// The position of the stores' row 0.
    pub base: usize,
    /// Whether the stores are half, or f32.
    pub half: bool,
}

/// The keys of `p.blocks` blocks into `out`, f32. `ape` is `[block][row]`.
pub(crate) fn encode_pool(
    enc: &Enc,
    dev: &Dev,
    [rows, gates, ape]: [At<'_>; 3],
    out: At<'_>,
    p: Pool,
) -> Result<(), MetalError> {
    let name = match p.half {
        true => "block_pool_half",
        false => "block_pool_f32",
    };
    let pipe = ensure_pipeline(dev, BLOCK_POOL_SRC, name)?;
    enc.setComputePipelineState(&pipe.0);
    let overlap = u(usize::from(p.overlap));
    let consts = [
        u(p.blocks),
        u(p.first),
        u(p.block),
        u(p.dim),
        overlap,
        u(p.base),
    ];
    bind(enc, &[rows, gates, ape, out], &consts);
    elementwise(enc, p.blocks * p.dim);
    Ok(())
}
