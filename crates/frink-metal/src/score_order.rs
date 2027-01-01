//! The order of a router's scores in the kernels, as
//! [`frink_quant::tie_order`] has it on the host.

use crate::gpu::MetalError;
use frink_quant::tie_order::{sort_block, TieOrder};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLDevice};
use std::ptr::NonNull;

/// What ggml-metal's argsort leaves of equal scores on this GPU, for a
/// router that is never fused: gpt-oss's, which ranks its logits.
pub(crate) fn argsort_ties(device: &Retained<ProtocolObject<dyn MTLDevice>>) -> TieOrder {
    TieOrder::MetalSort {
        threads: argsort_threads(device),
    }
}

/// The threads its argsort may have.
pub(crate) fn argsort_threads(device: &ProtocolObject<dyn MTLDevice>) -> usize {
    device.maxThreadsPerThreadgroup().width
}

/// Binds the order of `n` scores for a kernel that reads
/// `moe_sorted_top`'s block at buffer `at` (0 for the lowest index) and
/// keeps its `order` in threadgroup memory 1.
pub(crate) fn bind_ties(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    ties: TieOrder,
    n: usize,
    at: usize,
) -> Result<(), MetalError> {
    let (mut block, words) = match ties {
        TieOrder::LowestIndex => (0, 0),
        TieOrder::MetalSort { .. } if n > 1024 => {
            return Err(MetalError::Unsupported(
                "a router over more than 1024 experts",
            ))
        }
        TieOrder::MetalSort { threads } => {
            let block = sort_block(n, threads);
            let blocks = n.div_ceil(block);
            (block as u32, blocks * block + blocks)
        }
    };
    // SAFETY: `block` outlives the call, which copies its 4 bytes; the
    // threadgroup memory is what `moe_sorted_top` says it writes.
    unsafe {
        enc.setBytes_length_atIndex(NonNull::from(&mut block).cast(), 4, at);
        enc.setThreadgroupMemoryLength_atIndex((words * 4).next_multiple_of(16).max(16), 1);
    }
    Ok(())
}

/// The head of a kernel source that ranks scores.
macro_rules! score_key_msl {
    () => {
        r#"
#include <metal_stdlib>
using namespace metal;

// Orders as the floats do, one key for both zeros and above them all a NaN;
// never 0. On the bits, since Metal's fast math leaves a float comparison
// with a NaN undefined.
static inline uint moe_score_key(uint bits) {
    const uint mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0xffffffffu;
    return (bits >> 31) != 0u ? 0x80000000u - mag : 0x80000000u + mag;
}

// The `k` best of the `n` scores into `ids`, in the order ggml-metal's
// argsort leaves them (`kernel_argsort_f32_i32`, then
// `kernel_argsort_merge_f32_i32`): a bitonic sort of every `block`, and of
// the blocks' heads the best, the earliest block's of equals. Scores past
// `n` are behind all others. `frink_quant::tie_order` is its twin.
//
// For the 32 lanes of a threadgroup of one simdgroup. `order` holds the
// blocks whole and then a head for each. Lane 0 writes `ids`.
static inline void moe_sorted_top(
    threadgroup const float* scores, threadgroup uint* order, uint n, uint k,
    uint block, uint lane, device int* ids
) {
    threadgroup const uint* bits = (threadgroup const uint*)scores;
    const uint blocks = (n + block - 1u) / block;
    const uint total = blocks * block;
    for (uint i = lane; i < total; i += 32u) order[i] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto after = [&](uint a, uint b) {
        return a >= n || (b < n && moe_score_key(bits[a]) < moe_score_key(bits[b]));
    };
    for (uint run = 2u; run <= block; run *= 2u) {
        for (uint j = run / 2u; j > 0u; j /= 2u) {
            for (uint i = lane; i < total; i += 32u) {
                if ((i & j) != 0u) continue;
                const uint low = order[i];
                const uint high = order[i | j];
                const bool up = (i & (block - 1u) & run) == 0u;
                if (up ? after(low, high) : after(high, low)) {
                    order[i] = high;
                    order[i | j] = low;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (lane != 0u) return;
    threadgroup uint* heads = order + total;
    for (uint b = 0u; b < blocks; ++b) heads[b] = 0u;
    for (uint taken = 0u; taken < k; ++taken) {
        uint best = 0u;
        uint from = 0u;
        for (uint b = 0u; b < blocks; ++b) {
            if (heads[b] >= block) continue;
            const uint id = order[b * block + heads[b]];
            if (id >= n) continue;
            const uint key = moe_score_key(bits[id]);
            if (key > best) {
                best = key;
                from = b;
            }
        }
        ids[taken] = int(order[from * block + heads[from]]);
        heads[from] += 1u;
    }
}
"#
    };
}
pub(crate) use score_key_msl;
