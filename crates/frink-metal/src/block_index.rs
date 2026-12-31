//! The blocks of positions a token reads, chosen by what one key a block
//! scores: the choice of Qwen4's sparse attention and of GLM-5.3-Flash's.
//! How a block's key is pooled is each graph's own.
//!
//! | kernel        | upstream                                                   |
//! |---------------|------------------------------------------------------------|
//! | `block_score` | `ggml_lightning_indexer` over the block keys               |
//! | `block_top`   | `ggml_top_k` over each token's finished blocks             |
//! | `block_take`  | `ggml_get_rows`: rows kept or dropped, `crop_before_nextn` |

use crate::bind::{bind, elementwise, f, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};
use objc2_metal::MTLComputeCommandEncoder;

const BLOCK_INDEX_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Each token's score of each block finished at or before it: the sum over
// the heads of `max(q . k, 0)` times the head's weight, one for all of them
// or one a token and head. `x` counts blocks, `y` tokens. `rounded` takes
// the query as half, which a key is already.
kernel void block_score(
    device const float* q [[buffer(0)]],
    device const half* keys [[buffer(1)]],
    device float* scores [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& dim [[buffer(6)]],
    constant uint& start [[buffer(7)]],
    constant uint& block [[buffer(8)]],
    constant float& weight [[buffer(9)]],
    constant uint& weighted [[buffer(10)]],
    constant uint& rounded [[buffer(11)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x >= (start + at.y + 1u) / block) return;
    device const half* k = keys + (size_t)at.x * dim;
    float sum = 0.0f;
    for (uint h = 0u; h < heads; ++h) {
        device const float* qh = q + ((size_t)at.y * heads + h) * dim;
        float dot = 0.0f;
        for (uint i = 0u; i < dim; ++i) {
            dot += (rounded != 0u ? float(half(qh[i])) : qh[i]) * float(k[i]);
        }
        sum += max(dot, 0.0f) * (weighted != 0u ? weights[(size_t)at.y * heads + h] : weight);
    }
    scores[(size_t)at.y * stride + at.x] = sum;
}

// One threadgroup a token: the `kept` best of its finished blocks,
// ascending, a tie keeping the lower one. A token with no more than
// `kept` reads every key (`AttnMask::blocks`) and writes nothing.
//
// A score's rank is an integer that orders as the score does, whatever its
// sign: the largest rank that `kept` scores reach is the last one kept,
// found a bit at a time. What is above it is in, and of its equals the
// first ones.
static inline uint block_rank(uint bits) {
    if (bits == 0x80000000u) return bits;  // -0 is 0, whose rank this is
    return (bits >> 31) != 0u ? ~bits : bits | 0x80000000u;
}

kernel void block_top(
    device const uint* scores [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    constant uint& stride [[buffer(2)]],
    constant uint& start [[buffer(3)]],
    constant uint& block [[buffer(4)]],
    constant uint& kept [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint reached[32];
    threadgroup uint above[256];
    threadgroup uint equal[256];
    const uint finished = (start + t + 1u) / block;
    if (finished <= kept) return;
    device const uint* s = scores + (size_t)t * stride;
    device uint* out = ids + (size_t)t * kept;
    if (tid < 32u) {
        atomic_store_explicit(&reached[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint last = 0u;
    for (uint r = 0u; r < 32u; ++r) {
        const uint next = last | (1u << (31u - r));
        uint c = 0u;
        for (uint b = tid; b < finished; b += tg) {
            c += block_rank(s[b]) >= next ? 1u : 0u;
        }
        c = simd_sum(c);
        if (lane == 0u) {
            atomic_fetch_add_explicit(&reached[r], c, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&reached[r], memory_order_relaxed) >= kept) {
            last = next;
        }
    }
    const uint chunk = (finished + tg - 1u) / tg;
    const uint from = min(tid * chunk, finished);
    const uint to = min(from + chunk, finished);
    uint n_above = 0u;
    uint n_equal = 0u;
    for (uint b = from; b < to; ++b) {
        n_above += block_rank(s[b]) > last ? 1u : 0u;
        n_equal += block_rank(s[b]) == last ? 1u : 0u;
    }
    above[tid] = n_above;
    equal[tid] = n_equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    n_above = 0u;
    n_equal = 0u;
    uint all_above = 0u;
    for (uint i = 0u; i < tg; ++i) {
        n_above += i < tid ? above[i] : 0u;
        n_equal += i < tid ? equal[i] : 0u;
        all_above += above[i];
    }
    const uint ties = kept - all_above;
    for (uint b = from; b < to; ++b) {
        const uint rank = block_rank(s[b]);
        if (rank > last) {
            out[n_above + min(n_equal, ties)] = b;
            n_above += 1u;
        } else if (rank == last) {
            if (n_equal < ties) {
                out[n_above + n_equal] = b;
            }
            n_equal += 1u;
        }
    }
}

// `to[i] = from[i]`, the two ranges apart.
kernel void block_take(
    const device float* from [[buffer(0)]],
    device float* to [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) to[i] = from[i];
}
"#;

/// Threads of `block_top`: its arrays hold one entry each.
const TOP_THREADS: usize = 256;

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, BLOCK_INDEX_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// The blocks a layer's indexer cuts the sequence into.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blocks {
    /// Positions a block holds.
    pub block: usize,
    /// Blocks a token keeps.
    pub kept: usize,
    pub heads: usize,
    pub dim: usize,
}

/// The one width of key `kernel_lightning_indexer` takes
/// (`OP_LIGHTNING_INDEXER_DK`, `ggml-metal-impl.h`). For another libllama
/// scores on its CPU, which rounds no query.
const LIGHTNING_INDEXER_DIM: usize = 128;

/// What a head's match with a block's key counts for in its score.
#[derive(Clone, Copy)]
pub(crate) enum HeadWeights<'a> {
    /// Qwen4's, whose graph scores with a product of its own.
    One(f32),
    /// `[n][heads]`, of either sign: `ggml_lightning_indexer`'s, which
    /// rounds the queries to half at [`LIGHTNING_INDEXER_DIM`].
    PerToken(At<'a>),
}

/// Blocks a row of the scores has room for: a power of two, so that a
/// growing sequence takes few sizes from the scratch pool.
pub(crate) fn score_stride(finished: usize) -> usize {
    finished.next_power_of_two()
}

/// [`encode_select_weighted`] with every head's score weighed
/// `1 / sqrt(dim)`, Qwen4's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_select(
    enc: &Enc,
    dev: &Dev,
    q: At<'_>,
    keys: At<'_>,
    scores: At<'_>,
    ids: At<'_>,
    stride: usize,
    n: usize,
    start: usize,
    ix: Blocks,
) -> Result<(), MetalError> {
    let one = HeadWeights::One(1.0 / (ix.dim as f32).sqrt());
    encode_select_weighted(enc, dev, q, keys, scores, ids, stride, n, start, ix, one)
}

/// `block_score` and `block_top` for the `n` tokens from position `start` on:
/// `ids` gets `[n][kept]`, `scores` is `[n][stride]` of scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_select_weighted(
    enc: &Enc,
    dev: &Dev,
    q: At<'_>,
    keys: At<'_>,
    scores: At<'_>,
    ids: At<'_>,
    stride: usize,
    n: usize,
    start: usize,
    ix: Blocks,
    weights: HeadWeights<'_>,
) -> Result<(), MetalError> {
    let finished = (start + n) / ix.block;
    pipe(enc, dev, "block_score")?;
    let (per_token, one) = match weights {
        HeadWeights::One(w) => (None, w),
        HeadWeights::PerToken(w) => (Some(w), 0.0),
    };
    bind(
        enc,
        // Without weights of their own the kernel never reads the buffer.
        &[q, keys, scores, per_token.unwrap_or(q)],
        &[
            u(stride),
            u(ix.heads),
            u(ix.dim),
            u(start),
            u(ix.block),
            f(one),
            u(usize::from(per_token.is_some())),
            u(usize::from(
                per_token.is_some() && ix.dim == LIGHTNING_INDEXER_DIM,
            )),
        ],
    );
    dispatch_counted(enc, size(finished.div_ceil(64), n), size(64, 1));
    pipe(enc, dev, "block_top")?;
    bind(
        enc,
        &[scores, ids],
        &[u(stride), u(start), u(ix.block), u(ix.kept)],
    );
    dispatch_counted(enc, size(n, 1), size(TOP_THREADS, 1));
    Ok(())
}

/// `n` floats copied to a range apart from theirs, in one buffer or two.
pub(crate) fn encode_take(
    enc: &Enc,
    dev: &Dev,
    from: At<'_>,
    to: At<'_>,
    n: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "block_take")?;
    bind(enc, &[from, to], &[u(n)]);
    elementwise(enc, n);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, read, run};

    /// `1 + 2^-12` is 1 in half. ggml-metal's indexer rounds the queries so
    /// at the one width it takes; no other score does.
    #[test]
    #[ignore = "needs Metal"]
    fn a_query_is_rounded_to_half_only_where_ggml_metal_scores() {
        let x = 1.0 + 1.0 / 4096.0;
        for (dim, per_token, each) in [(128, true, 1.0), (128, false, x), (64, true, x)] {
            let ix = Blocks {
                block: 1,
                kept: 1,
                heads: 1,
                dim,
            };
            let mut got = Vec::new();
            run(|enc, dev| {
                let ones = vec![half::f16::ONE; 2 * dim];
                let keys = crate::attn::upload_f16(dev, &ones).unwrap();
                let (q, one) = (buf(dev, &vec![x; dim]), buf(dev, &[1.0]));
                let (scores, ids) = (buf(dev, &[0.0; 2]), buf(dev, &[0.0]));
                let [q, k, s, i] = [&q, &keys, &scores, &ids].map(|b| At::of(b));
                let w = match per_token {
                    true => HeadWeights::PerToken(At::of(&one)),
                    false => HeadWeights::One(1.0),
                };
                encode_select_weighted(enc, dev, q, k, s, i, 2, 1, 1, ix, w).unwrap();
                got = vec![scores];
            });
            let want = vec![dim as f32 * each; 2];
            assert_eq!(
                read(&got[0], 2),
                want,
                "{dim} wide, a weight a token: {per_token}"
            );
        }
    }
}
