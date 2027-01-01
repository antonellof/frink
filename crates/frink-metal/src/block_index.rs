//! The blocks of positions a token reads, chosen by what one key a block
//! scores: the choice of Qwen4's sparse attention and of GLM-5.3-Flash's.
//! How a block's key is pooled is each graph's own.
//!
//! | kernel        | upstream                                                   |
//! |---------------|------------------------------------------------------------|
//! | `block_score` | `ggml_lightning_indexer` over the block keys               |
//! | `block_top`   | `ggml_top_k` over each token's finished blocks             |
//! | `block_top_sorted` | the same up to 128 columns, which ggml-metal sorts   |
//! | `block_take`  | `ggml_get_rows`: rows kept or dropped, `crop_before_nextn` |

use crate::bind::{bind, elementwise, f, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};
use crate::row_store::RowStore;
use crate::score_order::{argsort_threads, bind_ties};
use frink_quant::tie_order::{Columns, TieOrder};
use objc2_metal::MTLComputeCommandEncoder;

const BLOCK_INDEX_SRC: &str = concat!(
    crate::score_order::score_key_msl!(),
    r#"

// Each token's score of each of its first `(seen + t) / block` blocks: the sum over
// the heads of `max(q . k, 0)` times the head's weight, one for all of them
// or one a token and head. `x` counts blocks, `y` tokens. `rounded` takes
// the query and the key as half.
template <typename T>
kernel void block_score(
    device const float* q [[buffer(0)]],
    device const T* keys [[buffer(1)]],
    device float* scores [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& dim [[buffer(6)]],
    constant uint& seen [[buffer(7)]],
    constant uint& block [[buffer(8)]],
    constant float& weight [[buffer(9)]],
    constant uint& weighted [[buffer(10)]],
    constant uint& rounded [[buffer(11)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x >= (seen + at.y) / block) return;
    device const T* k = keys + (size_t)at.x * dim;
    float sum = 0.0f;
    for (uint h = 0u; h < heads; ++h) {
        device const float* qh = q + ((size_t)at.y * heads + h) * dim;
        float dot = 0.0f;
        for (uint i = 0u; i < dim; ++i) {
            dot += rounded != 0u ? float(half(qh[i])) * float(half(k[i])) : qh[i] * float(k[i]);
        }
        sum += max(dot, 0.0f) * (weighted != 0u ? weights[(size_t)at.y * heads + h] : weight);
    }
    scores[(size_t)at.y * stride + at.x] = sum;
}

template [[host_name("block_score_half")]] kernel void block_score<half>(
    device const float*, device const half*, device float*, device const float*,
    constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,
    constant float&, constant uint&, constant uint&, uint2);
template [[host_name("block_score_f32")]] kernel void block_score<float>(
    device const float*, device const float*, device float*, device const float*,
    constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,
    constant float&, constant uint&, constant uint&, uint2);

// One threadgroup a token, or `lists` of them: the `kept` best of the blocks it scores,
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
    constant uint& seen [[buffer(3)]],
    constant uint& block [[buffer(4)]],
    constant uint& kept [[buffer(5)]],
    constant uint& lists [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint reached[32];
    threadgroup uint above[256];
    threadgroup uint equal[256];
    const uint finished = (seen + t / lists) / block;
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

// `block_top` where ggml-metal sorts the row, which settles what a tie at
// the cut keeps: `moe_sorted_top` by `sorted` at once. The blocks a token
// does not see are masked there, which changes nothing in the sort
// (`frink_quant::tie_order::Columns`). One simdgroup a threadgroup.
kernel void block_top_sorted(
    device const uint* scores [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    constant uint& stride [[buffer(2)]],
    constant uint& seen [[buffer(3)]],
    constant uint& block [[buffer(4)]],
    constant uint& kept [[buffer(5)]],
    constant uint& lists [[buffer(6)]],
    constant uint& sorted [[buffer(7)]],
    threadgroup float* row [[threadgroup(0)]],
    threadgroup uint* order [[threadgroup(1)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint finished = (seen + t / lists) / block;
    if (finished <= kept) return;
    device const uint* s = scores + (size_t)t * stride;
    device uint* out = ids + (size_t)t * kept;
    threadgroup uint* bits = (threadgroup uint*)row;
    for (uint b = lane; b < finished; b += 32u) bits[b] = s[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_sorted_top(row, order, finished, kept, sorted, lane, (device int*)out);
    if (lane != 0u) return;
    uint in[4] = {0u, 0u, 0u, 0u};
    for (uint i = 0u; i < kept; ++i) in[out[i] / 32u] |= 1u << (out[i] % 32u);
    uint at = 0u;
    for (uint b = 0u; b < finished; ++b) {
        if ((in[b / 32u] >> (b % 32u) & 1u) != 0u) out[at++] = b;
    }
}

// `to[i] = from[i]`, the two ranges apart, whatever the 4 bytes are.
kernel void block_take(
    const device uint* from [[buffer(0)]],
    device uint* to [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) to[i] = from[i];
}
"#
);

/// Threads of `block_top`: its arrays hold one entry each.
const TOP_THREADS: usize = 256;

/// What `block_top_sorted` has room to mark as kept.
const SORTED_COLUMNS: usize = 128;

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, BLOCK_INDEX_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// How the block that a token is in counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Own {
    /// It is read while unfinished, and scored by the token that finishes it.
    Scored,
    /// It is read whatever it scores, and so not scored by that token either.
    Read,
    /// It is scored from its first position on, by those the token sees, and
    /// read only if it is kept.
    Begun,
}

impl Own {
    /// What a token adds to the positions it sees, itself among them: the
    /// blocks it scores are the whole ones of the sum.
    pub(crate) fn beyond(self, block: usize) -> i32 {
        match self {
            Self::Scored => 0,
            Self::Read => -1,
            Self::Begun => block as i32 - 1,
        }
    }

    /// [`Self::beyond`] added to `seen`.
    fn of(self, seen: usize, block: usize) -> usize {
        (seen as i64 + i64::from(self.beyond(block))) as usize
    }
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
    /// The host twin of [`Own::Scored`] and [`Own::Read`] is
    /// `frink_models::pooled_index::Own`.
    pub own: Own,
}

impl Blocks {
    /// The blocks scored by a token that sees `seen` positions, itself
    /// among them.
    pub(crate) fn scored(&self, seen: usize) -> usize {
        self.own.of(seen, self.block) / self.block
    }
}

/// The blocks' keys.
#[derive(Clone, Copy)]
pub(crate) enum BlockKeys<'a> {
    Half(At<'a>),
    F32(At<'a>),
}

impl<'a> BlockKeys<'a> {
    pub(crate) fn of(keys: &'a RowStore) -> Self {
        match keys.is_half() {
            true => Self::Half(At::of(&keys.buf)),
            false => Self::F32(At::of(&keys.buf)),
        }
    }
}

/// The one width of key `kernel_lightning_indexer` takes
/// (`OP_LIGHTNING_INDEXER_DK`, `ggml-metal-impl.h`). For another libllama
/// scores on its CPU, which rounds nothing. The kernel rounds the queries
/// and the keys, whatever they are cached as.
const LIGHTNING_INDEXER_DIM: usize = 128;

/// What a head's match with a block's key counts for in its score.
#[derive(Clone, Copy)]
pub(crate) enum HeadWeights<'a> {
    /// Qwen4's, whose graph fills the indexer's weights with one value.
    One(f32),
    /// `[n][heads]`, of either sign.
    PerToken(At<'a>),
}

/// Blocks a row of the scores has room for: a power of two, so that a
/// growing sequence takes few sizes from the scratch pool.
pub(crate) fn score_stride(finished: usize) -> usize {
    finished.next_power_of_two()
}

/// [`encode_select_weighted`] with every head's score weighed
/// `1 / sqrt(dim)` and its blocks counted as [`Columns::Pools`], Qwen4's.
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
    let keys = BlockKeys::Half(keys);
    encode_select_weighted(
        enc,
        dev,
        q,
        keys,
        scores,
        ids,
        stride,
        n,
        start,
        (ix, Columns::Pools),
        one,
    )
}

/// `block_score` and `block_top` for the `n` tokens from position `start` on:
/// `ids` gets `[n][kept]`, `scores` is `[n][stride]` of scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_select_weighted(
    enc: &Enc,
    dev: &Dev,
    q: At<'_>,
    keys: BlockKeys<'_>,
    scores: At<'_>,
    ids: At<'_>,
    stride: usize,
    n: usize,
    start: usize,
    (ix, columns): (Blocks, Columns),
    weights: HeadWeights<'_>,
) -> Result<(), MetalError> {
    let scored = ix.scored(start + n);
    // What the first token sees of the positions whose blocks it scores.
    let seen = ix.own.of(start + 1, ix.block);
    let (kernel, keys) = match keys {
        BlockKeys::Half(keys) => ("block_score_half", keys),
        BlockKeys::F32(keys) => ("block_score_f32", keys),
    };
    pipe(enc, dev, kernel)?;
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
            u(seen),
            u(ix.block),
            f(one),
            u(usize::from(per_token.is_some())),
            u(usize::from(ix.dim == LIGHTNING_INDEXER_DIM)),
        ],
    );
    dispatch_counted(enc, size(scored.div_ceil(64), n), size(64, 1));
    let columns = columns.count(start + n, ix.block);
    let ties = TieOrder::of_metal_top_k(columns, argsort_threads(dev));
    let (at, rule) = ((n, start), (ix, 1));
    encode_top(enc, dev, [scores, ids], stride, at, rule, ties)
}

/// `block_top` alone, over scores that are there: `ids` gets
/// `[n][lists][kept]` of `scores`, `[n][lists][stride]`, of equal ones what `ties`
/// has first.
pub(crate) fn encode_top(
    enc: &Enc,
    dev: &Dev,
    bufs: [At<'_>; 2],
    stride: usize,
    (n, start): (usize, usize),
    (ix, lists): (Blocks, usize),
    ties: TieOrder,
) -> Result<(), MetalError> {
    let seen = ix.own.of(start + 1, ix.block);
    let consts = [stride, seen, ix.block, ix.kept, lists].map(u);
    let threads = match ties {
        TieOrder::LowestIndex => {
            pipe(enc, dev, "block_top")?;
            bind(enc, &bufs, &consts);
            TOP_THREADS
        }
        TieOrder::MetalSort { .. } => {
            let scored = ix.scored(start + n);
            if scored > SORTED_COLUMNS {
                return Err(MetalError::Unsupported("a sort of more blocks than ggml's"));
            }
            pipe(enc, dev, "block_top_sorted")?;
            bind(enc, &bufs, &consts);
            bind_ties(enc, ties, scored, 7)?;
            // SAFETY: a float for each block the last token scores, and no
            // token of the batch scores more.
            unsafe {
                enc.setThreadgroupMemoryLength_atIndex((scored * 4).next_multiple_of(16), 0);
            }
            32
        }
    };
    dispatch_counted(enc, size(n * lists, 1), size(threads, 1));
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
    /// at the one width it takes, however the heads are weighed, and the
    /// keys too where they are f32.
    #[test]
    #[ignore = "needs Metal"]
    fn a_score_is_of_halves_only_where_ggml_metal_makes_it() {
        let x = 1.0 + 1.0 / 4096.0;
        for (dim, per_token, key, each) in [
            (128, true, None, 1.0),
            (128, false, None, 1.0),
            (64, true, None, x),
            (128, true, Some(x), 1.0),
            (64, true, Some(x), x * x),
        ] {
            let ix = Blocks {
                block: 1,
                kept: 1,
                heads: 1,
                dim,
                own: Own::Scored,
            };
            let mut got = Vec::new();
            run(|enc, dev| {
                let ones = vec![half::f16::ONE; 2 * dim];
                let keys = match key {
                    None => crate::attn::upload_f16(dev, &ones).unwrap(),
                    Some(key) => buf(dev, &vec![key; 2 * dim]),
                };
                let (q, one) = (buf(dev, &vec![x; dim]), buf(dev, &[1.0]));
                let (scores, ids) = (buf(dev, &[0.0; 2]), buf(dev, &[0.0]));
                let [q, k, s, i] = [&q, &keys, &scores, &ids].map(|b| At::of(b));
                let w = match per_token {
                    true => HeadWeights::PerToken(At::of(&one)),
                    false => HeadWeights::One(1.0),
                };
                let k = match key {
                    None => BlockKeys::Half(k),
                    Some(_) => BlockKeys::F32(k),
                };
                encode_select_weighted(enc, dev, q, k, s, i, 2, 1, 1, (ix, Columns::Cells), w)
                    .unwrap();
                got = vec![scores];
            });
            let want = dim as f32 * each;
            for got in read(&got[0], 2) {
                let what = format!("{dim} wide, a weight a token: {per_token}, key {key:?}");
                assert!((got / want - 1.0).abs() < 1e-6, "{what}: {got}, not {want}");
            }
        }
    }
}
