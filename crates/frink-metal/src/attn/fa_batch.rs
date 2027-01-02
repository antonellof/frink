//! Attention of fewer than 20 queries, in the steps ggml-metal takes:
//! `kernel_flash_attn_ext_vec` and `kernel_flash_attn_ext_vec_reduce`
//! (`kernels/fa_vec_common.metal`, `kernels/fa_aux.metal`).
//!
//! Each (query, head) has 32 threadgroups. One takes every 32nd tile of 32
//! keys and leaves its output, the sum of its weights and its largest score;
//! a second kernel adds the 32 up over the lanes of a simdgroup. How many
//! keys a simdgroup scores at once (`NE`) decides the order its lanes add up
//! in: it goes by the width, and from 1024 cells on by upstream's table
//! ([`super::fa_batch_table`]) for the GPU family, the cache's type and the
//! batch. Upstream's `Q`, the queries of a threadgroup, moves no result and is
//! read only where it decides that the threadgroup memory is too small.

use super::encode::{AttnMask, RowsAt};
use super::fa_batch_table::TUNED;
use super::score::{score_msl, ScoreArgs};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, memory_barrier_resources, MetalError};
use crate::kv_wire::MetalKvDtype;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLGPUFamily, MTLSize,
};
use std::ptr::NonNull;
use std::sync::OnceLock;

/// Queries from which ggml-metal takes its tiled kernels
/// (`ggml_metal_op_flash_attn_ext_use_vec`).
pub(crate) const TILED_FROM: u32 = 20;

/// Threadgroups a (query, head).
const NWG: usize = 32;

/// Simdgroups a threadgroup, for a cache `cells` long: one, and more where
/// 32 threadgroups have more than two tiles each.
fn simdgroups(cells: u32) -> u32 {
    let mut nsg = 1;
    while 2 * NWG as u32 * nsg * 32 < cells && nsg < 4 {
        nsg *= 2;
    }
    nsg
}

/// The GPU's family as upstream numbers it: the highest Apple one, or 0.
pub(super) fn gpu_family() -> u8 {
    static FAMILY: OnceLock<u8> = OnceLock::new();
    *FAMILY.get_or_init(|| {
        let device = MTLCreateSystemDefaultDevice();
        let has = |n: &u8| {
            let family = MTLGPUFamily(MTLGPUFamily::Apple1.0 + isize::from(*n) - 1);
            device.as_ref().is_some_and(|d| d.supportsFamily(family))
        };
        (1..=21).rev().find(has).unwrap_or(0)
    })
}

/// `fa_vec_baseline_ne`, for heads whose keys and values are as wide.
fn untuned(width: u32) -> u8 {
    match width {
        128 | 256 | 512 => 1,
        64 => 2,
        _ => 4,
    }
}

/// Keys a simdgroup scores at once: `fa_vec_pick`, and the untuned number
/// where the tuned threadgroup would not fit in `most` bytes.
fn keys_at_once(family: u8, kv: MetalKvDtype, width: u32, cells: u32, n_q: u32, most: usize) -> u8 {
    let bucket = |edges: &[u32], n: u32| edges.iter().take_while(|&&e| n >= e).count() as u8;
    let (long, batch) = (
        bucket(&[1024, 4096, 16384], cells) as i8,
        bucket(&[2, 3, 4, 5], n_q),
    );
    if long == 0 {
        return untuned(width);
    }
    // Frink's `fp8` is stored as Q8_0.
    let kv = match kv {
        MetalKvDtype::Fp8 => MetalKvDtype::Q8_0,
        other => other,
    };
    let row = |cells: i8, queries: u8| {
        let key = (family, kv, width, cells, queries);
        let of = TUNED.iter();
        of.clone()
            .find(|r| (r.0, r.1, u32::from(r.2), r.3, r.4) == key)
            .map(|r| r.5)
    };
    let Some((q, ne)) = row(long, batch).or_else(|| row(-1, batch.min(1))) else {
        return untuned(width);
    };
    let padded = width.next_multiple_of(128);
    let bytes = (padded + 4 * 32 + 2 * padded) * u32::from(q) * simdgroups(cells) * 2;
    match bytes.next_multiple_of(16) as usize > most {
        true => untuned(width),
        false => ne,
    }
}

/// Cells of upstream's cache view: the ones in use, in steps of 256. A window
/// has a cache of its own, as long as the window and the 512 tokens of a
/// default micro-batch.
fn cells(used: u32, window: u32) -> u32 {
    let used = used.next_multiple_of(256);
    match window {
        0 => used,
        w => used.min((w + 512).next_multiple_of(256)),
    }
}

/// What `kernel_flash_attn_ext_vec` reads.
#[repr(C)]
#[derive(Clone, Copy)]
struct Args {
    n_heads: u32,
    n_kv_heads: u32,
    n_q: u32,
    /// The first query's position, and the one of the cache's row 0.
    before: u32,
    first: u32,
    window: u32,
    has_sinks: u32,
}

const SRC: &str = concat!(
    score_msl!(),
    r#"
#define FOR_UNROLL _Pragma("clang loop unroll(full)") for

constant uint NWG = 32u;
constant uint C = 32u;
constant float LEAST = -FLT_MAX / 2;

struct VecArgs {
    uint n_heads;
    uint n_kv_heads;
    uint n_q;
    uint before;
    uint first;
    uint window;
    uint has_sinks;
};

// The score before the mask. Upstream adds the mask, 0 here, in the same
// kernel: by `fma`, or after the softcap, whose scale it has divided already.
static inline float score_of(float qk, constant ScoreArgs& a) {
    if (a.softcap > 0.0f) return a.softcap * precise::tanh(qk * (a.scale / a.softcap));
    return fma(qk, a.scale, 0.0f);
}

template <uint D, uint NE>
kernel void gqa_batch_vec(
    device const float* q [[buffer(0)]],
    device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device float* parts [[buffer(3)]],
    constant VecArgs& a [[buffer(4)]],
    constant ScoreArgs& score_args [[buffer(9)]],
    device const float* sinks [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    threadgroup float4* shared [[threadgroup(0)]]
) {
    constexpr uint D4 = D / 4u;
    constexpr uint NL = 32u / NE;
    constexpr uint SL = D4 / NL;

    const uint qi = tgpig.x;
    const uint h = tgpig.y;
    const uint iwg = tgpig.z;
    const uint seen = a.before + qi + 1u;
    const uint from = max(a.first, (a.window > 0u && seen > a.window) ? seen - a.window : 0u);

    // the query, then for each simdgroup its scores and its output
    threadgroup float4* sq4 = shared;
    threadgroup float* ss = (threadgroup float*)(shared + D4 + sgitg * (C / 4u + D4));
    threadgroup float4* so4 = shared + D4 + sgitg * (C / 4u + D4) + C / 4u;

    device const float4* q4 = (device const float4*)(q + (qi * a.n_heads + h) * D);
    for (uint i = sgitg * 32u + tiisg; i < D4; i += nsg * 32u) sq4[i] = load_query(q4[i], score_args);
    for (uint i = tiisg; i < D4; i += 32u) so4[i] = 0.0f;
    ss[tiisg] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tx = tiisg % NL;
    const uint ty = tiisg / NL;
    const uint row4 = a.n_kv_heads * D4;
    const uint kv_h = h / max(a.n_heads / max(a.n_kv_heads, 1u), 1u);
    device const half4* k4 = (device const half4*)k + kv_h * D4 + tx;
    device const half4* v4 = (device const half4*)v + kv_h * D4 + tx;

    float S = 0.0f;
    float M = LEAST;

    for (uint tile = iwg * nsg + sgitg; tile * C < seen; tile += NWG * nsg) {
        const uint ic = tile * C;
        if (ic + C <= from) continue;

        float qk[C / NE];
        FOR_UNROLL (uint cc = 0u; cc < C / NE; ++cc) {
            const uint key = ic + NE * cc + ty;
            qk[cc] = 0.0f;
            if (key >= from && key < seen) {
                FOR_UNROLL (uint ii = 0u; ii < SL; ++ii) {
                    qk[cc] += dot(float4(k4[(key - a.first) * row4 + ii * NL]), sq4[ii * NL + tx]);
                }
            }
            if (NE == 1u) {
                qk[cc] = simd_sum(qk[cc]);
            } else {
                if (NE <= 2u) qk[cc] += simd_shuffle_down(qk[cc], 8);
                qk[cc] += simd_shuffle_down(qk[cc], 4);
                qk[cc] += simd_shuffle_down(qk[cc], 2);
                qk[cc] += simd_shuffle_down(qk[cc], 1);
                qk[cc] = simd_shuffle(qk[cc], NL * ty);
            }
        }
        const uint own = ic + NE * tx + ty;
        ss[NE * tx + ty] = (own >= from && own < seen) ? score_of(qk[tx], score_args) : -INFINITY;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float m = M;
        const float s = ss[tiisg];
        M = simd_max(max(M, s));
        const float ms = exp(m - M);
        const float vs = exp(s - M);
        S = S * ms + simd_sum(vs);
        ss[tiisg] = vs;
        if (ty == 0u) {
            FOR_UNROLL (uint ii = 0u; ii < SL; ++ii) so4[ii * NL + tx] *= ms;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float4 lo[SL];
        // With nothing to shuffle, upstream's compiler adds the values to the
        // output one by one, and not their sum.
        FOR_UNROLL (uint ii = 0u; ii < SL; ++ii) lo[ii] = NE == 1u ? so4[ii * NL + tx] : float4(0.0f);
        FOR_UNROLL (uint cc = 0u; cc < C / NE; ++cc) {
            const uint key = ic + NE * cc + ty;
            if (key >= from && key < seen) {
                FOR_UNROLL (uint ii = 0u; ii < SL; ++ii) {
                    lo[ii] = fma(float4(v4[(key - a.first) * row4 + ii * NL]), float4(ss[NE * cc + ty]), lo[ii]);
                }
            }
        }
        FOR_UNROLL (uint ii = 0u; ii < SL; ++ii) {
            if (NE > 1u) lo[ii] += simd_shuffle_down(lo[ii], 16);
            if (NE > 2u) lo[ii] += simd_shuffle_down(lo[ii], 8);
        }
        if (ty == 0u) {
            FOR_UNROLL (uint ii = 0u; ii < SL; ++ii) {
                so4[ii * NL + tx] = NE == 1u ? lo[ii] : so4[ii * NL + tx] + lo[ii];
            }
        }
    }

    // gpt-oss's sink: one more score, with no value.
    if (a.has_sinks != 0u && sgitg == 0u && iwg == 0u) {
        const float m = M;
        const float s = tiisg == 0u ? sinks[h] : LEAST;
        M = simd_max(max(M, s));
        const float ms = exp(m - M);
        const float vs = exp(s - M);
        S = S * ms + simd_sum(vs);
        if (ty == 0u) {
            FOR_UNROLL (uint ii = 0u; ii < SL; ++ii) so4[ii * NL + tx] *= ms;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0u) {
        ss[0] = S;
        ss[1] = M;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = nsg / 2u; r > 0u; r >>= 1) {
        if (sgitg < r) {
            const uint next = r * (C / 4u + D4);
            threadgroup const float* s1 = ss + next * 4u;
            const float S0 = ss[0];
            const float S1 = s1[0];
            const float M0 = ss[1];
            const float M1 = s1[1];
            const float Mx = max(M0, M1);
            const float ms0 = exp(M0 - Mx);
            const float ms1 = exp(M1 - Mx);
            const float Sx = S0 * ms0 + S1 * ms1;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (tiisg == 0u) {
                ss[0] = Sx;
                ss[1] = Mx;
            }
            for (uint i = tiisg; i < D4; i += 32u) so4[i] = so4[i] * ms0 + so4[i + next] * ms1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgitg == 0u) {
        const uint row = qi * a.n_heads + h;
        device float4* to = (device float4*)parts + row * D4 * NWG;
        for (uint i = tiisg; i < D4; i += 32u) to[NWG * i + iwg] = so4[i];
        if (tiisg == 0u) {
            device float* of = parts + a.n_q * a.n_heads * D * NWG + row * 2u * NWG + 2u * iwg;
            of[0] = ss[0];
            of[1] = ss[1];
        }
    }
}

typedef decltype(gqa_batch_vec<128u, 1u>) batch_vec_t;
template [[host_name("gqa_batch_vec_d32_ne4")]] kernel batch_vec_t gqa_batch_vec<32u, 4u>;
template [[host_name("gqa_batch_vec_d64_ne2")]] kernel batch_vec_t gqa_batch_vec<64u, 2u>;
template [[host_name("gqa_batch_vec_d64_ne4")]] kernel batch_vec_t gqa_batch_vec<64u, 4u>;
template [[host_name("gqa_batch_vec_d96_ne4")]] kernel batch_vec_t gqa_batch_vec<96u, 4u>;
template [[host_name("gqa_batch_vec_d128_ne1")]] kernel batch_vec_t gqa_batch_vec<128u, 1u>;
template [[host_name("gqa_batch_vec_d128_ne2")]] kernel batch_vec_t gqa_batch_vec<128u, 2u>;
template [[host_name("gqa_batch_vec_d128_ne4")]] kernel batch_vec_t gqa_batch_vec<128u, 4u>;
template [[host_name("gqa_batch_vec_d256_ne1")]] kernel batch_vec_t gqa_batch_vec<256u, 1u>;
template [[host_name("gqa_batch_vec_d256_ne2")]] kernel batch_vec_t gqa_batch_vec<256u, 2u>;
template [[host_name("gqa_batch_vec_d256_ne4")]] kernel batch_vec_t gqa_batch_vec<256u, 4u>;
template [[host_name("gqa_batch_vec_d512_ne1")]] kernel batch_vec_t gqa_batch_vec<512u, 1u>;
template [[host_name("gqa_batch_vec_d512_ne2")]] kernel batch_vec_t gqa_batch_vec<512u, 2u>;
template [[host_name("gqa_batch_vec_d512_ne4")]] kernel batch_vec_t gqa_batch_vec<512u, 4u>;

kernel void gqa_batch_vec_reduce(
    device const float* parts [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint2& rows_width [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint iwg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    const uint D = rows_width.y;
    device const float* of = parts + rows_width.x * D * NWG + row * 2u * NWG + 2u * iwg;
    float S = of[0];
    const float M = of[1];
    const float m = simd_max(M);
    const float ms = exp(M - m);
    S = simd_sum(S * ms);
    S = S == 0.0f ? 0.0f : 1.0f / S;
    device const float4* from = (device const float4*)parts + row * (D / 4u) * NWG;
    device float4* to = (device float4*)out + row * (D / 4u);
    for (uint i = sgitg; i < D / 4u; i += nsg) {
        const float4 v = simd_sum(from[i * NWG + iwg] * ms);
        if (iwg == 0u) to[i] = v * S;
    }
}
"#
);

/// The kernel of a width and `NE`; upstream's `fa_vec_legal_ne`.
fn name(head_dim: u32, ne: u8) -> Option<&'static str> {
    Some(match (head_dim, ne) {
        (32, 4) => "gqa_batch_vec_d32_ne4",
        (64, 2) => "gqa_batch_vec_d64_ne2",
        (64, 4) => "gqa_batch_vec_d64_ne4",
        (96, 4) => "gqa_batch_vec_d96_ne4",
        (128, 1) => "gqa_batch_vec_d128_ne1",
        (128, 2) => "gqa_batch_vec_d128_ne2",
        (128, 4) => "gqa_batch_vec_d128_ne4",
        (256, 1) => "gqa_batch_vec_d256_ne1",
        (256, 2) => "gqa_batch_vec_d256_ne2",
        (256, 4) => "gqa_batch_vec_d256_ne4",
        (512, 1) => "gqa_batch_vec_d512_ne1",
        (512, 2) => "gqa_batch_vec_d512_ne2",
        (512, 4) => "gqa_batch_vec_d512_ne4",
        _ => return None,
    })
}

/// Whether a batch of `n_q` queries of `head_dim` is this kernel's.
pub(crate) fn selected(head_dim: u32, n_q: u32) -> bool {
    n_q < TILED_FROM && matches!(head_dim, 32 | 64 | 96 | 128 | 256 | 512)
}

/// The order of one attention's sums.
#[derive(Clone, Copy, Debug)]
pub(super) struct Order {
    /// Keys a simdgroup scores at once.
    pub ne: u8,
    /// Simdgroups a threadgroup.
    pub nsg: u32,
}

impl Order {
    /// Upstream's on this device, for a batch that ends at cell `used`.
    fn here(
        device: &ProtocolObject<dyn MTLDevice>,
        kv: MetalKvDtype,
        width: u32,
        used: u32,
        window: u32,
        n_q: u32,
    ) -> Self {
        let cells = cells(used, window);
        let most = device.maxThreadgroupMemoryLength();
        Self {
            ne: keys_at_once(gpu_family(), kv, width, cells, n_q, most),
            nsg: simdgroups(cells),
        }
    }
}

/// Floats that the threadgroups of `n_q` queries leave for the second kernel.
fn parts_len(n_heads: usize, head_dim: usize, n_q: usize) -> usize {
    n_heads * n_q * NWG * (head_dim + 2)
}

/// Floats of a buffer for the answers to `batches`, one of queries for each
/// sequence: a row for every query, and after the last row the room in which
/// [`encode`] adds up. As in ggml-metal it is the output's own, so a run that
/// gives every layer the same output has the room once, and whoever orders the
/// layers by their output has ordered this too.
pub(crate) fn answer_len(n_heads: usize, head_dim: usize, batches: &[usize]) -> usize {
    let rows = batches.iter().sum::<usize>() * n_heads * head_dim;
    let small = batches
        .iter()
        .filter(|&&n| selected(head_dim as u32, n as u32));
    rows + parts_len(n_heads, head_dim, small.sum::<usize>().min(AT_ONCE))
}

/// Queries of several sequences that have room beside each other: as many as
/// one of them can bring.
pub(super) const AT_ONCE: usize = TILED_FROM as usize - 1;

/// One sequence's queries: `before` rows of its store come before the first
/// one's.
#[derive(Clone, Copy)]
pub(super) struct Queries<'a> {
    pub(super) q: RowsAt<'a>,
    pub(super) k: &'a ProtocolObject<dyn MTLBuffer>,
    pub(super) v: &'a ProtocolObject<dyn MTLBuffer>,
    pub(super) out: RowsAt<'a>,
    pub(super) n_q: u32,
    pub(super) before: u32,
}

/// The sequences beside each other, no more than [`AT_ONCE`] queries in all,
/// each with a part of its own of the room at `parts` ([`answer_len`]). In
/// `order`, or without one in upstream's.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    lanes: &[Queries<'_>],
    parts: RowsAt<'_>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    score: ScoreArgs,
    mask: AttnMask<'_>,
    kv: MetalKvDtype,
    order: Option<Order>,
) -> Result<(), MetalError> {
    let (heads, width) = (n_heads as usize, head_dim as usize);
    let queries = lanes.iter().map(|l| l.n_q as usize).sum::<usize>();
    let end = parts.bytes + parts_len(heads, width, queries) * 4;
    // The kernels write there whatever its length is.
    if end > parts.buf.length() {
        return Err(MetalError::Unsupported(
            "an attention answer without the room to add it up in",
        ));
    }
    let size = |width, height, depth| MTLSize {
        width,
        height,
        depth,
    };
    let mut at = parts.bytes;
    let mut rooms = Vec::with_capacity(lanes.len());
    for lane in lanes {
        let (n_q, before) = (lane.n_q, mask.first + lane.before);
        let upstreams = || Order::here(device, kv, head_dim, before + n_q, mask.window, n_q);
        let Order { ne, nsg } = order.unwrap_or_else(upstreams);
        let name = name(head_dim, ne).ok_or(MetalError::CommandFailed)?;
        let nsg = nsg as usize;
        let pipe = ensure_pipeline(device, SRC, name)?;
        encoder.setComputePipelineState(&pipe.0);
        let mut args = Args {
            n_heads,
            n_kv_heads,
            n_q,
            before,
            first: mask.first,
            window: mask.window,
            has_sinks: u32::from(mask.sinks.is_some()),
        };
        // SAFETY: arguments bound as `crate::host_copy` says; `gqa_batch_vec`
        // takes `ScoreArgs` at 9. The room ends inside its buffer, by the
        // check above.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(lane.q.buf), lane.q.bytes, 0);
            encoder.setBuffer_offset_atIndex(Some(lane.k), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(lane.v), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(parts.buf), at, 3);
            encoder.setBytes_length_atIndex(
                NonNull::from(&mut args).cast(),
                std::mem::size_of::<Args>(),
                4,
            );
            super::encode::bind_score(encoder, &score);
            encoder.setBuffer_offset_atIndex(Some(mask.sinks.unwrap_or(lane.q.buf)), 0, 10);
            encoder.setThreadgroupMemoryLength_atIndex((width + nsg * (32 + width)) * 4, 0);
        }
        dispatch_counted(
            encoder,
            size(n_q as usize, heads, NWG),
            size(32 * nsg, 1, 1),
        );
        rooms.push(at);
        at += parts_len(heads, width, n_q as usize) * 4;
    }
    memory_barrier_resources(encoder, &[parts.buf]);

    let pipe = ensure_pipeline(device, SRC, "gqa_batch_vec_reduce")?;
    encoder.setComputePipelineState(&pipe.0);
    let most = pipe.0.maxTotalThreadsPerThreadgroup() / 32;
    let across = (width / 4).min(most).clamp(1, 32);
    for (lane, room) in lanes.iter().zip(rooms) {
        let rows = heads * lane.n_q as usize;
        let mut shape = [rows as u32, head_dim];
        // SAFETY: arguments bound as `crate::host_copy` says.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(parts.buf), room, 0);
            encoder.setBuffer_offset_atIndex(Some(lane.out.buf), lane.out.bytes, 1);
            encoder.setBytes_length_atIndex(NonNull::from(&mut shape).cast(), 8, 2);
        }
        dispatch_counted(encoder, size(rows, 1, 1), size(32 * across, 1, 1));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's loop over `2*nwg*nsg*ncpsg < ne11`, at its edges.
    #[test]
    fn more_simdgroups_only_for_a_long_cache() {
        let of = |cells| simdgroups(cells);
        assert_eq!([of(256), of(2048), of(2304)], [1, 1, 2]);
        assert_eq!([of(4096), of(4352), of(1 << 20)], [2, 4, 4]);
    }

    /// `fa_vec_pick` at the edges of its buckets: no row below 1024 cells, a
    /// row of the bucket, the row of every length, and none for a family
    /// nobody measured.
    #[test]
    fn the_table_is_read_as_upstream_reads_it() {
        use MetalKvDtype::{Fp8, F16, Q8_0};
        let of = |family, kv, width, cells, n_q| keys_at_once(family, kv, width, cells, n_q, 32768);
        assert_eq!([of(10, F16, 64, 768, 8), of(10, F16, 64, 1024, 8)], [2, 4]);
        // (1, 1) has a row of its own, (1, 4) another, (2, _) the default.
        assert_eq!([of(10, F16, 64, 1024, 2), of(10, F16, 64, 4096, 2)], [2, 4]);
        assert_eq!(
            [of(10, F16, 128, 1024, 3), of(10, F16, 128, 1024, 5)],
            [4, 1]
        );
        assert_eq!(
            [of(10, F16, 128, 16128, 1), of(10, F16, 128, 16384, 1)],
            [4, 2]
        );
        assert_eq!([of(5, F16, 64, 4096, 8), of(11, F16, 64, 4096, 8)], [2, 2]);
        assert_eq!(of(10, Fp8, 512, 16384, 3), of(10, Q8_0, 512, 16384, 3));
        // (4, 2) at four simdgroups takes 53248 bytes.
        assert_eq!(
            [of(10, F16, 512, 4096, 4), of(10, F16, 512, 4352, 4)],
            [2, 1]
        );
    }

    /// Every number the table can give has a kernel.
    #[test]
    fn every_row_of_the_table_has_a_kernel() {
        for &(family, _, width, _, _, (_, ne)) in TUNED {
            assert!(
                name(u32::from(width), ne).is_some(),
                "{family} {width} {ne}"
            );
        }
        for width in [32, 64, 96, 128, 256, 512] {
            assert!(name(width, untuned(width)).is_some(), "{width}");
        }
    }

    #[test]
    fn a_window_has_a_cache_no_longer_than_it_needs() {
        assert_eq!(
            [cells(5, 0), cells(769, 0), cells(5000, 0)],
            [256, 1024, 5120]
        );
        assert_eq!([cells(5, 128), cells(5000, 128)], [256, 768]);
    }

    /// 20 queries are the tiled kernels', and so is a width upstream's vector
    /// kernel does not divide into lanes.
    #[test]
    fn the_batches_and_widths_upstream_takes() {
        assert!(selected(64, 1) && selected(64, 19) && selected(32, 8));
        assert!(!selected(64, 20) && !selected(48, 8) && !selected(16, 8));
    }

    /// Only batches that come here need room, and no more than stand beside
    /// each other.
    #[test]
    fn an_answer_has_room_for_what_runs_at_once() {
        let room = |rows: &[usize]| answer_len(4, 64, rows) - rows.iter().sum::<usize>() * 256;
        let one = 4 * 32 * 66;
        assert_eq!([room(&[1]), room(&[19]), room(&[20])], [one, 19 * one, 0]);
        assert_eq!([room(&[8, 24, 3]), room(&[1; 64])], [11 * one, 19 * one]);
        assert_eq!(answer_len(4, 48, &[8]), 8 * 4 * 48);
    }
}
