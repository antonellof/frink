//! The attention of a batch whose products ggml-metal multiplies in the
//! GEMM.
//!
//! ggml-metal has no flash attention with a bias
//! (`ggml_metal_device_supports_op`, `ggml_flash_attn_ext_has_bias`), so
//! llama.cpp leaves it off for this graph and builds `build_attn_mha`'s
//! other arm: `mul_mat(k, q)`, `soft_max_ext` over the mask with the bias
//! added, `mul_mat(v, p)`. Each product takes its kernel by the batch, as a
//! matrix does ([`crate::few_row`]). Where neither is the GEMM nothing is
//! rounded, and the decode kernel ([`crate::fa_vec_decode`]) computes the
//! same function a query at a time. Where they are, the queries and then
//! the probabilities are rounded in the GEMM's tiles, and this runs the
//! GEMM itself.
//!
//! The scores are `queries x heads x keys`. The queries are cut into
//! slices of [`QUERIES`], which changes no bit
//! (`gpu::tests::sliced`): the kernel is chosen by the whole batch, once.

use super::kernels::At;
use super::{zeroed, Buf, SlotShape};
use crate::attn::{MetalKvBuffers, RowsAt};
use objc2_metal::MTLBuffer;

use crate::bind::{bind, elementwise, f, row_threads, size, u, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::few_row::plane_takes_gemm;
use crate::gpu::{
    encode_gemm_tiles_at, ensure_pipeline, MetalError, MulMmSgLaunch, ResidentWeightBuffer,
};

/// Queries multiplied at a time: the rows of one simdgroup tile.
pub(super) const QUERIES: usize = 32;

/// What llama.cpp rounds the keys it reads up to (`get_n_kv`'s `n_pad`,
/// and the size of the sliding cache).
const KEYS_PAD: usize = 256;

/// Whether ggml-metal multiplies the attention of a batch of `rows` in the
/// GEMM, `keys` being all the cache holds with the batch in it. K·Q goes by
/// the head's width and P·V by the keys', which upstream counts padded: 40
/// keys are 256 wide, a whole number of the few-row kernel's steps.
pub(super) fn takes_gemm(head_dim: usize, keys: usize, rows: usize) -> Result<bool, MetalError> {
    let kq = plane_takes_gemm("F16", head_dim, rows);
    let pv = plane_takes_gemm("F16", keys.next_multiple_of(KEYS_PAD), rows);
    if kq != pv {
        return Err(MetalError::Unsupported(
            "inkling attention with one product of two in the GEMM",
        ));
    }
    Ok(kq)
}

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `[a][b][d]` to `[b][a][d]`.
kernel void ink_swap(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& a [[buffer(2)]],
    constant uint& b [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= a * b * d) return;
    const uint c = i % d;
    const uint row = i / d;
    y[((row % b) * a + row / b) * d + c] = x[i];
}

// `cont(transpose(v))`: the values `[key][channel]` from key `lo` on, as
// `[channel][key]`.
kernel void ink_values(
    device const half* v [[buffer(0)]],
    device half* vt [[buffer(1)]],
    constant uint& keys [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= keys * width) return;
    vt[i] = v[(size_t)(i % keys) * width + i / keys];
}

// `soft_max_ext(kq, mask + bias, scale)` with a zero sink, in place, one
// threadgroup a query and head. Query `row` stands at position `first +
// row` and reads the keys `lo ..`, back to `window` of them where it is
// not 0. A key it does not see has probability 0.
kernel void ink_probs(
    device float* scores [[buffer(0)]],
    device const float* table [[buffer(1)]],
    constant uint& keys [[buffer(2)]],
    constant uint& n_rows [[buffer(3)]],
    constant uint& n_head [[buffer(4)]],
    constant uint& extent [[buffer(5)]],
    constant uint& lo [[buffer(6)]],
    constant uint& first [[buffer(7)]],
    constant uint& window [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float red[32];
    const uint tg = threads.x;
    const uint row = at.x;
    const uint h = at.y;
    device float* s = scores + ((size_t)h * n_rows + row) * keys;
    device const float* bias = table + ((size_t)row * n_head + h) * (extent + 1u);
    const uint here = first + row;
    const uint end = min(here + 1u - lo, keys);
    const uint from = window != 0u && here + 1u > lo + window ? here + 1u - window - lo : 0u;
    float m = 0.0f;
    for (uint p = tid; p < keys; p += tg) {
        if (p >= from && p < end) {
            const float v = s[p] * scale + bias[min(here - lo - p, extent)];
            s[p] = v;
            m = max(m, v);
        }
    }
    m = simd_max(m);
    if (lane == 0u) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = simd_max(lane < n_sg ? red[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint p = tid; p < keys; p += tg) {
        const bool seen = p >= from && p < end;
        const float e = seen ? exp(s[p] - m) : 0.0f;
        s[p] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0u) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < n_sg ? red[lane] : 0.0f) + exp(-m);
    const float inv = 1.0f / sum;
    for (uint p = tid; p < keys; p += tg) {
        s[p] *= inv;
    }
}
"#;

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    use objc2_metal::MTLComputeCommandEncoder;
    enc.setComputePipelineState(&ensure_pipeline(dev, SRC, name)?.0);
    Ok(())
}

/// The keys the queries `from .. to` of a slot read: from the first the
/// first query sees to the last query itself.
fn keys_of(window: Option<usize>, from: usize, to: usize) -> std::ops::Range<usize> {
    window.map_or(0, |w| (from + 1).saturating_sub(w))..to
}

/// The buffers of one layer's attention, used again by the next. Sized by
/// the keys the batch reads, not by what the cache could hold.
pub(crate) struct AttendScratch {
    /// `[heads][QUERIES][head_dim]`, the queries and then the output.
    q: Buf,
    o: Buf,
    /// `[heads][QUERIES][keys]`.
    scores: Buf,
    /// `[kv_heads][head_dim][keys]` in half.
    values: Buf,
}

/// Floats of `(q or o, scores, values)` a batch of `rows` at `pos` needs
/// over `slots`.
pub(super) fn floats(slots: &[SlotShape], pos: usize, rows: usize) -> [usize; 3] {
    let max = |f: &dyn Fn(&SlotShape) -> usize| slots.iter().map(f).max().unwrap_or(0);
    let keys = |s: &SlotShape| keys_of(s.window, pos, pos + rows).len();
    let queries = rows.min(QUERIES);
    [
        max(&|s| s.n_head * queries * s.head_dim),
        max(&|s| s.n_head * queries * keys(s)),
        max(&|s| (s.n_head_kv * s.head_dim * keys(s)).div_ceil(2)),
    ]
}

impl AttendScratch {
    /// Whether every buffer is as long as `need`, and none twice as long.
    pub(super) fn holds(&self, need: [usize; 3]) -> bool {
        [&self.q, &self.scores, &self.values]
            .iter()
            .zip(need)
            .all(|(b, floats)| (floats * 4..=floats * 8).contains(&b.length()))
    }

    pub(super) fn bytes(&self) -> usize {
        [&self.q, &self.o, &self.scores, &self.values]
            .iter()
            .map(|b| b.length())
            .sum()
    }

    pub(super) fn new(dev: &Dev, need: [usize; 3]) -> Result<Self, MetalError> {
        let [q, scores, values] = need;
        Ok(Self {
            q: zeroed(dev, q)?,
            o: zeroed(dev, q)?,
            scores: zeroed(dev, scores)?,
            values: zeroed(dev, values)?,
        })
    }
}

/// One slot's attention of a batch: `rows` queries from position `pos`,
/// whose keys and values the cache already holds.
pub(super) struct Attend<'a> {
    pub shape: SlotShape,
    pub kv: &'a MetalKvBuffers,
    pub pos: usize,
    pub rows: usize,
    /// `[rows][n_head][head_dim]`, as `out`.
    pub q: At<'a>,
    /// `[rows][n_head][extent + 1]`.
    pub table: At<'a>,
    pub out: At<'a>,
}

impl Attend<'_> {
    /// Through the GEMM, `cut` queries at a time ([`QUERIES`]).
    pub(super) fn encode(
        &self,
        enc: &Enc,
        dev: &Dev,
        sc: &AttendScratch,
        cut: usize,
    ) -> Result<(), MetalError> {
        let SlotShape {
            n_head,
            n_head_kv,
            head_dim,
            extent,
            window,
        } = self.shape;
        let kv_w = n_head_kv * head_dim;
        let read = keys_of(window, self.pos, self.pos + self.rows);
        let (lo, keys) = (read.start, read.len());
        pipe(enc, dev, "ink_values")?;
        let v = At {
            buf: &self.kv.v,
            off: lo * kv_w * 2,
        };
        bind(enc, &[v, At::of(&sc.values)], &[u(keys), u(kv_w)]);
        elementwise(enc, keys * kv_w);

        for from in (0..self.rows).step_by(cut) {
            let n = cut.min(self.rows - from);
            let swap = |x: At<'_>, y: At<'_>, a: usize, b: usize| {
                pipe(enc, dev, "ink_swap")?;
                bind(enc, &[x, y], &[u(a), u(b), u(head_dim)]);
                elementwise(enc, a * b * head_dim);
                Ok::<_, MetalError>(())
            };
            let row = |at: At<'_>, width: usize| at.off + from * width * 4;
            let q = At {
                buf: self.q.buf,
                off: row(self.q, n_head * head_dim),
            };
            swap(q, At::of(&sc.q), n, n_head)?;
            for h in 0..n_head {
                // A head's keys where the cache holds them: its row is one
                // block of the position's.
                let k = MulMmSgLaunch {
                    weights: &[],
                    rows: keys,
                    row_bytes: kv_w * 2,
                    fn_name: "f16_mul_mm_sg",
                    block_bytes: kv_w * 2,
                    block_elems: head_dim,
                    scale: None,
                };
                let of = h / (n_head / n_head_kv);
                let at = (lo * kv_w + of * head_dim) * 2;
                let w = ResidentWeightBuffer::computed(self.kv.k.clone(), at);
                let x = RowsAt::after_f32(&sc.q, h * n * head_dim);
                let y = RowsAt::after_f32(&sc.scores, h * n * keys);
                encode_gemm_tiles_at(enc, dev, &k, &w, x, y, n)?;
            }
            pipe(enc, dev, "ink_probs")?;
            let table = At {
                buf: self.table.buf,
                off: row(self.table, n_head * (extent + 1)),
            };
            bind(
                enc,
                &[At::of(&sc.scores), table],
                &[
                    u(keys),
                    u(n),
                    u(n_head),
                    u(extent),
                    u(lo),
                    u(self.pos + from),
                    u(window.unwrap_or(0)),
                    f(1.0 / (head_dim as f32).sqrt()),
                ],
            );
            dispatch_counted(enc, size(n, n_head), size(row_threads(keys).min(256), 1));
            for h in 0..n_head {
                let v = MulMmSgLaunch {
                    weights: &[],
                    rows: head_dim,
                    row_bytes: keys * 2,
                    fn_name: "f16_mul_mm_sg",
                    block_bytes: 2,
                    block_elems: 1,
                    scale: None,
                };
                let of = h / (n_head / n_head_kv);
                let w = ResidentWeightBuffer::computed(sc.values.clone(), of * head_dim * keys * 2);
                let x = RowsAt::after_f32(&sc.scores, h * n * keys);
                let y = RowsAt::after_f32(&sc.o, h * n * head_dim);
                encode_gemm_tiles_at(enc, dev, &v, &w, x, y, n)?;
            }
            let out = At {
                buf: self.out.buf,
                off: row(self.out, n_head * head_dim),
            };
            swap(At::of(&sc.o), out, n_head, n)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
