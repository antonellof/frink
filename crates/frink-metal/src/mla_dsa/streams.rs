//! Several residual streams (`frink_models::mla_dsa::streams`), by how they
//! are mixed: by a point of a chart (`raon1-mini.cpp`), whose gates are made
//! here, by a softmax and Sinkhorn steps (`xing4-0.cpp`), or not at all
//! (`hy-v4.cpp`). The gates of the last two are `crate::streams`', and so are
//! the reduction and the write of all.

use std::sync::Arc;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState};

type Buffer = ProtocolObject<dyn MTLBuffer>;

use crate::bind::{bind, f, row_threads, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gdn_prefill::{cols_of, encode_gemm};
use crate::gpu::{ensure_pipeline, resident_f32_shared, MetalError, MulMmSgLaunch};
use crate::scratch_pool::Scratch;
use crate::streams::{
    self, encode_head_reduce, encode_reduce, encode_site_reduce, encode_write, HcForm, Steps,
    StreamBufs, MIX, MOST_STREAMS, STREAMS,
};

/// `hc_{attn,ffn}_{fn,base,scale}`, whose products are `SCALES` kinds of
/// weight.
pub struct StreamSite<'a, const SCALES: usize> {
    pub fun: MulMmSgLaunch<'a>,
    pub base: &'a Arc<[f32]>,
    /// The scales of the pre gates, the post gates and the mix, and on a
    /// chart the share of the mix before its sigmoid: as many as there are.
    pub scale: [f32; SCALES],
}

impl<const SCALES: usize> StreamSite<'_, SCALES> {
    fn fits(&self, width: usize, selectors: usize) -> bool {
        cols_of(&self.fun) == width && self.fun.rows == selectors && self.base.len() == selectors
    }
}

/// Before the attention and before the feed-forward, layer by layer.
pub type Sites<'a, const SCALES: usize> = Vec<[StreamSite<'a, SCALES>; 2]>;

pub struct ChartMetal<'a> {
    pub count: usize,
    /// `hyper_connection.{epsilon,magnitude}`.
    pub eps: f32,
    pub magnitude: f32,
    pub sites: Sites<'a, 4>,
    /// `[count][count - 1]`.
    pub helmert: &'a Arc<[f32]>,
}

/// Four streams.
pub struct SinkhornMetal<'a> {
    /// `hyper_connection.{sinkhorn_iterations,epsilon}`.
    pub iters: usize,
    pub eps: f32,
    pub rms_eps: f32,
    pub sites: Sites<'a, 3>,
    /// `[4 * n_embd]` ones: the streams' norm has no weight.
    pub ones: &'a Arc<[f32]>,
}

/// Streams that never mix.
pub struct ApartMetal<'a> {
    pub count: usize,
    /// Whether upstream's graph takes its fused reduction and write.
    pub fused: bool,
    /// `hyper_connection.{epsilon,magnitude}`.
    pub eps: f32,
    pub magnitude: f32,
    pub rms_eps: f32,
    pub sites: Sites<'a, 2>,
    /// `output_hc_{fn,base,scale}`.
    pub head: StreamSite<'a, 1>,
    /// `[count * n_embd]` ones, as [`SinkhornMetal::ones`].
    pub ones: &'a Arc<[f32]>,
}

pub enum StreamsMetal<'a> {
    Chart(ChartMetal<'a>),
    Apart(ApartMetal<'a>),
    Sinkhorn(SinkhornMetal<'a>),
}

/// A batch's.
mod slot {
    /// `[n][count][d]`.
    pub const STREAMS: usize = 0;
    /// A site's products, `[n][selectors]`, and the gates they give,
    /// `[pre | post | mix]`, which the next answer goes back by.
    pub const PICKED: usize = 1;
    pub const GATES: usize = 2;
    /// `1 / count`, once a stream.
    pub const MEAN: usize = 3;
    /// The streams normed, where a site's matrix reads them so.
    pub const NORMED: usize = 4;
}

impl StreamsMetal<'_> {
    /// The streams themselves, `[n][count][d]`.
    pub(super) fn rows(sc: &Scratch) -> &Buffer {
        sc.buf(slot::STREAMS)
    }

    pub(super) fn count(&self) -> usize {
        match self {
            Self::Chart(c) => c.count,
            Self::Apart(a) => a.count,
            Self::Sinkhorn(_) => STREAMS,
        }
    }

    fn selectors(&self) -> usize {
        match self {
            Self::Chart(c) => 2 * c.count + (c.count - 1) * (c.count - 1),
            Self::Apart(a) => 2 * a.count,
            Self::Sinkhorn(_) => MIX,
        }
    }

    fn gates(&self) -> usize {
        match self {
            Self::Chart(_) | Self::Sinkhorn(_) => (2 + self.count()) * self.count(),
            Self::Apart(a) => 2 * a.count,
        }
    }

    pub(super) fn fits(&self, d: usize, n_layer: usize) -> bool {
        if !(2..=MOST_STREAMS).contains(&self.count()) {
            return false;
        }
        let (width, selectors) = (self.count() * d, self.selectors());
        match self {
            Self::Chart(c) => {
                c.helmert.len() == c.count * (c.count - 1)
                    && c.sites.len() == n_layer
                    && c.sites.iter().flatten().all(|s| s.fits(width, selectors))
            }
            Self::Apart(a) => {
                a.ones.len() == width
                    && a.sites.len() == n_layer
                    && a.sites.iter().flatten().all(|s| s.fits(width, selectors))
                    && a.head.fits(width, a.count)
            }
            Self::Sinkhorn(k) => {
                k.ones.len() == width
                    && k.sites.len() == n_layer
                    && k.sites.iter().flatten().all(|s| s.fits(width, selectors))
            }
        }
    }

    /// A batch's scratch, every stream starting as the tokens' embedding.
    pub(super) fn begin(&self, dev: &Dev, rows: &[f32], d: usize) -> Result<Scratch, MetalError> {
        let (n, count) = (rows.len() / d, self.count());
        let normed = match self {
            Self::Chart(_) => 1,
            Self::Apart(_) | Self::Sinkhorn(_) => n * count * d,
        };
        let lens = [
            n * count * d,
            n * self.selectors(),
            n * self.gates(),
            count,
            normed,
        ];
        let sc = Scratch::take(dev, &lens).ok_or(MetalError::BufferAllocFailed)?;
        let copies = |row| std::iter::repeat_n(row, count).flatten().copied();
        let streams: Vec<f32> = rows.chunks_exact(d).flat_map(copies).collect();
        let mean = vec![1.0 / count as f32; count];
        for (at, values) in [(slot::STREAMS, &streams), (slot::MEAN, &mean)] {
            sc.write(at, values).ok_or(MetalError::CommandFailed)?;
        }
        Ok(sc)
    }

    /// What `n` tokens read into `out`, `[n][d]`, before layer `il`'s
    /// attention (`at` 0) or feed-forward (1).
    pub(super) fn encode_read(
        &self,
        enc: &Enc,
        dev: &Dev,
        (il, at): (usize, usize),
        sc: &Scratch,
        out: &Buffer,
        (n, d): (usize, usize),
    ) -> Result<(), MetalError> {
        let c = match self {
            Self::Chart(c) => c,
            Self::Sinkhorn(k) => {
                let site = &k.sites[il][at];
                let of = (&site.fun, site.base, site.scale);
                return encode_site_reduce(enc, dev, k.shared(d), of, bufs(sc, out), n);
            }
            Self::Apart(a) => {
                let site = &a.sites[il][at];
                let [pre, post] = site.scale;
                let of = (&site.fun, site.base, [pre, post, 0.0]);
                return encode_site_reduce(enc, dev, a.shared(d), of, bufs(sc, out), n);
            }
        };
        let site = &c.sites[il][at];
        let (streams, picked) = (sc.buf(slot::STREAMS), sc.buf(slot::PICKED));
        encode_gemm(enc, dev, &site.fun, streams, picked, n)?;
        let (streams, gates) = (At::of(streams), At::of(sc.buf(slot::GATES)));
        let base = resident_f32_shared(dev, site.base)?;
        let helmert = resident_f32_shared(dev, c.helmert)?;
        let made = GateShape {
            count: c.count,
            d,
            eps: c.eps,
            magnitude: c.magnitude,
            scale: site.scale,
        };
        let (base, helmert) = (At::of(&base.buffer), At::of(&helmert.buffer));
        let bufs = [streams, At::of(picked), base, helmert, gates];
        encode_gates(enc, dev, made, bufs, n)?;
        let (shape, out) = ((c.count, d), At::of(out));
        let (stride, steps) = (self.gates(), Steps::Fused);
        encode_reduce(enc, dev, streams, gates, out, n, shape, stride, steps)
    }

    /// The answers `out` given to the streams, by the gates of the last
    /// [`Self::encode_read`].
    pub(super) fn encode_write(
        &self,
        enc: &Enc,
        dev: &Dev,
        sc: &Scratch,
        out: At<'_>,
        (n, d): (usize, usize),
    ) -> Result<(), MetalError> {
        let [streams, gates] = [slot::STREAMS, slot::GATES].map(|i| At::of(sc.buf(i)));
        let shape = (self.count(), d);
        let steps = match self {
            Self::Chart(_) | Self::Sinkhorn(_) => Steps::Fused,
            Self::Apart(a) => a.form().writes(),
        };
        let stride = self.gates();
        encode_write(enc, dev, streams, out, gates, n, shape, stride, steps)
    }

    /// What the output's norm reads of token `row` into `out`: the mean of
    /// its streams, or a sum by weights of its own.
    pub(super) fn encode_end(
        &self,
        enc: &Enc,
        dev: &Dev,
        sc: &Scratch,
        row: usize,
        out: &Buffer,
        d: usize,
    ) -> Result<(), MetalError> {
        if let Self::Apart(a) = self {
            let head = (&a.head.fun, a.head.base, a.head.scale[0]);
            return encode_head_reduce(enc, dev, a.shared(d), head, bufs(sc, out), row);
        }
        let streams = At::row(sc.buf(slot::STREAMS), row, self.count() * d);
        let mean = At::of(sc.buf(slot::MEAN));
        encode_reduce(
            enc,
            dev,
            streams,
            mean,
            At::of(out),
            1,
            (self.count(), d),
            0,
            Steps::Fused,
        )
    }
}

impl SinkhornMetal<'_> {
    fn shared(&self, n_embd: usize) -> streams::Streams<'_> {
        streams::Streams {
            form: HcForm::Xing,
            n_embd,
            rms_eps: self.rms_eps,
            sinkhorn_iters: self.iters,
            hc_eps: self.eps,
            ones: self.ones,
        }
    }
}

impl ApartMetal<'_> {
    fn form(&self) -> HcForm {
        HcForm::Apart {
            count: self.count,
            magnitude: self.magnitude,
            fused: self.fused,
        }
    }

    fn shared(&self, n_embd: usize) -> streams::Streams<'_> {
        streams::Streams {
            form: self.form(),
            n_embd,
            rms_eps: self.rms_eps,
            sinkhorn_iters: 0,
            hc_eps: self.eps,
            ones: self.ones,
        }
    }
}

fn bufs<'b>(sc: &'b Scratch, reduced: &'b Buffer) -> StreamBufs<'b> {
    StreamBufs {
        streams: sc.buf(slot::STREAMS),
        normed: sc.buf(slot::NORMED),
        mixes: sc.buf(slot::PICKED),
        gates: sc.buf(slot::GATES),
        reduced,
    }
}

const CHART_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

#define MOST 8

static inline float chart_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// One token a threadgroup. `picked` is what the site's matrix makes of the
// token's streams as they are, so it is divided by their root mean square
// here. `out` is `[pre | post | comb]`, `comb` at `dst + hc * src`:
// `chart = (I + 1/hc) / 2` and `e / rho`, `e` the mix in the basis of
// `helmert` and `rho` what keeps every weight from going below zero, and of
// that the share `sigmoid(scale.w)`, the rest leaving the streams alone.
kernel void chart_gates(
    device const float* x [[buffer(0)]],
    device const float* picked [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device const float* helmert [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& hc [[buffer(5)]],
    constant uint& width [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant float& magnitude [[buffer(8)]],
    constant float& pre_scale [[buffer(9)]],
    constant float& post_scale [[buffer(10)]],
    constant float& mix_scale [[buffer(11)]],
    constant float& share_at [[buffer(12)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float part[256];
    device const float* s = x + (size_t)row * width;
    float squares = 0.0f;
    for (uint i = tid; i < width; i += threads) squares += s[i] * s[i];
    squares = simd_sum(squares);
    if (lane == 0u) part[sg] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    squares = 0.0f;
    for (uint i = 0u; i < n_sg; ++i) squares += part[i];
    const float rms = sqrt(squares / float(width) + eps);

    const uint nm = hc - 1u;
    device const float* m = picked + (size_t)row * (2u * hc + nm * nm);
    device float* o = out + (size_t)row * (2u + hc) * hc;
    for (uint i = 0u; i < hc; ++i) {
        o[i] = chart_sigmoid(m[i] / rms * pre_scale + base[i]);
        o[hc + i] = chart_sigmoid(m[hc + i] / rms * post_scale + base[hc + i]) * magnitude;
    }
    // `half_way[src][b]`, then `e` at `dst + hc * src`.
    float half_way[MOST][MOST];
    for (uint src = 0u; src < hc; ++src) {
        for (uint b = 0u; b < nm; ++b) {
            float sum = 0.0f;
            for (uint a = 0u; a < nm; ++a) {
                const uint at = 2u * hc + a + nm * b;
                sum += helmert[src * nm + a] * (m[at] / rms * mix_scale + base[at]);
            }
            half_way[src][b] = sum;
        }
    }
    float e[MOST * MOST];
    float over = 0.0f;
    const float off = 0.5f / float(hc);
    for (uint src = 0u; src < hc; ++src) {
        for (uint dst = 0u; dst < hc; ++dst) {
            float sum = 0.0f;
            for (uint b = 0u; b < nm; ++b) sum += helmert[dst * nm + b] * half_way[src][b];
            e[dst + hc * src] = sum;
            over = max(over, -(sum / (off + (dst == src ? 0.5f : 0.0f))));
        }
    }
    const float rho = 1.0f + over;
    const float share = chart_sigmoid(share_at);
    for (uint src = 0u; src < hc; ++src) {
        for (uint dst = 0u; dst < hc; ++dst) {
            const float one = dst == src ? 1.0f : 0.0f;
            const float phi = e[dst + hc * src] / rho + (off + 0.5f * one);
            o[(2u + src) * hc + dst] = (phi - one) * share + one;
        }
    }
}
"#;

/// What a site's gates are made with.
#[derive(Clone, Copy)]
struct GateShape {
    count: usize,
    d: usize,
    eps: f32,
    magnitude: f32,
    scale: [f32; 4],
}

/// `[streams, picked, base, helmert, gates]` of `n` tokens, the last the
/// kernel's answer.
fn encode_gates(
    enc: &Enc,
    dev: &Dev,
    s: GateShape,
    bufs: [At<'_>; 5],
    n: usize,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(dev, CHART_KERNEL_SRC, "chart_gates")?;
    enc.setComputePipelineState(&pipe.0);
    let [pre, post, mix, share] = s.scale.map(f);
    let width = s.count * s.d;
    let consts = [
        u(s.count),
        u(width),
        f(s.eps),
        f(s.magnitude),
        pre,
        post,
        mix,
        share,
    ];
    bind(enc, &bufs, &consts);
    let threads = row_threads(width).min(pipe.0.maxTotalThreadsPerThreadgroup());
    dispatch_counted(enc, size(n, 1), size(threads, 1));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, close, noise, read, run};

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// `frink_models::mla_dsa::streams` restated, for every number of
    /// streams: the gates of tokens of different sizes, and the mix with
    /// its first index the destination's.
    #[test]
    #[ignore = "needs Metal"]
    fn the_gates_are_the_hosts() {
        let (n, d, eps, magnitude) = (3, 40, 0.05f32, 1.5f32);
        for hc in 2..=MOST_STREAMS {
            let (nm, width) = (hc - 1, hc * d);
            let picks = 2 * hc + nm * nm;
            let mut x = noise(n * width, 31, 1.0);
            x[..width].iter_mut().for_each(|x| *x *= 9.0);
            let (picked, base) = (noise(n * picks, 32, 2.0), noise(picks, 33, 0.5));
            let helmert = noise(hc * nm, 34, 0.7);
            let scale = [1.3f32, 0.8, 0.4, 0.6];
            let mut want = Vec::new();
            for t in 0..n {
                let squares: f32 = x[t * width..][..width].iter().map(|x| x * x).sum();
                let rms = (squares / width as f32 + eps).sqrt();
                let at = |i: usize, by: f32| picked[t * picks + i] / rms * by + base[i];
                want.extend((0..hc).map(|i| sigmoid(at(i, scale[0]))));
                want.extend((0..hc).map(|i| sigmoid(at(hc + i, scale[1])) * magnitude));
                let h = |i: usize, j: usize| helmert[i * nm + j];
                let mut e = vec![0f32; hc * hc];
                for (i, e) in e.iter_mut().enumerate() {
                    let (dst, src) = (i % hc, i / hc);
                    for i in 0..nm * nm {
                        let (a, b) = (i % nm, i / nm);
                        *e += h(dst, b) * h(src, a) * at(2 * hc + i, scale[2]);
                    }
                }
                let one = |i: usize| f32::from(i.is_multiple_of(hc + 1));
                let chart = |i: usize| one(i) * 0.5 + 0.5 / hc as f32;
                let over = e.iter().enumerate().map(|(i, e)| -e / chart(i));
                let rho = 1.0 + over.fold(0.0, f32::max);
                want.extend(
                    e.iter()
                        .enumerate()
                        .map(|(i, e)| (e / rho + chart(i) - one(i)) * sigmoid(scale[3]) + one(i)),
                );
            }
            let mut got = Vec::new();
            run(|enc, dev| {
                let [x, m, b, h] = [&x, &picked, &base, &helmert].map(|v| buf(dev, v));
                let out = buf(dev, &vec![9.0; want.len()]);
                let bufs = [&x, &m, &b, &h, &out].map(|b| At::of(b));
                let shape = GateShape {
                    count: hc,
                    d,
                    eps,
                    magnitude,
                    scale,
                };
                encode_gates(enc, dev, shape, bufs, n).unwrap();
                got = vec![out];
            });
            close(
                &read(&got[0], want.len()),
                &want,
                5e-6,
                &format!("{hc} streams"),
            );
        }
    }

    /// `frink_models::mla_dsa::streams::Apart`: the gates of any number of
    /// streams, and a write that takes nothing from another stream.
    #[test]
    #[ignore = "needs Metal"]
    fn streams_that_never_mix_are_the_hosts() {
        let (n, d, eps, magnitude) = (3, 20, 0.05, 1.7);
        for hc in [1, 3, 5, 8] {
            let stride = 2 * hc;
            let picked = noise(n * stride, 1, 3.0);
            let base = noise(stride, 2, 1.0);
            let (x, answer) = (noise(n * hc * d, 3, 2.0), noise(n * d, 4, 2.0));
            let scale = [1.3, 0.8];
            let mut gates = Vec::new();
            for (i, m) in picked.iter().enumerate() {
                let at = i % stride;
                let open = sigmoid(m * scale[at / hc] + base[at]);
                gates.push(open * if at < hc { 1.0 } else { magnitude } + eps);
            }
            let mut want = x.clone();
            for (i, v) in want.iter_mut().enumerate() {
                let (t, stream, e) = (i / (hc * d), i / d % hc, i % d);
                *v += answer[t * d + e] * gates[t * stride + hc + stream];
            }
            let form = HcForm::Apart {
                count: hc,
                magnitude,
                fused: true,
            };
            let mut got = Vec::new();
            run(|enc, dev| {
                let [x, m, b, a] = [&x, &picked, &base, &answer].map(|v| buf(dev, v));
                let g = buf(dev, &vec![9.0; n * stride]);
                let params = streams::GateParams {
                    form,
                    iters: 0,
                    eps,
                    scale: [scale[0], scale[1], 0.0],
                };
                let [xa, ma, ba, aa, ga] = [&x, &m, &b, &a, &g].map(|b| At::of(b));
                streams::encode_gates(enc, dev, ma, ba, ga, n, stride, params).unwrap();
                encode_write(enc, dev, xa, aa, ga, n, (hc, d), stride, form.writes()).unwrap();
                got = vec![g, x];
            });
            let what = format!("{hc} streams");
            close(&read(&got[0], gates.len()), &gates, 2e-6, &what);
            close(&read(&got[1], want.len()), &want, 2e-6, &what);
        }
    }
}
