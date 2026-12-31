//! The hyper-connected residual streams of DeepSeek-V4, GLM-5.3-Flash and
//! `crate::mla_dsa`: reduced to one row and normed in front of a sublayer,
//! and mixed again with its answer, or in Hy4 given it and nothing else.
//!
//! | kernel      | upstream (at the pin, `447c7e64`)                          |
//! |-------------|------------------------------------------------------------|
//! | `hc_gates`  | `build_hc_mixes` after its product: the pre and post gates, `ggml_dsv4_hc_comb`; `build_hc_head`'s |
//! | `hc_reduce` | `ggml_dsv4_hc_pre`, and `build_hc_mean` with four quarters |
//! | `hc_write`  | `ggml_dsv4_hc_post`                                        |
//!
//! The host twin is `frink_models::models::deepseek4::hc`, restated in
//! `crate::glm5_next::tests`.

use std::sync::Arc;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};

use crate::bind::{bind, elementwise, f, u, At, Dev, Enc};
use crate::gdn_prefill::{cols_of, encode_gemm};
use crate::gpu::{ensure_pipeline, resident_f32_shared, MetalError, MulMmSgLaunch};

/// Residual streams where they mix, and what a site's product then gives a
/// token: the pre gates, the post gates and the mix.
pub(crate) const STREAMS: usize = 4;
pub(crate) const MIX: usize = (2 + STREAMS) * STREAMS;

const STREAMS_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint HC = 4u;
// `HcForm`.
constant uint XING = 1u;
constant uint APART = 2u;

static inline float hc_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// `out[t]` is `[pre | post | comb]`, `comb` at `dst + HC * src`: a softmax
// over the destinations of each source, then Sinkhorn, one column
// normalisation (over the sources of a destination) and `iters - 1` times
// rows and columns again. A `stride` of `hc` is a site with pre gates alone.
// `XING` leaves a pre gate without the epsilon and takes the products of the
// mix as given destination by destination: `comb` is turned over at the end.
// `APART` has any number `hc` of streams and no `comb`, and adds the epsilon
// to a post gate too. The others have four.
kernel void hc_gates(
    device const float* mixes [[buffer(0)]],
    device const float* base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& iters [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant float& pre_scale [[buffer(6)]],
    constant float& post_scale [[buffer(7)]],
    constant float& comb_scale [[buffer(8)]],
    constant uint& stride [[buffer(9)]],
    constant uint& form [[buffer(10)]],
    constant uint& hc [[buffer(11)]],
    constant float& magnitude [[buffer(12)]],
    uint t [[thread_position_in_grid]]
) {
    if (t >= n) return;
    device const float* m = mixes + (size_t)t * stride;
    device float* o = out + (size_t)t * stride;
    for (uint i = 0u; i < hc; ++i) {
        o[i] = hc_sigmoid(m[i] * pre_scale + base[i]) + (form == XING ? 0.0f : eps);
    }
    if (stride == hc) return;
    for (uint i = 0u; i < hc; ++i) {
        const float open = hc_sigmoid(m[hc + i] * post_scale + base[hc + i]);
        o[hc + i] = open * magnitude + (form == APART ? eps : 0.0f);
    }
    if (form == APART) return;
    // A source's row, its destinations in the vector.
    float4 comb[4];
    for (uint src = 0u; src < HC; ++src) {
        const uint at = (2u + src) * HC;
        const float4 mix = float4(m[at], m[at + 1u], m[at + 2u], m[at + 3u]);
        const float4 add = float4(base[at], base[at + 1u], base[at + 2u], base[at + 3u]);
        float4 c = mix * comb_scale + add;
        c = exp(c - max(max(c.x, c.y), max(c.z, c.w)));
        comb[src] = c * (1.0f / (c.x + c.y + c.z + c.w)) + eps;
    }
    for (uint it = 0u; it < iters; ++it) {
        if (it > 0u) {
            for (uint src = 0u; src < HC; ++src) {
                const float4 c = comb[src];
                comb[src] = c * (1.0f / (eps + c.x + c.y + c.z + c.w));
            }
        }
        const float4 inv = 1.0f / (eps + comb[0] + comb[1] + comb[2] + comb[3]);
        for (uint src = 0u; src < HC; ++src) {
            comb[src] *= inv;
        }
    }
    for (uint src = 0u; src < HC; ++src) {
        for (uint dst = 0u; dst < HC; ++dst) {
            o[(2u + src) * HC + dst] = form == XING ? comb[dst][src] : comb[src][dst];
        }
    }
}

// `x` is `[n][hc][d]`, `out` `[n][d]`: the streams weighed by the first
// `hc` of each token's `stride` gates.
kernel void hc_reduce(
    device const float* x [[buffer(0)]],
    device const float* gates [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    constant uint& stride [[buffer(5)]],
    constant uint& hc [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * d) return;
    const uint t = i / d;
    device const float* g = gates + (size_t)t * stride;
    device const float* s = x + (size_t)t * hc * d + i % d;
    float sum = 0.0f;
    for (uint k = 0u; k < hc; ++k) {
        sum += s[k * d] * g[k];
    }
    out[i] = sum;
}

// Stream `dst` becomes `out * post[dst]` plus every stream `src` times
// `comb[dst + hc * src]`, `hc` 8 at most. A thread owns one element of all.
// With `stride` `2 * hc` there is no `comb`, and a stream keeps what it has.
kernel void hc_write(
    device float* x [[buffer(0)]],
    device const float* out [[buffer(1)]],
    device const float* gates [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    constant uint& hc [[buffer(5)]],
    constant uint& stride [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * d) return;
    const uint t = i / d;
    device const float* g = gates + (size_t)t * stride;
    device float* s = x + (size_t)t * hc * d + i % d;
    if (stride == 2u * hc) {
        for (uint k = 0u; k < hc; ++k) s[k * d] += out[i] * g[hc + k];
        return;
    }
    float was[8];
    for (uint k = 0u; k < hc; ++k) {
        was[k] = s[k * d];
    }
    for (uint dst = 0u; dst < hc; ++dst) {
        float sum = out[i] * g[hc + dst];
        for (uint src = 0u; src < hc; ++src) {
            sum += was[src] * g[(2u + src) * hc + dst];
        }
        s[dst * d] = sum;
    }
}
"#;

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, STREAMS_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// One sublayer's hyper-connection (`hc_{attn,ffn}_{fn,base,scale}`) and
/// its norm.
pub struct SiteMetal<'a> {
    pub fun: MulMmSgLaunch<'a>,
    /// `[24]`.
    pub base: &'a Arc<[f32]>,
    /// The scales of the pre gates, the post gates and the mix.
    pub scale: [f32; 3],
    /// `attn_norm` or `ffn_norm`, `[n_embd]`.
    pub norm: &'a Arc<[f32]>,
}

impl SiteMetal<'_> {
    pub(crate) fn fits(&self, n_embd: usize) -> bool {
        self.fun.rows == MIX
            && cols_of(&self.fun) == STREAMS * n_embd
            && self.base.len() == MIX
            && self.norm.len() == n_embd
    }
}

/// What every site of a model shares.
#[derive(Clone, Copy)]
pub(crate) struct Streams<'a> {
    pub form: HcForm,
    pub n_embd: usize,
    pub rms_eps: f32,
    /// `hyper_connection.{sinkhorn_iterations,epsilon}`.
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
    /// `[streams * n_embd]` ones: the streams' norm has no weight.
    pub ones: &'a Arc<[f32]>,
}

type Buffer = ProtocolObject<dyn MTLBuffer>;

/// A batch's streams and what a site writes on the way.
#[derive(Clone, Copy)]
pub(crate) struct StreamBufs<'b> {
    /// `[n][streams][n_embd]`: the residual streams, and those normed.
    pub streams: &'b Buffer,
    pub normed: &'b Buffer,
    /// `[n][selectors]`: a site's products, and the gates they give.
    pub mixes: &'b Buffer,
    pub gates: &'b Buffer,
    /// The streams reduced to one, before the sublayer's norm.
    pub reduced: &'b Buffer,
}

type SpanEnc = crate::gdn_prefill::Enc;

/// `n` tokens' streams reduced in front of a sublayer and normed, into
/// `out`; the site's gates stay for [`encode_site_write`].
pub(crate) fn encode_site_read(
    enc: &mut SpanEnc,
    dev: &Dev,
    p: Streams<'_>,
    site: &SiteMetal<'_>,
    b: StreamBufs<'_>,
    out: &Buffer,
    n: usize,
) -> Result<(), MetalError> {
    let d = p.n_embd;
    let norm = resident_f32_shared(dev, site.norm)?;
    let encoder = enc.span("hc_read")?;
    encode_site_reduce(encoder, dev, p, (&site.fun, site.base, site.scale), b, n)?;
    crate::norm::encode_rms_norm_batch(
        encoder,
        dev,
        b.reduced,
        &norm.buffer,
        out,
        d as u32,
        n as u32,
        p.rms_eps,
    )
}

/// `n` tokens' streams reduced to `b.reduced` by the site
/// `(fn, base, scale)`, whose gates stay in `b.gates`.
pub(crate) fn encode_site_reduce(
    encoder: &Enc,
    dev: &Dev,
    p: Streams<'_>,
    (fun, base, scale): (&MulMmSgLaunch<'_>, &Arc<[f32]>, [f32; 3]),
    b: StreamBufs<'_>,
    n: usize,
) -> Result<(), MetalError> {
    let (d, count, selectors) = (p.n_embd, p.form.count(), p.form.selectors());
    let ones = resident_f32_shared(dev, p.ones)?;
    let base = resident_f32_shared(dev, base)?;
    crate::norm::encode_rms_norm_batch(
        encoder,
        dev,
        b.streams,
        &ones.buffer,
        b.normed,
        (count * d) as u32,
        n as u32,
        p.rms_eps,
    )?;
    encode_gemm(encoder, dev, fun, b.normed, b.mixes, n)?;
    let params = GateParams {
        form: p.form,
        iters: p.sinkhorn_iters,
        eps: p.hc_eps,
        scale,
    };
    let (base, gates) = (At::of(&base.buffer), At::of(b.gates));
    encode_gates(
        encoder,
        dev,
        At::of(b.mixes),
        base,
        gates,
        n,
        selectors,
        params,
    )?;
    let (from, to) = (At::of(b.streams), At::of(b.reduced));
    encode_reduce(encoder, dev, from, gates, to, n, (count, d), selectors)
}

/// `build_hc_head`: token `row`'s streams reduced to `b.reduced` by
/// `(output_hc_fn, output_hc_base, output_hc_scale)`, which has pre gates
/// alone.
pub(crate) fn encode_head_reduce(
    encoder: &Enc,
    dev: &Dev,
    p: Streams<'_>,
    (fun, base, scale): (&MulMmSgLaunch<'_>, &Arc<[f32]>, f32),
    b: StreamBufs<'_>,
    row: usize,
) -> Result<(), MetalError> {
    let (d, count) = (p.n_embd, p.form.count());
    let ones = resident_f32_shared(dev, p.ones)?;
    let base = resident_f32_shared(dev, base)?;
    let streams = At::row(b.streams, row, count * d);
    crate::norm::encode_rms_norm_at(
        encoder,
        dev,
        streams.buf,
        streams.off,
        &ones.buffer,
        b.normed,
        0,
        (count * d) as u32,
        p.rms_eps,
    )?;
    encode_gemm(encoder, dev, fun, b.normed, b.mixes, 1)?;
    let params = GateParams {
        form: p.form,
        iters: 0,
        eps: p.hc_eps,
        scale: [scale; 3],
    };
    let (base, gates) = (At::of(&base.buffer), At::of(b.gates));
    encode_gates(encoder, dev, At::of(b.mixes), base, gates, 1, count, params)?;
    let to = At::of(b.reduced);
    encode_reduce(encoder, dev, streams, gates, to, 1, (count, d), count)
}

/// The sublayer's answer in `out` given to the streams.
pub(crate) fn encode_site_write(
    enc: &mut SpanEnc,
    dev: &Dev,
    b: StreamBufs<'_>,
    out: &Buffer,
    n: usize,
    n_embd: usize,
) -> Result<(), MetalError> {
    let encoder = enc.span("hc_write")?;
    let (x, gates) = (At::of(b.streams), At::of(b.gates));
    encode_write(
        encoder,
        dev,
        x,
        At::of(out),
        gates,
        n,
        (STREAMS, n_embd),
        MIX,
    )
}

/// `frink_models::models::deepseek4::hc::HcForm`, and beside its two forms
/// of four streams that mix the streams of
/// `frink_models::mla_dsa::streams::Apart`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum HcForm {
    DeepSeek,
    Xing,
    Apart { count: usize, magnitude: f32 },
}

impl HcForm {
    pub(crate) fn count(self) -> usize {
        match self {
            Self::DeepSeek | Self::Xing => STREAMS,
            Self::Apart { count, .. } => count,
        }
    }

    /// The gates of a token at a site.
    pub(crate) fn selectors(self) -> usize {
        match self {
            Self::DeepSeek | Self::Xing => MIX,
            Self::Apart { count, .. } => 2 * count,
        }
    }

    /// What a post gate's sigmoid is multiplied by.
    fn magnitude(self) -> f32 {
        match self {
            Self::DeepSeek | Self::Xing => 2.0,
            Self::Apart { magnitude, .. } => magnitude,
        }
    }

    /// The kernel's name for it.
    fn id(self) -> usize {
        match self {
            Self::DeepSeek => 0,
            Self::Xing => 1,
            Self::Apart { .. } => 2,
        }
    }
}

/// How a site's products become gates (`HcParams`, `hc_*_scale`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct GateParams {
    pub form: HcForm,
    pub iters: usize,
    pub eps: f32,
    /// Of the pre gates, the post gates and the mix, where there is one.
    pub scale: [f32; 3],
}

/// `[n][stride]` products into as many gates, `base` `[stride]`: with
/// [`HcForm::selectors`] for a `stride` all of a site's, and with
/// [`HcForm::count`] the pre gates alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gates(
    enc: &Enc,
    dev: &Dev,
    mixes: At<'_>,
    base: At<'_>,
    out: At<'_>,
    n: usize,
    stride: usize,
    p: GateParams,
) -> Result<(), MetalError> {
    pipe(enc, dev, "hc_gates")?;
    let [pre, post, comb] = p.scale.map(f);
    let (form, hc) = (u(p.form.id()), u(p.form.count()));
    let shape = [u(n), u(p.iters), f(p.eps)];
    let magnitude = f(p.form.magnitude());
    let consts = [pre, post, comb, u(stride), form, hc, magnitude];
    let consts = [&shape[..], &consts[..]].concat();
    bind(enc, &[mixes, base, out], &consts);
    elementwise(enc, n);
    Ok(())
}

/// `count` streams of `d`. `stride` floats from one token's gates to the
/// next's, 0 for the same ones throughout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_reduce(
    enc: &Enc,
    dev: &Dev,
    x: At<'_>,
    gates: At<'_>,
    out: At<'_>,
    n: usize,
    (count, d): (usize, usize),
    stride: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "hc_reduce")?;
    bind(enc, &[x, gates, out], &[u(n), u(d), u(stride), u(count)]);
    elementwise(enc, n * d);
    Ok(())
}

/// The most streams [`encode_write`] mixes.
pub(crate) const MOST_STREAMS: usize = 8;

/// `gates` are `[pre | post | comb]` a token, `stride` floats: `comb` is
/// `count * count` of them, or none.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_write(
    enc: &Enc,
    dev: &Dev,
    x: At<'_>,
    out: At<'_>,
    gates: At<'_>,
    n: usize,
    (count, d): (usize, usize),
    stride: usize,
) -> Result<(), MetalError> {
    if count > MOST_STREAMS {
        return Err(MetalError::Unsupported("more than 8 residual streams"));
    }
    pipe(enc, dev, "hc_write")?;
    bind(enc, &[x, out, gates], &[u(n), u(d), u(count), u(stride)]);
    elementwise(enc, n * d);
    Ok(())
}
