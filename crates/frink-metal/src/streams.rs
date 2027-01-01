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
//! Upstream has some of this in one kernel, which contracts a product with the
//! sum it goes into, and some in a `MUL` and an `ADD`, which round twice: the
//! gates are of the second kind but for the mix, and [`Steps`] tells which a
//! reduction or a write is.
//!
//! The host twin is `frink_models::models::deepseek4::hc`, restated in
//! `crate::glm5_next::tests`.

use std::sync::Arc;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};

use crate::bind::{bind, elementwise, f, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gdn_prefill::{cols_of, encode_gemm};
use crate::gpu::{ensure_pipeline, resident_f32_shared, MetalError, MulMmSgLaunch};

/// Residual streams where they mix, and what a site's product then gives a
/// token: the pre gates, the post gates and the mix.
pub(crate) const STREAMS: usize = 4;
pub(crate) const MIX: usize = (2 + STREAMS) * STREAMS;

/// How upstream takes the products of a reduction or a write and their sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Steps {
    /// In one kernel: `ggml_dsv4_hc_pre`, `ggml_dsv4_hc_post`.
    Fused,
    /// A `MUL` and an `ADD` each, as `build_hc_head` has them with its layer
    /// of -1, and `hy-v4.cpp` throughout.
    Apart,
}

const STREAMS_SRC: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n",
    rounded_msl!(),
    r#"
constant uint HC = 4u;
// `HcForm`.
constant uint XING = 1u;
constant uint APART = 2u;

static inline float hc_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// A simdgroup a token. `out[t]` is `[pre | post | comb]`, `comb` at `dst + HC * src`: a softmax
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
    uint t [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    if (t >= n) return;
    device const float* m = mixes + (size_t)t * stride;
    device float* o = out + (size_t)t * stride;
    const uint i = lane;
    if (i < hc) {
        const float open = hc_sigmoid(added(rounded(m[i], pre_scale), base[i]));
        o[i] = form == XING ? open : added(open, eps);
    }
    if (stride == hc) return;
    if (i < hc) {
        const float open = hc_sigmoid(added(rounded(m[hc + i], post_scale), base[hc + i]));
        const float post = rounded(open, magnitude);
        o[hc + i] = form == APART ? added(post, eps) : post;
    }
    if (form == APART) return;
    // `kernel_dsv4_hc_comb_f32`, one kernel upstream too and taken over as it
    // is: a lane has one weight, `dst + HC * src`, and the sums are by pairs.
    float v = 0.0f;
    if (lane < HC * HC) v = m[2u * HC + lane] * comb_scale + base[2u * HC + lane];
    float most = max(v, simd_shuffle_xor(v, 1));
    most = max(most, simd_shuffle_xor(most, 2));
    v = exp(v - most);
    float sum = v + simd_shuffle_xor(v, 1);
    sum += simd_shuffle_xor(sum, 2);
    v = v / sum + eps;
    for (uint it = 0u; it < iters; ++it) {
        if (it > 0u) {
            sum = v + simd_shuffle_xor(v, 1);
            sum += simd_shuffle_xor(sum, 2);
            v /= sum + eps;
        }
        sum = v + simd_shuffle_xor(v, 4);
        sum += simd_shuffle_xor(sum, 8);
        v /= sum + eps;
    }
    if (lane >= HC * HC) return;
    const uint first = lane / HC, second = lane % HC;
    o[2u * HC + (form == XING ? second * HC + first : lane)] = v;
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
    constant uint& apart [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * d) return;
    const uint t = i / d;
    device const float* g = gates + (size_t)t * stride;
    device const float* s = x + (size_t)t * hc * d + i % d;
    float sum = 0.0f;
    for (uint k = 0u; k < hc; ++k) {
        sum = apart != 0u ? added(sum, rounded(s[k * d], g[k])) : fma(s[k * d], g[k], sum);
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
    constant uint& apart [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * d) return;
    const uint t = i / d;
    device const float* g = gates + (size_t)t * stride;
    device float* s = x + (size_t)t * hc * d + i % d;
    if (stride == 2u * hc) {
        for (uint k = 0u; k < hc; ++k) {
            const float x = s[k * d];
            s[k * d] = apart != 0u ? added(x, rounded(out[i], g[hc + k])) : fma(out[i], g[hc + k], x);
        }
        return;
    }
    float was[8];
    for (uint k = 0u; k < hc; ++k) {
        was[k] = s[k * d];
    }
    for (uint dst = 0u; dst < hc; ++dst) {
        float sum = out[i] * g[hc + dst];
        for (uint src = 0u; src < hc; ++src) {
            sum = fma(was[src], g[(2u + src) * hc + dst], sum);
        }
        s[dst * d] = sum;
    }
}
"#
);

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
    let steps = p.form.reduces();
    encode_reduce(
        encoder,
        dev,
        from,
        gates,
        to,
        n,
        (count, d),
        selectors,
        steps,
    )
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
    let shape = (count, d);
    encode_reduce(
        encoder,
        dev,
        streams,
        gates,
        to,
        1,
        shape,
        count,
        Steps::Apart,
    )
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
        Steps::Fused,
    )
}

/// `frink_models::models::deepseek4::hc::HcForm`, and beside its two forms
/// of four streams that mix the streams of
/// `frink_models::mla_dsa::streams::Apart`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum HcForm {
    DeepSeek,
    Xing,
    Apart {
        count: usize,
        magnitude: f32,
        /// Whether the graph takes the fused operations where there are any.
        fused: bool,
    },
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

    /// A site's reduction.
    fn reduces(self) -> Steps {
        match self {
            Self::Apart { fused: false, .. } => Steps::Apart,
            Self::DeepSeek | Self::Xing | Self::Apart { .. } => Steps::Fused,
        }
    }

    /// A site's write. ggml-metal has the fused one for four streams alone
    /// (`GGML_OP_DSV4_HC_POST` in `ggml-metal-device.m`).
    pub(crate) fn writes(self) -> Steps {
        match self.count() {
            STREAMS => self.reduces(),
            _ => Steps::Apart,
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
    dispatch_counted(enc, size(n, 1), size(32, 1));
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
    steps: Steps,
) -> Result<(), MetalError> {
    pipe(enc, dev, "hc_reduce")?;
    let apart = u(usize::from(steps == Steps::Apart));
    let consts = [u(n), u(d), u(stride), u(count), apart];
    bind(enc, &[x, gates, out], &consts);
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
    steps: Steps,
) -> Result<(), MetalError> {
    if count > MOST_STREAMS {
        return Err(MetalError::Unsupported("more than 8 residual streams"));
    }
    pipe(enc, dev, "hc_write")?;
    let apart = u(usize::from(steps == Steps::Apart));
    let consts = [u(n), u(d), u(count), u(stride), apart];
    bind(enc, &[x, out, gates], &consts);
    elementwise(enc, n * d);
    Ok(())
}

#[cfg(test)]
mod tests;
