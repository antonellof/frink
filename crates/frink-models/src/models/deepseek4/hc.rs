//! Manifold-constrained hyper-connections (mHC): four residual streams,
//! reduced to one vector in front of each sublayer and redistributed
//! after it (`build_hc_mixes`, `build_hc_pre`, `build_hc_post`,
//! `build_hc_head`, `deepseek4.cpp:281-470`).
//!
//! The arithmetic is the fused CPU ops' (`ggml_dsv4_hc_comb`, `_hc_pre`,
//! `_hc_post`, `ggml-cpu/ops.cpp:11589-11908`), which upstream runs by
//! default, each `a*b + c` contracted as the compiler contracts it, and
//! each running sum over the streams as it builds that loop
//! ([`add_scaled`]).

use std::sync::Arc;

use frink_core::ggml_f32::{add_scaled, contracted};
use frink_core::matmul::rms_scale;
use frink_core::weight_matrix::WeightMatrix;

use super::graph::mul_mat;

/// `hyper_connection.count`: the graph asserts 4 (`:368`).
pub const HC_MULT: usize = 4;
/// What one `hc_*_fn` produces per token: the pre gates, the post gates,
/// the mixing matrix (`(2 + hc) * hc`).
pub const HC_MIX: usize = (2 + HC_MULT) * HC_MULT;

/// One site's `hc_{attn,ffn}_{fn,base,scale}`.
pub struct HcSite {
    pub fun: WeightMatrix,
    /// `[HC_MIX]`.
    pub base: Arc<[f32]>,
    /// The scales of the pre gates, the post gates and the mix.
    pub scale: [f32; 3],
}

/// The output's `output_hc_{fn,base,scale}`: pre gates only.
pub struct HcHead {
    pub fun: WeightMatrix,
    /// A value a stream.
    pub base: Arc<[f32]>,
    pub scale: f32,
}

/// What the graphs over these gates do otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcForm {
    /// `deepseek4.cpp`, `glm5-next.cpp`: the epsilon is added to a pre gate
    /// too, and the products of the mix come source by source.
    DeepSeek,
    /// `xing4-0.cpp`: a pre gate is the sigmoid alone, and the products of
    /// the mix come destination by destination, through the same softmax
    /// and Sinkhorn steps.
    Xing,
}

/// `hyper_connection.{sinkhorn_iterations,epsilon}` and the norm's eps.
#[derive(Clone, Copy, Debug)]
pub struct HcParams {
    pub form: HcForm,
    pub sinkhorn_iters: usize,
    pub eps: f32,
    pub rms_eps: f32,
}

/// One token's gates at one site.
#[derive(Clone, Debug)]
pub struct HcGates {
    /// The weight of each stream in the sublayer's input.
    pub pre: [f32; HC_MULT],
    /// The weight of the sublayer's output in each stream.
    pub post: [f32; HC_MULT],
    /// How much of stream `src` goes to stream `dst`, at
    /// `dst + HC_MULT * src`: `ggml` order `[dst, src]`.
    pub comb: [f32; HC_MULT * HC_MULT],
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `ggml_dsv4_hc_comb`: a softmax over the destinations of each source,
/// then Sinkhorn: one column normalisation (over the sources of a
/// destination), and `iters - 1` times rows and columns again.
fn sinkhorn(
    mixes: &[f32],
    base: &[f32],
    scale: f32,
    iters: usize,
    eps: f32,
) -> [f32; HC_MULT * HC_MULT] {
    const HC: usize = HC_MULT;
    let mut comb = [0f32; HC * HC];
    for (src, row) in comb.as_chunks_mut::<HC>().0.iter_mut().enumerate() {
        for (dst, c) in row.iter_mut().enumerate() {
            *c = contracted(mixes[dst + HC * src], scale, base[dst + HC * src]);
        }
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        row.iter_mut().for_each(|c| *c = (*c - max).exp());
        let inv = 1.0 / row.iter().fold(0f32, |s, c| s + c);
        row.iter_mut().for_each(|c| *c = contracted(*c, inv, eps));
    }
    let norm_cols = |comb: &mut [f32; HC * HC]| {
        for dst in 0..HC {
            let sum = (0..HC).fold(eps, |s, src| s + comb[dst + HC * src]);
            let inv = 1.0 / sum;
            (0..HC).for_each(|src| comb[dst + HC * src] *= inv);
        }
    };
    let norm_rows = |comb: &mut [f32; HC * HC]| {
        for row in comb.as_chunks_mut::<HC>().0 {
            let inv = 1.0 / row.iter().fold(eps, |s, c| s + c);
            row.iter_mut().for_each(|c| *c *= inv);
        }
    };
    norm_cols(&mut comb);
    for _ in 1..iters {
        norm_rows(&mut comb);
        norm_cols(&mut comb);
    }
    comb
}

/// `fn · rms_norm(streams)` for `n` tokens, a token's streams flattened
/// into one row and normed without a weight.
pub fn mixes(fun: &WeightMatrix, streams: &[f32], n: usize, rms_eps: f32) -> Vec<f32> {
    let width = streams.len() / n;
    let mut flat = streams.to_vec();
    for row in flat.chunks_exact_mut(width) {
        let s = rms_scale(row, rms_eps);
        row.iter_mut().for_each(|v| *v *= s);
    }
    mul_mat(fun, &flat, n)
}

impl HcSite {
    /// `build_hc_mixes` for `n` tokens of `[n, 4, n_embd]` streams.
    pub fn gates(&self, streams: &[f32], n: usize, p: HcParams) -> Vec<HcGates> {
        mixes(&self.fun, streams, n, p.rms_eps)
            .as_chunks::<HC_MIX>()
            .0
            .iter()
            .map(|m| {
                let pre = |i: usize| sigmoid(m[i] * self.scale[0] + self.base[i]);
                let comb = sinkhorn(
                    &m[2 * HC_MULT..],
                    &self.base[2 * HC_MULT..],
                    self.scale[2],
                    p.sinkhorn_iters,
                    p.eps,
                );
                HcGates {
                    pre: std::array::from_fn(|i| match p.form {
                        HcForm::DeepSeek => pre(i) + p.eps,
                        HcForm::Xing => pre(i),
                    }),
                    post: std::array::from_fn(|i| {
                        let i = HC_MULT + i;
                        sigmoid(m[i] * self.scale[1] + self.base[i]) * 2.0
                    }),
                    comb: match p.form {
                        HcForm::DeepSeek => comb,
                        HcForm::Xing => {
                            std::array::from_fn(|i| comb[i / HC_MULT + HC_MULT * (i % HC_MULT)])
                        }
                    },
                }
            })
            .collect()
    }
}

impl HcHead {
    /// `build_hc_head` for one token's streams: the vector the output
    /// norm reads.
    pub fn reduce(&self, streams: &[f32], rms_eps: f32, eps: f32) -> Vec<f32> {
        let m = mixes(&self.fun, streams, 1, rms_eps);
        let gates = m.iter().zip(&*self.base);
        let pre: Vec<f32> = gates
            .map(|(m, base)| sigmoid(m * self.scale + base) + eps)
            .collect();
        collapse(streams, &pre)
    }
}

/// `build_hc_pre` in front of the output norm, for one token. Upstream's
/// fused op needs a layer number (`il >= 0`, `:291`), so here its products
/// and sums are ggml ops of their own, as they are everywhere in
/// `hy-v4.cpp`.
pub fn collapse(streams: &[f32], pre: &[f32]) -> Vec<f32> {
    let n_embd = streams.len() / pre.len();
    (0..n_embd)
        .map(|e| {
            (1..pre.len()).fold(streams[e] * pre[0], |sum, i| {
                sum + streams[i * n_embd + e] * pre[i]
            })
        })
        .collect()
}

/// `ggml_dsv4_hc_pre` for one token: the streams weighted by `pre`, one
/// weight a stream, in stream order.
pub fn reduce(streams: &[f32], pre: &[f32]) -> Vec<f32> {
    let n_embd = streams.len() / pre.len();
    let mut out = vec![0f32; n_embd];
    for (stream, &w) in streams.chunks_exact(n_embd).zip(pre) {
        add_scaled(&mut out, stream, w);
    }
    out
}

/// One token's streams summed and divided by their number, as ggml ops of
/// their own (`build_hc_mean`, and the end of `raon1-mini.cpp`).
pub fn mean(streams: &[f32], count: usize) -> Vec<f32> {
    let (first, rest) = streams.split_at(streams.len() / count);
    let mut out = first.to_vec();
    for stream in rest.chunks_exact(first.len()) {
        out.iter_mut().zip(stream).for_each(|(o, s)| *o += s);
    }
    out.iter_mut().for_each(|o| *o *= 1.0 / count as f32);
    out
}

/// `ggml_dsv4_hc_post` for one token, in place: stream `dst` becomes
/// `out * post[dst]` plus every stream `src` times `comb[dst + n * src]`,
/// of `n` streams.
pub fn redistribute(streams: &mut [f32], out: &[f32], post: &[f32], comb: &[f32]) {
    let n_embd = out.len();
    let residual = streams.to_vec();
    for (dst, stream) in streams.chunks_exact_mut(n_embd).enumerate() {
        for (s, &x) in stream.iter_mut().zip(out) {
            *s = x * post[dst];
        }
        for (src, r) in residual.chunks_exact(n_embd).enumerate() {
            add_scaled(stream, r, comb[dst + post.len() * src]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mix whose every entry differs, so a transposed read cannot
    /// pass.
    fn lopsided() -> [f32; 16] {
        let m: Vec<f32> = (0..16).map(|i| ((i * 7) % 11) as f32 * 0.4 - 2.0).collect();
        sinkhorn(&m, &[0.0; 16], 1.0, 1, 1e-6)
    }

    /// The last step normalises the columns: what each destination takes
    /// from the four sources sums to one, and after one iteration what a
    /// source gives does not.
    #[test]
    fn the_last_sinkhorn_step_is_over_the_sources_of_a_destination() {
        let c = lopsided();
        for dst in 0..4 {
            let taken: f32 = (0..4).map(|src| c[dst + 4 * src]).sum();
            assert!((taken - 1.0).abs() < 1e-5, "stream {dst} takes {taken}");
        }
        let given: f32 = c[..4].iter().sum();
        assert!((given - 1.0).abs() > 1e-2, "source 0 gives {given}");
    }

    #[test]
    fn twenty_iterations_reach_a_doubly_stochastic_mix() {
        let m: Vec<f32> = (0..16).map(|i| ((i * 7) % 11) as f32 * 0.4 - 2.0).collect();
        let c = sinkhorn(&m, &[0.0; 16], 1.0, 20, 1e-6);
        for src in 0..4 {
            let given: f32 = c[4 * src..4 * src + 4].iter().sum();
            assert!((given - 1.0).abs() < 1e-3, "source {src} gives {given}");
        }
    }

    /// Stream `dst` takes `comb[dst + 4*src]` of stream `src`, not the
    /// transpose.
    #[test]
    fn a_stream_is_mixed_from_its_own_column() {
        let comb = lopsided();
        // Stream 2 alone is nonzero.
        let mut streams = vec![0f32; 4];
        streams[2] = 1.0;
        redistribute(&mut streams, &[3.0], &[0.5, 0.0, 0.0, 0.0], &comb);
        assert_eq!(streams[0], contracted(1.0, comb[8], 1.5));
        assert_eq!(streams[3], comb[3 + 8]);
        assert_ne!(comb[3 + 8], comb[2 + 12]);
    }
}
