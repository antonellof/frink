//! Several residual streams: what a block reads is a weighted sum of them,
//! and its answer goes back to each by a weight of its own, over streams
//! mixed with each other, or left as they are. The mix is what sets the kinds
//! apart ([`Streams`]); the reduction and the write are DeepSeek-V4's
//! ([`crate::models::deepseek4::hc`]) in all that have one.
//!
//! [`Chart`] is `raon1-mini.cpp`'s: the mix is `chart_base + e / rho`, `e` a
//! matrix whose rows and columns sum to zero, given in the basis of
//! [`helmert`], and `rho` the shrink that keeps every weight from going
//! below zero. A learned share says how far that is from leaving the
//! streams as they are.
//!
//! [`Sinkhorn`] is `xing4-0.cpp`'s: DeepSeek-V4's softmax and Sinkhorn steps,
//! with the two indices of the mix changed over. llama.cpp has two graphs of
//! it that differ. The one it builds by default runs `ggml_dsv4_hc_comb`. The
//! other (`xing4-0.cpp:530-531`) first clamps the logits to 30 on either
//! side and adds no epsilon after the softmax. This is the first (ADR 0009).
//! No flag selects the other: `resolve_fused_ops` (`llama-context.cpp:828`)
//! does, when the op would run on another device than its layer.
//!
//! [`Apart`] is `hy-v4.cpp`'s: a stream keeps what it has and takes a share
//! of each answer, nothing else. The streams meet in what a block reads, and
//! at the end in a sum by learned weights where the others take the mean.

use std::sync::Arc;

use frink_core::ggml_f32::{vec_dot, vec_sum};
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::ShardedGguf;

use crate::loader::LoadError;
use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::hc::{
    collapse, mean, mixes, redistribute, reduce, sigmoid, HcGates, HcHead, HC_MULT,
};
use crate::models::deepseek4::load::Reader;

pub use crate::models::deepseek4::hc::{HcForm, HcParams, HcSite};

/// `hyper_connection.*`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StreamDims {
    Chart(GateDims),
    Apart {
        gates: GateDims,
        /// Whether the graph asks for the fused reduction and write, which
        /// round once where the others round twice: `hy-v4-flash.cpp` does,
        /// `hy-v4.cpp` does not.
        fused: bool,
    },
    /// Four streams.
    Sinkhorn {
        iters: usize,
        eps: f32,
    },
}

/// `hyper_connection.{count,epsilon,magnitude}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateDims {
    pub count: usize,
    pub eps: f32,
    /// What the sigmoid of an answer's weight is multiplied by.
    pub magnitude: f32,
}

/// What a [`Chart`] site's matrix makes of a token: the pre gates, the post
/// gates and the mix in the Helmert basis.
fn chart_selectors(count: usize) -> usize {
    2 * count + (count - 1) * (count - 1)
}

/// `hc_{attn,ffn}_{fn,base,scale}` of a [`Chart`].
pub struct ChartSite {
    pub fun: WeightMatrix,
    /// `[selectors]`.
    pub base: Arc<[f32]>,
    /// The scales of the pre gates, the post gates and the mix, and the
    /// share of the mix before its sigmoid.
    pub scale: [f32; 4],
}

pub struct Chart {
    pub dims: GateDims,
    /// Before the attention and before the feed-forward, layer by layer.
    pub sites: Vec<[ChartSite; 2]>,
    /// `[count][count - 1]`.
    pub helmert: Arc<[f32]>,
}

pub struct Sinkhorn {
    pub params: HcParams,
    /// As [`Chart::sites`].
    pub sites: Vec<[HcSite; 2]>,
}

/// `hc_{attn,ffn}_{fn,base,scale}` of [`Apart`]: the pre gates, then the post
/// gates.
pub struct ApartSite {
    pub fun: WeightMatrix,
    /// `[2 * count]`.
    pub base: Arc<[f32]>,
    /// Of the pre gates and of the post gates.
    pub scale: [f32; 2],
}

pub struct Apart {
    pub dims: GateDims,
    /// [`StreamDims::Apart`]'s, for the device. The host rounds twice.
    pub fused: bool,
    pub rms_eps: f32,
    /// As [`Chart::sites`].
    pub sites: Vec<[ApartSite; 2]>,
    /// `output_hc_{fn,base,scale}`.
    pub head: HcHead,
}

/// A model's residual streams, by how they are mixed.
pub enum Streams {
    Chart(Chart),
    Apart(Apart),
    Sinkhorn(Sinkhorn),
}

/// How one token's answer goes back to its streams.
#[derive(Debug, Clone)]
pub struct Back {
    pub post: Vec<f32>,
    /// `[dst + count * src]`, `None` where no stream takes from another.
    pub comb: Option<Vec<f32>>,
}

/// An orthonormal basis of what sums to zero over `n` streams,
/// `[n][n - 1]`.
pub fn helmert(n: usize) -> Vec<f32> {
    let at = |i: usize, j: usize| {
        let v = match i {
            i if i <= j => 1.0,
            i if i == j + 1 => -((j + 1) as f32),
            _ => 0.0,
        };
        v / (((j + 1) * (j + 2)) as f32).sqrt()
    };
    (0..n)
        .flat_map(|i| (0..n - 1).map(move |j| at(i, j)))
        .collect()
}

impl Streams {
    pub(super) fn load(
        file: &ShardedGguf,
        dims: StreamDims,
        rms_eps: f32,
        n_layer: usize,
        n_embd: usize,
    ) -> Result<Self, LoadError> {
        Ok(match dims {
            StreamDims::Chart(dims) => Self::Chart(Chart {
                dims,
                sites: sites(n_layer, |il, of| {
                    let (r, width) = (Reader::block(file, il), chart_selectors(dims.count));
                    let scale = r.vec(&format!("hc_{of}_scale"), &[4])?;
                    Ok(ChartSite {
                        fun: r.mat(&format!("hc_{of}_fn"), &[dims.count * n_embd, width])?,
                        base: r.vec(&format!("hc_{of}_base"), &[width])?.into(),
                        scale: [scale[0], scale[1], scale[2], scale[3]],
                    })
                })?,
                helmert: helmert(dims.count).into(),
            }),
            StreamDims::Apart { gates: dims, fused } => {
                let (top, count) = (Reader::top(file), dims.count);
                Self::Apart(Apart {
                    dims,
                    fused,
                    rms_eps,
                    sites: sites(n_layer, |il, of| {
                        let (r, width) = (Reader::block(file, il), 2 * count);
                        let scale = r.vec(&format!("hc_{of}_scale"), &[2])?;
                        Ok(ApartSite {
                            fun: r.mat(&format!("hc_{of}_fn"), &[count * n_embd, width])?,
                            base: r.vec(&format!("hc_{of}_base"), &[width])?.into(),
                            scale: [scale[0], scale[1]],
                        })
                    })?,
                    head: HcHead {
                        fun: top.mat("output_hc_fn", &[count * n_embd, count])?,
                        base: top.vec("output_hc_base", &[count])?.into(),
                        scale: top.vec("output_hc_scale", &[1])?[0],
                    },
                })
            }
            StreamDims::Sinkhorn { iters, eps } => Self::Sinkhorn(Sinkhorn {
                params: HcParams {
                    form: HcForm::Xing,
                    sinkhorn_iters: iters,
                    eps,
                    rms_eps,
                },
                sites: sites(n_layer, |il, of| {
                    Reader::block(file, il).hc_site(of, n_embd)
                })?,
            }),
        })
    }

    pub fn count(&self) -> usize {
        match self {
            Self::Chart(c) => c.dims.count,
            Self::Apart(a) => a.dims.count,
            Self::Sinkhorn(_) => HC_MULT,
        }
    }

    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let named = |fun| (fun, "hc_fn");
        match self {
            Self::Chart(c) => c.sites.iter().flatten().map(|s| named(&s.fun)).collect(),
            Self::Apart(a) => {
                let sites = a.sites.iter().flatten().map(|s| named(&s.fun));
                sites.chain([named(&a.head.fun)]).collect()
            }
            Self::Sinkhorn(k) => k.sites.iter().flatten().map(|s| named(&s.fun)).collect(),
        }
    }

    /// Every token's embedding, `d` wide, once a stream.
    pub(super) fn start(&self, rows: &[f32], d: usize) -> Vec<f32> {
        let copies = |row| std::iter::repeat_n(row, self.count()).flatten().copied();
        rows.chunks_exact(d).flat_map(copies).collect()
    }

    /// `build_hc_pre`: what the tokens of `streams`, `[n][count][n_embd]`,
    /// read before layer `il`'s attention (`at` 0) or feed-forward (1), and
    /// how their answers go back.
    pub(super) fn read(
        &self,
        (il, at): (usize, usize),
        streams: &[f32],
        d: usize,
    ) -> (Vec<f32>, Vec<Back>) {
        let width = self.count() * d;
        let gates = match self {
            Self::Chart(c) => c.gates(&c.sites[il][at], streams, width),
            Self::Apart(a) => a.gates(&a.sites[il][at], streams, width),
            Self::Sinkhorn(k) => {
                let gates = k.sites[il][at].gates(streams, streams.len() / width, k.params);
                let split = |g: HcGates| {
                    let (post, comb) = (g.post.to_vec(), Some(g.comb.to_vec()));
                    (g.pre.to_vec(), Back { post, comb })
                };
                gates.into_iter().map(split).collect()
            }
        };
        let mut out = Vec::with_capacity(streams.len() / self.count());
        let tokens = streams.chunks_exact(width).zip(gates);
        let back = tokens.map(|(token, (pre, back))| {
            out.extend(match self {
                Self::Apart(_) => collapse(token, &pre),
                Self::Chart(_) | Self::Sinkhorn(_) => reduce(token, &pre),
            });
            back
        });
        let back = back.collect();
        (out, back)
    }

    /// `build_hc_post`: the answers `out`, `[n][n_embd]`, given to the
    /// streams.
    pub(super) fn write(streams: &mut [f32], out: &[f32], back: &[Back]) {
        let (width, d) = (streams.len() / back.len(), out.len() / back.len());
        let tokens = streams.chunks_exact_mut(width).zip(out.chunks_exact(d));
        for ((token, out), back) in tokens.zip(back) {
            match &back.comb {
                Some(comb) => redistribute(token, out, &back.post, comb),
                None => {
                    for (stream, post) in token.chunks_exact_mut(d).zip(&back.post) {
                        stream.iter_mut().zip(out).for_each(|(s, x)| *s += x * post);
                    }
                }
            }
        }
    }

    /// What the output's norm reads: the mean of the streams, or a sum of
    /// them by weights of its own.
    pub(super) fn end(&self, streams: &[f32], d: usize) -> Vec<f32> {
        let tokens = streams.chunks_exact(self.count() * d);
        let one = |t| match self {
            Self::Apart(a) => a.head.reduce(t, a.rms_eps, a.dims.eps),
            Self::Chart(c) => mean(t, c.dims.count),
            Self::Sinkhorn(_) => mean(t, HC_MULT),
        };
        tokens.flat_map(one).collect()
    }
}

/// One of `load` before each layer's attention and before its feed-forward.
fn sites<S>(
    n_layer: usize,
    load: impl Fn(usize, &str) -> Result<S, LoadError>,
) -> Result<Vec<[S; 2]>, LoadError> {
    let layer = |il| Ok([load(il, "attn")?, load(il, "ffn")?]);
    (0..n_layer).map(layer).collect()
}

impl Apart {
    /// The gates of every token of `streams`, each `width` floats.
    fn gates(&self, site: &ApartSite, streams: &[f32], width: usize) -> Vec<(Vec<f32>, Back)> {
        let GateDims {
            count,
            eps,
            magnitude,
        } = self.dims;
        let picked = mixes(&site.fun, streams, streams.len() / width, self.rms_eps);
        let token = |m: &[f32]| {
            let open = |i: usize| sigmoid(m[i] * site.scale[i / count] + site.base[i]);
            let post = (count..2 * count).map(|i| open(i) * magnitude + eps);
            let (post, comb) = (post.collect(), None);
            let pre = (0..count).map(|i| open(i) + eps).collect();
            (pre, Back { post, comb })
        };
        picked.chunks_exact(2 * count).map(token).collect()
    }
}

impl Chart {
    /// The gates of every token of `streams`, each `width` floats.
    fn gates(&self, site: &ChartSite, streams: &[f32], width: usize) -> Vec<(Vec<f32>, Back)> {
        let picked = mul_mat(&site.fun, streams, streams.len() / width);
        let selected = picked.chunks_exact(chart_selectors(self.dims.count));
        let tokens = streams.chunks_exact(width).zip(selected);
        tokens
            .map(|(t, picked)| self.token(site, t, picked))
            .collect()
    }

    /// One token's gates, `picked` what the site's matrix makes of it.
    fn token(&self, site: &ChartSite, token: &[f32], picked: &[f32]) -> (Vec<f32>, Back) {
        let GateDims {
            count: n,
            eps,
            magnitude,
        } = self.dims;
        let squares: Vec<f32> = token.iter().map(|x| x * x).collect();
        let rms = (vec_sum(&squares) / token.len() as f32 + eps).sqrt();
        let z: Vec<f32> = picked.iter().map(|x| x / rms).collect();
        let affine = |at: std::ops::Range<usize>, scale: usize| {
            let z = z[at.clone()].iter().zip(&site.base[at]);
            z.map(move |(z, base)| z * site.scale[scale] + base)
        };
        let pre = affine(0..n, 0).map(sigmoid).collect();
        let post = affine(n..2 * n, 1).map(|x| sigmoid(x) * magnitude);
        let back = Back {
            post: post.collect(),
            comb: Some(self.mix(
                &affine(2 * n..z.len(), 2).collect::<Vec<f32>>(),
                sigmoid(site.scale[3]),
            )),
        };
        (pre, back)
    }

    /// The mix at `z`, `[count - 1][count - 1]` in the Helmert basis, and
    /// `share` of the way to it from no mix at all.
    fn mix(&self, z: &[f32], share: f32) -> Vec<f32> {
        let n = self.dims.count;
        let basis = || self.helmert.chunks_exact(n - 1);
        // `helmert · z`, then `helmert` times that turned over, as the two
        // `ggml_mul_mat`s are: `[dst + n * src]`.
        let half: Vec<Vec<f32>> = basis()
            .map(|h| z.chunks_exact(n - 1).map(|z| vec_dot(h, z)).collect())
            .collect();
        let half = half.iter();
        let e: Vec<f32> = half
            .flat_map(|src| basis().map(|h| vec_dot(h, src)))
            .collect();
        let one = |i: usize| if i.is_multiple_of(n + 1) { 1.0 } else { 0.0 };
        let base = |i: usize| one(i) * 0.5 + 0.5 / n as f32;
        let over = e.iter().enumerate().map(|(i, e)| -(e / base(i)));
        let rho = over.fold(0.0, f32::max) + 1.0;
        let mixed = e.iter().enumerate().map(|(i, e)| {
            let phi = e / rho + base(i);
            (phi - one(i)) * share + one(i)
        });
        mixed.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(count: usize) -> Chart {
        Chart {
            dims: GateDims {
                count,
                eps: 1e-6,
                magnitude: 1.0,
            },
            sites: Vec::new(),
            helmert: helmert(count).into(),
        }
    }

    #[test]
    fn the_basis_is_orthonormal_and_sums_to_zero() {
        for n in 2..=8 {
            let h = helmert(n);
            let column = |j: usize| (0..n).map(move |i| i * (n - 1) + j);
            for a in 0..n - 1 {
                assert!(column(a).map(|i| h[i]).sum::<f32>().abs() < 1e-6);
                for b in 0..n - 1 {
                    let dot: f32 = column(a).zip(column(b)).map(|(i, j)| h[i] * h[j]).sum();
                    assert!((dot - f32::from(a == b)).abs() < 1e-6, "{n}: {a} and {b}");
                }
            }
        }
    }

    /// Whatever the file gives, what a stream takes and what it gives sum
    /// to one, and no weight goes below zero: a point far out comes near.
    #[test]
    fn a_mix_is_doubly_stochastic() {
        for (n, far) in [(3, 0.1), (4, 0.1), (4, 3e4)] {
            let z: Vec<f32> = (0..(n - 1) * (n - 1))
                .map(|i| far * (((i * 7) % 5) as f32 - 1.7))
                .collect();
            let mix = of(n).mix(&z, 1.0);
            for i in 0..n {
                let taken: f32 = (0..n).map(|src| mix[i + n * src]).sum();
                let given: f32 = mix[n * i..n * (i + 1)].iter().sum();
                assert!((taken - 1.0).abs() < 1e-5 && (given - 1.0).abs() < 1e-5);
            }
            let least = mix.iter().copied().fold(1.0, f32::min);
            assert!(least > -1e-6 && (least < 1e-4) == (far > 1.0), "{least}");
            assert_eq!(of(n).mix(&z, 0.0)[..2], [1.0, 0.0]);
        }
    }

    /// The first index of `z` is the source's.
    #[test]
    fn a_mix_is_not_its_transpose() {
        // The first basis vector tells stream 0 from 1, the second both
        // from 2: `z[0 + 2 * 1]`. Its least weight is `e[2, 1]`, twice as
        // far below zero as these two are from it.
        let mix = of(3).mix(&[0.0, 0.0, 0.1, 0.0], 1.0);
        let e = 0.1 / 2f32.sqrt() / 6f32.sqrt();
        let e = e / (1.0 + 2.0 * e / (0.5 / 3.0));
        assert!((mix[3] - (0.5 / 3.0 - e)).abs() < 1e-6, "{mix:?}");
        assert!((mix[1] - (0.5 / 3.0 + e)).abs() < 1e-6, "{mix:?}");
    }
}
