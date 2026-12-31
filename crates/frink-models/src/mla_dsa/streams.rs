//! Several residual streams, mixed by a point of a chart
//! (`raon1-mini.cpp`'s `build_hc_pre` and `build_hc_post`): what a block
//! reads is a weighted sum of the streams, and its answer goes back to each
//! by a weight of its own, over streams mixed with each other.
//!
//! Not DeepSeek-V4's ([`crate::models::deepseek4::hc`]), whose reduction and
//! write these are: there a softmax and Sinkhorn make the mix, here it is
//! `chart_base + e / rho`, `e` a matrix whose rows and columns sum to zero,
//! given in the basis of [`helmert`], and `rho` the shrink that keeps every
//! weight from going below zero. A learned share says how far that is from
//! leaving the streams as they are.

use std::sync::Arc;

use frink_core::ggml_f32::{vec_dot, vec_sum};
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::ShardedGguf;

use crate::loader::LoadError;
use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::hc::{mean, redistribute, reduce, sigmoid};
use crate::models::deepseek4::load::Reader;

/// `hyper_connection.{count,epsilon,magnitude}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamDims {
    pub count: usize,
    pub eps: f32,
    /// The largest weight an answer goes back by.
    pub magnitude: f32,
}

impl StreamDims {
    /// What a site's matrix makes of a token: the pre gates, the post gates
    /// and the mix in the Helmert basis.
    pub fn selectors(&self) -> usize {
        2 * self.count + (self.count - 1) * (self.count - 1)
    }
}

/// `hc_{attn,ffn}_{fn,base,scale}`.
pub struct Site {
    pub fun: WeightMatrix,
    /// `[selectors]`.
    pub base: Arc<[f32]>,
    /// The scales of the pre gates, the post gates and the mix, and the
    /// share of the mix before its sigmoid.
    pub scale: [f32; 4],
}

pub struct Streams {
    pub dims: StreamDims,
    /// Before the attention and before the feed-forward, layer by layer.
    pub sites: Vec<[Site; 2]>,
    /// `[count][count - 1]`.
    pub helmert: Arc<[f32]>,
}

/// How one token's answer goes back to its streams.
#[derive(Debug, Clone)]
pub struct Back {
    pub post: Vec<f32>,
    /// `[dst + count * src]`.
    pub comb: Vec<f32>,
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
        n_layer: usize,
        n_embd: usize,
    ) -> Result<Self, LoadError> {
        let width = dims.selectors();
        let site = |il: usize, of: &str| -> Result<Site, LoadError> {
            let r = Reader::block(file, il);
            let scale = r.vec(&format!("hc_{of}_scale"), &[4])?;
            Ok(Site {
                fun: r.mat(&format!("hc_{of}_fn"), &[dims.count * n_embd, width])?,
                base: r.vec(&format!("hc_{of}_base"), &[width])?.into(),
                scale: [scale[0], scale[1], scale[2], scale[3]],
            })
        };
        let layer = |il| Ok([site(il, "attn")?, site(il, "ffn")?]);
        Ok(Self {
            dims,
            sites: (0..n_layer).map(layer).collect::<Result<_, LoadError>>()?,
            helmert: helmert(dims.count).into(),
        })
    }

    pub fn matrices(&self) -> impl Iterator<Item = (&WeightMatrix, &'static str)> {
        self.sites.iter().flatten().map(|s| (&s.fun, "hc_fn"))
    }

    /// Every token's embedding, `d` wide, once a stream.
    pub(super) fn start(&self, rows: &[f32], d: usize) -> Vec<f32> {
        let copies = |row| std::iter::repeat_n(row, self.dims.count).flatten().copied();
        rows.chunks_exact(d).flat_map(copies).collect()
    }

    /// `build_hc_pre`: what the tokens of `streams`,
    /// `[n][count][n_embd]`, read at `site`, and how their answers go back.
    pub(super) fn read(&self, site: &Site, streams: &[f32], d: usize) -> (Vec<f32>, Vec<Back>) {
        let width = self.dims.count * d;
        let picked = mul_mat(&site.fun, streams, streams.len() / width);
        let mut out = Vec::with_capacity(streams.len() / self.dims.count);
        let tokens = streams.chunks_exact(width);
        let selected = picked.chunks_exact(self.dims.selectors());
        let back = tokens.zip(selected).map(|(token, picked)| {
            let (pre, back) = self.gates(site, token, picked);
            out.extend(reduce(token, &pre));
            back
        });
        let back = back.collect();
        (out, back)
    }

    /// One token's gates, `picked` what the site's matrix makes of it.
    fn gates(&self, site: &Site, token: &[f32], picked: &[f32]) -> (Vec<f32>, Back) {
        let StreamDims {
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
            comb: self.mix(
                &affine(2 * n..z.len(), 2).collect::<Vec<f32>>(),
                sigmoid(site.scale[3]),
            ),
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

    /// `build_hc_post`: the answers `out`, `[n][n_embd]`, given to the
    /// streams.
    pub(super) fn write(streams: &mut [f32], out: &[f32], back: &[Back]) {
        let (width, d) = (streams.len() / back.len(), out.len() / back.len());
        let tokens = streams.chunks_exact_mut(width).zip(out.chunks_exact(d));
        for ((token, out), back) in tokens.zip(back) {
            redistribute(token, out, &back.post, &back.comb);
        }
    }

    /// What the output's norm reads: the mean of the streams.
    pub(super) fn end(&self, streams: &[f32], d: usize) -> Vec<f32> {
        let tokens = streams.chunks_exact(self.dims.count * d);
        tokens.flat_map(|t| mean(t, self.dims.count)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(count: usize) -> Streams {
        Streams {
            dims: StreamDims {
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
