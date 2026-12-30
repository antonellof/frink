//! The hyper-connections (`build_hc_mix`, `build_hc_combine`): several
//! residual streams in place of layer norms, reduced to one vector in
//! front of each sublayer and written back after it.
//!
//! Not DeepSeek-V4's, though the keys and two ggml ops are shared: there a
//! stream has one gate and the streams are mixed with each other; here
//! every element of every stream has a gate, the reduction is the norm,
//! and a stream keeps its own residual.
//!
//! Inside the layers the reduction and the write are the fused CPU ops'
//! (`ggml_dsv4_hc_pre` gated, `ggml_dsv4_hc_post` with no mixing matrix),
//! which upstream runs by default; the output's reduction has no layer
//! number and is plain ggml ops ([`Reduce::collapse`]). The MTP block's
//! output has its block's number, so it is the fused op again
//! ([`Reduce::read`]).

use std::sync::Arc;

use frink_core::ggml_f32::{running_sum, silu_row};
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::hc::sigmoid;

/// What turns the streams into the gate that reduces them.
pub struct Reduce {
    /// `*_norm`, `[streams][n_embd]`: each stream is normed on its own.
    pub norm: Arc<[f32]>,
    /// `*_down`, from every stream to the low rank. In front of a layer's
    /// site it may hold the site's `inject` rows too, after its own.
    pub down: WeightMatrix,
    /// `*_up`, back to every element of every stream.
    pub up: WeightMatrix,
}

/// Where a site's write weights come from.
pub enum Inject {
    /// The last rows of [`Reduce::down`] (`hc_*_down_inject`).
    Joined,
    /// `hc_*_inject`.
    Separate(WeightMatrix),
}

/// `hc_{attn,ffn}_*`: the streams around one sublayer.
pub struct Site {
    pub reduce: Reduce,
    pub inject: Inject,
}

/// `n` tokens' streams reduced for a sublayer, and what its answer is
/// written back with.
pub struct Reduced {
    /// `[n][n_embd]`: the sublayer's input.
    pub cur: Vec<f32>,
    /// `[n][streams]`, before the sigmoid.
    pub inject: Vec<f32>,
}

impl Reduce {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        vec![(&self.down, "hc_down"), (&self.up, "hc_up")]
    }

    /// Every stream normed, `[n][streams][n_embd]`.
    fn normed(&self, streams: &[f32], d: usize, eps: f32) -> Vec<f32> {
        streams
            .chunks_exact(d)
            .zip(self.norm.chunks_exact(d).cycle())
            .flat_map(|(x, gamma)| rms_norm(x, gamma, eps))
            .collect()
    }

    /// The gates' logits, `[n][streams][n_embd]`, and what is left of the
    /// down projection's rows past the low rank, already averaged.
    fn gate(&self, normed: &[f32], n: usize, n_streams: usize) -> (Vec<f32>, Vec<f32>) {
        let mean = 1.0 / n_streams as f32;
        let mut low = mul_mat(&self.down, normed, n);
        low.iter_mut().for_each(|v| *v *= mean);
        let rank = self.up.cols();
        let (mut mid, mut rest) = (Vec::with_capacity(n * rank), Vec::new());
        for row in low.chunks_exact(self.down.rows()) {
            mid.extend(silu_row(&row[..rank]));
            rest.extend_from_slice(&row[rank..]);
        }
        (mul_mat(&self.up, &mid, n), rest)
    }

    /// `build_hc_mix` inside a layer: `ggml_dsv4_hc_pre_gated`.
    fn read(&self, streams: &[f32], n: usize, d: usize, eps: f32) -> Read {
        let n_streams = self.norm.len() / d;
        let mean = 1.0 / n_streams as f32;
        let normed = self.normed(streams, d, eps);
        let (gate, rest) = self.gate(&normed, n, n_streams);
        let width = n_streams * d;
        let mut cur = Vec::with_capacity(n * d);
        for (x, gate) in normed.chunks_exact(width).zip(gate.chunks_exact(width)) {
            let mut sum = vec![0f32; d];
            for (x, gate) in x.chunks_exact(d).zip(gate.chunks_exact(d)) {
                for ((s, &x), &g) in sum.iter_mut().zip(x).zip(gate) {
                    *s = running_sum(*s, x, sigmoid(g));
                }
            }
            cur.extend(sum.iter().map(|s| mean * s));
        }
        Read { cur, normed, rest }
    }

    /// `build_hc_mix` past the last layer: `n` tokens' streams to the
    /// output's input. Its products and sums are ops of their own.
    pub fn collapse(&self, streams: &[f32], n: usize, d: usize, eps: f32) -> Vec<f32> {
        let n_streams = self.norm.len() / d;
        let x = self.normed(streams, d, eps);
        let (gate, _) = self.gate(&x, n, n_streams);
        let gated: Vec<f32> = x.iter().zip(&gate).map(|(x, &g)| x * sigmoid(g)).collect();
        let mean = 1.0 / n_streams as f32;
        gated
            .chunks_exact(n_streams * d)
            .flat_map(|token| {
                (0..d).map(move |e| {
                    let later = token.iter().skip(d + e).step_by(d);
                    later.fold(token[e], |sum, v| sum + v) * mean
                })
            })
            .collect()
    }
}

/// [`Reduce::read`]'s answer: the reduced streams, the normed ones, and
/// [`Reduce::gate`]'s rest.
struct Read {
    cur: Vec<f32>,
    normed: Vec<f32>,
    rest: Vec<f32>,
}

/// What reduces the streams in front of the output.
pub enum Head {
    /// `output_hc_*`.
    Trunk(Reduce),
    /// `nextn.hc_head_*`.
    Mtp(Reduce),
}

impl Head {
    pub fn weights(&self) -> &Reduce {
        match self {
            Head::Trunk(r) | Head::Mtp(r) => r,
        }
    }

    pub fn collapse(&self, streams: &[f32], n: usize, d: usize, eps: f32) -> Vec<f32> {
        match self {
            Head::Trunk(r) => r.collapse(streams, n, d, eps),
            Head::Mtp(r) => r.read(streams, n, d, eps).cur,
        }
    }
}

impl Site {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = self.reduce.matrices();
        if let Inject::Separate(w) = &self.inject {
            m.push((w, "hc_inject"));
        }
        m
    }

    /// `build_hc_mix` for `n` tokens of `[n][streams][n_embd]`.
    pub fn read(&self, streams: &[f32], n: usize, d: usize, eps: f32) -> Reduced {
        let Read { cur, normed, rest } = self.reduce.read(streams, n, d, eps);
        let inject = match &self.inject {
            Inject::Joined => rest,
            Inject::Separate(w) => {
                let mean = 1.0 / (self.reduce.norm.len() / d) as f32;
                let mut inject = mul_mat(w, &normed, n);
                inject.iter_mut().for_each(|v| *v *= mean);
                inject
            }
        };
        Reduced { cur, inject }
    }
}

/// `build_hc_combine`: `out` added to every stream, twice the sigmoid of
/// its weight at a time, so a weight of zero is a plain residual.
pub fn write(streams: &mut [f32], out: &[f32], inject: &[f32], d: usize) {
    let n_streams = streams.len() / out.len();
    for ((streams, out), inject) in streams
        .chunks_exact_mut(n_streams * d)
        .zip(out.chunks_exact(d))
        .zip(inject.chunks_exact(n_streams))
    {
        for (stream, &w) in streams.chunks_exact_mut(d).zip(inject) {
            let w = sigmoid(w) * 2.0;
            for (s, x) in stream.iter_mut().zip(out) {
                // Two statements in `ggml_dsv4_hc_post`, so two roundings.
                *s += x * w;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_core::Tensor;

    fn mat(rows: usize, cols: usize, data: Vec<f32>) -> WeightMatrix {
        WeightMatrix::F32(Tensor::new(data, vec![rows, cols]))
    }

    /// Two streams of two elements: each normed alone and scaled by its
    /// own gamma, and with closed-form gates averaged element by element.
    #[test]
    fn a_reduction_gates_every_element_and_averages_the_streams() {
        let reduce = Reduce {
            norm: vec![1.0, 1.0, 2.0, 4.0].into(),
            down: mat(1, 4, vec![0.0; 4]),
            up: mat(4, 1, vec![0.0; 4]),
        };
        // Normed: [1, -1] and [1, 1]; every gate a half.
        let streams = [3.0, -3.0, 5.0, 5.0];
        let want = [(0.5 + 1.0) / 2.0, (-0.5 + 2.0) / 2.0];
        assert_eq!(reduce.collapse(&streams, 1, 2, 0.0), want);
        let site = Site {
            reduce,
            inject: Inject::Separate(mat(2, 4, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])),
        };
        let r = site.read(&streams, 1, 2, 0.0);
        assert_eq!(r.cur, want);
        assert_eq!(r.inject, [0.5, 2.0], "from the normed streams, averaged");
    }

    /// The joined rows are the low rank first, then the write weights.
    #[test]
    fn joined_rows_are_the_separate_ones() {
        let norm: Arc<[f32]> = vec![1.0, 0.5, 2.0, 1.5].into();
        let down = vec![0.3, -0.7, 0.2, 0.9];
        let inject = vec![1.0, 0.1, -0.4, 0.2, -0.6, 0.8, 0.5, -1.0];
        let up = || mat(4, 1, vec![2.0, -1.0, 0.5, 3.0]);
        let joined = Site {
            reduce: Reduce {
                norm: norm.clone(),
                down: mat(3, 4, [down.clone(), inject.clone()].concat()),
                up: up(),
            },
            inject: Inject::Joined,
        };
        let separate = Site {
            reduce: Reduce {
                norm,
                down: mat(1, 4, down),
                up: up(),
            },
            inject: Inject::Separate(mat(2, 4, inject)),
        };
        let streams = [0.4, -1.0, 2.0, 0.3, 1.0, 1.0, -0.2, 0.7];
        let (a, b) = (
            joined.read(&streams, 2, 2, 1e-6),
            separate.read(&streams, 2, 2, 1e-6),
        );
        assert_eq!((a.cur, a.inject), (b.cur, b.inject));
    }

    #[test]
    fn a_weight_of_zero_is_a_plain_residual() {
        let mut streams = [1.0, 2.0, 3.0, 4.0];
        write(&mut streams, &[10.0, 20.0], &[0.0, f32::NEG_INFINITY], 2);
        assert_eq!(streams, [11.0, 22.0, 3.0, 4.0]);
    }
}
