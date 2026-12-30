//! The hashed n-gram embedding (`build_inp_ple`, `build_ple`, PLE): on one
//! layer, what a table holds for the last tokens is added to every
//! stream, gated by how well it matches that stream, and again after a
//! causal convolution over the tokens before.
//!
//! DeepSeek-V4.1's Engram hashes into the same kind of table
//! ([`crate::row_table`]) by other rules: there a token map decides which
//! places are dead, here an end-of-sequence token does, and a token that
//! is one itself still reads what came before it.

use std::sync::Arc;

use frink_core::ggml_f32::{contracted, silu_row, vec_sum};
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::hc::sigmoid;
use crate::row_table::RowTable;

/// `ple.*`: which rows of the table a token reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hash {
    pub n_gram: usize,
    pub heads_per_ngram: usize,
    /// `[n_gram]`, by how far back the token is.
    pub multipliers: Vec<u64>,
    /// Per head: the rows it hashes over, and the first of them.
    pub buckets: Vec<u32>,
    pub offsets: Vec<u32>,
    pub eos: usize,
}

impl Hash {
    /// Rows the table must have.
    pub fn n_rows(&self) -> usize {
        let ends = self.offsets.iter().zip(&self.buckets);
        ends.map(|(&o, &b)| o as usize + b as usize)
            .max()
            .unwrap_or(0)
    }

    /// The rows of the token at the end of `history`, order by order.
    /// Going back, the first place that holds the end token or lies
    /// before the sequence reads as the end token, and so does every
    /// older one.
    pub fn rows(&self, history: &[usize], out: &mut Vec<u32>) {
        let (&token, before) = history.split_last().expect("the token itself");
        let mut cut = false;
        let mut mixed = (token as u64).wrapping_mul(self.multipliers[0]);
        for (order, &m) in self.multipliers.iter().enumerate().skip(1) {
            let t = before.len().checked_sub(order).map(|at| before[at]);
            cut |= t.is_none_or(|t| t == self.eos);
            let t = t.filter(|_| !cut).unwrap_or(self.eos);
            mixed ^= (t as u64).wrapping_mul(m);
            let first = (order - 1) * self.heads_per_ngram;
            for head in first..first + self.heads_per_ngram {
                let row = mixed % u64::from(self.buckets[head]);
                out.push(row as u32 + self.offsets[head]);
            }
        }
    }
}

/// The table and the one layer that reads it.
pub struct Ple {
    pub layer: usize,
    pub hash: Hash,
    pub table: RowTable,
    /// `per_layer_token_embd.scale`: what every row is multiplied by.
    pub scale: Option<f32>,
    /// `ple_key`, from a token's rows to a key per stream.
    pub key: WeightMatrix,
    /// `ple_value`, `[n_embd, n_embd]`.
    pub value: WeightMatrix,
    /// `ple_norm_{key,query,conv}`, `[streams][n_embd]`.
    pub key_norm: Arc<[f32]>,
    pub query_norm: Arc<[f32]>,
    pub conv_norm: Arc<[f32]>,
    /// `ple_conv1d`, `[streams * n_embd][kernel]`, the oldest tap first.
    pub conv: Arc<[f32]>,
}

/// What the tokens before a batch leave behind.
#[derive(Clone)]
pub struct PleState {
    /// The last `n_gram - 1` tokens.
    recent: Vec<usize>,
    /// The convolution's inputs, `[(kernel - 1) * dilation]` rows.
    history: Vec<f32>,
}

/// `sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))`; exactly a half at 0.
fn gate(s: f32) -> f32 {
    let sign = f32::from(s > 0.0) - f32::from(s < 0.0);
    sigmoid(sign * s.abs().max(1e-6).sqrt())
}

/// `out[t][c]`, the sum over the taps `k` of
/// `w[c][k] * x[t + k * dilation][c]`: `ggml_conv_2d_dw_direct` over one
/// row per channel. `x` starts with the history, so the last tap reads
/// token `t` itself.
///
/// Each step is one rounding, on x86 too: GCC fuses that loop, whose body
/// skips the taps outside the row, where it leaves `ggml_dsv4_hc_pre`'s
/// unfused (`ggml_f32::running_sum`).
fn convolve(x: &[f32], w: &[f32], width: usize, dilation: usize) -> Vec<f32> {
    let kernel = w.len() / width;
    let n = x.len() / width - (kernel - 1) * dilation;
    let mut out = vec![0f32; n * width];
    for (t, out) in out.chunks_exact_mut(width).enumerate() {
        for k in 0..kernel {
            let row = &x[(t + k * dilation) * width..][..width];
            for (c, (o, x)) in out.iter_mut().zip(row).enumerate() {
                *o = contracted(w[c * kernel + k], *x, *o);
            }
        }
    }
    out
}

impl Ple {
    pub fn matrices(&self) -> [(&WeightMatrix, &'static str); 2] {
        [(&self.key, "ple_key"), (&self.value, "ple_value")]
    }

    fn reach(&self, width: usize) -> usize {
        (self.conv.len() / width - 1) * self.hash.n_gram * width
    }

    pub fn zero_state(&self) -> PleState {
        PleState {
            recent: Vec::new(),
            history: vec![0.0; self.reach(self.conv_norm.len())],
        }
    }

    /// What the table holds for `tokens`, `[n][n_embd]`: one gather for
    /// the ubatch, before its first layer.
    pub fn lookup(&self, state: &mut PleState, tokens: &[usize]) -> Vec<f32> {
        let before = state.recent.len();
        state.recent.extend_from_slice(tokens);
        let mut ids = Vec::new();
        for end in before + 1..=state.recent.len() {
            self.hash.rows(&state.recent[..end], &mut ids);
        }
        let old = state.recent.len().saturating_sub(self.hash.n_gram - 1);
        state.recent.drain(..old);
        let mut rows = self.table.gather(&ids);
        if let Some(scale) = self.scale {
            rows.iter_mut().for_each(|v| *v *= scale);
        }
        rows
    }

    /// `build_ple` for the `n` tokens `found` is from: `streams` is their
    /// `[n][streams][n_embd]`.
    pub fn add(
        &self,
        state: &mut PleState,
        found: &[f32],
        streams: &mut [f32],
        n: usize,
        eps: f32,
    ) {
        let width = self.conv_norm.len();
        let d = self.value.rows();
        let keys = mul_mat(&self.key, found, n);
        let values = mul_mat(&self.value, found, n);
        let scale = 1.0 / (d as f32).sqrt();
        let mut gated = Vec::with_capacity(n * width);
        for (t, (x, key)) in streams
            .chunks_exact(d)
            .zip(keys.chunks_exact(d))
            .enumerate()
        {
            let (token, s) = (t / (width / d), t % (width / d));
            let key = rms_norm(key, &self.key_norm[s * d..][..d], eps);
            let query = rms_norm(x, &self.query_norm[s * d..][..d], eps);
            let products: Vec<f32> = key.iter().zip(&query).map(|(k, q)| k * q).collect();
            let g = gate(vec_sum(&products) * scale);
            gated.extend(values[token * d..][..d].iter().map(|v| v * g));
        }
        for (x, norm) in gated
            .chunks_exact(d)
            .zip(self.conv_norm.chunks_exact(d).cycle())
        {
            state.history.extend(rms_norm(x, norm, eps));
        }
        let out = convolve(&state.history, &self.conv, width, self.hash.n_gram);
        state.history.drain(..n * width);
        for ((streams, gated), out) in streams
            .chunks_exact_mut(width)
            .zip(gated.chunks_exact(width))
            .zip(out.chunks_exact(width))
        {
            for ((x, g), o) in streams.iter_mut().zip(gated).zip(silu_row(out)) {
                *x += g + o;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOS: usize = 9;

    fn rows(history: &[usize]) -> Vec<u32> {
        let hash = Hash {
            n_gram: 3,
            heads_per_ngram: 2,
            multipliers: vec![3, 5, (1 << 61) + 7],
            buckets: vec![101, 103, 107, 109],
            offsets: vec![0, 101, 204, 311],
            eos: EOS,
        };
        assert_eq!(hash.n_rows(), 420);
        let mut out = Vec::new();
        hash.rows(history, &mut out);
        out
    }

    /// Written out by hand: token 4 after 6 after 13, whose product wraps
    /// past 64 bits.
    #[test]
    fn a_row_is_the_rolling_hash_in_its_own_range() {
        let two = (4 * 3) ^ (6 * 5);
        let three = two ^ 13u64.wrapping_mul((1 << 61) + 7);
        let want = [
            two % 101,
            101 + two % 103,
            204 + three % 107,
            311 + three % 109,
        ];
        assert_eq!(rows(&[13, 6, 4]), want.map(|r| r as u32));
    }

    /// An end token and the sequence's start hide what is older. The
    /// token's own being the end token hides nothing.
    #[test]
    fn an_end_token_cuts_what_is_before_it_and_not_its_own_row() {
        assert_eq!(rows(&[4]), rows(&[EOS, EOS, 4]));
        assert_eq!(rows(&[13, EOS, 4]), rows(&[7, EOS, 4]));
        assert_eq!(rows(&[6, 4]), rows(&[EOS, 6, 4]));
        assert_ne!(rows(&[13, 6, 4]), rows(&[EOS, 6, 4]));
        assert_ne!(rows(&[13, 6, EOS]), rows(&[EOS, EOS, EOS]));
        assert_eq!(rows(&[1, 13, 6, 4]), rows(&[2, 13, 6, 4]), "3 tokens count");
    }

    #[test]
    fn the_gate_is_exactly_a_half_at_zero() {
        assert_eq!(gate(0.0), 0.5);
        assert_eq!(gate(4.0), sigmoid(2.0));
        assert_eq!(gate(-4.0), sigmoid(-2.0));
        assert_eq!(gate(1e-12), sigmoid(1e-3));
    }

    /// Rounded twice the second step is 0: `(1 + e)^2` loses its `e^2`.
    #[test]
    fn a_convolution_rounds_each_step_as_the_hosts_ggml_does() {
        let a = 1.0 + f32::EPSILON;
        let want = contracted(a, a, -(a * a));
        assert_eq!(convolve(&[-(a * a), a], &[1.0, a], 1, 1), [want]);
        #[cfg(target_arch = "aarch64")]
        assert_eq!(want, f32::EPSILON * f32::EPSILON);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(want != 0.0, std::is_x86_feature_detected!("fma"));
    }

    /// Two channels, three taps two tokens apart: token `t` sees `t - 4`,
    /// `t - 2` and `t`, the oldest through the first tap.
    #[test]
    fn a_convolution_reaches_back_by_its_dilation() {
        let x: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let w = [100.0, 10.0, 1.0, 1.0, 0.0, 0.0];
        assert_eq!(
            convolve(&x, &w, 2, 2),
            [0.0 + 40.0 + 8.0, 1.0, 200.0 + 60.0 + 10.0, 3.0]
        );
    }
}
