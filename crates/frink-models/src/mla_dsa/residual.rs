//! Attention over the residual (`kimi-k3.cpp`'s `res_push` and `res_mix`):
//! every few layers the residual is stored and starts again from the
//! layer's own answer, and what a block reads is a mix of the stored states
//! and the one that runs. A softmax over their normed scores weighs them.

use std::sync::Arc;

use frink_core::ggml_f32::{scalar_loop_dot_at, soft_max, vec_sum};
use frink_core::matmul::rms_norm;
use frink_gguf::ShardedGguf;

use crate::loader::LoadError;
use crate::models::deepseek4::load::Reader;

/// The scores, `[n_embd]` each, on the normed states.
pub struct Residual {
    /// `attn_res.block_size`: the layers a stored state spans.
    pub block: usize,
    /// `attn_res_score` and `ffn_res_score`, layer by layer.
    pub scores: Vec<[Arc<[f32]>; 2]>,
    /// `output_res_score`, before the output's norm.
    pub output: Arc<[f32]>,
}

impl Residual {
    pub(super) fn load(
        file: &ShardedGguf,
        block: usize,
        n_layer: usize,
        n_embd: usize,
    ) -> Result<Self, LoadError> {
        let vec = |r: Reader<'_>, name| Ok::<_, LoadError>(r.vec(name, &[n_embd])?.into());
        let layer = |il| {
            Ok([
                vec(Reader::block(file, il), "attn_res_score")?,
                vec(Reader::block(file, il), "ffn_res_score")?,
            ])
        };
        Ok(Self {
            block,
            scores: (0..n_layer).map(layer).collect::<Result<_, LoadError>>()?,
            output: vec(Reader::top(file), "output_res_score")?,
        })
    }

    /// Whether layer `il` stores the residual it reads.
    pub fn stores(&self, il: usize) -> bool {
        il.is_multiple_of(self.block)
    }
}

/// What the tokens of `rows`, the last ones of the batch, read of `stored`,
/// each a state of the whole batch.
pub(super) fn mix(stored: &[Vec<f32>], rows: &[f32], score: &[f32], eps: f32) -> Vec<f32> {
    let d = score.len();
    let mut out = Vec::with_capacity(rows.len());
    for (i, now) in rows.chunks_exact(d).enumerate() {
        let of = |state: &'_ Vec<f32>| state.len() - rows.len() + i * d;
        let before: Vec<&[f32]> = stored.iter().map(|s| &s[of(s)..][..d]).collect();
        let states = before.iter().copied().chain([now]);
        let mut p: Vec<f32> = states.map(|s| vec_sum(&rms_norm(s, score, eps))).collect();
        soft_max(&mut p, 1.0);
        // `ggml_dsv4_hc_pre` over the stored ones, then the running one's
        // product added.
        out.extend(now.iter().enumerate().map(|(e, now)| {
            let sum = scalar_loop_dot_at(before.len(), |k| (before[k][e], p[k]));
            sum + now * p[before.len()]
        }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scores that say nothing weigh the states alike, and a score as large
    /// as the softmax's range takes the state it points at. The states are
    /// summed as they are, not normed.
    #[test]
    fn a_mix_weighs_the_states_as_they_are() {
        let stored = [vec![9.0, 9.0, 4.0, 0.0], vec![9.0, 9.0, 0.0, 2.0]];
        let now = [-1.0, 1.0];
        let alike = mix(&stored, &now, &[0.0, 0.0], 1e-6);
        assert!((alike[0] - 1.0).abs() < 1e-6 && (alike[1] - 1.0).abs() < 1e-6);
        let first = mix(&stored, &now, &[200.0, 0.0], 1e-6);
        assert_eq!(first, [4.0, 0.0]);
    }
}
