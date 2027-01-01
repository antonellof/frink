//! `nomic-bert-moe`: `src/models/nomic-bert-moe.cpp` at the pinned commit,
//! over `bert.cpp`'s graph.
//!
//! `nomic-bert`'s rotation with `bert`'s plain GELU FFN, and experts in
//! every layer with `il % moe_every_n_layers == 1` (`bert.cpp:171-184`):
//! a softmax over all of them, the `expert_used_count` best, each
//! `down(gelu(up(x)))` without biases, added by their softmax values as they
//! are, which do not add up to one. The other layers are dense.
//!
//! `expert_weights_scale` and `expert_weights_norm` are not read for this
//! name, and are not here either.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;
use frink_moe::route_top_k_softmax;

use crate::bert_encoder::BertFfn;
use crate::loader::{load_weight_matrix, split_expert_tensor, LoadError};

/// `general.architecture`.
pub const ARCH: &str = "nomic-bert-moe";

/// Which layers have experts, and how many a token takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertLayers {
    pub every: usize,
    pub n_expert: usize,
    pub n_used: usize,
}

impl ExpertLayers {
    /// `None` for a file with no such layer, which is a dense one.
    pub(crate) fn read(
        file: &impl TensorSource,
        n_expert: usize,
        n_used: usize,
    ) -> Result<Option<Self>, LoadError> {
        let every = file
            .metadata_u64(&format!("{ARCH}.moe_every_n_layers"))
            .unwrap_or(0) as usize;
        if every > 0 && n_expert == 0 {
            return Err(LoadError::MissingHparam(format!("{ARCH}.expert_count")));
        }
        Ok((every > 0).then_some(Self {
            every,
            n_expert,
            n_used,
        }))
    }

    pub(crate) fn has(&self, il: usize) -> bool {
        il % self.every == 1
    }
}

/// One layer's experts.
pub struct ExpertFfn {
    router: WeightMatrix,
    up: Vec<WeightMatrix>,
    down: Vec<WeightMatrix>,
    n_used: usize,
}

impl ExpertFfn {
    pub(crate) fn load(
        file: &impl TensorSource,
        il: usize,
        layers: &ExpertLayers,
        (n_embd, n_ff): (usize, usize),
    ) -> Result<Self, LoadError> {
        let name = |part: &str| format!("blk.{il}.{part}.weight");
        let ffn = Self {
            router: load_weight_matrix(file, &name("ffn_gate_inp"))?,
            up: split_expert_tensor(file, &name("ffn_up_exps"), layers.n_expert)?,
            down: split_expert_tensor(file, &name("ffn_down_exps"), layers.n_expert)?,
            n_used: layers.n_used,
        };
        let shape = |m: &WeightMatrix| (m.rows(), m.cols());
        for (part, got, want) in [
            (
                "ffn_gate_inp",
                shape(&ffn.router),
                (layers.n_expert, n_embd),
            ),
            ("ffn_up_exps", shape(&ffn.up[0]), (n_ff, n_embd)),
            ("ffn_down_exps", shape(&ffn.down[0]), (n_embd, n_ff)),
        ] {
            if got != want {
                return Err(LoadError::UnsupportedFeature(
                    ARCH.to_string(),
                    format!("{} is {got:?}, expected {want:?}", name(part)),
                ));
            }
        }
        Ok(ffn)
    }

    /// The FFN over `n` rows. Each expert runs once, over the rows that
    /// chose it, under `ggml_mul_mat_id`'s rule and not as a dense batch of
    /// its own; a row adds its experts up in the order it ranks them.
    pub(crate) fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let d = x.len() / n;
        let logits = self.router.apply_batch(x, n);
        let choices: Vec<_> = logits
            .chunks_exact(self.up.len())
            .map(|row| {
                route_top_k_softmax(row, self.n_used, false, frink_moe::RankedOn::this_run())
            })
            .collect();
        // One answer for each row and rank.
        let mut answers = vec![0.0; n * self.n_used * d];
        for (e, (up, down)) in self.up.iter().zip(&self.down).enumerate() {
            let at: Vec<(usize, usize)> = (0..n)
                .filter_map(|row| {
                    let rank = choices[row].expert_ids.iter().position(|&id| id == e)?;
                    Some((row, rank))
                })
                .collect();
            if at.is_empty() {
                continue;
            }
            let rows: Vec<f32> = at
                .iter()
                .flat_map(|&(row, _)| x[row * d..][..d].iter().copied())
                .collect();
            let hidden = up.apply_batch_routed(&rows, at.len(), None);
            let hidden = BertFfn::GeluSeq.activate(hidden, None, up.rows());
            let out = down.apply_batch_routed(&hidden, at.len(), None);
            for (&(row, rank), out) in at.iter().zip(out.chunks_exact(d)) {
                answers[(row * self.n_used + rank) * d..][..d].copy_from_slice(out);
            }
        }
        let mut sum = vec![0.0; n * d];
        for (row, sum) in sum.chunks_exact_mut(d).enumerate() {
            for (rank, weight) in choices[row].weights.iter().enumerate() {
                let out = &answers[(row * self.n_used + rank) * d..][..d];
                for (s, o) in sum.iter_mut().zip(out) {
                    *s += o * weight;
                }
            }
        }
        sum
    }
}
