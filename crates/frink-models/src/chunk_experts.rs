//! The second expert bank of `grovemoe`: one chunk expert for every
//! group of `experts_per_group` ordinary experts.
//!
//! `grovemoe.cpp:133-170` runs `build_moe_ffn` twice on the same normed
//! input and the same router logits:
//!
//! ```text
//! moe   = sum_j w_j * expert[id_j](x)
//! chunk = sum_j w_j * chunk_expert[id_j / experts_per_group](x)
//! ffn   = moe + expert_group_scale * chunk
//! ```
//!
//! The second call selects over all the experts, so it finds the same
//! ids and the same weights as the first (`llama-graph.cpp`'s three
//! `LLM_ARCH_GROVEMOE` arms): the weights are read at the EXPERT's id,
//! and only then does the id become its chunk's. Two experts of one group
//! run their chunk expert twice, once for each weight.
//!
//! The chunk's id is a float product cut to an integer,
//! `(int) (id * (1.0f / experts_per_group))`, and not a division: for a
//! group of 41 it sends expert 41 to chunk 0 ([`ChunkExperts::chunk_of`]).
//!
//! [`ChunkExperts`] holds the bank as a [`MoeWeights`] of its own, so
//! every body that runs routed experts runs both banks by the same code:
//! the row and the bucketed bodies on the CPU, the top-k and the
//! packed-plane launches on Metal. A launch that routes and runs the
//! experts in one command has one bank, so each of those declines the
//! layer (`Decoder::gpu_router_matches_host_routing`,
//! `Decoder::cuda_moe_layer_eligible`, `LayerFfnParts::from_layer`).

use frink_gguf::TensorSource;
use frink_moe::{ExpertWeights, RoutingDecision};

use crate::decoder::MoeWeights;
use crate::loader::LoadError;

/// One routed layer's chunk experts.
pub struct ChunkExperts {
    /// The bank. Its router is empty: the layer's own chooses for both.
    /// Always resident, under an expert budget too.
    pub bank: MoeWeights,
    /// `experts_per_group`, at least 1.
    pub group: usize,
    /// `expert_group_scale`, on the bank's sum.
    pub scale: f32,
}

impl ChunkExperts {
    /// Layer `l`'s bank (`grovemoe.cpp:5-7,52-61`): `n_experts / group`
    /// experts, `expert_chunk_feed_forward_length` wide, or a head's
    /// width without that key.
    pub(crate) fn load(
        file: &frink_gguf::ShardedGguf,
        arch: &str,
        l: usize,
        config: &crate::ModelConfig,
    ) -> Result<Self, LoadError> {
        let refuse = |why: String| LoadError::UnsupportedFeature(arch.to_string(), why);
        let key = |s: &str| format!("{arch}.{s}");
        let group = file
            .metadata_u64(&key("experts_per_group"))
            .ok_or_else(|| LoadError::MissingHparam(key("experts_per_group")))?
            as usize;
        let scale = file
            .metadata_f32(&key("expert_group_scale"))
            .ok_or_else(|| LoadError::MissingHparam(key("expert_group_scale")))?;
        let n_experts = config.moe.n_experts;
        if group == 0 || !n_experts.is_multiple_of(group) {
            return Err(refuse(format!(
                "experts_per_group {group} does not divide expert_count {n_experts} \
                 (grovemoe.cpp:31-33 throws)"
            )));
        }
        let width = file
            .metadata_u64(&key("expert_chunk_feed_forward_length"))
            .filter(|&w| w != 0)
            .map_or(config.head_dim, |w| w as usize);
        let n_chunks = n_experts / group;
        let bank = |m: &str, rows: usize, cols: usize| {
            let name = format!("blk.{l}.ffn_{m}_chexps.weight");
            let bank = crate::loader::split_expert_tensor(file, &name, n_chunks)?;
            match bank.iter().find(|w| (w.rows(), w.cols()) != (rows, cols)) {
                Some(w) => Err(refuse(format!(
                    "`{name}` holds {} x {} experts; grovemoe.cpp:59-61 create {rows} x {cols}",
                    w.rows(),
                    w.cols()
                ))),
                None => Ok(bank),
            }
        };
        let hidden = config.hidden_dim;
        let experts: Vec<ExpertWeights> = bank("gate", width, hidden)?
            .into_iter()
            .zip(bank("up", width, hidden)?)
            .zip(bank("down", hidden, width)?)
            .map(|((gate, up), down)| ExpertWeights { gate, up, down })
            .collect();
        Ok(Self {
            bank: MoeWeights::bank(experts, config.moe.n_experts_active),
            group,
            scale,
        })
    }

    /// The chunk expert `id`'s group shares, as the graph computes it.
    pub fn chunk_of(&self, id: usize) -> usize {
        (id as f32 * (1.0 / self.group as f32)) as usize
    }

    /// The layer's routing over this bank: the same weights in the same
    /// order, on each expert's chunk.
    pub(crate) fn decision(&self, of: &RoutingDecision) -> RoutingDecision {
        RoutingDecision {
            expert_ids: of.expert_ids.iter().map(|&e| self.chunk_of(e)).collect(),
            weights: of.weights.clone(),
        }
    }

    /// `out += expert_group_scale * chunk`, `chunk` being this bank's
    /// weighted sums for the same rows.
    pub(crate) fn add_to(&self, out: &mut [f32], chunk: &[f32]) {
        debug_assert_eq!(out.len(), chunk.len());
        for (o, &c) in out.iter_mut().zip(chunk) {
            *o += c * self.scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of_group(group: usize) -> ChunkExperts {
        ChunkExperts {
            bank: MoeWeights::bank(Vec::new(), 1),
            group,
            scale: 0.5,
        }
    }

    /// The ids move to their chunk and may meet there; the weights stay
    /// the experts' own, in their order.
    #[test]
    fn a_group_shares_its_chunk_expert_and_keeps_each_weight() {
        let d = RoutingDecision {
            expert_ids: vec![5, 0, 4],
            weights: vec![0.5, 0.3, 0.2],
        };
        let got = of_group(3).decision(&d);
        assert_eq!(got.expert_ids, vec![1, 0, 1]);
        assert_eq!(got.weights, d.weights);
    }

    /// The graph multiplies by the reciprocal and cuts, so expert 41 of
    /// groups of 41 lands a chunk early. An integer division does not.
    #[test]
    fn the_chunk_id_is_the_graphs_float_product() {
        let c = of_group(41);
        assert_eq!([40, 41, 42].map(|e| c.chunk_of(e)), [0, 0, 1]);
        let two = of_group(2);
        assert!((0..256).all(|e| two.chunk_of(e) == e / 2));
    }

    #[test]
    fn the_scale_is_on_the_chunk_sum_alone() {
        let mut out = vec![1.0, 2.0];
        of_group(2).add_to(&mut out, &[4.0, -2.0]);
        assert_eq!(out, vec![3.0, 1.0]);
    }
}
