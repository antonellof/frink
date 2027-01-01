//! `zaya1` (ZAYA1-8B): `src/models/zaya1.cpp` at the pin (`447c7e64`), on its
//! own engine, on the host CPU.
//!
//! Plain residual blocks with learned scales, and in each:
//!
//! - attention whose queries and keys pass a depthwise and a grouped causal
//!   convolution, and whose two value heads are the token's own and the one
//!   of the token before ([`cca`]);
//! - one expert a token, chosen by a small network that adds the router's
//!   state of the layer before and has one class more than there are
//!   experts, which skips them ([`router`]).
//!
//! Beside its K and V rows a layer carries the last two tokens' raw queries
//! and keys and the last token's second value. They are the sequence's own
//! and nothing but [`graph::forward`] writes them, one token after the
//! other, so a sequence is never cut back to an earlier position.

mod cca;
mod graph;
mod load;
mod router;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{HostScope, WeightMatrix};

use crate::decoder::ExpertBacking;
use crate::engine::{Engine, ExpertMap, Placement};
use crate::models::deepseek4::graph::N_UBATCH;

pub use load::load_zaya1_engine;

/// The architecture this engine serves.
pub const ZAYA1_ARCH: &str = "zaya1";

/// `zaya1.*` as `load_arch_hparams` (`:4-31`) and the common loader read it.
#[derive(Debug, Clone, PartialEq)]
pub struct Zaya1Hparams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    /// `rope.dimension_count`: the leading part of a head that rotates.
    pub n_rot: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub n_expert: usize,
    pub n_ff_exp: usize,
    /// `router_hidden_size`.
    pub n_router: usize,
}

/// K/V heads: the token's value and the one before (`:14-18`).
pub const N_KV: usize = 2;

impl Zaya1Hparams {
    /// `n_cca_qk`: a token's queries and keys side by side.
    pub fn n_qk(&self) -> usize {
        (self.n_head + N_KV) * self.head_dim
    }
}

/// `zaya1_residual_scale` (`:117-120`): `hs * s_hs + (res * s_res + bias)`.
pub struct ResidualScale {
    pub hs: Vec<f32>,
    pub res: Vec<f32>,
    pub bias: Vec<f32>,
}

impl ResidualScale {
    /// Joins a sublayer's `hs` rows to the stream's `res`, into `res`.
    fn join(&self, hs: &[f32], res: &mut [f32]) {
        let d = self.hs.len();
        for (hs, res) in hs.chunks_exact(d).zip(res.chunks_exact_mut(d)) {
            for (i, (h, r)) in hs.iter().zip(res).enumerate() {
                *r = h * self.hs[i] + (*r * self.res[i] + self.bias[i]);
            }
        }
    }
}

/// One layer's tensors.
pub struct Zaya1Layer {
    pub attn_norm: Arc<[f32]>,
    pub attn: cca::Cca,
    pub attn_residual: ResidualScale,
    pub ffn_norm: Arc<[f32]>,
    pub moe: router::RoutedMoe,
    pub ffn_residual: ResidualScale,
}

pub struct Zaya1Weights {
    pub tok_embd: WeightMatrix,
    /// `res_scale_in`: the embedding is `(x + bias) * scale` (`:287`).
    pub in_scale: Vec<f32>,
    pub in_bias: Vec<f32>,
    pub layers: Vec<Zaya1Layer>,
    pub output_norm: Arc<[f32]>,
    /// `output.weight`, or `None` where the embedding is the head.
    pub output: Option<WeightMatrix>,
}

/// The ZAYA1 engine.
pub struct Zaya1Engine {
    pub hp: Zaya1Hparams,
    pub weights: Zaya1Weights,
    /// K's and V's element width (`--ctk`, f16 by default as upstream). The
    /// convolutions' rows are f32 whatever it is.
    pub kv_dtype: KvDtype,
    /// `-fa`, `auto` by default (`frink_core::attention::FlashAttn`).
    pub flash_attn: FlashAttn,
}

/// One sequence's history.
pub struct Zaya1State {
    n_past: usize,
    layers: Vec<cca::LayerCache>,
}

impl Zaya1Engine {
    /// The attention graph of a ubatch of `n_tokens`.
    fn attn_graph(&self, n_tokens: usize) -> AttnGraph {
        self.flash_attn.graph(false, self.kv_dtype.into(), n_tokens)
    }

    fn output(&self) -> &WeightMatrix {
        self.weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.tok_embd)
    }

    /// The bytes of every routed expert.
    pub fn routed_expert_bytes(&self) -> usize {
        let layers = self.weights.layers.iter();
        layers
            .flat_map(|l| (0..self.hp.n_expert).map(|e| l.moe.routed.expert_bytes(e)))
            .sum()
    }

    /// The store the routed experts stream through, when they do.
    pub fn expert_store(
        &self,
    ) -> Option<&frink_core::expert_store::ExpertStore<crate::loader::GgufExpertSource>> {
        self.weights
            .layers
            .iter()
            .find_map(|l| match &l.moe.routed.experts {
                ExpertBacking::Stored { store, .. } => Some(store.as_ref()),
                ExpertBacking::Resident(_) => None,
            })
    }

    /// Resolves every kernel the engine takes, before the registry is
    /// sealed. Call under a [`HostScope`].
    fn probe_kernels(&self) {
        if !reg::enabled() {
            return;
        }
        let ends = [
            (&self.weights.tok_embd, "token_embd"),
            (self.output(), "output"),
        ];
        let layers = &self.weights.layers;
        let inner = layers
            .iter()
            .flat_map(|l| l.attn.matrices().into_iter().chain(l.moe.matrices()));
        for (m, role) in ends.into_iter().chain(inner) {
            m.probe_kernels(role);
        }
    }
}

impl Engine for Zaya1Engine {
    type State = Zaya1State;

    fn new_state(&self) -> Zaya1State {
        let layers = (0..self.hp.n_layer)
            .map(|_| cca::LayerCache::new(&self.hp, self.kv_dtype))
            .collect();
        Zaya1State { n_past: 0, layers }
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    fn expert_map(&self) -> ExpertMap {
        let blocks = self.weights.layers.iter().map(|l| Some(&l.moe.routed));
        ExpertMap::of(blocks, Placement::host_only())
    }

    fn widest_layer_macs(&self) -> Option<usize> {
        let layers = self.weights.layers.iter();
        layers
            .flat_map(|l| l.attn.matrices())
            .map(|(m, _)| m.rows() * m.cols())
            .max()
    }

    fn forward_token_on_worker(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Zaya1State,
    ) -> Vec<f32> {
        let _host = HostScope::new();
        graph::forward(self, &[token_id], pos, state, true)
    }

    /// The prompt in llama.cpp's ubatches.
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut Zaya1State) -> Vec<f32> {
        let _host = HostScope::new();
        let n_chunks = tokens.len().div_ceil(N_UBATCH);
        let mut last = Vec::new();
        for (i, chunk) in tokens.chunks(N_UBATCH).enumerate() {
            let pos = start_pos + i * N_UBATCH;
            last = frink_core::par::decode_step(self.widest_layer_macs(), || {
                graph::forward(self, chunk, pos, state, i + 1 == n_chunks)
            });
        }
        last
    }
}
