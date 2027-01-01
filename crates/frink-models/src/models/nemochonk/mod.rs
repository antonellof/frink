//! `nemochonk` (Mistral 5 Nano and Flash): `src/models/nemochonk.cpp`
//! at the pin (`752103e9`), on its own engine, on the host CPU.
//!
//! Nothing here is a generic-decoder row: the residual is three streams
//! mixed by learned constants ([`learned_streams`]), a layer's mixer is either a
//! gated delta product (`gdp`) or multi-query attention with no
//! position encoding, over the positions a sparse indexer keeps
//! (`attend`), and the routed experts work in a latent width and read
//! the streams as they were before the mixer wrote ([`moe`]). One module
//! per part, the layer walk in [`graph`], the keys and tensors in
//! [`load`].
//!
//! The streams are not DeepSeek-V4's hyper-connections, though the keys
//! share a name: those derive each gate from the streams themselves and
//! balance it, these are numbers in the file.
//!
//! Plan and census: `docs/plans/nemochonk.md`. Evidence:
//! `tests/nemochonk_graphs.rs` (libllama goldens at the pin) and the
//! oracle's `frink parity` rows for the `nemochonk*` fixtures. No real
//! checkpoint has been run.

mod attend;
mod gdp;
mod graph;
mod load;
mod moe;

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{HostScope, WeightMatrix};
use frink_moe::{GluAct, SelectionRule};

use crate::decoder::ExpertBacking;
use crate::engine::{Engine, ExpertMap, Placement};
use crate::learned_streams;
use crate::models::deepseek4::graph::N_UBATCH;

pub use load::load_nemochonk_engine;

/// The architecture this engine serves.
pub const NEMOCHONK_ARCH: &str = "nemochonk";

/// `hyper_connection.count`; the loader refuses any other.
const N_STREAM: usize = 3;

/// `hparams.relu_clamp` (`:25`), in the experts, the shared expert and
/// the dense FFN alike.
const ACT: GluAct = GluAct::ReluSqrTanh { limit: 16.0 };

/// `nemochonk.*` as `load_arch_hparams` (`:5-85`) and the common loader
/// read it.
#[derive(Debug, Clone)]
pub struct NemochonkHparams {
    /// The trunk, without the MTP block.
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    /// The indexer's LayerNorms.
    pub norm_eps: f32,
    pub n_head: usize,
    pub head_dim: usize,
    pub index_heads: usize,
    pub index_head_dim: usize,
    pub index_top_k: usize,
    /// `ssm.group_count`: the delta product's heads.
    pub groups: usize,
    /// `ssm.decay_min`, which clamps when negative.
    pub decay_min: f32,
    pub latent: usize,
    pub n_expert: usize,
    /// Where `exp_probs_b` is added (`router_bias_space`).
    pub selection: SelectionRule,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    /// One entry per trunk layer.
    pub layers: Vec<LayerKind>,
}

/// What one layer is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerKind {
    /// `head_count_kv` 0: a gated delta product, else attention.
    pub recurrent: bool,
    pub ffn: FfnKind,
}

/// A layer's feed-forward. A file that states both widths gets the
/// experts (`:167,181`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense { width: usize },
    Experts { width: usize, used: usize },
}

/// A layer's token mixer.
pub enum Mixer {
    Gdp(gdp::Gdp),
    Attention(attend::Attention),
}

/// A layer's feed-forward and the tensors around it.
pub struct Ffn {
    pub site: learned_streams::Site,
    pub body: FfnBody,
}

pub enum FfnBody {
    Dense(moe::UpDown),
    /// With `hc_moe_read` and `ffn_pre_exp_norm`: the read the router
    /// and the latent projection take BEFORE the mixer writes (`:262`).
    Experts {
        shortcut: learned_streams::Read,
        moe: Box<moe::LatentMoe>,
    },
}

/// One layer's tensors.
pub struct NemochonkLayer {
    pub site: learned_streams::Site,
    pub mixer: Mixer,
    pub ffn: Option<Ffn>,
}

pub struct NemochonkWeights {
    pub tok_embd: WeightMatrix,
    pub layers: Vec<NemochonkLayer>,
    /// `hc_head_read` and `output_norm`.
    pub head: learned_streams::Read,
    pub output: WeightMatrix,
}

/// The NemoChonk engine.
pub struct NemochonkEngine {
    pub hp: NemochonkHparams,
    pub weights: NemochonkWeights,
    /// The K, V and indexer-key element width (`--ctk`, f16 by default
    /// as upstream). The recurrent states are f32 whatever it is.
    pub kv_dtype: KvDtype,
    /// `-fa`, `auto` by default (`frink_core::attention::FlashAttn`).
    pub flash_attn: FlashAttn,
}

/// One layer's history.
enum LayerState {
    Gdp(frink_core::recurrent_state::RecurrentState),
    Attention(attend::LayerCache),
}

/// One sequence's history.
pub struct NemochonkState {
    n_past: usize,
    layers: Vec<LayerState>,
}

impl NemochonkEngine {
    /// The attention graph of a ubatch of `n_tokens`.
    pub(crate) fn attn_graph(&self, n_tokens: usize) -> AttnGraph {
        self.flash_attn.graph(false, self.kv_dtype.into(), n_tokens)
    }

    fn moes(&self) -> impl Iterator<Item = &moe::LatentMoe> {
        self.weights.layers.iter().filter_map(|l| match &l.ffn {
            Some(Ffn {
                body: FfnBody::Experts { moe, .. },
                ..
            }) => Some(&**moe),
            _ => None,
        })
    }

    /// The bytes of every routed expert.
    pub fn routed_expert_bytes(&self) -> usize {
        self.moes()
            .flat_map(|m| (0..self.hp.n_expert).map(|e| m.routed.expert_bytes(e)))
            .sum()
    }

    /// The store the routed experts stream through, when they do.
    pub fn expert_store(
        &self,
    ) -> Option<&frink_core::expert_store::ExpertStore<crate::loader::GgufExpertSource>> {
        self.moes().find_map(|m| match &m.routed.experts {
            ExpertBacking::Stored { store, .. } => Some(store.as_ref()),
            ExpertBacking::Resident(_) => None,
        })
    }

    /// Resolves every kernel the engine will take, before the registry is
    /// sealed. Call under a [`HostScope`]: the engine runs nowhere else.
    fn probe_kernels(&self) {
        if !reg::enabled() {
            return;
        }
        let w = &self.weights;
        w.tok_embd.probe_kernels("token_embd");
        w.output.probe_kernels("output");
        for l in &w.layers {
            let mixer = match &l.mixer {
                Mixer::Gdp(g) => g.matrices(),
                Mixer::Attention(a) => a.matrices(),
            };
            let ffn = match l.ffn.as_ref().map(|f| &f.body) {
                Some(FfnBody::Dense(d)) => d.matrices().to_vec(),
                Some(FfnBody::Experts { moe, .. }) => moe.matrices(),
                None => Vec::new(),
            };
            for (m, role) in mixer.into_iter().chain(ffn) {
                m.probe_kernels(role);
            }
        }
    }
}

impl Engine for NemochonkEngine {
    type State = NemochonkState;

    fn new_state(&self) -> NemochonkState {
        NemochonkState {
            n_past: 0,
            layers: self
                .weights
                .layers
                .iter()
                .map(|l| match &l.mixer {
                    Mixer::Gdp(_) => LayerState::Gdp(gdp::Gdp::zero_state(&self.hp)),
                    Mixer::Attention(_) => {
                        LayerState::Attention(attend::LayerCache::new(self.kv_dtype))
                    }
                })
                .collect(),
        }
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    fn expert_map(&self) -> ExpertMap {
        let blocks = self.weights.layers.iter().map(|l| match &l.ffn {
            Some(Ffn {
                body: FfnBody::Experts { moe, .. },
                ..
            }) => Some(&moe.routed),
            _ => None,
        });
        ExpertMap::of(blocks, Placement::host_only())
    }

    fn widest_layer_macs(&self) -> Option<usize> {
        self.weights
            .layers
            .iter()
            .flat_map(|l| match &l.mixer {
                Mixer::Gdp(g) => g.matrices(),
                Mixer::Attention(a) => a.matrices(),
            })
            .map(|(m, _)| m.rows() * m.cols())
            .max()
    }

    fn forward_token_on_worker(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut NemochonkState,
    ) -> Vec<f32> {
        let _host = HostScope::new();
        graph::forward(self, &[token_id], pos, state, true)
    }

    /// The prompt in llama.cpp's ubatches.
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut NemochonkState) -> Vec<f32> {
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
