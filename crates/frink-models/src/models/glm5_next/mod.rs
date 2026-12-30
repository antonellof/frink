//! `glm5-next` (GLM-5.3-Flash): `src/models/glm5-next.cpp` at the pin
//! (`447c7e64`), as a text model on its own engine, on the host CPU or
//! whole on Metal ([`metal`]).
//!
//! Two kinds of layer, over the four hyper-connected residual streams and
//! the routed experts of DeepSeek-V4
//! ([`crate::models::deepseek4::hc`], [`crate::models::deepseek4::moe`]):
//!
//! - Kimi's delta attention, a gated delta net whose decay is one a head
//!   AND key channel ([`kda`]);
//! - multi-head latent attention without a rotation, over the positions
//!   an indexer keeps: the best blocks of `attention.indexer.kpool`
//!   positions, and the unfinished one ([`dsa`], [`index`]). A layer
//!   without an indexer of its own reads what the last one kept.
//!
//! One module per part, the layer walk in [`graph`], the keys and tensors
//! in [`load`]. No embedding, norm or head is unusual but one: the output
//! reads the plain mean of the streams.
//!
//! Plan, evidence and what is refused: `docs/plans/glm5-next.md`.

mod dsa;
mod graph;
mod index;
mod kda;
mod load;
#[cfg(feature = "metal")]
mod metal;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::recurrent_state::RecurrentState;
use frink_core::weight_matrix::{HostScope, WeightMatrix};
use frink_moe::{ExpertWeights, GluAct};

use crate::decoder::{ExpertBacking, MoeWeights, StepFailed};
use crate::engine::{Engine, ExpertMap, Placement};
use crate::models::deepseek4::graph::N_UBATCH;
use crate::models::deepseek4::hc::{HcParams, HcSite};
use crate::models::deepseek4::moe::Moe;

pub use load::load_glm5_next_engine;

/// The architecture this engine serves.
pub const GLM5_NEXT_ARCH: &str = "glm5-next";

/// `glm5-next.*` as `load_arch_hparams` (`:7-65`) and the common loader
/// read it.
#[derive(Debug, Clone)]
pub struct Glm5NextHparams {
    /// The trunk, without the MTP block.
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub rms_eps: f32,
    /// `attention.layer_norm_epsilon`: the index key's norm.
    pub norm_eps: f32,
    pub hc: HcParams,
    pub kda: KdaHparams,
    pub mla: MlaHparams,
    pub index: IndexHparams,
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// One entry per trunk layer.
    pub layers: Vec<LayerKind>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdaHparams {
    /// `ssm.conv_kernel`.
    pub d_conv: usize,
    /// `kda.head_dim`: a head's key and value width.
    pub head_dim: usize,
    /// `kda.gate_lower_bound`: the log decay is this times a sigmoid
    /// rather than a softplus.
    pub gate_lower_bound: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaHparams {
    pub q_lora: usize,
    /// `attention.kv_lora_rank`: the latent a position is cached as.
    pub kv_lora: usize,
    /// `attention.key_length_mla`.
    pub k_head_dim: usize,
    /// `attention.value_length_mla`.
    pub v_head_dim: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexHparams {
    pub heads: usize,
    pub head_dim: usize,
    /// `attention.indexer.kpool`: the positions of a block.
    pub block: usize,
    /// `attention.indexer.top_k / kpool`: the blocks kept.
    pub kept: usize,
}

/// A layer's token mixer, as the header states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Kimi's delta attention.
    Linear,
    /// Latent attention over chosen positions, the choice its own with
    /// `indexer`, else the last such layer's.
    Latent { indexer: bool },
}

/// A layer's token mixer.
pub enum Mixer {
    Linear(Box<kda::Kda>),
    Latent(Box<dsa::Dsa>),
}

pub enum Ffn {
    /// The first `leading_dense_block_count` layers.
    Dense(Box<ExpertWeights>, GluAct),
    Routed(Box<Moe>),
}

/// One layer's tensors.
pub struct Glm5NextLayer {
    pub hc_attn: HcSite,
    pub attn_norm: Arc<[f32]>,
    pub mixer: Mixer,
    pub hc_ffn: HcSite,
    pub ffn_norm: Arc<[f32]>,
    pub ffn: Ffn,
}

pub struct Glm5NextWeights {
    pub tok_embd: WeightMatrix,
    pub layers: Vec<Glm5NextLayer>,
    pub output_norm: Arc<[f32]>,
    pub output: WeightMatrix,
}

/// The GLM-5.3-Flash engine.
pub struct Glm5NextEngine {
    pub hp: Glm5NextHparams,
    pub weights: Glm5NextWeights,
    /// The latent's and the index keys' element width (`--ctk`, f16 by
    /// default as upstream). The recurrent states are f32 whatever it is.
    pub kv_dtype: KvDtype,
    /// `-fa`, `auto` by default (`frink_core::attention::FlashAttn`).
    pub flash_attn: FlashAttn,
    /// What the device run reads beside the weights, or why it cannot
    /// take this file; built on first use.
    #[cfg(feature = "metal")]
    pub(crate) device_plan: std::sync::OnceLock<Result<metal::DevicePlan, &'static str>>,
    /// For tests: the batch, counted from 1 over every sequence, that is
    /// reported as failed by the device. 0 is none.
    #[doc(hidden)]
    pub fail_batch: AtomicUsize,
}

/// One layer's history.
enum LayerState {
    Linear(RecurrentState),
    Latent(dsa::LayerCache),
}

/// One sequence's history. With `device` set the layers' is there, and
/// `layers` is empty.
pub struct Glm5NextState {
    n_past: usize,
    layers: Vec<LayerState>,
    #[cfg(feature = "metal")]
    device: Option<frink_metal::glm5_next::Glm5NextDevice>,
    /// Set by the batch the device did not finish, and by a device with no
    /// room for the sequence. No batch runs after it, here or on the host.
    failed: Option<StepFailed>,
}

impl Glm5NextState {
    /// Whether the sequence runs on the device.
    pub fn on_device(&self) -> bool {
        #[cfg(feature = "metal")]
        return self.device.is_some();
        #[cfg(not(feature = "metal"))]
        false
    }
}

impl Mixer {
    fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        match self {
            Mixer::Linear(k) => k.matrices(),
            Mixer::Latent(a) => a.matrices(),
        }
    }
}

impl Ffn {
    fn routed(&self) -> Option<&MoeWeights> {
        match self {
            Ffn::Dense(..) => None,
            Ffn::Routed(m) => Some(&m.routed),
        }
    }

    fn routed_mut(&mut self) -> Option<&mut MoeWeights> {
        match self {
            Ffn::Dense(..) => None,
            Ffn::Routed(m) => Some(&mut m.routed),
        }
    }

    fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let (glus, router) = match self {
            Ffn::Dense(w, _) => (std::slice::from_ref(&**w), None),
            Ffn::Routed(m) => (&m.routed.shared_experts[..], Some(&m.routed.router)),
        };
        let glus = glus.iter().flat_map(|w| {
            [
                (&w.gate, "ffn_gate"),
                (&w.up, "ffn_up"),
                (&w.down, "ffn_down"),
            ]
        });
        router
            .map(|r| (r, "ffn_gate_inp"))
            .into_iter()
            .chain(glus)
            .collect()
    }
}

impl Glm5NextEngine {
    /// The attention graph of a ubatch of `n_tokens`.
    fn attn_graph(&self, n_tokens: usize) -> AttnGraph {
        self.flash_attn.graph(false, self.kv_dtype.into(), n_tokens)
    }

    fn routed(&self) -> impl Iterator<Item = &MoeWeights> {
        self.weights.layers.iter().filter_map(|l| l.ffn.routed())
    }

    /// The bytes of every routed expert.
    pub fn routed_expert_bytes(&self) -> usize {
        self.routed()
            .flat_map(|m| (0..self.hp.n_expert).map(|e| m.expert_bytes(e)))
            .sum()
    }

    /// The store the routed experts stream through, when they do.
    pub fn expert_store(
        &self,
    ) -> Option<&frink_core::expert_store::ExpertStore<crate::loader::GgufExpertSource>> {
        self.routed().find_map(|m| match &m.experts {
            ExpertBacking::Stored { store, .. } => Some(store.as_ref()),
            ExpertBacking::Resident(_) => None,
        })
    }

    /// Why a sequence would not run on the device this build has.
    fn refused(&self) -> Option<&'static str> {
        #[cfg(feature = "metal")]
        return self.device_refusal();
        #[cfg(not(feature = "metal"))]
        None
    }

    /// Refuses, by what is missing, an offload that was asked for and
    /// that a sequence would not get. Ask after `kv_dtype` is set.
    pub fn require_device(&self) -> Result<(), String> {
        crate::offload::whole_on_metal("GLM-5.3-Flash", || self.refused())
    }

    /// Counts a batch towards `fail_batch`, and whether this is the one.
    fn batch_fails(&self) -> bool {
        self.fail_batch.load(Relaxed) > 0 && self.fail_batch.fetch_sub(1, Relaxed) == 1
    }

    /// Resolves every kernel the engine takes on the host, before the
    /// registry is sealed. Call under a [`HostScope`].
    fn probe_kernels(&self) {
        if !reg::enabled() {
            return;
        }
        let w = &self.weights;
        let mut matrices = vec![(&w.tok_embd, "token_embd"), (&w.output, "output")];
        for l in &w.layers {
            matrices.extend([(&l.hc_attn.fun, "hc_attn_fn"), (&l.hc_ffn.fun, "hc_ffn_fn")]);
            matrices.extend(l.mixer.matrices());
            matrices.extend(l.ffn.matrices());
        }
        for (m, role) in matrices {
            m.probe_kernels(role);
        }
    }
}

impl Engine for Glm5NextEngine {
    type State = Glm5NextState;

    fn new_state(&self) -> Glm5NextState {
        #[cfg(feature = "metal")]
        let (device, failed) = match metal::new_device(self) {
            Ok(device) => (device, None),
            Err(why) => (None, Some(StepFailed::Device(why))),
        };
        #[cfg(not(feature = "metal"))]
        let failed = None;
        let mut state = Glm5NextState {
            n_past: 0,
            layers: Vec::new(),
            #[cfg(feature = "metal")]
            device,
            failed,
        };
        if !state.on_device() {
            let layers = self.weights.layers.iter().map(|l| match &l.mixer {
                Mixer::Linear(k) => LayerState::Linear(k.zero_state()),
                Mixer::Latent(_) => LayerState::Latent(dsa::LayerCache::new(self.kv_dtype)),
            });
            state.layers = layers.collect();
        }
        state
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    fn expert_map(&self) -> ExpertMap {
        let blocks = self.weights.layers.iter().map(|l| l.ffn.routed());
        ExpertMap::of(blocks, Placement::whole_or_host(|| self.refused()))
    }

    fn failure<'s>(&self, state: &'s Glm5NextState) -> Option<&'s StepFailed> {
        state.failed.as_ref()
    }

    fn widest_layer_macs(&self) -> Option<usize> {
        self.weights
            .layers
            .iter()
            .flat_map(|l| l.mixer.matrices())
            .map(|(m, _)| m.rows() * m.cols())
            .max()
    }

    fn forward_token_on_worker(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Glm5NextState,
    ) -> Vec<f32> {
        let _host = HostScope::new();
        graph::forward(self, &[token_id], pos, state, true)
    }

    /// The prompt in llama.cpp's ubatches.
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut Glm5NextState) -> Vec<f32> {
        let _host = HostScope::new();
        let n_chunks = tokens.len().div_ceil(N_UBATCH);
        let mut last = Vec::new();
        for (i, chunk) in tokens.chunks(N_UBATCH).enumerate() {
            let pos = start_pos + i * N_UBATCH;
            last = frink_core::par::decode_step(self.widest_layer_macs(), || {
                graph::forward(self, chunk, pos, state, i + 1 == n_chunks)
            });
            if state.failed.is_some() {
                return Vec::new();
            }
        }
        last
    }
}
