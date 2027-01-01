//! `metis16`: `src/models/metis16.cpp` at the pin (`447c7e64`), on its own
//! engine, on the host CPU or whole on Metal ([`metal`]).
//!
//! The stored layers, each an attention or a Mamba-2 one and then experts in a
//! latent width, run `metis.pass_count` times over. What holds them together:
//!
//! - residual streams mixed by constants that differ from pass to pass
//!   ([`learned_streams`]);
//! - a memory of the token's own way through the layers, which every layer
//!   reads before it runs ([`memory`]);
//! - a router that sees, beside its input, a few features of the streams, of
//!   what was read and of the experts chosen so far ([`moe`]).
//!
//! The memory, its features and the continuation start over with every token.
//! What a sequence carries is, for every layer of every pass, its K and V rows
//! or Mamba-2's two states. A recurrent state is never cut back to an earlier
//! position, and nothing but [`graph::forward`] writes one. Where a sequence
//! runs, on the host or on the device, is settled when it starts.

mod graph;
mod load;
mod memory;
#[cfg(feature = "metal")]
mod metal;
mod mixer;
mod moe;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{HostScope, WeightMatrix};

use crate::decoder::{ExpertBacking, StepFailed};
use crate::engine::{Engine, ExpertMap, Placement};
use crate::learned_streams;
use crate::models::deepseek4::graph::N_UBATCH;

pub use load::load_metis16_engine;

/// The architecture this engine serves.
pub const METIS16_ARCH: &str = "metis16";

/// `metis16.*` as `load_arch_hparams` (`:5-54`) and the common loader read it.
#[derive(Debug, Clone, PartialEq)]
pub struct Metis16Hparams {
    /// The layers the file stores, each run once a pass.
    pub layers: Vec<LayerKind>,
    pub n_pass: usize,
    pub n_stream: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    /// Of Mamba-2's group norm.
    pub ssm_eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_shexp: usize,
    pub n_latent: usize,
    /// Width of a memory entry's key and value.
    pub n_mem: usize,
    /// Routing features, and the width of an expert's identity vector.
    pub n_route: usize,
    pub lora_rank: usize,
    /// What the continuation's logit is held within, on either side.
    pub cont_limit: f32,
}

/// One stored layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerKind {
    /// K/V heads; 0 for a Mamba-2 layer (`:42`).
    pub n_kv: usize,
    pub n_ff_exp: usize,
}

/// One stored layer's tensors.
pub struct Metis16Layer {
    pub mixer: mixer::Mixer,
    /// Around the mixer, one a pass.
    pub mixer_sites: Vec<learned_streams::Site>,
    pub moe: moe::FeatureMoe,
    /// Around the experts, one a pass.
    pub ffn_sites: Vec<learned_streams::Site>,
}

pub struct Metis16Weights {
    pub tok_embd: WeightMatrix,
    /// `stream_embd`, `[n_stream][n_embd]`: what sets the streams apart.
    pub stream_embd: Arc<[f32]>,
    pub layers: Vec<Metis16Layer>,
    pub memory: memory::DepthMemory,
    pub continuation: memory::Continuation,
    pub output_norm: Arc<[f32]>,
    /// `output.weight`, or `None` where the embedding is the head.
    pub output: Option<WeightMatrix>,
}

/// The `metis16` engine.
pub struct Metis16Engine {
    pub hp: Metis16Hparams,
    pub weights: Metis16Weights,
    /// K's and V's element width (`--ctk`, f16 by default as upstream).
    /// Mamba-2's states are f32 whatever it is.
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

/// One sequence's history: a cache for every layer of every pass. With
/// `device` set it is there, and `layers` is empty.
pub struct Metis16State {
    n_past: usize,
    layers: Vec<mixer::LayerCache>,
    #[cfg(feature = "metal")]
    device: Option<frink_metal::metis16::Metis16Device>,
    /// Set by the batch the device did not finish, and by a device with no
    /// room for the sequence. No batch runs after it, here or on the host.
    failed: Option<StepFailed>,
}

impl Metis16State {
    /// Whether the sequence runs on the device.
    pub fn on_device(&self) -> bool {
        #[cfg(feature = "metal")]
        return self.device.is_some();
        #[cfg(not(feature = "metal"))]
        false
    }
}

impl Metis16Engine {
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

    /// The bytes of every routed expert, each counted once.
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
        crate::offload::whole_on_metal("Metis 1.6", || self.refused())
    }

    /// Counts a batch towards `fail_batch`, and whether this is the one.
    fn batch_fails(&self) -> bool {
        self.fail_batch.load(Relaxed) > 0 && self.fail_batch.fetch_sub(1, Relaxed) == 1
    }

    /// Resolves every kernel the engine takes on the host, before the registry is
    /// sealed. Call under a [`HostScope`].
    fn probe_kernels(&self) {
        if !reg::enabled() {
            return;
        }
        let w = &self.weights;
        let ends = [(&w.tok_embd, "token_embd"), (self.output(), "output")];
        let inner = w
            .layers
            .iter()
            .flat_map(|l| l.mixer.matrices().into_iter().chain(l.moe.matrices()));
        let once = w
            .memory
            .matrices()
            .into_iter()
            .chain(w.continuation.matrices());
        for (m, role) in ends.into_iter().chain(inner).chain(once) {
            m.probe_kernels(role);
        }
    }
}

impl Engine for Metis16Engine {
    type State = Metis16State;

    fn new_state(&self) -> Metis16State {
        #[cfg(feature = "metal")]
        let (device, failed) = match metal::new_device(self) {
            Ok(device) => (device, None),
            Err(why) => (None, Some(StepFailed::Device(why))),
        };
        #[cfg(not(feature = "metal"))]
        let failed = None;
        let mut state = Metis16State {
            n_past: 0,
            layers: Vec::new(),
            #[cfg(feature = "metal")]
            device,
            failed,
        };
        if !state.on_device() {
            let passes = (0..self.hp.n_pass).flat_map(|_| &self.weights.layers);
            state.layers = passes.map(|l| l.mixer.new_cache(self.kv_dtype)).collect();
        }
        state
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    /// The stored layers: a token counts in each once a pass.
    fn expert_map(&self) -> ExpertMap {
        let blocks = self.weights.layers.iter().map(|l| Some(&l.moe.routed));
        ExpertMap::of(blocks, Placement::whole_or_host(|| self.refused()))
    }

    fn failure<'s>(&self, state: &'s Metis16State) -> Option<&'s StepFailed> {
        state.failed.as_ref()
    }

    fn widest_layer_macs(&self) -> Option<usize> {
        let layers = self.weights.layers.iter();
        layers
            .flat_map(|l| l.mixer.matrices())
            .map(|(m, _)| m.rows() * m.cols())
            .max()
    }

    fn forward_token_on_worker(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Metis16State,
    ) -> Vec<f32> {
        let _host = HostScope::new();
        graph::forward(self, &[token_id], pos, state, true)
    }

    /// The prompt in llama.cpp's ubatches.
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut Metis16State) -> Vec<f32> {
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
