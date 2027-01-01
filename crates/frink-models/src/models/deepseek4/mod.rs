//! `deepseek4` (DeepSeek-V4): `src/models/deepseek4.cpp` and
//! `src/llama-kv-cache-dsv4.cpp` at the pin (`752103e9`), on its own
//! engine, on the host CPU or whole on Metal ([`metal`]).
//!
//! Nothing here is a generic-decoder row: the residual is four streams
//! ([`hc`]), the attention reads a raw window and compressed blocks of
//! the history ([`attend`], [`compress`]), and the first layers take
//! their experts from a token table ([`moe`]). One module per part, the
//! layer walk in [`graph`], the keys and tensors in [`load`].
//!
//! `deepseek41` derives from this graph upstream and runs on this engine
//! too. What it changes is data: the fields of [`Deepseek4Hparams`] that
//! say so, read in [`super::deepseek41`], and its Engram layers.
//!
//! Plan and census: `docs/plans/deepseek4.md`. Evidence:
//! `tests/deepseek4_graphs.rs` (libllama goldens at the pin) and the
//! oracle's `frink parity` rows for the `deepseek4*` fixtures. A real
//! file has run for one short prompt, on the CPU.

mod attend;
mod cache;
pub(crate) mod compress;
pub(crate) mod graph;
pub(crate) mod hc;
mod history;
pub(crate) mod load;
#[cfg(feature = "metal")]
pub(crate) mod metal;
pub(crate) mod moe;
pub(super) mod select;
#[cfg(feature = "metal")]
mod streamed;

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{HostScope, WeightMatrix};

use crate::decoder::{ExpertBacking, StepFailed};
use crate::engine::{Engine, ExpertMap, Placement};
use crate::engram::{Engram, History};
pub use crate::models::deepseek41::DEEPSEEK41_ARCH;
use frink_moe::WeightNorm;

pub(crate) use history::history_bytes;
pub use load::load_deepseek4_engine;
#[cfg(feature = "metal")]
pub use streamed::DeviceCounts;

/// The architecture this engine is named for; it serves
/// [`DEEPSEEK41_ARCH`] too.
pub const DEEPSEEK4_ARCH: &str = "deepseek4";

/// Whether [`Deepseek4Engine`] runs `arch`.
pub fn is_deepseek4_arch(arch: &str) -> bool {
    [DEEPSEEK4_ARCH, DEEPSEEK41_ARCH].contains(&arch)
}

/// `deepseek4.*` (or `deepseek41.*`) as `load_arch_hparams` (`:11-72`) and the common loader
/// read it.
#[derive(Debug, Clone)]
pub struct Deepseek4Hparams {
    /// [`DEEPSEEK4_ARCH`] or [`DEEPSEEK41_ARCH`].
    pub arch: &'static str,
    /// The trunk, without MTP blocks.
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_lora_q: usize,
    pub n_swa: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub rms_eps: f32,
    pub index_heads: usize,
    pub index_head_dim: usize,
    pub index_top_k: usize,
    /// The Hadamard block the indexer's Q and K are rotated by;
    /// `deepseek41` rotates neither.
    pub index_rotation: Option<usize>,
    /// Whether each head of Q is RMS-normed (not in `deepseek41`).
    pub query_heads_normed: bool,
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// Layer 0's `expert_feed_forward_length`, which upstream shapes
    /// every layer with.
    pub n_ff_exp: usize,
    pub n_expert_shared: usize,
    pub weight_norm: WeightNorm,
    pub expert_weights_scale: f32,
    pub n_hash_layers: usize,
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,
    /// `None` for an uncompressed layer.
    pub history: Vec<Option<select::History>>,
    pub candidates: Option<select::Candidates>,
    /// The first layer that runs only the tokens the batch's last
    /// position can see.
    pub tail_start: Option<usize>,
    /// Whether a sublayer's input is reduced with the previous sublayer's
    /// gates, and the output with the last one's.
    pub lagged_gates: bool,
    /// The rotation of a layer with no compressor: `rope.freq_base`,
    /// never scaled.
    pub rope_raw: attend::Rope,
    /// The rotation of a compressed layer's raw and compressed rows and
    /// its indexer: `compress_rope_freq_base` with the file's YaRN.
    pub rope_compressed: attend::Rope,
    pub hc: hc::HcParams,
}

/// One layer's tensors.
pub struct Deepseek4Layer {
    pub hc_attn: hc::HcSite,
    pub attn_norm: Arc<[f32]>,
    pub attn: attend::Attention,
    pub hc_ffn: hc::HcSite,
    pub ffn_norm: Arc<[f32]>,
    pub moe: moe::Moe,
}

pub struct Deepseek4Weights {
    pub tok_embd: WeightMatrix,
    pub layers: Vec<Deepseek4Layer>,
    /// `None` where the gates are lagged.
    pub hc_head: Option<hc::HcHead>,
    pub engram: Option<Engram>,
    pub output_norm: Arc<[f32]>,
    pub output: WeightMatrix,
}

/// The DeepSeek-V4 engine, for `deepseek4` and `deepseek41`.
pub struct Deepseek4Engine {
    pub hp: Deepseek4Hparams,
    pub weights: Deepseek4Weights,
    /// The K element width (`--ctk`, f16 by default as upstream). The
    /// compressor states are f32 whatever it is.
    pub kv_dtype: KvDtype,
    /// `-fa`, `auto` by default (`frink_core::attention::FlashAttn`).
    pub flash_attn: FlashAttn,
    /// What one `llama_decode` is given of a prompt (`-b`). `deepseek41`'s
    /// answer depends on it: see [`Deepseek4Hparams::tail_start`].
    pub n_batch: usize,
    /// What the device run reads beside the weights, or why it cannot
    /// take this file; built on first use.
    #[cfg(feature = "metal")]
    pub(crate) device_plan: std::sync::OnceLock<Result<metal::DevicePlan, &'static str>>,
    /// For tests: the batch, counted from 1 over every sequence, that is
    /// reported as failed by the device. 0 is none.
    #[doc(hidden)]
    pub fail_batch: AtomicUsize,
}

/// One sequence's history. With `device` set the layers' is there, and
/// `layers` is empty.
pub struct Deepseek4State {
    n_past: usize,
    layers: Vec<cache::LayerCache>,
    /// What Engram's hash of the next token reads.
    recent: History,
    #[cfg(feature = "metal")]
    device: Option<frink_metal::deepseek4::Deepseek4Device>,
    /// Layers the next batch runs ahead of its routers ([`streamed`]).
    #[cfg(feature = "metal")]
    ahead: usize,
    /// Set by the batch the device did not finish, and by a device with no
    /// room for the sequence. No batch runs after it, here or on the host.
    failed: Option<StepFailed>,
}

impl Deepseek4State {
    /// The bytes of the sequence's stores on the device.
    #[cfg(feature = "metal")]
    pub fn device_bytes(&self) -> Option<usize> {
        self.device.as_ref().map(|d| d.bytes())
    }

    /// For tests: room on the device for `n` more tokens, so that the stores
    /// do not grow on the way.
    #[cfg(feature = "metal")]
    #[doc(hidden)]
    pub fn reserve_on_device(&mut self, n: usize) {
        let device = self.device.as_mut().expect("a sequence on the device");
        device.reserve(n).expect("room on the device");
    }

    /// Whether the sequence runs on the device.
    pub fn on_device(&self) -> bool {
        #[cfg(feature = "metal")]
        return self.device.is_some();
        #[cfg(not(feature = "metal"))]
        false
    }
}

impl Deepseek4Engine {
    /// Refuses, by what is missing, an offload that was asked for and
    /// that a sequence would not get. Ask after `kv_dtype` is set.
    pub fn require_device(&self) -> Result<(), String> {
        crate::offload::whole_on_metal("DeepSeek-V4", || self.refused())
    }

    /// Why a sequence would not run on the device this build has.
    fn refused(&self) -> Option<&'static str> {
        #[cfg(feature = "metal")]
        return self.device_refusal();
        #[cfg(not(feature = "metal"))]
        None
    }

    /// Where a sequence started now would run. Ask after `kv_dtype` is set.
    pub fn placement(&self) -> Placement {
        let mut placement = Placement::whole_or_host(|| self.refused());
        if placement.device.is_accelerator() && self.expert_store().is_some() {
            placement.on_cpu = Some(
                "the CPU computes the experts that are not in the cache, in batches of up to 8 \
                 tokens"
                    .to_string(),
            );
        }
        placement
    }

    /// Counts a batch towards `fail_batch`, and whether this is the one.
    fn batch_fails(&self) -> bool {
        self.fail_batch.load(Relaxed) > 0 && self.fail_batch.fetch_sub(1, Relaxed) == 1
    }

    /// The attention graph of a ubatch of `n_tokens`.
    pub(crate) fn attn_graph(&self, n_tokens: usize) -> AttnGraph {
        self.flash_attn.graph(false, self.kv_dtype.into(), n_tokens)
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

    /// Rows of the Engram table read from disk so far, for a file that has
    /// one.
    pub fn engram_rows_read(&self) -> Option<u64> {
        self.weights.engram.as_ref().map(|e| e.table.rows_read())
    }

    /// Resolves every kernel the engine takes on the host, before the
    /// registry is sealed. Call under a [`HostScope`].
    fn probe_kernels(&self) {
        if !reg::enabled() {
            return;
        }
        let w = &self.weights;
        w.tok_embd.probe_kernels("token_embd");
        w.output.probe_kernels("output");
        for s in w.engram.iter().flat_map(|e| &e.sites) {
            s.kv.probe_kernels("engram_kv");
        }
        for l in &w.layers {
            let a = &l.attn;
            for (m, role) in [
                (&a.q_a, "attn_q_a"),
                (&a.q_b, "attn_q_b"),
                (&a.kv, "attn_kv"),
                (&a.o_b, "attn_output_b"),
                (&l.moe.routed.router, "ffn_gate_inp"),
            ]
            .into_iter()
            .chain(a.o_a.iter().map(|m| (m, "attn_output_a")))
            {
                m.probe_kernels(role);
            }
            for e in &l.moe.routed.shared_experts {
                for m in [&e.gate, &e.up, &e.down] {
                    m.probe_kernels("ffn_shexp");
                }
            }
        }
    }
}

impl Engine for Deepseek4Engine {
    type State = Deepseek4State;

    fn new_state(&self) -> Deepseek4State {
        #[cfg(feature = "metal")]
        let (device, failed) = match metal::new_device(self) {
            Ok(device) => (device, None),
            Err(why) => (None, Some(StepFailed::Device(why))),
        };
        #[cfg(not(feature = "metal"))]
        let failed = None;
        let mut state = Deepseek4State {
            n_past: 0,
            layers: Vec::new(),
            recent: History::default(),
            #[cfg(feature = "metal")]
            device,
            #[cfg(feature = "metal")]
            ahead: 1,
            failed,
        };
        if !state.on_device() {
            let layers = self.weights.layers.iter();
            state.layers = layers
                .map(|l| cache::LayerCache::new(&l.attn, self.kv_dtype))
                .collect();
        }
        state
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    fn expert_map(&self) -> ExpertMap {
        let blocks = self.weights.layers.iter().map(|l| Some(&l.moe.routed));
        ExpertMap::of(blocks, self.placement())
    }

    fn failure<'s>(&self, state: &'s Deepseek4State) -> Option<&'s StepFailed> {
        state.failed.as_ref()
    }

    fn widest_layer_macs(&self) -> Option<usize> {
        self.weights
            .layers
            .iter()
            .flat_map(|l| [&l.attn.q_b, &l.attn.o_b])
            .map(|m| m.rows() * m.cols())
            .max()
    }

    fn forward_token_on_worker(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Deepseek4State,
    ) -> Vec<f32> {
        let _host = HostScope::new();
        graph::forward(self, &[token_id], pos, pos + 1, state, true)
    }

    /// The prompt in llama.cpp's batches and ubatches, the last token's
    /// logits the only ones asked for.
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut Deepseek4State) -> Vec<f32> {
        let _host = HostScope::new();
        let end = start_pos + tokens.len();
        let mut pos = start_pos;
        let mut last = Vec::new();
        for batch in tokens.chunks(self.n_batch.max(1)) {
            let batch_end = pos + batch.len();
            for chunk in batch.chunks(graph::N_UBATCH) {
                let next = pos + chunk.len();
                last = frink_core::par::decode_step(self.widest_layer_macs(), || {
                    graph::forward(self, chunk, pos, batch_end, state, next == end)
                });
                if state.failed.is_some() {
                    return Vec::new();
                }
                pos = next;
            }
        }
        last
    }
}
