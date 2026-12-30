//! `deepseek4` (DeepSeek-V4): `src/models/deepseek4.cpp` and
//! `src/llama-kv-cache-dsv4.cpp` at the pin (`752103e9`), on its own
//! engine, on the host CPU.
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
//! oracle's `frink parity` rows for the `deepseek4*` fixtures. No real
//! checkpoint has been run.

mod attend;
mod cache;
pub(super) mod compress;
pub(super) mod graph;
pub(super) mod hc;
pub(super) mod load;
pub(super) mod moe;
pub(super) mod select;

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{HostScope, WeightMatrix};

use crate::decoder::ExpertBacking;
use crate::engine::{Engine, ExpertMap, Placement};
use crate::models::deepseek41::engram::Engram;
pub use crate::models::deepseek41::DEEPSEEK41_ARCH;
use frink_moe::WeightNorm;

pub use load::load_deepseek4_engine;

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
    pub attn_norm: Vec<f32>,
    pub attn: attend::Attention,
    pub hc_ffn: hc::HcSite,
    pub ffn_norm: Vec<f32>,
    pub moe: moe::Moe,
}

pub struct Deepseek4Weights {
    pub tok_embd: WeightMatrix,
    pub layers: Vec<Deepseek4Layer>,
    /// `None` where the gates are lagged.
    pub hc_head: Option<hc::HcHead>,
    pub engram: Option<Engram>,
    pub output_norm: Vec<f32>,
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
}

/// One sequence's history.
pub struct Deepseek4State {
    n_past: usize,
    layers: Vec<cache::LayerCache>,
    /// The last tokens an Engram hash of the next one reads.
    recent: Vec<usize>,
}

impl Deepseek4Engine {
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

    /// Resolves every kernel the engine will take, before the registry is
    /// sealed. Call under a [`HostScope`]: the engine runs nowhere else.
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
        Deepseek4State {
            n_past: 0,
            layers: self
                .weights
                .layers
                .iter()
                .map(|l| cache::LayerCache::new(&l.attn, self.kv_dtype))
                .collect(),
            recent: Vec::new(),
        }
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    fn expert_map(&self) -> ExpertMap {
        let blocks = self.weights.layers.iter().map(|l| Some(&l.moe.routed));
        ExpertMap::of(blocks, Placement::host_only())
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
                pos = next;
            }
        }
        last
    }
}
