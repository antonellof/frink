//! `qwen4exp` (Qwen4-35B-A3B): `src/models/qwen4exp.cpp` at the pin
//! (`447c7e64`), as a text model on its own engine, on the host CPU or
//! whole on Metal ([`metal`]).
//!
//! The layers are Qwen3.5's (a gated delta net on most, full attention on
//! the rest, routed experts beside a gated shared one), and three things
//! no decoder body here has a form of:
//!
//! - several residual streams in place of every layer norm, reduced to
//!   one vector in front of each sublayer by a gate per stream AND
//!   element, and written back with one weight per stream ([`hc`]);
//! - on the full-attention layers, an indexer that keeps the best blocks
//!   of `attention.compress_ratios` positions, scored by one pooled key a
//!   block ([`index`], QSA);
//! - on one layer, what a hashed n-gram table holds for the last tokens
//!   ([`ple`], PLE).
//!
//! One module per part, the layer walk in [`graph`], the keys and tensors
//! in [`load`]. The block past the trunk drafts for it ([`mtp`]), and a
//! sequence is taken back through a checkpoint ([`rewind`]). The delta net
//! is [`crate::gdn`]'s, the experts [`crate::routed_batch`]'s, the table
//! [`crate::row_table`]'s.
//!
//! Plan, evidence and what is refused: `docs/plans/qwen4exp.md`.

mod attend;
mod ffn;
mod graph;
mod hc;
mod images;
mod index;
mod load;
#[cfg(feature = "metal")]
mod metal;
mod mtp;
mod placed;
mod ple;
mod rewind;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::recurrent_state::RecurrentState;
use frink_core::weight_matrix::{HostScope, WeightMatrix};

use crate::decoder::{ExpertBacking, StepFailed};
use crate::engine::{Engine, ExpertMap, Placement};
use crate::gdn::Gdn;
use crate::mmproj::target::ImageTarget;
use crate::models::deepseek4::graph::N_UBATCH;
use crate::speculative::target::Seen;
use graph::{Answer, Input, Rows, Want};
use placed::Placed;

pub use load::load_qwen4exp_engine;
pub use mtp::{Qwen4expDrafter, Qwen4expHead};
pub use rewind::{Qwen4expSequence, STREAMS_TAP};

/// One token's batch.
const LAST: Want = Want {
    logits: Rows::Last,
    streams: false,
};

/// The architecture this engine serves.
pub const QWEN4EXP_ARCH: &str = "qwen4exp";

/// `qwen4exp.*` as `load_arch_hparams` (`:47-233`) and the common loader
/// read it.
#[derive(Debug, Clone)]
pub struct Qwen4expHparams {
    /// The trunk, without the MTP block.
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    /// `hyper_connection.count`: the residual streams.
    pub streams: usize,
    /// `hyper_connection.low_rank`.
    pub low_rank: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope: Rope,
    pub index_heads: usize,
    pub index_head_dim: usize,
    /// `attention.indexer.top_k / compress ratio`: the blocks kept.
    pub index_blocks: usize,
    /// 0 without experts, and then `ffn` is the width of the dense layers.
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// One entry per trunk layer.
    pub layers: Vec<LayerKind>,
}

impl Qwen4expHparams {
    /// Every residual stream of a token together.
    pub fn width(&self) -> usize {
        self.streams * self.n_embd
    }
}

/// A layer's token mixer, as the header states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// The gated delta net.
    Linear,
    /// Attention over every position, or with `block` over the kept
    /// blocks of that many and the unfinished one.
    Full { block: Option<usize> },
}

/// The rotation of the attention's queries and keys and the indexer's:
/// IMROPE ([`crate::mrope`]).
#[derive(Debug, Clone)]
pub struct Rope {
    pub theta: f32,
    pub n_rot: usize,
    /// `[n_rot / 2]`: which of a row's four positions turns each band.
    pub band_stream: Arc<[u8]>,
}

/// A layer's token mixer.
pub enum Mixer {
    Linear(Box<Gdn>),
    Full(Box<attend::Attention>),
}

/// One layer's tensors.
pub struct Qwen4expLayer {
    pub hc_attn: hc::Site,
    pub mixer: Mixer,
    pub hc_ffn: hc::Site,
    pub ffn: ffn::Ffn,
}

pub struct Qwen4expWeights {
    pub tok_embd: WeightMatrix,
    pub layers: Vec<Qwen4expLayer>,
    pub ple: Option<ple::Ple>,
    /// The output's norm.
    pub head: hc::Head,
    /// `None` when the file has no `output.weight`: the embedding.
    pub output: Option<WeightMatrix>,
    /// What an MTP block's input is made with, `None` in a trunk, which
    /// starts from its tokens' embedding.
    pub pair: Option<Pair>,
}

/// `nextn.{enorm,hnorm,eh_proj}`.
pub struct Pair {
    /// `[n_embd]`, over the token's embedding.
    pub enorm: Arc<[f32]>,
    /// `[streams * n_embd]`, one norm over every stream before it.
    pub hnorm: Arc<[f32]>,
    /// `[embedding | one stream]` to that stream.
    pub eh_proj: WeightMatrix,
}

/// The Qwen4 engine.
pub struct Qwen4expEngine {
    pub hp: Qwen4expHparams,
    pub weights: Qwen4expWeights,
    /// The K, V and indexer-key element width (`--ctk`, f16 by default
    /// as upstream). The recurrent states are f32 whatever it is.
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
    Full(attend::LayerCache),
}

/// One sequence's history. With `device` set the layers' is there, and
/// `layers` is empty.
pub struct Qwen4expState {
    placed: Placed,
    layers: Vec<LayerState>,
    ple: Option<ple::PleState>,
    #[cfg(feature = "metal")]
    device: Option<frink_metal::qwen4exp::Qwen4expDevice>,
    /// Set by the batch the device did not finish, and by a device with no
    /// room for the sequence. No batch runs after it, here or on the host.
    failed: Option<StepFailed>,
}

impl Qwen4expState {
    /// Whether the sequence runs on the device.
    pub fn on_device(&self) -> bool {
        #[cfg(feature = "metal")]
        return self.device.is_some();
        #[cfg(not(feature = "metal"))]
        false
    }
}

impl Qwen4expEngine {
    /// The attention graph of a ubatch of `n_tokens`.
    pub(crate) fn attn_graph(&self, n_tokens: usize) -> AttnGraph {
        self.flash_attn.graph(false, self.kv_dtype.into(), n_tokens)
    }

    /// The rows a block of the indexer holds, one number for the file.
    fn index_block(&self) -> Option<usize> {
        self.hp.layers.iter().find_map(|l| match l {
            LayerKind::Full { block } => *block,
            LayerKind::Linear => None,
        })
    }

    fn routed(&self) -> impl Iterator<Item = &crate::decoder::MoeWeights> {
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

    /// Rows of the n-gram table read from disk so far, `None` when the
    /// file has none.
    pub fn table_rows_read(&self) -> Option<u64> {
        self.weights.ple.as_ref().map(|p| p.table.rows_read())
    }

    /// Where a sequence started now would run.
    fn placement(&self) -> Placement {
        #[cfg(feature = "metal")]
        if frink_core::weight_matrix::metal_dense_enabled() {
            return match self.device_refusal() {
                None => Placement::whole(),
                Some(why) => Placement::host(why),
            };
        }
        Placement::host_only()
    }

    /// Refuses, by what is missing, an offload that was asked for and
    /// that a sequence would not get. Ask after `kv_dtype` is set.
    pub fn require_device(&self) -> Result<(), String> {
        #[cfg(feature = "metal")]
        let refusal = match frink_core::weight_matrix::metal_dense_enabled() {
            true => self.device_refusal(),
            false => Some("Metal is off in this process (FRINK_METAL=0, or no device)"),
        };
        #[cfg(not(feature = "metal"))]
        let refusal = Some("this build has no Metal");
        refusal.map_or(Ok(()), |why| {
            Err(format!(
                "-ngl: Qwen4 runs whole on Metal or on the CPU, and this run cannot be on Metal: \
                 {why}. Pass -ngl 0"
            ))
        })
    }

    /// Counts a batch towards `fail_batch`, and whether this is the one.
    fn batch_fails(&self) -> bool {
        self.fail_batch.load(Relaxed) > 0 && self.fail_batch.fetch_sub(1, Relaxed) == 1
    }

    /// One ubatch, on the worker pool.
    fn batch(
        &self,
        input: Input<'_>,
        start_pos: usize,
        state: &mut Qwen4expState,
        want: Want,
    ) -> Answer {
        let _host = HostScope::new();
        frink_core::par::decode_step(self.widest_layer_macs(), || {
            graph::forward(self, input, start_pos, state, want)
        })
    }

    /// `tokens` in llama.cpp's ubatches, and the last one's logits. `seen`
    /// is given the streams after every token, an ubatch at a time.
    fn prompt(
        &self,
        tokens: &[usize],
        start_pos: usize,
        state: &mut Qwen4expState,
        mut seen: Option<Seen<'_>>,
    ) -> Vec<f32> {
        let n_chunks = tokens.len().div_ceil(N_UBATCH);
        let mut last = Vec::new();
        for (i, chunk) in tokens.chunks(N_UBATCH).enumerate() {
            let pos = start_pos + i * N_UBATCH;
            let want = Want {
                logits: match i + 1 == n_chunks {
                    true => Rows::Last,
                    false => Rows::None,
                },
                streams: seen.is_some(),
            };
            let answer = self.batch(Input::Tokens(chunk), pos, state, want);
            if state.failed.is_some() {
                return Vec::new();
            }
            if let Some(seen) = &mut seen {
                seen(pos, chunk, &self.stream_rows(&answer));
            }
            last = answer.logits;
        }
        last
    }

    /// The streams of each row of `answer`, together.
    fn stream_rows(&self, answer: &Answer) -> Vec<Vec<f32>> {
        let rows = answer.streams.chunks_exact(self.hp.width());
        rows.map(<[f32]>::to_vec).collect()
    }

    fn output(&self) -> &WeightMatrix {
        self.weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.tok_embd)
    }

    /// Resolves every kernel the engine takes on the host, before the
    /// registry is sealed. Call under a [`HostScope`].
    fn probe_kernels(&self) {
        if !reg::enabled() {
            return;
        }
        let w = &self.weights;
        w.tok_embd.probe_kernels("token_embd");
        self.output().probe_kernels("output");
        let mut matrices = w.head.weights().matrices();
        for l in &w.layers {
            matrices.extend(l.hc_attn.matrices());
            matrices.extend(l.mixer.matrices());
            matrices.extend(l.hc_ffn.matrices());
            matrices.extend(l.ffn.matrices());
        }
        matrices.extend(w.ple.iter().flat_map(|p| p.matrices()));
        matrices.extend(w.pair.iter().map(|p| (&p.eh_proj, "nextn.eh_proj")));
        for (m, role) in matrices {
            m.probe_kernels(role);
        }
    }
}

impl Mixer {
    fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        match self {
            Mixer::Full(a) => a.matrices(),
            Mixer::Linear(g) => vec![
                (&g.qkv, "attn_qkv"),
                (&g.z_proj, "attn_gate"),
                (&g.beta_alpha.beta, "ssm_beta"),
                (&g.beta_alpha.alpha, "ssm_alpha"),
                (&g.out_proj, "ssm_out"),
            ],
        }
    }
}

impl Engine for Qwen4expEngine {
    type State = Qwen4expState;

    fn new_state(&self) -> Qwen4expState {
        #[cfg(feature = "metal")]
        let (device, failed) = match metal::new_device(self) {
            Ok(device) => (device, None),
            Err(why) => (None, Some(StepFailed(why))),
        };
        #[cfg(not(feature = "metal"))]
        let failed = None;
        let mut state = Qwen4expState {
            placed: Placed::default(),
            layers: Vec::new(),
            ple: self.weights.ple.as_ref().map(|p| p.zero_state()),
            #[cfg(feature = "metal")]
            device,
            failed,
        };
        if !state.on_device() {
            let layers = self.weights.layers.iter().map(|l| match &l.mixer {
                Mixer::Linear(g) => LayerState::Linear(g.zero_state()),
                Mixer::Full(_) => LayerState::Full(attend::LayerCache::new(self.kv_dtype)),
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
        ExpertMap::of(blocks, self.placement())
    }

    fn image_target<'a>(
        &'a self,
        state: &'a mut Qwen4expState,
    ) -> Option<Box<dyn ImageTarget + 'a>> {
        Some(Box::new(images::Images {
            engine: self,
            state,
        }))
    }

    fn failure<'s>(&self, state: &'s Qwen4expState) -> Option<&'s StepFailed> {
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
        state: &mut Qwen4expState,
    ) -> Vec<f32> {
        let _host = HostScope::new();
        graph::forward(self, Input::Tokens(&[token_id]), pos, state, LAST).logits
    }

    /// The prompt in llama.cpp's ubatches.
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut Qwen4expState) -> Vec<f32> {
        self.prompt(tokens, start_pos, state, None)
    }
}
