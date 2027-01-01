//! `inkling2`: `src/models/inkling2.cpp` at the pinned commit
//! (`ee467158`), on its own engine.
//!
//! Nothing here is a generic-decoder row: the residual is attention
//! over DEPTH, the attention is relative with no RoPE, and every
//! sublayer output goes through a short convolution. One file per
//! upstream file (ADR 0003): this module is `inkling2.cpp` (hparams,
//! tensors, the layer body in [`graph`]); `inkling2_loop.cpp` is
//! [`super::inkling2_loop`], which reuses the layer body with its
//! controllers switched on.
//!
//! - **Hparams** (`:4-82`): `attention.qk_clip`, `attn_res.block_size`,
//!   `shortconv.l_cache` (2..=64), `attention.relative_{length,extent,
//!   clip}`, `attention.log_scale_{floor,alpha}`, `vocab_size` and
//!   `vocab_size_unpadded`, a per-layer `expert_feed_forward_length`,
//!   `activation.situ_{beta,linear_beta}`, optional
//!   `expert_weights_scale` and `final_logit_softcapping`, and the
//!   window with its per-layer pattern, all REQUIRED where upstream
//!   requires them and validated as `:38-77` validates them. RoPE is
//!   off for every layer (`:60`), so `rope.*` is dead here as upstream.
//! - **Tensors** (`:84-158`): the embedding and head padded to
//!   `vocab_size`, `token_embd_norm`, `output_res_query`; per layer the
//!   Q/K/V/O and gate projections, `attn_q_clip`, `attn_sink_proj`, the
//!   relative query `attn_rel`, its table `attn_rel_bias` (extent is the
//!   window on sliding layers) and `attn_rel_clip`, four conv kernels,
//!   `attn_norm` on sliding layers or three input norms and two dynamic
//!   tap projections on full ones, `attn_res_query` from layer 1 (one
//!   query sliding, three full), `ffn_res_query`, and the routed experts
//!   with a merged `ffn_gate_up_exps`.
//! - **The layer** ([`graph`], `:298-438`) and the output (`:440-468`):
//!   final softcap, then the padded vocabulary dropped.
//!
//! Evidence: `tests/inkling2_graphs.rs` (libllama goldens at the pin)
//! and the oracle's `frink parity` rows for the `inkling2*` fixtures.

mod attend;
pub(crate) mod graph;
mod load;
#[cfg(feature = "metal")]
mod metal;
mod walk;

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::WeightMatrix;

use super::inkling2_loop::LoopCore;
use crate::decoder::StepFailed;
use crate::engine::{Engine, ExpertMap, Placement, RoutedLayer};

pub use load::load_inkling2_engine;

/// The architectures this engine serves.
pub const INKLING2_ARCHES: &[&str] = &["inkling2", "inkling2_loop"];

/// `{arch}.*` as `llama_model_inkling2::load_arch_hparams` reads it,
/// per PHYSICAL layer.
#[derive(Debug, Clone)]
pub struct Inkling2Hparams {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: Vec<usize>,
    pub n_head_kv: Vec<usize>,
    /// `attention.key_length` (full layers) and `key_length_swa`.
    pub head_dim_full: usize,
    pub head_dim_swa: usize,
    pub n_expert: usize,
    pub n_expert_used: Vec<usize>,
    pub n_ff_exp: Vec<usize>,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub attn_res_block: usize,
    pub n_conv: usize,
    pub n_rel: usize,
    pub rel_extent: usize,
    pub rel_clip: f32,
    pub log_scale_floor: u32,
    pub log_scale_alpha: f32,
    pub n_vocab_padded: usize,
    /// The tokenizer's size, and the logits' (`:87-89,463-464`).
    pub n_vocab: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    /// 0 when absent; `build_moe_ffn` skips 0 and 1.
    pub expert_weights_scale: f32,
    /// 0 when absent (`:28-29`).
    pub final_softcap: f32,
    pub n_swa: usize,
    pub is_swa: Vec<bool>,
}

impl Inkling2Hparams {
    pub fn head_dim(&self, il: usize) -> usize {
        if self.is_swa[il] {
            self.head_dim_swa
        } else {
            self.head_dim_full
        }
    }

    /// The relative-bias table's extent on layer `il`: the window on a
    /// sliding layer, `relative_extent` on a full one (`:111`).
    pub fn extent(&self, il: usize) -> usize {
        if self.is_swa[il] {
            self.n_swa
        } else {
            self.rel_extent
        }
    }
}

/// The norms and dynamic taps that differ between the two layer kinds
/// (`:134-143`).
pub enum AttnInputs {
    /// One `attn_norm` for Q, K and V.
    Sliding { attn_norm: Vec<f32> },
    /// One input norm each, and input-dependent taps for the K and V
    /// convolutions.
    Full {
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        v_norm: Vec<f32>,
        k_conv_proj: Box<WeightMatrix>,
        v_conv_proj: Box<WeightMatrix>,
    },
}

/// One physical layer's tensors.
pub struct Inkling2Layer {
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub w_gate: WeightMatrix,
    /// `[n_head, head_dim]`.
    pub q_clip: Vec<f32>,
    pub sink_proj: WeightMatrix,
    pub rel: WeightMatrix,
    /// `attn_rel_bias`, `[extent, n_rel]` row-major: bucket `b`'s row.
    pub rel_bias_rows: Vec<f32>,
    /// `[n_head, n_rel]`.
    pub rel_clip: Vec<f32>,
    /// Each `[channels, n_conv]`, tap `n_conv - 1` on the newest input.
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
    pub inputs: AttnInputs,
    /// `[n_queries, n_embd]`: absent on layer 0, one query on a sliding
    /// layer, three on a full one.
    pub attn_res_query: Option<Vec<f32>>,
    pub ffn_res_query: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub gate_inp: WeightMatrix,
    pub exp_probs_b: Option<Vec<f32>>,
    /// Per expert: `[2 n_ff, n_embd]`, gate rows first.
    pub gate_up: Vec<WeightMatrix>,
    pub down: Vec<WeightMatrix>,
    /// What the router chose, while somebody watches. A looped layer
    /// routes once a pass.
    pub routed: std::sync::Arc<crate::routing_counts::RoutingCounts>,
}

pub struct Inkling2Weights {
    pub tok_embd: WeightMatrix,
    pub tok_norm: Vec<f32>,
    pub output: WeightMatrix,
    pub output_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub layers: Vec<Inkling2Layer>,
}

/// The Inkling 2 engine: [`Inkling2Weights`] plus, for `inkling2_loop`,
/// the looped core.
pub struct Inkling2Engine {
    pub hp: Inkling2Hparams,
    pub weights: Inkling2Weights,
    pub core: Option<LoopCore>,
    /// The K/V element width (`--ctk`, f16 by default as upstream).
    pub kv_dtype: KvDtype,
    /// `-fa`, `auto` by default (`frink_core::attention::FlashAttn`).
    pub flash_attn: FlashAttn,
    /// The experts as contiguous planes, or why the device run cannot
    /// take this file; built on first use (`metal::DevicePlan`).
    #[cfg(feature = "metal")]
    pub(crate) device_plan: std::sync::OnceLock<Result<metal::DevicePlan, &'static str>>,
}

/// One cache slot's K or V rows, in the store's width.
pub enum KvRowsVec {
    F32(Vec<f32>),
    F16(Vec<half::f16>),
}

impl KvRowsVec {
    fn new(dtype: KvDtype) -> Self {
        match dtype {
            KvDtype::F32 => Self::F32(Vec::new()),
            KvDtype::F16 => Self::F16(Vec::new()),
            // Every loader refuses it first (`crate::engine_kv_dtype`).
            KvDtype::Q8_0 => panic!("the Inkling 2 engine has no q8_0 K/V store (#535)"),
        }
    }

    /// Appends one row, rounded to the store's width at write.
    fn push(&mut self, row: &[f32]) {
        match self {
            Self::F32(v) => v.extend_from_slice(row),
            Self::F16(v) => v.extend(row.iter().map(|&x| half::f16::from_f32(x))),
        }
    }

    fn rows(&self) -> frink_core::kv_store::KvRows<'_> {
        match self {
            Self::F32(v) => frink_core::kv_store::KvRows::F32(v),
            Self::F16(v) => frink_core::kv_store::KvRows::F16(v),
        }
    }
}

/// One cache slot: its K/V rows and the conv history of its four
/// convolutions (`build_rs`, one recurrent state per slot).
pub struct SlotState {
    pub k: KvRowsVec,
    pub v: KvRowsVec,
    /// K, V, attention output, FFN output: each the last `n_conv - 1`
    /// inputs, oldest first, zero before the sequence starts.
    pub conv: [Vec<f32>; 4],
}

/// Per-request state: one [`SlotState`] per cache slot (a physical layer,
/// or a looped layer's later pass).
pub struct Inkling2State {
    /// The host's slots. Empty of K/V rows while [`Self::on_device`]:
    /// the device holds the request then, and these take it back only
    /// if a token cannot be encoded there.
    pub slots: Vec<SlotState>,
    pub n_past: usize,
    /// Set by the batch the device did not finish. No token runs after it,
    /// here or on the host.
    failed: Option<StepFailed>,
    /// The request on the device (#746): every slot's K/V and conv
    /// state, a batch run in one command buffer.
    #[cfg(feature = "metal")]
    pub(crate) device: Option<frink_metal::inkling::InklingDevice>,
}

impl Inkling2State {
    /// The bytes the request holds on the device: its caches and conv
    /// histories, and the scratch of its last batch.
    #[cfg(feature = "metal")]
    pub fn device_bytes(&self) -> Option<usize> {
        self.device.as_ref().map(|d| d.bytes())
    }

    /// The part of [`Self::device_bytes`] that is a prompt's scores and
    /// transposed values ([`frink_metal::inkling::InklingDevice::attention_bytes`]).
    #[cfg(feature = "metal")]
    pub fn device_attention_bytes(&self) -> Option<usize> {
        self.device.as_ref().map(|d| d.attention_bytes())
    }

    /// Whether this request's tokens run on the device.
    pub fn on_device(&self) -> bool {
        #[cfg(feature = "metal")]
        return self.device.is_some();
        #[cfg(not(feature = "metal"))]
        false
    }
}

impl Inkling2Engine {
    /// The attention graph of a ubatch of `n_tokens`.
    pub(crate) fn attn_graph(&self, n_tokens: usize) -> AttnGraph {
        self.flash_attn.graph(false, self.kv_dtype.into(), n_tokens)
    }

    /// Where a request started now would run.
    fn placement(&self) -> Placement {
        #[cfg(feature = "metal")]
        if frink_core::weight_matrix::metal_dense_enabled() && self.device_refusal().is_none() {
            return Placement::whole();
        }
        Placement::products()
    }

    /// The cache slots: the physical layers, then each later pass of the
    /// core (`inkling2-loop.cpp:24`).
    pub fn n_slots(&self) -> usize {
        self.hp.n_layer + self.core.as_ref().map_or(0, LoopCore::extra_slots)
    }

    /// The physical layer cache slot `il` runs (`inkling2-loop.cpp:3-5`).
    pub fn layer_phys(&self, il: usize) -> usize {
        match &self.core {
            Some(c) if il >= self.hp.n_layer => c.start + (il - self.hp.n_layer) % c.len(),
            _ => il,
        }
    }
}

impl Engine for Inkling2Engine {
    type State = Inkling2State;

    /// The device state when the device run serves this engine, else
    /// the host's.
    fn new_state(&self) -> Inkling2State {
        #[allow(unused_mut)]
        let mut state = self.host_state();
        #[cfg(feature = "metal")]
        {
            state.device = metal::new_device(self);
        }
        state
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    fn expert_map(&self) -> ExpertMap {
        let mut map = ExpertMap::none(self.placement());
        for (block, l) in self.weights.layers.iter().enumerate() {
            map.layers.push(RoutedLayer {
                block,
                used: self.hp.n_expert_used[block],
                counts: std::sync::Arc::clone(&l.routed),
            });
        }
        map
    }

    fn forward_token_on_worker(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut Inkling2State,
    ) -> Vec<f32> {
        graph::forward_ubatch(self, &[token_id], pos, state)
    }

    /// The prompt a ubatch at a time (`graph::N_UBATCH` tokens, as
    /// llama.cpp splits it).
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut Inkling2State) -> Vec<f32> {
        let mut last = Vec::new();
        for (c, chunk) in tokens.chunks(graph::N_UBATCH).enumerate() {
            last = graph::forward_ubatch(self, chunk, start_pos + c * graph::N_UBATCH, state);
        }
        last
    }

    fn failure<'s>(&self, state: &'s Inkling2State) -> Option<&'s StepFailed> {
        state.failed.as_ref()
    }
}

impl Inkling2Engine {
    /// A request on the host body, whatever the backend.
    pub fn host_state(&self) -> Inkling2State {
        let slots = (0..self.n_slots())
            .map(|il| {
                let p = self.layer_phys(il);
                let kv = self.hp.n_head_kv[p] * self.hp.head_dim(p);
                let hist = self.hp.n_conv - 1;
                SlotState {
                    k: KvRowsVec::new(self.kv_dtype),
                    v: KvRowsVec::new(self.kv_dtype),
                    conv: [
                        vec![0.0; hist * kv],
                        vec![0.0; hist * kv],
                        vec![0.0; hist * self.hp.n_embd],
                        vec![0.0; hist * self.hp.n_embd],
                    ],
                }
            })
            .collect();
        Inkling2State {
            slots,
            n_past: 0,
            failed: None,
            #[cfg(feature = "metal")]
            device: None,
        }
    }
}
