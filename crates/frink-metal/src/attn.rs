//! Device K/V caches default to **f16** (llama.cpp `-ctk f16 -ctv f16`).
//! Quantized stores: `FRINK_CTK=q8_0|fp8|q4` (an unknown value falls
//! back to f16). Quant caches dequant to a process-wide f16 scratch before
//! FA/GQA. Q/activations stay f32. Append converts on GPU.
//!
//! **Decode (B=1):** Q/K/V/O matvecs fused with RoPE→KV→GQA in one command
//! buffer ([`launch_decode_attn_block`]); dense layers can continue through
//! residual → FFN in the same CB ([`launch_decode_dense_layer`] /
//! [`launch_decode_dense_stack`]).
//!
//! **Prefill (T≥1):** dense layers with more than one row can run
//! [`launch_prefill_dense_layer`] (one layer) or [`launch_prefill_dense_stack`]
//! (consecutive layers, one CB, one host readback) — RMSNorm → Q/K/V
//! `mul_mm_sg` → RoPE/KV/GQA → O → FFN (gate∥up→act→down) with activations
//! resident on GPU scratch (decode-stack barriers). Otherwise host (or
//! batched) Q/K/V feed [`launch_prefill_attn_block`] — multi-pos RoPE,
//! batch KV append into [`MetalKvBuffers`], causal GQA — so decode can
//! skip [`MetalKvBuffers::upload_from_host`] when seq_lens already match.
//!
//! Prefill GEMM timing: `FRINK_METAL_MM_TIMING=1` (see
//! [`crate::gpu::launch_dense_ffn_swiglu_batch`] / mul_mm_sg launches, and
//! [`launch_prefill_dense_layer`] / [`launch_prefill_dense_stack`]
//! setup/gpu/readback totals).
//!
//! Scope:
//! - `LLAMA_ROPE_TYPE_NORM` (interleaved) or `NEOX` ± Llama-3 freq factors
//! - Causal GQA, with or without a sliding window (llama.cpp's
//!   `LLAMA_SWA_TYPE_STANDARD`; a chunked window is not one); online-softmax
//!   kernels
//! - Prefill dense stack supports QKV bias + QK-norm via [`AttnExtras`]
//!   (same order as CPU: bias → norm → RoPE)
//!
//! On with dense Metal (`FRINK_METAL`); `FRINK_METAL_ATTN=0` turns it off.
//! Sampled decode downloads the hidden vector and runs lm_head on the host:
//! folding the full vocab projection into the stack instead measured ~2x
//! slower on Llama-3.1-8B Q4_K_M.
//!
//! Greedy decode (`temperature<=0`, hooked from `frink-server::generate` /
//! `frink-cli`) folds final_norm + lm_head + **argmax** into the same CB
//! (dense [`launch_decode_dense_stack`] or MoE [`launch_moe_decode_stack`])
//! and downloads only the top-1 token id, so the vocab never crosses the
//! bus. Embedding gather can also run on-GPU (`get_rows`) so the dense
//! stack needs no host `dequant_row` upload.
//!
//! `FRINK_METAL_FA_VEC=0` disables llama-style FA-vec decode **and** prefill
//! (default **on** for `head_dim` in {64,96,128,256,512}). Other head dims keep
//! legacy online-softmax GQA. Prefill of fewer than 20 rows takes `fa_batch`,
//! ggml-metal's vector kernel (32 wide too); at `head_dim` 64/128/256 with more
//! it takes the simdgroup-MMA `flash_attn_ext` kernel, or on
//! an M5 (64/128/256/512) the tensor-API one (`crate::fa_tensor`) where llama
//! picks it; the
//! parity tests reach a specific one through [`PrefillAttnKernel`], not an
//! environment variable.
//!
//! `FRINK_CTK` selects KV dtype ([`MetalKvDtype`]); see [`is_implemented`].
use crate::act_plane::{ActElem, ActPlane};
pub use crate::altup::{AltupMetal, LayerAltupMetal};
use crate::argmax::encode_argmax;
pub use crate::decode_dense::{
    launch_decode_dense_stack, AttnExtras, AttnMixer, Beside, DenseFfnMetal, DenseLayerMetal,
    EmbdGatherMetal, LayerKv, ShortConvMixer, TokenMixer,
};
pub(crate) use crate::dispatch::dispatch_counted;
use crate::elem::{encode_vec_add, encode_vec_add_rows, warm_prefill_elem_pipelines};
use crate::embd::{encode_get_rows, RowIds};
use crate::fa_vec_decode::{encode_gqa_fa_vec, gqa_fa_vec_supported};
use crate::gpu::{
    compute_encoder_concurrent, encode_matvec, encode_moe_topk_softmax_batch,
    encode_q4_0_moe_gate_up_id, encode_q4_0_moe_id, encode_q4_0_moe_topk, ensure_pipeline,
    memory_barrier_resources, resident_f32_shared, resident_weight_buffer, shared_metal,
    warm_mul_mm_sg_pipeline, MatvecLaunch, MetalError, MoeExpertLaunch, MoePackedQ4, MulMmSgLaunch,
    ResidentF32Buffer, ResidentWeightBuffer,
};
use crate::mem_ranges::MemRanges;
use crate::moe_ids::MoeIdsLog;
use crate::norm::{
    encode_add_rms_norm, encode_add_rms_norm_batch, encode_rms_norm, encode_rms_norm_batch,
    encode_rms_norm_per_head_batch,
};
pub use crate::ple::{PerLayerGateMetal, PleInputMetal};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLDevice, MTLResourceOptions, MTLSize,
};
use std::sync::Arc;
// RoPE moved to `crate::rope`; re-exported here because `frink-models`
// and the sibling stacks read it at `frink_metal::attn::`.
pub(crate) use crate::rope::{
    assert_freq_factors_len, encode_rope, encode_rope_batch, EncodedPositions, EncodedRope,
    RopeTarget,
};
pub use crate::rope::{
    launch_rope_heads_batch_host, launch_rope_heads_host, LayerRope, MetalRope, MetalRopeLayout,
};
pub use crate::rope_positions::{launch_rope_heads_at_host, RopePositions};
use crate::rope_positions::{rope_bands, ResidentPositions};
use std::collections::HashSet;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

/// Whether the fused Metal attention block may run where dense Metal
/// does: on unless `FRINK_METAL_ATTN` turns it off. The default is here,
/// where the switch is read, so no command can forget to set it, as
/// `frink parity` did (#1163).
pub fn metal_attn_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| attn_setting(std::env::var("FRINK_METAL_ATTN").ok().as_deref()))
}

fn attn_setting(value: Option<&str>) -> bool {
    matches!(value, None | Some("1" | "true" | "on" | "attn"))
}

// The greedy GPU argmax fold's setting lives in `crate::greedy_fold`,
// which states what it is and why running a decode step on the wrong
// thread used to change the answer (GitHub issue #166). Re-exported
// here because `frink-models` reads it at `frink_metal::attn::`.
// The KV wire moved to `crate::kv_wire` when the K rotation
// landed. Re-exported here because `frink-models`, the bench guard and
// the tests all read these at `frink_metal::attn::`, and a wire format
// is not worth a rename across nine call sites.
pub(crate) use crate::kv_wire::encode_kv_store_append;
pub use crate::kv_wire::{
    effective_metal_kv_dtype, encode_kv_dequant_to_f16, metal_kv_dtype, metal_kv_q4_viable,
    metal_kv_q8_0_viable, parse_metal_kv_dtype, MetalKvDtype,
};

pub use crate::greedy_fold::{
    adopt_greedy_fold, greedy_fold_setting, metal_greedy_argmax_active, set_metal_greedy_argmax,
    GreedyFold, GreedyFoldGuard,
};

/// Whether FA-vec GQA decode is enabled.
///
/// Default: **on** for supported head dims (64 / 96 / 128 / 256) via
/// [`encode_gqa`]. `FRINK_METAL_FA_VEC=0|false|off` forces the legacy
/// online-softmax kernel. `=1|true|on|vec` keeps FA on (still only
/// dispatched for supported dims).
pub fn metal_fa_vec_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        match std::env::var("FRINK_METAL_FA_VEC").ok().as_deref() {
            Some("0") | Some("false") | Some("off") => false,
            Some("1") | Some("true") | Some("on") | Some("vec") => true,
            // Default on: llama-parity FA for d=128 is required to close the
            // ~1.15× decode gap (legacy GQA ≈ llama `-ctk f32`).
            _ => true,
        }
    })
}

mod dense_layer;
mod encode;
mod extras;
mod fa_batch;
mod fa_batch_table;
mod fa_src;
mod greedy_step;
mod host;
mod kv_buffers;
mod lanes;
mod moe_decode;
mod moe_layer;
mod output_rows;
mod prefill_layer;
mod prefill_src;
mod prefill_stack;
pub(crate) mod score;
mod scratch;
pub use dense_layer::*;
pub use encode::*;
pub use extras::*;
pub(crate) use fa_batch::answer_len;
use fa_src::*;
pub use greedy_step::*;
pub use host::*;
pub use kv_buffers::*;
use lanes::check_lanes;
pub use lanes::StackLane;
pub(crate) use lanes::{encode_gqa_prefill_with_kv, encode_kv_append_lanes, AttnLane};
pub use moe_decode::*;
pub use moe_layer::*;
pub use output_rows::OutputRows;
pub use prefill_layer::*;
use prefill_src::*;
pub use prefill_stack::*;
pub use score::Score;
pub use scratch::*;

mod moe_decode_step;
pub use moe_decode_step::MoeDecodeStep;
use moe_decode_step::{moe_scratch_ensure_caps, moe_scratch_ensure_logits, MoeDecodeScratch};

mod moe_decode_id;
pub use moe_decode_id::launch_moe_decode_experts_id;

#[cfg(test)]
mod tests;
