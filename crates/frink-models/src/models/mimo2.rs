//! `mimo2` (MiMo-V2-Flash / V2.5): `src/models/mimo2.cpp` at the pinned
//! commit.
//!
//! - **Standard SWA from a per-layer array** (`:12`, `get_arr`) and
//!   **per-layer head counts** (`:47-49,111-112`).
//! - **Split K/V head widths** (`:47-48,52,132-140,152-154`,
//!   `conversion/mimo.py:154`): `attention.value_length` may differ from
//!   `attention.key_length`.
//! - **Attention output value scale** (`:14-17,180-183`): multiplies the
//!   attention branch after `wo` when `attention.value_scale` is neither
//!   `0` nor `1`.
//! - **Hardcoded SIGMOID gating** (`:227`): the literal wins over any
//!   `expert_gating_func` key, and `expert_weights_scale` is dead
//!   metadata upstream.
//! - **NextN MTP blocks** created past the trunk (`:38`).
//!
//! Evidence: `tests/split_kv_head_dim_graphs.rs`, against libllama.
//!
//! # Evidence notes: `mimo2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/split_kv_head_dim_graphs.rs: `mimo2` (MiMo-V2-Flash), NEW
//! CODE on a V HEAD WIDTH THAT DIFFERS FROM THE K HEAD WIDTH --
//! `head_dim: 192, v_head_dim: 128` in every real export
//! (`conversion/mimo.py:154`), `mimo2.cpp:47-48,132-140,152-154`
//! sizing and viewing K and V separately and `wo` at
//! `n_embd_head_v * n_head` (`:52`). `crate::kv_head_dims` is the seam: fourteen
//! converters write `value_length`, three write it apart from
//! `key_length`, one on this engine (measured). `ModelConfig::
//! v_head_dim` is the one value; `KvCache` / `PagedKvStore` size V by
//! it, `causal_gqa_attention_row` -- ONE kernel now for the plain,
//! windowed, softcapped and sink-bearing arms, which were three
//! copies -- and the batched prefill kernel accumulate over it, the
//! projection check and the fused-QKV cut read it, and every fused
//! Metal launch, the CUDA resident hook, the slot file and the KV
//! block file refuse a model whose two widths differ. Its second
//! half, `attention.value_scale` (`:14-17,180-183`, 0.707 on every
//! export), is `crate::attn_value_scale`: one reader of 155,
//! applied after `wo` in the one attention tail. Everything else the
//! row needs had landed: the per-layer `head_count_kv` array, the
//! per-layer window array with `rope.freq_base_swa`, sinks by
//! tensor, NextN blocks inside `block_count`, sigmoid gating with
//! `exp_probs_b` and `expert_weights_scale`, dense-or-MoE per layer
//! by tensor presence, partial NEOX RoPE. `mimo2.cpp:227` passes the
//! SIGMOID literal into `build_moe_ffn`, so the key is never read
//! (`MoeFacts::gating_literal`, measured over every call). Three
//! fixtures: the converter's fused `attn_qkv` (K rows at 12, V rows
//! at 8), the split spelling, and the same file without the value
//! scale.

use frink_moe::GatingFunction;

use super::facts::{ArchFacts, MoeFacts, ScalingFacts, SwaFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::swa_layers::PatternKeyRead;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        gating_literal: Some(GatingFunction::Sigmoid),
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        pattern_key_read: PatternKeyRead::PerLayerBool,
        ..ArchFacts::DEFAULT.swa
    },
    scaling: ScalingFacts {
        reads_attn_value_scale: true,
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::MIMO2_SHAPES),
        reads_nextn: true,
        split_kv_head_dims: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("mimo2.cpp:36"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["mimo2"],
    source: "src/models/mimo2.cpp",
    // Was NEW CODE in `NEOX_ROPE_TRIAGED` on the split K/V head
    // width (`mimo2.cpp:47-48`), audited now on
    // `crate::kv_head_dims` (`tests/split_kv_head_dim_graphs.rs`).
    // NEOX RoPE: `LLM_ARCH_MIMO2` is in the NEOX group,
    // `tests/rope_layout.rs` pins it.
    profile: ArchProfile::gqa_neox("mimo2"),
    facts: FACTS,
    evidence: Some("tests/split_kv_head_dim_graphs.rs: three fixtures against libllama's logits"),
};
