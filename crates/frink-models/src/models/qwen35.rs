//! `qwen35` (Qwen3.5 0.8B to 27B): `src/models/qwen35.cpp` at the pinned
//! commit.
//!
//! - **The pre-FFN norm is stored as `blk.N.post_attention_norm`**
//!   (`LLM_TENSOR_ATTN_POST_NORM`, `:71`), with no `ffn_norm` and no
//!   post-attention norm site.
//! - **The full-attention layers' gate is interleaved inside `attn_q`**
//!   (`:59,191-199,229-231`), split per head after the projection
//!   (`crate::attn_gate::split_interleaved_q_gate`).
//! - **NextN blocks inside `block_count`** (`:112,124-126`), skipped as
//!   llama.cpp skips them (`crate::mtp_blocks`).
//! - The gated delta-net layers (`crate::gdn`) and M-RoPE text positions
//!   (`crate::mrope`) are keyed on the name there.
//!
//! `qwen35moe` and `qwen3next` state the same facts
//! ([`crate::models::qwen35moe`], [`crate::models::qwen3next`]).
//!
//! Evidence: `tests/qwen35_graphs.rs`, against libllama.
//!
//! # Evidence notes: `qwen35`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/qwen35_graphs.rs: `qwen35` (Qwen3.5 0.8B to 27B). The gated
//! delta net (`crate::gdn`: `qwen35.cpp:236-317` over
//! `delta-net-base.cpp:289-365`, V heads TILED over K heads) on the
//! layers `attention.recurrent_layers` / `full_attention_interval`
//! name (`:17-24`), gated full attention elsewhere (`:186-234`: the
//! gate interleaved in `wq`, per-head QK norm, partial IMROPE over
//! `rope.dimension_sections`, NEOX on text positions), the pre-FFN
//! norm stored as `post_attention_norm` (`:65,146-148`), SwiGLU,
//! `nextn_predict_layers` skipped as an MTP block. Three fixtures:
//! the interval, the array, a separate `output.weight`.

use super::facts::{ArchFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle};
use crate::norm_sites::{NormSites, StoredNorm};

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            ffn: Some(StoredNorm::required(&["post_attention_norm"])),
            post_attn: None,
            ..NormSites::GENERIC
        },
        q_gate_interleaved: true,
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen35"],
    source: "src/models/qwen35.cpp",
    // Qwen3.5 dense (`qwen35`: 0.8B / 2B / 4B / 9B / 27B) left the
    // hybrid group on 2026-09-14: the gated delta net is a block
    // where attention would be (`crate::gdn`, `AttnShape::Gdn`,
    // decided by `gdn::recurrent_layers`), its full-attention layers
    // gate through a double-width `wq` (`attn_gate::
    // q_gate_interleaved`), per-head QK norm, partial IMROPE
    // (NEOX on text positions, `crate::mrope`), the pre-FFN norm
    // under `post_attention_norm` (`norm_sites`). Audited on
    // tests/qwen35_graphs.rs.
    // `qwen35moe` (Qwen3.5-35B-A3B, 122B-A10B, 397B-A17B) is the same
    // layers with `qwen2moe`'s FFN (`qwen35moe.cpp:496-538`: softmax,
    // `norm_w = true`, the shared expert scaled by its own sigmoid
    // gate), which the generic path has served since OLMoE.
    // `qwen3next` (Qwen3-Next-80B-A3B) is `qwen35moe`'s layers with
    // the V heads GROUPED over the K heads and beta / alpha in one
    // `ssm_ba` projection (`gdn::GROUPED_HEAD_ARCHITECTURES`,
    // `gdn::split_ba_rows`), plain NEOX RoPE with no sections
    // (llama-model.cpp:2678).
    profile: ArchProfile::gqa_neox("qwen35")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some("tests/qwen35_graphs.rs: fixtures against libllama's logits"),
};
