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
    facts: FACTS,
    evidence: Some("tests/qwen35_graphs.rs: fixtures against libllama's logits"),
};
