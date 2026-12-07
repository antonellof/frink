//! `gpt-oss`: `src/models/openai-moe.cpp` at the pinned commit.
//!
//! - **Standard SWA, period 2**, the full-attention layer last
//!   (`:6-9`), with the sliding layers' RoPE base AND scale seeded from
//!   the model's (`:11-13`).
//! - **The pre-FFN norm is stored as `post_attention_norm`**, and there
//!   is no post-attention norm: the post-attention residual is normed
//!   with it before the FFN. A separate fact from the five extra
//!   per-layer tensors (`gpt_oss_layers`: sinks, biases, the SwiGLU
//!   clamp), so `seed_oss`, which shares the norm slot, is not handed
//!   attention sinks.
//! - **A REQUIRED `attn_output.bias`.**
//! - **`attention.sliding_window` is REQUIRED** (`:6`, no `false`): a
//!   file without it does not load upstream, and is refused here (#458).
//! - The window pattern through `load_swa_pattern(ml, 2)` (`:9`): an
//!   array in the file wins over the seeded period
//!   (`crate::swa_layers::LOAD_SWA_PATTERN_CALLERS`, #420).
//!
//! Evidence: `tests/gptoss_graph.rs`, against libllama.
//!
//! # Evidence notes: `gpt-oss`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Pinned against real libllama logits in tests/.

use super::facts::{ArchFacts, SwaFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
use crate::norm_sites::{NormSites, StoredNorm};
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        pattern_key_read: crate::swa_layers::PatternKeyRead::ArrayThenScalar,
        default_layout: Some(SwaPattern {
            period: 2,
            dense_first: false,
        }),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        window_required: Some("openai-moe.cpp:6"),
        ..ArchFacts::DEFAULT.swa
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("openai-moe.cpp:31"),
        gpt_oss_layers: true,
        norm_sites: NormSites {
            ffn: Some(StoredNorm::required(&["post_attention_norm"])),
            post_attn: None,
            ..NormSites::GENERIC
        },
        attn_out_bias: Some(Presence::Required),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["gpt-oss"],
    source: "src/models/openai-moe.cpp",
    // llama-model.cpp `llama_model_rope_type`: LLM_ARCH_OPENAI_MOE
    // falls in the `return LLAMA_ROPE_TYPE_NEOX` group, and a live
    // load of a gpt-oss GGUF prints `rope type = 2` (= NEOX).
    // frink had it on the interleaved (NORM) list, which rotates
    // the wrong pairs of every Q/K head.
    profile: ArchProfile::gqa_neox("gpt-oss"),
    facts: FACTS,
    evidence: Some("tests/gptoss_graph.rs: a fixture against libllama's logits"),
};
