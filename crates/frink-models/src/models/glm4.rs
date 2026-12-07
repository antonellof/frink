//! `glm4` (GLM-4-0414, GLM-Z1, GLM-OCR): `src/models/glm4.cpp` at the
//! pinned commit.
//!
//! - **NextN blocks inside `block_count`** (`:28,50-60`): the last
//!   `nextn_predict_layers` blocks are MTP blocks, skipped as llama.cpp
//!   skips them (`crate::mtp_blocks`).
//! - Everything else is read from the file or the catalog row: Q/K/V
//!   biases (`:42`), NORM RoPE over half of each head, Gemma-2's
//!   `post_attention_norm` and `post_ffw_norm` beside `attn_norm` and
//!   `ffn_norm`, the fused SwiGLU `ffn_up` of `{n_embd, 2 * n_ff}` (the
//!   Phi-3 split), and the tied fallback head. A GLM-4.1V text tower's
//!   `rope.dimension_sections` is refused by name (`crate::mrope`).
//!
//! Evidence: `tests/glm4_graphs.rs`, against libllama.
//!
//! # Evidence notes: `glm4`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/glm4_graphs.rs: GLM-4-0414 (9B, 32B), GLM-Z1, GLM-OCR.
//! Plain GQA with Q/K/V biases (`glm4.cpp:42`), NORM RoPE over the
//! first half of each head (`partial_rotary_factor = 0.5`,
//! llama-model.cpp:2699), Gemma-2's `post_attention_norm` and
//! `post_ffw_norm` in Gemma-2's slots (`:144-148,166-169`) beside the
//! ordinary `attn_norm` / `ffn_norm` (`:41,48`), a FUSED SwiGLU `ffn_up`
//! of `{n_embd, 2 * n_ff}` with no gate (`:50,158-163`, the Phi-3
//! split), NextN blocks inside `block_count` for GLM-OCR (`:8,54-64`,
//! `crate::mtp_blocks`), a tied lm_head when `output` is absent. A
//! GLM-4.1V text tower's `rope.dimension_sections` is REFUSED
//! (`crate::mrope`): llama.cpp rotates that file M-RoPE over weights
//! the converter permuted to NEOX, and its logits differ from the
//! plain file's by 0.72 (measured).

use super::facts::{ArchFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["glm4"],
    source: "src/models/glm4.cpp",
    // `glm4` was a `dedicated` refusal sent to the GLM-5.2 MLA loader;
    // audited now on the generic NORM path (tests/glm4_graphs.rs).
    // NORM RoPE: llama-model.cpp:2699 (M-RoPE files refused,
    // `crate::mrope`).
    profile: ArchProfile::gqa_norm("glm4"),
    facts: FACTS,
    evidence: Some("tests/glm4_graphs.rs: fixtures against libllama's logits"),
};
