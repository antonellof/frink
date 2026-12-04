//! `dots1` (dots.llm1): `src/models/dots1.cpp` at the pinned commit.
//!
//! A leading-dense MoE whose router reads its knobs from the file:
//! `expert_weights_scale` and `expert_weights_norm` (`:8-9`, optional)
//! and `expert_gating_func` (`:10`), all passed to `build_moe_ffn` as
//! hparams (`:145-155`) with the optional `exp_probs_b` selection bias
//! (`:48`). The two `expert_weights_*` rows say the keys are read here;
//! on every graph without them they are dead metadata.
//!
//! Evidence: `tests/moe_routing_bias.rs`, a fixture against libllama.
//!
//! # Evidence notes: `dots1`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Listed with `gpt-oss` under the same evidence (`crate::models::gpt_oss`).

use super::facts::{ArchFacts, MoeFacts};
use super::ModelDef;
use crate::arch::ArchProfile;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        ..ArchFacts::DEFAULT.moe
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("dots1.cpp:27"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["dots1"],
    source: "src/models/dots1.cpp",
    // `llama_model_rope_type` puts it in the NEOX group
    // (llama-model.cpp:2613-2683). It was one of 24 rows on frink's
    // interleaved (NORM) list that reach the generic GQA decoder, so every
    // one of them rotated the wrong pairs of every Q/K head and answered
    // fluently and wrongly. Pinned by `rope_layout_matches_llama_cpp`
    // (`tests/rope_layout.rs`); dots1 additionally checked end-to-end
    // against llama.cpp's own logits in `tests/moe_routing_bias.rs`.
    profile: ArchProfile::gqa_neox("dots1"),
    facts: FACTS,
    evidence: Some("tests/moe_routing_bias.rs: a fixture against libllama's logits"),
};
