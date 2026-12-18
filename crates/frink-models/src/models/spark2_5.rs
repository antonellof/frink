//! `spark2_5` (Spark-2.5): `src/models/spark2-5.cpp` at the pinned
//! commit.
//!
//! - **Standard SWA from a per-layer array** (`:7-8`, `get_arr`), the
//!   window REQUIRED (`:5`): a file without it is refused, as libllama
//!   refuses it (#470).
//! - **The sliding layers' RoPE base and scale seeded from the
//!   model's** (`:10-11`) before the optional `rope.freq_base_swa`
//!   (`:12`), so a converter-produced file, which writes no such key,
//!   rotates its sliding layers at the model's base (#470).
//! - **A per-head sigmoid gate on the attention output**, REQUIRED
//!   (`:41,97-105`, [`crate::attn_gate::SPARK2_5`]).
//! - **erf GeGLU**: `LLM_FFN_GELU_ERF` gated (`:122` at `752103e9`;
//!   the tanh `LLM_FFN_GELU` before), where the family rule would give
//!   SwiGLU.
//! - **Per-layer head counts** (`:33-37,76-77`).
//!
//! Evidence: `tests/gated_attention_graphs.rs`, against libllama.
//!
//! # Evidence notes: `spark2_5`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/gated_attention_graphs.rs: `spark2_5` (Spark-2.5 1.7B),
//! the first architecture closed against the pin moved on
//! 2026-09-19. Its one blocker was the per-head sigmoid attention
//! gate, which is `crate::attn_gate`'s existing pair with the
//! tensor REQUIRED (`src/models/spark2-5.cpp:41,97-105`); the
//! fixture carries the window ARRAY with its own RoPE base, the
//! per-layer head counts that size the gate, and a full-attention
//! layer in the middle of sliding ones.

use super::facts::{ArchFacts, FfnFacts, SwaFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::swa_layers::PatternKeyRead;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        // `LLM_FFN_GELU_ERF` since llama.cpp `752103e9`
        // (`spark2-5.cpp:122`, commit `c67eecf6`); the tanh GELU before.
        geglu_erf: true,
        ..ArchFacts::DEFAULT.ffn
    },
    swa: SwaFacts {
        window_required: Some("spark2-5.cpp:5"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        pattern_key_read: PatternKeyRead::PerLayerBool,
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::SPARK2_5_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        attn_gate: Some(crate::attn_gate::SPARK2_5),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["spark2_5"],
    source: "src/models/spark2-5.cpp",
    // Was ONE MATCH ARM in `NEOX_ROPE_TRIAGED` for one PR on
    // the per-head attention gate, audited now on
    // `crate::attn_gate` (`tests/gated_attention_graphs.rs`).
    // NEOX RoPE: `llama_model_rope_type` puts
    // LLM_ARCH_SPARK2_5 in the NEOX group, which
    // `tests/rope_layout.rs` pins.
    profile: ArchProfile::gqa_neox("spark2_5"),
    facts: FACTS,
    evidence: Some("tests/gated_attention_graphs.rs: a fixture against libllama's logits"),
};
