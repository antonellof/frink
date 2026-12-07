//! `smollm3` (SmolLM3): `src/models/smollm3.cpp` at the pinned commit.
//!
//! - **No RoPE on the last layer of each four** (`:5-8`, read at
//!   `:84-85`): `n_no_rope_layer_step` is ASSIGNED 4 with no key read,
//!   so every SmolLM3 file leaves 9 of a 36-layer SmolLM3-3B's layers
//!   unrotated ([`rope_layers`]).
//! - Everything else (`:16-43,49-140`) is the plain pre-norm llama
//!   graph with NORM RoPE and an optional tied `output.weight`.
//!
//! Evidence: `tests/no_rope_layer_graphs.rs`, against libllama.
//!
//! # Evidence notes: `smollm3`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `smollm3` (smollm3.cpp:5,69): `(il + 1) % 4 != 0`, nine layers of
//! a 36-layer SmolLM3-3B unrotated, from a literal with no GGUF key.
//! The graph is otherwise the plain pre-norm llama one, so this is
//! the row where the rule is the ONLY thing -- which is why it was
//! in the "No RoPE at all" refusal group beside the ALiBi
//! architectures until the rule existed.

use super::facts::{ArchFacts, HparamRules};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::rope_layers::{NoRopePhase, RopeLayers};

/// `smollm3.cpp:5-7`: layer `il` rotates when `(il + 1) % 4 != 0`,
/// whatever the file says and however many layers it has.
pub fn rope_layers(_arch: &str, _n_layers: usize, _has_window: bool, _dense: usize) -> RopeLayers {
    crate::rope_layers::default_no_rope_every(NoRopePhase::LastOfPeriod)
}

pub const FACTS: ArchFacts = ArchFacts {
    rules: HparamRules {
        rope_layers,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["smollm3"],
    source: "src/models/smollm3.cpp",
    // `smollm3` was refused OUTRIGHT, in the catalog's "No RoPE at all"
    // group, and it was the only row there whose graph is the plain
    // pre-norm llama one. What it needed was a way to say WHICH LAYERS
    // ROTATE: `smollm3.cpp:5,69` skip `(il + 1) % 4 == 0`, nine layers of
    // a 36-layer SmolLM3-3B, with no GGUF key. `crate::rope_layers` says
    // it now, once, for the six architectures llama.cpp gates per layer,
    // and `tests/no_rope_layer_graphs.rs` is the libllama-golden evidence.
    // NORM RoPE: llama-model.cpp puts LLM_ARCH_SMOLLM3 in the
    // consecutive-pairs group (:2600).
    profile: ArchProfile::gqa_norm("smollm3"),
    facts: FACTS,
    evidence: Some("tests/no_rope_layer_graphs.rs: fixture against libllama's logits"),
};
