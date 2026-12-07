//! `granite`: `src/models/granite.cpp` at the pinned commit.
//!
//! Llama's body with four metadata multipliers and a RoPE switch:
//!
//! - `load_arch_hparams` reads `logit_scale` (required),
//!   `residual_scale`, `embedding_scale` and `attention.scale`
//!   (optional, `granite.cpp:7-10`), applied at `:180` (`1 /
//!   f_logit_scale`), `:225` (`kq_scale`, `0.0f` meaning unset),
//!   `:235-238,288-292` (both branch outputs) and the shared
//!   `build_inp_embd`. One [`MultiplierSupport::GRANITE`] constant.
//! - `:33-37` read `rope.scaling.finetuned` as a switch for RoPE itself,
//!   default true: a file declaring false rotates nothing.
//! - The same OPTIONAL biases as `llama`: `attn_output.bias` (`:82`)
//!   and the dense FFN's three (`:100-102`).
//!
//! Evidence: `tests/granite_family_graphs.rs`, against libllama.
//!
//! # Evidence notes: `granite`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/granite_family_graphs.rs: the Granite family, which was
//! triaged NEW CODE on four SCALAR MULTIPLIERS the generic decoder
//! did not apply -- `logit_scale`, `residual_scale`,
//! `embedding_scale` and `attention.scale`. They are hparams rather
//! than tensors, so `assert_every_tensor_consumed` cannot see them
//! and a Granite checkpoint would otherwise have loaded and answered
//! at the wrong scale. `crate::scalar_multipliers` implements all
//! four ONCE, parameterised by architecture, and
//! `capability::unsupported_scaling_keys` is now DERIVED from that
//! same table rather than restated beside it.
//!
//! `granite` (granite.cpp:5-10,180,225,235-238,288-292) is the dense
//! row. `granitemoe` has no graph of its own -- `models.h:1583-1591`
//! is `using graph = llama_model_granite::graph` -- so the two differ
//! in the FFN and in nothing else, and its fixture carries the MoE
//! branch, an UNGATED shared expert, and expert tensors sized from
//! `n_ff` rather than `n_ff_exp`.
//!
//! `granite-moe` is a frink-only alias: `llama-arch.cpp:101` spells
//! the architecture `granitemoe` and no GGUF anywhere says
//! `granite-moe`, so there is no libllama golden for it and there
//! never can be. Its evidence is a SECOND fixture, byte-identical
//! except for the architecture string and key prefixes, asserted
//! against `granitemoe`'s libllama golden -- which is the only thing
//! that can keep an alias nothing outside frink would ever exercise
//! from drifting away from the row it aliases.
//!
//! The `rope_finetuned` half of the verdict landed as a REFUSAL
//! (`crate::rope_finetuned`) and was SERVED on 2026-09-14 as
//! `RopeLayers::Never` when Granite-4.0 needed it: granite.cpp:33-35
//! reads `{arch}.rope.scaling.finetuned` as a switch for RoPE itself,
//! and a file declaring it false runs UNROTATED, which the fixture
//! that had evidenced the refusal now matches.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::proj_bias::Presence;
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::GRANITE,
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::ByScalingType,
            "granite.cpp:86-92,217-225",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        rope_gated_on_finetuned: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, true)),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["granite"],
    source: "src/models/granite.cpp",
    // The Granite family. All three were NEW CODE in `NORM_ROPE_TRIAGED`
    // on the four scalar multipliers, which `crate::scalar_multipliers`
    // now implements once for all of them
    // (`tests/granite_family_graphs.rs`).
    profile: ArchProfile::gqa_norm("granite"),
    facts: FACTS,
    evidence: Some("tests/granite_family_graphs.rs: a dense fixture against libllama's logits"),
};
