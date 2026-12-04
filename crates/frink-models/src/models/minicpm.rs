//! `minicpm` (MiniCPM): `src/models/minicpm.cpp` at the pinned commit.
//! The graph object is Granite's verbatim (`models.h`, `using graph =
//! llama_model_granite::graph`).
//!
//! - **Multiplier DEFAULTS** (`:5-7`): embedding 12.0, residual
//!   `1.4/sqrt(n_layer)` and logit `256/n_embd`, before the file's
//!   OPTIONAL keys override them (`:12-14`); `attention.scale` is never
//!   read ([`MultiplierSupport::MINICPM`]).
//! - **Optional projection biases**: `attn_output.bias` (`:49`) and the
//!   three dense FFN biases (`:67-69`).
//! - **RoPE factors by scaling type** (`:53-59`, applied at
//!   `granite.cpp:217-225`).
//! - `rope_finetuned` is pinned true (`:17`), so Granite's RoPE switch
//!   is unreachable here.
//!
//! Evidence: `tests/minicpm_graphs.rs`, against libllama.
//!
//! # Evidence notes: `minicpm`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/minicpm_graphs.rs: MiniCPM, which was never an unaudited
//! row -- it was refused BY NAME, because the thing it does is
//! invisible in the file. `models.h:1594-1601` is
//! `using graph = llama_model_granite::graph`, so it is the Granite
//! graph object verbatim; what `minicpm.cpp:5-7` adds is DEFAULTS,
//! assigning an embedding multiplier of 12.0, a residual multiplier
//! of `1.4/sqrt(n_layer)` and a logit multiplier of `256/n_embd`
//! before `:12-14` lets the file override them. A MiniCPM export
//! carrying none of the three keys is still scaled by all three, so
//! `unsupported_scaling_keys` -- a key-PRESENCE gate -- can see
//! nothing to refuse. `scalar_multipliers::MultiplierDefaults` is
//! that hook, and the fixture that evidences it declares NO key at
//! all, which is the only fixture shape that can tell the hook from
//! its absence. A second fixture declares all three and pins that
//! the file still wins.
//!
//! It is Granite's arithmetic minus one column: `minicpm.cpp:3-24`
//! never reads `{arch}.attention.scale`, so that key stays refused
//! for this row by the derived list.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::proj_bias::Presence;
use crate::rope_factors::{FactorTensors, RopeFactors};
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::MINICPM,
        rope_factors: RopeFactors::Applied(
            FactorTensors::ByScalingType,
            "minicpm.cpp:53-59; granite.cpp:217-225",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, true)),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["minicpm"],
    source: "src/models/minicpm.cpp",
    // MiniCPM was the case `unsupported_scaling_keys` cannot catch:
    // `src/models/minicpm.cpp:5-7` *hardcodes* an embedding multiplier of
    // 12.0, a residual multiplier of `1.4/sqrt(n_layer)` and a logit
    // multiplier of `256/n_embd`, and only then (`:12-14`) lets the GGUF
    // override them. An older MiniCPM export carrying none of the three
    // keys is still scaled by all three, so a key-presence gate sees
    // nothing.
    //
    // It is generic now, on the same evidence every audited row has:
    // `scalar_multipliers::MultiplierDefaults` applies the three, and
    // `tests/minicpm_graphs.rs` drives a fixture that declares NONE of
    // them against llama.cpp's own logits. Its RoPE is NORM
    // (`llama_model_rope_type`, llama-model.cpp:2580, the
    // consecutive-pairs group), and it is deliberately NOT in
    // `TopologyFacts::rope_gated_on_finetuned`: it runs Granite's graph,
    // whose RoPE is gated on `hparams.rope_finetuned`, but
    // `minicpm.cpp:17` pins that true with no key read at all, so the
    // switch Granite exposes is unreachable here.
    profile: ArchProfile::gqa_norm("minicpm"),
    facts: FACTS,
    evidence: Some(
        "tests/minicpm_graphs.rs: default and declared multiplier fixtures against libllama's \
         logits",
    ),
};
