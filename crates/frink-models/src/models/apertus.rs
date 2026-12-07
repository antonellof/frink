//! `apertus` (Apertus): `src/models/apertus.cpp` at the pinned commit.
//!
//! - **Per-layer xIELU activation, ungated** (`:6-9,45-46,128-143`):
//!   reads the four REQUIRED `xielu.*` arrays (`alpha_n`, `alpha_p`,
//!   `beta`, `eps`) and runs `down(ggml_xielu(up(cur), ...))`.
//! - **Optional `attn_output.bias`** (`:42`, `TENSOR_NOT_REQUIRED`,
//!   passed to `build_attn` at `:110`).
//! - **RoPE factor tensors applied by scaling type** (`:30-36,87,99,102`):
//!   LongRoPE pair when `rope.scaling.type == "longrope"`, else
//!   `rope_freqs.weight`.
//! - **REQUIRED LM head and per-head Q/K norm weights** (`:24,49,51`,
//!   flag `0`): a file missing `output.weight`, `blk.N.attn_q_norm.weight`,
//!   or `blk.N.attn_k_norm.weight` is refused by name.
//! - **Unread QK-norm biases** (`:50,52` create `attn_q_norm.bias` and
//!   `attn_k_norm.bias` as `TENSOR_NOT_REQUIRED`, while `:93,96` pass
//!   `NULL` into `build_norm(..., LLM_NORM_RMS, il)`): ignored here as
//!   upstream ignores them (`unread_layer_tensors`).
//!
//! Evidence: `tests/per_layer_activation_graphs.rs`, against libllama,
//! including a fixture carrying nonzero `attn_{q,k}_norm.bias` and
//! missing-tensor refusals (`apertus_nooutput_tiny`,
//! `apertus_noqnorm_tiny`, `apertus_noknorm_tiny`).
//!
//! # Evidence notes: `apertus`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/per_layer_activation_graphs.rs: `apertus` (apertus.cpp:6-9,
//! 45-46, 93-96, 129-142), the first architecture whose FFN
//! activation takes PARAMETERS THAT VARY BY LAYER -- xIELU with four
//! `n_layer`-long arrays (`xielu.alpha_n`, `.alpha_p`, `.beta`,
//! `.eps`, no architecture prefix) that `ggml_xielu` folds through
//! a softplus at graph build. `crate::act_layers` reads them exactly
//! as `get_key_or_arr` does (an array at `n_layer` length or a
//! scalar broadcast; a second fixture carries the scalar form and
//! libllama honours the broadcast), `frink_moe::GluAct::Xielu`
//! carries one layer's four, and `ModelConfig::layer_ffn_act(il)`
//! replaced the model-wide `GluAct::from(ffn_activation)` at every
//! FFN body, so no site can take the activation without saying
//! which layer's. The FFN is UNGATED like `arcee`'s and takes the
//! same gate-to-up alias; per-head RMS QK-norm before RoPE; NEOX.
//! Its optional `attn_q_norm.bias` / `attn_k_norm.bias` are created
//! and never read upstream (`crate::unread_tensors`, measured). No
//! fused Metal kernel spells xIELU, so every Metal launch refuses
//! it through `ModelConfig::model_ffn_act`.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, FfnFacts, HparamRules, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::proj_bias::Presence;
use crate::required_tensors::{self, OutputHead, Required};
use crate::rope_factors::{FactorTensors, RopeFactors};

const REQUIRED: &[Required] = &[
    required_tensors::layer("attn_q_norm.weight", "apertus.cpp:49"),
    required_tensors::layer("attn_k_norm.weight", "apertus.cpp:51"),
];

fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    required_tensors::missing_required(file, arch, n_layers, REQUIRED)
}

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        xielu: true,
        ..ArchFacts::DEFAULT.ffn
    },
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(
            FactorTensors::ByScalingType,
            "apertus.cpp:30-36,87,99,102",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        unread_layer_tensors: &["attn_q_norm.bias", "attn_k_norm.bias"],
        output_head: OutputHead::Required("apertus.cpp:24"),
        vocab_size_out: Some("apertus.cpp:22-31,168-173"),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        load_checks,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["apertus"],
    source: "src/models/apertus.cpp",
    // Was NEW CODE in `NEOX_ROPE_TRIAGED` on xIELU's per-layer
    // parameter arrays, audited now on `crate::act_layers`
    // (`tests/per_layer_activation_graphs.rs`). NEOX RoPE:
    // llama-model.cpp:2671.
    profile: ArchProfile::gqa_neox("apertus"),
    facts: FACTS,
    evidence: Some(
        "tests/per_layer_activation_graphs.rs: per-layer xIELU and unread QK-norm bias fixtures \
         against libllama's logits",
    ),
};
