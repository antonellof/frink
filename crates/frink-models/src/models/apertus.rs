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

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, FfnFacts, HparamRules, ScalingFacts, TensorFacts};
use super::ModelDef;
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
    facts: FACTS,
    evidence: Some(
        "tests/per_layer_activation_graphs.rs: per-layer xIELU and unread QK-norm bias fixtures \
         against libllama's logits",
    ),
};
