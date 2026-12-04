//! `gpt2` (GPT-2): `src/models/gpt2.cpp` at the pinned commit.
//!
//! - **A learned position table instead of RoPE**: `position_embd`
//!   REQUIRED (`:19,74-77`), added to the embeddings, and no
//!   `ggml_rope` call ([`crate::rope_layers::never`]).
//! - **A LayerNorm with weight and bias** at every site, the ungated
//!   GELU FFN, and REQUIRED biases on the fused `attn_qkv` (`:37-38`),
//!   `attn_output` and the dense FFN's up and down.
//! - **An optional `output.bias`** (`:25`, `TENSOR_NOT_REQUIRED`), added
//!   to the logits right after the head when present (`:144-145`).
//!
//! Evidence: `tests/position_embd_graphs.rs`, against libllama.
//!
//! # Evidence notes: `gpt2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/position_embd_graphs.rs: `gpt2` (GPT-2) and `starcoder`
//! (StarCoder, SantaCoder), ONE graph (`gpt2.cpp` and `starcoder.cpp`
//! differ in `head_count_kv 1` and a size table): the biased
//! LayerNorm, a fused `attn_qkv` with its bias, REQUIRED
//! `attn_output.bias` and FFN biases, the ungated GELU, a sequential
//! residual, `output` tied when absent, and `position_embd.weight`
//! `{n_embd, n_ctx_train}` ADDED to the token embedding before layer 0
//! (`:19,74-77`) with no `ggml_rope` anywhere (`crate::position_embd`,
//! `rope_layers::RopeLayers::Never`).

use super::facts::{ArchFacts, FfnFacts, HparamRules, TensorFacts};
use super::ModelDef;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::proj_bias::Presence;
use crate::qkv_fused::QkvTensors;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        gelu_ungated: true,
        ..ArchFacts::DEFAULT.ffn
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            function: NormFunction::LayerNormBias,
            ..NormSites::GENERIC
        },
        attn_out_bias: Some(Presence::Required),
        ffn_bias: Some((Presence::Required, false)),
        output_bias: Some(Presence::Optional),
        qkv_tensors: QkvTensors::Fused(Some(Presence::Required)),
        position_embd: Some((Presence::Required, "src/models/gpt2.cpp:19,74-77")),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers: crate::rope_layers::never,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["gpt2"],
    source: "src/models/gpt2.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/position_embd_graphs.rs: fixtures with and without output.bias against \
         libllama's logits",
    ),
};
