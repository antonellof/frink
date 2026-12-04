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
use crate::arch::ArchProfile;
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
    // `llama_model_rope_type` opens with a `LLAMA_ROPE_TYPE_NONE` group,
    // and five of its rows sat on frink's NEOX list once: each loaded, ran
    // at full speed, and answered fluently from positions the checkpoint
    // never encodes that way. They were refused by name in the catalog
    // until the position they DO encode was served: `gpt2`'s learned table
    // (`crate::position_embd`) and the ALiBi bias of `mpt`, `refact`,
    // `bloom` and `jais` (`crate::alibi`, whose table also carries
    // Baichuan-13B), with `rope_layers::RopeLayers::Never` as the other
    // half of each. `tests/rope_layout.rs`'s `LLAMA_NO_ROPE` pins that a
    // row of that group reaches the generic path ONLY under `Never`.
    //
    // `gpt2` and `starcoder` (GPT-2, StarCoder / SantaCoder): one graph,
    // the `gptneox` sequential layer with a learned position table added
    // to the embeddings and NO rotation (`crate::position_embd`,
    // `rope_layers::RopeLayers::Never`; tests/position_embd_graphs.rs).
    // The layout in the profile is a filler nothing reads:
    // `llama_model_rope_type` answers NONE for `gpt2` and NORM for
    // `starcoder`, and neither graph calls `ggml_rope`.
    profile: ArchProfile::gqa_norm("gpt2"),
    facts: FACTS,
    evidence: Some(
        "tests/position_embd_graphs.rs: fixtures with and without output.bias against \
         libllama's logits",
    ),
};
