//! `nemotron_h` (Nemotron-H 8B / 47B / 56B, Nemotron-3 Nano dense):
//! `src/models/nemotron-h.cpp` at the pinned commit.
//!
//! - **Every layer is ONE block** under `attn_norm` with one residual
//!   add: Mamba-2, attention, or the FFN
//!   ([`crate::layer_shapes::NEMOTRON_H_SHAPES`]). So the FFN slot reads
//!   `attn_norm` too ("all blocks use the attn norm", `:82`).
//! - **No RoPE** on the attention layers ([`crate::rope_layers::never`]).
//! - **Ungated ReLU-squared FFN**, with optional `attn_output.bias` and
//!   optional `ffn_up` / `ffn_down` biases (no gate bias).
//!
//! Evidence: `tests/nemotron_h_graphs.rs`, against libllama.
//!
//! # Evidence notes: `nemotron_h`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/nemotron_h_graphs.rs: `nemotron_h` (Nemotron-H 8B / 47B /
//! 56B, Nemotron-3 Nano dense). Every layer ONE block -- Mamba-2
//! (`n_head_kv == 0 && n_ff == 0`), attention (`n_ff == 0`, no RoPE,
//! optional `attn_output.bias`) or the ungated ReLU-squared FFN
//! (optional biases) -- under `attn_norm` with one residual add
//! (`nemotron-h.cpp:9-11,143-158`). Three fixtures: plain, the three
//! optional biases, a separate `output.weight`.

use super::facts::{ArchFacts, FfnFacts, HparamRules, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::norm_sites::{NormSites, StoredNorm};
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        relu_sqr: true,
        ..ArchFacts::DEFAULT.ffn
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::NEMOTRON_H_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            ffn: Some(StoredNorm::required(&["attn_norm"])),
            ..NormSites::GENERIC
        },
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, false)),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers: crate::rope_layers::never,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["nemotron_h"],
    source: "src/models/nemotron-h.cpp",
    facts: FACTS,
    evidence: Some("tests/nemotron_h_graphs.rs: three fixtures against libllama's logits"),
};
