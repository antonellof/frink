//! `refact` (Refact-1.6B): `src/models/refact.cpp` at the pinned commit.
//!
//! Llama's body (RMSNorm, split Q/K/V, SwiGLU, multi-query) positioned
//! by **ALiBi with the literal bias 8** (`:12`), no key read, and no
//! RoPE ([`crate::alibi::alibi_rope_layers`]).
//!
//! Evidence: `tests/alibi_graphs.rs`, against libllama.
//!
//! # Evidence notes: `refact`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/alibi_graphs.rs: the four ALiBi rows (`crate::alibi`), no
//! rotation (`rope_layers::RopeLayers::Never`), the bias `slope_h *
//! (p_key - p_query)` on every score. `refact.cpp:12` (the literal 8;
//! RMSNorm, split Q/K/V, SwiGLU, multi-query), `bloom.cpp:18` (the
//! literal; the biased LayerNorm on the embeddings and every site, a
//! fused `attn_qkv` with bias, the required projection biases, the
//! ungated GELU), `mpt.cpp:6` (`attention.max_alibi_bias`; the
//! weighted LayerNorm, its biases and `position_embd` optional, the
//! ungated GELU, `clamp_kqv`), `jais.cpp:5` (the key; the biased
//! LayerNorm, the required projection biases with `ffn_gate.bias`,
//! SwiGLU). Baichuan-13B is the same seam on a row that was audited
//! for the 7B: `baichuan.cpp:11-14` at 40 layers.

use super::facts::{ArchFacts, HparamRules, ScalingFacts, TopologyFacts};
use super::ModelDef;
use crate::alibi::MaxAlibiBias;
use crate::arch::ArchProfile;
use crate::rope_layers::RopeLayers;

const ALIBI: MaxAlibiBias = MaxAlibiBias::Literal;

/// No rotation where the bias positions the tokens (`crate::alibi`).
pub fn rope_layers(_arch: &str, n_layers: usize, _window: bool, _dense: usize) -> RopeLayers {
    crate::alibi::alibi_rope_layers(ALIBI, n_layers)
}

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        alibi: Some(ALIBI),
        ..ArchFacts::DEFAULT.topology
    },
    rules: HparamRules {
        rope_layers,
        ..HparamRules::LEGACY
    },
    scaling: ScalingFacts {
        rope_factors: crate::rope_factors::RopeFactors::Unread(
            crate::rope_factors::FactorTensors::ByScalingType,
            "refact.cpp:42-48 create; the graph has no RoPE (ALiBi)",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["refact"],
    source: "src/models/refact.cpp",
    // The ALiBi rows (`crate::alibi`; tests/alibi_graphs.rs): no
    // rotation, the bias added to every score. The layout is a
    // filler nothing reads. `refact` (Refact-1.6B): RMSNorm, split
    // Q/K/V, SwiGLU, multi-query, the literal 8. `bloom` (BLOOM):
    // the biased LayerNorm on the embeddings too
    // (`norm_sites::EMBEDDING_NORM_ARCHITECTURES`), fused `attn_qkv`
    // with bias, the required projection biases, the ungated GELU,
    // the literal 8. `mpt` (MPT-7B / 30B): the weighted LayerNorm
    // (its biases are all optional and MPT has none), fused
    // `attn_qkv`, optional projection biases, the ungated GELU,
    // `attention.max_alibi_bias` from the key with `clamp_kqv` and
    // an optional `position_embd`. `jais` (Jais-13B / 30B): the
    // biased LayerNorm, fused `attn_qkv` with bias, the required
    // projection biases INCLUDING `ffn_gate.bias`, SwiGLU, the key.
    profile: ArchProfile::gqa_norm("refact"),
    facts: FACTS,
    evidence: Some("tests/alibi_graphs.rs: a fixture against libllama's logits"),
};
