//! `baichuan` (Baichuan): `src/models/baichuan.cpp` at the pinned
//! commit.
//!
//! One architecture string, two positional schemes decided by layer
//! count with no key (`:11-14`): Baichuan-13B (40 layers) is positioned
//! by **ALiBi with the literal bias 8** and rotates nothing;
//! Baichuan-7B (32) rotates and has no bias. One row,
//! [`MaxAlibiBias::LiteralAtLayers`], decides both, so the bias and the
//! absence of rotation cannot disagree about the count
//! ([`crate::alibi::alibi_rope_layers`]).
//!
//! Evidence: `tests/alibi_graphs.rs` (the 13B shape) and
//! `tests/no_rope_layer_graphs.rs`, against libllama.
//!
//! # Evidence notes: `baichuan`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `baichuan` (baichuan.cpp:5-14,17-40,64-137): the 7B ONLY. The 13B
//! is a different model under the same string and is refused by name
//! on `block_count == 40` in loader.rs before this list is consulted,
//! because llama.cpp picks ALiBi-and-no-RoPE off the layer count with
//! no GGUF key to declare it. The fixture therefore has 32 layers: a
//! 2-layer one would be LLM_TYPE_UNKNOWN and get no RoPE at all.

use super::facts::{ArchFacts, HparamRules, TopologyFacts};
use super::ModelDef;
use crate::alibi::MaxAlibiBias;
use crate::arch::ArchProfile;
use crate::rope_layers::RopeLayers;

const ALIBI: MaxAlibiBias = MaxAlibiBias::LiteralAtLayers(40);

/// `baichuan.cpp:11-14`: no rotation at 40 layers, every layer otherwise.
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
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("baichuan.cpp:23"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["baichuan"],
    source: "src/models/baichuan.cpp",
    // Was FIXTURE-AWAY in `NORM_ROPE_TRIAGED` and now has the fixture:
    // `tests/fixture_away_graphs.rs`, same evidence standard.
    profile: ArchProfile::gqa_norm("baichuan"),
    facts: FACTS,
    evidence: Some("tests/alibi_graphs.rs: the 13B shape against libllama's logits"),
};
