//! `llama`: `src/models/llama.cpp` at the pinned commit.
//!
//! The generic decoder IS this graph, so almost every fact is the
//! default. What the file adds is the two OPTIONAL bias groups its
//! tensor loader creates: `attn_output.bias` (`llama.cpp:57`) and the
//! dense FFN's `ffn_{gate,down,up}.bias` (`:75-77`), applied by
//! `build_attn` (`:170`) and `build_ffn` (`:190-192`).
//!
//! `llama-embed` is not here: it has its own catalog row, and
//! `super::llama_embed` reads its files under this name
//! (`capability::canonical_architecture`), so this definition loads them.
//!
//! # Evidence notes: `llama`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! TinyLlama, Mistral, Mixtral, SmolLM2, Llama-3.x all tag llama.
//!
//! Bench rows in benchmarks/suite.json, measured against llama.cpp
//! on the same host and file.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, true)),
        ..ArchFacts::DEFAULT.tensors
    },
    scaling: ScalingFacts {
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::ByScalingType,
            "llama.cpp:61-67,140-153",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        // A Pixtral 12B image (`mtmd.cpp:917-933`: a NORM rope is
        // `MTMD_POS_TYPE_NORMAL`). `build_inp_embd(model.tok_embd)`
        // (`llama.cpp:108`) scales nothing; an embedding row enters as
        // it is.
        text_position_embedding_rows: Some(
            "src/models/llama.cpp:108; llama-graph.cpp:3021-3045; tools/mtmd/mtmd.cpp:917-933",
        ),
        ..ArchFacts::DEFAULT.topology
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["llama"],
    source: "src/models/llama.cpp",
    profile: ArchProfile::gqa_norm("llama"),
    facts: FACTS,
    evidence: Some(
        "benchmarks/suite.json rows measured against llama.cpp on the same host and file \
         (TinyLlama, Mistral, Mixtral, SmolLM2, Llama-3.x all tag llama)",
    ),
};
