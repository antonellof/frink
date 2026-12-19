//! `qwen2` (Qwen2, Qwen2.5): `src/models/qwen2.cpp` at the pinned commit.
//!
//! Llama's body with split Q/K/V biases (loaded by presence,
//! `crate::qkv_fused`) and one row of its own: an OPTIONAL `output.bias`
//! on the LM head (`:27`, `TENSOR_NOT_REQUIRED`), added after the output
//! matmul (`crate::proj_bias`).
//!
//! Evidence: the Qwen2.5-0.5B row in `benchmarks/suite.json`, measured
//! against llama.cpp on the same host and file.
//!
//! # Evidence notes: `qwen2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Qwen2.5-0.5B.
//!
//! Listed with `llama` under the same evidence (`crate::models::llama`).

use super::facts::{ArchFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        output_bias: Some(Presence::Optional),
        ..ArchFacts::DEFAULT.tensors
    },
    topology: TopologyFacts {
        // An InternVL image (a NEOX rope is `MTMD_POS_TYPE_NORMAL`).
        // `build_inp_embd(model.tok_embd)` scales nothing; an embedding
        // row enters as it is.
        text_position_embedding_rows: Some(
            "src/models/qwen2.cpp:62; llama-graph.cpp:3021-3045; tools/mtmd/mtmd.cpp:917-933",
        ),
        ..ArchFacts::DEFAULT.topology
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen2"],
    source: "src/models/qwen2.cpp",
    profile: ArchProfile::gqa_neox("qwen2"),
    facts: FACTS,
    evidence: Some("benchmarks/suite.json: Qwen2.5-0.5B against llama.cpp"),
};
