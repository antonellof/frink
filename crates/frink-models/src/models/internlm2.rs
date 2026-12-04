//! `internlm2` (InternLM2): `src/models/internlm2.cpp` at the pinned
//! commit.
//!
//! - **REQUIRED `output.weight`** (`:20`, flag `0`).
//! - Everything else is the plain pre-norm llama graph: RMSNorm, NORM
//!   RoPE, `1/sqrt(head_dim)`, SwiGLU, no post-norms, no QK-norm, no
//!   window. The optional Q/K/V biases real exports ship are read through
//!   `create_tensor_qkv`'s helper, as for every split-QKV graph.
//!
//! Evidence: `tests/fixture_away_graphs.rs`, against libllama.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::required_tensors::OutputHead;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        output_head: OutputHead::Required("internlm2.cpp:20"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["internlm2"],
    source: "src/models/internlm2.cpp",
    facts: FACTS,
    evidence: Some("tests/fixture_away_graphs.rs: fixture against libllama's logits"),
};
