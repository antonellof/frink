//! `arcee` (AFM-4.5B): `src/models/arcee.cpp` at the pinned commit.
//!
//! - **Ungated ReLU-squared FFN** (`:39-40,123-128`): creates only
//!   `ffn_up` and `ffn_down` (no gate, no biases) and calls
//!   `build_ffn(..., LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il)`.
//! - Everything else (`:72-154`) is plain pre-norm RMSNorm GQA with
//!   NORM RoPE and optional tied `output.weight`.
//!
//! Evidence: `tests/ungated_ffn_graphs.rs`, against libllama.

use super::facts::{ArchFacts, FfnFacts};
use super::ModelDef;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        relu_sqr: true,
        ..ArchFacts::DEFAULT.ffn
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["arcee"],
    source: "src/models/arcee.cpp",
    facts: FACTS,
    evidence: Some("tests/ungated_ffn_graphs.rs: ungated ReLU^2 fixture against libllama's logits"),
};
