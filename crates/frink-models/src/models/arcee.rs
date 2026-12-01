//! `arcee` (AFM-4.5B): `src/models/arcee.cpp` at the pinned commit.
//!
//! - **Ungated ReLU-squared FFN** (`:39-40,123-128`): creates only
//!   `ffn_up` and `ffn_down` (no gate, no biases) and calls
//!   `build_ffn(..., LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il)`.
//! - **RoPE `rope_freqs.weight` applied** (`:37,80,87,93`).
//! - Everything else (`:72-154`) is plain pre-norm RMSNorm GQA with
//!   NORM RoPE and optional tied `output.weight`.
//!
//! Evidence: `tests/ungated_ffn_graphs.rs`, against libllama.

use super::facts::{ArchFacts, FfnFacts, ScalingFacts};
use super::ModelDef;
use crate::rope_factors::{FactorTensors, RopeFactors};

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        relu_sqr: true,
        ..ArchFacts::DEFAULT.ffn
    },
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(FactorTensors::Freqs, "arcee.cpp:37,80,87,93"),
        ..ArchFacts::DEFAULT.scaling
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["arcee"],
    source: "src/models/arcee.cpp",
    facts: FACTS,
    evidence: Some("tests/ungated_ffn_graphs.rs: ungated ReLU^2 fixture against libllama's logits"),
};
