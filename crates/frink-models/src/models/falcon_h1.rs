//! `falcon-h1` (Falcon-H1 0.5B to 34B): `src/models/falcon-h1.cpp` at
//! the pinned commit.
//!
//! - **Attention and the Mamba-2 block in parallel on every layer**
//!   (`:150-166`): both read `attn_norm(x)` and are summed before the one
//!   residual add (`ModelConfig::parallel_ssm`, `crate::mamba2`).
//! - **`attn_output.bias` created and never read** (`:91`, and
//!   `build_attn` gets `NULL` for `wo_b`), so a file carrying it loads
//!   with it ignored (`crate::unread_tensors`).
//! - **`rope_freqs.weight` created and never applied** (`:97`).
//! - NEOX RoPE comes from the catalog row; every multiplier is folded
//!   into the weights by the converter.
//!
//! Evidence: `tests/falcon_h1_graphs.rs`, against libllama.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::rope_factors::{FactorTensors, RopeFactors};

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Unread(
            FactorTensors::Freqs,
            "falcon-h1.cpp:97 creates, :142-145 pass nullptr",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        parallel_ssm: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        unread_layer_tensors: &["attn_output.bias"],
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["falcon-h1"],
    source: "src/models/falcon-h1.cpp",
    facts: FACTS,
    evidence: Some("tests/falcon_h1_graphs.rs: three fixtures against libllama's logits"),
};
