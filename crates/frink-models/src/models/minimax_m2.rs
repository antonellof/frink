//! `minimax-m2` (MiniMax-M2): `src/models/minimax-m2.cpp` at the pinned
//! commit.
//!
//! - **REQUIRED `output.weight`** (`:21`, flag `0`).
//! - Everything else is read from the file and the catalog row: plain
//!   GQA with one RMSNorm over the whole Q projection and one over K,
//!   partial NEOX RoPE, and one SiLU MoE on every layer with
//!   `exp_probs_b`, `norm_w = true` and the gating function from the key.
//!
//! Evidence: `tests/minimax_m2_graphs.rs`, against libllama.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::required_tensors::OutputHead;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        output_head: OutputHead::Required("minimax-m2.cpp:21"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["minimax-m2"],
    source: "src/models/minimax-m2.cpp",
    facts: FACTS,
    evidence: Some("tests/minimax_m2_graphs.rs: fixture against libllama's logits"),
};
