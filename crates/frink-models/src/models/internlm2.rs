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
//!
//! # Evidence notes: `internlm2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/fixture_away_graphs.rs: architectures that were triaged
//! FIXTURE-AWAY -- frink already built their graph, and only the
//! evidence was missing. Same standard as the rows above: a synthetic
//! fixture from `scripts/make_<arch>_fixture.py` whose golden values
//! come from llama.cpp's own graph via libllama, compared on prefill,
//! decode and continuous batching, with a sabotage test per row
//! proving the fixture can SEE the fact its architecture turns on.
//!
//! Each was checked, against the C, on the six things this repo has
//! lost at least once: RoPE variant, SWA pattern and phase,
//! `attention_scale`, the two post-norm slots, and QK-norm ordering.
//!
//! `internlm2` (internlm2.cpp:3-11,25-33,59-122): plain llama, NORM
//! RoPE, `1/sqrt(head_dim)` scale, no post-norms, no QK-norm, no SWA.
//! Its fixture carries the OPTIONAL q/k/v projection biases real
//! InternLM2 exports ship.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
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
    // Was FIXTURE-AWAY in `NORM_ROPE_TRIAGED` and now has the fixture:
    // `tests/fixture_away_graphs.rs`, same evidence standard.
    profile: ArchProfile::gqa_norm("internlm2"),
    facts: FACTS,
    evidence: Some("tests/fixture_away_graphs.rs: fixture against libllama's logits"),
};
