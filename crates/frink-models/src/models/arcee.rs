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
//!
//! # Evidence notes: `arcee`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/ungated_ffn_graphs.rs: Arcee AFM, NEW CODE on ONE fact --
//! the FFN has no gate. `arcee.cpp:39-40` creates `ffn_up` and
//! `ffn_down` only, and `:123-128` is `build_ffn` with a NULL gate,
//! `LLM_FFN_RELU_SQR` and `LLM_FFN_SEQ`: `down(relu(up(x))^2)`.
//! frink spells that as `FfnActivation::ReluSqr`, which the loader
//! serves by ALIASING the expert's gate to its up matrix and
//! `frink_moe::GluAct::ReluSqr` (reads `up` alone), so the gated
//! struct and every gated path are untouched and `relu(up)^2` is
//! what they compute; the dense hot paths skip the aliased matmul.
//! (`GluAct::Reglu`, `relu(gate) * up`, served it until
//! `smallthinker` needed that op on a REAL gate; see `uses_reglu`.)
//! No fused device kernel spells it, so `fused_kernel_gelu_flag`
//! returns `None` and `metal_can_serve_model` keeps the model off
//! the stacks -- which replaced six `gelu = !is_swiglu()` sites
//! that would have run a third activation as GELU. Everything else
//! is `llama` (:6 says so): NORM RoPE (llama-model.cpp:2600),
//! optional `output.weight` with a tied fallback (:20-25),
//! `n_embd_head == n_rot` asserted (:51-52). The same FFN is in
//! `plm`, `nemotron`, `jais2` and `nemotron-h`, each of which refuses
//! for something else; see `uses_relu_sqr`.

use super::facts::{ArchFacts, FfnFacts, ScalingFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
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
    // `arcee` was NEW CODE in `NORM_ROPE_TRIAGED` on the ungated
    // ReLU-squared FFN, which `FfnActivation::ReluSqr` implements
    // (`tests/ungated_ffn_graphs.rs`). NORM RoPE: LLM_ARCH_ARCEE is
    // in the consecutive-pairs group (llama-model.cpp:2600).
    profile: ArchProfile::gqa_norm("arcee"),
    facts: FACTS,
    evidence: Some("tests/ungated_ffn_graphs.rs: ungated ReLU^2 fixture against libllama's logits"),
};
