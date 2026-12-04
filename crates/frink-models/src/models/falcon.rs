//! `falcon` (Falcon-7B / 40B / 180B): `src/models/falcon.cpp` at the
//! pinned commit.
//!
//! - **A LayerNorm with weight and bias** at every site, and the
//!   ungated GELU FFN.
//! - **A parallel residual on every layer**, with a per-layer second
//!   norm: `:35-36` create `attn_norm_2` OPTIONAL (40B and 180B have
//!   it, 7B does not), `:79-85` norm the layer input with it for
//!   attention when present, and `:124` hand the FFN `attn_norm(x)`
//!   either way. So a 40B layer is the two-norm parallel residual with
//!   the tensor names crossed relative to `gptneox`
//!   ([`crate::parallel_residual::FALCON`],
//!   `TensorFacts::attn_norm_2_feeds_attention`).
//! - **A fused `attn_qkv` with no bias** (`:38`).
//!
//! Evidence: `tests/falcon_graphs.rs`, against libllama.
//!
//! # Evidence notes: `falcon`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/falcon_graphs.rs: `falcon` (Falcon-7B / 40B / 180B).
//! `falcon.cpp:71-74,124-135` the shared-norm parallel residual over
//! the biased LayerNorm; `:35-36,79-85` the OPTIONAL `attn_norm_2`
//! that Falcon-40B carries, which norms the layer input FOR
//! ATTENTION while `attn_norm` keeps feeding the FFN -- the two-norm
//! arm with the names crossed (`norm_sites::
//! ATTN_NORM_2_FEEDS_ATTENTION`, per layer); `:38` a fused
//! `attn_qkv` with no bias, multi-query at 7B; `:127-131` the
//! ungated GELU with no biases; NEOX over the whole head; `output`
//! optional. Both shapes matched.

use super::facts::{ArchFacts, FfnFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::qkv_fused::QkvTensors;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        gelu_ungated: true,
        ..ArchFacts::DEFAULT.ffn
    },
    topology: TopologyFacts {
        parallel_residual: Some(&crate::parallel_residual::FALCON),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            function: NormFunction::LayerNormBias,
            ..NormSites::GENERIC
        },
        qkv_tensors: QkvTensors::Fused(None),
        attn_norm_2_feeds_attention: true,
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["falcon"],
    source: "src/models/falcon.cpp",
    // `falcon` (Falcon-7B / 40B / 180B): the shared-norm parallel
    // residual at 7B and the two-norm one at 40B, whose second norm
    // is `attn_norm_2` FOR ATTENTION (`norm_sites::
    // ATTN_NORM_2_FEEDS_ATTENTION`), over the biased LayerNorm, a
    // fused `attn_qkv` with no bias, the ungated GELU FFN
    // (tests/falcon_graphs.rs). NEOX RoPE: llama-model.cpp:2651.
    profile: ArchProfile::gqa_neox("falcon"),
    facts: FACTS,
    evidence: Some("tests/falcon_graphs.rs: the 7B and 40B shapes against libllama's logits"),
};
