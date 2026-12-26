//! `phimoe` (Phi-3.5-MoE): `src/models/phimoe.cpp` at the pinned commit.
//!
//! - **An RMSNorm with a learned weight AND bias** at every site, all
//!   REQUIRED (`:20-21,28-29,35-36`), on `phi3`'s graph, which passes
//!   the bias to `build_norm(.., LLM_NORM_RMS, ..)`. The one such graph:
//!   `grep -B3 LLM_NORM_RMS src/models/*.cpp | grep norm_b` is `phi3`
//!   (this graph), `chameleon` (passes NULL), and graphs on other
//!   engines. [`crate::norm::NormOp::RmsBias`].
//! - **REQUIRED biases** on `attn_output` (`:33`) and on the LM head,
//!   `output.bias` (`:23`).
//! - **No window**, whatever the file says. `:3-10` read no window key,
//!   so `swa_type` stays NONE and the key `conversion/phi.py:171` writes
//!   for every export is dead metadata: libllama reports `n_swa = 0` for
//!   a file declaring one ([`swa_window_override`]).
//!
//! Evidence: `tests/phimoe_graphs.rs`, against libllama.
//!
//! # Evidence notes: `phimoe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/phimoe_graphs.rs: `phimoe` (Phi-3.5-MoE-instruct). `phi3`'s
//! graph (`models.h:632`) on `phimoe.cpp`'s tensors: the RMSNorm with
//! a bias at every site (`:20-21,28-29,35-36`, `NormOp::RmsBias`),
//! Q/K/V biases through `create_tensor_qkv`, `attn_output.bias` and
//! `output.bias` REQUIRED (`crate::proj_bias`), softmax top-2
//! routing renormalised (`phi3.cpp:153-163`), LongRoPE's
//! `rope_factors_long` / `_short` pair with `rope.scaling.attn_factor`,
//! NEOX. `phimoe.cpp:3-10` read no window key, so the
//! `attention.sliding_window` every export writes is dead metadata
//! (`swa_window_override`, the `phi3` answer; libllama `n_swa = 0`,
//! measured).

use super::facts::{ArchFacts, HparamRules, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaWindowOverride;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::proj_bias::Presence;

/// `phimoe.cpp:3-10`: the file's window is never read.
pub fn swa_window_override(_arch: &str, _block_count: usize) -> SwaWindowOverride {
    SwaWindowOverride::Drop
}

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("phimoe.cpp:22"),
        norm_sites: NormSites {
            function: NormFunction::RmsBias,
            ..NormSites::GENERIC
        },
        attn_out_bias: Some(Presence::Required),
        output_bias: Some(Presence::Required),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        swa_window_override,
        ..HparamRules::LEGACY
    },
    scaling: ScalingFacts {
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::LongRopePair,
            "phimoe.cpp:43-44; phi3.cpp:97-114",
        ),
        scales_query: Some("phi3.cpp:112"),
        ..ArchFacts::DEFAULT.scaling
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["phimoe"],
    source: "src/models/phimoe.cpp",
    // `phimoe` (Phi-3.5-MoE): `phi3`'s graph on routed experts with
    // the biased RMSNorm (`BIASED_RMS_NORM`), `attn_output.bias`
    // and `output.bias` (`crate::proj_bias`), LongRoPE, its window
    // key dead metadata as `phi3`'s (tests/phimoe_graphs.rs). NEOX
    // RoPE: llama-model.cpp:2638.
    profile: ArchProfile::gqa_neox("phimoe"),
    facts: FACTS,
    evidence: Some("tests/phimoe_graphs.rs: a fixture against libllama's logits"),
};
