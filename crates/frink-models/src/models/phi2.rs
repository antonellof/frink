//! `phi2` (Phi-2): `src/models/phi2.cpp` at the pinned commit.
//!
//! - **A LayerNorm with weight and bias** at every site, and the
//!   ungated GELU FFN.
//! - **A parallel residual on every layer** (`:67,108,116-117`):
//!   attention and FFN read the same `attn_norm(x)`
//!   ([`crate::parallel_residual::PHI2`]).
//! - **REQUIRED biases** on `attn_output`, on the dense FFN's up and
//!   down, and on the LM head (`output.bias`, `:22,136`).
//!
//! Evidence: `tests/phi2_graphs.rs`, against libllama.
//!
//! # Evidence notes: `phi2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/phi2_graphs.rs: `phi2` (Phi-2, Phi-1.5). `phi2.cpp:67,108,
//! 116-117` the shared-norm parallel residual over the biased
//! LayerNorm; `:30` Q/K/V biases through `create_tensor_qkv` (split
//! or fused, both matched); `:33,36,39` REQUIRED `attn_output.bias`,
//! `ffn_down.bias`, `ffn_up.bias` (`crate::proj_bias`); `:108-114`
//! the ungated GELU; `:22,136` an `output.bias` on the LM head,
//! REQUIRED, added right after the head (`Decoder::output_bias`);
//! `rope.dimension_count = partial_rotary_factor * head_dim`, NEOX.

use super::facts::{ArchFacts, FfnFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        gelu_ungated: true,
        ..ArchFacts::DEFAULT.ffn
    },
    scaling: ScalingFacts {
        scales_query: Some("phi2.cpp:86"),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        parallel_residual: Some(&crate::parallel_residual::PHI2),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("phi2.cpp:21"),
        norm_sites: NormSites {
            function: NormFunction::LayerNormBias,
            ..NormSites::GENERIC
        },
        attn_out_bias: Some(Presence::Required),
        ffn_bias: Some((Presence::Required, false)),
        output_bias: Some(Presence::Required),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["phi2"],
    source: "src/models/phi2.cpp",
    // `phi2` (Phi-2, Phi-1.5): the shared-norm parallel residual
    // over the biased LayerNorm, Q/K/V biases, `attn_output.bias`
    // and the FFN biases, the ungated GELU, and an `output.bias` on
    // the LM head (`proj_bias::output_presence`); partial NEOX
    // rotary (tests/phi2_graphs.rs). NEOX RoPE: llama-model.cpp:2636.
    profile: ArchProfile::gqa_neox("phi2"),
    facts: FACTS,
    evidence: Some("tests/phi2_graphs.rs: a fixture against libllama's logits"),
};
