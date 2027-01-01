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
//!
//! # Evidence notes: `falcon-h1`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/falcon_h1_graphs.rs: `falcon-h1` (Falcon-H1 0.5B to 34B).
//! Attention and the Mamba-2 block IN PARALLEL on every layer, both
//! reading `attn_norm(x)`, summed before the one residual add
//! (`falcon-h1.cpp:137-161`); NEOX RoPE; `ssm_norm` optional (`:70`);
//! `attn_output.bias` created and never read (`:76,154`,
//! `crate::unread_tensors`); `ffn_norm` under the two-argument
//! `LLM_TN` spelling (`:80`, no `.weight`). Every multiplier is folded
//! into the weights by the converter. Three fixtures: plain, without
//! `ssm_norm`, a separate `output.weight`.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind};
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
        beside_attention: crate::beside_attention::BesideAttention::Mamba2,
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
    // Falcon-H1 (`falcon-h1`: 0.5B / 1.5B / 3B / 7B / 34B): attention
    // AND the Mamba-2 block on EVERY layer, in parallel on the same
    // `attn_norm` output, summed before the residual
    // (`falcon-h1.cpp:137-161`; `crate::mamba2::
    // parallel_with_attention`, `ModelConfig::parallel_ssm`). NEOX
    // RoPE (llama-model.cpp:2615). Audited on
    // tests/falcon_h1_graphs.rs.
    profile: ArchProfile::gqa_neox("falcon-h1")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid),
    facts: FACTS,
    evidence: Some("tests/falcon_h1_graphs.rs: three fixtures against libllama's logits"),
};
