//! `lfm2` (LFM2-350M / 700M / 1.2B / 2.6B): `src/models/lfm2.cpp` at the
//! pinned commit.
//!
//! - **Short-convolution layers where `head_count_kv == 0`** (`:15`,
//!   `is_recr`), attention elsewhere (`crate::shortconv`,
//!   [`crate::layer_shapes::LFM2_SHAPES`]).
//! - **The output norm is stored as `token_embd_norm`**
//!   (`LLM_TENSOR_OUTPUT_NORM_LFM2`, created at `:51`, applied after the
//!   last layer at `:246`); nothing norms the embeddings.
//! - Per-head QK-norm and NEOX RoPE come from the catalog row.
//!
//! Evidence: `tests/lfm2_graphs.rs`, against libllama.

use super::facts::{ArchFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::norm_sites::{NormSites, StoredNorm};

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::LFM2_SHAPES),
        shortconv: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            output: Some(StoredNorm::required(&["token_embd_norm"])),
            ..NormSites::GENERIC
        },
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["lfm2"],
    source: "src/models/lfm2.cpp",
    facts: FACTS,
    evidence: Some("tests/lfm2_graphs.rs: fixtures against libllama's logits"),
};
