//! `bitnet` (BitNet b1.58): `src/models/bitnet.cpp` at the pinned
//! commit.
//!
//! - **Two inner norms per block** (`:24,32`, applied at `:86` and
//!   `:120`): `attn_sub_norm` before `wo` and `ffn_sub_norm` before
//!   `ffn_down`, both REQUIRED (`crate::sub_norms`).
//! - **Split, unbiased Q/K/V** (`:26-28`), created by name rather than
//!   through `create_tensor_qkv` (`crate::qkv_fused`).
//! - **The head is `token_embd`** (`:15,148`): no `output` tensor is
//!   created at all, and a file carrying one is refused (#670). The row's
//!   citation string predates the pin's line numbers and is kept as the
//!   refusal text states it.
//! - The per-tensor scale companions its converter can write are refused
//!   by name (`crate::weight_scales`).
//!
//! Evidence: `tests/sub_norm_graphs.rs`, against libllama.

use super::facts::{ArchFacts, NormFacts, TensorFacts};
use super::ModelDef;
use crate::qkv_fused::QkvTensors;
use crate::required_tensors::OutputHead;

pub const FACTS: ArchFacts = ArchFacts {
    norm: NormFacts {
        block_sub_norms: true,
        ..ArchFacts::DEFAULT.norm
    },
    tensors: TensorFacts {
        qkv_tensors: QkvTensors::SplitUnbiased,
        output_head: OutputHead::TiedOnly("bitnet.cpp:15,164"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["bitnet"],
    source: "src/models/bitnet.cpp",
    facts: FACTS,
    evidence: Some("tests/sub_norm_graphs.rs: sub-norm fixtures against libllama's logits"),
};
