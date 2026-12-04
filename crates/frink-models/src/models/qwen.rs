//! `qwen` (Qwen-1, `QWenLMHeadModel`): `src/models/qwen.cpp` at the
//! pinned commit. Not `qwen2` and not `qwen3`.
//!
//! - **`feed_forward_length` counts gate and up together.** HF's
//!   `QWenMLP` sets `ff_dim_in = config.intermediate_size // 2`;
//!   `conversion/qwen.py`'s `QwenModel` writes `intermediate_size`
//!   through unchanged (`conversion/base.py:1206`); and `qwen.cpp:33-35`
//!   therefore creates `ffn_gate`, `ffn_up` and `ffn_down` at `n_ff / 2`.
//!   frink loads the dense FFN by tensor name, so the forward pass never
//!   depended on this; what it fixes is `expert_ffn_dim`, which every
//!   memory estimate and `frink inspect-plan` row prices the FFN from
//!   (`the_declared_ffn_width_matches_the_matrices_that_load`,
//!   `tests/one_match_arm_graphs.rs`).
//! - The fused `attn_qkv` carries a bias created REQUIRED (`:27-28`,
//!   flag `0`): a file without it is refused, as libllama refuses it
//!   (#447).
//!
//! Evidence: `tests/one_match_arm_graphs.rs`, against libllama.
//!
//! # Evidence notes: `qwen`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `qwen` is Qwen-1 (`QWenLMHeadModel`), not qwen2/qwen3. Its
//! `attn_qkv.bias` is REQUIRED (qwen.cpp:28, flag `0`), which is
//! stronger than chatglm's optional one, and it needed a SECOND arm
//! the chatglm verdict did not name: qwen.cpp:33-35 sizes every FFN
//! matrix at `n_ff / 2`, because Qwen-1's `intermediate_size` counts
//! gate and up together. See `FFN_LENGTH_COUNTS_GATE_AND_UP` in
//! loader.rs.

use super::facts::{ArchFacts, FfnFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::proj_bias::Presence;
use crate::qkv_fused::QkvTensors;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        length_counts_gate_and_up: true,
        ..ArchFacts::DEFAULT.ffn
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("qwen.cpp:20"),
        qkv_tensors: QkvTensors::Fused(Some(Presence::Required)),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen"],
    source: "src/models/qwen.cpp",
    // Was a `DedicatedOnly` bias refusal, not an unaudited row:
    // its only dropped bias was the FUSED `attn_qkv.bias`, which
    // `crate::qkv_fused` applies now. Qwen-1 only; qwen2 and
    // later store the split spelling and were already audited.
    profile: ArchProfile::gqa_neox("qwen"),
    facts: FACTS,
    evidence: Some("tests/one_match_arm_graphs.rs: a fixture against libllama's logits"),
};
