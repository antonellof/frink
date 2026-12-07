//! `ernie4_5-moe` (ERNIE-4.5 MoE): `src/models/ernie4-5-moe.cpp` at
//! the pinned commit (sharing `load_arch_hparams` and
//! `load_arch_tensors` with `src/models/ernie4-5.cpp:8-13,49-63`).
//!
//! - **`interleave_moe_layer_step` is REQUIRED** (`ernie4-5.cpp:11`,
//!   asserted positive at `ernie4-5-moe.cpp:26`), while the tensor
//!   loader (`ernie4-5.cpp:49`) ignores the step and creates expert
//!   tensors on every layer past `n_layer_dense_lead`. Only step 1 is
//!   loadable by llama.cpp and served here; absence, 0, or > 1 is
//!   refused by `crate::moe_interleave`.
//! - **Default MoE routing**: `norm_w = true` literal (`:88`), softmax
//!   literal (`:90`), optional `ffn_exp_probs_b` (`ernie4-5.cpp:53`,
//!   `:86`), and `expert_weights_scale` is never read (`ernie4-5.cpp:8-13`).
//! - **`attn_output.bias` is loaded and never added**: `ernie4-5.cpp:45`
//!   creates `wo_b` as `TENSOR_NOT_REQUIRED` and `ernie4-5-moe.cpp:50-51`
//!   pass `NULL` as the bias to `build_attn`. A file carrying it is
//!   served with it unread (`crate::unread_tensors`, #650; frink used to
//!   refuse it as unread), and `attn_out_bias` stays `None`.
//!
//! Evidence: `tests/one_match_arm_graphs.rs`, against libllama, including
//! a fixture carrying a nonzero `attn_output.bias`.
//!
//! # Evidence notes: `ernie4_5-moe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `ernie4_5-moe`: the MoE sibling of the audited `ernie4_5`. Its
//! interleave step is a REFUSAL rather than an implementation, and
//! that is the finding, not a shortcut: llama.cpp's tensor loader
//! (ernie4-5.cpp:49) creates expert tensors for every layer past the
//! leading-dense prefix with NO step in the condition, while its
//! graph (ernie4-5-moe.cpp:64) takes the dense branch when
//! `(il + 1) % step != 0`, so a checkpoint whose interleave really
//! interleaves cannot be loaded by llama.cpp at all -- measured, on a
//! two-step fixture, as `check_tensor_dims: tensor
//! 'blk.2.ffn_gate_inp.weight' not found`. Both published ERNIE-4.5
//! MoE checkpoints carry a step of 1, which is what the golden
//! fixture pins; `moe_interleave` refuses anything else by name.

use super::facts::{ArchFacts, MoeFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        interleave_step_required: true,
        ..ArchFacts::DEFAULT.moe
    },
    tensors: TensorFacts {
        unread_layer_tensors: &["attn_output.bias"],
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["ernie4_5-moe"],
    source: "src/models/ernie4-5-moe.cpp",
    // `ernie4_5-moe` was ONE MATCH ARM in `NORM_ROPE_TRIAGED` and is
    // audited now: the step every real checkpoint carries has a
    // libllama-golden fixture (`tests/one_match_arm_graphs.rs`) and
    // any other step is refused by name (`crate::moe_interleave`).
    profile: ArchProfile::gqa_norm("ernie4_5-moe"),
    facts: FACTS,
    evidence: Some(
        "tests/one_match_arm_graphs.rs: interleave_moe_layer_step = 1 fixture against libllama's \
         logits",
    ),
};
