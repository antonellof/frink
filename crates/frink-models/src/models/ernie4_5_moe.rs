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
//! - Note (not changed by this refactor): `ernie4-5.cpp:45` also
//!   creates `wo_b` as `TENSOR_NOT_REQUIRED` while
//!   `ernie4-5-moe.cpp:51` passes `NULL` to `build_attn`; frink leaves
//!   `attn_out_bias: None` here, matching the legacy table.
//!
//! Evidence: `tests/one_match_arm_graphs.rs`, against libllama.

use super::facts::{ArchFacts, MoeFacts};
use super::ModelDef;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        interleave_step_required: true,
        ..ArchFacts::DEFAULT.moe
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["ernie4_5-moe"],
    source: "src/models/ernie4-5-moe.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/one_match_arm_graphs.rs: interleave_moe_layer_step = 1 fixture against libllama's \
         logits",
    ),
};
