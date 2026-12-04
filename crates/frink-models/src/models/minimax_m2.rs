//! `minimax-m2` (MiniMax-M2): `src/models/minimax-m2.cpp` at the pinned
//! commit.
//!
//! - **REQUIRED `output.weight`** (`:21`, flag `0`).
//! - Everything else is read from the file and the catalog row: plain
//!   GQA with one RMSNorm over the whole Q projection and one over K,
//!   partial NEOX RoPE, and one SiLU MoE on every layer with
//!   `exp_probs_b`, `norm_w = true` and the gating function from the key.
//!
//! Evidence: `tests/minimax_m2_graphs.rs`, against libllama.
//!
//! # Evidence notes: `minimax-m2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/minimax_m2_graphs.rs: `minimax-m2` (MiniMax-M2, 230B MoE).
//! `minimax-m2.cpp:26,30-31,96-106,131-141`: plain GQA, ONE RMSNorm
//! over the whole Q projection and one over K (`attn_q_norm` is
//! `n_embd_head_k * n_head` wide), partial NEOX RoPE (`n_rot 64` of
//! `head_dim 128`), one SiLU MoE on every layer with `exp_probs_b`,
//! `norm_w = true` and the gating function from the key (SIGMOID on
//! every real export; the default aborts upstream). No dense layer,
//! no shared expert, no biases; `expert_weights_scale` is never read
//! by its hparams. Its refusal had said "a fixture away" for a week
//! while the fixture sat in `tests/fixtures/`.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::required_tensors::OutputHead;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        output_head: OutputHead::Required("minimax-m2.cpp:21"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["minimax-m2"],
    source: "src/models/minimax-m2.cpp",
    facts: FACTS,
    evidence: Some("tests/minimax_m2_graphs.rs: fixture against libllama's logits"),
};
