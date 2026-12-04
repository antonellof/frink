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
use crate::arch::ArchProfile;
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
    // MiniMax M2 and M3 are two DIFFERENT architectures and were wrong to
    // share one reason. Both used to refuse with "256-expert sigmoid MoE +
    // MTP"; neither clause is true. MTP: `minimax-m2.cpp` creates no
    // `nextn.*` tensor at all, and `gguf-py/gguf/constants.py`'s
    // `MODEL_ARCH.MINIMAXM2` tensor list contains no `NEXTN_*` entry, so
    // no converter can even emit MTP weights for these files. Sigmoid MoE:
    // frink HAS it (`{arch}.expert_gating_func`, `exp_probs_b`,
    // `expert_weights_scale` / `expert_weights_norm`).
    //
    // `minimax-m2` was in the catalog as "UNAUDITED, not unimplemented" --
    // plain GQA, whole-vector QK-norm, partial NEOX RoPE, a sigmoid MoE
    // with `exp_probs_b` -- and it is audited now on the fixture that had
    // evidenced the claim (tests/minimax_m2_graphs.rs). NEOX RoPE:
    // llama-model.cpp:2672.
    profile: ArchProfile::gqa_neox("minimax-m2"),
    facts: FACTS,
    evidence: Some("tests/minimax_m2_graphs.rs: fixture against libllama's logits"),
};
