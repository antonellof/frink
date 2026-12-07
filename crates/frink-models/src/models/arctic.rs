//! `arctic` (Snowflake Arctic): `src/models/arctic.cpp` at the pinned
//! commit.
//!
//! - **A dense SiLU FFN summed with the routed experts on every layer**
//!   (`:38-42,118-154`): `ffn_gate` / `ffn_up` / `ffn_down` are REQUIRED
//!   and sized `{n_embd, n_embd}`; the dense branch reads
//!   `ffn_norm(ffn_inp)` and its output is summed with the routed branch
//!   with no scale (`crate::parallel_dense_ffn::ARCTIC`).
//! - **Router and routed experts read the normed layer input**
//!   (`:45,135-152`): `ffn_norm_exps(inpSA)` is REQUIRED and feeds both
//!   `ffn_gate_inp` and the routed experts (`RouterInput::NormedLayerInput`).
//! - **Default MoE routing**: `norm_w = true` literal (`:148`), softmax
//!   gating literal (`:150`), and `expert_weights_scale` is never read in
//!   `load_arch_hparams` (`:3-14`).
//!
//! Evidence: `tests/parallel_dense_ffn_graphs.rs`, against libllama.
//!
//! # Evidence notes: `arctic`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/parallel_dense_ffn_graphs.rs: a dense SiLU FFN sized
//! `{n_embd, n_embd}` on EVERY layer (`arctic.cpp:38-42`) summed with
//! the routed experts (`:154`), and the routed branch -- router and
//! experts -- reading `ffn_norm_exps(inpSA)`, the layer INPUT under
//! a second norm (`:45,135-152`), while the dense half reads
//! `ffn_norm(ffn_inp)` (`:118-132`). `crate::parallel_dense_ffn`
//! (two rows, `grok` the other) and `RouterInput::NormedLayerInput`
//! (one row). `norm_w = true` literal, softmax,
//! `expert_weights_scale` read by nothing (`:3-14`; a second fixture
//! declares it and libllama's logits are byte-identical). NORM RoPE
//! (llama-model.cpp:2588). Every fused Metal MoE launch refuses the
//! model (shared experts on every layer, a non-default router
//! operand).

use super::facts::{ArchFacts, MoeFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::router_input::RouterInput;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        router_input: RouterInput::NormedLayerInput,
        ..ArchFacts::DEFAULT.moe
    },
    tensors: TensorFacts {
        parallel_dense: Some(&crate::parallel_dense_ffn::ARCTIC),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["arctic"],
    source: "src/models/arctic.cpp",
    // `arctic` was NEW CODE in `NORM_ROPE_TRIAGED` on the parallel
    // dense + MoE layer, audited now (`crate::parallel_dense_ffn`,
    // `RouterInput::NormedLayerInput`, tests/parallel_dense_ffn_graphs.rs).
    // NORM RoPE: llama-model.cpp:2588.
    profile: ArchProfile::gqa_norm("arctic"),
    facts: FACTS,
    evidence: Some(
        "tests/parallel_dense_ffn_graphs.rs: parallel dense FFN and NormedLayerInput fixtures \
         against libllama's logits",
    ),
};
