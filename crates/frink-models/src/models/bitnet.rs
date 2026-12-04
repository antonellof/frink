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
//!
//! # Evidence notes: `bitnet`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/sub_norm_graphs.rs: `bitnet`, NEW CODE on the two norms
//! INSIDE the blocks. `bitnet.cpp:24,36` require `attn_sub_norm`
//! `{n_embd}` and `ffn_sub_norm` `{n_ff}`; `:101-106` RMS-norm the
//! attention output BEFORE `wo` (the other side of that matmul from
//! Gemma's `post_attention_norm`), and `:127-141` call `build_ffn`
//! with a NULL down projection, norm the `silu(gate) * up` product,
//! and apply `ffn_down` by hand. One graph of 155 has either tensor
//! (measured, `crate::sub_norms`). `ModelConfig::block_sub_norms` is
//! the one fact: the loader REQUIRES the pair on it, every fused
//! Metal launch refuses on it, and the arithmetic sits in the one
//! attention tail (`attn_out_to_residual_rows`) and the one dense
//! FFN row body (`frink_moe::run_expert_sub_normed`, which shares
//! its gate/up half with `run_expert` and cannot reach the fused
//! on-device SwiGLU). No `output` tensor (`:14-17,164`: the LM head
//! is `tok_embd`), `rope.scaling.type = linear` at factor 1
//! (`conversion/bitnet.py:19-20`), NEOX RoPE (llama-model.cpp:2625),
//! plain SwiGLU, `1/sqrt(head_dim)`. Its optional per-projection
//! `.scale` tensors (`:27-43`), which llama.cpp multiplies in and the
//! current converter no longer writes, are REFUSED by name
//! (`crate::weight_scales`) from a fixture that carries them and
//! whose libllama logits differ from the unscaled file's (measured).

use super::facts::{ArchFacts, NormFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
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
    // Was NEW CODE in `NEOX_ROPE_TRIAGED` on the two norms
    // INSIDE the blocks (`bitnet.cpp:24,36`), audited now on
    // `crate::sub_norms` (`tests/sub_norm_graphs.rs`). NEOX
    // RoPE: llama-model.cpp:2625.
    profile: ArchProfile::gqa_neox("bitnet"),
    facts: FACTS,
    evidence: Some("tests/sub_norm_graphs.rs: sub-norm fixtures against libllama's logits"),
};
