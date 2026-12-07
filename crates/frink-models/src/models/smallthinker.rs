//! `smallthinker` (SmallThinker): `src/models/smallthinker.cpp` at the
//! pinned commit.
//!
//! - **SWA when the file declares a window, at 4096 whatever it says**
//!   (`:4-8`: the value read is a flag, then overwritten), period 4,
//!   the full layer FIRST, base and scale seeded from the model's
//!   ([`swa_window_override`]).
//! - **No RoPE on the first layer of each four, with a window only**
//!   (`:16-18,108-109`): without one the step is `n_layer`, i.e. every
//!   layer rotates ([`rope_layers`]).
//! - **The router reads the raw layer input** (`:111,151-161`) and the
//!   FFN is the gated ReLU (`:158`, `ggml_reglu_split`).
//!
//! Evidence: `tests/router_input_graphs.rs`, against libllama.
//!
//! # Evidence notes: `smallthinker`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/router_input_graphs.rs: `smallthinker`, NEW CODE on the
//! ROUTER OPERAND -- `smallthinker.cpp:111` computes the router
//! logits from `inpL`, the raw layer input before `attn_norm` and
//! before attention, and `:151-161` passes them into `build_moe_ffn`
//! as a precomputed `probs` with a NULL `ffn_gate_inp`. Four graphs
//! of 155 pass `probs_in` (measured, `crate::router_input`); this is
//! the only one on the generic path whose operand is not the normed
//! FFN input the experts read. `RouterInput::RawLayerInput`, captured
//! in ONE function (`Decoder::router_operand`) where each host body
//! applies `attn_norm`; the GPU router paths refuse it through
//! `gpu_router_matches_host_routing`. Its experts are `LLM_FFN_RELU`
//! (`:158`) with a REAL gate -- `ggml_reglu_split`, `relu(gate) *
//! up`, `FfnActivation::Reglu` -- which is NOT `arcee`'s ungated
//! `relu(up)^2`; the one graph that passes it (`uses_reglu`). `:8`
//! pins `n_swa = 4096` over whatever window the file declares
//! (`swa_window_override`; libllama's logits are byte-identical for
//! a declared 3 and a declared 4096, measured). NoPE on `il % 4 ==
//! 0` from the `n_no_rope_layer_step` default (`crate::rope_layers`),
//! everything rotated without a window (`:18`). Sigmoid or softmax
//! gating from `expert_gating_func` (`conversion/smallthinker.py:
//! 27-30`), `norm_w = true` literal, no shared expert, NEOX RoPE.
//! Three fixtures: the window-declared shape, the no-window shape,
//! and a hand-written `sliding_window_pattern = 2` with
//! `rope.freq_base_swa` that pins the SWA period reading the key
//! while the NoPE step stays the literal 4.

use super::facts::{ArchFacts, FfnFacts, HparamRules, MoeFacts, SwaFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::{SwaPattern, SwaWindowOverride, SMALLTHINKER_PINNED_WINDOW};
use crate::rope_layers::{NoRopePhase, RopeLayers, LLAMA_CPP_DEFAULT_NO_ROPE_STEP};
use crate::router_input::RouterInput;
use crate::swa_layers::PatternKeyRead;

/// `smallthinker.cpp:8`: a declared window is replaced by 4096.
pub fn swa_window_override(_arch: &str, _block_count: usize) -> SwaWindowOverride {
    SwaWindowOverride::Pin(SMALLTHINKER_PINNED_WINDOW)
}

/// `smallthinker.cpp:16-18,108-109`: with a window, the default step
/// skips `il % 4 == 0`; without one (or with exactly four layers, where
/// the step and `n_layer` coincide) every layer rotates.
pub fn rope_layers(_arch: &str, n_layers: usize, has_window: bool, _dense: usize) -> RopeLayers {
    if has_window && n_layers != LLAMA_CPP_DEFAULT_NO_ROPE_STEP {
        crate::rope_layers::default_no_rope_every(NoRopePhase::FirstOfPeriod)
    } else {
        RopeLayers::All
    }
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        router_input: RouterInput::RawLayerInput,
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: true,
        }),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    ffn: FfnFacts {
        reglu: true,
        ..ArchFacts::DEFAULT.ffn
    },
    rules: HparamRules {
        swa_window_override,
        rope_layers,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["smallthinker"],
    source: "src/models/smallthinker.cpp",
    // Was NEW CODE in `NEOX_ROPE_TRIAGED` on the router
    // operand (`smallthinker.cpp:111`), audited now on
    // `crate::router_input` (`tests/router_input_graphs.rs`).
    // NEOX RoPE: llama-model.cpp puts LLM_ARCH_SMALLTHINKER in
    // the `LLAMA_ROPE_TYPE_NEOX` group, which
    // `tests/rope_layout.rs` pins.
    profile: ArchProfile::gqa_neox("smallthinker"),
    facts: FACTS,
    evidence: Some("tests/router_input_graphs.rs: fixtures against libllama's logits"),
};
