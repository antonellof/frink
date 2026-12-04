//! `cohere2moe` (Command A MoE): `src/models/cohere2moe.cpp` at the
//! pinned commit. `cohere2`'s graph with a routed FFN:
//!
//! - **The norm function from the file** (`:4-11,166`): RMSNorm when
//!   `attention.layer_norm_rms_epsilon` is present and nonzero, else the
//!   weighted LayerNorm.
//! - **Standard SWA, period 4, the full layer FIRST**
//!   (`load_swa_pattern(ml, 4, true)`, `:28`), the window REQUIRED
//!   (`:13`), base and scale seeded from the model's (`:30-32`).
//! - **RoPE on the sliding layers and the leading dense ones**
//!   (`:177-179,192`, [`rope_layers`]).
//! - **Routing read from the file**: `expert_weights_norm`,
//!   `expert_weights_scale` and `expert_gating_func` (`:19-21`), SIGMOID
//!   when the gating key is absent (`:23-25`); the shared expert's sum
//!   scaled by `0.5` (`:248-260`).
//! - **NextN blocks** (`:131`), subtracted from the layer count.
//! - The shared-norm parallel residual (`:222-266`) and `logit_scale`
//!   REQUIRED and multiplied (`:14`).
//!
//! - **Two refusals no table states** (#464):
//!   `leading_dense_block_count` is REQUIRED (`:15`,
//!   `HparamRules::required_keys`), and `:4-9` throw ([`load_checks`])
//!   `missing Cohere2 MoE norm epsilon` when neither
//!   `attention.layer_norm_epsilon` nor `attention.layer_norm_rms_epsilon`
//!   is present.
//!
//! Evidence: `tests/cohere2moe_graphs.rs`, against libllama.
//!
//! # Evidence notes: `cohere2moe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/cohere2moe_graphs.rs: `cohere2moe` (Cohere2 MoE, the 49-layer
//! 30B-A3B), the `cohere2` graph -- the shared-norm parallel
//! residual, a REQUIRED window and `logit_scale`, NORM RoPE -- with
//! routed experts on three rows: a layer rotates when it slides OR
//! sits in the dense prefix (`cohere2moe.cpp:177-179,192`,
//! `RopeLayers::SlidingOrLeadingDense`); `(moe_out + shexp) * 0.5`
//! on a layer with a shared expert (`:248-260`,
//! `parallel_dense_ffn::SHARED_EXPERT_SUM_SCALE`); the norm FUNCTION
//! from which epsilon key the file carries (`:4-11,166`,
//! `norm::NORM_BY_RMS_EPS_KEY`: LayerNorm for every real export, RMS
//! under a nonzero `layer_norm_rms_epsilon`). Sigmoid when the gating
//! key is absent, `expert_weights_norm` / `_scale` read, the
//! per-layer window array, an MTP block skipped. Four fixtures:
//! LayerNorm, RMS, the MTP block (libllama byte-identical to the
//! trunk's golden), softmax with `norm_w = true`.

use super::facts::{
    ArchFacts, HparamRules, MoeFacts, NormFacts, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts,
};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::rope_layers::RopeLayers;
use crate::scalar_multipliers::MultiplierSupport;
use crate::swa_layers::PatternKeyRead;
use frink_gguf::TensorSource;

/// `cohere2moe.cpp:192`: `is_swa(il) || il < n_layer_dense_lead`. The
/// window is REQUIRED, so there always is one.
pub fn rope_layers(
    _arch: &str,
    _n_layers: usize,
    _has_window: bool,
    n_dense_lead: usize,
) -> RopeLayers {
    RopeLayers::SlidingOrLeadingDense { n_dense_lead }
}

/// The throws in `cohere2moe.cpp`'s `load_arch_hparams` that no table
/// states. `None` loads.
pub fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    if file
        .metadata(&key("attention.layer_norm_epsilon"))
        .is_none()
        && file
            .metadata(&key("attention.layer_norm_rms_epsilon"))
            .is_none()
    {
        return Some(format!(
            "neither `{}` nor `{}` is present; cohere2moe.cpp:4-9 throws `missing Cohere2 MoE \
             norm epsilon` on such a file",
            key("attention.layer_norm_epsilon"),
            key("attention.layer_norm_rms_epsilon")
        ));
    }
    None
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        sigmoid_by_default: true,
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: true,
        }),
        window_required: Some("cohere2moe.cpp:13"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    norm: NormFacts {
        norm_by_rms_eps_key: true,
        ..ArchFacts::DEFAULT.norm
    },
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::COHERE2,
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        parallel_residual: Some(&crate::parallel_residual::COHERE2MOE),
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            function: NormFunction::LayerNorm,
            ..NormSites::GENERIC
        },
        shared_expert_sum_scale: Some(0.5),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers,
        load_checks,
        required_keys: &[("leading_dense_block_count", "cohere2moe.cpp:15")],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["cohere2moe"],
    source: "src/models/cohere2moe.cpp",
    // The parallel residual `x + attn(norm(x)) + ffn(norm(x))` is
    // SERVED (`crate::parallel_residual`), and every row that was
    // refused for it is audited now: `gptneox`, `plamo`
    // (tests/parallel_residual_graphs.rs), `command-r`
    // (tests/command_r_graphs.rs), `falcon` (tests/falcon_graphs.rs),
    // `phi2` (tests/phi2_graphs.rs), `cohere2`
    // (tests/cohere2_graphs.rs), and `cohere2moe`
    // (tests/cohere2moe_graphs.rs, 2026-09-14): the `cohere2` graph
    // with routed experts, on `rope_layers::RopeLayers::
    // SlidingOrLeadingDense`, `parallel_dense_ffn::
    // SHARED_EXPERT_SUM_SCALE`, `norm::NORM_BY_RMS_EPS_KEY`.
    profile: ArchProfile::gqa_norm("cohere2moe"),
    facts: FACTS,
    evidence: Some("tests/cohere2moe_graphs.rs: fixtures against libllama's logits"),
};
