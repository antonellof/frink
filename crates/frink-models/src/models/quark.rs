//! Quark (`src/models/quark.cpp`, `conversion/quark.py`).
//!
//! Attention over an iSWA cache, with these on top of the shared layer:
//!
//! - The embeddings are RMS-normed (`:41,159`), and both branches have a
//!   post norm (`:57,85`), all REQUIRED.
//! - A sliding layer runs LFM2's short convolution beside attention on the
//!   same rows and mixes the two per channel before the post norm
//!   (`:70-77,207-213`, `crate::beside_attention`). It has attention sinks
//!   and rotates by its own base, with no factors and a magnitude of 1
//!   (`:96-101`). A global layer has neither sinks nor convolution and may
//!   rotate by `rope_freqs.weight` (`:78-82,102-106`).
//! - The value residual: each layer after the first gates its values and
//!   adds layer 0's of the same token (`:66-67,125-151,186-190`,
//!   `crate::value_anchor`). K/V head counts may differ by layer, head
//!   widths may not (`:21-26`).
//! - The residual is scaled by depth as Beam's, each step rounded to f32
//!   (`:178-179,223,239`, `crate::residual_form::ScaleSteps::Single`).
//! - The feed-forward is `relu(gate)^2 * up` (`:229-233`).
//!
//! The convolution's rows are a recurrent state beside the K/V, so the
//! model is fenced as Falcon-H1 is: what would rewind a sequence to a
//! middle position goes through a checkpoint or is refused
//! (`ModelConfig::has_recurrent_layers`).

use frink_gguf::TensorSource;

use super::facts::{
    ArchFacts, FfnFacts, HparamRules, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts,
};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::{DecoderFamily, MemoryKind, QkNormStyle, SwaPattern};
use crate::norm_sites::{NormSites, StoredNorm};
use crate::swa_layers::PatternKeyRead;

/// What the loader reads as optional and `:62-82` create by layer kind, on
/// the layers the file's pattern makes sliding.
fn config_checks(file: &dyn TensorSource, config: &crate::ModelConfig) -> Option<String> {
    let has = |name: &str| file.find_tensor(name).is_some();
    let slides = |il: usize| config.layer_sliding_window(il).is_some();
    for il in 0..config.n_layers {
        for norm in ["attn_q_norm", "attn_k_norm"] {
            let name = format!("blk.{il}.{norm}.weight");
            if !has(&name) {
                return Some(format!(
                    "`{name}` is absent; quark.cpp:62-63 create it REQUIRED"
                ));
            }
        }
        let sinks = format!("blk.{il}.attn_sinks.weight");
        match (slides(il), has(&sinks)) {
            (true, false) => {
                return Some(format!(
                    "`{sinks}` is absent on a sliding layer; quark.cpp:71 creates it REQUIRED"
                ))
            }
            (false, true) => {
                return Some(format!(
                    "`{sinks}` is on a global layer; quark.cpp:70-82 creates sinks on the \
                     sliding layers only and libllama refuses the file"
                ))
            }
            _ => {}
        }
    }
    (has("rope_freqs.weight") && (0..config.n_layers).all(slides)).then(|| {
        "`rope_freqs.weight` without a global layer; quark.cpp:78-82 creates it for those only \
         and libllama refuses the file"
            .to_string()
    })
}

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        window_required: Some("quark.cpp:8"),
        rope_base_required: Some("quark.cpp:14"),
        // A file that declares a scaling type is refused: the sliding
        // layers would have to run without it. The converter writes none,
        // and the magnitude and the factors on their own are served.
        layers_unscaled_rope: Some("quark.cpp:96-101"),
        layers_drop_rope_factors: Some("quark.cpp:101"),
        layers_drop_rope_magnitude: Some("quark.cpp:100"),
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    ffn: FfnFacts {
        reglu_sqr: true,
        ..ArchFacts::DEFAULT.ffn
    },
    scaling: ScalingFacts {
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::Freqs,
            "quark.cpp:80,102-106",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::QUARK_SHAPES),
        beside_attention: crate::beside_attention::BesideAttention::ShortConvOnSliding,
        residual_form: crate::residual_form::ResidualForm::DepthScaled(
            crate::residual_form::ScaleSteps::Single,
        ),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            embedding: Some(StoredNorm::required(&["token_embd_norm"])),
            post_attn: Some(StoredNorm::required(&["post_attention_norm"])),
            post_ffn: Some(StoredNorm::required(&["post_ffw_norm"])),
            ..NormSites::GENERIC
        },
        value_anchor: Some("quark.cpp:66-67"),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "quark.cpp:6"),
            ("shortconv.l_cache", "quark.cpp:7"),
        ],
        config_checks,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["quark"],
    source: "src/models/quark.cpp",
    profile: ArchProfile::gqa_neox("quark")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some(
        "tests/quark_graphs.rs: three files against libllama's 32-step greedy decode, by four \
         cuts of the prompt, paged blocks and two sequences; tests/quark_int_dot.rs: Q8_0",
    ),
};
