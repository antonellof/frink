//! `lfm3`: `src/models/lfm3.cpp` at the pinned commit.
//!
//! - **Hybrid short-conv + attention stack** (`:8-10,61,84-86,165-171`,
//!   `lfm-base.cpp:9-112`): layers with `head_count_kv == 0` run a short
//!   convolution block, and attention layers carry per-layer head widths
//!   (`:105-107`).
//! - **Standard SWA from a per-layer array** (`:13`, `get_arr`), with
//!   both `attention.sliding_window` (`:18`) and `rope.freq_base_swa`
//!   (`:20`) REQUIRED, and sliding layers dropping `rope_freqs.weight`
//!   (`:113`). `rope_freqs.weight` is created with flag `0` on the
//!   first full-attention layer (`:79-82`), so it is REQUIRED whenever
//!   the file has one; [`load_checks`] refuses a file without it (#712).
//! - **A required per-head sigmoid gate on the attention output**
//!   (`:77,132-139`, [`crate::attn_gate::LFM3`]).
//! - **Optional sandwich post norms, both or neither** (`:53-55`), and
//!   conv-layer outputs are post-normed with `attn_post_norm` before the
//!   residual add (`:178-181`).
//!
//! Evidence: `tests/lfm3_graphs.rs`, against libllama.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::swa_layers::PatternKeyRead;

/// Entry `il` of a per-layer key llama.cpp reads with `get_key_or_arr`
/// or `get_arr`: the array's entry, or the scalar for every layer.
fn per_layer(file: &dyn TensorSource, key: &str, il: usize) -> Option<GgufValue> {
    match file.metadata(key)? {
        GgufValue::Array(items) => items.get(il).cloned(),
        scalar => Some(scalar.clone()),
    }
}

/// `lfm3.cpp:43,79-82`: `rope_freqs_flag` starts at `0` and turns
/// `TENSOR_DUPLICATED` after the first full-attention layer creates
/// `rope_freqs.weight`, so a file with an attention layer
/// (`head_count_kv != 0`, `:8-10`) that does not slide (`:13`) and no
/// `rope_freqs.weight` is refused by libllama's `create_tensor`. frink
/// used to load it and rotate the full layers by no factors.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let kv_key = format!("{arch}.attention.head_count_kv");
    let swa_key = format!("{arch}.attention.sliding_window_pattern");
    let full = (0..n_layers).find(|&il| {
        let attends = per_layer(file, &kv_key, il)
            .and_then(|v| v.as_u64())
            .is_some_and(|n| n != 0);
        let slides = per_layer(file, &swa_key, il)
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        attends && !slides
    })?;
    file.find_tensor("rope_freqs.weight").is_none().then(|| {
        format!(
            "rope_freqs.weight is absent; lfm3.cpp:43,79-82 create it REQUIRED on the first \
             full-attention layer (layer {full} here), so libllama refuses the file rather \
             than rotate that layer without it"
        )
    })
}

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        window_required: Some("lfm3.cpp:18"),
        rope_base_required: Some("lfm3.cpp:20"),
        layers_drop_rope_factors: Some("lfm3.cpp:113"),
        pattern_key_read: PatternKeyRead::PerLayerBool,
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::LFM3_SHAPES),
        shortconv: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        post_norms_both_or_neither: Some("lfm3.cpp:53-55"),
        attn_gate: Some(crate::attn_gate::LFM3),
        conv_output_post_normed: true,
        ..ArchFacts::DEFAULT.tensors
    },
    scaling: ScalingFacts {
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::Freqs,
            "lfm3.cpp:80,113",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    rules: HparamRules {
        load_checks,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["lfm3"],
    source: "src/models/lfm3.cpp",
    facts: FACTS,
    evidence: Some("tests/lfm3_graphs.rs: two fixtures against libllama's logits"),
};
