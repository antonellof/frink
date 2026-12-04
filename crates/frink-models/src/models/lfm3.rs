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
//!
//! # Evidence notes: `lfm3`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/lfm3_graphs.rs: `lfm3` (LFM3-1.7B, the text tower of LFM3-VL
//! and LFM3-Omni). LFM2's layers (`llm_build_lfm_base`) on four seams
//! frink already served for other rows: the window ARRAY read with
//! `get_arr` (`lfm3.cpp:13`, `crate::swa_layers`) with a REQUIRED
//! `rope.freq_base_swa` (`:20`); a per-HEAD sigmoid attention gate
//! (`:77,132-139`, `crate::attn_gate`); `rope_freqs` on the FULL
//! layers only (`:79-82,113`, `swa_geometry::swa_layers_drop_rope_
//! factors`), which the converter writes as a partial-RoPE mask; and
//! optional sandwich post norms, both or neither (`:50-55`), that norm
//! the CONV block's output too (`:178-181`). The final norm is plain
//! `output_norm`. Two fixtures (with and without the post norms) and
//! a 32-step greedy decode (tests/decode_step_graphs.rs). The
//! non-causal d1 decision graph (`attention.causal = false`, `:22-25,
//! 92-96`) is refused by name.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle};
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
    });
    crate::required_tensors::missing_first_full_rope_freqs(file, full, "lfm3.cpp:43,79-82")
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
    // `lfm2` left the hybrid group on 2026-09-14: its recurrent
    // block is a short convolution at the attention site
    // (`crate::shortconv`), served on the generic path with a
    // per-head QK norm (`lfm2.cpp:74-75`) and NEOX RoPE
    // (llama-model.cpp:2666). `lfm2moe` shares its graph
    // (`models.h:1899`) and followed on the same seam.
    // `lfm3` (2026-10-28) is the same layer stack (`llm_build_lfm_
    // base`) with a per-head QK RMS norm (`lfm3.cpp:70-71`) and NEOX
    // RoPE (`llama_model_rope_type` puts LLM_ARCH_LFM3 in the NEOX
    // group, `tests/rope_layout.rs`).
    profile: ArchProfile::gqa_neox("lfm3")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some("tests/lfm3_graphs.rs: two fixtures against libllama's logits"),
};
