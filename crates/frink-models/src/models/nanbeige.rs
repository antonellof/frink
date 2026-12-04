//! `nanbeige` (Nanbeige): `src/models/nanbeige.cpp` at the pinned
//! commit.
//!
//! - **Per-layer arrays replicated to every logical slot** (`:24-26`,
//!   [`crate::layer_shapes::NANBEIGE_SHAPES`]).
//! - **RoPE `rope_freqs.weight` applied** (`:57,113-124`).
//! - The layer loop (`num_loops`, `:6-31,167-175`) is
//!   `crate::layer_loops`, keyed on the name there.
//!
//! Evidence: `tests/layer_loop_graphs.rs`, against libllama.
//!
//! # Evidence notes: `nanbeige`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/layer_loop_graphs.rs: `nanbeige`, NEW CODE on RUNNING THE
//! SAME PHYSICAL LAYERS MORE THAN ONCE. `nanbeige.cpp:6-12` read
//! `num_loops` / `skip_loop_final_norm`, `:19-31` set `n_layer_all =
//! n_phys * n_loops` and replicate the per-layer arrays, `:69-73`
//! alias `layers[i + j * n_phys] = layers[i]`, and `:167-175` norm
//! the residual with `output_norm` after every pass but the last
//! unless the flag skips it. One graph of 155 reads either key
//! (measured, `crate::layer_loops`). The weights are shared and the
//! KV is not, and the seam says that rather than copying weights:
//! `Decoder::layers` stays physical, `ModelConfig::n_layers` is the
//! logical count every KV cache and per-layer table is sized by,
//! `Decoder::layer_for(l)` / `physical_index(l)` are the ONE mapping
//! the three host bodies, the gpt-oss side table and the residency
//! plan go through, and the loop norm sits at the end of BOTH FFN
//! bodies so every caller gets it. The fused Metal launches refuse a
//! looped model (one `l` for weights and KV). Everything inside a
//! pass is plain Llama (NORM RoPE, `LlamaModel` converter). Three
//! fixtures: two passes over two layers with the loop norm, the same
//! with `skip_loop_final_norm`, and `num_loops = 1`, which is the
//! plain path every real export without looping takes.

use super::facts::{ArchFacts, ScalingFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::rope_factors::{FactorTensors, RopeFactors};

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(FactorTensors::Freqs, "nanbeige.cpp:57,113-124"),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::NANBEIGE_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["nanbeige"],
    source: "src/models/nanbeige.cpp",
    // `nanbeige` was NEW CODE in `NORM_ROPE_TRIAGED` on the layer
    // loop (`nanbeige.cpp:19-31`), audited now on
    // `crate::layer_loops` (`tests/layer_loop_graphs.rs`). NORM RoPE:
    // its converter is `LlamaModel` (`conversion/nanbeige.py:8`) and
    // `LLM_ARCH_NANBEIGE` sits in the NORM group, which
    // `tests/rope_layout.rs` pins.
    profile: ArchProfile::gqa_norm("nanbeige"),
    facts: FACTS,
    evidence: Some("tests/layer_loop_graphs.rs: fixtures against libllama's logits"),
};
