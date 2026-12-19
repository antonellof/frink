//! `mistral3` (Ministral 3, Mistral Small 3.x text): `src/models/mistral3.cpp`
//! at the pinned commit.
//!
//! - **RoPE factors by scaling type** (`:64-71`, applied at `:179-192`):
//!   the LongRoPE pair under `longrope`, else `rope_freqs.weight`.
//! - **Optional projection biases**: `attn_output.bias` and the three
//!   dense FFN biases, all `TENSOR_NOT_REQUIRED`.
//! - The per-position attention temperature (`crate::attn_temperature`)
//!   and the YaRN magnitude (`crate::yarn_magnitude`) read hparams
//!   beside the name and are keyed on it there.
//!
//! Evidence: `tests/attn_temperature_graphs.rs`, against libllama.
//!
//! # Evidence notes: `mistral3`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/attn_temperature_graphs.rs: `mistral3` (mistral3.cpp:5,
//! 14-17, 153-156), every Ministral-3 export. Its one blocker was
//! the PER-POSITION ATTENTION TEMPERATURE, `attention.temperature_scale`,
//! which llama-graph.cpp:163-167 turns into `log(floor(pos /
//! floor_scale) + 1) * scale + 1` per token and the graph multiplies
//! into Q after RoPE; `crate::attn_temperature` is the seam, with
//! the census (three graphs of 155 build the input, this the only
//! generic-path one) and the floor resolved as `llama-model.cpp:
//! 1164-1165` resolves it -- `context_length` first, the YaRN key
//! over it -- which the second fixture measures. Two corrections
//! to its verdict: the graph is either dense or MoE on every layer
//! with NO leading-dense split and NO shared expert (`:64-84` create
//! `_shexp` only under an `n_ff_shexp` its hparams never set, and
//! no graph line reads them); and `rope.scaling.yarn_log_multiplier`
//! (`:9`) adjusts a YaRN MAGNITUDE term frink turned out not to
//! apply at all -- `crate::yarn_magnitude`, evidenced on two more
//! fixtures with the factor at 4. NORM RoPE, `1/sqrt(head_dim)`.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::proj_bias::Presence;
use crate::rope_factors::{FactorTensors, RopeFactors};

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(
            FactorTensors::ByScalingType,
            "mistral3.cpp:65-71,179-192",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, true)),
        ..ArchFacts::DEFAULT.tensors
    },
    topology: TopologyFacts {
        // A Mistral Small 3.1 or 3.2 image (`mtmd.cpp:917-933`: a NORM
        // rope is `MTMD_POS_TYPE_NORMAL`). `build_inp_embd(model.tok_embd)`
        // (`mistral3.cpp:137`) scales nothing; an embedding row enters as
        // it is. The per-position attention temperature
        // (`mistral3.cpp:143-145`) would turn the rows' queries too;
        // `Decoder::embd_rows` refuses it until a golden holds it.
        text_position_embedding_rows: Some(
            "src/models/mistral3.cpp:137; llama-graph.cpp:3021-3045; tools/mtmd/mtmd.cpp:917-933",
        ),
        ..ArchFacts::DEFAULT.topology
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["mistral3"],
    source: "src/models/mistral3.cpp",
    // `mistral3` was NEW CODE in `NORM_ROPE_TRIAGED` on the
    // per-position attention temperature, which
    // `crate::attn_temperature` implements
    // (`tests/attn_temperature_graphs.rs`). NORM RoPE:
    // LLM_ARCH_MISTRAL3 is in the consecutive-pairs group
    // (llama-model.cpp:2604), which `tests/rope_layout.rs` pins.
    profile: ArchProfile::gqa_norm("mistral3"),
    facts: FACTS,
    evidence: Some("tests/attn_temperature_graphs.rs: fixtures against libllama's logits"),
};
