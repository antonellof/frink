//! `cogvlm` (the text half of CogVLM and CogVLM2): `src/models/cogvlm.cpp` at
//! the pinned commit.
//!
//! Llama's graph over a fused `attn_qkv`, with two things of its own:
//!
//! - **A plain NEOX rotation at 10000** (`:49-63`, `crate::fixed_rope`): the
//!   file's base and its `rope_freqs` are never read.
//! - **A second Q/K/V, output projection and FFN on every layer, for image
//!   rows** (`:33-34,43-45`, `:102-113`). libllama refuses a file without them, and so
//!   does Frink; a token's row never goes through them. They are left unread
//!   until the image half is here, and `--mmproj` is refused by the projector's
//!   name (`crate::mmproj`).
//!
//! K and V are viewed at `n_embd` and `2 * n_embd` of a tensor with room for
//! one head of each for every Q head (`:123-128`). With fewer, the graph reads
//! the front of each third; no converter writes such a file, and it is refused.
//!
//! **Which row libllama returns.** The graph never picks the rows that were
//! asked for (it has no `inp_out_ids`), and `llama_context::decode` copies its
//! answer from the first row on. So a prompt whose last row alone is asked for
//! gets its FIRST row's logits: on four files, two on libllama's CPU and two on
//! its Metal, the answer is that of the first token alone to 8e-6, and 15 to 27
//! from that of the same prompt with every row asked for, or fed token by
//! token, which agree to 3e-4. Frink answers with the row that
//! was asked for (ADR 0009); its goldens are taken with every row asked for.
//! The last FFN and the head run on every row here too
//! (`TopologyFacts::keeps_every_row`): another batch size is another kernel.
//!
//! Evidence: `tests/ocr_text_graphs.rs` and `tests/ocr_text_metal.rs`,
//! against libllama.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, HparamRules, ScalingFacts, TensorFacts, TopologyFacts};
use super::load_throws::one_kv_head_a_head;
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::fixed_rope::{FileBase, FixedRope};
use crate::qkv_fused::QkvTensors;
use crate::required_tensors::{layer, missing_required, Required};
use crate::rope_factors::{FactorTensors, RopeFactors};

/// The image rows' half of each layer, created with flag 0.
const IMAGE_ROWS: &[Required] = &[
    layer("vis_attn_qkv.weight", "cogvlm.cpp:33"),
    layer("vis_attn_output.weight", "cogvlm.cpp:34"),
    layer("vis_gate.weight", "cogvlm.cpp:43"),
    layer("vis_down.weight", "cogvlm.cpp:44"),
    layer("vis_up.weight", "cogvlm.cpp:45"),
];

fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    one_kv_head_a_head(file, arch, "cogvlm.cpp:123-128")
        .or_else(|| super::qwen2vl::whole_head_rotates(file, arch, "cogvlm.cpp:75"))
        .or_else(|| missing_required(file, arch, n_layers, IMAGE_ROWS))
}

pub const DEF: ModelDef = ModelDef {
    names: &["cogvlm"],
    source: "src/models/cogvlm.cpp",
    profile: ArchProfile::gqa_neox("cogvlm"),
    facts: ArchFacts {
        scaling: ScalingFacts {
            fixed_rope: Some(FixedRope {
                file_base: FileBase::Ignored,
                lines: "cogvlm.cpp:49-63",
            }),
            rope_factors: RopeFactors::Unread(FactorTensors::Freqs, "cogvlm.cpp:36,60"),
            ..ArchFacts::DEFAULT.scaling
        },
        topology: TopologyFacts {
            keeps_every_row: Some("cogvlm.cpp"),
            ..ArchFacts::DEFAULT.topology
        },
        tensors: TensorFacts {
            qkv_tensors: QkvTensors::Fused(None),
            unread_layer_tensors: &[
                "vis_attn_qkv.weight",
                "vis_attn_output.weight",
                "vis_gate.weight",
                "vis_down.weight",
                "vis_up.weight",
            ],
            ..ArchFacts::DEFAULT.tensors
        },
        rules: HparamRules {
            load_checks,
            required_keys: &[("attention.layer_norm_rms_epsilon", "cogvlm.cpp:4")],
            ..HparamRules::LEGACY
        },
        ..ArchFacts::DEFAULT
    },
    evidence: Some(
        "tests/ocr_text_graphs.rs: text fixtures whose rope base, factors and image-row weights \
         must not be read, against libllama's logits and a 32-step greedy decode",
    ),
};
