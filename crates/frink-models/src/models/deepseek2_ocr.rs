//! `deepseek2-ocr` (the text half of DeepSeek-OCR, DeepSeek-OCR-2 and
//! Unlimited-OCR): `src/models/deepseek2ocr.cpp`, whose graph is the `is_ocr`
//! branch of `src/models/deepseek2.cpp`, at the pinned commit.
//!
//! Not DeepSeek-V2's attention: no MLA, one K and V head for each Q head
//! (`deepseek2.cpp:469-494`), so it is [`super::deepseek`]'s graph and runs on
//! the generic decoder. What differs from that one:
//!
//! - **NEOX, over the whole head, at 10000** (`deepseek2ocr.cpp:77-92`,
//!   `crate::fixed_rope`). `llama_model_rope_type` answers NORM for the name;
//!   the model's own `get_rope_params` has the last word.
//! - **`expert_weights_norm` and `expert_gating_func` are read** (`:10-15`),
//!   no renormalisation and softmax where the file has no such key.
//! - **A selection bias** is added where a layer has one (`:56`).
//!
//! K and V are viewed with Q's head count (`deepseek2.cpp:473-474`) over a
//! cache sized by `head_count_kv`, so libllama aborts on another count; refused
//! here. `attention.sliding_window`, which the converter writes for
//! Unlimited-OCR, is read by nothing (`conversion/deepseek.py:383`).
//!
//! The image half is not in Frink: `--mmproj` is refused by the projector's
//! name (`crate::mmproj`). The chat template the converter writes joins the
//! messages with nothing between them, and runs as the file's own Jinja.
//!
//! Evidence: `tests/ocr_text_graphs.rs` and `tests/ocr_text_metal.rs`,
//! against libllama.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, HparamRules, MoeFacts, ScalingFacts};
use super::load_throws::{one_kv_head_a_head, zero_expert_refusal};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::fixed_rope::{FileBase, FixedRope};

fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let dense_lead = file
        .metadata_u64(&format!("{arch}.leading_dense_block_count"))
        .unwrap_or(0);
    let routed = n_layers as u64 > dense_lead;
    one_kv_head_a_head(file, arch, "deepseek2.cpp:473-474").or_else(|| {
        routed
            .then(|| zero_expert_refusal(file, arch, "deepseek2ocr.cpp:58-63"))
            .flatten()
    })
}

pub const DEF: ModelDef = ModelDef {
    names: &["deepseek2-ocr"],
    source: "src/models/deepseek2ocr.cpp",
    profile: ArchProfile::gqa_neox("deepseek2-ocr"),
    facts: ArchFacts {
        moe: MoeFacts {
            reads_expert_weights_norm: true,
            // `llama-hparams.h:139`: false where the file has no key.
            no_topk_renormalize: true,
            reads_expert_weights_scale: true,
            ..ArchFacts::DEFAULT.moe
        },
        scaling: ScalingFacts {
            fixed_rope: Some(FixedRope {
                file_base: FileBase::MustBeTheSame,
                lines: "deepseek2ocr.cpp:77-92, deepseek2.cpp:479",
            }),
            ..ArchFacts::DEFAULT.scaling
        },
        rules: HparamRules {
            load_checks,
            required_keys: &[
                ("attention.layer_norm_rms_epsilon", "deepseek2ocr.cpp:5"),
                ("expert_feed_forward_length", "deepseek2ocr.cpp:7"),
                ("expert_shared_count", "deepseek2ocr.cpp:8"),
            ],
            ..HparamRules::LEGACY
        },
        ..ArchFacts::DEFAULT
    },
    evidence: Some(
        "tests/ocr_text_graphs.rs: text fixtures with and without a dense lead, a \
         renormalisation and a selection bias against libllama's logits and a 32-step greedy \
         decode",
    ),
};
