//! `paddleocr` (the text half of PaddleOCR-VL): `src/models/paddleocr.cpp`
//! over `src/models/ernie4-5.cpp`'s loader at the pinned commit.
//!
//! The graph is `qwen2vl`'s ([`super::qwen2vl`]) with two differences:
//!
//! - **`attn_output.bias` is added** (`paddleocr.cpp:49-51`), where
//!   `ernie4_5`, which shares the loader, creates it and never reads it.
//! - **The sections are an optional key** (`ernie4-5.cpp:5`) and the rope
//!   type is MROPE either way (`llama-model.cpp:3648-3650`), so a file
//!   without them aborts in `ggml_rope_multi`: required in effect.
//!
//! The image half is not in Frink: `--mmproj` is refused by the projector's
//! name (`crate::mmproj`).
//!
//! Evidence: `tests/ocr_text_graphs.rs` and `tests/ocr_text_metal.rs`,
//! against libllama.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, HparamRules, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::proj_bias::Presence;

fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    super::qwen2vl::whole_head_rotates(file, arch, "paddleocr.cpp:15")
}

pub const DEF: ModelDef = ModelDef {
    names: &["paddleocr"],
    source: "src/models/paddleocr.cpp",
    profile: ArchProfile::gqa_neox("paddleocr"),
    facts: ArchFacts {
        tensors: TensorFacts {
            attn_out_bias: Some(Presence::Optional),
            ..ArchFacts::DEFAULT.tensors
        },
        rules: HparamRules {
            load_checks,
            required_keys: &[("attention.layer_norm_rms_epsilon", "ernie4-5.cpp:7")],
            ..HparamRules::LEGACY
        },
        ..ArchFacts::DEFAULT
    },
    evidence: Some(
        "tests/ocr_text_graphs.rs: text fixtures with and without biases and a band on M-RoPE's \
         fourth stream against libllama's logits and a 32-step greedy decode",
    ),
};
