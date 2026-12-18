//! `qwen2vl` (the text towers of Qwen2-VL and Qwen2.5-VL):
//! `src/models/qwen2vl.cpp` at the pinned commit (`752103e9`).
//!
//! `conversion/qwenvl.py:14-22` writes both checkpoints' text halves as
//! this one architecture; nothing in the text graph tells them apart.
//! The graph is Qwen2's (`qwen2.cpp`): RMS norms, Q/K/V through
//! `create_tensor_qkv` (split or fused, biases optional, `:27`), SwiGLU,
//! `output.weight` optional with the embedding as fallback (`:15-20`).
//! What differs:
//!
//! - **M-RoPE.** `llama_model_rope_type` answers MROPE
//!   (`llama-model.cpp:4070-4072`) and `:5` reads
//!   `rope.dimension_sections` REQUIRED. On a text prompt every
//!   position stream but the fourth is the token's position, so the
//!   rotation is NEOX with any band ggml gives the fourth stream left
//!   at position 0 (`crate::mrope`); for the real `[16, 24, 24, 0]`
//!   there is none. An image row turns each band by its own stream
//!   (`crate::decoder::embd_rows`). The graph asserts `n_rot == n_embd_head`
//!   (`:46`), refused here ([`load_checks`]).
//! - **No `output.bias` add.** `:16` creates it `TENSOR_NOT_REQUIRED`
//!   and the graph never reads it (`:125`, unlike `qwen2.cpp`). No
//!   converter writes one; a file carrying it is refused as an unread
//!   tensor rather than served with it ignored.
//!
//! Image rows reach it through `crate::mmproj::decode` (step 4 of
//! docs/plans/multimodal.md), on the host CPU and from the library only.
//!
//! Evidence: `tests/qwen2vl_graphs.rs`, against libllama, and
//! `tests/mtmd_decode_graphs.rs` through an image, against libmtmd.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, HparamRules};
use super::ModelDef;
use crate::arch::ArchProfile;

/// `qwen2vl.cpp:46` (and `qwen3vl.cpp:73`): `GGML_ASSERT(n_embd_head ==
/// n_rot)`, an abort at graph build, so a file rotating fewer channels
/// than its head is refused. The head is `attention.key_length` when
/// the file states it, else `n_embd / n_head`, the common loader's
/// default.
pub(crate) fn whole_head_rotates(
    file: &dyn TensorSource,
    arch: &str,
    line: &str,
) -> Option<String> {
    let key = |k: &str| format!("{arch}.{k}");
    let n_rot = file.metadata_u64(&key("rope.dimension_count"))?;
    let head = file
        .metadata_u64(&key("attention.key_length"))
        .or_else(|| {
            let n_embd = file.metadata_u64(&key("embedding_length"))?;
            n_embd.checked_div(file.metadata_u64(&key("attention.head_count"))?)
        })?;
    (n_rot != head).then(|| {
        format!(
            "`{arch}.rope.dimension_count` is {n_rot} against a head of {head}: {line} asserts \
             the whole head rotates (GGML_ASSERT(n_embd_head == n_rot))"
        )
    })
}

fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    whole_head_rotates(file, arch, "qwen2vl.cpp:46")
}

pub const FACTS: ArchFacts = ArchFacts {
    rules: HparamRules {
        load_checks,
        required_keys: &[("attention.layer_norm_rms_epsilon", "qwen2vl.cpp:4")],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen2vl"],
    source: "src/models/qwen2vl.cpp",
    profile: ArchProfile::gqa_neox("qwen2vl"),
    facts: FACTS,
    evidence: Some(
        "tests/qwen2vl_graphs.rs: text fixtures with and without a band on M-RoPE's fourth \
         stream against libllama's logits and a 32-step greedy decode",
    ),
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgufValue;

    fn file(n_rot: Option<u32>, key_length: Option<u32>) -> StubSource {
        let mut f = StubSource::with_tensors(&[])
            .with_key("qwen2vl.embedding_length", GgufValue::U32(24))
            .with_key("qwen2vl.attention.head_count", GgufValue::U32(2));
        if let Some(n) = n_rot {
            f = f.with_key("qwen2vl.rope.dimension_count", GgufValue::U32(n));
        }
        if let Some(n) = key_length {
            f = f.with_key("qwen2vl.attention.key_length", GgufValue::U32(n));
        }
        f
    }

    /// The graph's assert, against both spellings of the head width.
    #[test]
    fn a_rotary_narrower_than_the_head_is_refused() {
        assert_eq!(load_checks(&file(None, None), "qwen2vl", 2), None);
        assert_eq!(load_checks(&file(Some(12), None), "qwen2vl", 2), None);
        assert_eq!(load_checks(&file(Some(16), Some(16)), "qwen2vl", 2), None);
        for f in [file(Some(8), None), file(Some(12), Some(16))] {
            let got = load_checks(&f, "qwen2vl", 2);
            assert!(
                got.as_deref().is_some_and(|r| r.contains("qwen2vl.cpp:46")),
                "{got:?}"
            );
        }
    }
}
