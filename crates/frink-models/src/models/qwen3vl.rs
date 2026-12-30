//! `qwen3vl` (the text tower of Qwen3-VL 2B to 32B):
//! `src/models/qwen3vl.cpp` at the pinned commit (`752103e9`).
//!
//! Qwen3's layers (`qwen3.cpp`): per-head Q and K RMS norms before RoPE
//! (`:52-53,104-112`, both REQUIRED), an explicit head width, SwiGLU,
//! `output.weight` optional with the embedding as fallback. What
//! differs:
//!
//! - **Interleaved M-RoPE.** `llama_model_rope_type` answers IMROPE
//!   (`llama-model.cpp:4073-4082`) and `:5` reads
//!   `rope.dimension_sections` REQUIRED. On a text prompt that is NEOX
//!   with the bands ggml gives the fourth position stream at position 0
//!   (`crate::mrope`): for the real `[24, 20, 20, 0]`, bands 61 and 62
//!   of 64. The graph asserts `n_rot == n_embd_head` (`:73`).
//! - **Deepstack.** `:4` reads `n_deepstack_layers` (optional, 0), which
//!   widens the input rows to `n_embd * (1 + n_deepstack_layers)`
//!   (`llama-hparams.cpp:118-130`), and `:150-154` adds slice `il + 1`
//!   of the input row to the hidden state after layer `il`. A TOKEN's
//!   row is its embedding padded with zeros (`ggml_pad`,
//!   `llama-graph.cpp:2955-2957`), so on a text prompt every deepstack
//!   add is `x + 0.0`: `x` bit for bit (it could only turn a `-0.0`
//!   into `+0.0`, which no later product or sum can tell apart in a
//!   logit). frink runs no add for a token, and the fixture's golden,
//!   two deepstack layers deep, holds that. Image rows carry real
//!   slices, added as layer `il + 1` begins
//!   (`crate::decoder::embd_rows`).
//!
//! Refused by name ([`load_checks`]), each a file libllama does not
//! run as a text model:
//!
//! - `n_deepstack_layers` at least the layer count: the last layer's
//!   add meets rows already cut to the outputs, and `ggml_add` aborts
//!   (`ggml_can_repeat`) on any prompt of more than one token;
//! - an `output.weight` with fewer rows than the vocabulary: the graph
//!   then PREPENDS `-inf` logits (`:173-185`, the Qwen3-TTS codec and
//!   forced-aligner heads), and with more rows `:27-29` throws.
//!
//! `cls_out` (`:42`) is the reranker head, as `qwen3`'s.
//!
//! Evidence: `tests/qwen3vl_graphs.rs`, against libllama, and
//! `tests/mtmd_decode_graphs.rs` through an image, against libmtmd.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, QkNormStyle};

fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    super::qwen2vl::whole_head_rotates(file, arch, "qwen3vl.cpp:73")
        .or_else(|| deepstack_past_the_layers(file, arch, n_layers, "qwen3vl.cpp:150-154"))
        .or_else(|| {
            head_off_the_vocabulary(
                file,
                "qwen3vl.cpp:173-185 puts -inf logits in front of a narrower head (the Qwen3-TTS \
                 codec and forced-aligner heads, not a text model) and :27-29 throws on a wider \
                 one",
            )
        })
}

/// `n_deepstack_layers` at least the layer count, which `add` (the
/// upstream lines of the deepstack add) cannot run. `qwen3vlmoe` too.
pub(super) fn deepstack_past_the_layers(
    file: &dyn TensorSource,
    arch: &str,
    n_layers: usize,
    add: &str,
) -> Option<String> {
    let key = format!("{arch}.n_deepstack_layers");
    let n_ds = file.metadata_u64(&key)?;
    (n_ds >= n_layers as u64).then(|| {
        format!(
            "`{key}` is {n_ds} for {n_layers} layers: {add} adds a deepstack slice after the last \
             layer too, where the rows are already cut to the outputs, and ggml_add aborts \
             (ggml_can_repeat) on a prompt of more than one token"
        )
    })
}

/// An `output.weight` whose rows are not the vocabulary's; `upstream` says
/// what llama.cpp does with one.
pub(super) fn head_off_the_vocabulary(file: &dyn TensorSource, upstream: &str) -> Option<String> {
    let n_vocab = match file.metadata("tokenizer.ggml.tokens") {
        Some(GgufValue::Array(tokens)) => tokens.len() as u64,
        _ => return None,
    };
    let rows = file
        .find_tensor("output.weight")
        .and_then(|t| t.shape.get(1).copied())?;
    (rows != n_vocab).then(|| {
        format!("`output.weight` has {rows} rows for a vocabulary of {n_vocab}: {upstream}")
    })
}

pub const FACTS: ArchFacts = ArchFacts {
    rules: HparamRules {
        load_checks,
        required_keys: &[("attention.layer_norm_rms_epsilon", "qwen3vl.cpp:6")],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen3vl"],
    source: "src/models/qwen3vl.cpp",
    profile: ArchProfile::gqa_neox("qwen3vl")
        .with_family(DecoderFamily::Qwen3Family)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some(
        "tests/qwen3vl_graphs.rs: text fixtures two deepstack layers deep, with and without a \
         band on interleaved M-RoPE's fourth stream, against libllama's logits and a 32-step \
         greedy decode",
    ),
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgmlType;

    fn file(n_ds: u32, head_rows: u64) -> StubSource {
        let tokens = GgufValue::Array(vec![GgufValue::String("t".into()); 48]);
        StubSource::with_tensors(&[])
            .with_key("qwen3vl.n_deepstack_layers", GgufValue::U32(n_ds))
            .with_key("tokenizer.ggml.tokens", tokens)
            .with_shape("output.weight", &[24, head_rows], GgmlType::F32)
    }

    /// Each refusal fires on its own condition and a file meeting
    /// neither loads.
    #[test]
    fn a_deepstack_on_the_last_layer_and_a_head_off_the_vocabulary_are_refused() {
        assert_eq!(load_checks(&file(2, 48), "qwen3vl", 3), None);
        assert_eq!(load_checks(&file(0, 48), "qwen3vl", 3), None);
        for (f, want) in [
            (file(3, 48), "is 3 for 3 layers"),
            (file(2, 40), "has 40 rows"),
            (file(2, 50), "has 50 rows"),
        ] {
            let got = load_checks(&f, "qwen3vl", 3);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "{got:?} should name {want:?}"
            );
        }
    }
}
