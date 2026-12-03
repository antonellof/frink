//! Tensors a graph's `load_arch_tensors` creates REQUIRED (flag `0`)
//! that a loader would otherwise treat as optional (#667), and how each
//! graph creates its LM head, `output.weight` (#670).
//!
//! # The LM head
//!
//! Every graph at the pin creates `output.weight` in one of four ways,
//! and [`OutputHead`] is the one fact each loader reads:
//!
//! * [`OutputHead::TiedFallback`], the common case and the default:
//!   created `TENSOR_NOT_REQUIRED`, then `TENSOR_DUPLICATED` from
//!   `token_embd.weight` when the file has none (`llama.cpp:41-46`).
//! * [`OutputHead::Required`]: created with flag `0`. libllama refuses
//!   a file without it (`check_tensor_dims: tensor 'output.weight' not
//!   found`), so frink refuses it too instead of tying the head to the
//!   embedding. `exaone-moe.cpp:41-45` writes a fallback after the
//!   create, but the create throws first, so it is Required.
//! * [`OutputHead::ReverseTied`]: `codeshell` alone. The head is
//!   REQUIRED and the EMBEDDING falls back to it: `codeshell.cpp:15-20`
//!   create `token_embd.weight` `TENSOR_NOT_REQUIRED` and, when it is
//!   absent, create the embedding from `output.weight`
//!   (`TENSOR_DUPLICATED`). That file is one libllama loads
//!   (`codeshell_notokenembd_tiny`, a golden).
//! * [`OutputHead::TiedOnly`]: the graph never creates `output.weight`;
//!   the head is `token_embd.weight` DUPLICATED, always. A file carrying
//!   one fails libllama's tensor count (`llama-model-loader.cpp:1406-1408`,
//!   "wrong number of tensors"), so frink refuses it by name rather than
//!   prefer a head llama.cpp never reads.
//!
//! The full audit, every graph at the pin with its line, is the table
//! in `docs/MODELS.md` ("How each graph creates its LM head"). Graphs
//! with no LM head at all (the BERT family) and the draft heads
//! (`eagle3`, `dflash`: their own head if present, else the target's)
//! are listed there; their own loaders handle them.
//!
//! Registry architectures state their row in `models/<arch>.rs`
//! (`TensorFacts::output_head`); [`OUTPUT_HEADS`] holds the rest.
//!
//! # Other REQUIRED tensors
//!
//! `apertus` (`apertus.cpp:49,51`: `attn_q_norm.weight` and
//! `attn_k_norm.weight`, both flag `0`) states its check in
//! `models/apertus.rs` through [`missing_required`].
//!
//! # A head narrower than the vocabulary
//!
//! `llama-model.cpp:1609` reads `{arch}.vocab_size_out` for every
//! architecture, and only `apertus` uses it (`TensorFacts::vocab_size_out`;
//! the key is dead on every other graph and stays dead here).
//! `apertus.cpp:22-31` creates `output.weight` with that many rows and
//! `:168-173` widens the logits back to the tokenizer's vocabulary with
//! `-FLT_MAX`. [`vocab_pad`] reads it as the graph does and [`VocabPad`]
//! is the widening `decoder::lm_head::Logits` applies, last.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;

use crate::loader::{load_weight_matrix, LoadError};

/// The LM head's tensor.
pub const OUTPUT: &str = "output.weight";
/// The embedding's tensor.
pub const TOKEN_EMBD: &str = "token_embd.weight";

/// How a graph creates `output.weight` (module doc). Each non-default
/// variant carries the llama.cpp lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputHead {
    /// `TENSOR_NOT_REQUIRED`, then `token_embd.weight` DUPLICATED.
    TiedFallback,
    /// Flag `0`: a file without it is refused.
    Required(&'static str),
    /// The head REQUIRED (`head`), and the embedding created from it
    /// when the file has no `token_embd.weight` (`embedding`).
    ReverseTied {
        head: &'static str,
        embedding: &'static str,
    },
    /// Never created: the head is `token_embd.weight`, and a file
    /// carrying `output.weight` is refused.
    TiedOnly(&'static str),
}

impl OutputHead {
    /// Why libllama refuses `file` for this head rule, or `None`.
    pub fn refusal(self, file: &dyn TensorSource, arch: &str) -> Option<String> {
        let has_head = file.find_tensor(OUTPUT).is_some();
        match self {
            Self::TiedFallback => None,
            Self::Required(line) | Self::ReverseTied { head: line, .. } => {
                missing_required(file, arch, 0, &[model(OUTPUT, line)])
            }
            Self::TiedOnly(line) => has_head.then(|| {
                format!(
                    "{OUTPUT} is present, but `{arch}`'s lm_head is {TOKEN_EMBD} DUPLICATED \
                     ({line}): llama.cpp never creates the tensor and its loader refuses the \
                     file for it (llama-model-loader.cpp:1406-1408, \"wrong number of tensors\")"
                )
            }),
        }
    }

    /// The lines where the embedding is created from `output.weight`
    /// when the file has none (`codeshell.cpp:15-20`).
    pub fn embedding_from_output(self) -> Option<&'static str> {
        match self {
            Self::ReverseTied { embedding, .. } => Some(embedding),
            _ => None,
        }
    }

    /// The tensor the head is read from in `file`, after [`Self::refusal`].
    fn head_tensor(self, file: &dyn TensorSource, arch: &str) -> Result<&'static str, LoadError> {
        if let Some(why) = self.refusal(file, arch) {
            return Err(LoadError::UnsupportedFeature(arch.to_string(), why));
        }
        Ok(match self {
            Self::TiedOnly(_) => TOKEN_EMBD,
            Self::Required(_) | Self::ReverseTied { .. } => OUTPUT,
            Self::TiedFallback if file.find_tensor(OUTPUT).is_some() => OUTPUT,
            Self::TiedFallback => TOKEN_EMBD,
        })
    }

    /// The tensor the embedding is read from in `file`.
    fn embedding_tensor(self, file: &dyn TensorSource) -> &'static str {
        match self {
            Self::ReverseTied { .. } if file.find_tensor(TOKEN_EMBD).is_none() => OUTPUT,
            _ => TOKEN_EMBD,
        }
    }
}

/// The LM head every loader builds, as `arch`'s graph creates it: the
/// refusal first, then the one tensor the rule names. A present
/// `output.weight` that fails to load is that error, never a silent
/// fall back to the embedding.
pub fn load_output_head<F: TensorSource>(
    file: &F,
    arch: &str,
    rule: OutputHead,
) -> Result<WeightMatrix, LoadError> {
    load_weight_matrix(file, rule.head_tensor(file, arch)?)
}

/// The embedding table, as `arch`'s graph creates it.
pub fn load_embedding<F: TensorSource>(
    file: &F,
    rule: OutputHead,
) -> Result<WeightMatrix, LoadError> {
    load_weight_matrix(file, rule.embedding_tensor(file))
}

/// The legacy rows (module doc): every architecture outside
/// `crate::models` whose head is not [`OutputHead::TiedFallback`].
/// Rows for graphs frink refuses for another reason are here too, so
/// the fact is right the day one is served.
pub const OUTPUT_HEADS: &[(&str, OutputHead)] = &[
    // `apertus`, `codeshell`, `nemotron` and `orion` state theirs in
    // `crate::models` (#403 step 9f).
    ("flint", OutputHead::Required("flint.cpp:28")),
    ("internlm2", OutputHead::Required("internlm2.cpp:20")),
    ("maion-coder", OutputHead::Required("maion-coder.cpp:35")),
    ("minimax-m2", OutputHead::Required("minimax-m2.cpp:21")),
    ("muse-spark", OutputHead::Required("muse-spark.cpp:33")),
    ("xverse", OutputHead::Required("xverse.cpp:20")),
    // Refused for other reasons today.
    ("arwkv7", OutputHead::Required("arwkv7.cpp:53")),
    ("deepseek4", OutputHead::Required("deepseek4.cpp:95")),
    ("deepseek41", OutputHead::Required("deepseek41.cpp:147")),
    (
        "gemma-embedding2",
        OutputHead::Required("gemma-embedding2.cpp:41"),
    ),
    ("glm5-next", OutputHead::Required("glm5-next.cpp:74")),
    ("hy_v4", OutputHead::Required("hy-v4.cpp:87")),
    ("kimi-k3", OutputHead::Required("kimi-k3.cpp:61")),
    ("kimi-linear", OutputHead::Required("kimi-linear.cpp:41")),
    ("llada-moe", OutputHead::Required("llada-moe.cpp:23")),
    ("minimax-m3", OutputHead::Required("minimax-m3.cpp:50")),
    ("rwkv6", OutputHead::Required("rwkv6.cpp:38")),
    ("rwkv6qwen2", OutputHead::Required("rwkv6qwen2.cpp:33")),
    ("rwkv7", OutputHead::Required("rwkv7.cpp:58")),
    (
        "wavtokenizer-dec",
        OutputHead::Required("wavtokenizer-dec.cpp:110"),
    ),
    // New at the `ee467158` pin (refused, triaged or dedicated); the
    // lines are at that pin. `inkling2_loop` creates its head through
    // `inkling2`'s loader (`inkling2-loop.cpp:44`).
    ("ergo", OutputHead::Required("ergo.cpp:36")),
    ("hy_v4_flash", OutputHead::Required("hy-v4-flash.cpp:221")),
    ("inkling2", OutputHead::Required("inkling2.cpp:99")),
    ("inkling2_loop", OutputHead::Required("inkling2.cpp:99")),
    ("kimi-k31", OutputHead::Required("kimi-k31.cpp:75")),
    (
        "mistral-large4",
        OutputHead::Required("mistral-large4.cpp:80"),
    ),
    ("moshi", OutputHead::Required("moshi.cpp:33")),
    ("raon1", OutputHead::Required("raon1-mini.cpp:85")),
    // `bitnet.cpp` creates no `output` at all and multiplies by
    // `tok_embd` (`:15,164`).
    ("bitnet", OutputHead::TiedOnly("bitnet.cpp:15,164")),
    ("gemma", OutputHead::TiedOnly("gemma.cpp:20")),
    (
        "gemma4-assistant",
        OutputHead::TiedOnly("gemma4-assistant.cpp:35"),
    ),
    ("openelm", OutputHead::TiedOnly("openelm.cpp:23")),
    // `:24` is the create, commented out; `:25` duplicates.
    ("plm", OutputHead::TiedOnly("plm.cpp:24-25")),
    ("pockettts", OutputHead::TiedOnly("pockettts.cpp:24")),
    ("kokoro", OutputHead::TiedOnly("kokoro.cpp:33")),
    ("tiny-voca", OutputHead::TiedOnly("tiny-voca.cpp:26")),
    ("zonos3", OutputHead::TiedOnly("zonos3.cpp:48")),
];

/// The legacy table's answer for `arch` (`ArchFacts::from_tables`).
pub fn output_head_from_table(arch: &str) -> OutputHead {
    OUTPUT_HEADS
        .iter()
        .find(|(a, _)| *a == arch)
        .map_or(OutputHead::TiedFallback, |(_, r)| *r)
}

/// How `arch`'s graph creates its head, as the loaders read it.
pub fn output_head(arch: &str) -> OutputHead {
    crate::models::ArchFacts::of(arch).tensors.output_head
}

/// The head's rows widened to the tokenizer's vocabulary: rows
/// `head_rows..n_vocab` of every logit row are `-FLT_MAX`
/// (`apertus.cpp:168-173`, `ggml_concat` of a `ggml_fill(-FLT_MAX)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabPad {
    /// `{arch}.vocab_size_out`, `output.weight`'s row count.
    pub head_rows: usize,
    /// `tokenizer.ggml.tokens`' length, the logits' width.
    pub n_vocab: usize,
}

impl VocabPad {
    /// Widen every `head_rows`-long row of `raw` (`[batch, head_rows]`)
    /// to `n_vocab`.
    pub fn apply(self, raw: Vec<f32>) -> Vec<f32> {
        debug_assert!(self.head_rows > 0 && raw.len().is_multiple_of(self.head_rows));
        let mut out = Vec::with_capacity(raw.len() / self.head_rows * self.n_vocab);
        for row in raw.chunks(self.head_rows) {
            out.extend_from_slice(row);
            out.resize(out.len() + self.n_vocab - self.head_rows, -f32::MAX);
        }
        out
    }
}

/// `{arch}.vocab_size_out` for a graph that reads it (`line`, from
/// `TensorFacts::vocab_size_out`), checked as libllama checks it:
/// `n_vocab_out` is the key when it is nonzero, else `n_vocab`
/// (`apertus.cpp:22`); wider than the vocabulary is refused (`:23-25`),
/// and `output.weight` must have exactly that many rows (`:31`,
/// `create_tensor`'s shape check). `Some` only when the head is
/// narrower, the one case `:168` pads.
pub fn vocab_pad(
    file: &dyn TensorSource,
    arch: &str,
    line: Option<&'static str>,
    n_vocab: usize,
    head_rows: usize,
) -> Result<Option<VocabPad>, LoadError> {
    let Some(line) = line else {
        return Ok(None);
    };
    let key = format!("{arch}.vocab_size_out");
    let refuse = |why: String| Err(LoadError::UnsupportedFeature(arch.to_string(), why));
    let declared = file.metadata_u64(&key).filter(|&v| v > 0);
    let n_vocab_out = match declared {
        Some(v) if v > n_vocab as u64 => {
            return refuse(format!(
                "{key} = {v} exceeds the tokenizer's {n_vocab} tokens; libllama refuses it \
                 (\"output vocabulary size exceeds tokenizer vocabulary size\", {line})"
            ))
        }
        Some(v) => v as usize,
        None => n_vocab,
    };
    if head_rows != n_vocab_out {
        return refuse(format!(
            "{OUTPUT} has {head_rows} rows where {line} creates it with {n_vocab_out} \
             ({key}, else the tokenizer's {n_vocab} tokens); libllama refuses the shape"
        ));
    }
    Ok((n_vocab_out < n_vocab).then_some(VocabPad {
        head_rows: n_vocab_out,
        n_vocab,
    }))
}

/// A REQUIRED tensor: `blk.{il}.` + the suffix on every trunk layer when
/// `per_layer`, else the model-level name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Required {
    pub name: &'static str,
    pub per_layer: bool,
    /// The llama.cpp line that creates it with flag `0`.
    pub line: &'static str,
}

const fn model(name: &'static str, line: &'static str) -> Required {
    Required {
        name,
        per_layer: false,
        line,
    }
}

pub(crate) const fn layer(name: &'static str, line: &'static str) -> Required {
    Required {
        name,
        per_layer: true,
        line,
    }
}

/// The first REQUIRED tensor in `required` that `file` lacks, as a
/// refusal. `None` loads.
pub fn missing_required(
    file: &dyn TensorSource,
    arch: &str,
    n_layers: usize,
    required: &[Required],
) -> Option<String> {
    for r in required {
        let missing = if r.per_layer {
            (0..n_layers)
                .map(|il| format!("blk.{il}.{}", r.name))
                .find(|n| file.find_tensor(n).is_none())
        } else {
            Some(r.name.to_string()).filter(|n| file.find_tensor(n).is_none())
        };
        if let Some(name) = missing {
            return Some(format!(
                "{name} is absent; {} creates it REQUIRED for `{arch}`, so libllama refuses \
                 the file rather than run without it",
                r.line
            ));
        }
    }
    None
}

/// The model-level RoPE factor tensor.
pub const ROPE_FREQS: &str = "rope_freqs.weight";

/// `rope_freqs.weight` created with a flag that starts at `0` and turns
/// `TENSOR_DUPLICATED` once the first full-attention layer has made it
/// (`lines`): REQUIRED whenever the file has such a layer (`first_full`),
/// so libllama's `create_tensor` refuses a file without it. Shared by
/// `lfm3` (#712) and the Gemma-4 engine (#729). `None` loads.
pub fn missing_first_full_rope_freqs(
    file: &dyn TensorSource,
    first_full: Option<usize>,
    lines: &str,
) -> Option<String> {
    let full = first_full?;
    file.find_tensor(ROPE_FREQS).is_none().then(|| {
        format!(
            "{ROPE_FREQS} is absent; {lines} create it REQUIRED on the first full-attention \
             layer (layer {full} here), so libllama refuses the file rather than rotate that \
             layer without it"
        )
    })
}

#[cfg(test)]
#[path = "required_tensors_tests.rs"]
mod tests;
