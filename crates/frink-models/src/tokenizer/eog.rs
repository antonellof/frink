//! Which tokens end a generation: llama.cpp's `special_eog_ids`
//! (`src/llama-vocab.cpp:3297-3470` at `752103e9`).
//!
//! Three steps, in upstream's order: the fill-in-the-middle separators
//! and every text on a hand-maintained list go in; then the metadata's
//! `eos`, `eot` and `eom`; then two texts come out again where the
//! vocabulary shows they mean something else ([`removed`]). The last
//! step is easy to miss when reading the list: with it left out, gpt-oss
//! stopped at the `<|end|>` that closes its thought (#934).

use std::collections::HashSet;

/// Token texts llama.cpp treats as end-of-generation regardless of what
/// the metadata ids say. Copied verbatim, with the comments naming the
/// family an entry exists for: the set is not derivable, it is a list of
/// what real checkpoints ship.
pub(super) const EOG_TOKEN_TEXTS: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>", // muse-spark
    "<|im_end|>",
    "<|end|>",
    "<|return|>", // o200k_harmony
    "<|call|>",   // o200k_harmony
    "<|flush|>",  // solar-open
    "<|calls|>",  // solar-open
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>", // paddleocr
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]", // Kimi-K2
    "[EOS]", // Kimi-K2
    "<|end_of_text|>",
    "<end_of_utterance>",    // smoldocling
    "<eos>",                 // gemma4
    "<turn|>",               // gemma4
    "<|tool_response>",      // gemma4
    "<｜end▁of▁sentence｜>", // deepseek-ocr
    "[e~[",                  // minimax-m2/m3
    "<|ifm|im_end|>",        // k2-horizon
];

/// On the list for the FLINT pre-tokenizer only.
const FLINT_TEXTS: [&str; 2] = ["<|user|>", "<|observation|>"];

/// The fill-in-the-middle tokens that end a generation: the metadata key
/// of each, and the texts looked for when the file has none.
const FIM: [(&str, &[&str]); 3] = [
    (
        "tokenizer.ggml.fim_pad_token_id",
        &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"],
    ),
    (
        "tokenizer.ggml.fim_rep_token_id",
        &[
            "<|fim_repo|>",
            "<|repo_name|>",
            "<fim-repo>",
            "<REPO>",
            "<reponame>",
        ],
    ),
    (
        "tokenizer.ggml.fim_sep_token_id",
        &["<|file_sep|>", "<|plamo:file_separator|>"],
    ),
];

/// The metadata keys of the other ids that end a generation.
const NAMED: [&str; 3] = [
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
];

/// The texts on the list that do not end a generation in a vocabulary:
/// `<|end|>` where harmony's or Solar Open's own enders are there, and
/// `</s>` where it is an ordinary token. `stops` is whether a text is in
/// the set so far, `in_vocab` whether the vocabulary has it at all.
pub(super) fn removed(
    stops: impl Fn(&str) -> bool,
    in_vocab: impl Fn(&str) -> bool,
) -> Vec<&'static str> {
    let mut out = Vec::new();
    let call = stops("<|call|>") || stops("<|calls|>");
    if call && (stops("<|return|>") || stops("<|flush|>")) {
        out.push("<|end|>");
    }
    if stops("<|tool_response>") || stops("<|plamo:eos|>") || in_vocab("<rfl:parameter name=\"") {
        out.push("</s>");
    }
    out
}

/// The set over `vocab`, and the listed texts that are no stop here
/// ([`removed`]), whose token types change with it. `id_at` is the id the
/// file gives one of the special tokens by its metadata key, if it has
/// one.
pub(super) fn ids<'a>(
    vocab: impl IntoIterator<Item = (&'a str, u32)>,
    id_at: impl Fn(&str) -> Option<u32>,
    flint: bool,
) -> (HashSet<u32>, Vec<&'static str>) {
    let vocab: Vec<(&str, u32)> = vocab.into_iter().collect();
    let fim = FIM.iter().filter_map(|(key, texts)| {
        id_at(key).or_else(|| {
            let found = vocab.iter().find(|(text, _)| texts.contains(text))?;
            Some(found.1)
        })
    });
    let named = NAMED.iter().filter_map(|key| id_at(key));
    let mut out: HashSet<u32> = fim.chain(named).collect();
    let listed =
        |text: &str| EOG_TOKEN_TEXTS.contains(&text) || (flint && FLINT_TEXTS.contains(&text));
    out.extend(
        vocab
            .iter()
            .filter(|(text, _)| listed(text))
            .map(|(_, id)| id),
    );

    let stops: HashSet<&str> = vocab
        .iter()
        .filter(|(_, id)| out.contains(id))
        .map(|(text, _)| *text)
        .collect();
    let gone = removed(
        |text| stops.contains(text),
        |text| vocab.iter().any(|(t, _)| *t == text),
    );
    for (text, id) in vocab {
        if gone.contains(&text) {
            out.remove(&id);
        }
    }
    (out, gone)
}

/// Every token id that ends generation, not just `eos_token_id`.
///
/// A single EOS id is wrong for most modern chat checkpoints: Llama-3
/// ends turns with `<|eot_id|>` while its `eos_token_id` is
/// `<|end_of_text|>`, and gemma-4 ends with `<turn|>`. Stopping only on
/// the metadata EOS means the model keeps generating past the end of its
/// turn and starts a new one.
pub fn eog_token_ids(file: &impl frink_gguf::TensorSource) -> HashSet<u32> {
    let vocab: Vec<(&str, u32)> = match file.metadata("tokenizer.ggml.tokens") {
        Some(frink_gguf::GgufValue::Array(items)) => (0..)
            .zip(items)
            .filter_map(|(id, item)| match item {
                frink_gguf::GgufValue::String(text) => Some((text.as_str(), id)),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    over(file, &vocab).0
}

/// [`eog_token_ids`] for a caller that has read the vocabulary.
pub(super) fn over(
    file: &impl frink_gguf::TensorSource,
    vocab: &[(&str, u32)],
) -> (HashSet<u32>, Vec<&'static str>) {
    let id_at = |key: &str| file.metadata_u64(key).and_then(|id| u32::try_from(id).ok());
    let flint = matches!(
        file.metadata("tokenizer.ggml.pre"),
        Some(frink_gguf::GgufValue::String(pre)) if pre == "flint"
    );
    ids(vocab.iter().copied(), id_at, flint)
}
