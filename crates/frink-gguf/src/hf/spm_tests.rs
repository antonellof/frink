//! Synthetic checkpoints with a `tokenizer.model`: the SentencePiece
//! vocabulary `_create_vocab_sentencepiece` builds, `SpecialVocab` with
//! `n_vocab`, and the refusals. The byte-for-byte check against the
//! converter on a real checkpoint is `tests/hf_matches_converter.rs`.

use serde_json::{json, Value};

use crate::{GgufValue, ShardedGguf};

use super::llama_tests::{bool_of, checkpoint, u32_of};
use super::sentencepiece::tests::encode_model;
use super::tests::{open, refusal, strings, Dir};

/// Six pieces of every type, then three more, the last past the
/// fixture's vocabulary of 8.
fn model() -> Vec<u8> {
    encode_model(
        &[
            ("<unk>", 0.0, 2),
            ("<s>", 0.0, 3),
            ("</s>", 0.0, 3),
            ("\u{2581}a", -1.5, 1),
            ("b", -2.0, 4),
            ("c", -3.0, 5),
            ("d", -4.0, 1),
            ("e", -5.0, 1),
            ("f", -6.0, 1),
        ],
        false,
    )
}

/// The Llama fixture, its `tokenizer.json` swapped for the byte-fallback
/// one a SentencePiece Llama ships next to its `tokenizer.model`.
fn spm_checkpoint(tag: &str, edit: impl FnOnce(&mut Value, &mut Value, &mut Value)) -> Dir {
    let d = checkpoint(tag, |c, t, tc, _| {
        c["bos_token_id"] = json!(1);
        c["eos_token_id"] = json!(2);
        // Past the vocabulary: `SpecialVocab(n_vocab=8)` skips it.
        c["pad_token_id"] = json!(99);
        *t = json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "first", "split": false},
            "post_processor": {"type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                         {"SpecialToken": {"id": "<s>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}]},
            "decoder": {"type": "Sequence", "decoders": []},
            "model": {"type": "BPE", "byte_fallback": true, "vocab": {"<unk>": 0}, "merges": []}
        });
        *tc = json!({
            "add_bos_token": true,
            "add_eos_token": false,
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "added_tokens_decoder": {
                "1": {"content": "<s>", "special": true},
                "7": {"content": "my\u{2581}tok", "special": false},
                "50": {"content": "z", "special": true}
            }
        });
        edit(c, t, tc);
    });
    d.write("tokenizer.model", model());
    d.json("added_tokens.json", &json!({"<x>": 6, "far": 100}));
    d
}

fn floats(v: &GgufValue) -> Vec<f32> {
    match v {
        GgufValue::Array(a) => a
            .iter()
            .map(|x| match x {
                GgufValue::F32(f) => *f,
                other => panic!("{other:?}"),
            })
            .collect(),
        _ => panic!("not an array"),
    }
}

fn ints(v: &GgufValue) -> Vec<i32> {
    match v {
        GgufValue::Array(a) => a
            .iter()
            .map(|x| match x {
                GgufValue::I32(i) => *i,
                other => panic!("{other:?}"),
            })
            .collect(),
        _ => panic!("not an array"),
    }
}

fn meta<'a>(f: &'a ShardedGguf, k: &str) -> &'a GgufValue {
    f.metadata(k).unwrap_or_else(|| panic!("no {k}"))
}

#[test]
fn a_sentencepiece_llama_reads_as_the_converters_vocabulary() {
    let d = spm_checkpoint("spm", |_, _, _| {});
    let f = open(&d).unwrap();
    assert_eq!(f.metadata_str("tokenizer.ggml.model"), Some("llama"));
    assert_eq!(f.metadata_str("tokenizer.ggml.pre"), Some("default"));
    // Pieces fill ids 0..8 (the ninth is past the vocabulary);
    // added_tokens.json then overwrites 6, the decoder 1 and 7.
    assert_eq!(
        strings(meta(&f, "tokenizer.ggml.tokens")),
        [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}a",
            "b",
            "c",
            "<x>",
            "my tok"
        ]
    );
    assert_eq!(
        floats(meta(&f, "tokenizer.ggml.scores")),
        [0.0, -1000.0, 0.0, -1.5, -2.0, -3.0, -1000.0, -1000.0]
    );
    // UNKNOWN, CONTROL, CONTROL, NORMAL, NORMAL (a user-defined piece
    // is not asked about), UNUSED, USER_DEFINED, USER_DEFINED.
    assert_eq!(
        ints(meta(&f, "tokenizer.ggml.token_type")),
        [2, 3, 3, 1, 1, 5, 4, 4]
    );
    assert!(f.metadata("tokenizer.ggml.merges").is_none());
    assert_eq!(u32_of(&f, "tokenizer.ggml.bos_token_id"), 1);
    assert_eq!(u32_of(&f, "tokenizer.ggml.eos_token_id"), 2);
    assert_eq!(u32_of(&f, "tokenizer.ggml.unknown_token_id"), 0);
    assert!(f.metadata("tokenizer.ggml.padding_token_id").is_none());
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_bos_token"), Some(true));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_eos_token"), Some(false));
    assert_eq!(
        f.metadata_str("tokenizer.ggml.metaspace.prepend_scheme"),
        Some("first")
    );
}

/// The padding a short model leaves, and `SpecialVocab` without a
/// `tokenizer.json`: no post-processor, no added tokens to look the
/// tokenizer_config's special tokens up in, so only config.json's ids.
#[test]
fn a_short_model_pads_and_needs_no_tokenizer_json() {
    let d = spm_checkpoint("spm_short", |c, _, tc| {
        c["eos_token_id"] = Value::Null;
        tc.as_object_mut().unwrap().remove("added_tokens_decoder");
    });
    std::fs::remove_file(d.0.join("tokenizer.json")).unwrap();
    std::fs::remove_file(d.0.join("added_tokens.json")).unwrap();
    d.write(
        "tokenizer.model",
        encode_model(&[("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("x", -1.0, 1)], false),
    );
    let f = open(&d).unwrap();
    let tokens = strings(meta(&f, "tokenizer.ggml.tokens"));
    assert_eq!(tokens[2..4], ["x", "[PAD3]"]);
    assert_eq!(tokens[7], "[PAD7]");
    assert_eq!(floats(meta(&f, "tokenizer.ggml.scores"))[3], -10000.0);
    assert_eq!(ints(meta(&f, "tokenizer.ggml.token_type"))[3], 5);
    assert_eq!(u32_of(&f, "tokenizer.ggml.bos_token_id"), 1);
    assert!(f.metadata("tokenizer.ggml.eos_token_id").is_none());
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_bos_token"), Some(true));
    assert!(f
        .metadata("tokenizer.ggml.metaspace.prepend_scheme")
        .is_none());
}

/// `_parse_normalizer`: a `BertNormalizer` value of `null` unsets what
/// an earlier normalizer set.
#[test]
fn normalizer_flags_are_parsed_as_gguf_py_parses_them() {
    let d = spm_checkpoint("spm_norm", |_, t, _| {
        t["normalizer"] = json!({"type": "Sequence", "normalizers": [
            {"type": "Lowercase"},
            {"type": "NFC"},
            {"type": "BertNormalizer", "lowercase": null, "strip_accents": false},
            {"type": "Prepend", "prepend": "\u{2581}"}
        ]});
        t["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [
            {"type": "Metaspace", "prepend_scheme": "always"},
            {"type": "Metaspace", "prepend_scheme": null}
        ]});
    });
    let f = open(&d).unwrap();
    assert!(f.metadata("tokenizer.ggml.normalizer.lowercase").is_none());
    assert_eq!(bool_of(&f, "tokenizer.ggml.normalizer.nfc"), Some(true));
    assert_eq!(
        bool_of(&f, "tokenizer.ggml.normalizer.strip_accents"),
        Some(false)
    );
    assert!(f
        .metadata("tokenizer.ggml.metaspace.prepend_scheme")
        .is_none());
}

/// `vocab_size` sizes the lists, and must equal the embedding's rows
/// (bounded by the file) before they are sized. The largest value the
/// converter can write: without the check, 2^32 `[PAD{i}]` strings are
/// built and written to, far past any lazy reservation.
#[test]
fn a_hostile_vocab_size_is_refused_before_it_sizes_the_vocabulary() {
    let d = spm_checkpoint("spm_hostile_vocab", |c, _, _| {
        c["vocab_size"] = json!(u32::MAX)
    });
    let e = refusal(&d);
    assert!(e.contains("vocab_size") && e.contains("row count"), "{e}");
}

/// A declared protobuf length past the end of `tokenizer.model`, far
/// past any lazy reservation, is refused by name.
#[test]
fn a_hostile_tokenizer_model_is_refused_by_name() {
    let d = spm_checkpoint("spm_hostile_len", |_, _, _| {});
    let mut m = vec![0x0a];
    super::sentencepiece::tests::varint(u64::MAX / 64, &mut m);
    d.write("tokenizer.model", m);
    let e = refusal(&d);
    assert!(
        e.contains("tokenizer.model") && e.contains("declares"),
        "{e}"
    );
}

#[test]
fn every_sentencepiece_refusal_names_what_it_stopped_at() {
    type Edit = fn(&Dir);
    let cases: &[(&str, Edit, &[&str])] = &[
        (
            "negative_added",
            |d| d.json("added_tokens.json", &json!({"<x>": -1})),
            &["added_tokens.json", "<x>", "-1"],
        ),
        (
            "bool_added",
            |d| d.json("added_tokens.json", &json!({"<x>": true})),
            &["added_tokens.json", "<x>"],
        ),
        (
            "list_added",
            |d| d.json("added_tokens.json", &json!(["<x>"])),
            &["added_tokens.json", "JSON object"],
        ),
        (
            "decoder_key",
            |d| {
                d.json(
                    "tokenizer_config.json",
                    &json!({"added_tokens_decoder": {"-3": {"content": "q"}}}),
                )
            },
            &["added_tokens_decoder", "-3"],
        ),
        (
            // Python's `int` reads `+3`, ` 3` and `3_0` too; only plain
            // decimal digits are taken.
            "decoder_key_sign",
            |d| {
                d.json(
                    "tokenizer_config.json",
                    &json!({"added_tokens_decoder": {"+3": {"content": "q"}}}),
                )
            },
            &["added_tokens_decoder", "+3"],
        ),
        (
            "decoder_content",
            |d| {
                d.json(
                    "tokenizer_config.json",
                    &json!({"added_tokens_decoder": {"99": {"special": true}}}),
                )
            },
            &["added_tokens_decoder.99", "content"],
        ),
        (
            "bert_lowercase",
            |d| {
                let mut t: Value =
                    serde_json::from_slice(&std::fs::read(d.0.join("tokenizer.json")).unwrap())
                        .unwrap();
                t["normalizer"] = json!({"type": "BertNormalizer", "lowercase": 1});
                d.json("tokenizer.json", &t);
            },
            &["normalizer.lowercase", "bool"],
        ),
        (
            "per_layer_vocab",
            |d| {
                let mut c: Value =
                    serde_json::from_slice(&std::fs::read(d.0.join("config.json")).unwrap())
                        .unwrap();
                c["vocab_size_per_layer_input"] = json!(8);
                d.json("config.json", &c);
            },
            &["vocab_size_per_layer_input"],
        ),
        (
            "tekken",
            |d| {
                d.write("tekken.json", b"{}");
                std::fs::remove_file(d.0.join("tokenizer.json")).unwrap();
            },
            &["tekken.json", "Tekken"],
        ),
        (
            "no_unk",
            |d| d.write("tokenizer.model", encode_model(&[("a", 0.0, 1)], false)),
            &["tokenizer.model", "unknown piece"],
        ),
    ];
    for (tag, edit, needles) in cases {
        let d = spm_checkpoint(tag, |_, _, _| {});
        edit(&d);
        let e = refusal(&d);
        for n in *needles {
            assert!(e.contains(n), "{tag}: '{e}' does not name '{n}'");
        }
    }
}

/// Without a `tokenizer.model`, a byte-fallback `tokenizer.json` is the
/// converter's `LlamaHfVocab`, which asks `transformers` and is refused.
#[test]
fn a_byte_fallback_tokenizer_json_alone_is_refused_by_name() {
    let d = spm_checkpoint("spm_hf_only", |_, _, _| {});
    std::fs::remove_file(d.0.join("tokenizer.model")).unwrap();
    let e = refusal(&d);
    assert!(
        e.contains("byte-fallback") && e.contains("AutoTokenizer"),
        "{e}"
    );
}
