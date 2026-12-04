//! Synthetic Llama checkpoints: the Q/K permutation, the llama3
//! `rope_freqs` tensor, the `TemplateProcessing` parse, and every
//! Llama-specific refusal. The byte-for-byte check against the
//! converter on a real checkpoint is `tests/hf_matches_converter.rs`.

use serde_json::{json, Value};

use crate::{GgmlType, GgufValue, ShardedGguf};

use super::rope::{llama3_factors, Llama3};
use super::tensors::permute_rows;
use super::tests::{bf16, open, refusal, safetensors, strings, Dir, T};

const LLAMA3_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const VOCAB: usize = 8;
const HIDDEN: usize = 8;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
/// `HIDDEN / HEADS`, which `config.json` leaves out: `LlamaConfig`
/// fills it in, and so must the reader.
const HEAD_DIM: usize = 4;
const LAYERS: usize = 2;
const FF: usize = 6;

/// A two-layer Llama whose every value is distinct and whose Q/K rows
/// are each a different value, so a permutation that is not the
/// converter's shows up row by row.
fn llama_tensors() -> Vec<T> {
    let mut next = 0.0f32;
    let mut vals = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                next += 0.25;
                next
            })
            .collect()
    };
    let mut t = vec![
        T(
            "model.embed_tokens.weight".into(),
            "BF16",
            vec![VOCAB, HIDDEN],
            bf16(&vals(VOCAB * HIDDEN)),
        ),
        T(
            "model.norm.weight".into(),
            "BF16",
            vec![HIDDEN],
            bf16(&vals(HIDDEN)),
        ),
    ];
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let q = HEADS * HEAD_DIM;
        let kv = KV_HEADS * HEAD_DIM;
        for (name, shape) in [
            ("input_layernorm.weight", vec![HIDDEN]),
            ("post_attention_layernorm.weight", vec![HIDDEN]),
            ("self_attn.q_proj.weight", vec![q, HIDDEN]),
            ("self_attn.q_proj.bias", vec![q]),
            ("self_attn.k_proj.weight", vec![kv, HIDDEN]),
            ("self_attn.v_proj.weight", vec![kv, HIDDEN]),
            ("self_attn.o_proj.weight", vec![HIDDEN, q]),
            ("mlp.gate_proj.weight", vec![FF, HIDDEN]),
            ("mlp.up_proj.weight", vec![FF, HIDDEN]),
            ("mlp.down_proj.weight", vec![HIDDEN, FF]),
        ] {
            let n = shape.iter().product();
            t.push(T(format!("{p}.{name}"), "BF16", shape, bf16(&vals(n))));
        }
    }
    t
}

fn llama_config() -> Value {
    json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": LAYERS,
        "hidden_size": HIDDEN,
        "intermediate_size": FF,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "rope_scaling": {
            "rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 8192
        },
        "vocab_size": VOCAB,
        "bos_token_id": 6,
        "eos_token_id": 7,
        "tie_word_embeddings": true
    })
}

fn llama_tokenizer() -> Value {
    json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 5, "content": "</s>", "special": true, "normalized": false},
            {"id": 6, "content": "<s>", "special": true, "normalized": false},
            {"id": 7, "content": "<|eot|>", "special": true, "normalized": false}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": LLAMA3_REGEX}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
        ]},
        "post_processor": {"type": "Sequence", "processors": [
            {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
            {"type": "TemplateProcessing",
             "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
             "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                      {"SpecialToken": {"id": "<s>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}]}
        ]},
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
            "vocab": {"a": 0, "b": 1, "ab": 2, "Ġ": 3, "Ġa": 4},
            "merges": [["a", "b"], ["Ġ", "a"]]
        }
    })
}

fn llama_tokenizer_config() -> Value {
    json!({
        "add_bos_token": true,
        "bos_token": "<s>",
        "eos_token": "<|eot|>",
        "clean_up_tokenization_spaces": true
    })
}

/// A complete synthetic Llama checkpoint; `edit` adjusts config,
/// tokenizer, tokenizer config and tensors before writing.
fn checkpoint(
    tag: &str,
    edit: impl FnOnce(&mut Value, &mut Value, &mut Value, &mut Vec<T>),
) -> Dir {
    let d = Dir::new(tag);
    let (mut c, mut t, mut tc, mut w) = (
        llama_config(),
        llama_tokenizer(),
        llama_tokenizer_config(),
        llama_tensors(),
    );
    edit(&mut c, &mut t, &mut tc, &mut w);
    d.json("config.json", &c);
    d.json("tokenizer.json", &t);
    if !tc.is_null() {
        d.json("tokenizer_config.json", &tc);
    }
    d.write("model.safetensors", safetensors(&w));
    d
}

fn u32_of(f: &ShardedGguf, k: &str) -> u32 {
    match f.metadata(k) {
        Some(GgufValue::U32(v)) => *v,
        other => panic!("{k}: {other:?}"),
    }
}

fn bool_of(f: &ShardedGguf, k: &str) -> Option<bool> {
    f.metadata(k).and_then(|v| v.as_bool())
}

/// Rows of a tensor, in order.
fn rows(bytes: &[u8], n: usize) -> Vec<&[u8]> {
    bytes.chunks(bytes.len() / n).collect()
}

#[test]
fn a_llama_directory_permutes_q_and_k_and_keeps_the_rest_in_place() {
    let d = checkpoint("llama", |_, _, _, _| {});
    let f = open(&d).unwrap();
    let src = llama_tensors();
    let source = |n: &str| src.iter().find(|t| t.0 == n).unwrap().3.as_slice();

    assert_eq!(f.metadata_str("general.architecture"), Some("llama"));
    assert_eq!(u32_of(&f, "llama.vocab_size"), VOCAB as u32);
    // `head_dim` is absent: `hidden_size / num_attention_heads`.
    assert_eq!(u32_of(&f, "llama.rope.dimension_count"), HEAD_DIM as u32);
    assert_eq!(u32_of(&f, "llama.attention.key_length"), HEAD_DIM as u32);
    assert_eq!(u32_of(&f, "llama.attention.value_length"), HEAD_DIM as u32);

    // Within a head of 4 rows the halves interleave: 0, 2, 1, 3. Two
    // query heads, one key head.
    let q_src = rows(source("model.layers.1.self_attn.q_proj.weight"), 8);
    let q = f.tensor_bytes("blk.1.attn_q.weight").unwrap();
    let order: Vec<&[u8]> = [0, 2, 1, 3, 4, 6, 5, 7].iter().map(|&r| q_src[r]).collect();
    assert_eq!(rows(q, 8), order);
    assert_eq!(
        f.find_tensor("blk.1.attn_q.weight").unwrap().dtype,
        GgmlType::BF16
    );
    let k_src = rows(source("model.layers.0.self_attn.k_proj.weight"), 4);
    let k = f.tensor_bytes("blk.0.attn_k.weight").unwrap();
    let order: Vec<&[u8]> = [0, 2, 1, 3].iter().map(|&r| k_src[r]).collect();
    assert_eq!(rows(k, 4), order);

    // A bias is permuted as rows of one element, then widened.
    let b_src = source("model.layers.0.self_attn.q_proj.bias");
    let widen = |c: &[u8]| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
    let expect: Vec<f32> = [0, 2, 1, 3, 4, 6, 5, 7]
        .iter()
        .map(|&r| widen(&b_src[2 * r..2 * r + 2]))
        .collect();
    let got: Vec<f32> = f
        .tensor_bytes("blk.0.attn_q.bias")
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(got, expect);

    // V is not permuted, and is served in place.
    assert_eq!(
        f.tensor_bytes("blk.0.attn_v.weight").unwrap(),
        source("model.layers.0.self_attn.v_proj.weight")
    );

    // llama3 RoPE: one factor per rotated pair, generated.
    let rf = f.find_tensor("rope_freqs.weight").unwrap();
    assert_eq!(
        (rf.dtype, rf.shape.as_slice()),
        (GgmlType::F32, &[HEAD_DIM as u64 / 2][..])
    );
    let p = Llama3 {
        factor: 32.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 8192.0,
    };
    let want: Vec<u8> = llama3_factors(500000.0, HEAD_DIM as u32, p)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        f.tensor_bytes("rope_freqs.weight").unwrap(),
        want.as_slice()
    );
    assert_eq!(f.tensor_count(), 2 + 1 + LAYERS * 10);

    // Tokenizer: Llama 3's pre-tokenizer, and the Llama 3
    // TemplateProcessing (BOS before A) read as gguf-py reads it.
    assert_eq!(f.metadata_str("tokenizer.ggml.pre"), Some("llama-bpe"));
    assert_eq!(
        strings(f.metadata("tokenizer.ggml.merges").unwrap()),
        ["a b", "Ġ a"]
    );
    assert_eq!(u32_of(&f, "tokenizer.ggml.bos_token_id"), 6);
    assert_eq!(u32_of(&f, "tokenizer.ggml.eos_token_id"), 7);
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_bos_token"), Some(true));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_eos_token"), Some(false));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_sep_token"), Some(false));
    assert_eq!(bool_of(&f, "tokenizer.ggml.clean_spaces"), Some(true));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_space_prefix"), None);
}

/// `LlamaModel.permute` on a small matrix, against the reshape it is
/// written as (`(heads, 2, half, w) -> (heads, half, 2, w)`).
#[test]
fn the_row_permutation_is_the_converters_reshape() {
    let heads = 3;
    let half = 2;
    let width = 5;
    let rows = heads * 2 * half;
    let src: Vec<u8> = (0..rows * width).map(|i| i as u8).collect();
    let got = permute_rows(&src, rows, heads);
    let mut want = Vec::new();
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                // Source index of (h, j, i) in the (heads, 2, half) view.
                let r = (h * 2 + j) * half + i;
                want.extend_from_slice(&src[r * width..(r + 1) * width]);
            }
        }
    }
    assert_eq!(got, want);
    assert_ne!(got, src, "the permutation must not be the identity here");
}

/// The converter's own output (`torch` in the venv the converter runs
/// in), bit for bit: heads of 16 and 32 with a band of smoothed factors, and
/// Llama 3.2 1B's head of 64.
#[test]
fn llama3_factors_are_the_converters_bits() {
    let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let p = Llama3 {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 64.0,
    };
    assert_eq!(
        bits(llama3_factors(10000.0, 16, p)),
        [
            0x3f800000, 0x3fa5a100, 0x40f55b38, 0x41000000, 0x41000000, 0x41000000, 0x41000000,
            0x41000000
        ]
    );
    // Where torch's reciprocal-then-multiply and a plain division round
    // apart: a plain `s / x` gets this one wrong.
    let p = Llama3 {
        factor: 32.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 128.0,
    };
    let mut want = vec![0x3f800000u32; 3];
    want.extend([0x3f91c27e, 0x402ec7c9, 0x414c6f95]);
    want.extend([0x42000000; 10]);
    assert_eq!(bits(llama3_factors(10000.0, 32, p)), want);
    let p = Llama3 {
        factor: 32.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 8192.0,
    };
    let mut want = vec![0x3f800000u32; 15];
    want.extend([0x3fd35ec2, 0x4052b46f, 0x411aaaee]);
    want.extend([0x42000000; 14]);
    assert_eq!(bits(llama3_factors(500000.0, 64, p)), want);
}

/// gguf-py `SpecialVocab` on the same files (run once; its answers are
/// the expectations): a template ending in a special token that is not
/// EOS makes it EOS, keeps the old EOS as EOT and adds SEP between the
/// pair; a bare `A </s> B` pair adds SEP.
#[test]
fn template_processing_is_read_as_gguf_py_reads_it() {
    let s = |t: &str| json!({"SpecialToken": {"id": t, "type_id": 0}});
    let q = |t: &str| json!({"Sequence": {"id": t, "type_id": 0}});

    let d = checkpoint("tp_trailing", |c, t, tc, _| {
        c.as_object_mut().unwrap().remove("bos_token_id");
        c.as_object_mut().unwrap().remove("eos_token_id");
        t["post_processor"] = json!({"type": "TemplateProcessing",
            "single": [s("<s>"), q("A"), s("</s>")],
            "pair": [s("<s>"), q("A"), s("</s>"), s("</s>"), q("B"), s("</s>")]});
        *tc = json!({"bos_token": {"content": "<s>"}, "eos_token": "<|eot|>"});
    });
    let f = open(&d).unwrap();
    assert_eq!(u32_of(&f, "tokenizer.ggml.bos_token_id"), 6);
    assert_eq!(u32_of(&f, "tokenizer.ggml.eos_token_id"), 5);
    assert_eq!(u32_of(&f, "tokenizer.ggml.seperator_token_id"), 5);
    assert_eq!(u32_of(&f, "tokenizer.ggml.eot_token_id"), 7);
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_bos_token"), Some(true));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_eos_token"), Some(true));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_sep_token"), Some(true));

    let d = checkpoint("tp_sep_middle", |c, t, tc, _| {
        c.as_object_mut().unwrap().remove("bos_token_id");
        c.as_object_mut().unwrap().remove("eos_token_id");
        t["post_processor"] = json!({"type": "TemplateProcessing",
            "single": [s("<s>"), q("A")],
            "pair": [s("<s>"), q("A"), s("</s>"), q("B")]});
        *tc = json!({"bos_token": "<s>", "eos_token": "</s>", "add_eos_token": true});
    });
    let f = open(&d).unwrap();
    assert_eq!(u32_of(&f, "tokenizer.ggml.bos_token_id"), 6);
    assert_eq!(u32_of(&f, "tokenizer.ggml.eos_token_id"), 5);
    assert_eq!(u32_of(&f, "tokenizer.ggml.seperator_token_id"), 5);
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_bos_token"), Some(true));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_eos_token"), Some(true));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_sep_token"), Some(true));

    // No tokenizer_config.json: the template's tokens are only local,
    // and ids come from config.json alone.
    let d = checkpoint("tp_no_tc", |c, t, tc, _| {
        c["eos_token_id"] = json!(5);
        t["post_processor"] = json!({"type": "TemplateProcessing",
            "single": [s("<s>"), q("A"), s("</s>")],
            "pair": [s("<s>"), q("A"), s("</s>"), q("B"), s("</s>")]});
        *tc = Value::Null;
    });
    let f = open(&d).unwrap();
    assert_eq!(u32_of(&f, "tokenizer.ggml.bos_token_id"), 6);
    assert_eq!(u32_of(&f, "tokenizer.ggml.eos_token_id"), 5);
    assert!(f.metadata("tokenizer.ggml.seperator_token_id").is_none());
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_bos_token"), Some(true));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_eos_token"), Some(true));
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_sep_token"), Some(false));
}

/// `LlamaModel.set_vocab`'s own keys: `add_prefix_space`, and a
/// vocabulary of 49152 never adding BOS (written after `SpecialVocab`,
/// so it wins over the template).
#[test]
fn llama_set_vocab_writes_its_own_keys() {
    let d = checkpoint("prefix", |_, _, tc, _| {
        tc["add_prefix_space"] = json!(false)
    });
    let f = open(&d).unwrap();
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_space_prefix"), Some(false));

    const GRANITE_VOCAB: usize = 49152;
    let d = checkpoint("granite_small", |c, _, _, w| {
        c["vocab_size"] = json!(GRANITE_VOCAB);
        w[0] = T(
            "model.embed_tokens.weight".into(),
            "BF16",
            vec![GRANITE_VOCAB, HIDDEN],
            vec![0; 2 * GRANITE_VOCAB * HIDDEN],
        );
    });
    let f = open(&d).unwrap();
    assert_eq!(bool_of(&f, "tokenizer.ggml.add_bos_token"), Some(false));
}

/// A head width that does not match `q_proj` would size `rope_freqs`
/// from a config value alone; it is refused before anything is sized.
/// Sized well past any lazy reservation: without the check this asks
/// for 2^33 bytes of factors.
#[test]
fn a_hostile_head_dim_is_refused_before_it_sizes_rope_freqs() {
    let d = checkpoint("hostile_head_dim", |c, _, _, _| {
        c["head_dim"] = json!(u32::MAX)
    });
    let e = refusal(&d);
    assert!(e.contains("head_dim") && e.contains("q_proj"), "{e}");
}

#[test]
fn every_llama_refusal_names_what_it_stopped_at() {
    type Edit = fn(&mut Value, &mut Value, &mut Value, &mut Vec<T>);
    let cases: &[(&str, Edit, &[&str])] = &[
        (
            "no_vocab_size",
            |c, _, _, _| {
                c.as_object_mut().unwrap().remove("vocab_size");
            },
            &["vocab_size"],
        ),
        (
            "no_kv_heads",
            |c, _, _, _| {
                c.as_object_mut().unwrap().remove("num_key_value_heads");
            },
            &["num_key_value_heads"],
        ),
        (
            "yarn",
            |c, _, _, _| c["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0}),
            &["yarn"],
        ),
        (
            "llama3_on_qwen2",
            |c, _, _, _| c["architectures"] = json!(["Qwen2ForCausalLM"]),
            &["llama3"],
        ),
        (
            "llama3_null_factor",
            |c, _, _, _| c["rope_scaling"]["factor"] = Value::Null,
            &["rope_parameters.factor"],
        ),
        (
            "llama3_flat",
            |c, _, _, _| c["rope_scaling"]["high_freq_factor"] = json!(1.0),
            &["high_freq_factor"],
        ),
        (
            "heads_not_dividing_rows",
            |c, _, _, _| {
                c["num_attention_heads"] = json!(3);
                c["head_dim"] = json!(4);
            },
            &["2 * heads"],
        ),
        (
            "text_config",
            |c, _, _, _| c["text_config"] = json!({"hidden_size": 4}),
            &["text_config"],
        ),
        (
            "eagle3",
            |c, _, _, _| c["draft_vocab_size"] = json!(4),
            &["draft_vocab_size"],
        ),
        (
            "byte_fallback",
            |_, t, _, _| t["model"]["byte_fallback"] = json!(true),
            &["byte-fallback", "LlamaHfVocab"],
        ),
        (
            "smaug",
            |_, t, _, _| t["model"]["ignore_merges"] = json!(false),
            &["ignore_merges false"],
        ),
        (
            "codellama",
            |c, _, _, w| {
                c["vocab_size"] = json!(32016);
                w[0] = T(
                    "model.embed_tokens.weight".into(),
                    "BF16",
                    vec![32016, HIDDEN],
                    vec![0; 2 * 32016 * HIDDEN],
                );
            },
            &["32016"],
        ),
        (
            "prefix_not_bool",
            |_, _, tc, _| tc["add_prefix_space"] = json!("yes"),
            &["add_prefix_space"],
        ),
        (
            "roberta",
            |_, t, _, _| t["post_processor"] = json!({"type": "RobertaProcessing"}),
            &["RobertaProcessing"],
        ),
        (
            "template_item",
            |_, t, _, _| t["post_processor"]["processors"][1]["single"][0] = json!(3),
            &["TemplateProcessing"],
        ),
    ];
    for (tag, edit, needles) in cases {
        let d = checkpoint(tag, edit);
        let e = refusal(&d);
        for n in *needles {
            assert!(e.contains(n), "{tag}: '{e}' does not name '{n}'");
        }
    }
}

#[test]
fn a_sentencepiece_llama_is_refused_by_name() {
    let d = checkpoint("llama_spm", |_, _, _, _| {});
    d.write("tokenizer.model", b"x");
    let e = refusal(&d);
    assert!(
        e.contains("tokenizer.model") && e.contains("SentencePiece"),
        "{e}"
    );
}

/// `MistralForCausalLM` is registered to the same converter class and
/// reads the same way.
#[test]
fn a_mistral_directory_reads_as_llama() {
    let d = checkpoint("mistral", |c, _, _, _| {
        c["architectures"] = json!(["MistralForCausalLM"]);
        c["model_type"] = json!("mistral");
        c["sliding_window"] = Value::Null;
        c["rope_scaling"] = Value::Null;
    });
    let f = open(&d).unwrap();
    assert_eq!(f.metadata_str("general.architecture"), Some("llama"));
    assert!(f.find_tensor("rope_freqs.weight").is_none());
    let q = f.tensor_bytes("blk.0.attn_q.weight").unwrap();
    let src = llama_tensors();
    let q_src = &src
        .iter()
        .find(|t| t.0 == "model.layers.0.self_attn.q_proj.weight")
        .unwrap()
        .3;
    assert_ne!(q, q_src.as_slice(), "Q is permuted for Mistral too");
}
