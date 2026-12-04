//! Synthetic checkpoints: what a directory reads as, and every refusal.
//! The byte-for-byte check against the converter's own output on real
//! checkpoints is `tests/hf_matches_converter.rs`.

use std::path::PathBuf;

use serde_json::{json, Value};

use crate::{GgmlType, GgufValue, ShardError, ShardedGguf};

use super::HfError;

pub(super) const QWEN2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// A scratch directory removed on drop.
pub(super) struct Dir(pub(super) PathBuf);

impl Dir {
    pub(super) fn new(tag: &str) -> Self {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("frink_hf_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    pub(super) fn write(&self, name: &str, body: impl AsRef<[u8]>) {
        std::fs::write(self.0.join(name), body).unwrap();
    }
    pub(super) fn json(&self, name: &str, v: &Value) {
        self.write(name, serde_json::to_vec_pretty(v).unwrap());
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One safetensors tensor: name, dtype tag, shape, raw bytes.
pub(super) struct T(
    pub(super) String,
    pub(super) &'static str,
    pub(super) Vec<usize>,
    pub(super) Vec<u8>,
);

pub(super) fn bf16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

pub(super) fn safetensors(tensors: &[T]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for T(name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let h = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    out
}

const VOCAB: usize = 8;
const HIDDEN: usize = 4;
const LAYERS: usize = 2;
const HEAD_DIM: usize = 2;
const FF: usize = 6;

/// A two-layer Qwen3 whose every value is distinct, so a tensor read
/// from the wrong place cannot match.
fn qwen3_tensors() -> Vec<T> {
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
        T(
            "lm_head.weight".into(),
            "BF16",
            vec![VOCAB, HIDDEN],
            bf16(&vals(VOCAB * HIDDEN)),
        ),
    ];
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let q = 2 * HEAD_DIM;
        let kv = HEAD_DIM;
        for (name, shape) in [
            ("input_layernorm.weight", vec![HIDDEN]),
            ("post_attention_layernorm.weight", vec![HIDDEN]),
            ("self_attn.q_norm.weight", vec![HEAD_DIM]),
            ("self_attn.k_norm.weight", vec![HEAD_DIM]),
            ("self_attn.q_proj.weight", vec![q, HIDDEN]),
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
    t.push(T(
        "model.layers.0.self_attn.rotary_emb.inv_freq".into(),
        "F32",
        vec![1],
        vec![0; 4],
    ));
    t
}

fn qwen3_config() -> Value {
    json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "num_hidden_layers": LAYERS,
        "hidden_size": HIDDEN,
        "intermediate_size": FF,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "rope_scaling": null,
        "vocab_size": VOCAB,
        "bos_token_id": 6,
        "eos_token_id": 7,
        "tie_word_embeddings": false
    })
}

fn tokenizer() -> Value {
    json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 6, "content": "<|endoftext|>", "special": true, "normalized": false},
            {"id": 7, "content": "<think>", "special": false, "normalized": false}
        ],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN2_REGEX}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": {"a": 0, "b": 1, "ab": 2, "Ġ": 3, "Ġa": 4},
            "merges": [["a", "b"], ["Ġ", "a"]]
        }
    })
}

fn tokenizer_config() -> Value {
    json!({
        "add_bos_token": false,
        "bos_token": null,
        "eos_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "clean_up_tokenization_spaces": false,
        "chat_template": "{{ messages }}"
    })
}

/// A complete synthetic checkpoint; `edit` adjusts it before writing.
fn checkpoint(tag: &str, edit: impl FnOnce(&mut Value, &mut Value, &mut Vec<T>)) -> Dir {
    let d = Dir::new(tag);
    let (mut config, mut tok, mut tensors) = (qwen3_config(), tokenizer(), qwen3_tensors());
    edit(&mut config, &mut tok, &mut tensors);
    d.json("config.json", &config);
    d.json("tokenizer.json", &tok);
    d.json("tokenizer_config.json", &tokenizer_config());
    d.json(
        "generation_config.json",
        &json!({"temperature": 0.6, "top_k": 20, "repetition_penalty": 1.1, "eos_token_id": [7, 6]}),
    );
    d.write("model.safetensors", safetensors(&tensors));
    d
}

pub(super) fn open(d: &Dir) -> Result<ShardedGguf, HfError> {
    match ShardedGguf::open(&d.0) {
        Ok(f) => Ok(f),
        Err(ShardError::Hf(e)) => Err(e),
        Err(other) => panic!("expected an HfError, got {other}"),
    }
}

pub(super) fn refusal(d: &Dir) -> String {
    match open(d) {
        Ok(_) => panic!("the checkpoint was accepted"),
        Err(e) => e.to_string(),
    }
}

pub(super) fn strings(v: &GgufValue) -> Vec<String> {
    match v {
        GgufValue::Array(a) => a.iter().map(|x| x.as_str().unwrap().to_string()).collect(),
        _ => panic!("not an array"),
    }
}

#[test]
fn a_qwen3_directory_reads_as_the_gguf_the_converter_writes() {
    let d = checkpoint("qwen3", |_, _, _| {});
    let f = open(&d).unwrap();

    let u32_of = |k: &str| match f.metadata(k) {
        Some(GgufValue::U32(v)) => *v,
        other => panic!("{k}: {other:?}"),
    };
    let f32_of = |k: &str| match f.metadata(k) {
        Some(GgufValue::F32(v)) => *v,
        other => panic!("{k}: {other:?}"),
    };
    assert_eq!(f.metadata_str("general.architecture"), Some("qwen3"));
    assert_eq!(f.metadata_str("general.type"), Some("model"));
    assert_eq!(u32_of("general.file_type"), 32);
    assert_eq!(u32_of("general.quantization_version"), 2);
    assert_eq!(u32_of("qwen3.block_count"), LAYERS as u32);
    assert_eq!(u32_of("qwen3.context_length"), 512);
    assert_eq!(u32_of("qwen3.embedding_length"), HIDDEN as u32);
    assert_eq!(u32_of("qwen3.feed_forward_length"), FF as u32);
    assert_eq!(u32_of("qwen3.attention.head_count"), 2);
    assert_eq!(u32_of("qwen3.attention.head_count_kv"), 1);
    assert_eq!(u32_of("qwen3.attention.key_length"), HEAD_DIM as u32);
    assert_eq!(u32_of("qwen3.attention.value_length"), HEAD_DIM as u32);
    assert_eq!(f32_of("qwen3.rope.freq_base"), 1e6);
    assert_eq!(
        f32_of("qwen3.attention.layer_norm_rms_epsilon"),
        1e-6f64 as f32
    );
    assert_eq!(f32_of("general.sampling.temp"), 0.6f64 as f32);
    // `repetition_penalty` stands in for the absent `penalty_repeat`.
    assert_eq!(f32_of("general.sampling.penalty_repeat"), 1.1f64 as f32);
    assert!(matches!(
        f.metadata("general.sampling.top_k"),
        Some(GgufValue::I32(20))
    ));

    // Tokenizer: ids with no token are padded, added tokens typed,
    // pair merges joined.
    assert_eq!(f.metadata_str("tokenizer.ggml.model"), Some("gpt2"));
    assert_eq!(f.metadata_str("tokenizer.ggml.pre"), Some("qwen2"));
    assert_eq!(
        strings(f.metadata("tokenizer.ggml.tokens").unwrap()),
        [
            "a",
            "b",
            "ab",
            "Ġ",
            "Ġa",
            "[PAD5]",
            "<|endoftext|>",
            "<think>"
        ]
    );
    let types: Vec<i32> = match f.metadata("tokenizer.ggml.token_type").unwrap() {
        GgufValue::Array(a) => a
            .iter()
            .map(|v| match v {
                GgufValue::I32(t) => *t,
                other => panic!("{other:?}"),
            })
            .collect(),
        _ => panic!(),
    };
    assert_eq!(types, [1, 1, 1, 1, 1, 5, 3, 4]);
    assert_eq!(
        strings(f.metadata("tokenizer.ggml.merges").unwrap()),
        ["a b", "Ġ a"]
    );
    // EOS and PAD from tokenizer_config's token text, BOS from
    // config.json (tokenizer_config's is null).
    assert_eq!(u32_of("tokenizer.ggml.eos_token_id"), 6);
    assert_eq!(u32_of("tokenizer.ggml.padding_token_id"), 6);
    assert_eq!(u32_of("tokenizer.ggml.bos_token_id"), 6);
    assert_eq!(
        f.metadata("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        f.metadata("tokenizer.ggml.add_eos_token")
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        f.metadata("tokenizer.ggml.normalizer.nfc")
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        f.metadata_str("tokenizer.chat_template"),
        Some("{{ messages }}")
    );

    // Tensors: GGUF names, reversed shapes; matrices verbatim BF16,
    // norms widened to F32 exactly; the rotary buffer dropped.
    let src = qwen3_tensors();
    let source = |n: &str| &src.iter().find(|t| t.0 == n).unwrap().3;
    let q = f.find_tensor("blk.1.attn_q.weight").unwrap();
    assert_eq!(
        (q.dtype, q.shape.as_slice()),
        (GgmlType::BF16, &[HIDDEN as u64, 2 * HEAD_DIM as u64][..])
    );
    assert_eq!(
        f.tensor_bytes("blk.1.attn_q.weight").unwrap(),
        source("model.layers.1.self_attn.q_proj.weight").as_slice()
    );
    let norm = f.find_tensor("blk.0.attn_k_norm.weight").unwrap();
    assert_eq!(
        (norm.dtype, norm.shape.as_slice()),
        (GgmlType::F32, &[HEAD_DIM as u64][..])
    );
    let widened: Vec<f32> = f
        .tensor_bytes("blk.0.attn_k_norm.weight")
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let expect: Vec<f32> = source("model.layers.0.self_attn.k_norm.weight")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
        .collect();
    assert_eq!(widened, expect);
    assert!(f.find_tensor("output.weight").is_some());
    assert_eq!(f.tensor_count(), 3 + LAYERS * 11);
}

/// An F16 checkpoint: file type `MOSTLY_F16`, matrices verbatim, norms
/// widened through the f16 conversion (not the bf16 shift).
#[test]
fn an_f16_checkpoint_keeps_its_matrices_and_widens_its_norms() {
    let f16 = |v: f32| half::f16::from_f32(v).to_bits().to_le_bytes();
    let d = checkpoint("f16", |_, _, t| {
        for x in t.iter_mut().filter(|x| x.1 == "BF16") {
            let n = x.3.len() / 2;
            x.1 = "F16";
            x.3 = (0..n).flat_map(|i| f16(0.5 + i as f32)).collect();
        }
    });
    let f = open(&d).unwrap();
    assert!(matches!(
        f.metadata("general.file_type"),
        Some(GgufValue::U32(1))
    ));
    assert_eq!(
        f.find_tensor("blk.0.ffn_up.weight").unwrap().dtype,
        GgmlType::F16
    );
    let norm = f.tensor_bytes("output_norm.weight").unwrap();
    let got: Vec<f32> = norm
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(got, (0..HIDDEN).map(|i| 0.5 + i as f32).collect::<Vec<_>>());
}

/// `vocab_size` sizes the token list. Bounded by the embedding's rows,
/// which the safetensors parser bounded by the file's bytes; a value
/// past that is refused before anything is allocated. Sized well past
/// any lazy reservation: without the check this asks for 2^62 bytes.
#[test]
fn a_hostile_vocab_size_is_refused_before_it_sizes_anything() {
    let d = checkpoint("hostile_vocab", |c, _, _| {
        c["vocab_size"] = json!(u64::MAX / 64)
    });
    let e = refusal(&d);
    assert!(e.contains("vocab_size") && e.contains("row count"), "{e}");
}

#[test]
fn a_token_id_past_the_vocabulary_is_refused() {
    let d = checkpoint("id_past_vocab", |_, t, _| {
        t["added_tokens"][1]["id"] = json!(VOCAB);
    });
    let e = refusal(&d);
    assert!(e.contains("<think>") && e.contains("vocab_size"), "{e}");
}

#[test]
fn every_refusal_names_what_it_stopped_at() {
    type Edit = fn(&mut Value, &mut Value, &mut Vec<T>);
    let cases: &[(&str, Edit, &[&str])] = &[
        (
            "arch",
            |c, _, _| c["architectures"] = json!(["GemmaForCausalLM"]),
            &["GemmaForCausalLM", "Qwen3ForCausalLM", "LlamaForCausalLM"],
        ),
        (
            "quant",
            |c, _, _| c["quantization_config"] = json!({"quant_method": "fp8"}),
            &["quantization_config"],
        ),
        (
            "moe",
            |c, _, _| c["num_experts"] = json!(8),
            &["num_experts"],
        ),
        (
            "yarn",
            |c, _, _| c["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0}),
            &["yarn"],
        ),
        (
            "head_dim",
            |c, _, _| {
                c.as_object_mut().unwrap().remove("head_dim");
            },
            &["head_dim"],
        ),
        (
            "eps",
            |c, _, _| {
                c.as_object_mut().unwrap().remove("rms_norm_eps");
            },
            &["rms_norm_eps"],
        ),
        (
            "big_u32",
            |c, _, _| c["hidden_size"] = json!(1u64 << 33),
            &["hidden_size", "uint32"],
        ),
        (
            "unmapped",
            |_, _, t| {
                t.push(T(
                    "model.layers.0.mlp.extra.weight".into(),
                    "BF16",
                    vec![2, 2],
                    vec![0; 8],
                ))
            },
            &["model.layers.0.mlp.extra.weight"],
        ),
        (
            "block_past_n_layer",
            |_, _, t| {
                t.push(T(
                    format!("model.layers.{LAYERS}.input_layernorm.weight"),
                    "BF16",
                    vec![HIDDEN],
                    vec![0; 2 * HIDDEN],
                ))
            },
            &["model.layers.2.input_layernorm.weight"],
        ),
        (
            "non_canonical_block",
            |_, _, t| {
                t.push(T(
                    "model.layers.01.input_layernorm.weight".into(),
                    "BF16",
                    vec![HIDDEN],
                    vec![0; 2 * HIDDEN],
                ))
            },
            &["model.layers.01"],
        ),
        (
            "mixed",
            |_, _, t| {
                t[0] = T(
                    "model.embed_tokens.weight".into(),
                    "F16",
                    vec![VOCAB, HIDDEN],
                    vec![0; 2 * VOCAB * HIDDEN],
                )
            },
            &["more than one dtype"],
        ),
        (
            "f32_matrices",
            |_, _, t| {
                for x in t.iter_mut().filter(|x| x.2.len() == 2) {
                    x.1 = "F32";
                    x.3 = vec![0; x.3.len() * 2];
                }
            },
            &["F32", "round"],
        ),
        (
            "int_norm",
            |_, _, t| {
                t[1] = T(
                    "model.norm.weight".into(),
                    "I32",
                    vec![HIDDEN],
                    vec![0; 4 * HIDDEN],
                )
            },
            &["model.norm.weight", "I32"],
        ),
        (
            "pre",
            |_, t, _| {
                t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("\\p{N}{1,3}")
            },
            &["regex"],
        ),
        (
            "lowercase",
            |_, t, _| t["normalizer"] = json!({"type": "Lowercase"}),
            &["normalizer"],
        ),
        (
            "byte_fallback",
            |_, t, _| t["model"]["byte_fallback"] = json!(true),
            &["byte_fallback"],
        ),
        (
            "template_pp",
            |_, t, _| t["post_processor"] = json!({"type": "RobertaProcessing"}),
            &["RobertaProcessing"],
        ),
        (
            "no_merges",
            |_, t, _| t["model"]["merges"] = json!([]),
            &["merges"],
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
fn files_the_converter_would_read_differently_are_refused() {
    // `Qwen2Model.set_vocab` tries SentencePiece first too: a
    // `tokenizer.model` wins over `tokenizer.json`, and one the library
    // could not load is refused.
    let d = checkpoint("spm", |_, _, _| {});
    d.write("tokenizer.model", b"x");
    assert!(refusal(&d).contains("tokenizer.model"));
    d.write(
        "tokenizer.model",
        super::sentencepiece::tests::encode_model(&[("<unk>", 0.0, 2)], false),
    );
    let f = open(&d).unwrap();
    assert_eq!(f.metadata_str("tokenizer.ggml.model"), Some("llama"));
    assert!(f.metadata("tokenizer.ggml.merges").is_none());

    let d = checkpoint("st_modules", |_, _, _| {});
    d.write("modules.json", b"[]");
    assert!(refusal(&d).contains("modules.json"));

    let d = checkpoint("Qwen3-Reranker-0.6B", |_, _, _| {});
    assert!(refusal(&d).contains("reranker"));

    let d = checkpoint("no_weights", |_, _, _| {});
    std::fs::remove_file(d.0.join("model.safetensors")).unwrap();
    assert!(refusal(&d).contains("model.safetensors"));
}

/// Shards behind an index read as one namespace; the matrices are
/// served from each shard's own mapping.
#[test]
fn a_sharded_checkpoint_reads_across_its_shards() {
    let d = checkpoint("sharded", |_, _, _| {});
    std::fs::remove_file(d.0.join("model.safetensors")).unwrap();
    let all = qwen3_tensors();
    let (a, b): (Vec<T>, Vec<T>) = all.into_iter().partition(|t| !t.0.contains("layers.1."));
    let mut map = serde_json::Map::new();
    for (file, part) in [
        ("model-00001-of-00002.safetensors", &a),
        ("model-00002-of-00002.safetensors", &b),
    ] {
        d.write(file, safetensors(part));
        for t in part.iter() {
            map.insert(t.0.clone(), json!(file));
        }
    }
    d.json(
        "model.safetensors.index.json",
        &json!({"metadata": {}, "weight_map": map}),
    );
    let f = open(&d).unwrap();
    assert_eq!(f.tensor_count(), 3 + LAYERS * 11);
    assert_eq!(f.shard_count(), 3, "the synthesized file plus two shards");
    assert!(f.tensor_bytes("blk.1.ffn_down.weight").is_ok());
    assert!(f.tensor_bytes("blk.0.ffn_down.weight").is_ok());
}

#[test]
fn a_directory_without_a_config_is_refused_by_name() {
    let d = Dir::new("empty");
    assert!(refusal(&d).contains("config.json"));
}
