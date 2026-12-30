use super::load::read_hparams;
use super::*;
use crate::loader::required::testing::Edited;
use crate::loader::LoadError;
use frink_gguf::GgufValue::{self, Array, Bool, String as Str, F32, I32, U32, U64};
use frink_gguf::ShardedGguf;

fn open(name: &str) -> ShardedGguf {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    ShardedGguf::open(format!("{dir}/{name}.gguf")).unwrap()
}

fn read(
    file: &ShardedGguf,
    edits: &[(&str, Option<GgufValue>)],
) -> Result<Qwen4expHparams, LoadError> {
    let edits = edits
        .iter()
        .map(|(k, v)| (format!("{QWEN4EXP_ARCH}.{k}"), v.clone()))
        .collect();
    read_hparams(&Edited { file, edits }).map(|h| h.hp)
}

/// The plain fixture's, for a test that sets what it needs over them.
pub(super) fn plain_hparams() -> Qwen4expHparams {
    read(&open("qwen4exp_tiny"), &[]).unwrap()
}

#[test]
fn the_fixtures_headers_read_as_they_were_written() {
    use LayerKind::{Full, Linear};
    let cut = Full { block: Some(4) };
    let hp = plain_hparams();
    let whole = Full { block: None };
    assert_eq!(
        hp.layers,
        [Linear, Linear, cut, Linear, Linear, whole, cut],
        "from the array, and a ratio of 0 reads everything"
    );
    assert_eq!((hp.streams, hp.index_blocks), (3, 2));
    // By interval, when there is no array.
    let hp = read(&open("qwen4exp_merged_tiny"), &[]).unwrap();
    let four = [Linear, Linear, Linear, cut];
    assert_eq!(hp.layers, [four, four].concat());
    let every_2nd = [("full_attention_interval", Some(U32(8)))];
    let hp = read(&open("qwen4exp_merged_tiny"), &every_2nd).unwrap();
    assert_eq!(hp.layers[3], Linear);
    // Absent, it is 4.
    let absent = [("full_attention_interval", None)];
    let hp = read(&open("qwen4exp_merged_tiny"), &absent).unwrap();
    assert_eq!(hp.layers, [four, four].concat());
    let hp = read(&open("qwen4exp_dense_tiny"), &[]).unwrap();
    assert_eq!((hp.n_expert, hp.index_blocks), (0, 0));
}

/// `ple.head_offsets` and the like may be longer than the heads.
#[test]
fn entries_past_the_last_hash_head_are_dead() {
    let file = open("qwen4exp_tiny");
    let long = Array([0, 53, 112, 173, 0, 0].map(U64).to_vec());
    let ple = |edits: Vec<(String, Option<GgufValue>)>| {
        let file = Edited { file: &file, edits };
        read_hparams(&file).unwrap().ple.expect("a table")
    };
    let edited = ple(vec![("qwen4exp.ple.head_offsets".into(), Some(long))]);
    assert_eq!(edited, ple(vec![]));
    assert_eq!(edited.hash.n_rows(), 53 + 59 + 61 + 67);
}

/// Every throw of `load_arch_hparams`, and every form this engine does
/// not have, by the name of what is wrong.
#[test]
fn a_header_that_cannot_be_served_is_refused_by_name() {
    let file = open("qwen4exp_tiny");
    let n = |v: u32| Some(U32(v));
    let list = |v: &[u64]| Some(Array(v.iter().map(|&v| U64(v)).collect()));
    let counts = |v: &[u32]| Some(Array(v.iter().map(|&v| U32(v)).collect()));
    let zero = [
        "ssm.conv_kernel",
        "ssm.inner_size",
        "ssm.state_size",
        "ssm.time_step_rank",
        "ssm.group_count",
        "hyper_connection.low_rank",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "attention.head_count",
        "embedding_length",
        "ple.conv_kernel",
        "ple.heads_per_ngram",
        "embedding_length_per_layer_input",
    ];
    let required = [
        "hyper_connection.count",
        "hyper_connection.low_rank",
        "attention.indexer.top_k",
        "attention.layer_norm_rms_epsilon",
        "rope.dimension_sections",
        "ssm.state_size",
        "ple.ngram_size",
        "ple.eos_token_id",
        "ple.layer_multipliers",
        "ple.head_offsets",
        "ple.head_vocab_sizes",
    ];
    let mut cases: Vec<(&str, Option<GgufValue>, &str)> = Vec::new();
    cases.extend(zero.map(|k| (k, n(0), k)));
    cases.extend(required.map(|k| (k, None, k)));
    let ratios = "attention.compress_ratios";
    let recurrent = "attention.recurrent_layers";
    let bools = |v: &[bool]| Some(Array(v.iter().map(|&b| Bool(b)).collect()));
    cases.extend([
        ("hyper_connection.count", n(1), "greater than one"),
        (ratios, counts(&[0, 0, 4, 0, 0, 0, 2]), "one block size"),
        (ratios, counts(&[0, 0, 1, 0, 0, 0, 1]), "above 1"),
        (ratios, counts(&[0, 0, 3, 0, 0, 0, 3]), "divide"),
        (ratios, counts(&[0, 0, 4]), "array of 3"),
        (recurrent, bools(&[true; 3]), "3 entries"),
        (recurrent, Some(Bool(true)), "not an array"),
        ("ple.layers", counts(&[0, 1]), "one is supported"),
        ("ple.layers", counts(&[7]), "ple.layers"),
        ("ple.layers", counts(&[2]), "not a linear-attention layer"),
        ("ple.ngram_size", n(1), "ple.ngram_size"),
        ("ple.ngram_size", n(9), "ple.ngram_size"),
        ("ple.heads_per_ngram", n(33), "ple.heads_per_ngram"),
        ("embedding_length_per_layer_input", n(16), "ple_key"),
        ("ple.layer_multipliers", list(&[3, 5]), "2 entries for 3"),
        ("ple.head_offsets", list(&[0, 53, 112]), "3 entries for 4"),
        ("ple.head_vocab_sizes", list(&[1, 1, 1]), "3 entries for 4"),
        ("ple.head_offsets", list(&[0, 52, 112, 173]), "overlap"),
        ("ple.head_vocab_sizes", list(&[53, 0, 61, 67]), "head 1"),
        (
            "ple.head_offsets",
            list(&[0, 53, 112, i32::MAX as u64 - 66]),
            "head 3",
        ),
        (
            "ple.head_offsets",
            list(&[u64::MAX, 53, 112, 173]),
            "head 0",
        ),
        ("attention.value_length", n(16), "value_length"),
        ("attention.head_count_kv", n(3), "head_count_kv"),
        ("rope.dimension_count", n(15), "rope.dimension_count"),
        ("rope.dimension_count", n(34), "rope.dimension_count"),
        ("rope.scaling.type", Some(Str("yarn".into())), "yarn"),
        ("rope.scaling.factor", Some(F32(2.0)), "scaling.factor"),
        ("expert_group_count", n(2), "expert_group"),
        ("expert_used_count", n(0), "expert_used_count"),
        ("nextn_predict_layers", n(7), "nextn_predict_layers"),
        ("block_count", n(u32::MAX), "block_count"),
        (
            "expert_feed_forward_length",
            Some(Array([32, 32, 32, 16, 32, 32, 32].map(I32).to_vec())),
            "layer to layer",
        ),
    ]);
    for (name, value, says) in cases {
        let Err(err) = read(&file, &[(name, value.clone())]) else {
            panic!("{name} = {value:?} must be refused");
        };
        let err = err.to_string();
        assert!(err.contains(says), "{name} = {value:?}: {err}");
    }
    let merged = open("qwen4exp_merged_tiny");
    let Err(err) = read(&merged, &[("full_attention_interval", n(0))]) else {
        panic!("an interval of 0 must be refused");
    };
    let err = err.to_string();
    assert!(err.contains("full_attention_interval"), "{err}");
}

/// The fixture `name` with `old` replaced by `new` of the same length,
/// loaded.
fn patched(name: &str, old: &[u8], new: &[u8]) -> Result<Qwen4expEngine, LoadError> {
    assert_eq!(old.len(), new.len());
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let mut bytes = std::fs::read(format!("{dir}/{name}.gguf")).unwrap();
    let at = bytes.windows(old.len()).position(|w| w == old);
    let at = at.expect("the fixture has it");
    bytes[at..at + new.len()].copy_from_slice(new);
    let id = new
        .iter()
        .fold(0u64, |h, &b| h.wrapping_mul(31) + u64::from(b));
    let path =
        std::env::temp_dir().join(format!("frink_qwen4exp_{}_{id:x}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let loaded = ShardedGguf::open(&path)
        .map_err(LoadError::from)
        .and_then(|file| load_qwen4exp_engine(&file, None));
    std::fs::remove_file(&path).unwrap();
    loaded
}

/// `tensor`'s header entry, stored F32, as `dtype`.
fn retyped(fixture: &str, tensor: &str, dims: &[u64], dtype: u32) -> Option<LoadError> {
    let entry = |t: u32| {
        let mut e = (tensor.len() as u64).to_le_bytes().to_vec();
        e.extend(tensor.as_bytes());
        e.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| e.extend(d.to_le_bytes()));
        e.extend(t.to_le_bytes());
        e
    };
    patched(fixture, &entry(0), &entry(dtype)).err()
}

/// ggml has no kernel for these operands in any type but F32, and
/// upstream throws on a scale of another.
#[test]
fn an_elementwise_operand_in_another_type_is_refused_by_name() {
    const F16: u32 = 1;
    for (fixture, tensor, dims) in [
        ("qwen4exp_tiny", "output_hc_norm.weight", &[32, 3][..]),
        ("qwen4exp_tiny", "blk.0.hc_ffn_norm.weight", &[32, 3]),
        ("qwen4exp_tiny", "blk.1.ple_norm_conv.weight", &[32, 3]),
        ("qwen4exp_tiny", "blk.2.attn_q_norm.weight", &[32]),
        ("qwen4exp_tiny", "blk.2.indexer.k_norm.weight", &[32]),
        ("qwen4exp_q8_tiny", "per_layer_token_embd.scale", &[1]),
    ] {
        match retyped(fixture, tensor, dims, F16) {
            Some(LoadError::UnsupportedDtype(name, _)) => assert_eq!(name, tensor),
            other => panic!("{tensor}: {:?}", other.map(|e| e.to_string())),
        }
    }
}

/// FP8, which the converter keeps from an FP8 checkpoint, is tag 43.
#[test]
fn an_fp8_weight_is_refused_by_its_tensors_name() {
    for (tensor, dims) in [
        ("per_layer_token_embd.weight", &[8, 245][..]),
        ("blk.2.attn_q.weight", &[32, 256]),
    ] {
        let err = retyped("qwen4exp_tiny", tensor, dims, 43).expect("refused");
        assert!(err.to_string().contains(tensor), "{err}");
    }
}

/// Tensors upstream takes and this engine does not are named, not
/// reported as others missing.
#[test]
fn a_merged_tensor_that_is_not_served_is_refused_by_name() {
    // Each takes the name of a later tensor as long as its own.
    for (fixture, old, new) in [
        ("tiny", "blk.3.attn_qkv.weight", "blk.2.attn_qkv.weight"),
        (
            "mtp_tiny",
            "blk.7.nextn.hc_head_up.weight",
            "blk.0.ffn_gate_up_exps.weight",
        ),
    ] {
        let err = patched(
            &format!("qwen4exp_{fixture}"),
            old.as_bytes(),
            new.as_bytes(),
        );
        let err = err.err().expect("refused").to_string();
        let name = new.trim_end_matches(".weight");
        let name = name.rsplit('.').next().unwrap();
        assert!(err.contains(&format!("`{name}`")), "{err}");
    }
}
