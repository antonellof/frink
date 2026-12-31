use super::load::read_hparams;
use super::*;
use crate::loader::required::testing::Edited;
use crate::loader::LoadError;
use frink_gguf::GgufValue::{self, Array, Bool, U32};
use frink_gguf::ShardedGguf;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

fn open(name: &str) -> ShardedGguf {
    ShardedGguf::open(format!("{DIR}/{name}.gguf")).unwrap()
}

fn read(
    file: &ShardedGguf,
    edits: &[(&str, Option<GgufValue>)],
) -> Result<Glm5NextHparams, LoadError> {
    let edits = edits
        .iter()
        .map(|(k, v)| (format!("{GLM5_NEXT_ARCH}.{k}"), v.clone()))
        .collect();
    read_hparams(&Edited { file, edits }).map(|h| h.hp)
}

#[test]
fn the_fixtures_headers_read_as_they_were_written() {
    use LayerKind::{Latent, Linear};
    let (own, shared) = (Latent { indexer: true }, Latent { indexer: false });
    let hp = read(&open("glm5_next_tiny"), &[]).unwrap();
    assert_eq!(
        hp.layers,
        [Linear, Linear, own, Linear, shared, own, Linear]
    );
    assert_eq!((hp.index.block, hp.index.kept), (4, 2));
    assert_eq!(hp.kda.gate_lower_bound, Some(-3.0));
    // Without the array every latent layer has an indexer of its own, and
    // without the bound the decay is the softplus.
    let hp = read(&open("glm5_next_open_tiny"), &[]).unwrap();
    assert_eq!(hp.layers, [Linear, Linear, own, Linear, own, own, Linear]);
    assert_eq!((hp.index.block, hp.index.kept), (3, 2));
    assert_eq!(hp.kda.gate_lower_bound, None);
    let hp = read(&open("glm5_next_dense_tiny"), &[]).unwrap();
    assert_eq!(hp.n_expert, 0);
}

/// `glm5-next.cpp:38-41`: the shared experts and dense layers take the
/// routed experts' limits when they have none of their own, and no limits
/// at all are no clamp.
#[test]
fn the_shared_experts_limits_default_to_the_routed_ones() {
    let file = open("glm5_next_tiny");
    let clamps = |gone: &[&str]| {
        let edits = gone.iter().map(|k| (format!("glm5-next.{k}"), None));
        let file = Edited {
            file: &file,
            edits: edits.collect(),
        };
        read_hparams(&file).unwrap().clamps
    };
    let limit = |act| match act {
        frink_moe::GluAct::SwigluClamped { limit, .. } => Some(limit),
        _ => None,
    };
    let both = clamps(&[]);
    assert_eq!(limit(both.routed(1)), Some(3.0));
    assert_eq!(limit(both.dense(1)), Some(5.5));
    let routed = clamps(&["swiglu_clamp_shexp"]);
    assert_eq!(limit(routed.dense(1)), Some(3.0));
    let none = clamps(&["swiglu_clamp_exp", "swiglu_clamp_shexp"]);
    assert_eq!((limit(none.routed(1)), limit(none.dense(1))), (None, None));
}

/// Every assertion of `load_arch_hparams`, and every form this engine does
/// not have, by the name of what is wrong.
#[test]
fn a_header_that_cannot_be_served_is_refused_by_name() {
    let file = open("glm5_next_tiny");
    let n = |v: u32| Some(U32(v));
    let counts = |v: &[u32]| Some(Array(v.iter().map(|&v| U32(v)).collect()));
    let bools = |v: &[bool]| Some(Array(v.iter().map(|&b| Bool(b)).collect()));
    let zero = [
        "attention.head_count",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.kpool",
        "attention.indexer.top_k",
        "attention.key_length_mla",
        "attention.kv_lora_rank",
        "attention.q_lora_rank",
        "attention.value_length_mla",
        "embedding_length",
        "expert_shared_count",
        "feed_forward_length",
        "hyper_connection.sinkhorn_iterations",
        "kda.head_dim",
        "ssm.conv_kernel",
    ];
    let required = [
        "attention.head_count_kv",
        "attention.indexer.kpool",
        "attention.indexer.top_k",
        "attention.key_length_mla",
        "attention.layer_norm_epsilon",
        "attention.layer_norm_rms_epsilon",
        "expert_feed_forward_length",
        "expert_shared_count",
        "hyper_connection.count",
        "hyper_connection.epsilon",
        "kda.head_dim",
        "rope.dimension_count",
        "ssm.conv_kernel",
    ];
    let mut cases: Vec<(&str, Option<GgufValue>, &str)> = Vec::new();
    cases.extend(zero.map(|k| (k, n(0), k)));
    cases.extend(required.map(|k| (k, None, k)));
    let kv = "attention.head_count_kv";
    let types = "attention.indexer.types";
    cases.extend([
        ("hyper_connection.count", n(3), "asserts 4"),
        ("attention.indexer.kpool", n(1), "above 1"),
        ("attention.indexer.kpool", n(3), "divide"),
        (
            "attention.indexer.kpool_select_tail",
            Some(Bool(false)),
            "kpool_select_tail",
        ),
        (kv, counts(&[0, 0, 2, 0, 1, 1, 0]), "holds 2"),
        (kv, counts(&[0; 7]), "every layer is linear"),
        (kv, counts(&[0, 0, 1]), "head_count_kv"),
        (types, bools(&[false; 7]), "none before it"),
        (types, bools(&[true; 3]), "3 entries"),
        ("rope.dimension_count", n(8), "no rotation"),
        ("attention.key_length", n(8), "attention.key_length"),
        ("attention.value_length", n(8), "attention.value_length"),
        ("ssm.conv_kernel", n(1), "ssm.conv_kernel"),
        ("expert_gating_func", n(1), "expert_gating_func"),
        ("expert_group_count", n(2), "expert_group"),
        ("expert_used_count", n(0), "expert_used_count"),
        ("expert_feed_forward_length", n(0), "routed layer 2"),
        ("nextn_predict_layers", n(7), "nextn_predict_layers"),
        ("block_count", n(u32::MAX), "block_count"),
    ]);
    for (name, value, says) in cases {
        let Err(err) = read(&file, &[(name, value.clone())]) else {
            panic!("{name} = {value:?} must be refused");
        };
        let err = err.to_string();
        assert!(err.contains(says), "{name} = {value:?}: {err}");
    }
}

/// The fixture `name` with `old` replaced by `new` of the same length,
/// loaded.
fn patched(name: &str, old: &str, new: &str) -> LoadError {
    let (old, new) = (old.as_bytes(), new.as_bytes());
    assert_eq!(old.len(), new.len());
    let mut bytes = std::fs::read(format!("{DIR}/{name}.gguf")).unwrap();
    let at = bytes.windows(old.len()).position(|w| w == old);
    let at = at.expect("the fixture has it");
    bytes[at..at + new.len()].copy_from_slice(new);
    let path = std::env::temp_dir().join(format!("frink_{name}_{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let loaded = ShardedGguf::open(&path)
        .map_err(LoadError::from)
        .and_then(|file| load_glm5_next_engine(&file, None));
    std::fs::remove_file(&path).unwrap();
    loaded.err().expect("refused")
}

/// Upstream loads it and then reads the separate three it left null.
#[test]
fn a_fused_projection_of_a_linear_layer_is_refused_by_name() {
    let (old, new) = ("blk.0.ffn_gate.weight", "blk.0.attn_qkv.weight");
    let err = patched("glm5_next_tiny", old, new).to_string();
    assert!(err.contains("`attn_qkv`"), "{err}");
}

/// The MTP head alone is a draft model upstream, not a text model with its
/// tensors missing.
#[test]
fn a_file_with_the_mtp_head_alone_is_refused_by_name() {
    let (old, new) = ("blk.0.attn_norm.weight", "blk.0.attn_gone.weight");
    let err = patched("glm5_next_mtp_tiny", old, new).to_string();
    assert!(err.contains("MTP head alone"), "{err}");
}

/// The output reads the plain mean, summed in the streams' order.
#[test]
fn the_head_reads_the_mean_of_the_streams() {
    let streams = [1.0, -2.0, 3.0, 4.0, 5.0, 0.5, 7.0, 1.5];
    assert_eq!(crate::models::deepseek4::hc::mean(&streams, 4), [4.0, 1.0]);
}
