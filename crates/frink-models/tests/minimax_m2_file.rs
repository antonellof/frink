//! What a `minimax-m2` file holds: plain grouped-query attention with a
//! whole-vector QK norm, partial rotation and a sigmoid router with a bias,
//! and no MTP tensor. It runs on the generic path
//! (`tests/minimax_m2_graphs.rs`). `minimax-m3` is another architecture, on
//! an engine of its own (`tests/minimax_m3_graphs.rs`).
//!
//! The fixture is a 2-layer, 32-wide, 6-expert checkpoint, shaped from
//! `minimax-m2.cpp` and `conversion/minimax.py`:
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_minimax_fixture.py \
//!     crates/frink-models/tests/fixtures/minimax_m2_tiny.gguf
//! ```

use frink_gguf::TensorSource;
use frink_models::capability::{resolve_architecture, resolve_profile, ArchPath, QkNormStyle};
use frink_models::ModelConfig;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/minimax_m2_tiny.gguf"
);

fn open() -> frink_gguf::GgufFile {
    frink_gguf::GgufFile::open(FIXTURE).expect("fixture opens")
}

/// The fixture is a real `minimax-m2` file and carries no MTP anything —
/// otherwise the rest of this suite would be arguing with a strawman.
#[test]
fn a_valid_minimax_checkpoint_carries_no_mtp_tensors() {
    let file = open();
    assert_eq!(
        file.metadata_str("general.architecture"),
        Some("minimax-m2")
    );
    assert!(
        file.metadata("minimax-m2.nextn_predict_layers").is_none(),
        "gguf-py's MINIMAXM2 has no NEXTN entry; the key cannot be written"
    );
    for l in 0..2 {
        for suffix in [
            "nextn.eh_proj",
            "nextn.embed_tokens",
            "nextn.enorm",
            "nextn.hnorm",
            "nextn.shared_head_head",
            "nextn.shared_head_norm",
        ] {
            let name = format!("blk.{l}.{suffix}.weight");
            assert!(
                file.find_tensor(&name).is_none(),
                "{name} must not exist: minimax-m2.cpp creates no MTP tensor"
            );
        }
    }
}

/// Plain GQA with a whole-vector Q/K norm and partial RoPE — the three
/// facts that decide whether the generic path is even the right shape.
///
/// `attn_q_norm` at `n_head * head_dim` is the discriminator: Qwen3 and
/// GLM-4.5 store a `head_dim`-wide per-head vector here, and M3 does too.
/// M2 does not.
#[test]
fn minimax_m2_is_plain_gqa_with_whole_vector_qk_norm_and_partial_rope() {
    let file = open();
    let head_dim = file
        .metadata_u64("minimax-m2.attention.key_length")
        .unwrap() as usize;
    let n_head = file
        .metadata_u64("minimax-m2.attention.head_count")
        .unwrap() as usize;
    let n_head_kv = file
        .metadata_u64("minimax-m2.attention.head_count_kv")
        .unwrap() as usize;
    let rope_dim = file
        .metadata_u64("minimax-m2.rope.dimension_count")
        .unwrap() as usize;

    assert!(
        rope_dim < head_dim,
        "minimax-m2.cpp:51 -- head_dim 128 but n_rot 64; RoPE is partial"
    );

    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
    ] {
        assert!(file.find_tensor(name).is_some(), "{name} must exist");
    }
    // No MLA pair, and no attention bias: create_tensor_qkv marks q/k/v
    // bias NOT_REQUIRED and MiniMax-M2 ships none.
    for name in [
        "blk.0.attn_kv_a_mqa.weight",
        "blk.0.attn_kv_b.weight",
        "blk.0.attn_q.bias",
        "blk.0.attn_k.bias",
        "blk.0.attn_v.bias",
    ] {
        assert!(file.find_tensor(name).is_none(), "{name} must not exist");
    }

    let q_norm = file
        .find_tensor("blk.0.attn_q_norm.weight")
        .expect("attn_q_norm is required (minimax-m2.cpp:30)");
    let k_norm = file
        .find_tensor("blk.0.attn_k_norm.weight")
        .expect("attn_k_norm is required (minimax-m2.cpp:31)");
    assert_eq!(
        q_norm.shape[0] as usize,
        n_head * head_dim,
        "whole-vector Q norm, not per-head: minimax-m2.cpp:30"
    );
    assert_eq!(
        k_norm.shape[0] as usize,
        n_head_kv * head_dim,
        "whole-vector K norm, not per-head: minimax-m2.cpp:31"
    );
    assert_ne!(
        q_norm.shape[0] as usize, head_dim,
        "a head_dim-wide q_norm would make this Qwen3's per-head style, which M2 is not"
    );
}

/// Every layer is MoE, the router bias is present, and the two hparams
/// `minimax-m2.cpp` deliberately does NOT read are absent.
#[test]
fn minimax_m2_moe_is_the_routing_frink_already_has() {
    let file = open();
    for key in [
        // conversion/minimax.py writes both only for M3 (:70-71), and
        // minimax-m2.cpp reads neither.
        "minimax-m2.expert_weights_scale",
        "minimax-m2.expert_weights_norm",
        // No leading dense block, no shared expert.
        "minimax-m2.leading_dense_block_count",
        "minimax-m2.expert_shared_count",
    ] {
        assert!(file.metadata(key).is_none(), "{key} must not exist");
    }
    // It DOES carry the gating function, and must: llama.cpp's default
    // is GATING_FUNC_TYPE_NONE, which hits GGML_ABORT in build_moe_ffn
    // (llama-graph.cpp:2019). A runnable M2 file always has this key.
    assert_eq!(
        file.metadata_u64("minimax-m2.expert_gating_func"),
        Some(2),
        "2 == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID"
    );
    for l in 0..2 {
        for name in [
            format!("blk.{l}.ffn_gate_inp.weight"),
            format!("blk.{l}.exp_probs_b.bias"),
            format!("blk.{l}.ffn_gate_exps.weight"),
            format!("blk.{l}.ffn_up_exps.weight"),
            format!("blk.{l}.ffn_down_exps.weight"),
            // M2 keeps a real ffn_norm, unlike glm4moe.
            format!("blk.{l}.ffn_norm.weight"),
        ] {
            assert!(file.find_tensor(&name).is_some(), "{name} must exist");
        }
        assert!(
            file.find_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"))
                .is_none(),
            "M2 has no shared expert (minimax-m2.cpp:23-40)"
        );
    }
}

/// It runs, since it has a libllama golden.
#[test]
fn minimax_m2_loads_on_the_generic_path() {
    let file = open();
    let config = ModelConfig::from_gguf(&file).expect("audited: the header parses");
    assert_eq!(config.moe.n_experts, 6);
    assert!(frink_models::capability::is_audited_generic("minimax-m2"));
}

/// They run on different engines and differ in their QK norm.
#[test]
fn m2_and_m3_are_not_the_same_architecture() {
    assert!(matches!(
        resolve_architecture("minimax-m2"),
        Some(ArchPath::GenericGqa { .. })
    ));
    assert!(matches!(
        resolve_architecture("minimax-m3"),
        Some(ArchPath::DedicatedOnly { .. })
    ));

    // minimax-m2.cpp:30 is `n_embd_head_k * n_head` wide; minimax-m3.cpp:54
    // is `n_embd_head_k`, with llama.cpp's own comment "per-head QK-norm".
    assert_eq!(
        resolve_profile("minimax-m2").map(|p| p.qk_norm),
        Some(QkNormStyle::WholeVector)
    );
    assert_eq!(
        resolve_profile("minimax-m3").map(|p| p.qk_norm),
        Some(QkNormStyle::PerHead)
    );
}
