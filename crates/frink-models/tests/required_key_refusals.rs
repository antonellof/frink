//! A key llama.cpp's `load_arch_hparams` reads REQUIRED (`get_key` with
//! no `false`) is refused by name when the file lacks it, never
//! defaulted (ADR 0002, #620).
//!
//! Each fixture is its architecture's synthetic file with that one key
//! left out (or, for the `*_noused` ones, an expert count upstream throws
//! on); libllama refuses each of them too (`tools/oracle/fixtures.tsv`
//! holds them `both-fail`).

mod common;
use common::graph_fixture_path;
use frink_models::{LoadError, ModelConfig};

/// `ModelConfig::from_gguf` on `fixture` is refused, naming `key` and
/// `line`.
fn assert_refused_by_name(fixture: &str, key: &str, line: &str) {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(fixture)).expect("opens");
    match ModelConfig::from_gguf(&file) {
        Err(LoadError::UnsupportedFeature(_, msg)) => {
            assert!(msg.contains(key), "{fixture}: {msg}");
            assert!(msg.contains(line), "{fixture}: {msg}");
        }
        Err(other) => panic!("{fixture}: expected `{key}` refused by name, got {other:?}"),
        Ok(_) => panic!("{fixture}: loaded with `{key}` as it is"),
    }
}

#[test]
fn a_file_without_a_required_key_is_refused_by_name() {
    for (fixture, key, line) in [
        ("afmoe_noshared", "afmoe.expert_shared_count", "afmoe.cpp:7"),
        // #650.
        (
            "bailingmoe_noshared",
            "bailingmoe.expert_shared_count",
            "bailingmoe.cpp:7",
        ),
        (
            "bailingmoe2_noshared",
            "bailingmoe2.expert_shared_count",
            "bailingmoe2.cpp:8",
        ),
        (
            "bailingmoe2_nogating",
            "bailingmoe2.expert_gating_func",
            "bailingmoe2.cpp:11",
        ),
        (
            "deepseek_noshared",
            "deepseek.expert_shared_count",
            "deepseek.cpp:7",
        ),
        (
            "exaone_moe_nogating",
            "exaone-moe.expert_gating_func",
            "exaone-moe.cpp:16",
        ),
        (
            "laguna_nodense",
            "laguna.leading_dense_block_count",
            "laguna.cpp:14",
        ),
        (
            "muse_glimmer_nowindow",
            "muse-glimmer.attention.sliding_window",
            "muse-glimmer.cpp:5",
        ),
    ] {
        assert_refused_by_name(fixture, key, line);
    }
}

/// `expert_used_count = 0` on a file with experts: libllama aborts in the
/// common loader (`llama-model.cpp:1446`, measured) before the graph's own
/// throw would (#650).
#[test]
fn a_moe_file_routing_to_zero_experts_is_refused_by_name() {
    for (fixture, key, line) in [
        (
            "bailingmoe_noused",
            "bailingmoe.expert_used_count` is 0",
            "bailingmoe.cpp:41-46",
        ),
        (
            "bailingmoe2_noused",
            "bailingmoe2.expert_used_count` is 0",
            "bailingmoe2.cpp:32-33",
        ),
        (
            "deepseek_noused",
            "deepseek.expert_used_count` is 0",
            "deepseek.cpp:50-55",
        ),
    ] {
        assert_refused_by_name(fixture, key, line);
    }
}
