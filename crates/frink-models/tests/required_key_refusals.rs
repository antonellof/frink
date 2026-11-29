//! A key llama.cpp's `load_arch_hparams` reads REQUIRED (`get_key` with
//! no `false`) is refused by name when the file lacks it, never
//! defaulted (ADR 0002, #620).
//!
//! Each fixture is its architecture's synthetic file with that one key
//! left out (or, for the `*_noused` ones and the `granitemoe_*` count
//! ones, an expert count upstream asserts on); libllama refuses each of
//! them too (`tools/oracle/fixtures.tsv` holds them `both-fail`).

mod common;
use common::graph_fixture_path;
use frink_models::{LoadError, ModelConfig};

/// `ModelConfig::from_gguf` on `fixture` is refused, naming `key` and
/// `line`.
fn assert_refused_by_name(fixture: &str, key: &str, line: &str) {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(fixture)).expect("opens");
    assert_names(
        fixture,
        ModelConfig::from_gguf(&file).map(|_| ()),
        key,
        line,
    );
}

/// `got` is a named refusal (a required key or an impossible count)
/// whose message holds `key` and `line`.
fn assert_names(fixture: &str, got: Result<(), LoadError>, key: &str, line: &str) {
    match got {
        Err(e @ (LoadError::UnsupportedFeature(..) | LoadError::ImplausibleHparam(..))) => {
            let msg = e.to_string();
            assert!(msg.contains(key), "{fixture}: {msg}");
            assert!(msg.contains(line), "{fixture}: {msg}");
        }
        Err(other) => panic!("{fixture}: expected `{key}` refused by name, got {other:?}"),
        Ok(()) => panic!("{fixture}: loaded with `{key}` as it is"),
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

/// `expert_used_count` 0 or absent on a file with experts: libllama
/// aborts in the common loader (`llama-model.cpp:1446`, measured) before
/// any graph's own throw would (#650), and so does frink, by the same
/// line (#655). `granitemoe_noused` is the case #655 was filed for: the
/// key absent, which frink defaulted to 2.
#[test]
fn a_moe_file_routing_to_zero_experts_is_refused_by_name() {
    for fixture in [
        "bailingmoe_noused",
        "bailingmoe2_noused",
        "deepseek_noused",
        "granitemoe_noused",
    ] {
        let arch = fixture.split('_').next().unwrap();
        assert_refused_by_name(
            fixture,
            &format!("'{arch}.expert_used_count' = 0"),
            "llama-model.cpp:1446",
        );
    }
}

/// Every other assert of the common loader's expert block
/// (`llama-model.cpp:1443-1455`), one fixture each; the dumper aborts on
/// each at the line named here (#655).
#[test]
fn a_file_failing_a_common_expert_assert_is_refused_by_name() {
    for (fixture, key, line) in [
        (
            "granitemoe_1025e",
            "'granitemoe.expert_count' = 1025",
            "llama-model.cpp:1443",
        ),
        (
            "granitemoe_overused",
            "'granitemoe.expert_used_count' = 5",
            "llama-model.cpp:1444",
        ),
        (
            "granitemoe_groups4",
            "'granitemoe.expert_group_count' = 4",
            "llama-model.cpp:1447",
        ),
        (
            "granitemoe_groups3",
            "'granitemoe.expert_group_count' = 3",
            "llama-model.cpp:1449",
        ),
        (
            "granitemoe_nogroupused",
            "'granitemoe.expert_group_used_count' = 0",
            "llama-model.cpp:1450",
        ),
        (
            "granitemoe_groupused2",
            "'granitemoe.expert_group_used_count' = 2",
            "llama-model.cpp:1451",
        ),
        (
            "granitemoe_dense_groups",
            "'granitemoe.expert_group_count' = 2",
            "llama-model.cpp:1455",
        ),
    ] {
        assert_refused_by_name(fixture, key, line);
    }
}

/// The MLA engine reads the same keys through the same check: it
/// defaulted an absent used count to 6 (#655).
#[test]
fn the_mla_engine_refuses_a_moe_file_without_a_used_count() {
    let fixture = "deepseek2_noused";
    let file = frink_gguf::GgufFile::open(graph_fixture_path(fixture)).expect("opens");
    assert_names(
        fixture,
        frink_models::mla_gguf_loader::load_mla_engine(&file).map(|_| ()),
        "'deepseek2.expert_used_count' = 0",
        "llama-model.cpp:1446",
    );
}
