use super::ArchFacts;
use crate::test_source::StubSource;
use frink_gguf::GgufValue;

const ROWS: [&str; 3] = ["bailingmoe", "bailingmoe2", "deepseek"];
const LAYERS: usize = 3;

type Set<'a> = &'a [(&'a str, Option<GgufValue>)];

/// A file each row's `load_arch_hparams` and `load_arch_tensors`
/// accept, with `set` replacing keys (`None` drops one).
fn file(arch: &str, set: Set) -> StubSource {
    let mut keys = vec![
        ("expert_count", Some(GgufValue::U32(4))),
        ("expert_used_count", Some(GgufValue::U32(2))),
        ("expert_shared_count", Some(GgufValue::U32(1))),
        ("expert_gating_func", Some(GgufValue::U32(2))),
        ("leading_dense_block_count", Some(GgufValue::U32(1))),
    ];
    for (k, v) in set {
        let slot = keys
            .iter_mut()
            .find(|(have, _)| have == k)
            .expect("a known key");
        slot.1 = v.clone();
    }
    keys.into_iter()
        .fold(StubSource::with_tensors(&[]), |src, (k, v)| match v {
            Some(v) => src.with_key(&format!("{arch}.{k}"), v),
            None => src,
        })
}

fn refusal(arch: &str, set: Set) -> Option<String> {
    ArchFacts::of(arch)
        .rules
        .refusal(&file(arch, set), arch, LAYERS)
}

fn assert_refused(arch: &str, set: Set, want: &[&str]) {
    let got = refusal(arch, set);
    for w in want {
        assert!(
            got.as_deref().is_some_and(|r| r.contains(w)),
            "{arch} {set:?}: {got:?} should name {w:?}"
        );
    }
}

#[test]
fn a_complete_file_loads_on_each_row() {
    for arch in ROWS {
        assert_eq!(refusal(arch, &[]), None, "{arch}");
    }
}

/// `bailingmoe.cpp:7`, `bailingmoe2.cpp:8`, `deepseek.cpp:7`.
#[test]
fn an_absent_expert_shared_count_is_refused_by_name() {
    for (arch, line) in [
        ("bailingmoe", "bailingmoe.cpp:7"),
        ("bailingmoe2", "bailingmoe2.cpp:8"),
        ("deepseek", "deepseek.cpp:7"),
    ] {
        assert_refused(
            arch,
            &[("expert_shared_count", None)],
            &[&format!("`{arch}.expert_shared_count` is absent"), line],
        );
    }
}

/// `bailingmoe2.cpp:11` only: `bailingmoe` and `deepseek` hardcode
/// SOFTMAX (`bailingmoe.cpp:137`, `deepseek.cpp:154`) and never read
/// the key.
#[test]
fn an_absent_expert_gating_func_is_refused_on_bailingmoe2_alone() {
    assert_refused(
        "bailingmoe2",
        &[("expert_gating_func", None)],
        &[
            "`bailingmoe2.expert_gating_func` is absent",
            "bailingmoe2.cpp:11",
        ],
    );
    for arch in ["bailingmoe", "deepseek"] {
        assert_eq!(
            refusal(arch, &[("expert_gating_func", None)]),
            None,
            "{arch}"
        );
    }
}

/// `bailingmoe.cpp:41-43`, `bailingmoe2.cpp:32`, `deepseek.cpp:50-52`;
/// an absent key is the zero the common loader fills in.
#[test]
fn a_zero_or_absent_expert_count_is_refused_by_name() {
    for arch in ROWS {
        for v in [Some(GgufValue::U32(0)), None] {
            assert_refused(
                arch,
                &[("expert_count", v)],
                &["expert_count` is 0", &format!("{arch}.cpp:")],
            );
        }
    }
}

/// `bailingmoe.cpp:44-46`, `bailingmoe2.cpp:33`, `deepseek.cpp:53-55`
/// (and `llama-model.cpp:1446` before them), the per-layer array read
/// at layer 0 as `hparams.n_expert_used()` reads it.
#[test]
fn a_zero_or_absent_expert_used_count_is_refused_by_name() {
    let zeros = GgufValue::Array(vec![GgufValue::U32(0); LAYERS]);
    for arch in ROWS {
        for v in [Some(GgufValue::U32(0)), Some(zeros.clone()), None] {
            assert_refused(
                arch,
                &[("expert_used_count", v)],
                &["expert_used_count` is 0", "llama-model.cpp:1446"],
            );
        }
    }
}

/// `deepseek.cpp:43`: the throw sits in the MoE branch, so a file
/// whose every layer is dense loads upstream with no experts, and
/// loads here; the Ling rows have no dense-only escape.
#[test]
fn an_all_dense_deepseek_is_not_refused_for_its_zero_experts() {
    let dense = [
        ("expert_count", None),
        ("expert_used_count", None),
        (
            "leading_dense_block_count",
            Some(GgufValue::U32(LAYERS as u32)),
        ),
    ];
    assert_eq!(refusal("deepseek", &dense), None);
    assert!(refusal("bailingmoe", &dense).is_some());
    assert!(refusal("bailingmoe2", &dense).is_some());
}
