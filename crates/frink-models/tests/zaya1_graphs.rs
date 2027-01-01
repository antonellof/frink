//! ZAYA1 (`src/models/zaya1.cpp`) against libllama: attention whose queries
//! and keys go through two causal convolutions and whose second value head
//! reads the token before, and a router that hands its state from layer to
//! layer and may skip the expert.
//!
//! `scripts/make_zaya1_fixture.py` says what each file shows and how libllama
//! alone chose its seed. Each limit below is twice what 64 copies of the file,
//! every F32 tensor moved by one last bit, move libllama's own logits by: at
//! the prompt's last token and, second, at any of the 32 steps. They were
//! written down before the engine was.

mod common;
use common::engine_golden::{cut, greedy_of, read_golden, Golden, STEPS};
use common::zaya1::{load, open, streamed};
use common::{argmax, worst_vs};

/// A golden, its file, whether its cache is F16, and the two limits.
type Case = (&'static str, &'static str, bool, f32, f32);

const CASES: &[Case] = &[
    ("zaya1", "zaya1", false, 4.9e-5, 1.8e-4),
    ("zaya1_long", "zaya1", false, 5.1e-5, 2.5e-4),
    ("zaya1_f16", "zaya1", true, 1.2e-4, 1.0e-2),
    ("zaya1_f16_long", "zaya1", true, 2.9e-3, 3.1e-3),
    ("zaya1_wide", "zaya1_wide", false, 4.8e-5, 9.7e-5),
    ("zaya1_wide_long", "zaya1_wide", false, 6.2e-5, 6.2e-5),
    ("zaya1_wide_f16", "zaya1_wide", true, 3.1e-4, 3.8e-3),
    ("zaya1_wide_f16_long", "zaya1_wide", true, 4.4e-4, 7.5e-4),
];

/// The same prompt as the `_f16_long` goldens, which libllama took in four
/// batches.
const BATCHES: [usize; 4] = [100, 1, 40, 89];
const BATCH_CASES: &[Case] = &[
    ("zaya1_f16_batches", "zaya1", true, 2.9e-3, 3.1e-3),
    ("zaya1_wide_f16_batches", "zaya1_wide", true, 4.5e-4, 7.4e-4),
];

fn hold(&(name, _, _, first, limit): &Case, golden: &Golden, rows: &[Vec<f32>], route: &str) {
    let each: Vec<f32> = rows
        .iter()
        .zip(&golden.logits)
        .map(|(a, b)| worst_vs(a, b))
        .collect();
    let worst = each.iter().copied().fold(0f32, common::nan_max);
    eprintln!("{name} {route}: first {:e}, worst {worst:e}", each[0]);
    assert!(each[0] < first, "{name} {route}: first {:e}", each[0]);
    assert!(worst < limit, "{name} {route}: worst {worst:e}");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, golden.tokens, "{name} {route}");
}

/// The prompt whole, as libllama had it, then cut so that no batch is as long
/// as the next, then token by token: the convolutions' two rows and the value
/// of the token before cross every cut.
#[test]
fn every_cut_of_the_prompt_is_llama_cpps_answer() {
    for c in CASES {
        let (engine, g) = (load(c.1, c.2), read_golden(c.0));
        let n = g.prompt.len();
        for (route, batches) in [
            ("whole", vec![n]),
            ("cut", vec![1, 3, n - 4]),
            ("sevens", cut(&g.prompt, 7)),
            ("single tokens", vec![1; n]),
        ] {
            let rows = greedy_of(c.0, &engine, &g.prompt, &batches, STEPS);
            hold(c, &g, &rows, route);
        }
    }
}

/// The batches libllama took the prompt in, over the cache a run has.
#[test]
fn libllamas_own_batches_are_llama_cpps_answer() {
    for c in BATCH_CASES {
        let (engine, g) = (load(c.1, c.2), read_golden(c.0));
        let rows = greedy_of(c.0, &engine, &g.prompt, &BATCHES, STEPS);
        hold(c, &g, &rows, "batches");
    }
}

/// Experts read through a store of a few slots, their gate and up two halves
/// of one tensor, answer as the resident ones do. The goldens above are the
/// resident file's.
#[test]
fn streamed_experts_answer_as_resident_ones() {
    let resident = streamed("zaya1_q8", None);
    let small = streamed("zaya1_q8", Some(1 << 14));
    assert!(resident.expert_store().is_none());
    let store = small.expert_store().expect("the experts are streamed");
    assert_eq!(small.routed_expert_bytes(), resident.routed_expert_bytes());
    let prompt = read_golden("zaya1_long").prompt;
    let rows = |e| greedy_of("zaya1_q8", e, &prompt, &[prompt.len()], 8);
    assert_eq!(rows(&small), rows(&resident));
    assert!(store.stats().bytes_read > 0);
}

/// What `load_arch_hparams` throws on (`zaya1.cpp:10-18`); libllama refuses
/// both files (`tools/oracle/fixtures.tsv`).
#[test]
fn what_llama_cpp_throws_on_is_refused_by_name() {
    for (name, key, line) in [
        ("zaya1_three_taps", "ssm.conv_kernel", "zaya1.cpp:10"),
        ("zaya1_two_experts", "expert_used_count", "zaya1.cpp:15"),
    ] {
        let why = open(name, None).err().expect(name).to_string();
        assert!(why.contains(key) && why.contains(line), "{name}: {why}");
    }
}
