//! `metis16` (`src/models/metis16.cpp`) against libllama: stored layers run
//! for several passes, residual streams mixed by a table a pass, and a memory
//! of the token's way through the layers, which its router reads too.
//!
//! `scripts/make_metis16_fixture.py` says what each file shows and how libllama
//! alone chose its seed. Each limit below is twice what 64 copies of the file,
//! every F32 tensor moved by one last bit, move libllama's own logits by: at
//! the prompt's last token and, second, at any of the 32 steps. They were
//! written down before the engine was.

mod common;
use common::engine_golden::{cut, greedy_of, read_golden, Golden, STEPS};
use common::metis16::{load, open, streamed};
use common::{argmax, worst_vs};

/// A golden, its file, whether its cache is F16, and the two limits.
type Case = (&'static str, &'static str, bool, f32, f32);

const CASES: &[Case] = &[
    ("metis16", "metis16", false, 2.1e-5, 8.0e-5),
    ("metis16_long", "metis16", false, 2.2e-5, 7.1e-5),
    ("metis16_f16", "metis16", true, 9.3e-4, 2.4e-3),
    ("metis16_f16_long", "metis16", true, 4.6e-5, 6.3e-4),
    ("metis16_wide", "metis16_wide", false, 1.7e-5, 1.2e-4),
    ("metis16_wide_long", "metis16_wide", false, 2.8e-5, 9.6e-5),
    ("metis16_wide_f16", "metis16_wide", true, 1.8e-3, 4.7e-3),
    (
        "metis16_wide_f16_long",
        "metis16_wide",
        true,
        3.4e-4,
        1.9e-3,
    ),
];

/// The same prompt as the `_f16_long` goldens, which libllama took in four
/// batches.
const BATCHES: [usize; 4] = [100, 1, 40, 89];
const BATCH_CASES: &[Case] = &[
    ("metis16_f16_batches", "metis16", true, 5.0e-5, 6.4e-4),
    (
        "metis16_wide_f16_batches",
        "metis16_wide",
        true,
        3.3e-4,
        1.9e-3,
    ),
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
/// as the next, then token by token: Mamba-2's two states and the K/V rows of
/// every pass cross every cut.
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

/// Experts read through a store of a few slots, each layer's asked for again in
/// the next pass, answer as the resident ones do. The goldens above are the
/// resident file's.
#[test]
fn streamed_experts_answer_as_resident_ones() {
    let resident = streamed("metis16_q8", None);
    let small = streamed("metis16_q8", Some(1 << 14));
    assert!(resident.expert_store().is_none());
    let store = small.expert_store().expect("the experts are streamed");
    assert_eq!(small.routed_expert_bytes(), resident.routed_expert_bytes());
    let prompt = read_golden("metis16_long").prompt;
    let rows = |e| greedy_of("metis16_q8", e, &prompt, &[prompt.len()], 8);
    assert_eq!(rows(&small), rows(&resident));
    assert!(store.stats().bytes_read > 0);
}

/// What `load_arch_hparams` throws on (`metis16.cpp:32-47`); libllama refuses
/// the three files (`tools/oracle/fixtures.tsv`).
#[test]
fn what_llama_cpp_throws_on_is_refused_by_name() {
    for (name, key, line) in [
        ("metis16_uneven", "metis.pass_count", "metis16.cpp:32"),
        ("metis16_unlike", "head_count_kv", "metis16.cpp:39"),
        ("metis16_no_attention", "head_count_kv", "metis16.cpp:45"),
    ] {
        let why = open(name, None).err().expect(name).to_string();
        assert!(why.contains(key) && why.contains(line), "{name}: {why}");
    }
}
