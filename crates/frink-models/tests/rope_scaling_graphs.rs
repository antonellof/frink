//! `hparams.n_ctx_orig_yarn` and the LongRoPE pick, checked against
//! llama.cpp itself (#712).
//!
//! `llama-model.cpp:1707-1708` (at `ee467158`) seeds
//! `hparams.n_ctx_orig_yarn` from `context_length` and lets
//! `rope.scaling.original_context_length` override it, for every
//! architecture. Two readers: the YaRN ramp, and
//! `llama_model::get_rope_factors` (`:3006-3019`), which hands the
//! graph `rope_factors_long` when `n_ctx_seq` exceeds it, else
//! `rope_factors_short`, each `nullptr` when the file lacks it. frink
//! read the key alone (a YaRN file without it ran unscaled, a LongRoPE
//! one applied no factors) and fell back from a missing set to the
//! other one.
//!
//! The fixtures (`scripts/make_qwen3_yarn_fixture.py --yarn-noorig`,
//! `scripts/make_longrope_fixture.py`) share one weight set per
//! architecture. libllama runs them at `n_ctx = 128`, padded to an
//! `n_ctx_seq` of 256, and frink's parse-time pick is at
//! `context_length` (4096 in every file); both sides of the threshold
//! agree for every file, so the comparison is the pick and not the
//! context.
//!
//! | fixture | keys | libllama | frink before #712 |
//! |---|---|---|---|
//! | `qwen3_yarn_noorig` | YaRN factor 4, no `original_context_length` | ramp against 4096 | unscaled |
//! | `llama_longrope_orig_long` | `original_context_length 64`, both sets | long | long |
//! | `llama_longrope_no_orig` | no `original_context_length`, both sets | short | none |
//! | `llama_longrope_long_missing` | `original_context_length 64`, short only | none | short |
//! | `llama_longrope_short_missing` | `original_context_length 4096`, long only | none | long |
//!
//! Goldens: libllama at `ee467158` (`tools/oracle/goldens.tsv`), over
//! `GRAPH_PROMPT`.

mod common;
use common::{
    assert_all_three_paths_match, graph_caches, load_graph_fixture, worst_vs, GRAPH_PROMPT,
};
use frink_models::config::RopeFreqs;

const QWEN3_YARN_NOORIG_GOLDEN: [f32; 48] = [
    -3.8632925,
    -0.050310433,
    -0.58368635,
    0.11595417,
    0.41828853,
    -0.54761624,
    -0.88994014,
    1.7642449,
    -0.3250829,
    -2.368256,
    2.9799218,
    -0.3684322,
    1.2262924,
    -0.58913064,
    0.9050048,
    2.0536768,
    1.4350352,
    0.52597225,
    0.1331585,
    -0.15143901,
    2.5876672,
    -1.6474196,
    0.8940094,
    -0.23153721,
    0.08449364,
    -0.1758287,
    -0.24648386,
    -0.27023107,
    2.0780149,
    -0.103839874,
    -0.752239,
    0.90753275,
    0.5079135,
    -1.9742996,
    0.97119236,
    1.2996583,
    -0.12877673,
    -0.91818285,
    0.1629872,
    -0.5828044,
    -2.6004083,
    0.6696191,
    2.1546052,
    -0.7749149,
    -0.1974479,
    -0.9051243,
    -0.90017164,
    -0.6976845,
];

const LONGROPE_ORIG_LONG_GOLDEN: [f32; 48] = [
    4.0335608,
    1.7106873,
    -3.8062634,
    4.8021235,
    0.72374606,
    0.88743997,
    1.2557652,
    -1.3052531,
    -0.44072455,
    2.0304573,
    -2.896975,
    2.1825602,
    -2.3814437,
    -1.6902021,
    3.9354906,
    -1.9859037,
    0.14020312,
    -1.9831358,
    -0.028960824,
    -1.0671219,
    0.23176831,
    -1.5393134,
    2.746549,
    3.7010343,
    3.5462284,
    -0.6209135,
    -3.2010458,
    3.1258187,
    2.3702915,
    -3.082201,
    -0.4053471,
    2.168508,
    -2.1100926,
    -0.39853078,
    0.1339612,
    -0.58693516,
    -1.0015607,
    2.9127834,
    0.3842079,
    1.201656,
    4.060511,
    1.8479447,
    3.2977948,
    2.8086183,
    -1.8878083,
    0.11702442,
    -0.04800695,
    3.6799054,
];

const LONGROPE_NO_ORIG_GOLDEN: [f32; 48] = [
    0.71758723,
    -2.2255752,
    1.1637896,
    -1.4051979,
    0.531064,
    2.4529586,
    -0.23609987,
    -2.1167388,
    -2.0060782,
    0.9262762,
    -1.7238007,
    -0.6135433,
    -1.3718115,
    -1.0039611,
    2.2220085,
    2.688875,
    1.7044086,
    4.075354,
    0.6771314,
    -0.886572,
    -1.1480769,
    -1.6246524,
    -0.7594312,
    -1.6460315,
    1.8165226,
    -0.95342976,
    1.3605889,
    0.9424187,
    2.2984767,
    2.2325735,
    0.02337262,
    -0.23162973,
    0.58931845,
    -0.4423228,
    3.272721,
    -0.5477487,
    0.2091515,
    1.4690048,
    -0.018603057,
    0.77160954,
    0.49128997,
    1.639334,
    2.201713,
    -0.25244904,
    0.7267369,
    2.8153982,
    0.8332062,
    2.4376154,
];

const LONGROPE_LONG_MISSING_GOLDEN: [f32; 48] = [
    2.8717504,
    1.5640287,
    -3.4242885,
    5.1711454,
    -1.2287803,
    2.5588593,
    2.9186606,
    2.4932497,
    2.0609136,
    1.0482293,
    -0.8027256,
    4.3370075,
    -0.27747336,
    -1.2921745,
    4.5263577,
    -2.3210993,
    -0.8626858,
    -2.760071,
    0.021217227,
    -1.2958541,
    -0.21546882,
    -0.67858493,
    4.322253,
    3.6673827,
    4.799424,
    0.039120734,
    -0.98585314,
    4.2510242,
    0.50314605,
    -2.3282151,
    -1.2549708,
    -0.14362305,
    -3.1043859,
    2.181595,
    1.2881684,
    -1.0299089,
    -0.17761171,
    2.8101368,
    1.1256713,
    -0.06603724,
    3.7289717,
    1.6912712,
    2.4616175,
    2.6959481,
    -1.509315,
    1.255901,
    0.8152958,
    3.9773443,
];

const LONGROPE_SHORT_MISSING_GOLDEN: [f32; 48] = [
    2.8717504,
    1.5640287,
    -3.4242885,
    5.1711454,
    -1.2287803,
    2.5588593,
    2.9186606,
    2.4932497,
    2.0609136,
    1.0482293,
    -0.8027256,
    4.3370075,
    -0.27747336,
    -1.2921745,
    4.5263577,
    -2.3210993,
    -0.8626858,
    -2.760071,
    0.021217227,
    -1.2958541,
    -0.21546882,
    -0.67858493,
    4.322253,
    3.6673827,
    4.799424,
    0.039120734,
    -0.98585314,
    4.2510242,
    0.50314605,
    -2.3282151,
    -1.2549708,
    -0.14362305,
    -3.1043859,
    2.181595,
    1.2881684,
    -1.0299089,
    -0.17761171,
    2.8101368,
    1.1256713,
    -0.06603724,
    3.7289717,
    1.6912712,
    2.4616175,
    2.6959481,
    -1.509315,
    1.255901,
    0.8152958,
    3.9773443,
];

/// Every file, on the batched, per-token and decode paths.
#[test]
fn every_fixture_matches_llama_cpp_on_all_three_paths() {
    for (name, golden) in [
        ("qwen3_yarn_noorig", &QWEN3_YARN_NOORIG_GOLDEN),
        ("llama_longrope_orig_long", &LONGROPE_ORIG_LONG_GOLDEN),
        ("llama_longrope_no_orig", &LONGROPE_NO_ORIG_GOLDEN),
        ("llama_longrope_long_missing", &LONGROPE_LONG_MISSING_GOLDEN),
        (
            "llama_longrope_short_missing",
            &LONGROPE_SHORT_MISSING_GOLDEN,
        ),
    ] {
        assert_all_three_paths_match(name, golden);
    }
}

/// The goldens tell the forms apart: long, short and no factors are
/// three different answers, and the two "no factors" files agree with
/// each other exactly, which is what `nullptr` on both sides means.
#[test]
fn the_reference_answers_are_far_apart() {
    for (what, a, b) in [
        (
            "long vs short",
            &LONGROPE_ORIG_LONG_GOLDEN,
            &LONGROPE_NO_ORIG_GOLDEN,
        ),
        (
            "long vs none",
            &LONGROPE_ORIG_LONG_GOLDEN,
            &LONGROPE_LONG_MISSING_GOLDEN,
        ),
        (
            "short vs none",
            &LONGROPE_NO_ORIG_GOLDEN,
            &LONGROPE_SHORT_MISSING_GOLDEN,
        ),
    ] {
        let worst = worst_vs(a, b);
        assert!(worst > 1e-1, "{what}: goldens only {worst} apart");
    }
    assert!(
        worst_vs(
            &LONGROPE_LONG_MISSING_GOLDEN,
            &LONGROPE_SHORT_MISSING_GOLDEN
        ) < 1e-6
    );
}

/// The YaRN ramp against `context_length` 4096 is not the one against
/// `original_context_length` 64: frink's answer for `qwen3_yarn` (held
/// to its own golden in `yarn_keys_graphs.rs`) is far from this file's.
#[test]
fn the_fallback_ramp_is_not_the_declared_one() {
    let d = load_graph_fixture("qwen3_yarn");
    let mut kv = graph_caches(&d);
    let at_64 = d.forward_batch_last(&GRAPH_PROMPT, 0, &mut kv);
    let worst = worst_vs(&at_64, &QWEN3_YARN_NOORIG_GOLDEN);
    assert!(worst > 1e-1, "ramps at 64 and 4096 only {worst} apart");
}

/// What the loader resolved, file by file: the threshold, and which set
/// (if any) it rotates by, at parse time and after the run-time re-pick
/// at the dumper's context.
#[test]
fn the_loader_picks_what_get_rope_factors_picks() {
    let long = [4.0, 3.0, 2.5, 2.0, 1.5, 1.0, 1.0, 1.0];
    let short = [0.5, 0.75, 1.5, 1.25, 1.0, 1.0, 1.0, 1.0];
    for (name, orig, want) in [
        ("llama_longrope_orig_long", 64, Some(&long)),
        ("llama_longrope_no_orig", 4096, Some(&short)),
        ("llama_longrope_long_missing", 64, None),
        ("llama_longrope_short_missing", 4096, None),
    ] {
        let mut c = load_graph_fixture(name).config;
        assert_eq!(c.rope_orig_ctx, Some(orig), "{name}");
        let got = c.rope_freqs.as_ref().map(|f| f.full.to_vec());
        assert_eq!(got.as_deref(), want.map(|w| &w[..]), "{name}");
        c.apply_runtime_context(128);
        let got = c.rope_freqs.as_ref().map(|f| f.full.to_vec());
        assert_eq!(got.as_deref(), want.map(|w| &w[..]), "{name} at n_ctx 128");
    }
}

/// Sabotage at the decoder: each file rotated the way frink did before
/// #712 misses libllama by far more than `GRAPH_TOL`.
#[test]
fn the_old_picks_diverge() {
    let factors = |f: [f32; 8]| {
        Some(RopeFreqs {
            full: f.to_vec().into(),
            swa: None,
        })
    };
    for (name, old, golden) in [
        ("llama_longrope_no_orig", None, &LONGROPE_NO_ORIG_GOLDEN),
        (
            "llama_longrope_long_missing",
            factors([0.5, 0.75, 1.5, 1.25, 1.0, 1.0, 1.0, 1.0]),
            &LONGROPE_LONG_MISSING_GOLDEN,
        ),
        (
            "llama_longrope_short_missing",
            factors([4.0, 3.0, 2.5, 2.0, 1.5, 1.0, 1.0, 1.0]),
            &LONGROPE_SHORT_MISSING_GOLDEN,
        ),
    ] {
        let mut d = load_graph_fixture(name);
        d.config.rope_freqs = old;
        let mut kv = graph_caches(&d);
        let worst = worst_vs(&d.forward_batch_last(&GRAPH_PROMPT, 0, &mut kv), golden);
        assert!(worst > 1e-1, "{name}: the old pick only {worst} off");
    }
    // The YaRN file unscaled: no divisors and no magnitude term.
    let mut d = load_graph_fixture("qwen3_yarn_noorig");
    d.config.rope_freqs = None;
    d.config.rope_attn_factor = 1.0;
    let mut kv = graph_caches(&d);
    let worst = worst_vs(
        &d.forward_batch_last(&GRAPH_PROMPT, 0, &mut kv),
        &QWEN3_YARN_NOORIG_GOLDEN,
    );
    assert!(worst > 1e-1, "unscaled only {worst} off");
}
