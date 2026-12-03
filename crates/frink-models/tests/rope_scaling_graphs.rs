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
    0.29202235,
    0.25443655,
    -2.012053,
    -1.3160095,
    -2.190755,
    0.08872932,
    3.8194225,
    -0.9397023,
    -0.107366085,
    2.0845861,
    -0.9229274,
    -0.40709734,
    -0.58025396,
    -1.375958,
    6.2579117,
    1.1752661,
    -0.79372716,
    1.3144041,
    -0.24349707,
    2.7486873,
    -4.7320147,
    2.322429,
    -1.3615984,
    -0.20064718,
    3.238935,
    -0.07557848,
    0.5352205,
    1.683077,
    3.5329838,
    -1.021592,
    2.4985347,
    -2.312173,
    -3.8696942,
    2.2397728,
    0.8879426,
    0.19320428,
    3.238857,
    1.6119498,
    -3.1137,
    2.8344007,
    0.5569334,
    2.6259632,
    -2.449546,
    0.168421,
    0.673294,
    3.4552288,
    0.29209197,
    1.0884802,
];

const LONGROPE_NO_ORIG_GOLDEN: [f32; 48] = [
    0.25313604,
    -0.1128279,
    2.05774,
    -2.3519428,
    -0.22285414,
    2.8045604,
    2.3746102,
    -2.1408477,
    -3.2491455,
    -0.9990241,
    0.5154554,
    -1.2916726,
    0.5994098,
    -1.0731113,
    2.8286662,
    0.5191141,
    -2.8339639,
    0.42303625,
    0.06622839,
    -2.2160695,
    -1.8064046,
    1.543554,
    -0.8846657,
    -2.2108693,
    1.4570298,
    1.0204113,
    -1.2538452,
    -0.041622996,
    0.5033641,
    -0.6572505,
    -0.67571545,
    -3.9472482,
    -2.7555132,
    2.1401033,
    3.507993,
    -1.0939627,
    1.2913386,
    0.31439888,
    -2.279626,
    -0.16920468,
    -0.28377235,
    1.9714727,
    -0.5340335,
    0.8391733,
    -0.23081237,
    3.6977959,
    -0.6438994,
    1.1150615,
];

const LONGROPE_LONG_MISSING_GOLDEN: [f32; 48] = [
    -0.8610182,
    -0.30068666,
    0.27532238,
    -0.20940587,
    -4.1653786,
    -1.078363,
    2.938146,
    -3.5522194,
    0.3922361,
    2.6379476,
    0.03461361,
    0.22509569,
    -0.8746766,
    -0.01612413,
    6.8234234,
    0.8218784,
    -1.689815,
    0.46480453,
    0.03959015,
    2.840988,
    -4.1653094,
    2.2331455,
    -0.9156285,
    0.90271705,
    1.8405755,
    0.23137832,
    0.3958537,
    2.7022367,
    2.5673234,
    -2.765404,
    0.47022915,
    -1.798606,
    -4.1991496,
    2.6116068,
    1.1018952,
    -1.0567328,
    1.6380434,
    1.3722066,
    -2.0530796,
    2.9302123,
    0.66616297,
    4.1572633,
    -2.1200423,
    0.56372184,
    0.6852982,
    3.7210526,
    2.9948993,
    -0.036121964,
];

const LONGROPE_SHORT_MISSING_GOLDEN: [f32; 48] = [
    -0.8610182,
    -0.30068666,
    0.27532238,
    -0.20940587,
    -4.1653786,
    -1.078363,
    2.938146,
    -3.5522194,
    0.3922361,
    2.6379476,
    0.03461361,
    0.22509569,
    -0.8746766,
    -0.01612413,
    6.8234234,
    0.8218784,
    -1.689815,
    0.46480453,
    0.03959015,
    2.840988,
    -4.1653094,
    2.2331455,
    -0.9156285,
    0.90271705,
    1.8405755,
    0.23137832,
    0.3958537,
    2.7022367,
    2.5673234,
    -2.765404,
    0.47022915,
    -1.798606,
    -4.1991496,
    2.6116068,
    1.1018952,
    -1.0567328,
    1.6380434,
    1.3722066,
    -2.0530796,
    2.9302123,
    0.66616297,
    4.1572633,
    -2.1200423,
    0.56372184,
    0.6852982,
    3.7210526,
    2.9948993,
    -0.036121964,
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
