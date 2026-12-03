//! The four YaRN keys and OLMo 3's legacy magnitude, checked against
//! llama.cpp itself (#699, #700).
//!
//! At the `ee467158` pin llama.cpp's generic loader reads
//! `rope.scaling.yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_fast`
//! and `yarn_beta_slow` for EVERY architecture
//! (`src/llama-model.cpp:1737-1740`), and `src/models/olmo2.cpp:3-17`
//! takes a non-unit `rope.scaling.attn_factor` under YaRN as the FINAL
//! magnitude. frink followed the earlier census (betas on four graphs,
//! the other two keys nowhere, the generic magnitude on `olmo2`), so a
//! served `qwen3` YaRN file that declared betas rotated differently
//! from libllama with no refusal.
//!
//! The fixtures (`scripts/make_qwen3_yarn_fixture.py`,
//! `scripts/make_olmo2_fixture.py --yarn / --yarn-legacy`) share one
//! weight set per architecture, so each golden differs from its
//! neighbour ONLY by the key under test, and the tests below require
//! that difference to be far above `GRAPH_TOL` so a loader that drops
//! the key cannot pass:
//!
//! | fixture | keys | what it tells apart |
//! |---|---|---|
//! | `qwen3_yarn` | none | the seeded 32 / 1 |
//! | `qwen3_yarn_betas` | `yarn_beta_fast = 2`, `yarn_beta_slow = 0.25` | betas read on `qwen3` |
//! | `qwen3_yarn_ext` | `yarn_ext_factor = 0.5`, `yarn_attn_factor = 0.7` | ext mixed into the ramp; the attn key dead |
//! | `qwen3_yarn_ext0` | `yarn_ext_factor = 0`, `yarn_attn_factor = 0.7` | linear rotation, the key as the magnitude |
//! | `olmo2_yarn` | none | the standard YaRN magnitude on `olmo2` |
//! | `olmo2_yarn_legacy` | `rope.scaling.attn_factor = 0.8` | the key alone as the magnitude |
//!
//! Goldens: libllama at `ee467158` (`tools/oracle/goldens.tsv`), over
//! `GRAPH_PROMPT`.

mod common;
use common::{
    assert_all_three_paths_match, graph_caches, load_graph_fixture, worst_vs, GRAPH_PROMPT,
};

const QWEN3_YARN_GOLDEN: [f32; 48] = [
    -3.7282267,
    -0.19949406,
    -0.5638974,
    0.103352524,
    0.36716872,
    -0.4275846,
    -0.58567166,
    1.6505762,
    -0.20665911,
    -2.3428671,
    3.126034,
    -0.30921486,
    1.1520445,
    -0.675509,
    0.98142403,
    2.1376178,
    1.5064331,
    0.5237721,
    0.024264455,
    -0.14663151,
    2.608274,
    -1.5941637,
    1.0829873,
    -0.18516922,
    0.27807248,
    0.006998062,
    -0.17599612,
    -0.1563454,
    1.9437883,
    -0.07957488,
    -0.79781467,
    0.79819703,
    0.4622537,
    -1.9819763,
    1.0256559,
    1.3168824,
    -0.21732482,
    -0.70657957,
    0.15018092,
    -0.30253324,
    -2.6571796,
    0.5802649,
    2.194428,
    -0.8459139,
    0.04098463,
    -0.82007706,
    -0.97239727,
    -0.671299,
];

const QWEN3_YARN_BETAS_GOLDEN: [f32; 48] = [
    -3.7685223,
    -0.10210505,
    -0.49963608,
    0.1019904,
    0.42845565,
    -0.50711757,
    -0.79630417,
    1.7736093,
    -0.29332262,
    -2.3781984,
    2.9634714,
    -0.24617812,
    1.1447229,
    -0.6883146,
    0.9633315,
    2.1034422,
    1.4639015,
    0.5379282,
    0.08028436,
    -0.06537378,
    2.531446,
    -1.647051,
    0.9540606,
    -0.24099854,
    0.1516838,
    -0.09415293,
    -0.23131883,
    -0.29997718,
    1.9770808,
    -0.10228515,
    -0.7431117,
    0.7777829,
    0.40169913,
    -1.9647101,
    1.0126741,
    1.3160049,
    -0.16081065,
    -0.8343843,
    0.1819741,
    -0.52320814,
    -2.7933807,
    0.59841025,
    2.1108906,
    -0.75260043,
    -0.1567077,
    -0.9072298,
    -0.9041674,
    -0.70748305,
];

const QWEN3_YARN_EXT_GOLDEN: [f32; 48] = [
    -1.9668299,
    0.5632348,
    0.3449824,
    0.6239176,
    2.1518445,
    -0.4723086,
    -1.6416421,
    2.938756,
    -1.1095414,
    -1.5150657,
    1.8072684,
    -0.6648575,
    -0.0056955516,
    -2.0222208,
    1.0126507,
    1.9888853,
    0.0713892,
    1.1159604,
    2.0081415,
    2.1245944,
    1.9229943,
    -0.7210441,
    1.7969223,
    -0.15600643,
    -0.24405444,
    -0.14440203,
    -0.1727053,
    -2.0332909,
    1.1176895,
    -2.0837235,
    1.6563653,
    -0.11948204,
    -0.5106976,
    -2.02073,
    0.60613406,
    0.1547288,
    -1.936087,
    -2.2739077,
    0.1612598,
    0.09223154,
    -3.9670458,
    -0.33931774,
    0.14865053,
    -0.0032470226,
    -0.86090523,
    -0.7698716,
    -0.28792673,
    -0.6199613,
];

const QWEN3_YARN_EXT0_GOLDEN: [f32; 48] = [
    -2.2780128,
    0.04425904,
    -0.21023965,
    0.35583657,
    1.5419911,
    -0.46071017,
    -1.394146,
    3.0551188,
    -0.89647007,
    -1.6369838,
    2.0453935,
    -0.70077485,
    0.6538761,
    -1.8064826,
    0.72574186,
    2.3935745,
    0.27194607,
    1.4617053,
    1.1015325,
    1.4308939,
    2.3943644,
    -0.82405174,
    1.448655,
    -0.2523337,
    0.12014079,
    0.3334278,
    -0.13281494,
    -1.5976186,
    1.0916829,
    -1.5439664,
    0.42090774,
    -0.12146819,
    -0.3219754,
    -2.343244,
    0.69490564,
    0.9639804,
    -1.44589,
    -2.359651,
    0.07476479,
    -0.15958217,
    -3.7599874,
    -0.15518779,
    1.1249077,
    -0.4432307,
    -1.5583014,
    -0.69842803,
    -0.20043047,
    -0.5283046,
];

const OLMO2_YARN_GOLDEN: [f32; 48] = [
    0.11110328,
    0.082758956,
    -0.22962126,
    0.5644992,
    -0.27464947,
    0.23779012,
    0.14546908,
    -0.01974506,
    0.4394728,
    0.29407722,
    -0.06585705,
    0.14055207,
    -0.5171125,
    -0.025422692,
    -0.22922267,
    -0.22161044,
    0.22328992,
    0.004977964,
    -0.18723372,
    0.038663216,
    0.21123143,
    -0.11907472,
    0.0886753,
    0.20991236,
    -0.22361085,
    -0.1939804,
    0.23635009,
    -0.18699509,
    -0.09204802,
    0.107595414,
    -0.18006645,
    -0.26997384,
    0.18301822,
    0.24475828,
    0.20883296,
    0.24250813,
    0.24188176,
    0.061970603,
    -0.24053234,
    -0.26039484,
    -0.11809182,
    -0.2424142,
    0.20913929,
    0.018063247,
    0.27537462,
    0.3291223,
    0.04366374,
    -0.24823646,
];

const OLMO2_YARN_LEGACY_GOLDEN: [f32; 48] = [
    0.090134695,
    0.2091397,
    -0.27354866,
    0.5163758,
    -0.27362448,
    0.2890961,
    0.11758608,
    -0.018695109,
    0.44100374,
    0.41100335,
    -0.3929239,
    -0.007087499,
    -0.1428511,
    -0.1529708,
    0.11684184,
    -0.15416634,
    0.097718686,
    0.0069126636,
    -0.50032353,
    -0.037702248,
    0.29047406,
    -0.5004827,
    0.19428092,
    -0.03171622,
    0.082169175,
    -0.29127437,
    0.5632511,
    -0.48502094,
    -0.029557943,
    0.16333911,
    -0.24501652,
    -0.042586505,
    0.0025015771,
    0.053775594,
    0.40805694,
    -0.010466933,
    0.24791124,
    0.13594326,
    -0.28613526,
    0.00759428,
    -0.07263939,
    -0.095036015,
    -0.2761041,
    0.040077135,
    -0.003846556,
    0.23908928,
    -0.11358461,
    -0.16821057,
];

/// Every file, on the batched, per-token and decode paths.
#[test]
fn every_yarn_key_fixture_matches_llama_cpp_on_all_three_paths() {
    for (name, golden) in [
        ("qwen3_yarn", &QWEN3_YARN_GOLDEN),
        ("qwen3_yarn_betas", &QWEN3_YARN_BETAS_GOLDEN),
        ("qwen3_yarn_ext", &QWEN3_YARN_EXT_GOLDEN),
        ("qwen3_yarn_ext0", &QWEN3_YARN_EXT0_GOLDEN),
        ("olmo2_yarn", &OLMO2_YARN_GOLDEN),
        ("olmo2_yarn_legacy", &OLMO2_YARN_LEGACY_GOLDEN),
    ] {
        assert_all_three_paths_match(name, golden);
    }
}

/// Each key moves libllama's answer far past `GRAPH_TOL`, so the
/// matches above are evidence about the key and not about a file that
/// would match either way.
#[test]
fn each_key_moves_the_reference_answer() {
    for (what, a, b) in [
        ("betas", &QWEN3_YARN_GOLDEN, &QWEN3_YARN_BETAS_GOLDEN),
        ("ext 0.5", &QWEN3_YARN_GOLDEN, &QWEN3_YARN_EXT_GOLDEN),
        ("ext 0", &QWEN3_YARN_GOLDEN, &QWEN3_YARN_EXT0_GOLDEN),
        (
            "olmo2 legacy",
            &OLMO2_YARN_GOLDEN,
            &OLMO2_YARN_LEGACY_GOLDEN,
        ),
    ] {
        let worst = worst_vs(a, b);
        assert!(worst > 1e-2, "{what}: goldens only {worst} apart");
    }
}

/// What the loader resolved for the magnitude, value by value.
#[test]
fn the_magnitude_is_the_one_llama_cpp_computes() {
    let term = 1.0 + 0.1 * 4f32.ln();
    for (name, want) in [
        ("qwen3_yarn", term),
        // `yarn_attn_factor = 0.7` is dead at ext_factor 0.5.
        ("qwen3_yarn_ext", term),
        // ...and the whole magnitude at ext_factor 0.
        ("qwen3_yarn_ext0", 0.7),
        ("olmo2_yarn", term),
        // olmo2.cpp:3-17: the key alone, not 0.8 * term.
        ("olmo2_yarn_legacy", 0.8),
    ] {
        let got = load_graph_fixture(name).config.rope_attn_factor;
        assert!((got - want).abs() < 1e-6, "{name}: {got} vs {want}");
    }
}

/// Sabotage at the decoder: the legacy file roped with the generic
/// magnitude (`0.8 * (1 + 0.1 ln 4)`, what frink did before #700)
/// misses libllama by far more than `GRAPH_TOL`.
#[test]
fn the_generic_magnitude_on_the_legacy_olmo2_file_diverges() {
    let mut d = load_graph_fixture("olmo2_yarn_legacy");
    d.config.rope_attn_factor = 0.8 * (1.0 + 0.1 * 4f32.ln());
    let mut kv = graph_caches(&d);
    let worst = worst_vs(
        &d.forward_batch_last(&GRAPH_PROMPT, 0, &mut kv),
        &OLMO2_YARN_LEGACY_GOLDEN,
    );
    assert!(worst > 1e-2, "generic magnitude only {worst} off");
}
