//! GLM-5.2 (`glm-dsa`) on the engine of latent attention with an indexer
//! (`frink_models::mla_dsa`), checked against llama.cpp itself on files with the keys llama.cpp's converter writes (#660).
//!
//! Until #660 the loader required `attention.qk_nope_head_dim` and
//! `attention.qk_rope_head_dim`, HF `config.json` names no converter
//! writes, so no converter-written file loaded and the engine had no
//! libllama evidence at all. The fixtures come from
//! `scripts/make_glm_dsa_fixture.py`, whose keys are transcribed from
//! `conversion/glm.py::GlmMoeDsaModel` and the DeepSeek-V2 converter it
//! extends.
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `glm_dsa` | the converter's shape: `_mla` keys, split `attn_k_b` / `attn_v_b`, a dense lead layer, `indexer.types = [full, shared, full]` (layer 1 reuses layer 0's top-k and carries no indexer tensors), sigmoid routing with `exp_probs_b`, `expert_weights_norm`, `expert_weights_scale = 2.5`; `indexer.top_k = 64` keeps every position |
//! | `glm_dsa_topk` | the same with `indexer.top_k = 4`: the lightning indexer's selection binds from the fifth position on; its golden is 2.46 from the plain one's |
//! | `glm_dsa_defaults` | no `expert_gating_func`, `expert_weights_scale`, `expert_weights_norm` or `indexer.types`: sigmoid, unscaled, not renormalised, every layer full (`context_length` < 2^20) |
//! | `glm_dsa_softmax` | `expert_gating_func = 1` on the plain file |
//!
//! # Where the numbers come from
//!
//! Each `GOLDEN` is llama.cpp's `glm-dsa` graph over the fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against
//! libllama at the pin with F32 K/V and flash attention off, so the
//! comparison is not a measurement of f16 rounding: frink runs the same
//! graph here (`-ctk f32 -ctv f32 -fa off`).
//! `fixtures/decode_steps/glm_dsa*.txt` are 32 greedy steps of the same
//! program; the `_f16` ones have the pin's defaults, F16 K/V and flash
//! attention, which are frink's too. `tools/oracle/goldens.tsv` holds the
//! commands, and Metal is `mla_dsa_metal.rs`.
//!
//! The indexer scores are `sum_h relu(q_h . k) * w_h`, so a key every
//! head scores below zero scores exactly 0, and two such keys tie.
//! ggml's CPU `top_k` breaks a tie with `std::partial_sort`, whose order
//! the C++ standard leaves unspecified; frink keeps the lower position.
//! The fixtures use eight indexer heads, where an all-negative key is
//! rare enough that no tie lands on the `top_k` boundary of the parity
//! run. With two heads one did, at position 20, and the two engines
//! kept different zero-score keys (measured, then designed out).
//! `_long` starts at 230 positions of `glm_dsa_topk`. The plain fixture is
//! not run that far: its 64 kept positions reach down to the zeros there,
//! and 3 of its 974 choices are ties, which libllama's CPU breaks as its C++
//! library does. Its Metal keeps the lowest, as Frink does, and
//! `mla_dsa_metal.rs` holds that.
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_glm_dsa_fixture.py \
//!     crates/frink-models/tests/fixtures/glm_dsa_tiny.gguf [--top-k 4 | --defaults | --softmax]
//! ref_logits crates/frink-models/tests/fixtures/<name>_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{assert_close, kl_vs_golden, tolerance, worst_vs, GRAPH_PROMPT, GRAPH_TOL};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::engine::Engine;
use frink_models::mla_dsa::engine::MlaDsaLayer;
use frink_models::{LoadError, MlaDsaEngine};

const PLAIN: &str = "glm_dsa";
const TOPK: &str = "glm_dsa_topk";
const DEFAULTS: &str = "glm_dsa_defaults";
const SOFTMAX: &str = "glm_dsa_softmax";
const HF_NAMES: &str = "glm_dsa_hf_names";

const GLM_DSA_GOLDEN: [f32; 48] = [
    0.11902282,
    1.9782327,
    1.1984928,
    1.9468,
    0.98450667,
    2.781334,
    -0.6804563,
    0.15332133,
    0.22509134,
    0.9515321,
    -0.8714094,
    -0.19341499,
    1.3600512,
    0.8283428,
    -0.19907391,
    1.8221877,
    -0.7413511,
    0.42174613,
    0.9194639,
    -0.9465755,
    0.6806151,
    3.034243,
    2.4488566,
    1.6464373,
    2.9535756,
    -0.7281065,
    0.13682812,
    1.1623659,
    0.0067453384,
    0.5839477,
    -2.3911233,
    -1.0190119,
    1.5189965,
    -0.99506307,
    0.3268438,
    -2.4533663,
    -0.025635839,
    -3.9364998,
    0.10890609,
    -0.3768796,
    -0.81916946,
    0.88132095,
    -0.24293901,
    -0.07401508,
    -0.10192293,
    -2.2176886,
    3.051168,
    -2.063984,
];

const GLM_DSA_TOPK_GOLDEN: [f32; 48] = [
    0.15232325,
    0.4100993,
    -0.84778696,
    2.042801,
    0.8874147,
    3.6608522,
    -0.98718685,
    -0.14654922,
    0.73667204,
    0.36379576,
    -0.4970451,
    -0.3199342,
    1.3761659,
    -0.10900542,
    0.40580666,
    0.8228258,
    -0.38032237,
    -0.27640712,
    0.9933173,
    1.50892,
    -0.34845424,
    1.9372694,
    1.6926877,
    1.6393876,
    3.9823709,
    -0.68488765,
    0.9769459,
    -1.0843978,
    -0.015695453,
    0.6941539,
    -3.1217499,
    -0.9594085,
    0.14998233,
    -1.8929725,
    -0.28427398,
    -0.96563995,
    -0.833743,
    -1.5897492,
    -1.7317555,
    -1.1335531,
    -1.1808099,
    0.46768498,
    0.098330736,
    0.7364339,
    1.2849805,
    -2.0435643,
    2.6444604,
    -1.0500996,
];

const GLM_DSA_DEFAULTS_GOLDEN: [f32; 48] = [
    0.30267707,
    -0.3448203,
    -2.8417373,
    -0.9892722,
    0.67062336,
    -1.5308061,
    0.63171816,
    -0.6620464,
    2.0375602,
    2.0463839,
    -0.10163753,
    1.7580621,
    -0.1766526,
    -1.1575668,
    0.6293296,
    2.395781,
    0.6324103,
    -0.33974615,
    1.3070451,
    0.30457765,
    -0.43925565,
    -2.7687666,
    0.13071853,
    -0.15361273,
    0.6984521,
    -0.14126956,
    -1.0791802,
    -0.021963835,
    -0.7602397,
    0.94418883,
    -1.2422659,
    -1.9626465,
    2.3161728,
    2.191215,
    1.6417704,
    0.7175362,
    -2.798767,
    1.4310212,
    -0.25688875,
    -1.3417065,
    -0.63417554,
    -0.9920321,
    0.073484644,
    -0.3655879,
    2.0828247,
    -2.178369,
    -2.8921041,
    -1.4207594,
];

const GLM_DSA_SOFTMAX_GOLDEN: [f32; 48] = [
    0.14664906,
    2.1015263,
    1.3713552,
    1.8024443,
    1.0098481,
    2.43793,
    -0.84587806,
    0.1026907,
    0.52457976,
    0.6630589,
    -0.925118,
    -0.3415895,
    1.4733517,
    1.004946,
    -0.25403416,
    1.9144237,
    -0.76645523,
    0.3310116,
    1.1825016,
    -1.0904747,
    1.154461,
    3.2261024,
    2.2711425,
    1.3840802,
    3.2552433,
    -0.9436702,
    0.36067736,
    1.7604028,
    -0.21779439,
    0.4732076,
    -2.2456787,
    -0.8680171,
    1.5481913,
    -0.7714662,
    0.33729923,
    -2.2474985,
    0.36813962,
    -3.8578067,
    0.1539427,
    -0.3167153,
    -0.5012084,
    0.71065485,
    -0.36628675,
    0.14097995,
    -0.14467847,
    -1.6289532,
    2.7646182,
    -1.9251382,
];

fn load(name: &str) -> Result<MlaDsaEngine, LoadError> {
    // On the pinned backend, before anything loads: the goldens are
    // host arithmetic, and `assert_close` pinning after the decode was
    // too late to keep a `--features metal` build off the GPU (#762).
    common::backend();
    let mut engine = common::mla_dsa::load(name)?;
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = FlashAttn::Off;
    Ok(engine)
}

/// The last position's logits over the six-token prompt, fed token by
/// token.
fn decode(engine: &MlaDsaEngine) -> Vec<f32> {
    let mut state = Engine::new_state(engine);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = engine.forward_token(tok, pos, &mut state);
    }
    out
}

/// Every fixture against its golden. Sabotage: reading the gating as
/// sigmoid whatever the key says turns `glm_dsa_softmax` red; dropping
/// the indexer selection (attending every position) turns
/// `glm_dsa_topk` red.
#[test]
fn every_glm_dsa_fixture_matches_llama_cpp() {
    for (name, golden) in [
        (PLAIN, &GLM_DSA_GOLDEN),
        (TOPK, &GLM_DSA_TOPK_GOLDEN),
        (DEFAULTS, &GLM_DSA_DEFAULTS_GOLDEN),
        (SOFTMAX, &GLM_DSA_SOFTMAX_GOLDEN),
    ] {
        let engine = load(name).unwrap_or_else(|e| panic!("{name} loads: {e}"));
        assert_close(&decode(&engine), golden, GRAPH_TOL, name);
    }
}

/// The loader takes full / shared indexer layers from
/// `attention.indexer.types` and dense / MoE layers from
/// `leading_dense_block_count`, not from which tensors exist.
#[test]
fn the_layer_kinds_come_from_the_keys() {
    let indexers = |e: &MlaDsaEngine| -> Vec<bool> {
        let layers = e.weights.layers.iter();
        layers
            .map(|l| l.mixer.latent().unwrap().indexer.is_some())
            .collect()
    };
    let plain = load(PLAIN).expect("loads");
    assert_eq!(indexers(&plain), [true, false, true]);
    let first = plain.weights.layers[0]
        .mixer
        .latent()
        .unwrap()
        .indexer
        .as_ref()
        .unwrap();
    assert_eq!((first.kept, first.k_norm_eps), (64, 0.0));
    let routed = |l: &MlaDsaLayer| l.ffn.routed().is_some();
    let layers = &plain.weights.layers;
    assert_eq!(
        layers.iter().map(routed).collect::<Vec<_>>(),
        [false, true, true]
    );

    let defaults = load(DEFAULTS).expect("loads");
    assert_eq!(indexers(&defaults), [true; 3]);
}

/// The HF names alone are a file llama.cpp refuses ("GLM_DSA
/// architecture requires MLA"); so does frink, by name.
#[test]
fn a_file_with_the_hf_names_instead_of_the_mla_keys_is_refused() {
    let err = load(HF_NAMES).err().expect("refused").to_string();
    assert!(err.contains("requires MLA"), "{err}");
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (PLAIN, &GLM_DSA_GOLDEN),
        (TOPK, &GLM_DSA_TOPK_GOLDEN),
        (DEFAULTS, &GLM_DSA_DEFAULTS_GOLDEN),
        (SOFTMAX, &GLM_DSA_SOFTMAX_GOLDEN),
    ] {
        let out = decode(&load(name).unwrap());
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// 32 greedy steps from six tokens, over which `glm_dsa_topk` comes to
/// leave most of its history out, and from 230. Sabotage: keeping one
/// position more than `top_k` turns the `_topk` ones red.
#[test]
fn a_greedy_decode_is_llama_cpps() {
    let topk = load(TOPK).expect("loads");
    assert_engine_matches_golden(&topk, "glm_dsa_topk", &GRAPH_PROMPT, &[6], GRAPH_TOL);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&topk, "glm_dsa_topk_long", &long, &[230], GRAPH_TOL);
}

/// As a run without a flag, on both sides: F16 K/V and flash attention,
/// whose tiled kernel takes the 230 tokens and whose other one the rest.
/// The tolerance is a few latents rounded to the other half: libllama parts
/// from itself by 1.2e-4 when only the prompt's cut changes, frink from it
/// by 1.2e-4 on an M5, and an F32 cache by 6.7e-3.
#[test]
fn the_default_cache_is_llama_cpps() {
    const F16_TOL: f32 = 5e-4;
    common::backend();
    let topk = common::mla_dsa::load(TOPK).expect("loads");
    assert_engine_matches_golden(&topk, "glm_dsa_topk_f16", &GRAPH_PROMPT, &[6], F16_TOL);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&topk, "glm_dsa_topk_f16_long", &long, &[230], F16_TOL);
}

/// Wherever the batches end, the answer is the one batch's.
#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load(TOPK).expect("loads");
    let golden = read_golden("glm_dsa_topk_long");
    for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{} batches: {worst:e}", batches.len());
        assert!(worst < tolerance(GRAPH_TOL), "{worst:e}");
    }
}
