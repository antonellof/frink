//! Scores that leave their range on Metal (#1205): the host's check sees
//! them where it reads the row, and the kernel's flag where the device
//! chooses the token and keeps the row.
//!
//! `cargo test -p frink-models --features metal --test unusable_rows_metal -- --ignored`
#![cfg(feature = "metal")]

mod common;
#[path = "common/poison.rs"]
mod poison;

use std::sync::Arc;

use common::{graph_fixture_path, pin_backend, Backend};
use frink_metal::greedy_fold::{adopt_greedy_fold, GreedyFold};
use frink_models::config::test_dense_fixture;
use frink_models::penalty_window::PenaltyWindow;
use frink_models::sampling::usable_row::{RowFault, UnusableRow};
use frink_models::sampling::{Sampler, SamplingParams};
use frink_models::{load_inkling2_engine_from_path, Engine, ServedEngine};
use frink_models::{Decoder, ModelConfig};

fn greedy(row: &[f32], read: &[usize]) -> Result<usize, UnusableRow> {
    let window = PenaltyWindow::new(read, &[]);
    Sampler::new(0).sample(row, &SamplingParams::default(), window)
}

/// The case #1205 was found on. Above 8 rows the GEMM stages the
/// activations in half where there are no tensor units, and on this prompt
/// one of `mamba_tiny`'s is past 65504 (#1206; libllama's Metal gives NaN
/// there too). With tensor units, and on the CPU, the row is finite.
///
/// Sabotage: drop the check from `Sampler::sample_inner`; red without
/// tensor units.
#[test]
#[ignore = "needs Metal"]
fn mamba_tinys_prompt_of_40_is_refused_where_it_overflows() {
    pin_backend(Backend::Metal);
    let path = graph_fixture_path("mamba");
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    let config = ModelConfig::from_gguf(&file).unwrap();
    let decoder = Decoder::from_gguf(&path, config).unwrap();
    let prompt = PROMPT;
    let mut kv = decoder.config.new_kv_caches();
    let row = decoder.forward_batch_last(&prompt, 0, &mut kv);
    let chosen = greedy(&row, &prompt);
    if frink_metal::gemm_on_tensor_units() {
        assert!(chosen.is_ok(), "{chosen:?}");
        return;
    }
    let why = chosen.expect_err("a NaN");
    assert_eq!(why.position, 39);
    assert!(matches!(why.fault, RowFault::Nan { .. }), "{why}");
    assert!(why.to_string().contains("(metal)"), "{why}");
}

/// A bad row of a batch whose tokens the device chooses, and the same
/// sequence decoded alone, where the fused stack returns an id.
///
/// Sabotage: leave the flag at 0 in `argmax_rows`; red.
#[test]
#[ignore = "needs Metal"]
fn a_token_the_device_chose_from_a_nan_is_refused() {
    pin_backend(Backend::Metal);
    let mut cfg = test_dense_fixture();
    cfg.hidden_dim = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    let mut decoder = Decoder::new_random_small_q8_0(cfg, 2, 256);
    decoder.poison_token(7);
    let decoder = Arc::new(decoder);
    assert!(decoder.chooses_on_device());
    let kvs = || (0..3).map(|_| decoder.config.new_kv_caches()).collect();
    let run = decoder.launch_greedy(&[3, 7, 5], vec![0; 3], kvs());
    let mut run = run.unwrap_or_else(|_| panic!("the device serves it"));
    // The step after a bad one is fed a valid id all the same.
    assert!(run.launch_next());
    let first = run.wait_oldest().unwrap();
    assert_eq!(
        first.iter().map(Option::is_some).collect::<Vec<_>>(),
        [true, false, true]
    );
    let second = run.wait_oldest().unwrap();
    assert!(second[0].is_some() && second[2].is_some(), "{second:?}");

    let _fold = adopt_greedy_fold(GreedyFold::On);
    for (token, want) in [(3, true), (7, false)] {
        let mut kv = decoder.config.new_kv_caches();
        let row = decoder.forward_token(token, 0, &mut kv);
        assert_eq!(row.len(), 1, "the device did not choose");
        let chosen = greedy(&row, &[token]);
        assert_eq!(chosen.is_ok(), want, "{token}: {chosen:?}");
    }
}

/// A batch wide enough for the routed experts' GEMM, one row of it a NaN
/// from the embedding on: every other row keeps its bits.
///
/// Sabotage: drop the check from `Sampler::sample_inner`; the bad rows are
/// red. The other rows kept their bits before #1205 too, when the router
/// gave a bad one the same expert several times: this holds that they do,
/// and `frink_metal`'s `unusable_router` holds the router.
#[test]
#[ignore = "needs Metal"]
fn a_bad_row_changes_no_other_row_of_a_routed_batch() {
    const ROWS: usize = 40;
    const BAD: usize = 17;
    pin_backend(Backend::Metal);
    let path = graph_fixture_path("qwen3moe");
    let copy = poison::poisoned(&path, Some(BAD));
    let rows = |path: &str| {
        let file = frink_gguf::ShardedGguf::open(path).unwrap();
        let config = ModelConfig::from_gguf(&file).unwrap();
        let decoder = Decoder::from_gguf(path, config).unwrap();
        // The bad token in the middle and at the end of the batch.
        let mut tokens: Vec<usize> = (0..ROWS).map(|i| 1 + i % 16).collect();
        (tokens[20], tokens[ROWS - 1]) = (BAD, BAD);
        let mut kv: Vec<_> = (0..ROWS).map(|_| decoder.config.new_kv_caches()).collect();
        decoder.forward_multi_seq(&tokens, &[0; ROWS], &mut kv)
    };
    let (clean, poisoned) = (rows(&path), rows(copy.path()));
    for (i, (clean, row)) in clean.iter().zip(&poisoned).enumerate() {
        if i == 20 || i == ROWS - 1 {
            assert!(greedy(row, &[BAD]).is_err(), "row {i}");
        } else {
            let bits = |r: &[f32]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(row), bits(clean), "row {i}");
        }
    }
}

/// Inkling 2 has an engine, a batch and a router kernel of its own. A bad
/// token in the middle of a prompt reaches the last row.
///
/// Sabotage: drop the check from `Sampler::sample_inner`; red.
#[test]
#[ignore = "needs Metal"]
fn a_bad_token_in_inklings_batch_reaches_the_check() {
    pin_backend(Backend::Metal);
    let path = graph_fixture_path("inkling2_loop_wide");
    let copy = poison::poisoned(&path, Some(PROMPT[20]));
    for (path, good) in [(path.as_str(), true), (copy.path(), false)] {
        let Ok(ServedEngine::Inkling2(engine)) = load_inkling2_engine_from_path(path.as_ref())
        else {
            panic!("{path} loads");
        };
        let mut state = engine.new_state();
        let row = engine.prefill(&PROMPT, 0, &mut state);
        assert!(state.on_device(), "{path} left the device");
        assert_eq!(greedy(&row, &PROMPT).is_ok(), good, "{path}");
    }
}

/// Hy4 Flash's whole run on the device, with Engram. The device finishes the
/// step, so the engine has no failure to tell, and the row reaches the
/// check, from a prompt and from a token. The bad token is the last one: an
/// earlier one may be left out by the choice of positions (#1209).
///
/// Sabotage: drop the check from `Sampler::sample_inner`; red.
#[test]
#[ignore = "needs Metal"]
fn a_bad_token_with_engram_reaches_the_check() {
    pin_backend(Backend::Metal);
    let prompt = &PROMPT[..20];
    let (last, before) = prompt.split_last().unwrap();
    assert!(!before.contains(last));
    for name in ["hy_v4_flash_engram", "hy_v4_flash_engram_q8"] {
        let path = graph_fixture_path(name);
        let copy = poison::poisoned(&path, Some(*last));
        for (path, good) in [(path.as_str(), true), (copy.path(), false)] {
            let engine = common::mla_dsa::load_file(path).expect("loads");
            let whole = engine.try_prefill(prompt, 0, &mut engine.new_state());
            let mut state = engine.new_state();
            assert!(state.on_device(), "{path}");
            let row = engine.try_prefill(before, 0, &mut state).unwrap();
            assert!(greedy(&row, before).is_ok(), "{path}");
            let token = engine.try_forward_token(*last, before.len(), &mut state);
            for row in [whole, token] {
                let chosen = greedy(&row.expect("the step ran"), prompt);
                match chosen {
                    Ok(_) => assert!(good, "{path}"),
                    Err(why) => {
                        assert!(!good, "{path}: {why}");
                        assert_eq!(why.position, before.len());
                        assert!(matches!(why.fault, RowFault::Nan { .. }), "{why}");
                    }
                }
            }
        }
    }
}

const PROMPT: [usize; 40] = [
    11, 46, 36, 13, 4, 5, 18, 42, 15, 39, 7, 35, 42, 3, 8, 41, 27, 36, 30, 9, 14, 31, 23, 9, 30,
    42, 24, 8, 40, 44, 17, 23, 47, 10, 14, 35, 22, 46, 39, 9,
];
