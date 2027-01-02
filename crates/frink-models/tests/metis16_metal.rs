//! Metis 1.6 on Metal, held to libllama's own Metal build at the pin over the
//! same files: `-ngl 99` with its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/metis16_gpu*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! `metis16_gpu` is in F16 and runs a Mamba-2, an attention and a Mamba-2
//! layer twice, over four streams; `metis16_gpu_q8` is in Q8_0 and runs an
//! attention and a Mamba-2 layer three times, over three
//! (`scripts/make_metis16_fixture.py`, which says how libllama alone chose
//! both). Every choice has a margin.
//!
//! Such an answer is the host's too, or a prompt's fed token by token, so
//! the waits are counted.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{aperiodic_prompt_of, metal_limit, worst_rows};
use common::metal_cases::{hold_pieces_to_libllamas_metal, hold_to_libllamas_metal, MetalCase};
use common::{alone, device_run, pin_backend, Backend};
use frink_core::kv_store::KvDtype;
use frink_metal::metal_encode_stats;
use frink_models::routing_watch::Watching;
use frink_models::{Engine, Metis16Engine};

const FILES: [&str; 2] = ["metis16_gpu", "metis16_gpu_q8"];

fn load_with(name: &str, expert_cache_bytes: Option<u64>) -> Metis16Engine {
    pin_backend(Backend::Metal);
    common::metis16::streamed(name, expert_cache_bytes)
}

fn load(name: &str) -> Metis16Engine {
    load_with(name, None)
}

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one, each prompt whole.
/// These are the limits themselves, not twice them, and were fixed before the
/// device had a kernel for the model. On GitHub's virtual Mac they are doubled
/// ([`metal_limit`]).
const CASES: [MetalCase; 8] = [
    MetalCase {
        file: "metis16_gpu",
        tokens: 12,
        prompt_row: [1.4e-3, 4.2e-3],
        worst_row: [1.4e-3, 4.2e-3],
        median_row: [2.1e-4, 2.8e-4],
    },
    MetalCase {
        file: "metis16_gpu",
        tokens: 20,
        prompt_row: [5.5e-3, 6.5e-3],
        worst_row: [5.5e-3, 6.5e-3],
        median_row: [4.8e-4, 5.5e-4],
    },
    MetalCase {
        file: "metis16_gpu",
        tokens: 40,
        prompt_row: [6.8e-3, 6.3e-3],
        worst_row: [6.8e-3, 1.2e-2],
        median_row: [7.3e-4, 7.2e-4],
    },
    MetalCase {
        file: "metis16_gpu",
        tokens: 600,
        prompt_row: [7.7e-3, 5.2e-3],
        worst_row: [1.0e-2, 6.2e-3],
        median_row: [2.0e-3, 1.6e-3],
    },
    MetalCase {
        file: "metis16_gpu_q8",
        tokens: 12,
        prompt_row: [3.9e-3, 9.2e-3],
        worst_row: [3.9e-3, 9.2e-3],
        median_row: [4.3e-4, 5.8e-4],
    },
    MetalCase {
        file: "metis16_gpu_q8",
        tokens: 20,
        prompt_row: [1.2e-2, 1.5e-2],
        worst_row: [1.2e-2, 1.5e-2],
        median_row: [1.2e-3, 7.8e-4],
    },
    MetalCase {
        file: "metis16_gpu_q8",
        tokens: 40,
        prompt_row: [8.0e-3, 8.3e-3],
        worst_row: [2.4e-2, 3.3e-2],
        median_row: [1.2e-3, 9.0e-4],
    },
    MetalCase {
        file: "metis16_gpu_q8",
        tokens: 600,
        prompt_row: [1.8e-2, 1.8e-2],
        worst_row: [3.9e-2, 1.8e-2],
        median_row: [1.2e-2, 2.8e-3],
    },
];

/// The same of prompts in pieces, of 5, 5 and 2 tokens, of 20 and 20 or of 16,
/// against libllama's answer to the same pieces.
///
/// The limits are from before the first run of Frink too, and the goldens are
/// not: that run held the pieces to the answer to the whole prompt, and
/// missed five limits by it. libllama's own pieces are as far from its whole
/// (of each miss the number that missed, Frink's and libllama's):
///
/// | | row | Frink | libllama |
/// |---|---|---|---|
/// | `metis16_gpu`, 12 | worst | 5.8e-3 | 5.9e-3 |
/// | `metis16_gpu`, 12, no tensor units | median | 4.8e-4 | 5.1e-4 |
/// | `metis16_gpu`, 40 | median | 1.0e-3 | 9.3e-4 |
/// | `metis16_gpu`, 40, no tensor units | worst | 1.3e-2 | 1.3e-2 |
/// | `metis16_gpu_q8`, 12 | worst | 7.6e-3 | 7.6e-3 |
///
/// The one of 1100 tokens by 16 is past the 1024 cells from which ggml-metal's
/// attention goes by its tuning table (#1239): another number of keys at once
/// for a head of 64. Its prompt is the first that libllama alone has a margin
/// on, and its limits are from before Frink ran on it.
const PIECES: [(usize, MetalCase); 5] = [
    (
        5,
        MetalCase {
            file: "metis16_gpu",
            tokens: 12,
            prompt_row: [3.2e-4, 3.2e-4],
            worst_row: [8.5e-4, 7.6e-4],
            median_row: [1.9e-4, 1.7e-4],
        },
    ),
    (
        20,
        MetalCase {
            file: "metis16_gpu",
            tokens: 40,
            prompt_row: [5.6e-3, 5.9e-3],
            worst_row: [9.1e-3, 1.1e-2],
            median_row: [7.3e-4, 7.8e-4],
        },
    ),
    (
        16,
        MetalCase {
            file: "metis16_gpu",
            tokens: 1100,
            prompt_row: [3.7e-3, 5.2e-3],
            worst_row: [3.7e-3, 5.2e-3],
            median_row: [6.9e-4, 9.0e-5],
        },
    ),
    (
        5,
        MetalCase {
            file: "metis16_gpu_q8",
            tokens: 12,
            prompt_row: [7.6e-4, 5.2e-4],
            worst_row: [7.6e-4, 6.5e-4],
            median_row: [2.0e-4, 1.8e-4],
        },
    ),
    (
        20,
        MetalCase {
            file: "metis16_gpu_q8",
            tokens: 40,
            prompt_row: [8.4e-3, 1.1e-2],
            worst_row: [3.8e-2, 2.7e-2],
            median_row: [1.1e-3, 7.7e-4],
        },
    ),
];

/// 600 tokens as 512 and 88, libllama's `n_ubatch`; the others at once.
fn batches(case: &MetalCase) -> Vec<usize> {
    vec![case.tokens.min(512)]
}

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let _alone = alone();
    hold_to_libllamas_metal(&CASES, load, metal_limit, batches);
}

#[test]
#[ignore = "needs Metal"]
fn a_prompt_in_pieces_is_llama_cpps_own_in_those_pieces() {
    let _alone = alone();
    hold_pieces_to_libllamas_metal(&PIECES, load, metal_limit);
}

#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let _alone = alone();
    for name in FILES {
        device_run::a_batch_is_one_submission(name, &load(name));
    }
}

#[test]
#[ignore = "needs Metal"]
fn sequences_do_not_meet() {
    let _alone = alone();
    for name in FILES {
        device_run::sequences_do_not_meet(name, &load(name));
    }
}

#[test]
#[ignore = "needs Metal"]
fn a_failed_batch_ends_its_own_sequence() {
    let _alone = alone();
    let engine = load("metis16_gpu");
    device_run::a_failed_batch_ends_its_own_sequence(&engine, &engine.fail_batch);
}

/// What the device does not serve is named, and such a sequence runs on the
/// host without a dispatch.
#[test]
#[ignore = "needs Metal"]
fn what_the_device_cannot_run_is_refused_by_name() {
    let _alone = alone();
    let mut f32_cache = load_with("metis16_gpu", None);
    f32_cache.kv_dtype = KvDtype::F32;
    let streamed = load_with("metis16_gpu_q8", Some(16 * 1024));
    let prompt = aperiodic_prompt_of(20);
    for (engine, why) in [(&f32_cache, "not f16"), (&streamed, "streamed")] {
        let refusal = engine.device_refusal().expect("refused");
        assert!(refusal.contains(why), "{refusal}");
        let before = metal_encode_stats().dispatches;
        let mut state = engine.new_state();
        assert!(!state.on_device());
        assert!(!engine.prefill(&prompt, 0, &mut state).is_empty());
        assert!(!engine.forward_token(3, 20, &mut state).is_empty());
        assert_eq!(metal_encode_stats().dispatches, before, "{why}");
    }
}

/// Whoever watches the routers sees the device's choices: those the host
/// makes on the same tokens, in each pass over a stored layer.
/// Watching changes no logit, and an engine nobody watched says that its
/// counts lack some.
#[test]
#[ignore = "needs Metal"]
fn the_devices_choices_reach_an_onlooker() {
    let _alone = alone();
    let tokens = aperiodic_prompt_of(50);
    // The layers' counts, whether any is partial, and the last row.
    let run = |engine: &Metis16Engine, watched: bool| {
        let layers = engine.expert_map().layers;
        let counts: Vec<_> = layers.into_iter().map(|l| l.counts).collect();
        let _watching = watched.then(|| Watching::start(counts.clone()));
        let mut state = engine.new_state();
        engine.prefill(&tokens[..40], 0, &mut state);
        let mut row = Vec::new();
        for (i, t) in tokens[40..].iter().enumerate() {
            row = engine.forward_token(*t, 40 + i, &mut state);
        }
        let mut known = vec![Vec::new(); counts.len()];
        for (c, out) in counts.iter().zip(&mut known) {
            c.known_into(out);
        }
        (known, counts.iter().any(|c| c.is_partial()), row)
    };
    let mut host = load_with("metis16_gpu", None);
    host.kv_dtype = KvDtype::F32;
    let (want, _, host_row) = run(&host, true);
    let (got, partial, row) = run(&load("metis16_gpu"), true);
    assert_eq!(got, want);
    assert!(!partial, "every batch was watched");
    let (passes, used) = (host.hp.n_pass, host.hp.n_used);
    for (il, layer) in got.iter().enumerate() {
        let chosen: u64 = layer.iter().sum();
        assert_eq!(chosen, (passes * used * tokens.len()) as u64, "layer {il}");
    }
    eprintln!(
        "from the host: {:e}",
        worst_rows(std::slice::from_ref(&row), &[host_row])
    );
    let (_, partial, unwatched) = run(&load("metis16_gpu"), false);
    assert!(partial, "nobody watched");
    assert!(row == unwatched, "watching changed the answer");
}
