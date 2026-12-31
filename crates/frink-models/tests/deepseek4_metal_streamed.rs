//! DeepSeek-V4 on Metal with its routed experts read from disk through the
//! expert store's slab, the CPU computing those that are not in it
//! (`models::deepseek4::streamed`): held to libllama's Metal goldens at the
//! bound of the resident run (`deepseek4_metal.rs`), whatever the slab holds.
//!
//! The f32 fixture's experts are not of a kind the store takes, so the Q8_0
//! and MXFP4 ones stand here.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::deepseek4::metal_tol;
use common::deepseek4::{greedy, read_golden, worst_rows, STEPS};
use common::engine_golden::{aperiodic_prompt, cut, forced};
use common::{argmax, pin_backend, Backend};
use frink_core::kv_store::KvDtype;
use frink_metal::metal_waits_on_this_thread;
use frink_models::models::deepseek4::DeviceCounts;
use frink_models::{load_deepseek4_engine_from_path, Deepseek4Engine, Engine, ServedEngine};

const LAYOUTS: [&str; 2] = ["deepseek4_q8", "deepseek4_mxfp4"];

/// The routed experts of a fixture, 4 on each of 6 layers.
const EXPERTS: usize = 24;

fn on_device(mut engine: Deepseek4Engine) -> Deepseek4Engine {
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = Default::default();
    assert_eq!(engine.device_refusal(), None);
    assert!(engine.new_state().on_device());
    engine
}

fn load(name: &str, cache: Option<u64>) -> Deepseek4Engine {
    pin_backend(Backend::Metal);
    std::env::set_var("FRINK_CPU_INT_DOT", "0");
    on_device(common::deepseek4::load(name, cache))
}

/// An engine whose slab has `slots` slots.
fn streamed(name: &str, slots: usize) -> Deepseek4Engine {
    let all = load(name, Some(1 << 30));
    let slab = all.expert_store().and_then(|s| s.slab()).expect("a slab");
    assert_eq!((slab.slots(), slab.kind), (EXPERTS, "metal"));
    let engine = load(name, Some((slots * slab.slot_bytes) as u64));
    let store = engine.expert_store().expect("streamed");
    assert_eq!(store.slot_count(), Some(slots));
    engine
}

fn tokens(rows: &[Vec<f32>]) -> Vec<usize> {
    rows.iter().map(|r| argmax(r)).collect()
}

/// The whole slab, half, a quarter and one slot; a short prompt in one batch
/// and a long one cut inside a block, on its edge and after every token.
#[test]
#[ignore = "needs Metal"]
fn every_budget_is_llama_cpps_on_metal() {
    for name in LAYOUTS {
        for slots in [EXPERTS, EXPERTS / 2, EXPERTS / 4, 1] {
            let engine = streamed(name, slots);
            for (kind, rows) in [("", 6), ("_aperiodic", 7), ("_aperiodic", 1), ("_long", 3)] {
                let golden = format!("{name}_metal{kind}");
                let g = read_golden(&golden);
                let got = greedy(&engine, &g.prompt, &cut(&g.prompt, rows), STEPS);
                let worst = worst_rows(&got, &g.logits);
                eprintln!("{name}{kind} by {rows}, {slots} slots: {worst:e}");
                assert_eq!(tokens(&got), g.tokens, "{name}{kind} {slots}");
                assert!(worst < metal_tol(&golden), "{golden} {slots}: {worst:e}");
            }
            eprintln!("{name}, {slots} slots: {:?}", engine.device_counts());
        }
    }
}

/// A wide batch brings its experts in lots and multiplies each with the
/// kernels the resident layer takes: the same numbers, to the bit, from a
/// slab that holds all of them, some, or one.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_the_resident_one() {
    let prompt = aperiodic_prompt();
    for name in LAYOUTS {
        for batches in [&[230][..], &[100, 9, 40, 81]] {
            let last = |e: &Deepseek4Engine| greedy(e, &prompt, batches, 1);
            let want = last(&load(name, None));
            for slots in [EXPERTS, 5, 3, 1] {
                let engine = streamed(name, slots);
                let got = last(&engine);
                let worst = worst_rows(&got, &want);
                let c = engine.device_counts();
                eprintln!("{name} {batches:?}, {slots} slots: {worst:e} {c:?}");
                assert_eq!(got, want, "{name} {batches:?}, {slots} slots: {worst:e}");
                assert_eq!((c.guessed, c.cpu_products), (0, 0));
            }
        }
    }
}

/// `f`'s share of the counts and of the bytes read. The waits the engine
/// counts are the ones the Metal crate does.
fn cost(engine: &Deepseek4Engine, f: impl FnOnce() + Send) -> (DeviceCounts, u64) {
    let read = || engine.expert_store().unwrap().stats().bytes_read;
    let (c, r) = (engine.device_counts(), read());
    // The engine's steps stay on a worker they are called from.
    let waited = frink_core::par::decode_step(None, || {
        let before = metal_waits_on_this_thread();
        f();
        metal_waits_on_this_thread() - before
    });
    let now = engine.device_counts();
    assert_eq!(now.waits - c.waits, waited);
    let since = DeviceCounts {
        batches: now.batches - c.batches,
        submitted: now.submitted - c.submitted,
        waits: now.waits - c.waits,
        guessed: now.guessed - c.guessed,
        missed: now.missed - c.missed,
        in_vain: now.in_vain - c.in_vain,
        gpu_products: now.gpu_products - c.gpu_products,
        cpu_products: now.cpu_products - c.cpu_products,
    };
    (since, read() - r)
}

/// Where nothing is missing a token is one submission and one wait, as with
/// the experts in memory. Where something is, the GPU, the CPU and the disk
/// all have a part, every expert of every token is computed once, and a miss
/// costs one wait.
#[test]
#[ignore = "needs Metal"]
fn a_token_waits_once_and_once_more_for_every_miss() {
    let (prompt, engine) = (aperiodic_prompt(), streamed("deepseek4_q8", EXPERTS));
    let k = engine.hp.n_expert_used as u64;
    let layers = engine.hp.n_layer as u64;
    let mut state = engine.new_state();
    engine.prefill(&prompt[..100], 0, &mut state);
    for (i, &t) in prompt[100..108].iter().enumerate() {
        engine.forward_token(t, 100 + i, &mut state);
    }
    assert_eq!(
        engine.expert_store().unwrap().stats().misses,
        EXPERTS as u64
    );
    let (c, read) = cost(&engine, || {
        engine.forward_token(3, 108, &mut state);
    });
    let warm = DeviceCounts {
        batches: 1,
        submitted: 1,
        waits: 1,
        guessed: layers,
        gpu_products: layers * k,
        ..Default::default()
    };
    assert_eq!((c, read), (warm, 0));

    let engine = streamed("deepseek4_q8", EXPERTS / 2);
    let mut state = engine.new_state();
    engine.prefill(&prompt[..40], 0, &mut state);
    let (c, read) = cost(&engine, || {
        for (i, &t) in prompt[40..140].iter().enumerate() {
            engine.forward_token(t, 40 + i, &mut state);
        }
    });
    eprintln!("100 tokens, half the experts held: {c:?}, {read} bytes read");
    assert!(
        c.gpu_products > 0 && c.cpu_products > 0 && read > 0,
        "{c:?}"
    );
    assert_eq!(c.gpu_products + c.cpu_products, 100 * layers * k);
    assert!(c.missed > 0 && c.guessed > c.missed, "{c:?}");
    assert!(c.waits < 100 * (layers + 1), "a wait a layer: {c:?}");

    let (c, _) = cost(&engine, || {
        engine.prefill(&prompt[..60], 140, &mut state);
    });
    assert!(c.waits > layers, "a wide batch stops at each router: {c:?}");
}

/// The placement plan and the store's policy see the same choices whichever
/// way a layer ran.
#[test]
#[ignore = "needs Metal"]
fn every_choice_is_counted_once() {
    let g = read_golden("deepseek4_q8_metal_aperiodic");
    let totals = |engine: &Deepseek4Engine| -> Vec<Vec<u64>> {
        let batches = [100, 3, 1, 7, 119];
        let mut state = engine.new_state();
        forced(engine, &mut state, &g.prompt, &batches, &g.tokens);
        let layers = engine.weights.layers.iter();
        layers
            .map(|l| l.moe.routed.activation_counts.totals())
            .collect()
    };
    let want = totals(&load("deepseek4_q8", None));
    let fed = (g.prompt.len() + STEPS - 1) as u64;
    for l in &want {
        let k = load("deepseek4_q8", None).hp.n_expert_used as u64;
        assert_eq!(l.iter().sum::<u64>(), fed * k);
    }
    // The golden's tokens, not each engine's own: the CPU's products of the
    // missing experts round otherwise, and that alone can move a block past
    // another in the indexer's choice and the text with it.
    for slots in [EXPERTS, EXPERTS / 2, 1] {
        assert_eq!(totals(&streamed("deepseek4_q8", slots)), want, "{slots}");
    }
}

/// Sequences at once share one slab, their launches pinning in it side by
/// side, and each answers as it does alone with the experts in memory. The
/// wide one is held to that and not to libllama's: its GEMM rounds to half
/// (`deepseek4_metal.rs`).
#[test]
#[ignore = "needs Metal"]
fn sequences_share_a_small_slab() {
    let resident = load("deepseek4_q8", None);
    let feeds = [("_aperiodic", 5), ("_long", 40), ("_aperiodic", 1)].map(|(kind, rows)| {
        let g = read_golden(&format!("deepseek4_q8_metal{kind}"));
        let batches = cut(&g.prompt, rows);
        let alone = greedy(&resident, &g.prompt, &batches, STEPS);
        (rows, g.prompt, batches, alone)
    });
    for slots in [EXPERTS / 2, 2] {
        let engine = streamed("deepseek4_q8", slots);
        std::thread::scope(|s| {
            for (rows, prompt, batches, alone) in &feeds {
                let engine = &engine;
                s.spawn(move || {
                    let got = greedy(engine, prompt, batches, STEPS);
                    let worst = worst_rows(&got, alone);
                    eprintln!("{slots} slots, by {rows}: {worst:e}");
                    assert_eq!(tokens(&got), tokens(alone), "by {rows}");
                    assert!(worst < 1e-2, "by {rows}: {worst:e}");
                });
            }
        });
    }
}

/// An expert that cannot be read ends its own request with an error that
/// names it, in a narrow batch and in a wide one. Once the file is whole
/// again the engine serves the next.
#[test]
#[ignore = "needs Metal"]
fn a_failed_read_ends_its_request() {
    pin_backend(Backend::Metal);
    std::env::set_var("FRINK_CPU_INT_DOT", "0");
    let whole = common::graph_fixture_path("deepseek4_q8");
    let whole = std::fs::read(whole).unwrap();
    let name = format!("deepseek4_unread_{}.gguf", std::process::id());
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, &whole).unwrap();
    // From the last layer's `up` experts on. What is resident after them is
    // in the page the file still ends in, so a load through the mapping
    // reads zeros there and does not fault.
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    let (_, up) = file
        .tensor_mapped_range("blk.5.ffn_up_exps.weight")
        .unwrap();
    assert_eq!(up.start / 16384, (whole.len() - 1) / 16384, "one page");
    let slot = 3 * (up.end - up.start) / 4;
    let ServedEngine::Deepseek4(engine) =
        load_deepseek4_engine_from_path(&path, Some(6 * slot as u64)).unwrap()
    else {
        panic!("another engine");
    };
    let engine = on_device(*engine);
    let g = read_golden("deepseek4_q8_metal");
    let handle = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    for width in [6, 40] {
        handle.set_len(up.start as u64).unwrap();
        let mut state = engine.new_state();
        let prompt = &aperiodic_prompt()[..width];
        assert!(engine.prefill(prompt, 0, &mut state).is_empty());
        let why = engine.failure(&state).expect("failed").to_string();
        assert!(why.contains("expert of layer 5"), "{why}");
        assert!(engine.forward_token(3, width, &mut state).is_empty());
        std::fs::write(&path, &whole).unwrap();
        let got = greedy(&engine, &g.prompt, &[6], STEPS);
        assert_eq!(tokens(&got), g.tokens);
        assert!(worst_rows(&got, &g.logits) < 1e-2);
    }
    std::fs::remove_file(&path).unwrap();
}
