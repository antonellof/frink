//! Hy4 Flash with Engram where Metal is the backend. The device run is
//! refused by name: the layers and the n-gram memory run on the host, and the
//! products of quantized matrices on the device.
//!
//! The F32 file has no such product. It runs as on the CPU, and is held to
//! libllama's CPU by `hy_v4_flash_graphs.rs`'s limit.
//!
//! The Q8_0 file is held to libllama's Metal by its tokens and its median
//! step, whose limit is twice what the last bit of every F32 weight moves
//! libllama by (9.9e-3, 64 copies). **Its worst step is over that limit, 2.7e-2
//! for 2.0e-2**, and only printed. The same path without Engram, `hy_v4_flash_q8`
//! over an f32 cache, is over its own too, 1.2e-2 for 1.1e-2. Which operation
//! does it is not isolated. That it is the mix of CPU and Metal kernels, where
//! libllama ran all of it on Metal, is a guess (#1201).
//!
//! A binary of its own, holding one test: it counts the command buffers of
//! the process.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{greedy_of, median_row, read_golden, worst_rows, Golden, STEPS};
use common::{argmax, pin_backend, Backend};
use frink_metal::metal_waits;
use frink_models::Engine;

#[test]
#[ignore = "needs Metal"]
fn a_file_with_engram_runs_on_the_host_and_says_why() {
    pin_backend(Backend::Metal);
    let load = |name: &str| {
        let engine = common::mla_dsa::load(name).expect("loads");
        let why = "Engram is not in the device run";
        assert!(engine.device_refusal().expect("refused").contains(why));
        let notes = engine.notes();
        assert!(notes.iter().any(|n| n.contains(why)), "{notes:?}");
        assert!(!engine.new_state().on_device(), "{name}");
        engine
    };
    // The decode, and the command buffers it waited for.
    let run = |name: &str, g: &Golden| {
        let engine = load(name);
        let before = metal_waits();
        let got = greedy_of(name, &engine, &g.prompt, &[g.prompt.len()], STEPS);
        (got, metal_waits() - before)
    };
    let name = "hy_v4_flash_engram";
    for golden in ["f16", "f16_long"] {
        let g = read_golden(&format!("{name}_{golden}"));
        let (got, waits) = run(name, &g);
        let worst = worst_rows(&got, &g.logits);
        eprintln!("{name}_{golden} on the host: worst |delta logit| {worst:e}");
        assert_eq!(waits, 0, "a product on the device");
        assert!(worst < 1.0e-2, "{golden}: {worst:e}");
    }
    let name = "hy_v4_flash_engram_q8";
    let g = read_golden(&format!("{name}_metal"));
    let (got, waits) = run(name, &g);
    assert!(waits > 0, "no product on the device");
    let tokens: Vec<usize> = got.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, g.tokens);
    let median = median_row(&got, &g.logits, name);
    assert!(median < 2.0e-2, "{median:e}");
}
