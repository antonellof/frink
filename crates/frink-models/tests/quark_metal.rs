//! Quark on Metal, held to libllama's own Metal build at the pin over the same
//! files: `-ngl 99` with its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/quark_wide*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! `quark_wide` is in F16, `quark_wide_q8` in Q8_0
//! (`scripts/make_quark_fixture.py`, which says how libllama alone chose both):
//! a layer that slides, one that rests and two that slide, with 2, 4, 1 and 2
//! K/V heads 64 wide, over a window of 24 that the two longer prompts pass.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::metal_limit;
use common::metal_cases::{hold_to_libllamas_metal, MetalCase};
use common::{load_graph_fixture, pin_backend, Backend};
use frink_core::kv_store::{KvDtype, KvTypes};
use frink_core::weight_matrix::lora::{LoraDelta, LoraScale};
use frink_core::WeightMatrix;
use frink_metal::metal_waits_on_this_thread;
use frink_models::ssm_block::SsmBlock;
use frink_models::Decoder;

/// Held by every test: one counts the waits of its own thread, and a worker
/// that waits in rayon may run a step of another test meanwhile.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// The file with the f16 cache libllama's answers were taken with, and
/// without which the prefill run leaves a prompt to the host.
fn load(name: &str) -> Decoder {
    pin_backend(Backend::Metal);
    let mut d = load_graph_fixture(name);
    d.config.kv_types = KvTypes::same(KvDtype::F16);
    d
}

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one, over the batches of [`batches`].
/// These are the limits themselves, not twice them, and were fixed before the
/// device had a kernel for the model. On GitHub's virtual Mac they are doubled
/// ([`metal_limit`]).
const CASES: [MetalCase; 8] = [
    MetalCase {
        file: "quark_wide",
        tokens: 12,
        prompt_row: [7.3e-3, 7.3e-3],
        worst_row: [7.3e-3, 7.3e-3],
        median_row: [2.6e-3, 2.6e-3],
    },
    MetalCase {
        file: "quark_wide",
        tokens: 20,
        prompt_row: [5.7e-2, 5.2e-2],
        worst_row: [5.7e-2, 5.2e-2],
        median_row: [1.9e-2, 1.8e-2],
    },
    MetalCase {
        file: "quark_wide",
        tokens: 40,
        prompt_row: [3.8e-2, 3.5e-2],
        worst_row: [4.1e-2, 4.5e-2],
        median_row: [1.6e-2, 1.7e-2],
    },
    MetalCase {
        file: "quark_wide",
        tokens: 600,
        prompt_row: [6.1e-2, 7.0e-2],
        worst_row: [6.1e-2, 7.0e-2],
        median_row: [1.7e-2, 2.2e-2],
    },
    MetalCase {
        file: "quark_wide_q8",
        tokens: 12,
        prompt_row: [4.3e-3, 4.3e-3],
        worst_row: [1.1e-2, 1.1e-2],
        median_row: [3.4e-3, 3.4e-3],
    },
    MetalCase {
        file: "quark_wide_q8",
        tokens: 20,
        prompt_row: [3.4e-2, 3.2e-2],
        worst_row: [4.5e-2, 3.2e-2],
        median_row: [2.1e-2, 1.3e-2],
    },
    MetalCase {
        file: "quark_wide_q8",
        tokens: 40,
        prompt_row: [5.2e-2, 3.6e-2],
        worst_row: [5.2e-2, 3.6e-2],
        median_row: [1.8e-2, 1.6e-2],
    },
    MetalCase {
        file: "quark_wide_q8",
        tokens: 600,
        prompt_row: [4.8e-2, 5.8e-2],
        worst_row: [4.8e-2, 6.7e-2],
        median_row: [2.3e-2, 2.0e-2],
    },
];

/// The prompt whole. 12 tokens also in batches of 5, 5 and 2, which are too
/// few for the GEMM and where the window takes rows from two batches, and 40
/// also in two of 20. Each is the same answer in libllama. It takes 600 as 512
/// and 88, its `n_ubatch`.
fn batches(case: &MetalCase) -> Vec<usize> {
    match case.tokens {
        12 => vec![12, 5],
        40 => vec![40, 20],
        600 => vec![512],
        n => vec![n],
    }
}

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let _alone = alone();
    hold_to_libllamas_metal(&CASES, load, metal_limit, batches);
}

/// Runs `f` where the decoder's own waits are counted.
fn waits<T>(f: impl FnOnce() -> T + Send) -> (u64, T)
where
    T: Send,
{
    frink_core::par::decode_step(None, || {
        let before = metal_waits_on_this_thread();
        let out = f();
        (metal_waits_on_this_thread() - before, out)
    })
}

/// One wait for a batch of any size from two rows, and for a token: a prompt
/// fed to the decode stack token by token, or left to the host, can answer
/// within the limits too.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let _alone = alone();
    for file in ["quark_wide", "quark_wide_q8"] {
        let d = load(file);
        let prompt = common::engine_golden::aperiodic_prompt_of(513);
        for rows in [2, 5, 12, 40, 512] {
            let mut kv = d.config.new_kv_caches();
            let (n, _) = waits(|| d.forward_batch_last(&prompt[..rows], 0, &mut kv));
            assert_eq!(n, 1, "{file}: {rows} rows");
            let held = kv.iter().all(|c| {
                let m = c.metal_attn.as_ref();
                m.is_some_and(|m| m.seq_len == rows) && c.rows() == rows
            });
            assert!(held, "{file}: {rows} rows are in both stores");
            let (n, _) = waits(|| d.forward_token(prompt[rows], rows, &mut kv));
            assert_eq!(n, 1, "{file}: a token after {rows}");
        }
    }
}

/// `m` with an adapter of zeros: the same answer, and no launch takes it.
fn no_launch(m: &mut WeightMatrix) {
    let (rows, cols) = (m.rows(), m.cols());
    let (a, b) = (vec![1.0; cols], vec![0.0; rows]);
    let zeros = LoraDelta::new(a, b, 1, rows, cols, 0.0, LoraScale::new(1.0));
    m.attach_lora(zeros.expect("the shapes agree"));
}

/// A model whose last layer, or whose head, the device cannot take has none
/// of its layers there: what layer 0 leaves for the others lives as long as
/// one launch. The answer is the same to the bit as that of the model that is
/// declined at its first layer already, so nothing ran before the refusal.
#[test]
#[ignore = "needs Metal"]
fn a_declined_last_layer_or_head_leaves_the_batch_to_the_host() {
    let _alone = alone();
    type Part = fn(&mut Decoder) -> &mut WeightMatrix;
    let first: Part = |d| &mut d.layers[0].attn.o_proj;
    let parts: [(&str, Part); 3] = [
        ("attention", |d| {
            &mut d.layers.last_mut().unwrap().attn.o_proj
        }),
        ("convolution", |d| {
            let conv = match &mut d.layers.last_mut().unwrap().attn.ssm {
                Some(SsmBlock::ShortConv(c)) => c,
                _ => panic!("the last layer slides"),
            };
            &mut conv.out_proj
        }),
        ("head", |d| &mut d.output_head),
    ];
    let prompt = common::engine_golden::aperiodic_prompt_of(24);
    // The answer and what the caches hold, and whether any layer's rows were
    // ever on the device.
    let run = |d: &Decoder, steps: &[usize]| {
        let mut kv = d.config.new_kv_caches();
        let mut out = d.forward_batch_last(&prompt[..20], 0, &mut kv);
        let batch = kv
            .iter()
            .any(|c| c.metal_attn.as_ref().is_some_and(|m| m.seq_len > 0));
        for (i, &t) in steps.iter().enumerate() {
            out.extend(d.forward_token(t, 20 + i, &mut kv));
        }
        for c in &kv {
            out.extend(c.recurrent.iter().flat_map(|r| r.conv.iter().copied()));
        }
        let bits: Vec<u32> = out.iter().map(|x| x.to_bits()).collect();
        (bits, [batch, d.metal_hybrid_allocated()])
    };
    for file in ["quark_wide", "quark_wide_q8"] {
        assert_eq!(run(&load(file), &prompt[20..]).1, [true; 2], "{file}");
        for (what, part) in parts {
            // A token's stack hands the last layer's row to a head of the
            // host's: its launch has all the layers, so nothing is left.
            let steps = if what == "head" { &[] } else { &prompt[20..] };
            let mut last = load(file);
            no_launch(part(&mut last));
            let mut both = load(file);
            no_launch(part(&mut both));
            no_launch(first(&mut both));
            let (got, want) = (run(&last, steps), run(&both, steps));
            assert_eq!(got.1, [false; 2], "{file}, {what}: rows on the device");
            assert!(got.0 == want.0, "{file}, {what}: another answer");
        }
    }
}

/// Two sequences that share the device's buffers token by token, each taking
/// a step among several sequences on the host in between: rows and convolution
/// history come back from the device and go to it again. Each is to the bit
/// what it is when it takes its device steps in one go between two of those,
/// and within libllama's spread of itself without any step on the host.
#[test]
#[ignore = "needs Metal"]
fn sequences_that_leave_the_device_take_their_state_along() {
    let _alone = alone();
    let limit = CASES.iter().flat_map(|c| c.worst_row).fold(0.0, f32::max);
    for file in ["quark_wide", "quark_wide_q8"] {
        let d = load(file);
        let text = common::engine_golden::aperiodic_prompt_of(80);
        let seqs = [&text[..40], &text[40..]];
        // `spans` of positions, and whether the sequences take turns.
        let run = |spans: &[std::ops::Range<usize>], turns: bool| {
            let mut kv = [d.config.new_kv_caches(), d.config.new_kv_caches()].to_vec();
            let mut out = [Vec::new(), Vec::new()];
            for s in 0..2 {
                d.forward_batch_last(&seqs[s][..12], 0, &mut kv[s]);
            }
            for span in spans {
                let mut steps: Vec<_> = (0..2)
                    .flat_map(|s| span.clone().map(move |at| (s, at)))
                    .collect();
                if turns {
                    steps.sort_by_key(|&(_, at)| at);
                }
                for (s, at) in steps {
                    out[s].push(d.forward_token(seqs[s][at], at, &mut kv[s]));
                }
                if span.end < 40 {
                    let tokens = [seqs[0][span.end], seqs[1][span.end]];
                    let rows = d.forward_multi_seq(&tokens, &[span.end; 2], &mut kv);
                    for (o, r) in out.iter_mut().zip(rows) {
                        o.push(r);
                    }
                }
            }
            out
        };
        let spans = [12..14, 15..21, 22..28, 29..40];
        let (by_token, by_span) = (run(&spans, true), run(&spans, false));
        #[allow(clippy::single_range_in_vec_init)]
        let on_device = run(&[12..40], true);
        for s in 0..2 {
            assert_eq!(by_token[s].len(), 28);
            assert!(by_token[s] == by_span[s], "{file}: sequence {s}");
            let far = common::engine_golden::worst_rows(&by_token[s], &on_device[s]);
            eprintln!("{file}, sequence {s}: {far:.1e} of {limit:.1e}");
            assert!(far < limit, "{file}: sequence {s} is {far:.1e} away");
        }
    }
}
