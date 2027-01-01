//! The RWKV-7 goldens and how far from them an answer may be.
//!
//! `scripts/make_rwkv7_fixture.py` says what each file shows and how libllama
//! alone chose its seed. The spread of a golden is the most that 64 copies of
//! the file, every F32 tensor moved by one last bit, move any of libllama's own
//! logits by, at the prompt's last token and the 32 steps. A limit is twice the
//! spread. Where libllama's own arm64 answer is further than that from the
//! golden, which is its x86 one, the limit is that gap plus the spread. Nothing
//! else widens it. The rule was written down before the x86 goldens were seen,
//! and the limits before frink read a file.

use super::engine_golden::{cut, greedy_of, read_golden, Golden, STEPS};
use super::{argmax, worst_vs};
use frink_models::{load_rwkv_engine_from_path, RwkvEngine, ServedEngine};

/// A golden, its file, the batches libllama took its prompt in when it was
/// not whole, and the limit.
pub type Case = (&'static str, &'static str, Option<&'static [usize]>, f32);

const BATCHES: Option<&[usize]> = Some(&[100, 1, 40, 89]);

pub const CASES: &[Case] = &[
    ("rwkv7", "rwkv7", None, 2.3e-5),
    ("rwkv7_long", "rwkv7", None, 1.9e-5),
    ("rwkv7_batches", "rwkv7", BATCHES, 2.0e-5),
    ("rwkv7_600", "rwkv7", None, 2.6e-5),
    ("rwkv7_wide", "rwkv7_wide", None, 2.0e-5),
    ("rwkv7_wide_long", "rwkv7_wide", None, 3.4e-5),
    ("rwkv7_wide_batches", "rwkv7_wide", BATCHES, 3.7e-5),
    ("rwkv7_wide_600", "rwkv7_wide", None, 1.8e-5),
    ("arwkv7", "arwkv7", None, 2.0e-5),
    ("arwkv7_long", "arwkv7", None, 2.0e-5),
    ("arwkv7_batches", "arwkv7", BATCHES, 1.6e-5),
    ("arwkv7_600", "arwkv7", None, 1.6e-5),
    ("arwkv7_wide", "arwkv7_wide", None, 1.5e-5),
    ("arwkv7_wide_long", "arwkv7_wide", None, 1.9e-5),
    ("arwkv7_wide_batches", "arwkv7_wide", BATCHES, 1.8e-5),
    ("arwkv7_wide_600", "arwkv7_wide", None, 1.8e-5),
];

/// No copy of either Q8_0 file moves a logit, so theirs is what the oracle
/// calls the same golden (`tools/oracle/goldens.py --tol`).
pub const Q8_LIMIT: f32 = 3e-6;

/// A fixture as a run loads it.
pub fn load(name: &str) -> RwkvEngine {
    super::backend();
    let path = super::graph_fixture_path(name);
    match load_rwkv_engine_from_path(std::path::Path::new(&path)).expect("fixture loads") {
        ServedEngine::Rwkv(engine) => *engine,
        _ => panic!("{name} is not served by the RWKV engine"),
    }
}

/// Holds `name`'s answer over `rows` to its golden.
pub fn hold(name: &str, golden: &Golden, rows: &[Vec<f32>], limit: f32, route: &str) {
    let each = rows.iter().zip(&golden.logits);
    let worst = each.map(|(a, b)| worst_vs(a, b)).fold(0f32, super::nan_max);
    eprintln!("{name} {route}: worst {worst:e}");
    assert!(worst <= limit, "{name} {route}: worst {worst:e}");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, golden.tokens, "{name} {route}");
}

/// Every case's prompt as libllama had it, then cut so that no batch is as long
/// as the next, then token by token: the rows and the matrices a layer keeps
/// cross every cut. The prompts of 600 tokens cross an `n_ubatch` too.
pub fn every_cut_is_llama_cpps_answer(cases: &[Case]) {
    for &(name, file, batches, limit) in cases {
        let (engine, g) = (load(file), read_golden(name));
        let n = g.prompt.len();
        for (route, batches) in [
            ("as libllama", batches.map_or(vec![n], <[usize]>::to_vec)),
            ("cut", vec![1, 3, n - 4]),
            ("sevens", cut(&g.prompt, 7)),
            ("single tokens", vec![1; n]),
        ] {
            let rows = greedy_of(name, &engine, &g.prompt, &batches, STEPS);
            hold(name, &g, &rows, limit, route);
        }
    }
}

/// Gives `check` the answers of the Q8_0 file `name`, its matrices on the
/// integer kernels `frink` ships, whole and token by token. For a binary of its
/// own with one test: `FRINK_CPU_INT_DOT` is read once per process.
pub fn quantized(name: &str, check: impl Fn(&Golden, &[Vec<f32>], &str)) {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    super::backend();
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    let (engine, g) = (load(name), read_golden(name));
    for batches in [vec![g.prompt.len()], vec![1; g.prompt.len()]] {
        let rows = greedy_of(name, &engine, &g.prompt, &batches, STEPS);
        check(&g, &rows, &format!("in {}", batches.len()));
    }
}

/// The Q8_0 file `name` within [`Q8_LIMIT`].
pub fn a_quantized_decode_is_llama_cpps(name: &str) {
    quantized(name, |g, rows, route| hold(name, g, rows, Q8_LIMIT, route));
}
