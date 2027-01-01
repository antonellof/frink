//! `rwkv7` and `arwkv7` (`src/models/rwkv7.cpp`, `arwkv7.cpp`) against
//! libllama. `scripts/make_rwkv7_fixture.py` says what each file shows, and
//! `common/rwkv7.rs` where the limits come from.

mod common;
use common::engine_golden::{cut, greedy_of, read_golden, STEPS};
use common::rwkv7::{hold, load, CASES};

/// The prompt as libllama had it, then cut so that no batch is as long as the
/// next, then token by token: the two rows and the matrices a layer keeps
/// cross every cut. The prompts of 600 tokens cross an `n_ubatch` too.
///
/// Sabotage: keep the first row of a batch in `shifted`; start the recurrence
/// from zeros in `RwkvEngine::prefill`.
#[test]
fn every_cut_of_the_prompt_is_llama_cpps_answer() {
    for &(name, file, batches, limit) in CASES {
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
