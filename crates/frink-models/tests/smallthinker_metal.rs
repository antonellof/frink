//! SmallThinker on Metal, held to libllama's own Metal build at the pin over
//! the same files: `-ngl 99`, an f16 cache and flash attention on auto
//! (`fixtures/decode_steps/smallthinker*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! libllama turns flash attention off for the heads of 8 that two of the files
//! have, and Frink does not (ADR 0009). That shows with a prompt of 40 and
//! not of 12, so those two have 12, and `smallthinker_wide`, with heads of 32, one of 40.
//! `scripts/make_smallthinker_fixture.py --wide` makes it; libllama alone chose
//! its seed and prompt, the first whose 64 copies keep every token and where the
//! lowest index takes a wrong expert in the prompt and in the steps.
//!
//! Its router is a sigmoid without a bias, which ggml-metal does not fuse:
//! the experts come from its argsort, and of equal scores that takes others
//! than the lowest index (#1193, `frink_quant::tie_order`). The fixtures'
//! routers give equal scores often, all of a row's at times, so the order
//! shows in the logits.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::metal_limit;
use common::metal_cases::{hold_to_libllamas_metal, whole, MetalCase};
use common::{load_graph_fixture, pin_backend, Backend};

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one. These are the limits themselves,
/// not twice them, and were fixed before Frink ran on the goldens. On
/// GitHub's virtual Mac they are doubled ([`metal_limit`]); the lowest index
/// misses `smallthinker_wide`'s worst row by 100 times, so it shows there too.
const CASES: [MetalCase; 3] = [
    MetalCase {
        file: "smallthinker",
        tokens: 12,
        prompt_row: [3.0e-4, 5.5e-4],
        worst_row: [3.0e-4, 5.6e-4],
        median_row: [1.3e-4, 2.9e-4],
    },
    MetalCase {
        file: "smallthinker_swa2",
        tokens: 12,
        prompt_row: [4.0e-4, 4.7e-4],
        worst_row: [4.0e-4, 4.7e-4],
        median_row: [9.2e-5, 3.2e-4],
    },
    MetalCase {
        file: "smallthinker_wide",
        tokens: 40,
        prompt_row: [2.2e-3, 2.6e-3],
        worst_row: [5.6e-3, 1.9e-2],
        median_row: [2.0e-3, 1.9e-3],
    },
];

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn equal_router_scores_take_llama_cpps_experts() {
    pin_backend(Backend::Metal);
    hold_to_libllamas_metal(&CASES, load_graph_fixture, metal_limit, whole);
}
