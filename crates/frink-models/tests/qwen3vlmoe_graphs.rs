//! `qwen3vlmoe`, Qwen3-VL's routed text tower, checked against llama.cpp
//! itself (`src/models/qwen3vlmoe.cpp` at `447c7e64`,
//! `crate::models::qwen3vlmoe` for the facts), on text prompts. Images go
//! through `tests/mtmd_decode_graphs.rs`, against libmtmd.
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture (CPU,
//! F32 KV, flash attention off); CI regenerates them
//! (`tools/oracle/goldens.tsv`). The 32-step greedy decodes are
//! `fixtures/decode_steps/qwen3vlmoe_{text,sections}.txt`, run by
//! `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `qwen3vlmoe_text` | 2 of 5 experts, 28 wide where `feed_forward_length` is 40, two deepstack layers of three |
//! | `qwen3vlmoe_sections` | no expert width (40 / 2 = 20), and a band on the fourth position stream |
//! | `qwen3vlmoe_q8` | the first, 64 wide in Q8_0, for Metal (`tests/qwen3vlmoe_metal.rs`) |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_qwen2vl_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/qwen3vlmoe_text_tiny.gguf --text-qwen3vlmoe \
//!     [--q8 | --sections 3,1,1,0 --freq-base 100 --no-expert-width]
//! ```

mod common;
use common::{
    assert_all_three_paths_match, graph_caches, load_graph_fixture, worst_vs, GRAPH_PROMPT,
};
use frink_models::Decoder;
use frink_moe::GatingFunction;

const TEXT: &str = "qwen3vlmoe_text";
const SECTIONS: &str = "qwen3vlmoe_sections";

const QWEN3VLMOE_TEXT_GOLDEN: [f32; 48] = [
    1.3996305,
    -0.73616415,
    -0.7819742,
    1.5311141,
    0.34663785,
    2.0240717,
    0.3202515,
    -1.219501,
    0.71037465,
    0.105991244,
    -2.0394769,
    0.57741153,
    0.8571337,
    0.80455935,
    0.27488992,
    -0.42733243,
    0.13352692,
    1.9640907,
    -0.94193727,
    -2.098539,
    -0.55023754,
    -1.0817063,
    1.3431722,
    -1.4400177,
    1.313453,
    -0.037407637,
    -1.2390391,
    1.7977738,
    -0.32757163,
    3.20794,
    0.28845826,
    0.50728756,
    0.18210465,
    1.8245162,
    -1.0784765,
    -1.5599346,
    -0.8079624,
    -0.38848314,
    -1.1071726,
    -0.79288,
    -0.016035438,
    0.23883104,
    1.978147,
    1.8065863,
    0.04716724,
    1.1192732,
    -2.477237,
    -1.7240484,
];

const QWEN3VLMOE_SECTIONS_GOLDEN: [f32; 48] = [
    1.7827406,
    -0.38370657,
    2.3638203,
    -0.3166615,
    0.32706994,
    -0.7147882,
    0.70788753,
    0.39576268,
    -0.4259427,
    -0.69223195,
    1.1591432,
    -0.19887185,
    -0.066832304,
    -0.18652767,
    -0.7830688,
    2.348061,
    1.3262509,
    -0.57256866,
    -0.7528516,
    -0.680413,
    -0.12071288,
    -1.5137756,
    2.5062816,
    0.69811696,
    1.4012877,
    -2.1784866,
    0.5414533,
    1.4371977,
    1.8549911,
    -0.13470745,
    -1.3672334,
    0.8604801,
    1.2189353,
    -2.3692,
    0.43100405,
    0.5759005,
    -0.07215208,
    0.13258368,
    3.3891475,
    0.6492304,
    -0.52796865,
    0.021754995,
    -0.67315197,
    -0.24272028,
    2.1529865,
    2.8136988,
    1.9693339,
    0.5798818,
];

fn decode(decoder: &Decoder) -> Vec<f32> {
    let mut kv = graph_caches(decoder);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = decoder.forward_token(tok, pos, &mut kv);
    }
    out
}

#[test]
fn qwen3vlmoe_text_matches_llama_cpp_on_all_three_paths() {
    let worst = worst_vs(&decode(&load_graph_fixture(TEXT)), &QWEN3VLMOE_TEXT_GOLDEN);
    println!("{TEXT}: max |delta| {worst:.3e}");
    assert_all_three_paths_match(TEXT, &QWEN3VLMOE_TEXT_GOLDEN);
}

/// Without `expert_feed_forward_length` an expert is
/// `feed_forward_length / expert_used_count` wide (`:56`).
#[test]
fn qwen3vlmoe_sections_matches_llama_cpp_on_all_three_paths() {
    let d = load_graph_fixture(SECTIONS);
    assert_eq!(d.layers[0].moe.with_expert(0, |e| e.gate.rows()), 20);
    let worst = worst_vs(&decode(&d), &QWEN3VLMOE_SECTIONS_GOLDEN);
    println!("{SECTIONS}: max |delta| {worst:.3e}");
    assert_all_three_paths_match(SECTIONS, &QWEN3VLMOE_SECTIONS_GOLDEN);
}

/// Each part moves the logits on its own, so a loader that dropped any of
/// them is caught by the golden rather than agreeing with it by accident.
#[test]
fn each_piece_is_visible_in_the_logits() {
    let diverges = |name: &str, golden: &[f32], what: &str, change: &dyn Fn(&mut Decoder)| {
        let mut d = load_graph_fixture(name);
        change(&mut d);
        let worst = worst_vs(&decode(&d), golden);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };
    let text = |what: &str, change: &dyn Fn(&mut Decoder)| {
        diverges(TEXT, &QWEN3VLMOE_TEXT_GOLDEN, what, change)
    };
    text("sigmoid gating", &|d| {
        d.config.moe.gating = GatingFunction::Sigmoid
    });
    text("weights not renormalised", &|d| {
        d.config.moe.norm_topk_prob = false
    });
    text("no Q norm", &|d| {
        d.layers.iter_mut().for_each(|l| l.attn.q_norm = None)
    });
    text("no K norm", &|d| {
        d.layers.iter_mut().for_each(|l| l.attn.k_norm = None)
    });
    diverges(
        SECTIONS,
        &QWEN3VLMOE_SECTIONS_GOLDEN,
        "plain NEOX (band 4 rotated)",
        &|d| d.config.rope_freqs = None,
    );
}
