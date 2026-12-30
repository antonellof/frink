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
    2.0780132,
    -0.18134983,
    -2.1408343,
    0.55482787,
    -0.31972405,
    -1.5742743,
    1.3625382,
    1.3006,
    -0.1523158,
    -2.452125,
    3.0384278,
    -3.1168013,
    -0.35803354,
    1.3737715,
    2.338437,
    -0.8738265,
    1.00401,
    1.6354963,
    -0.96908885,
    0.1790488,
    -0.9797208,
    1.0789685,
    2.9202638,
    -2.904027,
    0.06695187,
    0.33741486,
    -0.32067868,
    -0.8819848,
    -1.1431525,
    1.5809312,
    0.2299923,
    0.6247149,
    0.6282837,
    1.8222227,
    -0.24616444,
    -2.2976723,
    -0.22957057,
    0.76903266,
    1.8036891,
    2.127018,
    1.3727641,
    -2.066371,
    -0.19921699,
    0.14594775,
    -0.6800398,
    1.1373823,
    -1.8048337,
    0.46590385,
];

const QWEN3VLMOE_SECTIONS_GOLDEN: [f32; 48] = [
    -0.41284198,
    -1.9662461,
    -1.3190862,
    0.43819952,
    0.3648532,
    0.38372558,
    -0.65870005,
    0.25144583,
    -0.39907277,
    -0.8105456,
    1.6998992,
    -0.6746943,
    0.020065576,
    1.4184878,
    0.894822,
    -0.44103292,
    -0.5533431,
    0.39464012,
    0.7039697,
    0.7779988,
    1.1720749,
    -1.6747342,
    0.15796623,
    0.59228164,
    1.7795098,
    0.04576391,
    -1.1502492,
    0.5299562,
    -0.6367727,
    -1.1393914,
    2.6993916,
    -1.5499471,
    1.2027541,
    1.0920199,
    -0.19556907,
    0.8170046,
    -0.053698897,
    -0.9176759,
    -0.93143034,
    1.7866709,
    -0.27759683,
    -0.10144591,
    -0.7230885,
    0.07355559,
    -1.3119829,
    0.29231408,
    -1.3114216,
    0.5853007,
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
