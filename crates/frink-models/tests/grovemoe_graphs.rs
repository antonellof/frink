//! GroveMoE, checked against llama.cpp itself (`src/models/grovemoe.cpp`
//! at `447c7e64`, `crate::models::grovemoe` for the facts).
//!
//! The one new piece is the second bank of experts, one for every group
//! of the first bank's (`crate::chunk_experts`). The fixtures draw each
//! part of it so it moves the logits (`each_part_is_visible_in_the_logits`
//! measures it).
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/grovemoe.txt`, run by
//! `tests/decode_step_graphs.rs` on the
//! CPU and on Metal. `tests/grovemoe_metal.rs` runs both banks on Metal.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `grovemoe` | 3 of 9 experts in groups of 3, a chunk width of 12, scale 0.7 |
//! | `grovemoe_plain` | no chunk width (a head's, 8), no `output.weight`, and the routing keys nothing upstream reads |
//! | `grovemoe_rounding` | 82 experts in groups of 41, where `41 * (1.0f / 41)` is below 1 |
//! | `grovemoe_q8` | the first in Q8_0, for Metal |
//! | `grovemoe_bad_group` | groups of 4 for 9 experts (`:31-33`): refused by both |
//! | `grovemoe_no_scale` | no `expert_group_scale` (`:6`): refused by both |
//! | `grovemoe_no_q_norm` | no `blk.1.attn_q_norm.weight` (`:44`): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_grovemoe_fixture.py \
//!     crates/frink-models/tests/fixtures/grovemoe_tiny.gguf \
//!     [--plain | --rounding | --q8 | --bad-group | --no-scale | --no-q-norm]
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths,
    assert_store_backed_matches_resident, graph_caches, graph_fixture_path, load_graph_fixture,
    try_load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::decoder::ExpertBacking;
use frink_models::{Decoder, ModelConfig};
use frink_moe::GatingFunction;

const GROVEMOE_GOLDEN: [f32; 48] = [
    -0.93639326,
    -1.9874594,
    -0.78474504,
    0.102029145,
    -1.6288202,
    -2.2508578,
    1.1854907,
    -0.44656986,
    -2.0308797,
    2.715722,
    -1.0517571,
    -1.2007813,
    1.2558722,
    -2.509312,
    0.795595,
    -1.44245,
    2.955467,
    0.5342845,
    -1.2662861,
    1.733497,
    -0.33098394,
    -2.3252048,
    1.564529,
    -0.7306812,
    -1.2299019,
    -2.852995,
    -0.35621142,
    0.8996806,
    0.29656819,
    -1.1946942,
    -1.1436175,
    1.8087554,
    0.96645427,
    -0.7071265,
    -0.5659795,
    2.3035195,
    -0.6387626,
    -0.7552509,
    -2.376896,
    1.8105891,
    -0.6085697,
    2.6554866,
    -1.3901565,
    -0.8561672,
    2.3330297,
    -0.10943365,
    2.6314309,
    -3.443552,
];

const GROVEMOE_PLAIN_GOLDEN: [f32; 48] = [
    6.097929,
    2.7096226,
    -2.6262589,
    0.79194665,
    -7.385434,
    -2.3495307,
    0.06606746,
    -8.502829,
    -2.8124404,
    0.9000503,
    0.3050853,
    -1.453537,
    -5.9331703,
    -3.174196,
    -10.483002,
    -0.8019235,
    -4.777048,
    2.7937863,
    0.58038914,
    -3.433236,
    0.29288077,
    8.937757,
    1.1001055,
    -3.8475204,
    -3.5128233,
    1.7317382,
    0.041018963,
    -8.802803,
    -5.2090187,
    0.46681046,
    -0.7339442,
    -6.939516,
    -1.1611199,
    -4.5371966,
    6.2656507,
    -15.393961,
    -4.1106253,
    2.702816,
    4.1665425,
    -2.4116502,
    0.6512239,
    0.0448637,
    -11.353229,
    -4.464928,
    0.055683494,
    -3.5677793,
    1.2006204,
    10.932014,
];

const GROVEMOE_ROUNDING_GOLDEN: [f32; 48] = [
    -1.3251369,
    0.037574768,
    -0.19368112,
    -2.1281035,
    1.4952847,
    0.5063312,
    -0.94858253,
    -0.5740041,
    -0.98071134,
    -0.13201177,
    0.3934874,
    -0.6091148,
    -1.0303715,
    2.4888809,
    0.43266714,
    0.9904334,
    -0.32130215,
    -2.089932,
    -0.9999038,
    2.9388723,
    0.7420337,
    -0.2974374,
    2.2014139,
    0.7075894,
    1.6635227,
    0.9472765,
    0.13428575,
    -0.3696205,
    -0.37278196,
    0.47409844,
    1.7247448,
    -0.00062279403,
    -0.43746352,
    -1.4371262,
    -0.6389667,
    -0.06340426,
    -0.27759284,
    -4.0175214,
    -0.16336834,
    -0.15172416,
    -1.530024,
    2.019998,
    -0.67899144,
    -1.0722146,
    0.4341227,
    0.8335037,
    -1.170753,
    0.10048503,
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
fn grovemoe_matches_llama_cpp_on_all_three_paths() {
    let worst = worst_vs(&decode(&load_graph_fixture("grovemoe")), &GROVEMOE_GOLDEN);
    println!("grovemoe: max |delta| {worst:.3e}");
    assert_all_three_paths_match("grovemoe", &GROVEMOE_GOLDEN);
}

/// A chunk expert is as wide as a head when no key says otherwise, the
/// embedding stands in for `output.weight`, and the file's sigmoid gating,
/// weight scale, unnormalised weights, shared expert and dense lead are
/// dead keys.
#[test]
fn what_grovemoe_does_not_read_changes_nothing() {
    assert_all_three_paths_match("grovemoe_plain", &GROVEMOE_PLAIN_GOLDEN);
    let d = load_graph_fixture("grovemoe_plain");
    let c = &d.config;
    assert_eq!(c.moe.gating, GatingFunction::Softmax, "grovemoe.cpp:146");
    assert!(c.moe.norm_topk_prob, "grovemoe.cpp:144");
    assert_eq!(c.moe.expert_weights_scale, 1.0);
    for layer in &d.layers {
        assert_eq!(layer.moe.n_experts(), 9);
        assert!(layer.moe.shared_experts.is_empty());
        let chunk = layer.moe.chunk.as_ref().expect("every layer routes");
        assert_eq!(chunk.bank.with_expert(0, |e| e.gate.rows()), 8);
    }
}

/// Expert 41 of groups of 41 runs chunk 0, where a division says 1.
#[test]
fn the_chunk_id_rounds_as_the_graphs_does() {
    assert_all_three_paths_match("grovemoe_rounding", &GROVEMOE_ROUNDING_GOLDEN);
}

/// A prompt of 32 tokens or more takes the body that gathers tokens by
/// expert, and it answers what the token-by-token one does.
#[test]
fn a_long_prompt_runs_both_banks_the_same() {
    let d = load_graph_fixture("grovemoe");
    let prompt: Vec<usize> = (0..40).map(|i| 3 + (i * 7919 + 13) % 45).collect();
    let mut one = graph_caches(&d);
    let mut last = Vec::new();
    for (pos, &t) in prompt.iter().enumerate() {
        last = d.forward_token(t, pos, &mut one);
    }
    let rows = d.forward_batch(&prompt, 0, &mut graph_caches(&d));
    let worst = worst_vs(rows.last().unwrap(), &last);
    println!("40 tokens at once: max |delta| {worst:.3e}");
    assert!(worst < GRAPH_TOL, "{worst}");
}

/// Under an expert budget the ordinary experts are read from the file as
/// they are chosen and the chunk experts stay in memory: the same bits.
#[test]
fn streamed_experts_answer_the_same() {
    let path = graph_fixture_path("grovemoe_q8");
    assert_store_backed_matches_resident(&path, || {
        let file = frink_gguf::GgufFile::open(graph_fixture_path("grovemoe_q8")).unwrap();
        ModelConfig::from_gguf(&file).unwrap()
    });
}

/// What the loader built from the file.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture("grovemoe"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture("grovemoe");
    assert_eq!(d.layers.len(), 3);
    for layer in &d.layers {
        assert!(layer.attn.q_norm.is_some() && layer.attn.k_norm.is_some());
        let chunk = layer.moe.chunk.as_ref().expect("every layer routes");
        assert_eq!((layer.moe.n_experts(), chunk.bank.n_experts()), (9, 3));
        assert_eq!((chunk.group, chunk.scale), (3, 0.7));
        assert_eq!(chunk.bank.with_expert(2, |e| e.up.rows()), 12);
    }
}

/// Each part moves the logits on its own, so a loader that dropped any of
/// them is caught by the golden rather than agreeing with it by accident.
#[test]
fn each_part_is_visible_in_the_logits() {
    let base = load_graph_fixture("grovemoe");
    assert_decoder_matches_on_all_three_paths(&base, &GROVEMOE_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |what: &str, change: &dyn Fn(&mut Decoder)| {
        let mut d = load_graph_fixture("grovemoe");
        change(&mut d);
        let worst = worst_vs(&decode(&d), &GROVEMOE_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };
    diverges("the chunk experts dropped", &|d| {
        d.layers.iter_mut().for_each(|l| l.moe.chunk = None)
    });
    diverges("the chunk sum not scaled", &|d| {
        for l in &mut d.layers {
            l.moe.chunk.as_mut().unwrap().scale = 1.0;
        }
    });
    diverges("the chunk experts in another order", &|d| {
        for l in &mut d.layers {
            let ExpertBacking::Resident(bank) = &mut l.moe.chunk.as_mut().unwrap().bank.experts
            else {
                panic!("the chunk experts are always resident");
            };
            bank.reverse();
        }
    });
    diverges("the Q norm dropped", &|d| {
        d.layers.iter_mut().for_each(|l| l.attn.q_norm = None)
    });
}

/// libllama refuses all three as well.
#[test]
fn what_libllama_refuses_is_refused_by_name() {
    for (name, needle) in [
        ("grovemoe_bad_group", "experts_per_group 4 does not divide"),
        ("grovemoe_no_scale", "grovemoe.expert_group_scale"),
        ("grovemoe_no_q_norm", "blk.1.attn_q_norm.weight"),
    ] {
        let msg = try_load_graph_fixture(name).err().expect(name).to_string();
        assert!(msg.contains(needle), "{name}: {msg}");
    }
}
