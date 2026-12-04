//! Granite Switch, checked against llama.cpp itself
//! (`src/models/granite-switch.cpp` at `ee467158`,
//! `crate::models::granite_switch` for the facts).
//!
//! Granite's dense body with a per-token LoRA adapter selection
//! (`frink_models::adapter_switch`), each piece drawn so it moves the
//! logits and so the forms it could be confused with answer differently
//! (`each_seam_is_visible_in_the_logits` measures it):
//!
//! - activation tokens 7, 41 and 19 activate adapters 1, 2 and 3 and are
//!   embedded as tokens 44, 45 and 46 (`:151-180,250`);
//! - the router layer past the last block (`:56-71,262-286`): over the
//!   prompt `3 7 11 19 23 5` at the default gain it answers slot 0, then
//!   1, 1, then the rounded mean of slots 1 and 3, 2, three times, so
//!   three slots carry the six tokens; at gain 0.5 (`granite_switch_soft`)
//!   the softmax no longer lets one activation token dominate and every
//!   token after the first takes slot 1;
//! - `B[slot] (A[slot] x)` on all seven projections (`:194-220,355-357,
//!   378,401-405`), every adapter's pairs nonzero and slot 0 the zero
//!   adapter the converter writes;
//! - Granite's four multipliers, a fused `attn_qkv`, the tied head, and
//!   (`granite_switch_soft`) `rope.scaling.finetuned` false.
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `ee467158` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/granite_switch.txt`,
//! run by `tests/decode_step_graphs.rs` on every body.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `granite_switch` | every key above, router gain 15 (the converter's default, written) |
//! | `granite_switch_soft` | router gain 0.5, `rope.scaling.finetuned` false |
//! | `granite_switch_shortids` | two substitute ids for three adapters (`:42-46`): refused by both |
//! | `granite_switch_nodownb` | no `blk.1.ffn_down.lora_b` (`:130`, flag 0): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_granite_switch_fixture.py \
//!     crates/frink-models/tests/fixtures/granite_switch_tiny.gguf \
//!     [--soft | --short-ids | --no-down-b]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/granite_switch_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_core::tensor::Tensor;
use frink_core::weight_matrix::WeightMatrix;
use frink_models::adapter_switch::{AdapterSwitch, LoraBank};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::{Decoder, ModelConfig};

const SWITCH: &str = "granite_switch";
const SOFT: &str = "granite_switch_soft";
const SHORT_IDS: &str = "granite_switch_shortids";
const NO_DOWN_B: &str = "granite_switch_nodownb";

const SWITCH_GOLDEN: [f32; 48] = [
    1.2222414,
    -3.3756268,
    -2.4184082,
    -6.278377,
    -1.4108815,
    5.5234814,
    -4.406734,
    1.7781496,
    -1.93151,
    -2.8740458,
    -0.20815486,
    0.46704394,
    1.7789991,
    1.484597,
    0.5805203,
    1.3985909,
    2.4990203,
    -6.0739074,
    -3.1906204,
    -1.9640741,
    -1.0640662,
    0.9786447,
    -2.608625,
    -0.23273897,
    3.1929326,
    2.7430282,
    -6.2739916,
    -4.0081544,
    5.03285,
    1.584319,
    0.18218529,
    -0.24532628,
    -2.2820358,
    -1.085809,
    1.1855984,
    -3.9279182,
    -1.4881263,
    0.7367358,
    -4.3070273,
    -0.39249206,
    -3.4762049,
    5.45529,
    -0.093586564,
    2.769322,
    -2.303069,
    1.9023736,
    0.83141375,
    -2.2949991,
];

const SOFT_GOLDEN: [f32; 48] = [
    2.2154064,
    -0.9720611,
    -5.140275,
    -0.7824435,
    3.6653967,
    7.290025,
    -0.5755944,
    3.8743505,
    -0.24202943,
    1.1071677,
    -3.1635184,
    -0.5401937,
    -3.9267104,
    -2.1231453,
    2.2645736,
    -0.14819393,
    -1.648022,
    -4.924651,
    0.0084319115,
    1.6149782,
    -0.95120394,
    0.52139854,
    1.2209746,
    3.1992192,
    5.010521,
    0.982473,
    0.82948756,
    1.5911621,
    4.0350304,
    1.1929913,
    0.34030706,
    -0.53619105,
    3.0464504,
    -3.3346949,
    -0.5311328,
    1.130115,
    1.798124,
    2.5948367,
    2.939527,
    -5.785252,
    -3.8848362,
    5.0547194,
    0.86966527,
    3.2959511,
    -3.5062835,
    -1.8872042,
    -2.7112234,
    0.5017353,
];

fn decode(decoder: &Decoder) -> Vec<f32> {
    let mut kv = graph_caches(decoder);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = decoder.forward_token(tok, pos, &mut kv);
    }
    out
}

/// Every bank of every layer, by name.
fn banks(d: &mut Decoder) -> Vec<(&'static str, &mut LoraBank)> {
    let mut out = Vec::new();
    for layer in d.layers.iter_mut() {
        let sw = layer
            .switch
            .as_mut()
            .expect("every layer carries its banks");
        out.extend([
            ("q", &mut sw.q),
            ("k", &mut sw.k),
            ("v", &mut sw.v),
            ("o", &mut sw.o),
            ("gate", &mut sw.gate),
            ("up", &mut sw.up),
            ("down", &mut sw.down),
        ]);
    }
    out
}

/// The switch, editable.
fn switch_mut(d: &mut Decoder) -> &mut AdapterSwitch {
    std::sync::Arc::make_mut(d.config.adapter_switch.as_mut().expect("a switch model"))
}

fn zero(m: &WeightMatrix) -> WeightMatrix {
    WeightMatrix::F32(Tensor::new(
        vec![0.0; m.rows() * m.cols()],
        vec![m.rows(), m.cols()],
    ))
}

#[test]
fn granite_switch_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(SWITCH, &SWITCH_GOLDEN);
}

/// A router gain at which the softmax averages rather than picks, and
/// RoPE switched off by `rope.scaling.finetuned`.
#[test]
fn a_soft_router_matches_llama_cpp() {
    assert_all_three_paths_match(SOFT, &SOFT_GOLDEN);
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [(SWITCH, &SWITCH_GOLDEN), (SOFT, &SOFT_GOLDEN)] {
        let out = decode(&load_graph_fixture(name));
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// The router routes the prompt to three different slots, so the
/// golden checks three adapters, not one.
#[test]
fn the_router_picks_a_slot_per_token() {
    let d = load_graph_fixture(SWITCH);
    assert_eq!(
        d.route_tokens(&GRAPH_PROMPT),
        Some(vec![0, 1, 1, 2, 2, 2]),
        "granite-switch.cpp:262-286 at gain 15"
    );
    let soft = load_graph_fixture(SOFT);
    assert_eq!(
        soft.route_tokens(&GRAPH_PROMPT),
        Some(vec![0, 1, 1, 1, 1, 1]),
        "granite-switch.cpp:262-286 at gain 0.5"
    );
}

/// What the loader built from the file.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture("graniteswitch"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Norm
        })
    ));
    let d = load_graph_fixture(SWITCH);
    let c = &d.config;
    let sw = c.adapter_switch.as_ref().expect("granite-switch.cpp:25-27");
    assert_eq!((sw.n_adapters, sw.lora_rank), (3, 4));
    assert_eq!(sw.router_gain, 15.0, "granite-switch.cpp:27");
    for (tok, slot, sub) in [(7, 1, 44), (41, 2, 45), (19, 3, 46)] {
        let t = sw.tokens[&tok];
        assert_eq!((t.slot, t.substitute), (slot, sub), "token {tok}: :48-54");
    }
    // `:65-71`: one more cache, one head at the K width, past the last
    // block.
    assert_eq!(c.n_layers, 2);
    assert_eq!(c.kv_layer_count(), 3);
    assert_eq!(c.layer_cache_geometry(2), (1, 8, 8));
    assert_eq!(graph_caches(&d).len(), 3);
    assert_eq!(c.embedding_scale, Some(1.5), "granite-switch.cpp:9");
    for layer in &d.layers {
        let sw = layer.switch.as_ref().expect("granite-switch.cpp:113-130");
        for (bank, rows, cols) in [
            (&sw.q, 32, 32),
            (&sw.k, 16, 32),
            (&sw.v, 16, 32),
            (&sw.o, 32, 32),
            (&sw.gate, 16, 32),
            (&sw.up, 16, 32),
            (&sw.down, 32, 16),
        ] {
            assert_eq!(bank.a.len(), 4);
            assert_eq!(bank.b.len(), 4);
            let (a, b) = (&bank.a.slices[1], &bank.b.slices[1]);
            assert_eq!((a.rows(), a.cols()), (4, cols));
            assert_eq!((b.rows(), b.cols()), (rows, 4));
        }
        assert!(layer.attn.o_bias.is_none() && layer.moe.dense_bias.is_none());
    }
    let soft = load_graph_fixture(SOFT);
    assert_eq!(
        soft.config.adapter_switch.as_ref().unwrap().router_gain,
        0.5
    );
}

/// Each seam moves the logits on its own, so a loader or body that
/// dropped any of them is caught by the golden rather than agreeing with
/// it by accident.
#[test]
fn each_seam_is_visible_in_the_logits() {
    let base = load_graph_fixture(SWITCH);
    assert_decoder_matches_on_all_three_paths(&base, &SWITCH_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, golden: &[f32], what: &str| {
        let worst = worst_vs(&decode(d), golden);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    // The substitution, and the routing: activation tokens embedded as
    // themselves; every activation token routed to one adapter.
    let mut d = load_graph_fixture(SWITCH);
    let tokens: Vec<usize> = switch_mut(&mut d).tokens.keys().copied().collect();
    for tok in tokens {
        switch_mut(&mut d).tokens.get_mut(&tok).unwrap().substitute = tok;
    }
    diverges(&d, &SWITCH_GOLDEN, "no substitution");
    let mut d = load_graph_fixture(SWITCH);
    for t in switch_mut(&mut d).tokens.values_mut() {
        t.slot = 1;
    }
    diverges(
        &d,
        &SWITCH_GOLDEN,
        "every activation token routed to slot 1",
    );

    // The gain: the soft fixture at the default gain routes otherwise.
    let mut d = load_graph_fixture(SOFT);
    switch_mut(&mut d).router_gain = 15.0;
    diverges(&d, &SOFT_GOLDEN, "the soft router at gain 15");

    // Each projection's delta, dropped on its own; then the adapters in
    // another order, so each slot reads another adapter's pairs.
    for which in ["q", "k", "v", "o", "gate", "up", "down"] {
        let mut d = load_graph_fixture(SWITCH);
        for (name, bank) in banks(&mut d) {
            if name == which {
                for m in bank.b.slices.iter_mut() {
                    *m = zero(m);
                }
            }
        }
        diverges(&d, &SWITCH_GOLDEN, &format!("no {which} delta"));
    }
    let mut d = load_graph_fixture(SWITCH);
    for (_, bank) in banks(&mut d) {
        bank.a.slices[1..].reverse();
        bank.b.slices[1..].reverse();
    }
    diverges(&d, &SWITCH_GOLDEN, "the adapters reversed");
}

/// `granite-switch.cpp:42-46` throws when the token arrays and the
/// count disagree; refused by name before anything is built.
#[test]
fn token_arrays_that_miss_an_adapter_are_refused_by_name() {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(SHORT_IDS)).expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(msg.contains("(3 activate, 2 substitute)"), "{msg}");
    assert!(msg.contains("granite-switch.cpp:42-46"), "{msg}");
}

/// `granite-switch.cpp:130` creates `ffn_down.lora_b` with flag 0.
#[test]
fn a_layer_without_one_of_its_lora_tensors_is_refused() {
    let path = graph_fixture_path(NO_DOWN_B);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let config = ModelConfig::from_gguf(&file).expect("the keys are all there");
    let msg = match Decoder::from_gguf(&path, config) {
        Ok(_) => panic!("loaded a file libllama refuses"),
        Err(e) => e.to_string(),
    };
    assert!(msg.contains("blk.1.ffn_down.lora_b"), "{msg}");
}
