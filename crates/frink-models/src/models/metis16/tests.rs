//! The header's reads and refusals, and the parts a whole run shows only
//! together. The graph itself is held against libllama's answers
//! (`tests/metis16_graphs.rs`).

use frink_core::weight_matrix::HostScope;
use frink_gguf::GgufValue::{self, Array, F32, U32};
use frink_gguf::ShardedGguf;
use frink_moe::selection::TieOrder;

use super::load::{load_metis16_engine, read_hparams};
use super::memory::Bank;
use super::moe::{certainty, pick, Routed};
use super::{LayerKind, Metis16Hparams, METIS16_ARCH};
use crate::learned_streams::Streams;
use crate::loader::required::testing::Edited;
use crate::loader::LoadError;

fn open(name: &str) -> ShardedGguf {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    ShardedGguf::open(format!("{dir}/{name}.gguf")).unwrap()
}

fn read(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Metis16Hparams, LoadError> {
    let edits = edits
        .iter()
        .map(|(k, v)| (format!("{METIS16_ARCH}.{k}"), v.clone()))
        .collect::<Vec<_>>();
    read_hparams(&Edited {
        file: &open(name),
        edits,
    })
}

#[test]
fn the_fixtures_header_reads_as_it_was_written() {
    let hp = read("metis16_tiny", &[]).unwrap();
    let kind = |n_kv| LayerKind { n_kv, n_ff_exp: 24 };
    let want = Metis16Hparams {
        layers: vec![kind(0), kind(2), kind(0)],
        n_pass: 3,
        n_stream: 4,
        n_embd: 32,
        n_vocab: 48,
        n_head: 4,
        head_dim: 8,
        rms_eps: 1e-5,
        ssm_eps: 1e-2,
        n_expert: 6,
        n_used: 3,
        n_ff_shexp: 20,
        n_latent: 16,
        n_mem: 12,
        n_route: 8,
        lora_rank: 3,
        cont_limit: 0.8,
    };
    assert_eq!(hp, want);
    // `build_mamba2_layer` takes the common epsilon where its own is 0.
    let hp = read("metis16_tiny", &[("ssm.norm_epsilon", Some(F32(0.0)))]).unwrap();
    assert_eq!(hp.ssm_eps, 1e-5);
}

#[test]
fn a_header_this_engine_does_not_serve_is_refused_by_name() {
    let per_layer = |v: [u32; 9]| Some(Array(v.map(U32).to_vec()));
    for (edits, why) in [
        (vec![("metis.pass_count", Some(U32(0)))], "metis.pass_count"),
        (vec![("metis.pass_count", Some(U32(2)))], "metis.pass_count"),
        (vec![("metis.pass_count", None)], "metis.pass_count"),
        (vec![("block_count", Some(U32(513)))], "block_count"),
        (
            vec![(
                "attention.head_count_kv",
                per_layer([0, 2, 0, 0, 1, 0, 0, 2, 0]),
            )],
            "layer 4 does not repeat",
        ),
        (
            vec![(
                "attention.head_count_kv",
                per_layer([0, 3, 0, 0, 3, 0, 0, 3, 0]),
            )],
            "evenly",
        ),
        (
            vec![("attention.head_count_kv", per_layer([0; 9]))],
            "at least one attention layer",
        ),
        (
            vec![(
                "attention.head_count",
                per_layer([4, 4, 4, 4, 2, 4, 4, 4, 4]),
            )],
            "head_count",
        ),
        (
            vec![("attention.value_length", Some(U32(4)))],
            "value_length",
        ),
        (
            vec![("expert_used_count", per_layer([3, 3, 2, 3, 3, 2, 3, 3, 2]))],
            "expert_used_count",
        ),
        (
            vec![("expert_feed_forward_length", None)],
            "expert_feed_forward_length",
        ),
        (
            vec![("expert_shared_feed_forward_length", None)],
            "expert_shared_feed_forward_length",
        ),
        (vec![("moe_latent_size", None)], "moe_latent_size"),
        (
            vec![("hyper_connection.count", Some(U32(0)))],
            "hyper_connection.count",
        ),
        (vec![("metis.memory_length", None)], "metis.memory_length"),
        (vec![("metis.route_length", None)], "metis.route_length"),
        (
            vec![("attention.pass_lora_rank", None)],
            "attention.pass_lora_rank",
        ),
        (vec![("ssm.norm_epsilon", None)], "ssm.norm_epsilon"),
        (
            vec![("metis.continuation_logit_limit", Some(F32(-1.0)))],
            "continuation_logit_limit",
        ),
        (
            vec![("attention.layer_norm_rms_epsilon", None)],
            "layer_norm_rms_epsilon",
        ),
    ] {
        let said = read("metis16_tiny", &edits).expect_err(why).to_string();
        assert!(said.contains(why), "{edits:?}: {said}");
    }
}

/// The bias chooses, and orders what it chose; the weights know nothing of it.
#[test]
fn the_bias_picks_the_experts_and_the_bare_logits_weigh_them() {
    let logits = [1.0, 0.0, 2.0, -1.0];
    let route = pick(&logits, &[0.0, 3.5, 0.5, 0.0], 2, TieOrder::LowestIndex);
    assert_eq!(route.expert_ids, [1, 2]);
    let e = 2.0f32.exp();
    let want = [1.0 / (1.0 + e), e / (1.0 + e)];
    for (w, want) in route.weights.iter().zip(want) {
        assert!((w - want).abs() < 1e-6, "{:?}", route.weights);
    }
    let (entropy, confidence) = certainty(&[0.0; 4]);
    assert!((entropy - 4f32.ln()).abs() < 1e-6);
    assert!((confidence - 0.25).abs() < 1e-7);
}

/// What is read is absent while there is nothing to read, not a zero through
/// the projection's bias, and it reaches the streams through a gate taken
/// from them as they were; the mean handed on is ahead of that gate.
#[test]
fn an_empty_memory_answers_nothing_and_a_read_is_gated_after_its_mean() {
    let _host = HostScope::new();
    let engine = load_metis16_engine(&open("metis16_tiny"), None).unwrap();
    let (hp, m) = (&engine.hp, &engine.weights.memory);
    let d = hp.n_embd;
    let start: Vec<f32> = (0..d).map(|i| (i as f32 * 0.7).sin()).collect();
    let mut streams = Streams::apart(start, &engine.weights.stream_embd, d);
    let before = streams.planes().to_vec();
    let mut bank = Bank::default();
    assert!(m.read(&bank, &mut streams, 1).is_none());
    assert_eq!(streams.planes(), before);

    let left = Routed {
        summary: vec![0.5; hp.n_route],
        entropy: vec![1.0],
        confidence: vec![0.25],
    };
    m.write(&mut bank, &streams.mean(), &left, None);
    let found = m.read(&bank, &mut streams, 1).unwrap();
    // One entry: every stream finds the same, so their mean is what each
    // found, and each moved by its own share of it.
    let mut shares = Vec::new();
    for (now, was) in streams.planes().iter().zip(&before) {
        let c = (0..d)
            .max_by(|&a, &b| found[a].abs().total_cmp(&found[b].abs()))
            .unwrap();
        let share = (now[c] - was[c]) / found[c];
        assert!(share > 0.0 && share < 1.0, "{share}");
        for i in 0..d {
            assert!((now[i] - (was[i] + found[i] * share)).abs() < 1e-5);
        }
        shares.push(share);
    }
    assert!(shares.windows(2).any(|w| (w[0] - w[1]).abs() > 1e-2));
}

/// Each layer of each pass has a cache of its own, and the experts are
/// counted once however often they run.
#[test]
fn a_pass_has_its_own_caches_and_no_experts_of_its_own() {
    use crate::engine::Engine;
    let _host = frink_core::weight_matrix::HostScope::new();
    let engine = load_metis16_engine(&open("metis16_tiny"), None).unwrap();
    assert_eq!(engine.new_state().layers.len(), 9);
    let map = engine.expert_map();
    assert_eq!(map.layers.len(), 3);
    let (ff, z, ne) = (24, 16, 6);
    assert_eq!(engine.routed_expert_bytes(), 3 * ne * 3 * ff * z * 4);
}
