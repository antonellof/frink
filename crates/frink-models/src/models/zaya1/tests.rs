//! The header's reads and refusals, and the router's choice where it is
//! closest. The graph itself is held against libllama's answers
//! (`tests/zaya1_graphs.rs`).

use frink_gguf::GgufValue::{self, String as Str, F32, U32};
use frink_gguf::ShardedGguf;
use frink_moe::selection::TieOrder;

use super::load::read_hparams;
use super::router::pick;
use super::{Zaya1Hparams, ZAYA1_ARCH};
use crate::loader::required::testing::Edited;
use crate::loader::LoadError;

fn read(name: &str, edits: &[(&str, Option<GgufValue>)]) -> Result<Zaya1Hparams, LoadError> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let file = ShardedGguf::open(format!("{dir}/{name}.gguf")).unwrap();
    let edits = edits
        .iter()
        .map(|(k, v)| (format!("{ZAYA1_ARCH}.{k}"), v.clone()))
        .collect::<Vec<_>>();
    read_hparams(&Edited { file: &file, edits })
}

#[test]
fn the_fixtures_header_reads_as_it_was_written() {
    let hp = read("zaya1_tiny", &[]).unwrap();
    let want = Zaya1Hparams {
        n_layer: 4,
        n_embd: 32,
        n_vocab: 48,
        n_head: 4,
        head_dim: 8,
        n_rot: 4,
        rope_theta: 500.0,
        rms_eps: 1e-5,
        n_expert: 6,
        n_ff_exp: 24,
        n_router: 16,
    };
    assert_eq!(hp, want);
    assert_eq!(hp.n_qk(), 48);
    // Absent, a head's width is its share of the embedding and all of it
    // turns, at the common base.
    let bare = [
        ("attention.key_length", None),
        ("attention.value_length", None),
        ("rope.dimension_count", None),
        ("rope.freq_base", None),
    ];
    let hp = read("zaya1_tiny", &bare).unwrap();
    assert_eq!((hp.head_dim, hp.n_rot, hp.rope_theta), (8, 8, 10_000.0));
}

#[test]
fn a_header_this_engine_does_not_serve_is_refused_by_name() {
    let text = |s: &str| Some(Str(s.to_string()));
    for (edits, why) in [
        (vec![("ssm.conv_kernel", Some(U32(3)))], "ssm.conv_kernel"),
        (vec![("ssm.conv_kernel", None)], "ssm.conv_kernel"),
        (
            vec![("attention.head_count_kv", Some(U32(4)))],
            "head_count_kv",
        ),
        (vec![("attention.head_count_kv", None)], "head_count_kv"),
        (vec![("attention.head_count", Some(U32(5)))], "evenly"),
        (
            vec![("attention.value_length", Some(U32(4)))],
            "value_length",
        ),
        (
            vec![("expert_used_count", Some(U32(2)))],
            "expert_used_count",
        ),
        (
            vec![("rope.dimension_count", Some(U32(3)))],
            "dimension_count",
        ),
        (
            vec![("rope.dimension_count", Some(U32(10)))],
            "dimension_count",
        ),
        (vec![("rope.scaling.type", text("yarn"))], "rope.scaling"),
        (
            vec![("rope.scaling.factor", Some(F32(2.0)))],
            "rope.scaling",
        ),
        (
            vec![("rope.scaling.attn_factor", Some(F32(1.5)))],
            "attn_factor",
        ),
        (vec![("router_hidden_size", None)], "router_hidden_size"),
        (
            vec![("expert_feed_forward_length", None)],
            "expert_feed_forward_length",
        ),
        (
            vec![("attention.layer_norm_rms_epsilon", None)],
            "layer_norm_rms_epsilon",
        ),
    ] {
        let said = read("zaya1_tiny", &edits).expect_err(why).to_string();
        assert!(said.contains(why), "{edits:?}: {said}");
    }
}

/// `1 - step(skip - best)`: a tie keeps the expert, and the next float up
/// skips it.
#[test]
fn an_expert_is_skipped_only_by_a_strictly_better_class() {
    let order = TieOrder::LowestIndex;
    let tie = [0.25, 0.375, 0.375];
    assert_eq!(pick(&tie, &[0.0; 3], order), Some(1));
    let above = [0.25, 0.375, 0.375f32.next_up()];
    assert_eq!(pick(&above, &[0.0; 3], order), None);
    // The bias reaches the skip class too, either way.
    assert_eq!(pick(&above, &[0.0, 0.0, -0.125], order), Some(1));
    assert_eq!(pick(&tie, &[0.0, 0.0, 0.125], order), None);
    // And it picks among the experts.
    assert_eq!(pick(&tie, &[0.25, 0.0, 0.0], order), Some(0));
    // `ggml_step(NaN)` is 0: a broken router is not a skipped expert.
    assert!(pick(&[f32::NAN; 3], &[0.0; 3], order).is_some());
}
