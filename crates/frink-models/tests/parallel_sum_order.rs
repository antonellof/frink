//! The order a parallel-residual layer adds its three terms in (#932).
//!
//! llama.cpp's eight graphs use three orders, and f32 addition is not
//! associative. `frink_models::parallel_residual` states each graph's;
//! these hold every host body to it: one token through the row, batch,
//! paged and multi-sequence bodies gives one answer to the bit, whatever
//! the order, and the order reaches the answer.

mod common;
use common::{graph_caches, load_graph_fixture};

use frink_core::cache::PagedKvCache;
use frink_models::decoder::Decoder;
use frink_models::parallel_residual::{parallel_residual_rows, SumOrder};

/// A fixture per row of the table whose every layer is parallel.
const FIXTURES: [(&str, &str); 8] = [
    ("cohere2", "cohere2"),
    ("cohere2moe", "cohere2moe"),
    ("command-r", "command_r"),
    ("falcon", "falcon_40b"),
    ("gptneox", "gptneox"),
    ("phi2", "phi2"),
    ("plamo", "plamo"),
    ("stablelm", "stablelm_parallel"),
];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One token through each host body.
fn every_body(d: &Decoder) -> [(&'static str, Vec<u32>); 4] {
    let token = 7;
    let row = d.forward_token(token, 0, &mut graph_caches(d));
    let batch = d.forward_batch(&[token], 0, &mut graph_caches(d)).remove(0);
    let store = std::sync::Arc::new(d.config.new_paged_kv(4, 8));
    let mut paged: Vec<PagedKvCache> = (0..d.config.n_layers)
        .map(|_| PagedKvCache::new())
        .collect();
    let paged = d
        .forward_token_paged(token, 0, &mut paged, &store)
        .expect("the store has room");
    let mut kv = [graph_caches(d)];
    let multi = d.forward_multi_seq(&[token], &[0], &mut kv).remove(0);
    [
        ("row", bits(&row)),
        ("batch", bits(&batch)),
        ("paged", bits(&paged)),
        ("multi-sequence", bits(&multi)),
    ]
}

#[test]
fn every_host_body_adds_in_the_layers_order() {
    let mut covered: Vec<&str> = FIXTURES.iter().map(|f| f.0).collect();
    let mut rows: Vec<&str> = parallel_residual_rows().map(|r| r.arch).collect();
    covered.sort_unstable();
    rows.sort_unstable();
    assert_eq!(covered, rows, "a fixture per row of the table");

    for (arch, fixture) in FIXTURES {
        let mut d = load_graph_fixture(fixture);
        let row = parallel_residual_rows().find(|r| r.arch == arch).unwrap();
        for layer in &d.layers {
            let p = layer.moe.parallel.expect("every layer is parallel");
            assert_eq!(p.order, row.order, "{arch}");
        }
        let dense = d.layers.iter().all(|l| l.moe.n_experts() <= 1);
        assert_eq!(dense, arch != "cohere2moe", "{arch}");
        let mut answers = Vec::new();
        for order in [
            SumOrder::AttnThenFfn,
            SumOrder::FfnThenAttn,
            SumOrder::BranchesThenInput,
        ] {
            for layer in d.layers.iter_mut() {
                layer.moe.parallel.as_mut().unwrap().order = order;
            }
            let [(_, first), rest @ ..] = every_body(&d);
            for (body, got) in rest {
                assert_eq!(got, first, "{arch} {order:?}: {body} against the row body");
            }
            // Two sequences in one step: each row adds its own
            // attention, as in a step whose two rows are the same token.
            // One token alone is no reference for two: from two columns
            // on, an x86 host multiplies an F32 weight by `tinyBLAS`
            // where one column takes `vec_dot`, as ggml does
            // (`ggml_f32::takes_sgemm`), and the two round apart.
            let step = |tokens: [usize; 2]| {
                let mut kv = [graph_caches(&d), graph_caches(&d)];
                d.forward_multi_seq(&tokens, &[0, 0], &mut kv)
            };
            let two = step([7, 11]);
            for (i, t) in [7, 11].into_iter().enumerate() {
                let at = format!("{arch} {order:?}: token {t} of two");
                assert_eq!(bits(&two[i]), bits(&step([t, t])[i]), "{at}");
                // In this layer's order, as the first of the batch
                // body's two rows adds. Not for a mixture: that body
                // runs the rows of one expert together, this one alone.
                if dense {
                    let batch = d.forward_batch(&[t, 7], 0, &mut graph_caches(&d));
                    assert_eq!(bits(&two[i]), bits(&batch[0]), "{at}, batch body");
                }
            }
            answers.push(first);
        }
        assert!(
            answers[0] != answers[1] && answers[1] != answers[2] && answers[0] != answers[2],
            "{arch}: an order does not reach the logits"
        );
    }
}
