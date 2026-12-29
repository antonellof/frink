//! The continuous batch's decode step on Metal: rows of several sequences
//! in one command buffer, each sequence over its own device KV
//! (`decoder/metal_multi_seq.rs`).
//!
//! Every graph fixture the fused stack serves is held to its own decode: a
//! sequence decoded beside others gives, at each step, the logits it gives
//! alone, one token at a time. That decode is held to libllama by
//! `decode_step_graphs`.
//!
//! `cargo test -p frink-models --features metal --test metal_multi_seq -- --ignored`

#![cfg(feature = "metal")]

mod common;
#[path = "common/streamed_moe.rs"]
mod streamed_moe;

use common::{graph_fixture_names, load_graph_fixture, try_load_graph_fixture};
use frink_core::cache::KvCache;
use frink_core::weight_matrix::{QuantKind, WeightBytes, WeightMatrix};
use frink_models::config::test_dense_fixture;
use frink_models::decoder::{ExpertBacking, KvWindowPolicy};
use frink_models::swa_layers::SwaLayers;
use frink_models::{Decoder, LaneRows, MultiSeqKv};

/// Both sides run on the device, so this is its launches' own spread: one
/// row against a few, at every KV type.
const TOL: f32 = 5e-3;
/// Against one prefill of the whole sequence, whose matrix products are
/// other kernels.
const PREFILL_TOL: f32 = 2e-2;

fn metal() -> bool {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return false;
    }
    common::pin_backend(common::Backend::Metal);
    true
}

fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: width");
    let delta = got
        .iter()
        .zip(want)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, common::nan_max);
    // A layer's input is the raw stream, larger than any logit.
    let tol = tol * want.iter().fold(1f32, |m, x| m.max(x.abs()));
    assert!(delta <= tol, "{what}: max |delta| {delta}, tolerance {tol}");
}

fn on_the_device(caches: &[KvCache]) -> bool {
    Decoder::metal_attn_kv_allocated(caches)
}

/// `m`, when it is F32, as Q8_0 with zeros up to `rows` and to a whole
/// block of columns.
fn store_as_q8_0(m: &mut WeightMatrix, rows: usize) {
    let Some(t) = m.f32_rows().filter(|_| m.cols() > 0) else {
        return;
    };
    let cols = m.cols().next_multiple_of(32);
    let mut data = Vec::new();
    for r in 0..rows {
        let mut row = vec![0f32; cols];
        if r < m.rows() {
            row[..m.cols()].copy_from_slice(&t.data[r * m.cols()..(r + 1) * m.cols()]);
        }
        data.extend(frink_quant::quantize_q8_0(&row));
    }
    *m = WeightMatrix::Quantized {
        data: WeightBytes::Owned(data),
        rows,
        cols,
        kind: QuantKind::Q8_0,
    };
}

/// `d` with the matrices the stack multiplies by stored as Q8_0: it has no
/// kernel for the fixtures' F32. An FFN whose width is not whole blocks
/// gets units that are always zero.
fn stored_as_q8_0(mut d: Decoder) -> Decoder {
    let hidden = d.config.hidden_dim;
    // A switched model's adapters are as wide as its FFN.
    if hidden % 32 != 0 || d.config.adapter_switch.is_some() {
        return d;
    }
    for layer in &mut d.layers {
        let a = &mut layer.attn;
        if a.o_proj.cols() % 32 == 0 {
            for m in [&mut a.q_proj, &mut a.k_proj, &mut a.v_proj, &mut a.o_proj] {
                let rows = m.rows();
                store_as_q8_0(m, rows);
            }
        }
        // These are as wide as the FFN, and keep the model off the stack.
        let moe = &layer.moe;
        if moe.ffn_sub_norm.is_some() || moe.dense_bias.is_some() || moe.expert_norms.is_some() {
            continue;
        }
        if let ExpertBacking::Resident(experts) = &mut layer.moe.experts {
            for e in experts {
                // A plain gated unit of F32 matrices, nothing else.
                let f32s = [&e.gate, &e.up, &e.down].map(|m| m.f32_rows().is_some());
                if f32s != [true; 3]
                    || e.gate.rows() != e.up.rows()
                    || e.gate.rows() != e.down.cols()
                    || [e.gate.cols(), e.up.cols(), e.down.rows()] != [hidden; 3]
                {
                    continue;
                }
                let units = e.gate.rows().next_multiple_of(32);
                store_as_q8_0(&mut e.gate, units);
                store_as_q8_0(&mut e.up, units);
                store_as_q8_0(&mut e.down, hidden);
            }
        }
    }
    d
}

/// Three sequences of different lengths, so that no two rows of a step
/// share a position or a cache length.
fn sequences(vocab: usize, steps: usize) -> Vec<(usize, Vec<usize>)> {
    [(6usize, 5usize), (3, 7), (9, 11)]
        .iter()
        .map(|&(prompt, stride)| {
            let all = (0..prompt + steps)
                .map(|i| 3 + (i * stride + prompt) % (vocab - 3))
                .collect();
            (prompt, all)
        })
        .collect()
}

/// Decodes `sequences` side by side and holds every step to the same
/// tokens alone. `false` when the device does not serve the model.
fn batch_matches_alone(name: &str, d: &Decoder, steps: usize) -> bool {
    let seqs = sequences(d.config.vocab_size, steps);
    let mut kv: Vec<Vec<KvCache>> = seqs
        .iter()
        .map(|(prompt, all)| {
            let mut caches = d.config.new_kv_caches();
            d.forward_batch_last(&all[..*prompt], 0, &mut caches);
            caches
        })
        .collect();
    let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(); seqs.len()];
    for s in 0..steps {
        // The first sequence is alone in the last step: a batch of one.
        let n = if s + 1 == steps { 1 } else { seqs.len() };
        let tokens: Vec<usize> = seqs[..n].iter().map(|(p, all)| all[p + s]).collect();
        let positions: Vec<usize> = seqs[..n].iter().map(|(p, _)| p + s).collect();
        for (i, row) in d
            .forward_multi_seq(&tokens, &positions, &mut kv[..n])
            .into_iter()
            .enumerate()
        {
            got[i].push(row);
        }
        if !kv[..n].iter().all(|c| on_the_device(c)) {
            return false;
        }
        for (caches, &pos) in kv.iter().zip(&positions) {
            assert!(caches.iter().all(|c| c.positions() == pos + 1), "{name}");
        }
    }
    for (i, ((prompt, all), rows)) in seqs.iter().zip(&got).enumerate() {
        let mut caches = d.config.new_kv_caches();
        d.forward_batch_last(&all[..*prompt], 0, &mut caches);
        for (s, row) in rows.iter().enumerate() {
            let pos = prompt + s;
            let alone = d.forward_token(all[pos], pos, &mut caches);
            assert_close(&format!("{name}: sequence {i}, step {s}"), row, &alone, TOL);
        }
    }
    true
}

/// Sabotage: in `encode_gqa_prefill_with_kv`, read every lane's queries
/// from row 0; red. In `RopePositions::Rows`, give every row the first
/// position; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn every_fixture_the_device_serves_decodes_beside_others_as_alone() {
    if !metal() {
        return;
    }
    let mut served = Vec::new();
    for name in graph_fixture_names() {
        let Ok(d) = try_load_graph_fixture(&name) else {
            continue;
        };
        let d = stored_as_q8_0(d);
        if d.config.vocab_size > 8 && batch_matches_alone(&name, &d, 4) {
            served.push(name);
        }
    }
    eprintln!("served on the device: {} {served:?}", served.len());
    for name in ["dflash_target"] {
        assert!(served.iter().any(|s| s == name), "{name} fell to the host");
    }
}

/// Head dimensions the specialised attention kernels take, which no
/// fixture is wide enough for.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn wide_heads_decode_beside_others_as_alone() {
    if !metal() {
        return;
    }
    for head_dim in [64, 128] {
        let mut cfg = test_dense_fixture();
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.head_dim = head_dim;
        cfg.hidden_dim = 4 * head_dim;
        cfg.moe.hidden_dim = cfg.hidden_dim;
        cfg.moe.expert_ffn_dim = 512;
        let d = Decoder::new_random_small_q8_0(cfg, 2, 256);
        assert!(batch_matches_alone(&format!("width {head_dim}"), &d, 6));
    }
}

/// Routed experts, resident and streamed from the file: the streamed
/// model's are pinned for the whole stack before it launches.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn experts_serve_a_batch_of_sequences_on_the_device() {
    if !metal() {
        return;
    }
    let path = streamed_moe::write_fixture("multi-seq", 256);
    let config = streamed_moe::config(&path);
    let resident = Decoder::from_gguf(&path, config.clone()).expect("resident load");
    assert!(batch_matches_alone("resident experts", &resident, 6));
    let cache = Some(64 << 20);
    let streamed = Decoder::from_gguf_with_expert_cache(&path, config, cache).expect("streamed");
    assert!(batch_matches_alone("streamed experts", &streamed, 6));
    std::fs::remove_file(&path).ok();
}

/// Layers that attend over a sliding window between layers that do not,
/// while the cache still holds the rows behind it.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn windowed_layers_decode_beside_others_as_alone() {
    if !metal() {
        return;
    }
    let mut cfg = test_dense_fixture();
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.hidden_dim = 256;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    cfg.sliding_window = Some(4);
    cfg.swa_layers = SwaLayers::period(2, false);
    let mut d = Decoder::new_random_small_q8_0(cfg, 4, 256);
    d.kv_window = KvWindowPolicy::off();
    assert!(batch_matches_alone("windowed", &d, 8));
}

/// A speculative round in the batch: lanes of several rows, the layer
/// inputs a drafter reads, and a block taken back.
///
/// Sabotage: in `run_metal_lanes`, do not cut the run at a tap; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn lanes_of_several_rows_tap_and_roll_back_on_the_device() {
    if !metal() {
        return;
    }
    let d = stored_as_q8_0(load_graph_fixture("dflash_target"));
    let layers = [1usize, 3];
    let prompts: [Vec<usize>; 2] = [vec![3, 7, 11, 19, 23, 5], vec![5, 3, 9, 2]];
    let mut kv: Vec<Vec<KvCache>> = prompts
        .iter()
        .map(|p| {
            let mut caches = d.config.new_kv_caches();
            d.forward_batch_last(p, 0, &mut caches);
            caches
        })
        .collect();
    let step = |kv: &mut Vec<Vec<KvCache>>, blocks: [&[usize]; 2], at: [usize; 2]| -> LaneRows {
        let rows = |f: &dyn Fn(usize, usize) -> usize| -> Vec<usize> {
            (0..2)
                .flat_map(|l| (0..blocks[l].len()).map(move |i| (l, i)))
                .map(|(l, i)| f(l, i))
                .collect()
        };
        d.forward_multi_seq_lanes(
            &rows(&|l, i| blocks[l][i]),
            &rows(&|l, i| at[l] + i),
            &rows(&|l, _| l),
            &mut MultiSeqKv::Contiguous(kv),
            &layers,
        )
        .expect("the layers exist")
    };
    // The second block of lane 0 replaces the two rejected rows.
    let first = step(&mut kv, [&[4, 8, 15], &[16]], [6, 4]);
    d.truncate_kv(&mut kv[0], 7);
    let second = step(&mut kv, [&[9, 1], &[6, 2, 12]], [7, 5]);
    assert!(kv.iter().all(|c| on_the_device(c)));

    let alone = |tokens: &[usize]| {
        let mut caches = d.config.new_kv_caches();
        d.forward_batch_with_taps(tokens, 0, &mut caches, &layers)
            .expect("the layers exist")
    };
    let rejected = alone(&[&prompts[0][..], &[4, 8, 15]].concat());
    let kept = alone(&[&prompts[0][..], &[4, 9, 1]].concat());
    let other = alone(&[&prompts[1][..], &[16, 6, 2, 12]].concat());
    let want = [
        (&first, 0, &rejected, 6),
        (&first, 1, &rejected, 7),
        (&first, 2, &rejected, 8),
        (&first, 3, &other, 4),
        (&second, 0, &kept, 7),
        (&second, 1, &kept, 8),
        (&second, 2, &other, 5),
        (&second, 3, &other, 6),
        (&second, 4, &other, 7),
    ];
    for (got, r, alone, pos) in want {
        assert_close(
            &format!("row {r}: logits"),
            &got.logits[r],
            &alone.logits[pos],
            PREFILL_TOL,
        );
        assert_close(
            &format!("row {r}: layer inputs"),
            &got.features[r],
            &alone.features[pos],
            PREFILL_TOL,
        );
    }
}

/// A sequence moves between the batch and its own decode step and answers
/// the same: neither leaves rows the other cannot read.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_sequence_leaves_and_joins_the_batch_with_its_rows() {
    if !metal() {
        return;
    }
    let d = stored_as_q8_0(load_graph_fixture("dflash_target"));
    let all: Vec<usize> = (0..12).map(|i| 3 + (i * 7) % 40).collect();
    let mut kv = vec![d.config.new_kv_caches(), d.config.new_kv_caches()];
    for caches in kv.iter_mut() {
        d.forward_batch_last(&all[..6], 0, caches);
    }
    let mut got = Vec::new();
    for pos in 6..12 {
        if pos % 2 == 0 {
            got.push(
                d.forward_multi_seq(&[all[pos]; 2], &[pos; 2], &mut kv)
                    .remove(0),
            );
        } else {
            got.push(d.forward_token(all[pos], pos, &mut kv[0]));
            d.forward_token(all[pos], pos, &mut kv[1]);
        }
    }
    let mut caches = d.config.new_kv_caches();
    let alone = d.forward_batch(&all, 0, &mut caches);
    for (i, row) in got.iter().enumerate() {
        assert_close(
            &format!("position {}", 6 + i),
            row,
            &alone[6 + i],
            PREFILL_TOL,
        );
    }
}
