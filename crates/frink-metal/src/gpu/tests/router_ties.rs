//! Equal scores in the routers' kernels, against the host's rule
//! (`frink_quant::tie_order`, itself held to ggml-metal's argsort).

use super::*;
use crate::attn::{alloc_u32_buffer, upload_f32};
use crate::bind::At;
use crate::moe_ids::IdsBinding;
use frink_quant::tie_order::TieOrder;

#[derive(Clone, Copy, Debug)]
enum Kernel {
    Scored,
    GptOss,
    Inkling,
}

/// Each token's `k` experts of `logits`, `[tokens][n]`, and their weights.
fn routed(
    kernel: Kernel,
    logits: &[f32],
    n: usize,
    k: usize,
    ties: TieOrder,
) -> (Vec<u32>, Vec<f32>) {
    let shared = shared_metal().expect("metal");
    let device = &shared.device;
    let t = logits.len() / n;
    let rows = upload_f32(device, logits).unwrap();
    let none = upload_f32(device, &vec![0.0; n]).unwrap();
    let ids = alloc_u32_buffer(device, t * k).unwrap();
    let weights = upload_f32(device, &vec![0.0; t * k]).unwrap();
    let cmd = shared.queue.commandBuffer().unwrap();
    let enc = cmd.computeCommandEncoder().unwrap();
    let binding = IdsBinding {
        buf: &ids,
        offset: 0,
    };
    match kernel {
        Kernel::Scored => {
            let routes = Routes {
                ids: binding,
                weights: At::of(&weights),
            };
            let (sum, func) = (ScoreSum::Off, ScoreFunc::Sigmoid);
            encode_moe_topk_score_batch(
                &enc, device, &rows, routes, n, k, t, None, sum, 1.0, func, false, ties,
            )
        }
        Kernel::GptOss => encode_moe_topk_softmax_batch(
            &enc,
            device,
            &rows,
            binding,
            &weights,
            n as u32,
            k as u32,
            true,
            t as u32,
            Some((&none, ties)),
        ),
        Kernel::Inkling => crate::inkling::kernels::encode_route(
            &enc,
            device,
            At::of(&rows),
            None,
            At::of(&ids),
            At::of(&weights),
            n,
            k,
            0.0,
            ties,
            t,
        ),
    }
    .unwrap();
    enc.endEncoding();
    cmd.commit();
    crate::dispatch::wait_counted(&cmd);
    (
        crate::host_copy::read::<u32>(&ids, t * k).to_vec(),
        crate::host_copy::read::<f32>(&weights, t * k).to_vec(),
    )
}

/// `t` rows of `n` logits of `kinds` values, which the sigmoid keeps apart.
fn tied(n: usize, t: usize, kinds: u32) -> Vec<f32> {
    let mut x = (n as u32).wrapping_mul(2_654_435_761).wrapping_add(kinds);
    (0..n * t)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % kinds) as f32 - 1.0
        })
        .collect()
}

/// Every router over widths up to the widest, by a whole block and by
/// smaller ones, as a GPU with a smaller threadgroup would sort them.
///
/// Sabotage, in `moe_sorted_top`: swap on equal keys; take the last block
/// of equal heads; test `run` against the index and not its place in the
/// block; each red.
#[test]
#[ignore = "requires Metal GPU"]
fn the_kernels_take_equal_scores_as_the_host_does() {
    let mut differ = 0;
    for kernel in [Kernel::Scored, Kernel::GptOss, Kernel::Inkling] {
        for n in [2, 5, 6, 8, 9, 16, 33, 60, 82, 128, 300, 896, 1024] {
            for threads in [1, 4, 32, 1024] {
                let (ties, k, t) = (TieOrder::MetalSort { threads }, n.min(8), 3);
                let logits = tied(n, t, 3);
                let (ids, weights) = routed(kernel, &logits, n, k, ties);
                for (row, got) in logits.chunks(n).zip(ids.chunks(k)) {
                    let got: Vec<usize> = got.iter().map(|&e| e as usize).collect();
                    let what = format!("{kernel:?}, {n} experts by {threads}");
                    assert_eq!(got, ties.top_k(row, k), "{what}");
                    differ += usize::from(got != TieOrder::LowestIndex.top_k(row, k));
                }
                assert!(weights.iter().all(|w| *w > 0.0 && *w <= 1.0));
            }
        }
        // The other order still is what it was.
        let logits = tied(60, 2, 3);
        let (ids, _) = routed(kernel, &logits, 60, 8, TieOrder::LowestIndex);
        for (row, got) in logits.chunks(60).zip(ids.chunks(8)) {
            let want = TieOrder::LowestIndex.top_k(row, 8);
            assert!(got.iter().map(|&e| e as usize).eq(want), "{kernel:?}");
        }
    }
    assert!(differ > 100, "{differ}");
}

/// gpt-oss ranks its logits. Two that differ in the last bit have one
/// softmax where a third expert has nearly all of it.
///
/// Sabotage: rank `probs` after the softmax; red.
#[test]
#[ignore = "requires Metal GPU"]
fn gpt_oss_ranks_logits_and_not_their_softmax() {
    let low = 1.0f32;
    let logits = [20.0, low, low.next_up(), 0.0];
    for ties in [TieOrder::LowestIndex, TieOrder::MetalSort { threads: 1024 }] {
        let (ids, _) = routed(Kernel::GptOss, &logits, 4, 2, ties);
        assert_eq!(ids, [0, 2], "{ties:?}");
    }
}
