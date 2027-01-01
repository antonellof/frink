//! What the device's router makes of scores that are not numbers (#1205).
//! The ids of a token differ from each other, as an argsort's do.

use super::*;
use crate::attn::{alloc_u32_buffer, upload_f32};
use crate::moe_ids::IdsBinding;
use frink_quant::tie_order::TieOrder;

const N: usize = 40;
const K: usize = 4;

/// `k` experts a token of `rows` and what they weigh, through the softmax
/// kernel or the scored one.
fn routed(
    rows: &[Vec<f32>],
    k: usize,
    scored: Option<ScoreFunc>,
) -> Result<(Vec<u32>, Vec<f32>), MetalError> {
    let shared = shared_metal().expect("metal");
    let device = &shared.device;
    let (n, t) = (rows[0].len(), rows.len());
    let logits = upload_f32(device, &rows.concat())?;
    let ids = alloc_u32_buffer(device, t * k)?;
    let weights = upload_f32(device, &vec![0.0; t * k])?;
    let cmd = shared.queue.commandBuffer().unwrap();
    let enc = cmd.computeCommandEncoder().unwrap();
    let binding = IdsBinding {
        buf: &ids,
        offset: 0,
    };
    let encoded = match scored {
        None => encode_moe_topk_softmax_batch(
            &enc, device, &logits, binding, &weights, n as u32, k as u32, false, t as u32, None,
        ),
        Some(func) => {
            let routes = Routes {
                ids: binding,
                weights: crate::bind::At::of(&weights),
            };
            let sum = ScoreSum::Off;
            encode_moe_topk_score_batch(
                &enc,
                device,
                &logits,
                routes,
                n,
                k,
                t,
                None,
                sum,
                1.0,
                func,
                false,
                TieOrder::LowestIndex,
            )
        }
    };
    enc.endEncoding();
    encoded?;
    cmd.commit();
    crate::dispatch::wait_counted(&cmd);
    Ok((
        crate::host_copy::read::<u32>(&ids, t * k).to_vec(),
        crate::host_copy::read::<f32>(&weights, t * k).to_vec(),
    ))
}

/// Sabotage: the `moe_take_best` of before #1205, which compared floats and
/// wrote `-MAXFLOAT` over what it took; red. So is a `taken` never written.
/// A NaN of all ones as the mark of what is taken is not: a sigmoid and a
/// softmax gave another NaN for it on an M5.
#[test]
#[ignore = "requires Metal GPU"]
fn every_token_gets_different_experts_whatever_its_scores() {
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let ones = f32::from_bits(u32::MAX);
    let plain = |t: usize| -> Vec<f32> {
        (0..N)
            .map(|e| ((e * 7 + t * 5) % N) as f32 * 0.05)
            .collect()
    };
    let with = |at: usize, v: f32| {
        let mut row = plain(1);
        row[at] = v;
        row
    };
    // One number fewer than there are experts to take.
    let few = |bad: f32| -> Vec<f32> {
        let good = |e: usize| e % 11 == 3 && e / 11 < K - 1;
        (0..N).map(|e| if good(e) { 0.5 } else { bad }).collect()
    };
    let rows = [
        plain(0),
        vec![nan; N],
        vec![ones; N],
        few(nan),
        few(ones),
        with(33, nan),
        with(33, -nan),
        with(33, ones),
        with(5, inf),
        vec![-inf; N],
        few(-inf),
        plain(2),
    ];
    for scored in [None, Some(ScoreFunc::Sigmoid)] {
        let (ids, weights) = routed(&rows, K, scored).unwrap();
        for (t, row) in rows.iter().enumerate() {
            let (ids, weights) = (&ids[t * K..][..K], &weights[t * K..][..K]);
            let what = format!("{scored:?}, token {t}: {ids:?} {weights:?}");
            let different: std::collections::HashSet<_> = ids.iter().collect();
            assert_eq!(different.len(), K, "{what}");
            assert!(ids.iter().all(|&e| (e as usize) < N), "{what}");
            if row.iter().all(|v| v.is_finite()) {
                let mut want: Vec<u32> = (0..N as u32).collect();
                want.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
                assert_eq!(ids, &want[..K], "{what}");
                assert!(weights.iter().all(|w| w.is_finite()), "{what}");
            }
            // The fault has to reach the logits, where it is reported.
            if row.iter().any(|v| v.is_nan()) {
                assert!(weights.iter().any(|w| w.is_nan()), "{what}");
            }
        }
    }
}

/// The kernel takes every expert there is, and is not asked for more.
///
/// Sabotage: drop `topk_fits` from either encoder; red.
#[test]
#[ignore = "requires Metal GPU"]
fn a_router_takes_no_more_experts_than_there_are() {
    for scored in [None, Some(ScoreFunc::Sigmoid)] {
        let (mut ids, _) = routed(&[vec![f32::NAN; K]], K, scored).unwrap();
        ids.sort_unstable();
        assert_eq!(ids, (0..K as u32).collect::<Vec<_>>());
        // Threadgroup memory comes in 16 bytes: a count no multiple of 4.
        let odd: Vec<f32> = (0..37).map(|e| e as f32 * 0.1).collect();
        let (ids, _) = routed(&[odd.clone(), odd], K, scored).unwrap();
        assert_eq!(ids, [36, 35, 34, 33, 36, 35, 34, 33]);
        // All 32 bits of every lane.
        let widest: Vec<f32> = (0..1024).map(|e| e as f32 * 1e-3).collect();
        let (ids, _) = routed(&[widest], K, scored).unwrap();
        assert_eq!(ids, [1023, 1022, 1021, 1020]);
        for (n, k) in [(K - 1, K), (1025, K)] {
            let refused = routed(&[vec![0.0; n]], k, scored);
            assert!(matches!(refused, Err(MetalError::Unsupported(_))), "{n}");
        }
    }
}
