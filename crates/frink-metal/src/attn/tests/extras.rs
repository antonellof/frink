//! The steps around attention, in the concurrent pass the stacks encode into.

use super::*;
use crate::gpu::compute_encoder_concurrent;

/// Q, K and V with a bias and a norm each come out as the norm of the biased
/// rows, every time. The batch is large, so that a norm with no barrier before
/// it starts while the bias is still being added.
///
/// Sabotage: in `encode_attn_extras_batch`, leave out the barrier; red.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_norm_reads_the_biased_rows_in_a_concurrent_pass() {
    const HEADS: usize = 16;
    const HEAD_DIM: usize = 64;
    const ROWS: usize = 512;
    const EPS: f32 = 1e-5;
    let width = HEADS * HEAD_DIM;
    let wave =
        |n: usize, step: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * step).sin()).collect() };
    let x = wave(ROWS * width, 0.37);
    let bias: Arc<[f32]> = wave(width, 1.3).iter().map(|b| b * 4.0).collect();
    let norm: Arc<[f32]> = wave(HEAD_DIM, 0.7).iter().map(|w| w + 2.0).collect();
    let want: Vec<f32> = x
        .chunks(width)
        .flat_map(|row| {
            let biased: Vec<f32> = row.iter().zip(bias.iter()).map(|(x, b)| x + b).collect();
            let head = |h: &[f32]| {
                let mean = h.iter().map(|x| x * x).sum::<f32>() / HEAD_DIM as f32;
                let scale = 1.0 / (mean + EPS).sqrt();
                h.iter()
                    .zip(norm.iter())
                    .map(|(x, w)| x * scale * w)
                    .collect::<Vec<_>>()
            };
            biased.chunks(HEAD_DIM).flat_map(head).collect::<Vec<_>>()
        })
        .collect();
    let extras = AttnExtras {
        q_bias: Some(&bias),
        k_bias: Some(&bias),
        v_bias: Some(&bias),
        q_norm: Some(&norm),
        k_norm: Some(&norm),
        v_norm: Some(&norm),
        ..Default::default()
    };
    let shared = shared_metal().unwrap();
    let device = &shared.device;
    let resident = resident_attn_extras(device, &extras).unwrap();
    for run in 0..20 {
        let bufs = [(); 3].map(|()| upload_f32(device, &x).unwrap());
        let cmd_buf = shared.queue.commandBuffer().unwrap();
        let encoder = compute_encoder_concurrent(&cmd_buf).unwrap();
        encode_attn_extras_batch(
            &encoder, device, &extras, &bufs[0], &bufs[1], &bufs[2], width, width, width, HEADS,
            HEADS, HEAD_DIM, ROWS, EPS, &resident,
        )
        .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        crate::dispatch::wait_counted(&cmd_buf);
        for (name, buf) in ["q", "k", "v"].iter().zip(&bufs) {
            let got = crate::host_copy::read::<f32>(buf, ROWS * width);
            let far = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            // The unbiased norm is of the order of 1 away.
            assert!(far < 1e-4, "{name}, run {run}: {far:.1e}");
        }
    }
}
