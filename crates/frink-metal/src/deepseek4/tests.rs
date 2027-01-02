//! Each form of a shared kernel that only the DeepSeek-V4 run takes, against
//! its scalar twin: `frink_models::models::deepseek4`'s host body, restated
//! here. Hardware tests, `#[ignore]`d: `cargo test -p frink-metal --features
//! metal -- --ignored deepseek4`.

use crate::attn::{encode_gqa_prefill, AttnMask, MoreRows, PrefillAttnKernel, RowsAt};
use crate::bind::testing::{buf, close, noise, read, run, Buf};
use crate::bind::{At, Dev};
use crate::block_pool::{encode_pool, Pool};
use crate::rope::{encode_rope_batch, EncodedPositions, MetalRope, MetalRopeLayout};
use crate::row_store::{store_rows, RowStore, Window};

fn half_buf(dev: &Dev, v: &[f32]) -> Buf {
    let v: Vec<half::f16> = v.iter().map(|&v| half::f16::from_f32(v)).collect();
    crate::attn::upload_f16(dev, &v).unwrap()
}

fn as_half(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
}

/// A block of an overlapped compressor pools what the block before gives it
/// with what its own keep, block 0 its own alone, from stores that hold the
/// newest rows only.
#[test]
#[ignore = "needs Metal"]
fn an_overlapped_block_also_pools_the_one_before() {
    let (block, dim, total) = (4usize, 5usize, 6usize);
    let w = 2 * dim;
    let rows = noise(total * block * w, 1, 2.0);
    let gates = noise(total * block * w, 2, 100.0);
    let ape = noise(block * w, 3, 2.0);
    let pooled = |b: usize| -> Vec<f32> {
        let channel = |c: usize| {
            let mut members = Vec::new();
            for m in 0..block {
                if b > 0 {
                    let at = ((b - 1) * block + m) * w + c;
                    members.push((gates[at] + ape[m * w + c], rows[at]));
                }
                let at = (b * block + m) * w + dim + c;
                members.push((gates[at] + ape[m * w + dim + c], rows[at]));
            }
            let top = members.iter().fold(f32::NEG_INFINITY, |a, m| a.max(m.0));
            let sum: f32 = members.iter().map(|m| (m.0 - top).exp()).sum();
            members.iter().map(|m| (m.0 - top).exp() / sum * m.1).sum()
        };
        (0..dim).map(channel).collect()
    };
    // The first blocks from the first row, and later ones from a row inside
    // the block before.
    for (first, base) in [(0usize, 0usize), (3, 8), (4, 9)] {
        let want: Vec<f32> = (first..total).flat_map(pooled).collect();
        let mut got = Vec::new();
        run(|enc, dev| {
            let from = [&rows[base * w..], &gates[base * w..], &ape].map(|v| buf(dev, v));
            let out = buf(dev, &vec![9.0; want.len()]);
            let pool = Pool {
                first,
                blocks: total - first,
                block,
                dim,
                overlap: true,
                base,
                half: false,
            };
            encode_pool(
                enc,
                dev,
                from.each_ref().map(|b| At::of(b)),
                At::of(&out),
                pool,
            )
            .unwrap();
            got = vec![out];
        });
        close(&read(&got[0], want.len()), &want, 2e-6, "pooled");
    }
}

/// Only a head's trailing channels turn, each band by its own divisor, and
/// the negated divisors turn them back.
#[test]
#[ignore = "needs Metal"]
fn the_trailing_channels_turn_and_turn_back() {
    let (n, heads, dim, n_rot, start) = (3usize, 2usize, 12usize, 8usize, 41usize);
    let divisors = [1.0f32, 1.5, 4.0, 16.0];
    let back = divisors.map(|d| -d);
    let x = noise(n * heads * dim, 4, 1.0);
    let mut want = x.clone();
    for (i, head) in want.chunks_exact_mut(dim).enumerate() {
        let pos = (start + i / heads) as f32;
        for (b, by) in divisors.iter().enumerate() {
            let at = dim - n_rot + 2 * b;
            let (s, c) = (pos * 100f32.powf(-(b as f32) / 4.0) / by).sin_cos();
            let (p, q) = (head[at], head[at + 1]);
            (head[at], head[at + 1]) = (p * c - q * s, p * s + q * c);
        }
    }
    let mut got = Vec::new();
    run(|enc, dev| {
        let turned = [buf(dev, &x), buf(dev, &x)];
        let turn = |b: &Buf, by: &[f32]| {
            let rope = MetalRope {
                layout: MetalRopeLayout::Norm,
                rot_dim: Some(n_rot),
                attn_factor: 1.0,
                yarn: None,
            };
            let at = RowsAt::after_f32(b, dim - n_rot);
            let (from, by) = (EncodedPositions::Run(start as u32), buf(dev, by));
            let (h, d, n) = (heads as u32, dim as u32, n as u32);
            encode_rope_batch(enc, dev, rope, at, h, d, 100.0, from, n, Some(&by)).unwrap();
        };
        turn(&turned[0], &divisors);
        turn(&turned[1], &divisors);
        turn(&turned[1], &back);
        got = turned.to_vec();
    });
    close(&read(&got[0], x.len()), &want, 2e-5, "turned");
    close(&read(&got[1], x.len()), &x, 2e-5, "turned back");
}

/// The raw rows inside the window, a sink, and the finished blocks of a
/// second store: all of them while there are no more than are kept, then
/// each token's own choice.
#[test]
#[ignore = "needs Metal"]
fn attention_reads_a_window_and_blocks_of_a_second_store() {
    let (heads, dim, n, window, ratio) = (3usize, 8usize, 7usize, 5usize, 4usize);
    let (start, first) = (18usize, 14usize);
    let raw = as_half(&noise((start + n - first) * dim, 5, 1.0));
    let blocks = as_half(&noise((start + n) / ratio * dim, 6, 1.0));
    let q = noise(n * heads * dim, 7, 1.0);
    let sinks = [0.5f32, -1.0, 2.0];
    for kept in [0usize, 5, 2] {
        // The two highest blocks but one.
        let ids: Vec<u32> = (0..n)
            .flat_map(|t| {
                let seen = (start + t + 1) / ratio;
                (0..kept.max(1)).map(move |i| (seen.saturating_sub(kept + 1) + i) as u32)
            })
            .collect();
        let mut want = Vec::new();
        for (i, q) in q.chunks_exact(dim).enumerate() {
            let (t, h) = (i / heads, i % heads);
            let (pos, seen) = (start + t, (start + t + 1) / ratio);
            let mut keys: Vec<&[f32]> = ((pos + 1 - window).max(first)..=pos)
                .map(|p| &raw[(p - first) * dim..][..dim])
                .collect();
            let chosen: Vec<usize> = match kept > 0 && seen > kept {
                true => ids[t * kept..][..kept]
                    .iter()
                    .map(|&b| b as usize)
                    .collect(),
                false => (0..seen).collect(),
            };
            keys.extend(chosen.iter().map(|b| &blocks[b * dim..][..dim]));
            let score = |k: &[f32]| -> f32 {
                k.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() / (dim as f32).sqrt()
            };
            let w: Vec<f32> = keys.iter().map(|k| score(k).exp()).collect();
            let sum = w.iter().sum::<f32>() + sinks[h].exp();
            want.extend((0..dim).map(|d| {
                let rows = w.iter().zip(&keys);
                rows.map(|(w, k)| w / sum * k[d]).sum::<f32>()
            }));
        }
        let mut got = Vec::new();
        run(|enc, dev| {
            let (qb, sb) = (buf(dev, &q), buf(dev, &sinks));
            let (rb, bb) = (half_buf(dev, &raw), half_buf(dev, &blocks));
            let idb = crate::host_copy::upload(dev, &ids).unwrap();
            let out = buf(dev, &vec![9.0; q.len()]);
            let mask = AttnMask {
                sinks: Some(&sb),
                window: window as u32,
                more: Some(MoreRows {
                    rows: &bb,
                    kept: (kept > 0).then_some((&*idb, kept as u32)),
                    ratio: ratio as u32,
                    start: start as u32,
                }),
                ..Default::default()
            };
            let (nh, d) = (heads as u32, dim as u32);
            let (n, held) = (n as u32, (start - first) as u32);
            let auto = PrefillAttnKernel::Auto;
            encode_gqa_prefill(
                enc,
                dev,
                &qb,
                &rb,
                &rb,
                &out,
                nh,
                1,
                d,
                n,
                held,
                None::<f32>.into(),
                mask,
                auto,
                crate::kv_wire::MetalKvDtype::F16,
            )
            .unwrap();
            got = vec![out];
        });
        let what = format!("{kept} kept");
        close(&read(&got[0], want.len()), &want, 2e-5, &what);
    }
}

/// A window keeps the rows the next batch reads, in both widths, while it
/// slides and when a wide batch makes it grow.
#[test]
#[ignore = "needs Metal"]
fn a_window_keeps_the_newest_rows() {
    let (width, keep) = (3usize, 5usize);
    let device = &crate::gpu::shared_metal().unwrap().device;
    for halves in [true, false] {
        let rows = match halves {
            true => RowStore::half(device, width, 8),
            false => RowStore::f32(device, width, 8),
        };
        let mut w = Window::new(rows.unwrap(), keep);
        let (mut start, mut slid) = (0usize, 0);
        for n in [3usize, 1, 1, 4, 2, 1, 40, 1, 7, 20, 30, 1] {
            let was = w.first;
            w.reserve(device, start, n).unwrap();
            slid += usize::from(w.first > was);
            let new: Vec<f32> = (start * width..(start + n) * width)
                .map(|v| v as f32)
                .collect();
            run(|enc, dev| {
                store_rows(enc, dev, &buf(dev, &new), &w.rows, start - w.first, n).unwrap();
            });
            start += n;
            let from = start.saturating_sub(keep + n);
            assert!(w.first <= from, "row {from} is gone");
            let (at, len) = ((from - w.first) * width, (start - from) * width);
            let got: Vec<f32> = match halves {
                true => crate::host_copy::read_at::<half::f16>(&w.rows.buf, at * 2, len)
                    .into_iter()
                    .map(half::f16::to_f32)
                    .collect(),
                false => crate::host_copy::read_at(&w.rows.buf, at * 4, len),
            };
            let want: Vec<f32> = (from * width..start * width).map(|v| v as f32).collect();
            assert_eq!(got, want, "half {halves}, {n} rows to {start}");
        }
        assert!(slid > 1, "it slid {slid} times");
        assert!(w.first > 0 && w.rows.bytes() < start * width * 8);
    }
}
