//! Each GLM-5.3-Flash kernel, and each form of a shared kernel only this
//! run takes, against its scalar twin: the engine's host body
//! (`frink_models::models::glm5_next`), restated here. Hardware tests,
//! `#[ignore]`d: `cargo test -p frink-metal --features metal -- --ignored
//! glm5_next`.

use std::sync::Arc;

use super::kernels;
use super::HeadsMetal;
use crate::bind::testing::{buf, close, noise, read, run, Buf};
use crate::bind::{At, Dev};
use crate::block_index::{encode_select_weighted, Blocks, HeadWeights};
use crate::block_pool::{encode_pool, Pool};
use crate::streams::{encode_gates, encode_reduce, encode_write, GateParams, MIX, STREAMS};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn half_buf(dev: &Dev, v: &[f32]) -> Buf {
    let v: Vec<half::f16> = v.iter().map(|&v| half::f16::from_f32(v)).collect();
    crate::attn::upload_f16(dev, &v).unwrap()
}

fn as_half(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
}

/// `gates` of `frink_models::models::deepseek4::hc`.
fn gates(mix: &[f32], base: &[f32], p: GateParams) -> Vec<f32> {
    let at = |i: usize, s: usize| mix[i] * p.scale[s] + base[i];
    let mut out: Vec<f32> = (0..4).map(|i| sigmoid(at(i, 0)) + p.eps).collect();
    out.extend((4..8).map(|i| sigmoid(at(i, 1)) * 2.0));
    let mut comb: Vec<f32> = (8..MIX).map(|i| at(i, 2)).collect();
    for row in comb.as_chunks_mut::<STREAMS>().0 {
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        row.iter_mut().for_each(|c| *c = (*c - top).exp());
        let sum: f32 = row.iter().sum();
        row.iter_mut().for_each(|c| *c = *c / sum + p.eps);
    }
    for it in 0..p.iters {
        if it > 0 {
            for row in comb.as_chunks_mut::<STREAMS>().0 {
                let inv = 1.0 / (p.eps + row.iter().sum::<f32>());
                row.iter_mut().for_each(|c| *c *= inv);
            }
        }
        for dst in 0..STREAMS {
            let sum: f32 = (0..STREAMS).map(|src| comb[dst + STREAMS * src]).sum();
            (0..STREAMS).for_each(|src| comb[dst + STREAMS * src] *= 1.0 / (p.eps + sum));
        }
    }
    out.extend(comb);
    out
}

/// One iteration, which normalises columns alone, and several.
#[test]
#[ignore = "needs Metal"]
fn the_gates_and_the_mix_are_the_hosts() {
    let n = 5;
    let (mixes, base) = (noise(n * MIX, 1, 4.0), noise(MIX, 2, 2.0));
    for iters in [1, 4] {
        let p = GateParams {
            iters,
            eps: 1e-3,
            scale: [0.5, 1.5, 2.0],
        };
        let want: Vec<f32> = mixes
            .as_chunks::<MIX>()
            .0
            .iter()
            .flat_map(|m| gates(m, &base, p))
            .collect();
        let mut got = Vec::new();
        run(|enc, dev| {
            let (m, b) = (buf(dev, &mixes), buf(dev, &base));
            let out = buf(dev, &vec![9.0; n * MIX]);
            encode_gates(enc, dev, At::of(&m), At::of(&b), At::of(&out), n, MIX, p).unwrap();
            got = vec![out];
        });
        close(&read(&got[0], n * MIX), &want, 2e-6, "gates");
    }
}

/// The reduction by each token's gates, the write, and the mean that takes
/// one row of gates for every token.
#[test]
#[ignore = "needs Metal"]
fn streams_are_reduced_mixed_and_averaged() {
    let (n, d) = (3, 20);
    let x = noise(n * STREAMS * d, 3, 2.0);
    let g = noise(n * MIX, 4, 1.0);
    let out = noise(n * d, 5, 2.0);
    let at = |t: usize, s: usize, e: usize| x[(t * STREAMS + s) * d + e];
    let (mut reduced, mut mean) = (Vec::new(), Vec::new());
    let mut written = vec![0f32; x.len()];
    for t in 0..n {
        for e in 0..d {
            reduced.push((0..4).map(|s| at(t, s, e) * g[t * MIX + s]).sum::<f32>());
            mean.push((0..4).map(|s| at(t, s, e)).sum::<f32>() / 4.0);
            for dst in 0..4 {
                let mixed = |src: usize| at(t, src, e) * g[t * MIX + 8 + dst + 4 * src];
                written[(t * STREAMS + dst) * d + e] =
                    out[t * d + e] * g[t * MIX + 4 + dst] + (0..4).map(mixed).sum::<f32>();
            }
        }
    }
    let mut got = Vec::new();
    run(|enc, dev| {
        let (xb, gb, o) = (buf(dev, &x), buf(dev, &g), buf(dev, &out));
        let quarters = buf(dev, &[0.25; 4]);
        let (r, m) = (buf(dev, &vec![9.0; n * d]), buf(dev, &vec![9.0; n * d]));
        let [xa, ga, oa, qa, ra, ma] = [&xb, &gb, &o, &quarters, &r, &m].map(|b| At::of(b));
        encode_reduce(enc, dev, xa, ga, ra, n, d, MIX).unwrap();
        encode_reduce(enc, dev, xa, qa, ma, n, d, 0).unwrap();
        encode_write(enc, dev, xa, oa, ga, n, d).unwrap();
        got = vec![r, m, xb];
    });
    close(&read(&got[0], n * d), &reduced, 2e-6, "reduced");
    close(&read(&got[1], n * d), &mean, 2e-6, "mean");
    close(&read(&got[2], x.len()), &written, 2e-6, "written");
}

/// Bounded, and free with a gate past the softplus's linear end.
#[test]
#[ignore = "needs Metal"]
fn a_channels_log_decay_is_bounded_or_free() {
    let (n, heads, dim) = (3, 4, 8);
    let width = heads * dim;
    let mut g = noise(n * width, 6, 5.0);
    g[3] = 60.0;
    let (bias, a) = (noise(width, 7, 1.0), noise(heads, 8, 2.0));
    for bound in [Some(-3.0f32), None] {
        let want: Vec<f32> = g
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let (v, a) = (g + bias[i % width], a[i % width / dim]);
                match bound {
                    Some(b) => sigmoid(-(v * a)) * b,
                    None if v > 20.0 => v * a,
                    None => (1.0 + v.exp()).ln() * a,
                }
            })
            .collect();
        let mut got = Vec::new();
        run(|enc, dev| {
            let (gb, b, ab) = (buf(dev, &g), buf(dev, &bias), buf(dev, &a));
            let (ga, b, ab) = (At::of(&gb), At::of(&b), At::of(&ab));
            kernels::encode_decay(enc, dev, ga, b, ab, n, (heads, dim), bound).unwrap();
            got = vec![gb];
        });
        close(&read(&got[0], want.len()), &want, 2e-6, "log decay");
    }
}

/// `gdn_chunk`'s recurrence with a decay a key channel, for a row of one
/// lane, of several and of several vectors, from a state that is not zero.
#[test]
#[ignore = "needs Metal"]
fn the_delta_rule_forgets_channel_by_channel() {
    use crate::gdn::{DeltaShape, HeadMapKind};
    use crate::gdn_chunk::{encode_delta_chunk, ChunkInputs, Decay};
    let (n, heads) = (6, 3);
    for dim in [4usize, 32, 64] {
        let width = heads * dim;
        let small = 1.0 / (dim as f32).sqrt();
        let [q, k, v] = [9, 10, 11].map(|s| noise(n * width, s, small));
        let decay: Vec<f32> = noise(n * width, 12, 1.0).iter().map(|d| d - 1.0).collect();
        let beta: Vec<f32> = noise(n * heads, 13, 2.0).into_iter().map(sigmoid).collect();
        let start = noise(heads * dim * dim, 14, 1.0);
        let mut state = start.clone();
        let mut want = vec![0f32; n * width];
        for t in 0..n {
            for h in 0..heads {
                let at = t * width + h * dim;
                for j in 0..dim {
                    let row = &mut state[(h * dim + j) * dim..][..dim];
                    for (s, g) in row.iter_mut().zip(&decay[at..]) {
                        *s *= g.exp();
                    }
                    let dot = |row: &[f32], x: &[f32]| -> f32 {
                        row.iter().zip(x).map(|(a, b)| a * b).sum()
                    };
                    let d = beta[t * heads + h] * (v[at + j] - dot(row, &k[at..]));
                    for (s, k) in row.iter_mut().zip(&k[at..]) {
                        *s += d * k;
                    }
                    want[at + j] = dot(row, &q[at..]) * small;
                }
            }
        }
        let mut got = Vec::new();
        run(|enc, dev| {
            let [q, k, v, g, b, s] = [&q, &k, &v, &decay, &beta, &start].map(|x| buf(dev, x));
            let out = buf(dev, &vec![9.0; n * width]);
            let shape = DeltaShape {
                n_k_heads: heads,
                n_v_heads: heads,
                head_dim: dim,
                map: HeadMapKind::Tiled,
            };
            let inputs = ChunkInputs {
                q: (&q, 0),
                k: (&k, 0),
                v: (&v, 0),
                row_stride: 0,
                decay: Decay::PerChannel,
            };
            encode_delta_chunk(enc, dev, shape, n, &s, inputs, &g, &b, &out).unwrap();
            got = vec![out, s];
        });
        close(&read(&got[0], want.len()), &want, 5e-6, "read");
        close(&read(&got[1], state.len()), &state, 5e-6, "state");
    }
}

/// Each block from the second on is pooled over its own members, channel
/// by channel, with the place's bias, however large the gates.
#[test]
#[ignore = "needs Metal"]
fn a_blocks_key_is_its_members_weighed_by_a_softmax() {
    let (blocks, first, block, dim) = (3, 2, 4, 9);
    let rows = (first + blocks) * block;
    let keys = as_half(&noise(rows * dim, 15, 2.0));
    let gates = as_half(&noise(rows * dim, 16, 200.0));
    let ape = noise(block * dim, 17, 2.0);
    let mut want = Vec::new();
    for b in first..first + blocks {
        for c in 0..dim {
            let at = |m: usize| (b * block + m) * dim + c;
            let g: Vec<f32> = (0..block)
                .map(|m| gates[at(m)] + ape[m * dim + c])
                .collect();
            let top = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let w: Vec<f32> = g.iter().map(|g| (g - top).exp()).collect();
            let sum: f32 = w.iter().sum();
            want.push((0..block).map(|m| w[m] / sum * keys[at(m)]).sum::<f32>());
        }
    }
    let mut got = Vec::new();
    run(|enc, dev| {
        let (k, g, a) = (half_buf(dev, &keys), half_buf(dev, &gates), buf(dev, &ape));
        let out = buf(dev, &vec![9.0; want.len()]);
        let from = [&k, &g, &a].map(|b| At::of(b));
        let pool = Pool {
            first,
            blocks,
            block,
            dim,
            overlap: false,
            base: 0,
            half: true,
        };
        encode_pool(enc, dev, from, At::of(&out), pool).unwrap();
        got = vec![out];
    });
    close(&read(&got[0], want.len()), &want, 2e-6, "block keys");
}

/// Blocks ranked by heads that count for and against: scores of both
/// signs, zeros of both, ties to the lower block, and more blocks than the
/// kernel has threads.
#[test]
#[ignore = "needs Metal"]
fn a_head_may_count_against_a_block() {
    let ix = Blocks {
        block: 4,
        kept: 5,
        heads: 3,
        dim: 8,
    };
    let whole = |v: Vec<f32>| v.into_iter().map(f32::round).collect::<Vec<_>>();
    for (start, n) in [(30usize, 6usize), (1400, 11)] {
        let total = (start + n) / ix.block;
        let keys = whole(noise(total * ix.dim, 18, 2.0));
        let q = whole(noise(n * ix.heads * ix.dim, 19, 2.0));
        let mut w = whole(noise(n * ix.heads, 20, 3.0));
        // Every head against: the best are those that match least.
        w[..ix.heads].fill(-1.0);
        let stride = total.next_power_of_two();
        let mut got = Vec::new();
        run(|enc, dev| {
            let (qb, wb, kb) = (buf(dev, &q), buf(dev, &w), half_buf(dev, &keys));
            let scores = buf(dev, &vec![f32::NAN; n * stride]);
            let ids = buf(dev, &vec![0.0; n * ix.kept]);
            let [q, k, s, i] = [&qb, &kb, &scores, &ids].map(|b| At::of(b));
            let w = HeadWeights::PerToken(At::of(&wb));
            encode_select_weighted(enc, dev, q, k, s, i, stride, n, start, ix, w).unwrap();
            got = vec![ids];
        });
        let got: Vec<u32> = crate::host_copy::read(&got[0], n * ix.kept);
        let mut negative = 0;
        for (t, got) in got.chunks_exact(ix.kept).enumerate() {
            let score = |b: usize| -> f32 {
                (0..ix.heads)
                    .map(|h| {
                        let q = &q[(t * ix.heads + h) * ix.dim..][..ix.dim];
                        let dot: f32 = q.iter().zip(&keys[b * ix.dim..]).map(|(a, b)| a * b).sum();
                        dot.max(0.0) * w[t * ix.heads + h]
                    })
                    .sum()
            };
            let finished = (start + t + 1) / ix.block;
            let mut ids: Vec<usize> = (0..finished).collect();
            let order = |a: f32, b: f32| b.partial_cmp(&a).unwrap();
            ids.sort_by(|&a, &b| order(score(a), score(b)).then(a.cmp(&b)));
            ids.truncate(ix.kept);
            negative += ids.iter().filter(|&&b| score(b) < 0.0).count();
            ids.sort_unstable();
            let want: Vec<u32> = ids.into_iter().map(|b| b as u32).collect();
            assert_eq!(got, want, "token {t} of {n} from {start}");
        }
        assert!(negative > 0 || start > 30, "no kept block scores below 0");
    }
}

/// Every token through every head's own matrix, by the product a slot and
/// by the GEMM, in f32 weights and in Q8_0 with a scale a head.
#[test]
#[ignore = "needs Metal"]
fn each_head_has_a_matrix_of_its_own() {
    use crate::by_head::{encode_by_head, HeadSlots};
    let (heads, rows, cols) = (4usize, 24usize, 32usize);
    let w = noise(heads * rows * cols, 21, 1.0);
    let scales = [1.0, 0.5, -2.0, 3.0];
    let mut q8 = Vec::new();
    frink_quant::encode_row_q8_0(&w, &mut q8).unwrap();
    for (kind, bytes, scales) in [
        ("F32", crate::host_copy::bytes_of(&w), None),
        ("Q8_0", &q8[..], Some(&scales[..])),
    ] {
        let plane = HeadsMetal {
            weights: bytes,
            kind,
            heads,
            rows,
            scales,
        };
        assert!(plane.fits(heads, rows, cols), "{kind}");
        assert!(!plane.fits(heads, rows, cols - 1) && !plane.fits(heads - 1, rows, cols));
        let dense = match kind {
            "F32" => w.clone(),
            _ => q8
                .as_chunks::<{ frink_quant::Q8_0_BLOCK_BYTES }>()
                .0
                .iter()
                .flat_map(|b| {
                    let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                    b[2..].iter().map(move |&q| f32::from(q as i8) * d)
                })
                .collect(),
        };
        // The GEMM stages both sides as half.
        for (n, tol) in [(3usize, 5e-6), (40, 2e-2)] {
            let x = noise(n * heads * cols, 22, 1.0);
            let mut want = Vec::new();
            for (slot, x) in x.chunks_exact(cols).enumerate() {
                let h = slot % heads;
                let by = scales.map_or(1.0, |s| s[h]);
                for r in 0..rows {
                    let row = &dense[(h * rows + r) * cols..][..cols];
                    want.push(by * row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>());
                }
            }
            let gemm = crate::few_row::plane_takes_gemm(kind, cols, n);
            assert_eq!(gemm, n == 40, "{kind}");
            let mut got = Vec::new();
            run(|enc, dev| {
                let bound = crate::gpu::resident_weight_buffer(dev, bytes).unwrap();
                let (xb, out) = (buf(dev, &x), buf(dev, &vec![9.0; want.len()]));
                let words = |len: usize| buf(dev, &vec![0.0; len]);
                let tiles = crate::gpu::mm_id_tpe_words(n * heads, heads);
                let (i, t, l) = (words(n * heads), words(tiles), words(n * heads));
                let slots = HeadSlots {
                    ids: &i,
                    tiles: &t,
                    lists: &l,
                };
                slots.write(n, heads);
                encode_by_head(enc, dev, &plane, &bound, [&xb, &out], slots, n).unwrap();
                got = vec![out, i, t, l];
            });
            let what = format!("{kind}, {n} tokens");
            close(&read(&got[0], want.len()), &want, tol, &what);
        }
    }
}

/// `min` on the gate and both ends on the other half, in f32 and stored as
/// half.
#[test]
#[ignore = "needs Metal"]
fn a_clamped_swiglu_clamps_before_the_silu() {
    let (gate, up) = (noise(200, 23, 8.0), noise(200, 24, 8.0));
    let limit = 3.0f32;
    let want: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| {
            let g = g.min(limit);
            g * sigmoid(g) * u.clamp(-limit, limit)
        })
        .collect();
    let mut got = Vec::new();
    run(|enc, dev| {
        let (g, u) = (buf(dev, &gate), buf(dev, &up));
        let (full, half) = (buf(dev, &[9.0; 200]), buf(dev, &[9.0; 200]));
        for (out, as_half) in [(&full, false), (&half, true)] {
            crate::elem::encode_swiglu(enc, dev, &g, &u, out, 200, Some(limit), as_half).unwrap();
        }
        got = vec![full, half];
    });
    close(&read(&got[0], 200), &want, 2e-6, "f32");
    let half: Vec<half::f16> = crate::host_copy::read(&got[1], 200);
    let half: Vec<f32> = half.into_iter().map(half::f16::to_f32).collect();
    close(&half, &want, 1e-3, "half");
}

/// A sigmoid of the router, and DeepSeek-V4's root of a softplus: the bias
/// moves the choice and not the weight, a tie keeps the lower expert, and
/// the sum they are divided by has a floor. Experts the host names are
/// weighed and no other is.
#[test]
#[ignore = "needs Metal"]
fn experts_are_scored_each_and_chosen_with_a_bias() {
    let (n, k, tokens) = (40usize, 3usize, 4usize);
    let mut logits = noise(n * tokens, 25, 4.0);
    // Equal scores, and gates so small that the floor holds.
    logits[n..2 * n].fill(0.5);
    logits[2 * n..3 * n].fill(-14.0);
    // Past the softplus's linear end, and where `1 + e^x` is 1.
    (logits[3 * n], logits[3 * n + 1]) = (30.0, -30.0);
    let bias: Arc<[f32]> = noise(n, 26, 1.5).iter().map(|b| b - 1.5).collect();
    use crate::gpu::ScoreFunc::{self, Sigmoid, Softmax, SqrtSoftplus};
    let score = |f: ScoreFunc, x: f32, row: &[f32]| match f {
        Softmax => 1.0 / row.iter().map(|&l| (l - x).exp()).sum::<f32>(),
        Sigmoid => sigmoid(x),
        SqrtSoftplus if x > 20.0 => x.sqrt(),
        SqrtSoftplus => x.exp().ln_1p().sqrt(),
    };
    let mut named: Vec<i32> = (0..tokens * k).map(|i| (i * 13 % n) as i32).collect();
    named[3 * k] = 1;
    let floor = Some(6.103_515_6e-5f32);
    for (func, bias, floor, scale, given) in [
        (Sigmoid, Some(&bias), floor, 2.5f32, None),
        (Sigmoid, None, floor, 1.0, None),
        (Sigmoid, Some(&bias), None, 1.0, None),
        (Softmax, Some(&bias), floor, 2.5, None),
        (Softmax, None, None, 1.0, None),
        (Softmax, None, floor, 1.5, Some(&named)),
        (SqrtSoftplus, Some(&bias), floor, 1.5, None),
        (SqrtSoftplus, None, floor, 1.5, Some(&named)),
        (SqrtSoftplus, None, None, 1.0, Some(&named)),
    ] {
        let (mut ids, mut weights) = (Vec::new(), Vec::new());
        for (t, row) in logits.chunks_exact(n).enumerate() {
            let p: Vec<f32> = row.iter().map(|&l| score(func, l, row)).collect();
            let rank = |e: usize| p[e] + bias.map_or(0.0, |b| b[e]);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)).then(a.cmp(&b)));
            order.truncate(k);
            if let Some(given) = given {
                order = given[t * k..][..k].iter().map(|&e| e as usize).collect();
            }
            let sum: f32 = order.iter().map(|&e| p[e]).sum();
            let by = floor.map_or(1.0, |f| sum.max(f));
            weights.extend(order.iter().map(|&e| p[e] / by * scale));
            ids.extend(order.into_iter().map(|e| e as i32));
        }
        let mut got = Vec::new();
        run(|enc, dev| {
            let l = buf(dev, &logits);
            let (i, w) = (buf(dev, &[0.0; 12]), buf(dev, &[9.0; 12]));
            if let Some(given) = given {
                crate::host_copy::write(&i, given);
            }
            crate::gpu::encode_moe_topk_score_batch(
                enc,
                dev,
                &l,
                crate::gpu::Routes {
                    ids: crate::moe_ids::IdsBinding::whole(&i),
                    weights: At::of(&w),
                },
                n,
                k,
                tokens,
                bias,
                floor,
                scale,
                func,
                given.is_some(),
            )
            .unwrap();
            got = vec![i, w];
        });
        let chosen: Vec<i32> = crate::host_copy::read(&got[0], ids.len());
        assert_eq!(chosen, ids, "{func:?}");
        // Relative: a weight may be 1e-7.
        for (g, w) in read(&got[1], weights.len()).iter().zip(&weights) {
            assert!((g - w).abs() <= 4e-6 * w.abs(), "{func:?}: {g} and {w}");
        }
    }
}
