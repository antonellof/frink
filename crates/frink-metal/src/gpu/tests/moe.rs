use super::*;

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q4_0_moe_topk_batched_matches_cpu_reference() {
    fn q4_matrix(rows: usize, cols: usize, seed: u8) -> Vec<u8> {
        let blocks = cols / frink_quant::Q4_0_BLOCK_ELEMS;
        let mut out = Vec::with_capacity(rows * blocks * frink_quant::Q4_0_BLOCK_BYTES);
        for r in 0..rows {
            for b in 0..blocks {
                out.extend_from_slice(
                    &half::f16::from_f32(
                        0.01 + ((r * blocks + b + seed as usize) % 17) as f32 * 0.003,
                    )
                    .to_le_bytes(),
                );
                for i in 0..16u8 {
                    let lo = i.wrapping_add(r as u8).wrapping_add(seed) & 15;
                    let hi = (15u8.wrapping_sub(i))
                        .wrapping_add(b as u8)
                        .wrapping_add(seed)
                        & 15;
                    out.push(lo | (hi << 4));
                }
            }
        }
        out
    }

    let hidden = 64;
    let ffn = 96;
    let top_k = 3;
    let x: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.071).sin()).collect();
    let route = [0.5f32, 0.3, 0.2];
    let mut gates = Vec::new();
    let mut ups = Vec::new();
    let mut downs = Vec::new();
    for e in 0..top_k {
        gates.push(q4_matrix(ffn, hidden, (e * 3 + 1) as u8));
        ups.push(q4_matrix(ffn, hidden, (e * 3 + 2) as u8));
        downs.push(q4_matrix(hidden, ffn, (e * 3 + 3) as u8));
    }

    let gu_row_bytes = (hidden / frink_quant::Q4_0_BLOCK_ELEMS) * frink_quant::Q4_0_BLOCK_BYTES;
    let down_row_bytes = (ffn / frink_quant::Q4_0_BLOCK_ELEMS) * frink_quant::Q4_0_BLOCK_BYTES;
    let mut expected = vec![0f32; hidden];
    for e in 0..top_k {
        let mut act = vec![0f32; ffn];
        for (r, slot) in act.iter_mut().enumerate() {
            let range = r * gu_row_bytes..(r + 1) * gu_row_bytes;
            let g = frink_quant::dot_q4_0_f32_scalar(&gates[e][range.clone()], &x);
            let u = frink_quant::dot_q4_0_f32_scalar(&ups[e][range], &x);
            *slot = frink_core_silu(g) * u;
        }
        for (r, slot) in expected.iter_mut().enumerate() {
            let range = r * down_row_bytes..(r + 1) * down_row_bytes;
            *slot += route[e] * frink_quant::dot_q4_0_f32_scalar(&downs[e][range], &act);
        }
    }

    let (src, fn_name, block_bytes, block_elems, rows_per_tg) = matvec_launch_meta("Q4_0").unwrap();
    let launches: Vec<MoeExpertLaunch<'_>> = (0..top_k)
        .map(|e| MoeExpertLaunch {
            gate: MatvecLaunch {
                kernel_src: src,
                fn_name,
                block_bytes,
                block_elems,
                weights: &gates[e],
                rows: ffn,
                row_bytes: gu_row_bytes,
                rows_per_tg,
                scale: None,
            },
            up: MatvecLaunch {
                kernel_src: src,
                fn_name,
                block_bytes,
                block_elems,
                weights: &ups[e],
                rows: ffn,
                row_bytes: gu_row_bytes,
                rows_per_tg,
                scale: None,
            },
            down: MatvecLaunch {
                kernel_src: src,
                fn_name,
                block_bytes,
                block_elems,
                weights: &downs[e],
                rows: hidden,
                row_bytes: down_row_bytes,
                rows_per_tg,
                scale: None,
            },
            weight: route[e],
        })
        .collect();

    let got = launch_moe_topk_swiglu(&x, &launches).expect("batched Q4_0 MoE");
    for (i, (&g, &w)) in got.iter().zip(&expected).enumerate() {
        let tol = 5e-3 * w.abs().max(1.0);
        assert!((g - w).abs() <= tol, "elem {i}: gpu={g} cpu={w} tol={tol}");
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_moe_prefill_q4_0_matches_per_token_packed() {
    fn q4_matrix(rows: usize, cols: usize, seed: u8) -> Vec<u8> {
        let blocks = cols / frink_quant::Q4_0_BLOCK_ELEMS;
        let mut out = Vec::with_capacity(rows * blocks * frink_quant::Q4_0_BLOCK_BYTES);
        for r in 0..rows {
            for b in 0..blocks {
                out.extend_from_slice(
                    &half::f16::from_f32(
                        0.01 + ((r * blocks + b + seed as usize) % 17) as f32 * 0.003,
                    )
                    .to_le_bytes(),
                );
                for i in 0..16u8 {
                    let lo = i.wrapping_add(r as u8).wrapping_add(seed) & 15;
                    let hi = (15u8.wrapping_sub(i))
                        .wrapping_add(b as u8)
                        .wrapping_add(seed)
                        & 15;
                    out.push(lo | (hi << 4));
                }
            }
        }
        out
    }

    let hidden = 64;
    let ffn = 96;
    let n_experts = 4;
    let top_k = 2;
    // Past `few_row::id_path`'s 32 tokens, so this runs `mul_mm_id`.
    let n_tokens = 36;
    let gu_row_bytes = (hidden / frink_quant::Q4_0_BLOCK_ELEMS) * frink_quant::Q4_0_BLOCK_BYTES;
    let down_row_bytes = (ffn / frink_quant::Q4_0_BLOCK_ELEMS) * frink_quant::Q4_0_BLOCK_BYTES;
    let mut gate = Vec::new();
    let mut up = Vec::new();
    let mut down = Vec::new();
    for e in 0..n_experts {
        gate.extend(q4_matrix(ffn, hidden, (e * 3 + 1) as u8));
        up.extend(q4_matrix(ffn, hidden, (e * 3 + 2) as u8));
        down.extend(q4_matrix(hidden, ffn, (e * 3 + 3) as u8));
    }
    let gate_stride = ffn * gu_row_bytes;
    let down_stride = hidden * down_row_bytes;
    let packed = MoePackedQ4 {
        gate: gate[..].into(),
        up: up[..].into(),
        down: down[..].into(),
        gate_stride,
        up_stride: gate_stride,
        down_stride,
        n_experts,
        ffn_rows: ffn,
        hidden_rows: hidden,
        gate_row_bytes: gu_row_bytes,
        up_row_bytes: gu_row_bytes,
        down_row_bytes,
        gate_kind: "Q4_0",
        up_kind: "Q4_0",
        down_kind: "Q4_0",
        scales: Default::default(),
    };
    let mut x_batch = Vec::with_capacity(n_tokens * hidden);
    let mut ids = Vec::with_capacity(n_tokens * top_k);
    let mut route = Vec::with_capacity(n_tokens * top_k);
    let mut expected = Vec::with_capacity(n_tokens * hidden);
    for t in 0..n_tokens {
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i + t * 7) as f32 * 0.071).sin())
            .collect();
        let e0 = t % n_experts;
        let e1 = (t + 1) % n_experts;
        let w0 = 0.6f32;
        let w1 = 0.4f32;
        ids.push(e0 as i32);
        ids.push(e1 as i32);
        route.push(w0);
        route.push(w1);
        x_batch.extend_from_slice(&x);
        let mut out_t = vec![0f32; hidden];
        for (eid, w) in [(e0, w0), (e1, w1)] {
            let mut act = vec![0f32; ffn];
            let g_base = eid * gate_stride;
            let u_base = eid * gate_stride;
            let d_base = eid * down_stride;
            for r in 0..ffn {
                let range = g_base + r * gu_row_bytes..g_base + (r + 1) * gu_row_bytes;
                let g = frink_quant::dot_q4_0_f32_scalar(&gate[range.clone()], &x);
                let u = frink_quant::dot_q4_0_f32_scalar(
                    &up[u_base + r * gu_row_bytes..u_base + (r + 1) * gu_row_bytes],
                    &x,
                );
                act[r] = frink_core_silu(g) * u;
            }
            for (r, slot) in out_t.iter_mut().enumerate() {
                let range = d_base + r * down_row_bytes..d_base + (r + 1) * down_row_bytes;
                *slot += w * frink_quant::dot_q4_0_f32_scalar(&down[range], &act);
            }
        }
        expected.extend_from_slice(&out_t);
    }
    let got = launch_moe_prefill_q4_0(
        &x_batch,
        n_tokens,
        &packed,
        &ids,
        &route,
        top_k,
        whole_batch(n_tokens, n_experts),
    )
    .expect("prefill MoE");
    assert_eq!(got.len(), expected.len());
    for (i, (&g, &w)) in got.iter().zip(&expected).enumerate() {
        let tol = 5e-3 * w.abs().max(1.0);
        assert!((g - w).abs() <= tol, "elem {i}: gpu={g} cpu={w} tol={tol}");
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_moe_prefill_mixed_q4_k_q8_0_matches_per_token_packed() {
    let hidden = 512;
    let ffn = 512;
    let n_experts = 4;
    let top_k = 2;
    let n_tokens = 3;
    let gu_row_bytes = (hidden / frink_quant::Q4_K_BLOCK_ELEMS) * frink_quant::Q4_K_BLOCK_BYTES;
    let down_row_bytes = (ffn / frink_quant::Q8_0_BLOCK_ELEMS) * frink_quant::Q8_0_BLOCK_BYTES;

    fn q8_matrix(rows: usize, cols: usize, seed: u8) -> Vec<u8> {
        let blocks = cols / frink_quant::Q8_0_BLOCK_ELEMS;
        let mut out = Vec::with_capacity(rows * blocks * frink_quant::Q8_0_BLOCK_BYTES);
        for r in 0..rows {
            for b in 0..blocks {
                out.extend_from_slice(
                    &half::f16::from_f32(
                        0.02 + ((r * blocks + b + seed as usize) % 13) as f32 * 0.004,
                    )
                    .to_le_bytes(),
                );
                for i in 0..32u8 {
                    out.push(i.wrapping_add(r as u8).wrapping_add(seed).wrapping_mul(3));
                }
            }
        }
        out
    }

    let mut gate = Vec::new();
    let mut up = Vec::new();
    let mut down = Vec::new();
    for e in 0..n_experts {
        gate.extend(pseudo_bytes((e * 3 + 1) as u32, ffn * gu_row_bytes));
        up.extend(pseudo_bytes((e * 3 + 2) as u32, ffn * gu_row_bytes));
        down.extend(q8_matrix(hidden, ffn, (e * 3 + 3) as u8));
    }
    let gate_stride = ffn * gu_row_bytes;
    let down_stride = hidden * down_row_bytes;
    let packed = MoePackedQ4 {
        gate: gate[..].into(),
        up: up[..].into(),
        down: down[..].into(),
        gate_stride,
        up_stride: gate_stride,
        down_stride,
        n_experts,
        ffn_rows: ffn,
        hidden_rows: hidden,
        gate_row_bytes: gu_row_bytes,
        up_row_bytes: gu_row_bytes,
        down_row_bytes,
        gate_kind: "Q4_K",
        up_kind: "Q4_K",
        down_kind: "Q8_0",
        scales: Default::default(),
    };
    let mut x_batch = Vec::with_capacity(n_tokens * hidden);
    let mut ids = Vec::with_capacity(n_tokens * top_k);
    let mut route = Vec::with_capacity(n_tokens * top_k);
    let mut expected = Vec::with_capacity(n_tokens * hidden);
    for t in 0..n_tokens {
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i + t * 7) as f32 * 0.071).sin())
            .collect();
        let e0 = t % n_experts;
        let e1 = (t + 1) % n_experts;
        let w0 = 0.6f32;
        let w1 = 0.4f32;
        ids.push(e0 as i32);
        ids.push(e1 as i32);
        route.push(w0);
        route.push(w1);
        x_batch.extend_from_slice(&x);
        let mut out_t = vec![0f32; hidden];
        for (eid, w) in [(e0, w0), (e1, w1)] {
            let mut act = vec![0f32; ffn];
            let g_base = eid * gate_stride;
            let u_base = eid * gate_stride;
            let d_base = eid * down_stride;
            for r in 0..ffn {
                let range = g_base + r * gu_row_bytes..g_base + (r + 1) * gu_row_bytes;
                let g = frink_quant::dot_q4_k_f32_scalar(&gate[range.clone()], &x);
                let u = frink_quant::dot_q4_k_f32_scalar(
                    &up[u_base + r * gu_row_bytes..u_base + (r + 1) * gu_row_bytes],
                    &x,
                );
                act[r] = frink_core_silu(g) * u;
            }
            for (r, slot) in out_t.iter_mut().enumerate() {
                let range = d_base + r * down_row_bytes..d_base + (r + 1) * down_row_bytes;
                *slot += w * frink_quant::dot_q8_0_f32_scalar(&down[range], &act);
            }
        }
        expected.extend_from_slice(&out_t);
    }
    let got = launch_moe_prefill_q4_0(
        &x_batch,
        n_tokens,
        &packed,
        &ids,
        &route,
        top_k,
        whole_batch(n_tokens, n_experts),
    )
    .expect("prefill mixed MoE");
    assert_eq!(got.len(), expected.len());
    for (i, (&g, &w)) in got.iter().zip(&expected).enumerate() {
        assert_close_relative(g, w, i);
    }
}

/// Qwen1.5-MoE-A2.7B scale: 60 experts, H=2048, FFN=1408, top_k=4,
/// 27-token prefill. Host-routed path (`launch_moe_prefill_q4_0`) because
/// shared experts disable the fused GPU-router stack.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_moe_prefill_qwen15_moe_scale_host_routed() {
    let hidden = 2048;
    let ffn = 1408;
    let n_experts = 60;
    let top_k = 4;
    let n_tokens = 27;
    let gu_row_bytes = (hidden / frink_quant::Q4_K_BLOCK_ELEMS) * frink_quant::Q4_K_BLOCK_BYTES;
    let down_row_bytes = (ffn / frink_quant::Q8_0_BLOCK_ELEMS) * frink_quant::Q8_0_BLOCK_BYTES;

    fn q8_matrix(rows: usize, cols: usize, seed: u8) -> Vec<u8> {
        let blocks = cols / frink_quant::Q8_0_BLOCK_ELEMS;
        let mut out = Vec::with_capacity(rows * blocks * frink_quant::Q8_0_BLOCK_BYTES);
        for r in 0..rows {
            for b in 0..blocks {
                out.extend_from_slice(
                    &half::f16::from_f32(
                        0.02 + ((r * blocks + b + seed as usize) % 13) as f32 * 0.004,
                    )
                    .to_le_bytes(),
                );
                for i in 0..32u8 {
                    out.push(i.wrapping_add(r as u8).wrapping_add(seed).wrapping_mul(3));
                }
            }
        }
        out
    }

    let mut gate = Vec::new();
    let mut up = Vec::new();
    let mut down = Vec::new();
    for e in 0..n_experts {
        gate.extend(pseudo_bytes((e * 3 + 1) as u32, ffn * gu_row_bytes));
        up.extend(pseudo_bytes((e * 3 + 2) as u32, ffn * gu_row_bytes));
        down.extend(q8_matrix(hidden, ffn, (e * 3 + 3) as u8));
    }
    let gate_stride = ffn * gu_row_bytes;
    let down_stride = hidden * down_row_bytes;
    let packed = MoePackedQ4 {
        gate: gate[..].into(),
        up: up[..].into(),
        down: down[..].into(),
        gate_stride,
        up_stride: gate_stride,
        down_stride,
        n_experts,
        ffn_rows: ffn,
        hidden_rows: hidden,
        gate_row_bytes: gu_row_bytes,
        up_row_bytes: gu_row_bytes,
        down_row_bytes,
        gate_kind: "Q4_K",
        up_kind: "Q4_K",
        down_kind: "Q8_0",
        scales: Default::default(),
    };

    let mut x_batch = Vec::with_capacity(n_tokens * hidden);
    let mut ids = Vec::with_capacity(n_tokens * top_k);
    let mut route = Vec::with_capacity(n_tokens * top_k);
    for t in 0..n_tokens {
        x_batch.extend((0..hidden).map(|i| ((i + t * 11) as f32 * 0.0031).sin()));
        for k in 0..top_k {
            ids.push(((t * 3 + k) % n_experts) as i32);
            route.push(1.0 / top_k as f32);
        }
    }

    launch_moe_prefill_q4_0(
        &x_batch,
        n_tokens,
        &packed,
        &ids,
        &route,
        top_k,
        whole_batch(n_tokens, n_experts),
    )
    .expect("Qwen-scale host-routed MoE prefill must not fail with CommandFailed");
}

fn frink_core_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The fused-prefill-stack MoE FFN (GPU router + top-k + `mul_mm_id`)
/// against a host reference that routes with the same softmax top-k.
/// Covers what the host-routed `launch_moe_prefill_q4_0` test cannot:
/// `moe_router_mm_f32`, `moe_topk_softmax_batch`, the GPU `map0`, and
/// the f16-src1 `mul_mm_id` twins.
/// The `mul_mm_id` tile list covers every expert's entries once, in
/// 32-entry tiles, and never outgrows the grid `mm_id_max_tiles`
/// sizes, however unevenly the tokens route.
#[test]
fn mm_id_tiles_cover_each_expert_within_the_grid_bound() {
    assert_eq!(
        mm_id_tiles(&[0, 70, 32, 1, 0]),
        vec![5, 1, 0, 32, 1, 32, 32, 1, 64, 6, 2, 0, 32, 3, 0, 1]
    );
    assert_eq!(mm_id_tiles(&[0, 0]), vec![0]);
    let (n_tokens, top_k, n_experts) = (77usize, 4usize, 9usize);
    let n_slots = n_tokens * top_k;
    let mut seed = 12345u64;
    for _ in 0..200 {
        // Random routing, each token to `top_k` distinct experts.
        let mut counts = vec![0u32; n_experts];
        for _ in 0..n_tokens {
            let mut picked = Vec::new();
            while picked.len() < top_k {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let e = ((seed >> 33) as usize % n_experts).min((seed >> 60) as usize);
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            for e in picked {
                counts[e] += 1;
            }
        }
        let tiles = mm_id_tiles(&counts);
        let n = tiles[0] as usize;
        assert!(n <= mm_id_max_tiles(n_slots, n_experts), "{counts:?}");
        assert_eq!(tiles.len(), 1 + 3 * n);
        for (e, &count) in counts.iter().enumerate() {
            let covered: u32 = tiles[1..]
                .chunks(3)
                .filter(|d| d[0] as usize == e)
                .map(|d| d[2])
                .sum();
            assert_eq!(covered, count);
        }
    }
}

/// `moe_mm_id_map0` writes the descriptors `mm_id_tiles` builds on
/// the host, and each expert's slice lists its entries in token order.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn gpu_map0_tiles_match_the_host_twin() {
    let shared = shared_metal().expect("metal device");
    let device = &shared.device;
    let queue = &shared.queue;
    let (n_tokens, top_k, n_experts) = (300usize, 8usize, 64usize);
    // Skewed: expert 0 and 1 take every token, so their slices span
    // ten tiles; the rest share six slots.
    let mut ids = Vec::with_capacity(n_tokens * top_k);
    for t in 0..n_tokens {
        ids.extend_from_slice(&[0, 1]);
        for j in 0..top_k - 2 {
            ids.push((2 + (t * 7 + j * 13) % (n_experts - 2)) as i32);
        }
    }
    let ids_buf = crate::host_copy::upload(device, &ids).expect("ids");
    let n_slots = n_tokens * top_k;
    let words = mm_id_tpe_words(n_slots, n_experts);
    let tpe_buf = device
        .newBufferWithLength_options(words * 4, MTLResourceOptions::StorageModeShared)
        .expect("tpe");
    let hids_buf = device
        .newBufferWithLength_options(
            n_experts * n_tokens * 4,
            MTLResourceOptions::StorageModeShared,
        )
        .expect("hids");
    let cmd_buf = queue.commandBuffer().expect("command buffer");
    let encoder = compute_encoder_concurrent(&cmd_buf).expect("encoder");
    encode_moe_mm_id_map0(
        &encoder,
        device,
        IdsBinding::whole(&ids_buf),
        &tpe_buf,
        &hids_buf,
        n_experts as u32,
        n_tokens as u32,
        top_k,
    )
    .expect("map0");
    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    let mut counts = vec![0u32; n_experts];
    let mut slices = vec![Vec::new(); n_experts];
    for (slot, &e) in ids.iter().enumerate() {
        counts[e as usize] += 1;
        slices[e as usize].push(slot as i32);
    }
    let want = mm_id_tiles(&counts);
    let got = crate::host_copy::read::<u32>(&tpe_buf, want.len());
    assert_eq!(got, want);
    let hids = crate::host_copy::read::<i32>(&hids_buf, n_experts * n_tokens);
    for (e, slice) in slices.iter().enumerate() {
        assert_eq!(
            &hids[e * n_tokens..e * n_tokens + slice.len()],
            &slice[..],
            "{e}"
        );
    }
}

/// The tiled router kernel computes every logit as the same sum in
/// the same order as one simdgroup per (token, expert): bit for bit,
/// on ragged edges in all three dimensions, so tiling it cannot move
/// a near-tie in the top-k. Also within f32 rounding of a host dot.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn moe_router_tile_is_bit_exact() {
    let shared = shared_metal().expect("metal device");
    let device = &shared.device;
    let queue = &shared.queue;
    let new_buf = |v: &[f32]| crate::host_copy::upload(device, v).expect("buffer");
    for (hidden, n_experts, n_tokens) in [(2048usize, 64usize, 512usize), (1000, 70, 13)] {
        let w: Vec<f32> = (0..n_experts * hidden)
            .map(|i| ((i * 2654435761) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x: Vec<f32> = (0..n_tokens * hidden)
            .map(|i| ((i * 40503 + 7) % 1999) as f32 / 999.0 - 1.0)
            .collect();
        let (w_buf, x_buf) = (new_buf(&w), new_buf(&x));
        let run = |kernel: (&'static str, (usize, usize))| {
            let out = new_buf(&vec![f32::NAN; n_tokens * n_experts]);
            let cmd_buf = queue.commandBuffer().expect("command buffer");
            let encoder = compute_encoder_concurrent(&cmd_buf).expect("encoder");
            encode_moe_router_tiled(
                &encoder,
                device,
                kernel,
                (&w_buf, 0),
                &x_buf,
                &out,
                hidden as u32,
                n_experts as u32,
                n_tokens as u32,
            )
            .expect("router");
            encoder.endEncoding();
            cmd_buf.commit();
            crate::dispatch::wait_counted(&cmd_buf);
            crate::host_copy::read::<f32>(&out, n_tokens * n_experts)
        };
        let tiled = run(("moe_router_mm_f32", ROUTER_TILE));
        let one = run(("moe_router_mm_f32_1x1", (1, 1)));
        for (i, (a, b)) in tiled.iter().zip(&one).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "logit {i}: tiled {a} vs 1x1 {b}");
        }
        for t in 0..n_tokens {
            for e in 0..n_experts {
                let want: f64 = (0..hidden)
                    .map(|i| w[e * hidden + i] as f64 * x[t * hidden + i] as f64)
                    .sum();
                let got = tiled[t * n_experts + e] as f64;
                assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{t},{e}");
            }
        }
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn encode_moe_prefill_ffn_matches_cpu_routed_reference() {
    fn q4_matrix(rows: usize, cols: usize, seed: u8) -> Vec<u8> {
        let blocks = cols / frink_quant::Q4_0_BLOCK_ELEMS;
        let mut out = Vec::with_capacity(rows * blocks * frink_quant::Q4_0_BLOCK_BYTES);
        for r in 0..rows {
            for b in 0..blocks {
                out.extend_from_slice(
                    &half::f16::from_f32(
                        0.01 + ((r * blocks + b + seed as usize) % 17) as f32 * 0.003,
                    )
                    .to_le_bytes(),
                );
                for i in 0..16u8 {
                    let lo = i.wrapping_add(r as u8).wrapping_add(seed) & 15;
                    let hi = (15u8.wrapping_sub(i))
                        .wrapping_add(b as u8)
                        .wrapping_add(seed)
                        & 15;
                    out.push(lo | (hi << 4));
                }
            }
        }
        out
    }

    let hidden = 64;
    let ffn = 96;
    let n_experts = 8;
    let top_k = 2;
    // Both sides of `few_row::id_path`'s 32 tokens.
    for (n_tokens, rel) in [(24, 1e-4), (40, 2e-2)] {
        let gu_row_bytes = (hidden / frink_quant::Q4_0_BLOCK_ELEMS) * frink_quant::Q4_0_BLOCK_BYTES;
        let down_row_bytes = (ffn / frink_quant::Q4_0_BLOCK_ELEMS) * frink_quant::Q4_0_BLOCK_BYTES;
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        for e in 0..n_experts {
            gate.extend(q4_matrix(ffn, hidden, (e * 3 + 1) as u8));
            up.extend(q4_matrix(ffn, hidden, (e * 3 + 2) as u8));
            down.extend(q4_matrix(hidden, ffn, (e * 3 + 3) as u8));
        }
        let gate_stride = ffn * gu_row_bytes;
        let down_stride = hidden * down_row_bytes;
        let packed = MoePackedQ4 {
            gate: gate[..].into(),
            up: up[..].into(),
            down: down[..].into(),
            gate_stride,
            up_stride: gate_stride,
            down_stride,
            n_experts,
            ffn_rows: ffn,
            hidden_rows: hidden,
            gate_row_bytes: gu_row_bytes,
            up_row_bytes: gu_row_bytes,
            down_row_bytes,
            gate_kind: "Q4_0",
            up_kind: "Q4_0",
            down_kind: "Q4_0",
            scales: Default::default(),
        };
        // Router rows are well separated so top-k never sits on a tie.
        let router_w: Vec<f32> = (0..n_experts * hidden)
            .map(|i| {
                let e = i / hidden;
                (((i % hidden) as f32 * 0.031).cos() + e as f32 * 0.17) * 0.5
            })
            .collect();
        let x_batch: Vec<f32> = (0..n_tokens * hidden)
            .map(|i| ((i as f32) * 0.0137).sin())
            .collect();

        let log = crate::routed_log::RoutedLog::new();
        let mut chosen = Vec::new();
        let moe = PrefillMoeMetal {
            router_w: &router_w,
            router_cols: hidden,
            top_k,
            renormalize: false,
            gate: Default::default(),
            act: crate::glu::GluMetal::Swiglu,
            packed,
            oai: None,
            experts_at: ExpertsAt::Index,
            report: Some(log.slot(7)),
        };
        assert!(moe.is_supported());

        // CPU reference: f32 router GEMM, softmax top-k, expert SwiGLU.
        let mut expected = Vec::with_capacity(n_tokens * hidden);
        for t in 0..n_tokens {
            let x = &x_batch[t * hidden..(t + 1) * hidden];
            let logits: Vec<f32> = (0..n_experts)
                .map(|e| {
                    router_w[e * hidden..(e + 1) * hidden]
                        .iter()
                        .zip(x)
                        .map(|(w, v)| w * v)
                        .sum::<f32>()
                })
                .collect();
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|e| e / sum).collect();
            let mut order: Vec<usize> = (0..n_experts).collect();
            order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());

            chosen.extend_from_slice(&order[..top_k]);
            let mut out_t = vec![0f32; hidden];
            for &eid in &order[..top_k] {
                let w = probs[eid];
                let mut act = vec![0f32; ffn];
                let g_base = eid * gate_stride;
                let d_base = eid * down_stride;
                for (r, slot) in act.iter_mut().enumerate() {
                    let range = g_base + r * gu_row_bytes..g_base + (r + 1) * gu_row_bytes;
                    let g = frink_quant::dot_q4_0_f32_scalar(&gate[range.clone()], x);
                    let u = frink_quant::dot_q4_0_f32_scalar(&up[range], x);
                    *slot = frink_core_silu(g) * u;
                }
                for (r, slot) in out_t.iter_mut().enumerate() {
                    let range = d_base + r * down_row_bytes..d_base + (r + 1) * down_row_bytes;
                    *slot += w * frink_quant::dot_q4_0_f32_scalar(&down[range], &act);
                }
            }
            expected.extend_from_slice(&out_t);
        }

        let shared = shared_metal().expect("metal device");
        let device = &shared.device;
        let queue = &shared.queue;
        let x_buf = crate::host_copy::upload(device, &x_batch).expect("x buffer");
        let xh_buf = device
            .newBufferWithLength_options(
                n_tokens * hidden * 2,
                MTLResourceOptions::StorageModeShared,
            )
            .expect("x f16 buffer");
        let out_buf = device
            .newBufferWithLength_options(
                n_tokens * hidden * 4,
                MTLResourceOptions::StorageModeShared,
            )
            .expect("out buffer");
        let bound = moe_packed_resident(device, &moe.packed).expect("packed resident");
        let router = resident_f32_matrix(device, &router_w).expect("router resident");

        let cmd_buf = queue.commandBuffer().expect("command buffer");
        let mut encoder = compute_encoder_concurrent(&cmd_buf).expect("encoder");
        encode_moe_prefill_ffn(
            &mut encoder,
            &mut crate::kernel_timing::SpanClock::begin(device, 0),
            &cmd_buf,
            &mut crate::mem_ranges::MemRanges::new(),
            device,
            &moe,
            &bound,
            &router,
            None,
            &x_buf,
            &x_buf,
            &xh_buf,
            &out_buf,
            n_tokens,
        )
        .expect("moe prefill ffn");
        encoder.endEncoding();
        cmd_buf.commit();
        crate::dispatch::wait_counted(&cmd_buf);

        // Row after row, best first, under the caller's tag; and read once.
        assert_eq!(log.read(), [(7, chosen)]);
        assert_eq!(log.read(), []);
        let got = crate::host_copy::read::<f32>(&out_buf, n_tokens * hidden);
        for (i, (&g, &w)) in got.iter().zip(&expected).enumerate() {
            let tol = rel * w.abs().max(1.0);
            assert!((g - w).abs() <= tol, "elem {i}: gpu={g} cpu={w} tol={tol}");
        }
    }
}

/// A command buffer nobody waits for encodes over a scratch of its own, and
/// the thread's is back afterwards, also when the encode panics.
///
/// Sabotage: in `with_moe_prefill_scratch`, swap nothing; red.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_launch_ahead_does_not_use_the_threads_moe_scratch() {
    let device = &shared_metal().expect("metal").device;
    let here = || {
        TL_MOE_PREFILL.with(|cell| {
            let cell = cell.borrow();
            cell.as_ref().map(|s| Retained::as_ptr(&s.gate))
        })
    };
    moe_prefill_scratch(device, 2, 4, 32, 32, 4).unwrap();
    let threads = here();
    assert!(threads.is_some());
    let mut own = None;
    with_moe_prefill_scratch(&mut own, || {
        assert!(here().is_none(), "the thread's scratch is out of reach");
        moe_prefill_scratch(device, 2, 4, 32, 32, 4).unwrap();
    });
    assert_eq!(here(), threads);
    let first = own.as_ref().map(|s| Retained::as_ptr(&s.gate));
    assert!(first.is_some() && first != threads);
    with_moe_prefill_scratch(&mut own, || assert_eq!(here(), first));
    let encode = std::panic::AssertUnwindSafe(|| {
        with_moe_prefill_scratch(&mut own, || panic!("while encoding"));
    });
    assert!(std::panic::catch_unwind(encode).is_err());
    assert_eq!(here(), threads);
}
