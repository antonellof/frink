use super::*;

pub(crate) fn cpu_rope_norm(vec: &mut [f32], pos: usize, theta: f32, freq_factors: Option<&[f32]>) {
    let dim = vec.len();
    let half = dim / 2;
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f32 / dim as f32);
        let angle = match freq_factors {
            Some(ff) => pos as f32 * freq / ff[i],
            None => pos as f32 * freq,
        };
        let (sin, cos) = angle.sin_cos();
        let a = vec[2 * i];
        let b = vec[2 * i + 1];
        vec[2 * i] = a * cos - b * sin;
        vec[2 * i + 1] = a * sin + b * cos;
    }
}

fn cpu_rope_neox(vec: &mut [f32], pos: usize, theta: f32, freq_factors: Option<&[f32]>) {
    let dim = vec.len();
    let half = dim / 2;
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f32 / dim as f32);
        let angle = match freq_factors {
            Some(ff) => pos as f32 * freq / ff[i],
            None => pos as f32 * freq,
        };
        let (sin, cos) = angle.sin_cos();
        let a = vec[i];
        let b = vec[i + half];
        vec[i] = a * cos - b * sin;
        vec[i + half] = a * sin + b * cos;
    }
}

/// One head, exactly as `frink_models::Decoder` composes it on the
/// CPU: `apply_rope_attn_factor` scales the rotated channels, then
/// `apply_rope_head_theta` rotates `[0, n_rot)` and leaves the tail
/// alone. Pre-scaling and folding `mscale` into cos/sin are the same
/// thing (rotation is linear) — which is the property the Metal
/// kernel has to reproduce.
fn cpu_rope_head(vec: &mut [f32], rope: MetalRope, pos: usize, theta: f32, ff: Option<&[f32]>) {
    let head_dim = vec.len();
    let rot = rope.rot_dim.unwrap_or(head_dim).min(head_dim);
    for v in vec[..rot].iter_mut() {
        *v *= rope.attn_factor;
    }
    let slice = &mut vec[..rot];
    match rope.layout {
        MetalRopeLayout::Norm => cpu_rope_norm(slice, pos, theta, ff),
        MetalRopeLayout::Neox => cpu_rope_neox(slice, pos, theta, ff),
    }
}

fn assert_rope_parity_with(rope: MetalRope, head_dim: usize, with_ff: bool) {
    let n_heads = 3;
    let pos = 5usize;
    let theta = 10000.0f32;
    let rot = rope.rot_dim.unwrap_or(head_dim);
    let ff: Option<Vec<f32>> = if with_ff {
        Some((0..rot / 2).map(|i| 0.8 + i as f32 * 0.15).collect())
    } else {
        None
    };
    let src: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| (i as f32 * 0.11).sin())
        .collect();
    let mut cpu = src.clone();
    let mut gpu = src.clone();
    for h in 0..n_heads {
        let slice = &mut cpu[h * head_dim..(h + 1) * head_dim];
        cpu_rope_head(slice, rope, pos, theta, ff.as_deref());
    }
    launch_rope_heads_host(&mut gpu, n_heads, head_dim, rope, theta, pos, ff.as_deref())
        .expect("metal rope");
    for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let tol = 1e-4 * a.abs().max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "{rope:?} hd={head_dim} ff={with_ff} elem {i}: cpu={a} gpu={b} tol={tol}"
        );
    }
    // The pass-through tail is not "close to" the input, it IS the
    // input: ggml copies `[n_rot, ne0)` and `mscale` cannot reach it.
    if rot < head_dim {
        for h in 0..n_heads {
            for d in rot..head_dim {
                let i = h * head_dim + d;
                assert_eq!(
                    gpu[i], src[i],
                    "{rope:?} pass-through channel {d} of head {h} must be untouched"
                );
            }
        }
    }
}

fn assert_rope_parity(layout: MetalRopeLayout, with_ff: bool) {
    assert_rope_parity_with(MetalRope::new(layout), 8, with_ff);
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn rope_norm_matches_cpu() {
    assert_rope_parity(MetalRopeLayout::Norm, false);
    assert_rope_parity(MetalRopeLayout::Norm, true);
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn rope_neox_matches_cpu() {
    assert_rope_parity(MetalRopeLayout::Neox, false);
    assert_rope_parity(MetalRopeLayout::Neox, true);
}

/// Partial rotary (`n_rot < head_dim`, Phi-3/Phi-4's 96 of 128): the
/// rotated prefix must match the CPU decoder and the tail must come
/// back bit-identical. Both layouts, because NeoX's split-half
/// pairing is over `n_rot`, so getting the width wrong there
/// re-pairs channels rather than merely rotating too many.
#[test]
#[ignore = "needs a real Metal GPU"]
fn rope_partial_rotary_matches_cpu() {
    for layout in [MetalRopeLayout::Norm, MetalRopeLayout::Neox] {
        for with_ff in [false, true] {
            let rope = MetalRope {
                rot_dim: Some(6),
                ..MetalRope::new(layout)
            };
            assert_rope_parity_with(rope, 8, with_ff);
        }
    }
}

/// `rot_dim == head_dim` must be the same graph as `None`, so a
/// checkpoint whose `rope.dimension_count` equals the head width
/// cannot take a different path from one that omits the key.
#[test]
#[ignore = "needs a real Metal GPU"]
fn rope_rot_dim_equal_to_head_dim_is_whole_head() {
    for layout in [MetalRopeLayout::Norm, MetalRopeLayout::Neox] {
        assert_rope_parity_with(
            MetalRope {
                rot_dim: Some(8),
                ..MetalRope::new(layout)
            },
            8,
            false,
        );
    }
}

/// The bug the CPU side shipped once and `frink parity` caught:
/// `attn_factor` is ggml's `mscale`, folded into cos/sin inside
/// `rope_yarn`, so it can only reach the ROTATED channels. A kernel
/// that scales the whole head is a different model.
#[test]
#[ignore = "needs a real Metal GPU"]
fn rope_mscale_scales_only_the_rotated_channels() {
    let head_dim = 8;
    let rot = 4;
    let n_heads = 2;
    let src: Vec<f32> = (0..n_heads * head_dim).map(|i| 1.0 + i as f32).collect();

    for layout in [MetalRopeLayout::Norm, MetalRopeLayout::Neox] {
        let rope = MetalRope {
            layout,
            rot_dim: Some(rot),
            attn_factor: 1.1902381,
            yarn: None,
        };
        // Position 0: cos = 1, sin = 0, so the rotated channels come
        // out as exactly `x * mscale` and the magnitude scale is
        // readable straight off the output.
        let mut gpu = src.clone();
        launch_rope_heads_host(&mut gpu, n_heads, head_dim, rope, 10000.0, 0, None)
            .expect("metal rope");
        for h in 0..n_heads {
            for d in 0..rot {
                let i = h * head_dim + d;
                let want = src[i] * rope.attn_factor;
                assert!(
                    (gpu[i] - want).abs() <= 1e-4 * want.abs(),
                    "{layout:?} rotated channel {d} of head {h}: got {} want {want}",
                    gpu[i]
                );
            }
            for d in rot..head_dim {
                let i = h * head_dim + d;
                assert_eq!(
                    gpu[i], src[i],
                    "{layout:?} pass-through channel {d} of head {h} must NOT take mscale"
                );
            }
        }
        // And with no partial rotary the whole head takes it, so the
        // narrow case cannot quietly become the rule.
        let whole = MetalRope {
            rot_dim: None,
            ..rope
        };
        let mut gpu = src.clone();
        launch_rope_heads_host(&mut gpu, n_heads, head_dim, whole, 10000.0, 0, None)
            .expect("metal rope");
        for (i, (g, s)) in gpu.iter().zip(src.iter()).enumerate() {
            let want = s * whole.attn_factor;
            assert!(
                (g - want).abs() <= 1e-4 * want.abs(),
                "{layout:?} elem {i}: got {g} want {want}"
            );
        }
    }
}

fn assert_rope_batch_parity_with(rope: MetalRope, head_dim: usize, with_ff: bool) {
    let n_heads = 3;
    let n_tokens = 4;
    let base_pos = 2usize;
    let theta = 10000.0f32;
    let rot = rope.rot_dim.unwrap_or(head_dim);
    let ff: Option<Vec<f32>> = if with_ff {
        Some((0..rot / 2).map(|i| 0.8 + i as f32 * 0.15).collect())
    } else {
        None
    };
    let src: Vec<f32> = (0..n_tokens * n_heads * head_dim)
        .map(|i| (i as f32 * 0.11).sin())
        .collect();
    let mut cpu = src.clone();
    let mut gpu = src.clone();
    for t in 0..n_tokens {
        let pos = base_pos + t;
        for h in 0..n_heads {
            let off = (t * n_heads + h) * head_dim;
            let slice = &mut cpu[off..off + head_dim];
            cpu_rope_head(slice, rope, pos, theta, ff.as_deref());
        }
    }
    launch_rope_heads_batch_host(
        &mut gpu,
        n_heads,
        head_dim,
        n_tokens,
        rope,
        theta,
        base_pos,
        ff.as_deref(),
    )
    .expect("metal rope batch");
    for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let tol = 1e-4 * a.abs().max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "{rope:?} batch hd={head_dim} ff={with_ff} elem {i}: cpu={a} gpu={b} tol={tol}"
        );
    }
    if rot < head_dim {
        for t in 0..n_tokens {
            for h in 0..n_heads {
                for d in rot..head_dim {
                    let i = (t * n_heads + h) * head_dim + d;
                    assert_eq!(
                        gpu[i], src[i],
                        "{rope:?} batch pass-through channel {d} (tok {t}, head {h})"
                    );
                }
            }
        }
    }
}

fn assert_rope_batch_parity(layout: MetalRopeLayout, with_ff: bool) {
    assert_rope_batch_parity_with(MetalRope::new(layout), 8, with_ff);
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn rope_batch_norm_matches_cpu() {
    assert_rope_batch_parity(MetalRopeLayout::Norm, false);
    assert_rope_batch_parity(MetalRopeLayout::Norm, true);
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn rope_batch_neox_matches_cpu() {
    assert_rope_batch_parity(MetalRopeLayout::Neox, false);
    assert_rope_batch_parity(MetalRopeLayout::Neox, true);
}

/// Prefill's batched kernel carries the same two uniforms as the
/// decode one; a `rot_dim`/`mscale` that only reached decode would
/// give Metal prefill and Metal decode different RoPE.
#[test]
#[ignore = "needs a real Metal GPU"]
fn rope_batch_partial_rotary_and_mscale_match_cpu() {
    for layout in [MetalRopeLayout::Norm, MetalRopeLayout::Neox] {
        for with_ff in [false, true] {
            let rope = MetalRope {
                layout,
                rot_dim: Some(6),
                attn_factor: 1.1902381,
                yarn: None,
            };
            assert_rope_batch_parity_with(rope, 8, with_ff);
        }
    }
}

/// Phi-4-mini's real RoPE shape, at positions that cross its
/// `rope.scaling.original_context_length` (4096) — the boundary
/// where `ModelConfig::apply_runtime_context` switches LongRoPE from
/// the short factor set to the long one. The long set is the harder
/// case *and* the one every default-context run picks, so it is what
/// this pins: 128-wide heads with 96 rotated, `attn_factor`
/// 1.1902381, and a 48-entry factor vector rising to ~47.8 exactly
/// as `rope_factors_long.weight` does.
///
/// Tolerance is absolute, not relative to 1e-4: at position ~4100
/// the lowest band's angle is ~4100 radians, where an f32 mantissa
/// already costs ~2.4e-4 rad of argument-reduction error, and Metal
/// and Rust do not reduce identically. Anything the `rot_dim` /
/// `mscale` wiring could get wrong is orders of magnitude larger —
/// the mutation check moves these elements by whole units.
#[test]
#[ignore = "needs a real Metal GPU"]
fn rope_phi_long_context_factors_match_cpu_past_orig_ctx() {
    let head_dim = 128usize;
    let rot = 96usize;
    let n_heads = 2usize;
    let n_tokens = 16usize;
    // Straddles 4096: the run this stands in for is one whose
    // context exceeds `original_context_length`.
    let base_pos = 4090usize;
    let theta = 10000.0f32;
    let rope = MetalRope {
        layout: MetalRopeLayout::Neox,
        rot_dim: Some(rot),
        attn_factor: 1.1902381,
        yarn: None,
    };
    let ff: Vec<f32> = (0..rot / 2)
        .map(|i| 1.0 + (i as f32 / ((rot / 2 - 1) as f32)).powf(3.0) * 46.77)
        .collect();

    let src: Vec<f32> = (0..n_tokens * n_heads * head_dim)
        .map(|i| (i as f32 * 0.037).sin())
        .collect();
    let mut cpu = src.clone();
    let mut gpu = src.clone();
    for t in 0..n_tokens {
        for h in 0..n_heads {
            let off = (t * n_heads + h) * head_dim;
            cpu_rope_head(
                &mut cpu[off..off + head_dim],
                rope,
                base_pos + t,
                theta,
                Some(&ff),
            );
        }
    }
    launch_rope_heads_batch_host(
        &mut gpu,
        n_heads,
        head_dim,
        n_tokens,
        rope,
        theta,
        base_pos,
        Some(&ff),
    )
    .expect("metal rope batch");

    for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 3e-3,
            "long-context elem {i}: cpu={a} gpu={b}"
        );
    }
    for t in 0..n_tokens {
        for h in 0..n_heads {
            for d in rot..head_dim {
                let i = (t * n_heads + h) * head_dim + d;
                assert_eq!(
                    gpu[i], src[i],
                    "long-context pass-through channel {d} (tok {t}, head {h})"
                );
            }
        }
    }
}

/// YaRN mixed in the kernel turns by what `yarn_freq_factors` folds into
/// divisors, up to the last bits: a ramp over some pairs, the ones before it
/// extrapolated and the ones after it interpolated, beside learned divisors.
#[test]
#[ignore = "needs a real Metal GPU"]
fn yarn_is_mixed_after_the_divisors() {
    let yarn = MetalYarn {
        freq_scale: 0.25,
        ext_factor: 1.0,
        low: 2.0,
        high: 6.0,
    };
    let (dim, pos, theta) = (32, 230, 10000.0);
    let learned: Vec<f32> = (0..dim / 2).map(|i| 0.8 + i as f32 * 0.15).collect();
    let folded: Vec<f32> = (0..dim / 2)
        .map(|i| {
            let ramp = ((i as f32 - 2.0) / 4.0).clamp(0.0, 1.0);
            learned[i] / (ramp * 0.25 + 1.0 - ramp)
        })
        .collect();
    let src: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.11).sin()).collect();
    for layout in [MetalRopeLayout::Norm, MetalRopeLayout::Neox] {
        let plain = MetalRope::new(layout);
        let mixed = MetalRope {
            yarn: Some(yarn),
            ..plain
        };
        let (mut want, mut got) = (src.clone(), src.clone());
        cpu_rope_head(&mut want, plain, pos, theta, Some(&folded));
        launch_rope_heads_batch_host(&mut got, 1, dim, 1, mixed, theta, pos, Some(&learned))
            .expect("metal rope");
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!((a - b).abs() < 1e-4, "{layout:?} {i}: cpu {a} gpu {b}");
        }
    }
}
