//! The gated delta-net step (Qwen3-Next / Qwen3.5 linear attention), as
//! llama.cpp's autoregressive graph computes it
//! (`delta-net-base.cpp:289-365`, `build_delta_net_autoregressive`).
//!
//! Per token, per V head `h` reading K head `kh`:
//!
//! ```text
//! q'      = q / sqrt(S)                                   :319-321
//! S       = S * exp(g_h)                                  :339-340   g_h <= 0, one scalar per head
//! pred[j] = sum_i S[j][i] * k[i]                          :343-345   ("sk", the state's guess at v)
//! d[j]    = (v[j] - pred[j]) * beta_h                     :348-350
//! S[j][i] += k[i] * d[j]                                  :357-361
//! o[j]    = sum_i S[j][i] * q'[i]                         :362-363
//! ```
//!
//! with the state `[n_v_heads][S][S]` as `S[j][i]`, `i` the key index
//! innermost (ggml's `{S_v, S_v, H_v}` with `ne0` the key dim: `:344`
//! multiplies `k` along `ne0`, and the output at `:362` multiplies `q`
//! along it too). The chunked prefill kernel (`:16-287`) is the same
//! recurrence in a different summation order.
//!
//! Which K head a V head reads is the caller's: `Qwen3.5` tiles
//! (`h % n_k_heads`, `llama-model.cpp:524-526`, the converter having
//! reordered V heads for `ggml_repeat`), `Qwen3-Next` groups
//! (`h / (n_v / n_k)`). [`HeadMap`] names the two so the wrong one
//! cannot be assumed.
//!
//! This file is the arithmetic only; `frink_models::gdn` owns the
//! projections, the conv, the norms and the gates around it.

use crate::ggml_f32::{vec_dot, vec_mad};

/// How V head `h` finds its K head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadMap {
    /// `h % n_k_heads` (Qwen3.5: `llama-model.cpp:526`, "k0_v0, k1_v1,
    /// k0_v2, k1_v3").
    Tiled,
    /// `h / (n_v_heads / n_k_heads)` (Qwen3-Next: `:525`, "k0_v0, k0_v1,
    /// k1_v2, k1_v3").
    Grouped,
}

impl HeadMap {
    pub fn k_head(self, v_head: usize, n_k_heads: usize, n_v_heads: usize) -> usize {
        match self {
            HeadMap::Tiled => v_head % n_k_heads,
            HeadMap::Grouped => v_head / (n_v_heads / n_k_heads),
        }
    }
}

/// The geometry one step needs. `head_dim` is both the key and the
/// value width: the autoregressive graph asserts `S_k == S_v` (`:307`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaDims {
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub head_dim: usize,
    pub map: HeadMap,
}

impl DeltaDims {
    /// Floats in one sequence's state.
    pub fn state_len(self) -> usize {
        self.n_v_heads * self.head_dim * self.head_dim
    }
}

/// `x / max(||x||, eps)`, ggml's `ggml_l2_norm` (ops.cpp:4683-4725): each
/// square rounded to f32 (`(ggml_float)(xi * xi)`), summed in double, the
/// divisor clamped by `eps` from below.
pub fn l2_normalize(x: &mut [f32], eps: f32) {
    let sum: f64 = x.iter().map(|v| f64::from(v * v)).sum();
    let scale = 1.0 / (sum as f32).sqrt().max(eps);
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// `build_gdn_l2_norm` (`models.h:14`), what the pin's delta nets
/// normalize a head's query and keys with: `ggml_rms_norm` at `eps / n`,
/// then `ggml_scale` by `1/sqrt(n)`. So `eps` sits inside the root where
/// [`l2_normalize`] clamps the divisor with it, and the two products
/// round apart.
pub fn gdn_l2_norm(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let (rms, unit) = (crate::matmul::rms_scale(x, eps / n), 1.0 / n.sqrt());
    for v in x.iter_mut() {
        *v = *v * rms * unit;
    }
}

/// One token of the delta rule, in place on `state`
/// (`[n_v_heads][head_dim][head_dim]`, value index outer, key index
/// inner).
///
/// `q` and `k` are `[n_k_heads][head_dim]` (already l2-normed; `q` is
/// scaled by `1/sqrt(head_dim)` HERE, `:319`), `v` is
/// `[n_v_heads][head_dim]`, `g` is `[n_v_heads]` (the log decay, the
/// `exp` taken here, `:339`), `beta` is `[n_v_heads]` (after the
/// sigmoid), `out` is `[n_v_heads][head_dim]`.
#[allow(clippy::too_many_arguments)] // the six operands ggml_gated_delta_net takes, plus the dims and the output
pub fn delta_step(
    dims: DeltaDims,
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    out: &mut [f32],
) {
    delta_product_step(dims, dims.head_dim, 1, state, q, k, v, g, beta, out);
}

/// One token as `updates` updates of the delta rule in a row (a gated
/// delta PRODUCT, `nemochonk.cpp`): the decay `g` applies before the
/// first, the query reads after the last, and each has its own key,
/// value and step. [`delta_step`] is the case of one.
///
/// A value may be narrower than its key (`value_dim <= head_dim`).
/// llama.cpp pads such a value with zeros into a square state; a row of
/// the state whose values are all zero never leaves zero, so the state
/// here is `[n_v_heads][value_dim][head_dim]` and holds the rest.
///
/// The decay is one a head, or one a head and KEY channel, when `g` is
/// `[n_v_heads][head_dim]` (Kimi's delta attention: the op's `kda` case,
/// `ops.cpp`, where `g`'s first dimension is the head's width).
///
/// `k`, `v` and `beta` gain a leading `[updates]`; `out` is
/// `[n_v_heads][value_dim]`. Rounded as `ggml_gated_delta_net` rounds:
/// its rows are independent, so each is decayed, corrected and read in
/// one visit with the products `ggml_vec_dot_f32` and
/// `ggml_vec_mad_f32` form.
#[allow(clippy::too_many_arguments)] // delta_step's, and the two widths a product adds
pub fn delta_product_step(
    dims: DeltaDims,
    value_dim: usize,
    updates: usize,
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    out: &mut [f32],
) {
    let DeltaDims {
        n_k_heads,
        n_v_heads,
        head_dim: s,
        map,
    } = dims;
    assert!(updates > 0 && value_dim > 0 && value_dim <= s);
    assert_eq!(state.len(), n_v_heads * value_dim * s);
    assert_eq!(q.len(), n_k_heads * s);
    assert_eq!(k.len(), updates * n_k_heads * s);
    assert_eq!(v.len(), updates * n_v_heads * value_dim);
    assert!(
        [n_v_heads, n_v_heads * s].contains(&g.len()),
        "a decay a head, or a head and key channel"
    );
    let decays = g.len() / n_v_heads;
    assert_eq!(beta.len(), updates * n_v_heads);
    assert_eq!(out.len(), n_v_heads * value_dim);
    assert!(n_k_heads > 0 && n_v_heads.is_multiple_of(n_k_heads), ":308");
    let scale = 1.0 / (s as f32).sqrt();
    // Heads are independent (each owns its state and its outputs), so
    // they run as one parallel region over the head axis; a serial
    // version of this loop was 15% of a Bonsai-2-27B decode step (48
    // layers x 48 heads x 128 x 128 state floats per token).
    crate::par::chunks_mut2_by(state, out, value_dim * s, value_dim, 1, |h, st, oh| {
        let kh = map.k_head(h, n_k_heads, n_v_heads);
        let qh = &q[kh * s..(kh + 1) * s];
        let g = &g[h * decays..(h + 1) * decays];
        let by_channel: Vec<f32> = match g {
            [_] => Vec::new(),
            g => g.iter().map(|g| g.exp()).collect(),
        };
        let whole = g[0].exp();
        for ((j, row), o) in st.chunks_exact_mut(s).enumerate().zip(oh) {
            if decays == 1 {
                row.iter_mut().for_each(|x| *x *= whole);
            } else {
                row.iter_mut().zip(&by_channel).for_each(|(x, d)| *x *= d);
            }
            for u in 0..updates {
                let kk = &k[(u * n_k_heads + kh) * s..][..s];
                let want = v[(u * n_v_heads + h) * value_dim + j];
                let d = (want - vec_dot(row, kk)) * beta[u * n_v_heads + h];
                vec_mad(row, kk, d);
            }
            *o = vec_dot(row, qh) * scale;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three updates over a value half the key's width, against the
    /// padded square state written out as `ggml_gated_delta_net` defines
    /// it: the decay once, before the first update, and the read once,
    /// after the last.
    #[test]
    fn a_product_decays_first_and_reads_last_and_padding_changes_nothing() {
        let (heads, s, d, updates) = (2usize, 8usize, 4usize, 3usize);
        let dims = DeltaDims {
            n_k_heads: heads,
            n_v_heads: heads,
            head_dim: s,
            map: HeadMap::Tiled,
        };
        let wave =
            |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * f).sin()).collect() };
        let start = wave(heads * d * s, 0.91);
        let (q, k) = (wave(heads * s, 0.37), wave(updates * heads * s, 0.53));
        let (v, beta) = (
            wave(updates * heads * d, 0.71),
            [0.2, 0.9, 0.5, 0.1, 0.7, 0.4],
        );
        let g = [-0.3f32, -0.05];

        let mut state = start.clone();
        let mut out = vec![0f32; heads * d];
        delta_product_step(
            dims, d, updates, &mut state, &q, &k, &v, &g, &beta, &mut out,
        );

        for h in 0..heads {
            let mut sq = vec![0f64; s * s];
            for (x, y) in sq.iter_mut().zip(&start[h * d * s..(h + 1) * d * s]) {
                *x = f64::from(*y) * f64::from(g[h]).exp();
            }
            for u in 0..updates {
                let key = &k[(u * heads + h) * s..][..s];
                for j in 0..s {
                    let want = if j < d {
                        v[(u * heads + h) * d + j]
                    } else {
                        0.0
                    };
                    let row = &mut sq[j * s..(j + 1) * s];
                    let seen: f64 = row.iter().zip(key).map(|(a, b)| a * f64::from(*b)).sum();
                    let step = (f64::from(want) - seen) * f64::from(beta[u * heads + h]);
                    for (a, b) in row.iter_mut().zip(key) {
                        *a += step * f64::from(*b);
                    }
                }
            }
            let query = &q[h * s..(h + 1) * s];
            for j in 0..s {
                let row = &sq[j * s..(j + 1) * s];
                let read: f64 = row.iter().zip(query).map(|(a, b)| a * f64::from(*b)).sum();
                let read = read / (s as f64).sqrt();
                if j < d {
                    assert!((read - f64::from(out[h * d + j])).abs() < 1e-5);
                } else {
                    assert_eq!(read, 0.0, "a padded row holds nothing");
                }
            }
        }
    }

    /// One decay for a whole head is that decay in every key channel, and
    /// two channels that decay apart are the KEY's: scaling channel `i` of
    /// the state is scaling channel `i` of what a query reads it with.
    #[test]
    fn a_decay_per_channel_is_over_the_keys() {
        let (heads, s) = (2usize, 4usize);
        let dims = DeltaDims {
            n_k_heads: heads,
            n_v_heads: heads,
            head_dim: s,
            map: HeadMap::Tiled,
        };
        let wave =
            |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * f).sin()).collect() };
        let start = wave(dims.state_len(), 0.91);
        let (q, k, v) = (
            wave(heads * s, 0.37),
            wave(heads * s, 0.53),
            wave(heads * s, 0.71),
        );
        let run = |g: &[f32], beta: &[f32], q: &[f32]| {
            let (mut state, mut out) = (start.clone(), vec![0f32; heads * s]);
            delta_step(dims, &mut state, q, &k, &v, g, beta, &mut out);
            (state, out)
        };
        let beta = [0.3, 0.8];
        let by_head = [-0.3f32, -0.05];
        let spread: Vec<f32> = by_head.iter().flat_map(|&g| [g; 4]).collect();
        assert_eq!(run(&by_head, &beta, &q), run(&spread, &beta, &q));

        let apart = wave(heads * s, 1.7);
        // Without an update the read is `S · (exp(g) * q)`.
        let (_, got) = run(&apart, &[0.0; 2], &q);
        let turned: Vec<f32> = q.iter().zip(&apart).map(|(q, g)| q * g.exp()).collect();
        let (_, want) = run(&[0.0; 2], &[0.0; 2], &turned);
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }

    /// The device step against this one at B=1, printed rather than
    /// asserted: run with `--nocapture`.
    ///
    /// This is the number the three losses in
    /// `1ebda4fc:docs/plans/gdn-resident-state.md` came down to, and it was
    /// never measured on its own -- only end to end, where it read as
    /// "the kernel is not better than six cores" without saying why.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
    fn device_delta_step_against_host_throughput() {
        use frink_metal::gdn::{DeltaShape, HeadMapKind};

        let (n_k, n_v, s) = (4usize, 48usize, 128usize);
        let dims = DeltaDims {
            n_k_heads: n_k,
            n_v_heads: n_v,
            head_dim: s,
            map: HeadMap::Tiled,
        };
        let shape = DeltaShape {
            n_k_heads: n_k,
            n_v_heads: n_v,
            head_dim: s,
            map: HeadMapKind::Tiled,
        };
        let mut seed = 11u32;
        let mut draw = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32 / 8388608.0 - 1.0) * scale
                })
                .collect()
        };
        let state0 = draw(dims.state_len(), 0.5);
        let q = draw(n_k * s, 1.0);
        let k = draw(n_k * s, 1.0);
        let v = draw(n_v * s, 1.0);
        let g: Vec<f32> = draw(n_v, 3.0).iter().map(|x| -x.abs()).collect();
        let beta: Vec<f32> = draw(n_v, 1.0).iter().map(|x| 0.5 + 0.25 * x).collect();
        let reps = 20;

        let mut host_state = state0.clone();
        let mut out = vec![0.0f32; n_v * s];
        delta_step(dims, &mut host_state, &q, &k, &v, &g, &beta, &mut out);
        let t = std::time::Instant::now();
        for _ in 0..reps {
            delta_step(dims, &mut host_state, &q, &k, &v, &g, &beta, &mut out);
        }
        let host_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;

        let mut device_state = state0.clone();
        frink_metal::gdn::launch_delta_step(shape, &mut device_state, &q, &k, &v, &g, &beta)
            .expect("warm");
        let t = std::time::Instant::now();
        for _ in 0..reps {
            frink_metal::gdn::launch_delta_step(shape, &mut device_state, &q, &k, &v, &g, &beta)
                .expect("the kernel launches");
        }
        let device_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        // The state is read and written once, which is the floor either
        // side is working against.
        let gb = 2.0 * dims.state_len() as f64 * 4.0 / 1e9;
        eprintln!(
            "one row, {n_v}x{s}: host {host_us:.0} us ({:.1} GB/s), device {device_us:.0} us \
             ({:.1} GB/s, uploads and readback included)",
            gb / (host_us / 1e6),
            gb / (device_us / 1e6),
        );
    }

    /// The device kernel IS this recurrence: same decay, same
    /// prediction, same beta-scaled error, same rank-one update, same
    /// scaled read-out, and the same state left behind. Run on the M2
    /// Pro; a kernel that disagreed would move a Bonsai token's logits
    /// without moving any test that does not launch it.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
    fn the_device_delta_step_matches_this_one() {
        use frink_metal::gdn::{DeltaShape, HeadMapKind};

        for (n_k, n_v, s, map, kind) in [
            (
                4usize,
                48usize,
                128usize,
                HeadMap::Tiled,
                HeadMapKind::Tiled,
            ),
            (4, 48, 128, HeadMap::Grouped, HeadMapKind::Grouped),
            (2, 2, 4, HeadMap::Tiled, HeadMapKind::Tiled),
        ] {
            let dims = DeltaDims {
                n_k_heads: n_k,
                n_v_heads: n_v,
                head_dim: s,
                map,
            };
            let mut seed = 12345u32;
            let mut draw = |n: usize, scale: f32| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((seed >> 8) as f32 / 8388608.0 - 1.0) * scale
                    })
                    .collect()
            };
            let state0 = draw(dims.state_len(), 0.5);
            let q = draw(n_k * s, 1.0);
            let k = draw(n_k * s, 1.0);
            let v = draw(n_v * s, 1.0);
            // The decay is `exp(g)`, so g is negative in a real layer.
            let g: Vec<f32> = draw(n_v, 1.0).iter().map(|x| -x.abs()).collect();
            let beta: Vec<f32> = draw(n_v, 1.0).iter().map(|x| 0.5 + 0.25 * x).collect();

            let mut host_state = state0.clone();
            let mut host_out = vec![0.0f32; n_v * s];
            delta_step(dims, &mut host_state, &q, &k, &v, &g, &beta, &mut host_out);

            let mut device_state = state0.clone();
            let shape = DeltaShape {
                n_k_heads: n_k,
                n_v_heads: n_v,
                head_dim: s,
                map: kind,
            };
            let device_out = frink_metal::gdn::launch_delta_step(
                shape,
                &mut device_state,
                &q,
                &k,
                &v,
                &g,
                &beta,
            )
            .expect("the kernel launches");

            let tol = 2e-4;
            for (i, (a, b)) in device_out.iter().zip(host_out.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= tol * b.abs().max(1.0),
                    "{n_v}x{s} {map:?} out[{i}]: device={a} host={b}"
                );
            }
            for (i, (a, b)) in device_state.iter().zip(host_state.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= tol * b.abs().max(1.0),
                    "{n_v}x{s} {map:?} state[{i}]: device={a} host={b}"
                );
            }
        }
    }

    /// What the recurrence achieves on this host, printed rather than
    /// asserted: run with `--nocapture`. Bonsai's shape is 48 value
    /// heads of 128, a 3.1 MB state per layer.
    ///
    /// It reads 36 GB/s of state on an M2 Pro, which is the memory
    /// floor for reading and writing that state once per row, not a
    /// missing vectorisation: rewriting the two passes as one read pass
    /// plus a streaming update -- algebraically exact, since
    /// `S_new . q` expands to `decay (S_old . q) + d (k . q)` -- moved
    /// it to 197 us from 175, because both passes already hit the same
    /// 512-byte row while it is hot in L1.
    ///
    /// What DOES move it is reading the state once per CHUNK of rows
    /// instead of once per row (`1ebda4fc:docs/plans/gdn-resident-state.md`).
    #[test]
    #[ignore = "a measurement, not an assertion; run with --nocapture"]
    fn delta_step_throughput_probe() {
        let dims = DeltaDims {
            n_k_heads: 4,
            n_v_heads: 48,
            head_dim: 128,
            map: HeadMap::Tiled,
        };
        let mut state = vec![0.01f32; dims.state_len()];
        let q: Vec<f32> = (0..4 * 128).map(|i| (i as f32 * 0.01).sin()).collect();
        let k = q.clone();
        let v: Vec<f32> = (0..48 * 128).map(|i| (i as f32 * 0.02).cos()).collect();
        let g = vec![-0.1f32; 48];
        let beta = vec![0.5f32; 48];
        let mut out = vec![0.0f32; 48 * 128];
        for _ in 0..8 {
            delta_step(dims, &mut state, &q, &k, &v, &g, &beta, &mut out);
        }
        let n = 200;
        let t = std::time::Instant::now();
        for _ in 0..n {
            delta_step(dims, &mut state, &q, &k, &v, &g, &beta, &mut out);
        }
        let per = t.elapsed().as_secs_f64() / n as f64;
        let flops = 48.0 * 2.0 * 2.0 * 128.0 * 128.0;
        let bytes = (dims.state_len() * 4 * 2) as f64;
        eprintln!(
            "delta_step {:.1} us/call, {:.1} GFLOP/s, {:.1} GB/s of state",
            per * 1e6,
            flops / per / 1e9,
            bytes / per / 1e9
        );
    }

    #[test]
    fn l2_normalize_clamps_the_divisor() {
        let mut v = [3.0f32, 4.0];
        l2_normalize(&mut v, 1e-6);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut z = [0.0f32, 0.0];
        l2_normalize(&mut z, 1e-6);
        assert_eq!(z, [0.0, 0.0]);
    }

    /// `[3, 4]` at `eps = 11`: `x / sqrt(25 + 11)`, where the clamped
    /// form divides by 11. And a zero head stays zero.
    #[test]
    fn the_delta_nets_norm_has_its_epsilon_inside_the_root() {
        let mut v = [3.0f32, 4.0];
        gdn_l2_norm(&mut v, 11.0);
        assert!(
            (v[0] - 0.5).abs() < 1e-6 && (v[1] - 4.0 / 6.0).abs() < 1e-6,
            "{v:?}"
        );
        let mut z = [0.0f32; 4];
        gdn_l2_norm(&mut z, 1e-6);
        assert_eq!(z, [0.0; 4]);
    }

    /// `ops.cpp:4710` adds `(ggml_float)(xi * xi)`: each square rounded
    /// to f32 before the double sum. Squaring in double instead moves
    /// this vector's normalised entries by one ulp, which `limite`'s
    /// exclusive self-attention (`limite.cpp:195`) carries into every
    /// head it touches.
    #[test]
    fn l2_normalize_rounds_each_square_to_f32_as_ggml_does() {
        let mut v = [
            f32::from_bits(0x3eb0_f069),
            f32::from_bits(0x3f52_5591),
            f32::from_bits(0x3ea9_2f0c),
        ];
        l2_normalize(&mut v, 0.0);
        // Worked in numpy f32, squares rounded; the double-squared form
        // gives [0.363_536_54, 0.864_299_4, 0.347_602_55].
        assert_eq!(v, [0.363_536_57, 0.864_299_54, 0.347_602_6]);
    }

    /// One head, `S = 1`: the scalar recurrence by hand.
    #[test]
    fn the_scalar_recurrence() {
        let dims = DeltaDims {
            n_k_heads: 1,
            n_v_heads: 1,
            head_dim: 1,
            map: HeadMap::Tiled,
        };
        let mut st = vec![2.0f32];
        let mut out = [0.0f32];
        // decay exp(0) = 1; pred = 2 * k(1) = 2; d = (v(5) - 2) * beta(0.5) = 1.5;
        // S = 2 + 1 * 1.5 = 3.5; o = 3.5 * q(1) * 1.
        delta_step(
            dims,
            &mut st,
            &[1.0],
            &[1.0],
            &[5.0],
            &[0.0],
            &[0.5],
            &mut out,
        );
        assert!((st[0] - 3.5).abs() < 1e-6 && (out[0] - 3.5).abs() < 1e-6);
    }

    /// Two K heads, four V heads: tiled reads `h % 2`, grouped `h / 2`.
    #[test]
    fn the_two_head_maps_differ_and_are_the_documented_ones() {
        assert_eq!(HeadMap::Tiled.k_head(3, 2, 4), 1);
        assert_eq!(HeadMap::Grouped.k_head(3, 2, 4), 1);
        assert_eq!(HeadMap::Tiled.k_head(1, 2, 4), 1);
        assert_eq!(HeadMap::Grouped.k_head(1, 2, 4), 0);
        let mk = |map| DeltaDims {
            n_k_heads: 2,
            n_v_heads: 4,
            head_dim: 1,
            map,
        };
        let (q, k) = ([1.0f32, 1.0], [1.0f32, 10.0]);
        let v = [1.0f32; 4];
        let mut out_t = [0.0f32; 4];
        let mut out_g = [0.0f32; 4];
        delta_step(
            mk(HeadMap::Tiled),
            &mut [0.0; 4],
            &q,
            &k,
            &v,
            &[0.0; 4],
            &[1.0; 4],
            &mut out_t,
        );
        delta_step(
            mk(HeadMap::Grouped),
            &mut [0.0; 4],
            &q,
            &k,
            &v,
            &[0.0; 4],
            &[1.0; 4],
            &mut out_g,
        );
        // S = k * v after one step (from zero): o = k * q.
        assert_eq!(out_t, [1.0, 10.0, 1.0, 10.0]);
        assert_eq!(out_g, [1.0, 1.0, 10.0, 10.0]);
    }
}
