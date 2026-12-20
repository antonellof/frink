//! The ops a gated delta-net layer (Qwen3.5, Qwen3-Next) chains between
//! its matvecs, and the output gate Qwen3.5's attention layers carry in
//! `wq` (#720). Each is one dispatch of a [`Batch`], over every position
//! of the batch; the conv and the delta rule walk the positions in
//! order inside the shader, since each reads the state the one before
//! it wrote.
//!
//! The scalar twins are in `tests.rs`; `frink-core`'s seam tests hold
//! the same ops to `frink_core::gdn` and `frink_core::mamba2`.

use super::{per_value, words, Batch, DeviceBuf, Op};
use crate::runtime::grid;
use crate::shaders::{GDN_CONV, GDN_DELTA, GDN_GATES, GDN_MAX_HEAD_DIM, GDN_MAX_TAPS, Q_GATE};

/// The delta rule's geometry: `n_k` key heads and `n_v` value heads, all
/// `head_dim` wide, V head `h` reading key head `h % n_k` or, when
/// `grouped`, `h / (n_v / n_k)` (`frink_core::gdn::HeadMap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaShape {
    pub n_k: usize,
    pub n_v: usize,
    pub head_dim: usize,
    pub grouped: bool,
}

impl DeltaShape {
    /// The conv's channels, `q | k | v`.
    pub fn conv_dim(self) -> usize {
        (2 * self.n_k + self.n_v) * self.head_dim
    }

    /// The state's floats, `[n_v][head_dim][head_dim]`.
    pub fn state_len(self) -> usize {
        self.n_v * self.head_dim * self.head_dim
    }
}

impl Batch<'_> {
    /// The causal conv of width `d_conv` over `width` channels, then
    /// SiLU, for every position in order: `x` is `[positions][width]`,
    /// `state` holds the `d_conv - 1` previous inputs from word 0 (read
    /// and shifted) and takes the outputs from word `out_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv(
        &mut self,
        taps: DeviceBuf,
        x: DeviceBuf,
        state: DeviceBuf,
        out_off: usize,
        width: usize,
        d_conv: usize,
    ) {
        assert!(
            (2..=GDN_MAX_TAPS).contains(&d_conv),
            "a conv of {d_conv} taps"
        );
        let p = self.positions;
        assert!(out_off >= (d_conv - 1) * width, "outputs over the state");
        self.ops.push(Op::Shader {
            shader: GDN_CONV,
            views: [
                (taps, 0, width * d_conv),
                (x, 0, width * p),
                (state, 0, out_off + width * p),
            ],
            push: words(&[width as u32, d_conv as u32, p as u32, out_off as u32]),
            grid: per_value(width),
            depth: 1,
        });
    }

    /// The two gates in place over `logits`, beta from word 0 and alpha
    /// from word `alpha_off`, each `[positions][n_v]`: `sigmoid(beta)`
    /// and `softplus(alpha + dt_bias) * a`.
    pub fn gdn_gates(
        &mut self,
        dt_bias: DeviceBuf,
        a: DeviceBuf,
        logits: DeviceBuf,
        n_v: usize,
        alpha_off: usize,
    ) {
        let total = n_v * self.positions;
        assert!(alpha_off >= total, "alpha over beta");
        self.ops.push(Op::Shader {
            shader: GDN_GATES,
            views: [
                (dt_bias, 0, n_v),
                (a, 0, n_v),
                (logits, 0, alpha_off + total),
            ],
            push: words(&[n_v as u32, total as u32, alpha_off as u32]),
            grid: per_value(total),
            depth: 1,
        });
    }

    /// The delta rule with the l2 norms of q and k, for every position
    /// in order. `gates` holds beta from word 0 and g from word `g_off`
    /// ([`Self::gdn_gates`]'s output), `x` the conv outputs
    /// `[positions][q | k | v]` from its word offset (a storage offset:
    /// [`crate::runtime::Runtime::align_f32`]), and `state` the delta
    /// state from word 0
    /// (read and written) and the outputs, `[positions][n_v][head_dim]`,
    /// from word `o_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_delta(
        &mut self,
        gates: DeviceBuf,
        g_off: usize,
        x: (DeviceBuf, usize),
        state: DeviceBuf,
        o_off: usize,
        s: DeltaShape,
        eps: f32,
    ) {
        assert!(
            s.head_dim >= 1 && s.head_dim <= GDN_MAX_HEAD_DIM,
            "a head of {}",
            s.head_dim
        );
        assert!(
            s.n_k > 0 && s.n_v.is_multiple_of(s.n_k),
            "{} value heads over {} key heads",
            s.n_v,
            s.n_k
        );
        let p = self.positions;
        let (nv, hd) = (s.n_v * p, s.n_v * s.head_dim * p);
        assert!(g_off >= nv && o_off >= s.state_len(), "overlapping views");
        self.ops.push(Op::Shader {
            shader: GDN_DELTA,
            views: [
                (gates, 0, g_off + nv),
                (x.0, x.1, s.conv_dim() * p),
                (state, 0, o_off + hd),
            ],
            push: words(&[
                s.n_k as u32,
                s.n_v as u32,
                s.head_dim as u32,
                p as u32,
                g_off as u32,
                o_off as u32,
                s.grouped as u32,
                eps.to_bits(),
            ]),
            grid: grid(s.n_v),
            depth: 1,
        });
    }

    /// `wq`'s double-width output, `[positions][n_heads][2 head_dim]`
    /// with each head's query then its gate, split into `q` and `gate`,
    /// each `[positions][n_heads * head_dim]`.
    pub fn q_gate_split(
        &mut self,
        fused: DeviceBuf,
        q: DeviceBuf,
        gate: DeviceBuf,
        n_heads: usize,
        head_dim: usize,
    ) {
        let width = n_heads * head_dim;
        let total = width * self.positions;
        self.ops.push(Op::Shader {
            shader: Q_GATE,
            views: [(fused, 0, 2 * total), (q, 0, total), (gate, 0, total)],
            push: words(&[total as u32, width as u32, head_dim as u32, 0]),
            grid: per_value(total),
            depth: 1,
        });
    }

    /// `out = attn * sigmoid(gate)` over `n` values per position.
    pub fn q_gate_apply(&mut self, gate: DeviceBuf, attn: DeviceBuf, out: DeviceBuf, n: usize) {
        let total = n * self.positions;
        self.ops.push(Op::Shader {
            shader: Q_GATE,
            views: [(gate, 0, total), (attn, 0, total), (out, 0, total)],
            push: words(&[total as u32, n as u32, 1, 1]),
            grid: per_value(total),
            depth: 1,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::tests::{pseudo_random, runtime};
    use crate::runtime::Runtime;

    fn upload(rt: &mut Runtime, data: &[f32]) -> DeviceBuf {
        let b = rt.alloc_f32(data.len()).unwrap();
        rt.write_f32(b, 0, data).unwrap();
        b
    }

    fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol * w.abs().max(1.0),
                "{what}[{i}]: gpu {g} vs twin {w}"
            );
        }
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// `frink_core::mamba2::conv_step` then SiLU, a position at a time:
    /// the window oldest first, the newest input last, then shifted.
    fn conv_twin(
        state: &mut [f32],
        taps: &[f32],
        d_conv: usize,
        x: &[f32],
        width: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks(width) {
            for c in 0..width {
                let t = &taps[c * d_conv..(c + 1) * d_conv];
                let mut acc = 0.0f32;
                for (i, tap) in t.iter().enumerate().take(d_conv - 1) {
                    acc += state[i * width + c] * tap;
                }
                acc += row[c] * t[d_conv - 1];
                out.push(silu(acc));
            }
            state.copy_within(width.., 0);
            state[(d_conv - 2) * width..].copy_from_slice(row);
        }
        out
    }

    /// Several positions through the conv: each output is the CPU's
    /// sum, and the state left behind is the last `d_conv - 1` inputs,
    /// bit for bit. A width past one workgroup, and the widest conv the
    /// shader holds.
    #[test]
    fn gpu_gdn_conv_matches_its_twin_over_positions() {
        let Some(mut rt) = runtime() else { return };
        for (width, d_conv, positions) in [(200usize, 4usize, 5usize), (70, GDN_MAX_TAPS, 3)] {
            let taps = pseudo_random(11 + d_conv as u64, width * d_conv);
            let x = pseudo_random(12, positions * width);
            let mut state = pseudo_random(13, (d_conv - 1) * width);
            let out_off = rt.align_f32(state.len());
            let (tb, xb) = (upload(&mut rt, &taps), upload(&mut rt, &x));
            let sb = rt.alloc_f32(out_off + positions * width).unwrap();
            rt.write_f32(sb, 0, &state).unwrap();
            let mut batch = Batch::for_positions(positions);
            batch.gdn_conv(tb, xb, sb, out_off, width, d_conv);
            rt.submit_batch(&batch).unwrap();
            let want = conv_twin(&mut state, &taps, d_conv, &x, width);
            close(
                &format!("conv {width}x{d_conv}"),
                &rt.read_f32(sb, out_off, positions * width).unwrap(),
                &want,
                1e-5,
            );
            assert_eq!(
                rt.read_f32(sb, 0, state.len()).unwrap(),
                state,
                "the shifted window is the inputs themselves"
            );
        }
    }

    /// The gates over logits that reach both arms of the softplus.
    #[test]
    fn gpu_gdn_gates_match_their_twin() {
        let Some(mut rt) = runtime() else { return };
        let (n_v, positions) = (6usize, 3usize);
        let total = n_v * positions;
        let beta: Vec<f32> = pseudo_random(21, total).iter().map(|v| v * 8.0).collect();
        let alpha: Vec<f32> = (0..total).map(|i| i as f32 * 2.5 - 12.0).collect();
        let dt = pseudo_random(22, n_v);
        let a: Vec<f32> = pseudo_random(23, n_v)
            .iter()
            .map(|v| -1.0 - v.abs())
            .collect();
        let alpha_off = rt.align_f32(total);
        let lb = rt.alloc_f32(alpha_off + total).unwrap();
        rt.write_f32(lb, 0, &beta).unwrap();
        rt.write_f32(lb, alpha_off, &alpha).unwrap();
        let (db, ab) = (upload(&mut rt, &dt), upload(&mut rt, &a));
        let mut batch = Batch::for_positions(positions);
        batch.gdn_gates(db, ab, lb, n_v, alpha_off);
        rt.submit_batch(&batch).unwrap();
        let sig: Vec<f32> = beta.iter().map(|b| 1.0 / (1.0 + (-b).exp())).collect();
        let g: Vec<f32> = (0..total)
            .map(|i| {
                let x = alpha[i] + dt[i % n_v];
                let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                sp * a[i % n_v]
            })
            .collect();
        close("beta", &rt.read_f32(lb, 0, total).unwrap(), &sig, 1e-6);
        close("g", &rt.read_f32(lb, alpha_off, total).unwrap(), &g, 1e-5);
    }

    /// `frink_core::gdn`: the l2 norms (`gdn_l2_norm`), then
    /// `delta_step` a position at a time, sums in order.
    fn delta_twin(
        s: DeltaShape,
        state: &mut [f32],
        x: &[f32],
        beta: &[f32],
        g: &[f32],
        eps: f32,
    ) -> Vec<f32> {
        let (n, kd) = (s.head_dim, s.n_k * s.head_dim);
        let l2 = |v: &[f32]| -> Vec<f32> {
            let sum: f64 = v.iter().map(|x| (*x as f64) * (*x as f64)).sum();
            let n = v.len() as f32;
            let rms = 1.0 / (sum as f32 / n + eps / n).sqrt();
            v.iter().map(|x| x * rms * (1.0 / n.sqrt())).collect()
        };
        let mut out = Vec::new();
        for (b, row) in x.chunks(s.conv_dim()).enumerate() {
            for h in 0..s.n_v {
                let kh = if s.grouped {
                    h / (s.n_v / s.n_k)
                } else {
                    h % s.n_k
                };
                let q = l2(&row[kh * n..(kh + 1) * n]);
                let k = l2(&row[kd + kh * n..kd + (kh + 1) * n]);
                let v = &row[2 * kd + h * n..2 * kd + (h + 1) * n];
                let decay = g[b * s.n_v + h].exp();
                let st = &mut state[h * n * n..(h + 1) * n * n];
                for j in 0..n {
                    let r = &mut st[j * n..(j + 1) * n];
                    let mut pred = 0.0f32;
                    for i in 0..n {
                        r[i] *= decay;
                        pred += r[i] * k[i];
                    }
                    let d = (v[j] - pred) * beta[b * s.n_v + h];
                    let mut o = 0.0f32;
                    for i in 0..n {
                        r[i] += k[i] * d;
                        o += r[i] * q[i];
                    }
                    out.push(o / (n as f32).sqrt());
                }
            }
        }
        out
    }

    /// Both head maps, a head wider than a workgroup and one narrower,
    /// over several positions: the outputs and the state left behind.
    /// `eps` is large, so that a norm clamped by it instead of holding it
    /// inside the root is another answer.
    #[test]
    fn gpu_gdn_delta_matches_its_twin_for_both_head_maps() {
        let Some(mut rt) = runtime() else { return };
        let eps = 0.5f32;
        for (head_dim, grouped) in [(128usize, false), (128, true), (5, false)] {
            let s = DeltaShape {
                n_k: 2,
                n_v: 4,
                head_dim,
                grouped,
            };
            let positions = 3;
            let x = pseudo_random(31 + head_dim as u64, positions * s.conv_dim());
            let mut state: Vec<f32> = pseudo_random(32, s.state_len())
                .iter()
                .map(|v| v * 0.1)
                .collect();
            let nv = s.n_v * positions;
            let beta: Vec<f32> = pseudo_random(33, nv)
                .iter()
                .map(|v| 0.5 + 0.4 * v)
                .collect();
            let g: Vec<f32> = pseudo_random(34, nv).iter().map(|v| -v.abs()).collect();
            let g_off = rt.align_f32(nv);
            let gb = rt.alloc_f32(g_off + nv).unwrap();
            rt.write_f32(gb, 0, &beta).unwrap();
            rt.write_f32(gb, g_off, &g).unwrap();
            let xb = upload(&mut rt, &x);
            let o_off = rt.align_f32(s.state_len());
            let sb = rt.alloc_f32(o_off + nv * head_dim).unwrap();
            rt.write_f32(sb, 0, &state).unwrap();
            let mut batch = Batch::for_positions(positions);
            batch.gdn_delta(gb, g_off, (xb, 0), sb, o_off, s, eps);
            rt.submit_batch(&batch).unwrap();
            let want = delta_twin(s, &mut state, &x, &beta, &g, eps);
            let what = format!("head {head_dim} grouped {grouped}");
            close(
                &format!("{what}: out"),
                &rt.read_f32(sb, o_off, nv * head_dim).unwrap(),
                &want,
                1e-4,
            );
            close(
                &format!("{what}: state"),
                &rt.read_f32(sb, 0, s.state_len()).unwrap(),
                &state,
                1e-4,
            );
        }
    }

    /// The split is a copy, bit for bit; the gate is the CPU's sigmoid.
    #[test]
    fn gpu_q_gate_splits_and_applies_as_the_cpu_does() {
        let Some(mut rt) = runtime() else { return };
        let (n_heads, hd, positions) = (3usize, 8usize, 2usize);
        let width = n_heads * hd;
        let fused = pseudo_random(41, 2 * width * positions);
        let fb = upload(&mut rt, &fused);
        let (qb, gb) = (
            rt.alloc_f32(width * positions).unwrap(),
            rt.alloc_f32(width * positions).unwrap(),
        );
        let attn = pseudo_random(42, width * positions);
        let ab = upload(&mut rt, &attn);
        let out = rt.alloc_f32(width * positions).unwrap();
        let mut batch = Batch::for_positions(positions);
        batch.q_gate_split(fb, qb, gb, n_heads, hd);
        batch.q_gate_apply(gb, ab, out, width);
        rt.submit_batch(&batch).unwrap();
        let (mut q, mut gate) = (Vec::new(), Vec::new());
        for row in fused.chunks(2 * width) {
            for h in 0..n_heads {
                q.extend_from_slice(&row[h * 2 * hd..h * 2 * hd + hd]);
                gate.extend_from_slice(&row[h * 2 * hd + hd..(h + 1) * 2 * hd]);
            }
        }
        assert_eq!(rt.read_f32(qb, 0, q.len()).unwrap(), q, "query");
        assert_eq!(rt.read_f32(gb, 0, gate.len()).unwrap(), gate, "gate");
        let want: Vec<f32> = attn
            .iter()
            .zip(&gate)
            .map(|(a, g)| a * (1.0 / (1.0 + (-g).exp())))
            .collect();
        close(
            "gated",
            &rt.read_f32(out, 0, want.len()).unwrap(),
            &want,
            1e-6,
        );
    }
}
