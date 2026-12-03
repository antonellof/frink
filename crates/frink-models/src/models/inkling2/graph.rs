//! The Inkling 2 layer and output (`inkling2.cpp:164-481`), one token
//! at a time.
//!
//! Each helper names the upstream lines it mirrors. Where ggml's order
//! of operations decides the bits (a scale applied as a multiply by the
//! reciprocal, a sum carried in double), the arithmetic is ggml's.

use frink_core::attention::causal_gqa_attention_biased;
use frink_core::matmul::{rms_norm, rms_scale, softcap_inplace};

use super::{AttnInputs, Inkling2Engine, Inkling2Layer, Inkling2State, SlotState};
use crate::models::inkling2_loop::{LoopLayer, CTRL_FFN, CTRL_Q};

/// The eps of every weightless norm in the graph: the depth mix and the
/// loop controller (`:182,266`).
const MIX_EPS: f32 = 1e-6;

/// `ggml_rms_norm` with no weight.
pub(crate) fn rms_normalize(x: &[f32], eps: f32) -> Vec<f32> {
    let s = rms_scale(x, eps);
    x.iter().map(|v| v * s).collect()
}

/// `ggml_vec_dot_f32` over a short row: f32 products summed in double
/// (its scalar tail, which is all of a row shorter than one SIMD step).
fn dot_f64(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| f64::from(x * y)).sum::<f64>() as f32
}

/// `ggml_soft_max_ext(x, NULL, scale, 0)` over one row
/// (`ggml-cpu/ops.cpp`): the max of the scaled row, `exp` summed in
/// double, each term scaled by the reciprocal of the sum.
fn soft_max_scaled(x: &mut [f32], scale: f32) {
    let mut max = f32::NEG_INFINITY;
    for v in x.iter_mut() {
        *v *= scale;
        max = max.max(*v);
    }
    let mut sum = 0f64;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += f64::from(*v);
    }
    let inv = (1.0 / sum) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Attention over depth (`mix`, `:174-206`): the weightless-normed
/// states `[b_{n-1}, ..., b_0, cur]`, scored against each of the
/// `queries` rows (`[n_queries, n_embd]`), softmaxed with scale
/// `1/sqrt(n_embd)`, and summed. Returns `[n_queries, n_embd]`.
pub(crate) fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], n_embd: usize) -> Vec<f32> {
    let mut states: Vec<Vec<f32>> = blocks
        .iter()
        .rev()
        .map(|b| rms_normalize(b, MIX_EPS))
        .collect();
    states.push(rms_normalize(cur, MIX_EPS));
    let scale = 1.0 / (n_embd as f32).sqrt();
    let mut out = Vec::with_capacity(queries.len());
    for query in queries.chunks_exact(n_embd) {
        let mut p: Vec<f32> = states.iter().map(|s| dot_f64(s, query)).collect();
        soft_max_scaled(&mut p, scale);
        // `mul_mat(scores, transpose(states))`: one dot over the states
        // per output channel.
        out.extend((0..n_embd).map(|e| {
            states
                .iter()
                .zip(&p)
                .map(|(s, &w)| f64::from(w * s[e]))
                .sum::<f64>() as f32
        }));
    }
    out
}

/// `clip` (`:164-172`): each `width`-wide row times its optional
/// per-channel scale, then shrunk to an L2 norm of at most `threshold`
/// as `l2_norm(x, threshold) * threshold` computes it.
pub(crate) fn clip(x: &mut [f32], scale: Option<&[f32]>, width: usize, threshold: f32) {
    if let Some(scale) = scale {
        for (v, s) in x.iter_mut().zip(scale) {
            *v *= s;
        }
    }
    for row in x.chunks_exact_mut(width) {
        let sum: f64 = row.iter().map(|&v| f64::from(v * v)).sum();
        let inv = 1.0 / (sum as f32).sqrt().max(threshold);
        for v in row.iter_mut() {
            *v = (*v * inv) * threshold;
        }
    }
}

/// `convolve` (`:208-260`): the causal short convolution of one token's
/// `cur` over the last `n_conv - 1` inputs held in `hist`, plus, on a
/// full layer, input-dependent taps per head, plus the residual, scaled
/// by `1/sqrt(k*n_conv + 1)`. `weight` is `[channels, n_conv]`;
/// `dynamic` is `[n_heads, n_conv]`, lag 0 the current input.
pub(crate) fn convolve(
    cur: &[f32],
    weight: &[f32],
    dynamic: Option<&[f32]>,
    hist: &mut [f32],
    n_conv: usize,
) -> Vec<f32> {
    let c_len = cur.len();
    let h = n_conv - 1;
    debug_assert_eq!(hist.len(), h * c_len);
    debug_assert_eq!(weight.len(), n_conv * c_len);
    // The window of channel `c`: `hist` oldest first, then `cur`.
    let x = |i: usize, c: usize| if i < h { hist[i * c_len + c] } else { cur[c] };
    // `ggml_ssm_conv`: a float accumulator over the taps in order.
    let mut out: Vec<f32> = (0..c_len)
        .map(|c| {
            let w = &weight[c * n_conv..(c + 1) * n_conv];
            let mut acc = 0f32;
            for (i, &tap) in w.iter().enumerate() {
                acc += x(i, c) * tap;
            }
            acc
        })
        .collect();
    if let Some(dynamic) = dynamic {
        let n_heads = dynamic.len() / n_conv;
        let per_head = c_len / n_heads;
        // One `ggml_add` per lag, in lag order (`:243-253`).
        for lag in 0..n_conv {
            for (c, o) in out.iter_mut().enumerate() {
                *o += x(n_conv - 1 - lag, c) * dynamic[(c / per_head) * n_conv + lag];
            }
        }
    }
    // The state keeps the last `n_conv - 1` inputs (`:233`).
    if h > 0 {
        hist.copy_within(c_len.., 0);
        hist[(h - 1) * c_len..].copy_from_slice(cur);
    }
    let k = if dynamic.is_some() { 2 } else { 1 };
    let scale = 1.0 / ((k * n_conv + 1) as f32).sqrt();
    for (o, c) in out.iter_mut().zip(cur) {
        *o = (c + *o) * scale;
    }
    out
}

/// `control` (`:262-273`): `(1 - forget)*cur + gain*message`, both gates
/// read off `[norm(cur); norm(message)]` through the rank bottleneck.
pub(crate) fn control(
    cur: &[f32],
    message: &[f32],
    loop_layer: &LoopLayer,
    ctrl: usize,
) -> Vec<f32> {
    let mut gate = rms_normalize(cur, MIX_EPS);
    gate.extend(rms_normalize(message, MIX_EPS));
    let gate = loop_layer.down[ctrl].apply(&gate);
    let gain = loop_layer.gain[ctrl].apply(&gate);
    let forget = loop_layer.forget[ctrl].apply(&gate);
    cur.iter()
        .zip(message)
        .zip(gain.iter().zip(&forget))
        .map(|((&c, &m), (&g, &f))| (c - f.tanh() * c) + g.tanh() * m)
        .collect()
}

/// `1 + alpha*log(max(1, (pos + 1)/floor))` (`:289-293`).
pub(crate) fn log_scale(pos: usize, floor: u32, alpha: f32) -> f32 {
    let t = (pos as f32 + 1.0) * (1.0 / floor as f32);
    t.max(1.0).ln() * alpha + 1.0
}

/// `ggml_sigmoid`.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The `situ` gated activation (`llama-graph.cpp:2683-2697`):
/// `beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)`, each scale a
/// multiply by the reciprocal as `ggml_scale` applies it.
pub(crate) fn situ(gate: &[f32], up: &[f32], beta: f32, lb: f32) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let act = ((g * (1.0 / beta)).tanh() * beta) * sigmoid(g);
            let up = if lb > 0.0 {
                (u * (1.0 / lb)).tanh() * lb
            } else {
                u
            };
            act * up
        })
        .collect()
}

/// The routed experts (`:415-428`, `build_moe_ffn`): sigmoid gating,
/// top-k on the gate plus `exp_probs_b`, weights normalised with an eps
/// of `1e-20` (`:57`) and scaled, experts summed in selection order.
fn moe(engine: &Inkling2Engine, layer: &Inkling2Layer, il: usize, x: &[f32]) -> Vec<f32> {
    let hp = &engine.hp;
    let probs: Vec<f32> = layer
        .gate_inp
        .apply(x)
        .iter()
        .map(|&v| sigmoid(v))
        .collect();
    let selection: Vec<f32> = match &layer.exp_probs_b {
        Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
        None => probs.clone(),
    };
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| selection[b].total_cmp(&selection[a]));
    order.truncate(hp.n_expert_used[il]);
    let mut weights: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
    let sum = weights.iter().map(|&w| f64::from(w)).sum::<f64>() as f32 + 1e-20;
    for w in weights.iter_mut() {
        *w /= sum;
    }
    let scale = hp.expert_weights_scale;
    if scale != 0.0 && scale != 1.0 {
        for w in weights.iter_mut() {
            *w *= scale;
        }
    }
    let n_ff = hp.n_ff_exp[il];
    let mut out: Option<Vec<f32>> = None;
    for (&e, &w) in order.iter().zip(&weights) {
        let gu = layer.gate_up[e].apply(x);
        let act = situ(&gu[..n_ff], &gu[n_ff..], hp.situ_beta, hp.situ_linear_beta);
        let y: Vec<f32> = layer.down[e].apply(&act).iter().map(|v| v * w).collect();
        match out.as_mut() {
            None => out = Some(y),
            Some(acc) => acc.iter_mut().zip(&y).for_each(|(a, b)| *a += b),
        }
    }
    out.expect("at least one expert is used (checked at load)")
}

/// One layer visit (`build_layer`, `:298-438`): cache slot `slot` runs
/// physical layer `ip`, and `messages` (`[4, n_embd]`) with its
/// controllers are mixed into its inputs on a looped pass.
pub(crate) fn layer(
    engine: &Inkling2Engine,
    slot: &mut SlotState,
    ip: usize,
    cur: Vec<f32>,
    blocks: &mut Vec<Vec<f32>>,
    tau: f32,
    looped: Option<(&[f32], &LoopLayer)>,
) -> Vec<f32> {
    let hp = &engine.hp;
    let layer = &engine.weights.layers[ip];
    let n_embd = hp.n_embd;
    let is_swa = hp.is_swa[ip];
    let n_head = hp.n_head[ip];
    let n_head_kv = hp.n_head_kv[ip];
    let hd = hp.head_dim(ip);
    let message = |ctrl: usize| -> &[f32] {
        let (m, _) = looped.expect("only a looped pass reads a message");
        &m[ctrl * n_embd..(ctrl + 1) * n_embd]
    };

    // The attention inputs: one mix on a sliding layer, three on a full one.
    let mut inputs: [Vec<f32>; 3] = match &layer.attn_res_query {
        Some(query) => {
            let mixed = mix(blocks, &cur, query, n_embd);
            std::array::from_fn(|j| {
                let col = if is_swa { 0 } else { j };
                mixed[col * n_embd..(col + 1) * n_embd].to_vec()
            })
        }
        None => [cur.clone(), cur.clone(), cur.clone()],
    };
    if let Some((_, lp)) = looped {
        for (j, input) in inputs.iter_mut().enumerate() {
            *input = control(input, message(CTRL_Q + j), lp, CTRL_Q + j);
        }
    }
    let (q_in, k_in, v_in) = match &layer.inputs {
        AttnInputs::Sliding { attn_norm } if looped.is_some() => (
            rms_norm(&inputs[0], attn_norm, hp.rms_eps),
            rms_norm(&inputs[1], attn_norm, hp.rms_eps),
            rms_norm(&inputs[2], attn_norm, hp.rms_eps),
        ),
        AttnInputs::Sliding { attn_norm } => {
            let n = rms_norm(&inputs[0], attn_norm, hp.rms_eps);
            (n.clone(), n.clone(), n)
        }
        AttnInputs::Full {
            q_norm,
            k_norm,
            v_norm,
            ..
        } => (
            rms_norm(&inputs[0], q_norm, hp.rms_eps),
            rms_norm(&inputs[1], k_norm, hp.rms_eps),
            rms_norm(&inputs[2], v_norm, hp.rms_eps),
        ),
    };
    let (k_dyn, v_dyn) = match &layer.inputs {
        AttnInputs::Full {
            k_conv_proj,
            v_conv_proj,
            ..
        } => (
            Some(k_conv_proj.apply(&k_in)),
            Some(v_conv_proj.apply(&v_in)),
        ),
        AttnInputs::Sliding { .. } => (None, None),
    };
    let [k_hist, v_hist, attn_hist, ffn_hist] = &mut slot.conv;

    let mut q = layer.wq.apply(&q_in);
    let mut k = convolve(
        &layer.wk.apply(&k_in),
        &layer.k_conv,
        k_dyn.as_deref(),
        k_hist,
        hp.n_conv,
    );
    let mut v = convolve(
        &layer.wv.apply(&v_in),
        &layer.v_conv,
        v_dyn.as_deref(),
        v_hist,
        hp.n_conv,
    );
    let mut r = layer.rel.apply(&q_in);
    clip(&mut q, Some(&layer.q_clip), hd, hp.qk_clip);
    clip(&mut k, None, hd, hp.qk_clip);
    for row in v.chunks_exact_mut(hd) {
        let s = rms_scale(row, hp.rms_eps);
        row.iter_mut().for_each(|x| *x *= s);
    }
    clip(&mut r, Some(&layer.rel_clip), hp.n_rel, hp.rel_clip);
    if !is_swa {
        q.iter_mut().for_each(|x| *x *= tau);
        r.iter_mut().for_each(|x| *x *= tau);
    }
    let sinks = layer.sink_proj.apply(&q_in);

    slot.k.push(&k);
    slot.v.push(&v);
    let seq_len = match &slot.k {
        super::KvRowsVec::F32(rows) => rows.len(),
        super::KvRowsVec::F16(rows) => rows.len(),
    } / (n_head_kv * hd);
    // The bias of every key, per head: the bucket is the distance, or
    // the zero row past the extent (`llama-kv-cache.cpp:2145-2156`), and
    // the sink logit comes off every cell (`:376-379`).
    let extent = hp.extent(ip);
    let mut bias = vec![0f32; n_head * seq_len];
    for h in 0..n_head {
        let table = layer.rel_bias.apply(&r[h * hp.n_rel..(h + 1) * hp.n_rel]);
        for (t, b) in bias[h * seq_len..(h + 1) * seq_len].iter_mut().enumerate() {
            let dist = seq_len - 1 - t;
            *b = if dist < extent { table[dist] } else { 0.0 } - sinks[h];
        }
    }
    let window = is_swa.then_some(hp.n_swa);
    let zero_sinks = vec![0f32; n_head];
    let mut attn = causal_gqa_attention_biased(
        &q,
        slot.k.rows(),
        slot.v.rows(),
        n_head,
        n_head_kv,
        hd,
        seq_len,
        window,
        &bias,
        Some(&zero_sinks),
    );
    let gate = layer.w_gate.apply(&q_in);
    for (a, g) in attn.iter_mut().zip(&gate) {
        *a *= sigmoid(*g);
    }
    let attn_out = convolve(
        &layer.wo.apply(&attn),
        &layer.attn_post_conv,
        None,
        attn_hist,
        hp.n_conv,
    );

    // The first layer of each block starts a new residual stream
    // (`:397-403`).
    let ffn_inp = if ip.is_multiple_of(hp.attn_res_block) {
        blocks.push(cur);
        attn_out
    } else {
        cur.iter().zip(&attn_out).map(|(a, b)| a + b).collect()
    };

    let mut x = mix(blocks, &ffn_inp, &layer.ffn_res_query, n_embd);
    if let Some((_, lp)) = looped {
        x = control(&x, message(CTRL_FFN), lp, CTRL_FFN);
    }
    let x = rms_norm(&x, &layer.ffn_norm, hp.rms_eps);
    let ffn = convolve(
        &moe(engine, layer, ip, &x),
        &layer.ffn_post_conv,
        None,
        ffn_hist,
        hp.n_conv,
    );
    ffn_inp.iter().zip(&ffn).map(|(a, b)| a + b).collect()
}

/// The token embedding through `token_embd_norm` (`:282-287`).
pub(crate) fn embed(engine: &Inkling2Engine, token_id: usize) -> Vec<f32> {
    let row = engine.weights.tok_embd.dequant_row(token_id);
    rms_norm(&row, &engine.weights.tok_norm, engine.hp.rms_eps)
}

/// The output (`:440-468`): a last depth mix, the final norm, the head,
/// the softcap, and the padded vocabulary dropped.
pub(crate) fn output(engine: &Inkling2Engine, cur: &[f32], blocks: &[Vec<f32>]) -> Vec<f32> {
    let w = &engine.weights;
    let x = mix(blocks, cur, &w.output_res_query, engine.hp.n_embd);
    let x = rms_norm(&x, &w.output_norm, engine.hp.rms_eps);
    let mut logits = w.output.apply(&x);
    if engine.hp.final_softcap != 0.0 {
        softcap_inplace(&mut logits, engine.hp.final_softcap);
    }
    logits.truncate(engine.hp.n_vocab);
    logits
}

/// One decode step: `inkling2`'s layer walk (`:470-481`), or the loop's
/// (`inkling2-loop.cpp:76-123`) when the engine has a core.
pub(crate) fn forward_token(
    engine: &Inkling2Engine,
    token_id: usize,
    pos: usize,
    state: &mut Inkling2State,
) -> Vec<f32> {
    assert!(
        token_id < engine.hp.n_vocab,
        "token {token_id} is outside the {}-token vocabulary",
        engine.hp.n_vocab
    );
    debug_assert_eq!(pos, state.n_past, "positions are the cache's own order");
    let tau = log_scale(pos, engine.hp.log_scale_floor, engine.hp.log_scale_alpha);
    let cur = embed(engine, token_id);
    let mut blocks = Vec::new();
    let cur = match &engine.core {
        None => {
            let mut cur = cur;
            for (il, slot) in state.slots.iter_mut().enumerate() {
                cur = layer(engine, slot, il, cur, &mut blocks, tau, None);
            }
            cur
        }
        Some(core) => core.walk(engine, &mut state.slots, cur, &mut blocks, tau),
    };
    state.n_past += 1;
    output(engine, &cur, &blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `clip` shrinks a row longer than the threshold to it exactly and
    /// leaves a shorter one alone: `x * t / max(|x|, t)`.
    #[test]
    fn clip_bounds_the_row_norm_and_spares_short_rows() {
        let mut x = vec![3.0, 4.0, 0.3, 0.4];
        clip(&mut x, None, 2, 1.0);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
        assert!((x[2] - 0.3).abs() < 1e-6 && (x[3] - 0.4).abs() < 1e-6);
    }

    /// The conv reads its history oldest first, puts the newest input
    /// on the last tap, keeps the last `n_conv - 1` inputs, and adds the
    /// residual under `1/sqrt(n_conv + 1)`.
    #[test]
    fn convolve_taps_the_window_in_order_and_shifts_the_state() {
        let n_conv = 3;
        let weight = vec![1.0, 10.0, 100.0];
        let mut hist = vec![2.0, 3.0];
        let out = convolve(&[5.0], &weight, None, &mut hist, n_conv);
        let want = (5.0 + (2.0 + 30.0 + 500.0)) / 2.0;
        assert!((out[0] - want).abs() < 1e-4, "{} vs {want}", out[0]);
        assert_eq!(hist, vec![3.0, 5.0]);
    }

    /// Dynamic taps are per head and lag 0 is the CURRENT input.
    #[test]
    fn dynamic_taps_are_per_head_with_lag_zero_on_the_current_input() {
        let n_conv = 2;
        let weight = vec![0.0; 4];
        let mut hist = vec![1.0, 2.0];
        // Head 0 weighs lag 0 by 1, head 1 lag 1 by 1.
        let dynamic = [1.0, 0.0, 0.0, 1.0];
        let out = convolve(&[7.0, 9.0], &weight, Some(&dynamic), &mut hist, n_conv);
        let scale = 1.0 / 5f32.sqrt();
        assert!((out[0] - (7.0 + 7.0) * scale).abs() < 1e-5);
        assert!((out[1] - (9.0 + 2.0) * scale).abs() < 1e-5);
    }

    /// The depth mix of a single state is that state normed, and the
    /// last state is the current one (a query that only matches `cur`
    /// returns `norm(cur)`).
    #[test]
    fn mix_of_one_state_is_its_norm_and_cur_is_last() {
        let cur = vec![1.0, 2.0, 3.0, 4.0];
        let q = vec![0.0; 4];
        let got = mix(&[], &cur, &q, 4);
        let want = rms_normalize(&cur, MIX_EPS);
        assert_eq!(got, want);
        let block = vec![-1.0, -2.0, -3.0, -4.0];
        let q = vec![100.0, 100.0, 100.0, 100.0];
        let got = mix(&[block], &cur, &q, 4);
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4));
    }

    /// `situ` is not SiLU: at a large gate it saturates at `beta`.
    #[test]
    fn situ_saturates_at_beta() {
        let y = situ(&[1000.0], &[1.0], 4.0, 25.0);
        let want = 4.0 * (25.0 * (1.0f32 / 25.0).tanh());
        assert!((y[0] - want).abs() < 1e-4, "{} vs {want}", y[0]);
    }

    #[test]
    fn log_scale_is_one_inside_the_floor() {
        assert_eq!(log_scale(0, 8192, 0.1), 1.0);
        assert_eq!(log_scale(8190, 8192, 0.1), 1.0);
        let at = log_scale(8192 * 4 - 1, 8192, 0.1);
        assert!((at - (1.0 + 0.1 * 4f32.ln())).abs() < 1e-6);
    }
}
