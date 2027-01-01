//! The Inkling 2 layer and output (`inkling2.cpp:164-481`), one token
//! at a time.
//!
//! Each helper names the upstream lines it mirrors. Where ggml's order
//! of operations decides the bits (a scale applied as a multiply by the
//! reciprocal, a sum carried in double), the arithmetic is ggml's.

use frink_core::attention::AttnGraph;
use frink_core::matmul::{rms_norm, rms_scale, situ_and_mul, softcap_inplace};
use frink_core::weight_matrix::WeightMatrix;
use frink_core::{ggml_bf16, ggml_f32};
use frink_moe::selection::descending;

use super::{AttnInputs, Inkling2Engine, Inkling2Layer, Inkling2State, SlotState};
use crate::engine::Engine;
use crate::models::inkling2_loop::{LoopLayer, CTRL_FFN, CTRL_Q};

/// The eps of every weightless norm in the graph: the depth mix and the
/// loop controller (`:182,266`).
const MIX_EPS: f32 = 1e-6;

/// `ggml_rms_norm` with no weight.
pub(crate) fn rms_normalize(x: &[f32], eps: f32) -> Vec<f32> {
    let s = rms_scale(x, eps);
    x.iter().map(|v| v * s).collect()
}

/// Attention over depth (`mix`, `:174-206`): the weightless-normed
/// states `[b_{n-1}, ..., b_0, cur]`, scored against each of the
/// `queries` rows (`[n_queries, n_embd]`), softmaxed with scale
/// `1/sqrt(n_embd)`, and summed. Returns `[n_queries, n_embd]`.
///
/// Both products are F32 `ggml_mul_mat`s, rounded as the kernel ggml
/// picks for their shape ([`ggml_f32::mul_mat_col`]): the scores are
/// `mul_mat(states, queries)`, `[S, n_q]`, and the mix is
/// `mul_mat(scores, transpose(states))`, `[n_q, n_embd]`.
pub(crate) fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], n_embd: usize) -> Vec<f32> {
    let mut states: Vec<f32> = Vec::with_capacity((blocks.len() + 1) * n_embd);
    for b in blocks.iter().rev() {
        states.extend(rms_normalize(b, MIX_EPS));
    }
    states.extend(rms_normalize(cur, MIX_EPS));
    let n_s = states.len() / n_embd;
    let n_q = queries.len() / n_embd;
    let scale = 1.0 / (n_embd as f32).sqrt();
    // Row q of the softmaxed scores, `[n_q, S]`.
    let mut scores: Vec<f32> = Vec::with_capacity(n_q * n_s);
    for query in queries.chunks_exact(n_embd) {
        let mut p = ggml_f32::mul_mat_col(&states, n_embd, query, n_q);
        ggml_f32::soft_max(&mut p, scale);
        scores.extend(p);
    }
    // `transpose(states)` made contiguous: column e is channel e of
    // every state.
    let mut out = vec![0f32; n_q * n_embd];
    let mut col = vec![0f32; n_s];
    for e in 0..n_embd {
        for (s, c) in col.iter_mut().enumerate() {
            *c = states[s * n_embd + e];
        }
        let cell = ggml_f32::mul_mat_col(&scores, n_s, &col, n_embd);
        for (q, v) in cell.into_iter().enumerate() {
            out[q * n_embd + e] = v;
        }
    }
    out
}

/// `ggml_mul_mat(w, x)` for one token of a `batch`-token ubatch: an F32
/// or BF16 weight through the kernel ggml picks for that shape
/// ([`ggml_f32::mul_mat_col`], [`ggml_bf16::mul_mat_col`]); any other
/// through its own kernel.
pub(crate) fn f32_mul_mat(w: &WeightMatrix, x: &[f32], batch: usize) -> Vec<f32> {
    w.scaled_product(|w| match w {
        WeightMatrix::F32(t) => ggml_f32::mul_mat_col(&t.data, t.cols(), x, batch),
        WeightMatrix::Bf16(t) => ggml_bf16::mul_mat_col(&t.data, t.cols(), x, batch),
        _ => w.apply(x),
    })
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
            let window: Vec<f32> = (0..n_conv).map(|i| x(i, c)).collect();
            ggml_f32::scalar_loop_dot(&window, w)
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
    batch: usize,
) -> Vec<f32> {
    let mut gate = rms_normalize(cur, MIX_EPS);
    gate.extend(rms_normalize(message, MIX_EPS));
    let gate = f32_mul_mat(&loop_layer.down[ctrl], &gate, batch);
    let gain = f32_mul_mat(&loop_layer.gain[ctrl], &gate, batch);
    let forget = f32_mul_mat(&loop_layer.forget[ctrl], &gate, batch);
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

/// The routed experts (`:415-428`, `build_moe_ffn`): sigmoid gating,
/// The experts of the `k` largest scores, a tie to the lower one.
fn chosen(selection: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..selection.len()).collect();
    order.sort_by(|&a, &b| descending(selection[a], selection[b]));
    order.truncate(k);
    order
}

/// top-k on the gate plus `exp_probs_b`, weights normalised with an eps
/// of `1e-20` (`:57`) and scaled, experts summed in selection order.
fn moe(
    engine: &Inkling2Engine,
    layer: &Inkling2Layer,
    il: usize,
    x: &[f32],
    batch: usize,
) -> Vec<f32> {
    let hp = &engine.hp;
    let logits = f32_mul_mat(&layer.gate_inp, x, batch);
    let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
    let selection: Vec<f32> = match &layer.exp_probs_b {
        Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
        None => probs.clone(),
    };
    let order = chosen(&selection, hp.n_expert_used[il]);
    layer.routed.observe_if_watched(&order);
    let mut weights: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
    let sum = ggml_f32::vec_sum(&weights) + 1e-20;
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
        let gu = f32_mul_mat(&layer.gate_up[e], x, 1);
        let act = situ_and_mul(&gu[..n_ff], &gu[n_ff..], hp.situ_beta, hp.situ_linear_beta);
        let dn = f32_mul_mat(&layer.down[e], &act, 1);
        let y: Vec<f32> = dn.iter().map(|v| v * w).collect();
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
    step: Step,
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
            *input = control(input, message(CTRL_Q + j), lp, CTRL_Q + j, step.batch);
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
            Some(f32_mul_mat(k_conv_proj, &k_in, step.batch)),
            Some(f32_mul_mat(v_conv_proj, &v_in, step.batch)),
        ),
        AttnInputs::Sliding { .. } => (None, None),
    };
    let [k_hist, v_hist, attn_hist, ffn_hist] = &mut slot.conv;

    let mut q = f32_mul_mat(&layer.wq, &q_in, step.batch);
    let mut k = convolve(
        &f32_mul_mat(&layer.wk, &k_in, step.batch),
        &layer.k_conv,
        k_dyn.as_deref(),
        k_hist,
        hp.n_conv,
    );
    let mut v = convolve(
        &f32_mul_mat(&layer.wv, &v_in, step.batch),
        &layer.v_conv,
        v_dyn.as_deref(),
        v_hist,
        hp.n_conv,
    );
    let mut r = f32_mul_mat(&layer.rel, &q_in, step.batch);
    clip(&mut q, Some(&layer.q_clip), hd, hp.qk_clip);
    clip(&mut k, None, hd, hp.qk_clip);
    for row in v.chunks_exact_mut(hd) {
        let s = rms_scale(row, hp.rms_eps);
        row.iter_mut().for_each(|x| *x *= s);
    }
    clip(&mut r, Some(&layer.rel_clip), hp.n_rel, hp.rel_clip);
    if !is_swa {
        q.iter_mut().for_each(|x| *x *= step.tau);
        r.iter_mut().for_each(|x| *x *= step.tau);
    }
    let sinks = f32_mul_mat(&layer.sink_proj, &q_in, step.batch);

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
        let rh = &r[h * hp.n_rel..(h + 1) * hp.n_rel];
        // `mul_mat(pad(attn_rel_bias), Rcur)` (`:376`): the padded table
        // has `extent + 1` rows, and the heads are its columns.
        let sgemm = ggml_f32::takes_sgemm(extent + 1, n_head, hp.n_rel);
        let table: Vec<f32> = layer
            .rel_bias_rows
            .chunks_exact(hp.n_rel)
            .map(|row| {
                if sgemm {
                    ggml_f32::sgemm_dot(row, rh)
                } else {
                    ggml_f32::vec_dot(row, rh)
                }
            })
            .collect();
        for (t, b) in bias[h * seq_len..(h + 1) * seq_len].iter_mut().enumerate() {
            let dist = seq_len - 1 - t;
            *b = if dist < extent { table[dist] } else { 0.0 } - sinks[h];
        }
    }
    let window = is_swa.then_some(hp.n_swa);
    let zero_sinks = vec![0f32; n_head];
    let mut attn = super::attend::attend(
        &slot.k,
        &slot.v,
        &q,
        n_head,
        n_head_kv,
        hd,
        seq_len,
        window,
        &bias,
        &zero_sinks,
        step.graph,
    );
    let gate = f32_mul_mat(&layer.w_gate, &q_in, step.batch);
    for (a, g) in attn.iter_mut().zip(&gate) {
        *a *= sigmoid(*g);
    }
    let attn_out = convolve(
        &f32_mul_mat(&layer.wo, &attn, step.batch),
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
        x = control(&x, message(CTRL_FFN), lp, CTRL_FFN, step.batch);
    }
    let x = rms_norm(&x, &layer.ffn_norm, hp.rms_eps);
    let moe_out = moe(engine, layer, ip, &x, step.batch);
    let ffn = convolve(&moe_out, &layer.ffn_post_conv, None, ffn_hist, hp.n_conv);
    let l_out: Vec<f32> = ffn_inp.iter().zip(&ffn).map(|(a, b)| a + b).collect();
    l_out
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
    let mut logits = f32_mul_mat(&w.output, &x, 1);
    if engine.hp.final_softcap != 0.0 {
        softcap_inplace(&mut logits, engine.hp.final_softcap);
    }
    logits.truncate(engine.hp.n_vocab);
    logits
}

/// What one layer visit needs to know about the token besides its
/// activations: its log position scale, and how many tokens its ubatch
/// holds, which decides the kernel ggml multiplies a small F32 weight
/// with ([`f32_mul_mat`]: a prompt goes in as one ubatch, a decode
/// token alone).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Step {
    pub(crate) tau: f32,
    pub(crate) batch: usize,
    /// The attention graph of that ubatch.
    pub(crate) graph: AttnGraph,
}

/// llama.cpp's default `n_ubatch`: a longer prompt goes in as ubatches
/// of this many tokens, the last one shorter.
pub(crate) const N_UBATCH: usize = 512;

/// `tokens` as one ubatch from `start_pos`, at most [`N_UBATCH`] of them:
/// `inkling2`'s layer walk (`:470-481`), or the loop's
/// (`inkling2-loop.cpp:76-123`) when the engine has a core. The last
/// token's logits. A decode step is a ubatch of one.
///
/// On the device, when the request's state lives there (#746), it is one
/// batch, every product through the kernel ggml-metal takes for its rows.
/// On the host the tokens run one by one: a batch there changes only the
/// kernel the small F32 products take ([`Step::batch`]).
pub(crate) fn forward_ubatch(
    engine: &Inkling2Engine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut Inkling2State,
) -> Vec<f32> {
    let hp = &engine.hp;
    // Not to be sampled from: `Engine::failure` says why.
    let nothing = || vec![0.0; hp.n_vocab];
    if state.failed.is_some() || tokens.is_empty() {
        return nothing();
    }
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
    }
    debug_assert_eq!(start_pos, state.n_past, "positions are the cache's order");
    #[cfg(feature = "metal")]
    match super::metal::forward(engine, state, tokens) {
        Ok(Some(logits)) => {
            state.n_past += tokens.len();
            return logits;
        }
        Ok(None) => {}
        Err(why) => {
            state.failed = Some(crate::decoder::StepFailed::Device(why));
            return nothing();
        }
    }
    let batch = tokens.len();
    let mut last = Vec::new();
    for &token in tokens {
        let exec = super::walk::HostExec {
            engine,
            step: Step {
                tau: log_scale(state.n_past, hp.log_scale_floor, hp.log_scale_alpha),
                batch,
                graph: engine.attn_graph(batch),
            },
            slots: &mut state.slots,
            msgs: Vec::new(),
        };
        last = frink_core::par::decode_step(engine.widest_layer_macs(), || {
            super::walk::run_batch(engine, exec, &[token])
        });
        state.n_past += 1;
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A NaN of either sign is taken, so that it reaches the logits
    /// (#1205).
    ///
    /// Sabotage: rank by `total_cmp`; red.
    #[test]
    fn a_nan_among_the_scores_is_chosen() {
        for nan in [f32::NAN, -f32::NAN] {
            assert_eq!(chosen(&[0.5, 0.9, nan, 0.9], 3), [2, 1, 3]);
        }
    }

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
        let y = situ_and_mul(&[1000.0], &[1.0], 4.0, 25.0);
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
