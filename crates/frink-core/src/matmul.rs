use crate::tensor::Tensor;

mod gated;
use gated::{gelu_mul, silu_mul};

/// Row-major matmul: `a` is [m, k], `b_t` is [n, k] (i.e. already
/// transposed, which is how GGUF stores weight matrices for a `y = W x`
/// projection). Output is [m, n]. Parallelized over output rows with
/// rayon, matching the "each output row is independent" decomposition
/// used across llama.cpp / ggml's matmul kernels -- except for the
/// single-token decode case (`m == 1`, the common case for this path,
/// since `WeightMatrix::F32` is only used for small tensors like
/// embeddings/synthetic weights), where parallelizing over `m` would
/// give exactly one chunk regardless of thread count, i.e. no
/// parallelism at all no matter how large `n` is. That case instead
/// parallelizes over `n` (output features) directly, since `out` is
/// exactly `n` elements long when `m == 1` and needs no layout
/// transpose to do so.
pub fn matmul_f32(a: &Tensor, b_t: &Tensor) -> Tensor {
    matmul_summed_as(SumOrder::GgmlCpu, crate::ggml_f32::has_sgemm(), a, b_t)
}

/// [`matmul_f32`] for a product the host computes with Metal on, in place of
/// one of ggml-metal's f32 kernels.
pub(crate) fn matmul_f32_for_metal(a: &Tensor, b_t: &Tensor) -> Tensor {
    matmul_summed_as(SumOrder::GgmlMetal, crate::ggml_f32::has_sgemm(), a, b_t)
}

/// Whose order an f32 product's cells are summed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SumOrder {
    /// `ggml_mul_mat`'s on the CPU, which goes to `tinyBLAS` by the batch
    /// where the host's build has one ([`crate::ggml_f32::takes_sgemm`]).
    GgmlCpu,
    /// ggml-metal's f32 kernels multiply each row by itself, so a row's
    /// answer is the same in every batch: `vec_dot` always (#1184).
    GgmlMetal,
}

impl SumOrder {
    /// The dot of each cell of an `[k, m]` by `[k, n]` product, on a host
    /// that has an F32 `tinyBLAS` or not.
    fn dot(self, sgemm: bool, m: usize, n: usize, k: usize) -> fn(&[f32], &[f32]) -> f32 {
        match self {
            Self::GgmlCpu => crate::ggml_f32::mul_mat_dot_on(sgemm, m, n, k),
            Self::GgmlMetal => crate::ggml_f32::vec_dot,
        }
    }
}

fn matmul_summed_as(order: SumOrder, sgemm: bool, a: &Tensor, b_t: &Tensor) -> Tensor {
    let m = a.rows();
    let k = a.cols();
    let n = b_t.rows();
    assert_eq!(
        b_t.cols(),
        k,
        "matmul shape mismatch: a is [{m},{k}], b_t is [{},{}]",
        b_t.rows(),
        b_t.cols()
    );

    let mut out = vec![0f32; m * n];
    // The kernel `ggml_mul_mat` takes for this shape, in its own order of
    // sums (#918), resolved once. Both are several lanes wide: a plain
    // loop was 12% of a Bonsai-2-27B decode step on two 48 x 5120 F32
    // projections per layer.
    let dot = order.dot(sgemm, n, m, k);
    if m == 1 {
        let a_row = a.row(0);
        crate::par::items_mut(&mut out, 1, |col, out_val| {
            *out_val = dot(a_row, b_t.row(col));
        });
    } else {
        crate::par::chunks_mut(&mut out, n, 1, |row, out_row| {
            let a_row = a.row(row);
            for (col, out_val) in out_row.iter_mut().enumerate() {
                *out_val = dot(a_row, b_t.row(col));
            }
        });
    }

    Tensor::new(out, vec![m, n])
}

/// RMSNorm as used by LLaMA-family and DeepSeek/GLM/Kimi-family decoders:
/// x_normalized = x / sqrt(mean(x^2) + eps) * weight
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    let mut out = vec![0f32; x.len()];
    mul3_scale(x, weight, rms_scale(x, eps), &mut out);
    out
}

/// Per-head RMSNorm (Qwen3 / Gemma3 `attn_q_norm` / `attn_k_norm`):
/// `weight` has length `head_dim` and is reused for every head in
/// `x` (layout `[n_heads, head_dim]` row-major).
pub fn rms_norm_per_head(x: &[f32], weight: &[f32], head_dim: usize, eps: f32) -> Vec<f32> {
    assert_eq!(weight.len(), head_dim);
    assert_eq!(x.len() % head_dim, 0);
    let mut out = vec![0f32; x.len()];
    for (head, out_h) in x.chunks_exact(head_dim).zip(out.chunks_exact_mut(head_dim)) {
        mul3_scale(head, weight, rms_scale(head, eps), out_h);
    }
    out
}

/// `1 / sqrt(mean(x^2) + eps)` the way `ggml_compute_forward_rms_norm_f32`
/// (`ggml-cpu/ops.cpp`) computes it, bit for bit: each square in f32,
/// summed IN ORDER in f64, the mean rounded to f32, then `1.0f/sqrtf`.
///
/// The order is the point. ggml's loop is scalar (`ggml_float` is
/// double), so every libllama build gets the same bits, and the norm is
/// the input of the first activation quantizer of every layer. An f32
/// SIMD sum here differed from it in the last bit on 93-99% of
/// elements, and one ulp at an input that scales to `k + 0.5` flips a
/// quant: 78 flips in layer 0 alone on Llama-3.2-1B Q8_0 (#476). With
/// this, layer 0's Q/K/V are bit-identical to libllama's there and on
/// gpt-oss-20b.
///
/// Every RMS norm on the CPU goes through here, so there is one answer.
pub fn rms_scale(x: &[f32], eps: f32) -> f32 {
    debug_assert!(!x.is_empty(), "a norm over no elements");
    let mut sum = 0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let mean = (sum / x.len() as f64) as f32;
    1.0 / (mean + eps).sqrt()
}

#[inline]
fn mul3_scale(x: &[f32], w: &[f32], scale: f32, out: &mut [f32]) {
    // The SIMD arms go through raw pointers, so these hold in release.
    assert_eq!(x.len(), w.len());
    assert_eq!(x.len(), out.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: the feature is present and the lengths are equal.
            unsafe { mul3_scale_neon(x, w, scale, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the features are present and the lengths are equal.
            unsafe { mul3_scale_avx2(x, w, scale, out) };
            return;
        }
    }
    for ((o, &xv), &wv) in out.iter_mut().zip(x).zip(w) {
        *o = xv * scale * wv;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn mul3_scale_neon(x: &[f32], w: &[f32], scale: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = x.len();
    let vs = vdupq_n_f32(scale);
    let mut i = 0;
    while i + 4 <= n {
        let xv = vld1q_f32(x.as_ptr().add(i));
        let wv = vld1q_f32(w.as_ptr().add(i));
        vst1q_f32(out.as_mut_ptr().add(i), vmulq_f32(vmulq_f32(xv, vs), wv));
        i += 4;
    }
    while i < n {
        out[i] = x[i] * scale * w[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mul3_scale_avx2(x: &[f32], w: &[f32], scale: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let wv = _mm256_loadu_ps(w.as_ptr().add(i));
        _mm256_storeu_ps(
            out.as_mut_ptr().add(i),
            _mm256_mul_ps(_mm256_mul_ps(xv, vs), wv),
        );
        i += 8;
    }
    while i < n {
        out[i] = x[i] * scale * w[i];
        i += 1;
    }
}

/// Soft-cap used by Gemma 2+ attention / final logits:
/// `softcap * tanh(x / softcap)`.
pub fn softcap_inplace(x: &mut [f32], softcap: f32) {
    if softcap <= 0.0 {
        return;
    }
    let inv = 1.0 / softcap;
    let cap = |chunk: &mut [f32]| {
        for v in chunk.iter_mut() {
            *v = softcap * (*v * inv).tanh();
        }
    };
    // A final-logit cap runs over the whole vocabulary every decode
    // token (Gemma-2/3/4: 256k), and a scalar `tanh` loop over that is
    // a millisecond or more on one core. Each element is capped by the
    // same expression either way, so the split changes no value.
    const PAR_MIN: usize = 1 << 15;
    if x.len() >= PAR_MIN {
        use rayon::prelude::*;
        x.par_chunks_mut(PAR_MIN / 4).for_each(cap);
    } else {
        cap(x);
    }
}

/// GELU, the tanh formula in f32: what the Metal and CUDA kernels compute,
/// and ggml's own do. The CPU takes [`crate::ggml_gelu`]'s table instead.
pub fn gelu(x: f32) -> f32 {
    // HuggingFace / llama.cpp GELU tanh approx.
    const K: f32 = 0.797_884_6; // sqrt(2/pi)
    const C: f32 = 0.044_715;
    0.5 * x * (1.0 + (K * (x + C * x * x * x)).tanh())
}

/// Elementwise gated FFN combine: `gelu(gate) * up` (Gemma GeGLU), the
/// GELU looked up in ggml's f16 table ([`crate::ggml_gelu`], #969).
pub fn geglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    par_gated_chunks(gate, up, gelu_mul)
}

/// Threshold above which the elementwise FFN activations fork to Rayon.
/// Decode passes one row (`ffn_dim`, a few thousand elements) and would
/// only pay fork-join; prefill passes `batch × ffn_dim`, which on
/// Gemma-3-1B is 3.5 M elements per layer.
const GATED_PAR_MIN: usize = 1 << 15;

/// Run a gated-activation kernel over the whole pair, forked to Rayon
/// past [`GATED_PAR_MIN`].
///
/// Prefill ran these serially on the calling thread while every other
/// core sat in the FFN's fork-join: on Gemma-3-1B CPU `pp512`, `tanhf`
/// under `geglu` was 10.7% of *all* non-idle samples in the process and
/// 3682 of its 3688 samples were on the main thread alone.
///
/// `f` takes slices rather than one element, so the kernel can hold a
/// vector register across a run instead of being called per lane.
/// Chunking stays bit-exact for the same reason it always was — no
/// reduction, each output element depends only on its own inputs — and
/// the chunk length is a multiple of 16, so it never splits a 4- or
/// 8-lane group and the vector arms cannot see a boundary either.
#[inline]
fn par_gated_chunks<F>(gate: &[f32], up: &[f32], f: F) -> Vec<f32>
where
    F: Fn(&[f32], &[f32], &mut [f32]) + Sync + Send,
{
    let n = gate.len();
    let mut out = vec![0f32; n];
    if n < GATED_PAR_MIN {
        f(gate, up, &mut out);
        return out;
    }
    // Cache-line-aligned chunks so no two tasks share a 64-byte line.
    let chunk = (n.div_ceil(crate::par::num_threads() * 4)).next_multiple_of(16);
    crate::par::chunks_mut(&mut out, chunk, 1, |c, o| {
        let start = c * chunk;
        let end = start + o.len();
        f(&gate[start..end], &up[start..end], o);
    });
    out
}

/// Plain (non-RMS) LayerNorm -- ggml's `LLM_NORM` (as opposed to
/// `LLM_NORM_RMS`, what [`rms_norm`] implements): subtract the mean,
/// divide by the standard deviation, then apply an elementwise
/// affine `* weight + bias`. GLM-5.2's real DSA lightning indexer
/// normalizes its compressed key through exactly this
/// (`indexer_k_norm` carries both a `weight` *and* a `bias` GGUF
/// tensor -- confirmed against llama.cpp PR #23346/#25407's real
/// `create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight"|"bias", i),
/// ...)` calls and the `build_norm(indexer_k, ..., LLM_NORM, il)` call
/// site, `LLM_NORM` being ggml's plain-LayerNorm op, distinct from
/// every other norm in this codebase so far, which are all RMSNorm).
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len(), bias.len());
    let mut out = crate::ggml_f32::norm(x, eps);
    for ((o, w), b) in out.iter_mut().zip(weight).zip(bias) {
        *o = *o * w + b;
    }
    out
}

/// SiLU / swish activation: x * sigmoid(x). Used by the SwiGLU-style
/// gated MLP and MoE expert feed-forward blocks in this family of models.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Elementwise gated FFN combine: silu(gate) * up, the standard SwiGLU
/// pairing used inside both dense and MoE-expert feed-forward blocks.
///
/// [`silu`] is the cancellation-free `x / (1 + exp(-x))` form, and the
/// kernel changes only *which* exponential runs, from a scalar libm
/// `expf` per element to four or eight lanes at a time. Every SwiGLU
/// model on the CPU rows goes through here — TinyLlama, SmolLM2, Qwen,
/// Mistral, Llama — not just the Gemma family that named the todo.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    par_gated_chunks(gate, up, silu_mul)
}

/// ReLU, the gate nonlinearity of [`reglu`].
pub fn relu(x: f32) -> f32 {
    x.max(0.0)
}

/// Elementwise gated FFN combine: `relu(gate) * up`.
///
/// This is how the generic decoder spells llama.cpp's **ungated**
/// `LLM_FFN_RELU_SQR` FFN (`down(relu(up(x))^2)`, `arcee.cpp:123-128`,
/// `LLM_FFN_SEQ` with a null gate): the loader aliases `gate` to the
/// same `up` matrix, and `relu(x) * x` is `relu(x)^2` exactly -- `x*x`
/// for `x >= 0`, and `0 * x` for `x < 0`, which is a zero of one sign
/// or the other and vanishes in the down-projection's sum. Keeping it a
/// GLU form means every gated path (routed, placed, batched, slotted)
/// serves it with no branch; the two dense hot paths skip the aliased
/// matmul through `GluAct::ungated`.
///
/// No SIMD arm: `max` and a multiply auto-vectorise, and the relu forms
/// have no exponential to amortise.
pub fn reglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    par_gated_chunks(gate, up, |g, u, o| {
        for ((o, g), u) in o.iter_mut().zip(g).zip(u) {
            *o = relu(*g) * u;
        }
    })
}

/// The `situ` gated activation of Inkling 2 and Kimi K3
/// (`llama-graph.cpp:2803-2817`): `beta*tanh(gate/beta)*sigmoid(gate) *
/// lb*tanh(up/lb)`, each scale a multiply by the reciprocal as `ggml_scale`
/// applies it. An `lb` of 0 or less leaves `up` as it is.
pub fn situ(gate: f32, up: f32, beta: f32, lb: f32) -> f32 {
    let act = ((gate * (1.0 / beta)).tanh() * beta) * (1.0 / (1.0 + (-gate).exp()));
    let up = if lb > 0.0 {
        (up * (1.0 / lb)).tanh() * lb
    } else {
        up
    };
    act * up
}

/// [`situ`] of two rows.
pub fn situ_and_mul(gate: &[f32], up: &[f32], beta: f32, lb: f32) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    let pairs = gate.iter().zip(up);
    pairs.map(|(&g, &u)| situ(g, u, beta, lb)).collect()
}

#[cfg(test)]
mod tests {
    /// The vocabulary-sized cap is split across threads; every element
    /// must still be exactly `sc * tanh(x / sc)`, the scalar expression.
    #[test]
    fn a_vocabulary_sized_softcap_equals_the_scalar_expression() {
        let sc = 30.0f32;
        let raw: Vec<f32> = (0..262_144)
            .map(|i| ((i as f32) * 0.37).sin() * 80.0)
            .collect();
        let mut got = raw.clone();
        softcap_inplace(&mut got, sc);
        for (g, r) in got.iter().zip(&raw) {
            assert_eq!(g.to_bits(), (sc * (r * (1.0 / sc)).tanh()).to_bits());
        }
    }

    use super::*;

    #[test]
    fn layer_norm_zero_mean_unit_var_input_is_unchanged_by_weight_one_bias_zero() {
        // A hand-picked vector with mean 0 and population variance 1:
        // [-1, 1] has mean 0, var = ((1)+(1))/2 = 1.
        let x = vec![-1.0, 1.0];
        let weight = vec![1.0, 1.0];
        let bias = vec![0.0, 0.0];
        let out = layer_norm(&x, &weight, &bias, 0.0);
        assert!((out[0] - (-1.0)).abs() < 1e-4);
        assert!((out[1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn layer_norm_applies_affine_weight_and_bias_after_normalizing() {
        let x = vec![-1.0, 1.0];
        let weight = vec![2.0, 3.0];
        let bias = vec![10.0, -10.0];
        let out = layer_norm(&x, &weight, &bias, 0.0);
        // normalized = [-1, 1] (same as above), then * weight + bias:
        assert!((out[0] - (-2.0 + 10.0)).abs() < 1e-4);
        assert!((out[1] - (3.0 - 10.0)).abs() < 1e-4);
    }

    #[test]
    fn layer_norm_constant_input_is_zero_before_bias() {
        // Zero variance input: every normalized value must be exactly 0
        // (mean-subtracted, so all zero) regardless of eps, then affine.
        let x = vec![5.0, 5.0, 5.0];
        let weight = vec![1.0, 1.0, 1.0];
        let bias = vec![0.25, 0.25, 0.25];
        let out = layer_norm(&x, &weight, &bias, 1e-5);
        for v in out {
            assert!((v - 0.25).abs() < 1e-4);
        }
    }

    #[test]
    fn matmul_identity_returns_input() {
        // a = [[1,2],[3,4]], b_t = identity transposed = identity
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let identity = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);
        let out = matmul_f32(&a, &identity);
        assert_eq!(out.data, vec![1.0, 2.0, 3.0, 4.0]);
    }

    /// In place of ggml-metal's f32 kernels a row's answer does not depend
    /// on the batch, on a host with an F32 `tinyBLAS` too (a CPU without
    /// i8mm, as the M1), where ggml's CPU sums a batch otherwise.
    ///
    /// Sabotage: in `SumOrder::dot`, give `GgmlMetal` the CPU's arm; red on
    /// every host.
    #[test]
    fn a_product_for_metal_is_each_row_alone() {
        let (rows, cols, batch) = (8, 64, 8);
        let values = |n: usize, by: f32| (0..n).map(|i| (i as f32 * by).sin()).collect();
        let w = Tensor::new(values(rows * cols, 0.37), vec![rows, cols]);
        let x = Tensor::new(values(batch * cols, 0.23), vec![batch, cols]);
        for sgemm in [false, true] {
            let run = |order| {
                let whole = matmul_summed_as(order, sgemm, &x, &w).data;
                let alone: Vec<f32> = (0..batch)
                    .map(|b| Tensor::new(x.row(b).to_vec(), vec![1, cols]))
                    .flat_map(|row| matmul_summed_as(order, sgemm, &row, &w).data)
                    .collect();
                (whole, alone)
            };
            let (whole, alone) = run(SumOrder::GgmlMetal);
            assert_eq!(whole, alone);
            let (whole, alone) = run(SumOrder::GgmlCpu);
            assert_eq!(whole != alone, sgemm, "tinyBLAS {sgemm}");
        }
    }

    #[test]
    fn matmul_known_values() {
        // a = [1, 2, 3] (1x3), b_t = [[1,1,1]] (1x3) => dot = 6
        let a = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]);
        let b_t = Tensor::new(vec![1.0, 1.0, 1.0], vec![1, 3]);
        let out = matmul_f32(&a, &b_t);
        assert_eq!(out.shape, vec![1, 1]);
        assert_eq!(out.data[0], 6.0);
    }

    #[test]
    fn matmul_single_row_batch_matches_sequential_dot_products() {
        // m=1 exercises the dedicated single-token-decode path
        // (parallelized over n, not m) -- check it against a plain
        // sequential dot product per output column, not just m=1/n=1.
        let a = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]);
        let b_t = Tensor::new(
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0],
            vec![4, 3],
        );
        let out = matmul_f32(&a, &b_t);
        assert_eq!(out.shape, vec![1, 4]);
        assert_eq!(out.data, vec![1.0, 2.0, 6.0, 2.0]);
    }

    #[test]
    fn rms_norm_unit_weight_preserves_direction() {
        let x = vec![3.0, 4.0];
        let w = vec![1.0, 1.0];
        let out = rms_norm(&x, &w, 1e-6);
        // ratio between components should be preserved
        assert!((out[0] / out[1] - 3.0 / 4.0).abs() < 1e-4);
    }

    /// Expected bits are `ggml_rms_norm`'s at the pin (libggml-cpu on an
    /// M2, one thread), not a re-derivation. `1e8 + 1` is `1e8` in f32,
    /// so a single-precision sum of these squares loses all 63 ones and
    /// lands on a scale 0x3a51b717; ggml's f64 sum keeps them (#476).
    #[test]
    fn rms_scale_is_ggmls_f64_ordered_sum() {
        let mut x = vec![1.0f32; 64];
        x[0] = 1e4;
        let scale = rms_scale(&x, 1e-5);
        assert_eq!(scale.to_bits(), 0x3a51_b713);
        let f32_sum: f32 = x.iter().map(|v| v * v).sum();
        assert_ne!(
            (1.0 / (f32_sum / 64.0 + 1e-5).sqrt()).to_bits(),
            scale.to_bits()
        );
        let y = rms_norm(&x, &[1.0; 64], 1e-5);
        assert_eq!((y[0].to_bits(), y[1].to_bits()), (0x40ff_fffb, 0x3a51_b713));
    }

    /// The same, on a 2048-wide row with no structure to it: the first
    /// four outputs of `ggml_rms_norm` at the pin, eps 1e-6.
    #[test]
    fn rms_norm_matches_ggml_on_a_hidden_sized_row() {
        let x: Vec<f32> = (0..2048)
            .map(|i| ((i * 7919) % 2003) as f32 / 1000.0 - 1.0)
            .collect();
        let y = rms_norm(&x, &vec![1.0; 2048], 1e-6);
        let got: Vec<u32> = y[..4].iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, [0xbfdd_3007, 0x3fc9_47dd, 0x3fb4_b5d5, 0x3fa0_23cb]);
        let per_head = rms_norm_per_head(&x, &vec![1.0; 2048], 2048, 1e-6);
        assert_eq!(per_head, y);
    }

    #[test]
    fn silu_is_zero_at_zero_and_monotonic_ish() {
        assert!((silu(0.0)).abs() < 1e-6);
        assert!(silu(5.0) > silu(1.0));
    }

    // Golden values independently computed in Python from the same
    // formula transcribed from Kimi K3's real `SituAndMul` source
    // (`beta*tanh(gate/beta)*sigmoid(gate) * linear_beta*tanh(up/linear_beta)`),
    // using its real config values (`activation_situ_beta`=4.0,
    // `activation_situ_linear_beta`=25.0).
    #[test]
    fn situ_and_mul_matches_independent_python_reference() {
        let cases = [
            (0.0f32, 0.0f32, 0.0f32),
            (2.0, -3.0, -4.861_066_3),
            (-1.5, 10.0, -2.483_860_7),
        ];
        for (gate, up, expected) in cases {
            let got = situ_and_mul(&[gate], &[up], 4.0, 25.0)[0];
            assert!(
                (got - expected).abs() < 1e-4,
                "situ({gate},{up}): rust={got} python={expected}"
            );
        }
    }
}
