use crate::attention::Score;
use half::f16;

use super::*;

/// xorshift64*, so the tests need no dependency and replay exactly.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A value in `±[0, scale)`, the range attention values live in.
    fn f32_in(&mut self, scale: f32) -> f32 {
        let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        (2.0 * u - 1.0) * scale
    }

    fn row16(&mut self, n: usize, scale: f32) -> Vec<f16> {
        (0..n).map(|_| f16::from_f32(self.f32_in(scale))).collect()
    }

    fn row32(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32_in(scale)).collect()
    }
}

/// 4096 as f16: its square, 2^24, is where adding 1 in f32 is lost.
const BIG: f32 = 4096.0;

/// A K and Q row of `n` zeros with `k[i] * q[i]` set to `p` for each
/// `(i, p)`: `p` is `±2^24` (K = ±4096, Q = 4096) or 1.
fn products(n: usize, at: &[(usize, f32)]) -> (Vec<f16>, Vec<f32>) {
    let (mut k, mut q) = (vec![f16::ZERO; n], vec![0f32; n]);
    for &(i, p) in at {
        let (a, b) = if p.abs() == BIG * BIG {
            (BIG * p.signum(), BIG)
        } else {
            (p, 1.0)
        };
        (k[i], q[i]) = (f16::from_f32(a), b);
    }
    (k, q)
}

const NEON: F16Ops = F16Ops {
    form: F16Form::Chunked4,
};
const AVX: F16Ops = F16Ops {
    form: F16Form::Avx { fused: true },
};

/// `ggml_vec_dot_f32`'s register tree on NEON: lane 0 of register 0
/// holds 2^24, of register 2 holds 1 and of register 1 holds -2^24.
/// ggml adds register 2 into 0 first (`2^24 + 1` rounds back to 2^24)
/// and register 1 after, so the dot is 0; the AVX form adds `r0 + r1`
/// first and keeps the 1.
#[test]
fn each_form_closes_its_registers_in_ggmls_order() {
    let (k, q) = products(16, &[(0, BIG * BIG), (4, -BIG * BIG), (8, 1.0)]);
    assert_eq!(NEON.dot(&k, &q), 0.0);
    let (k, q) = products(32, &[(0, BIG * BIG), (8, -BIG * BIG), (16, 1.0)]);
    assert_eq!(AVX.dot(&k, &q), 1.0);
}

/// The AVX close: `lo + hi`, then lanes 2 and 3 onto 0 and 1, then 1
/// onto 0. Lanes 0, 1, 2 holding 2^24, -2^24, 1 give `(2^24 + 1) -
/// 2^24 = 0`; summing adjacent pairs first would give 1.
#[test]
fn the_avx_dot_closes_its_lanes_like_movehl_and_movehdup() {
    let (k, q) = products(8, &[(0, BIG * BIG), (1, -BIG * BIG), (2, 1.0)]);
    assert_eq!(AVX.dot(&k, &q), 0.0);
}

/// After the 32-element steps, AVX's 8-element steps fold into register
/// 0, so the 1 at element 32 meets register 0's 2^24 and is lost before
/// register 1's -2^24 arrives.
#[test]
fn the_avx_dot_folds_its_short_steps_into_register_zero() {
    let (k, q) = products(40, &[(0, BIG * BIG), (8, -BIG * BIG), (32, 1.0)]);
    assert_eq!(AVX.dot(&k, &q), 0.0);
}

/// `ggml_vec_dot_f16_f32` on NEON sums its 64-element chunks in f64:
/// 2^24, then 1, then -2^24 keeps the 1, where an f32 running sum
/// would drop it.
#[test]
fn the_neon_dot_sums_its_chunks_in_f64() {
    let (k, q) = products(192, &[(0, BIG * BIG), (64, 1.0), (128, -BIG * BIG)]);
    assert_eq!(NEON.dot(&k, &q), 1.0);
}

/// Inside a chunk, `ggml_vec_dot_f32`'s leftovers past the last
/// 16-element step are added to the f32 sum: two 1s after 2^24 are
/// both lost, where an f64 tail (the AVX form's) keeps them.
#[test]
fn the_neon_dot_adds_its_leftovers_in_f32() {
    let (k, q) = products(18, &[(0, BIG * BIG), (16, 1.0), (17, 1.0)]);
    assert_eq!(NEON.dot(&k, &q), BIG * BIG);
    let (k, q) = products(10, &[(0, BIG * BIG), (8, 1.0), (9, 1.0)]);
    assert_eq!(AVX.dot(&k, &q), BIG * BIG + 2.0);
}

/// Every form is still the dot product, at the widths heads come in.
#[test]
fn every_form_is_the_dot_product() {
    let mut rng = Rng(7);
    for n in [7usize, 64, 80, 103, 128, 256] {
        let (k, q) = (rng.row16(n, 4.0), rng.row32(n, 4.0));
        let exact: f64 = k.iter().zip(&q).map(|(a, b)| a.to_f64() * *b as f64).sum();
        for form in [
            F16Form::Chunked4,
            F16Form::Avx { fused: true },
            F16Form::Avx { fused: false },
            F16Form::Sse3,
            F16Form::Scalar,
        ] {
            let got = F16Ops::emulated(form).dot(&k, &q) as f64;
            assert!(
                (got - exact).abs() < 1e-4 * exact.abs().max(1.0),
                "{form:?}, n {n}: {got} vs {exact}"
            );
        }
    }
}

/// `VKQ32` is f32: ten thousand steps of 2^-8 onto 1 land on 40.0625
/// exactly, where an f16 accumulator (`VKQ16`, before the pin) stops
/// at 32, past which a step is under half its ulp.
#[test]
fn the_accumulator_is_f32() {
    let ops = F16Ops::host();
    let mut y = vec![1f32; 8];
    let x = vec![f16::ONE; 8];
    for _ in 0..10_000 {
        ops.mad(&mut y, &x, 1.0 / 256.0);
    }
    assert!(y.iter().all(|&v| v == 40.0625), "{y:?}");
}

/// A head with one visible key returns that key's V row, whatever the
/// score: the softmax of one logit is 1. With a sink the weight is the
/// sigmoid of the score against the sink.
#[test]
fn one_key_returns_its_value_and_a_sink_takes_its_share() {
    let ops = F16Ops::host();
    let mut rng = Rng(11);
    let (q, k, v) = (rng.row32(64, 1.0), rng.row16(64, 1.0), rng.row16(64, 1.0));
    let mut head = F16Head::new(64);
    head.visit(ops, &q, 0.125, None, &k, &v, 0.0);
    let mut out = vec![0f32; 64];
    head.finish(ops, &mut out, None);
    for (o, v) in out.iter().zip(&v) {
        assert_eq!(*o, v.to_f32());
    }

    // A sink above the key's score (the max moves) and one below it.
    let s = ops.dot(&k, &q) * 0.125;
    for gap in [1.0f32, -1.0] {
        let mut head = F16Head::new(64);
        head.visit(ops, &q, 0.125, None, &k, &v, 0.0);
        head.finish(ops, &mut out, Some(s + gap));
        let w = 1.0 / (1.0 + gap.exp());
        for (o, v) in out.iter().zip(&v) {
            assert!(
                (o - v.to_f32() * w).abs() <= 1e-6 * v.to_f32().abs().max(1e-3),
                "sink {gap} above the score"
            );
        }
    }
}

#[test]
fn the_threshold_is_ggmls_tile() {
    assert!(takes_f16_one_chunk(1));
    assert!(takes_f16_one_chunk(63));
    assert!(!takes_f16_one_chunk(64));
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// One head of libllama's layer 0, cached from the oracle: the pin's
/// `libllama` (`ee467158`, CPU, arm64 Apple build of
/// `tools/oracle/llama_build.sh`) on Qwen3-1.7B Q8_0 (Qwen's own GGUF),
/// a 37-token prompt, query head 11 over KV head 5, head width 128 (two
/// of `ggml_vec_dot_f16_f32`'s 64-element chunks). `frink parity
/// --dump-tensors` wrote the tensors; little-endian, in order: `Qcur-0`
/// after RoPE (f32), `Kcur-0` after RoPE and `Vcur-0` as the f16 cache
/// holds them, then `kqv_out-0` (f32), 37 rows of 128 each.
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
const QWEN3_HEAD: &[u8] = include_bytes!("qwen3_1p7b_q8_layer0_head11_37tok.bin");

/// llama.cpp's one-chunk CPU flash attention, bit for bit: the 37
/// prefill queries of one head over its f16 cache, through the public
/// row kernel, each seeing up to 37 keys. The `VKQ16` form this
/// replaced parted from the pin's libllama once a query saw more than
/// a handful of keys (#722). The reference ran on Apple's libm
/// (`expf`), so only a host on the same libm can promise the bits.
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
#[test]
fn one_chunk_attention_reproduces_libllamas_kqv_out_bit_for_bit() {
    const T: usize = 37;
    const HD: usize = 128;
    let n = T * HD;
    let (q, rest) = QWEN3_HEAD.split_at(4 * n);
    let (k, rest) = rest.split_at(2 * n);
    let (v, want) = rest.split_at(2 * n);
    let f16s = |b: &[u8]| -> Vec<f16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c))
            .collect()
    };
    let (q, k16, v16, want) = (f32s(q), f16s(k), f16s(v), f32s(want));
    assert_eq!(want.len(), n);
    for b in 0..T {
        let seen = b + 1;
        let got = crate::attention::causal_gqa_attention_row(
            &q[b * HD..(b + 1) * HD],
            &k16[..seen * HD],
            &v16[..seen * HD],
            1,
            1,
            HD,
            HD,
            seen,
            None,
            None,
            Score::per_head_width(None),
            None,
            crate::attention::AttnGraph::Flash,
        );
        assert_eq!(bits(&got), bits(&want[b * HD..(b + 1) * HD]), "query {b}");
    }
}

/// One head of libllama's layer 0 at the `604cc430` pin: a pure Q2_K
/// Llama-3.2-1B-Instruct (`llama-quantize --pure` from bartowski's
/// F16), the parity prompt's six tokens, query head 11 over KV head 2.
/// `frink parity --dump-tensors` wrote it; little-endian f32 in order:
/// `rope_freqs` (32), then per token `Qcur-0` before RoPE and after.
/// (The file goes on with `Kcur-0`, `Vcur-0` and `kqv_out-0`, which no
/// test reads: that `kqv_out-0` is the old pin's `VKQ16` answer.)
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
const LLAMA32_HEAD: &[u8] = include_bytes!("llama32_1b_q2k_layer0_head11.f32");

/// llama.cpp's RoPE, bit for bit: Llama 3's `rope_freqs`, Norm pairing,
/// base 500000, positions 0 to 5. frink's `pos * 1/base^(2i/dim)` table
/// and an unfused rotation missed this by 2-5e-7 on bit-identical
/// inputs, which on a pure Q2_K file was enough to put decode over the
/// WRONG line (#584). The angles come from Apple's `__sincosf_stret`
/// here as in the reference, so the bits are only promised on that
/// libm.
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
#[test]
fn rope_reproduces_libllamas_qcur_bit_for_bit() {
    const TOKENS: usize = 6;
    const HD: usize = 64;
    let all = f32s(LLAMA32_HEAD);
    assert_eq!(all.len(), 32 + 5 * TOKENS * HD);
    let rope_freqs = &all[..32];
    let (q_pre, rest) = all[32..].split_at(TOKENS * HD);
    let q_post = &rest[..TOKENS * HD];
    for t in 0..TOKENS {
        let mut q = q_pre[t * HD..(t + 1) * HD].to_vec();
        crate::attention::apply_rope_interleaved_with_freq_factors(
            &mut q, t, 500_000.0, rope_freqs,
        );
        assert_eq!(bits(&q), bits(&q_post[t * HD..(t + 1) * HD]), "token {t}");
    }
}

/// `ggml_sin_cos` is sine and cosine, whichever libm entry it calls.
#[test]
fn ggml_sin_cos_is_sin_and_cos() {
    let mut x = 1e-3f32;
    while x < 2e5 {
        let (s, c) = crate::attention::ggml_sin_cos(x);
        let ulp = |v: f32| (v.abs().max(f32::MIN_POSITIVE) * f32::EPSILON).max(1e-7);
        assert!((s - x.sin()).abs() <= ulp(x.sin()), "sin {x}");
        assert!((c - x.cos()).abs() <= ulp(x.cos()), "cos {x}");
        x *= 1.37;
    }
}
