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

    /// Any finite f16, subnormals and both zeros included.
    fn any_f16(&mut self) -> f16 {
        loop {
            let h = f16::from_bits(self.next() as u16);
            if h.is_finite() {
                return h;
            }
        }
    }

    /// An f16 in `±[0, scale)`, the range attention values live in.
    fn f16_in(&mut self, scale: f32) -> f16 {
        let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        f16::from_f32((2.0 * u - 1.0) * scale)
    }

    fn row(&mut self, n: usize, scale: f32) -> Vec<f16> {
        (0..n).map(|_| self.f16_in(scale)).collect()
    }
}

/// `x` as an integer count of 2^-48, exactly: every f16 is a multiple
/// of 2^-24, so every product of two is a multiple of 2^-48.
fn units(x: f16) -> i128 {
    let v = x.to_f64() * 2f64.powi(48);
    debug_assert_eq!(v, v.trunc());
    v as i128
}

/// `acc + a*b` rounded to nearest-even f16, from exact integers: an
/// independent reference for `fma_f16` that never rounds in between.
fn fma_reference(acc: f16, a: f16, b: f16) -> f16 {
    let exact = units(a) * units(b) / (1i128 << 48) + units(acc);
    // A neighbourhood that must contain the answer, judged exactly.
    let guess = f16::from_f64(exact as f64 / 2f64.powi(48));
    let mut cands = vec![guess, f16_step(guess, true), f16_step(guess, false)];
    cands.retain(|c| c.is_finite());
    let dist = |c: &f16| (units(*c) - exact).abs();
    let best = cands.iter().map(dist).min().unwrap();
    let mut ties: Vec<f16> = cands.into_iter().filter(|c| dist(c) == best).collect();
    ties.sort_by_key(|c| c.to_bits() & 1);
    ties[0]
}

/// The tie `half`'s f32 route rounds the wrong way on x86 (CI's runner
/// had it), pinned on every host.
#[test]
fn a_sliver_past_a_tie_rounds_away_from_it() {
    let (acc, a, b) = (
        f16::from_f32(1.1199713e-4),
        f16::from_f32(-0.375),
        f16::from_f32(-48064.0),
    );
    assert_eq!(fma_f16(acc, a, b).to_f32(), 18032.0);
    assert_eq!(fma_reference(acc, a, b).to_f32(), 18032.0);
}

/// `fma_f16` is what `vfmaq_f16` computes, on every host: the NeonFp16
/// form's scalar twin, and every host without `fp16` that tests it,
/// depend on it. Random triples over the whole f16 range, subnormals
/// included, so the tiny-product, large-accumulator steps an attention
/// accumulator takes once the softmax weight is small are among them.
#[test]
fn the_f16_fma_rounds_once_like_the_instruction() {
    let mut rng = Rng(0x5eed_0584);
    for _ in 0..200_000 {
        let (acc, a, b) = (rng.any_f16(), rng.any_f16(), rng.any_f16());
        if !(acc.to_f64() + a.to_f64() * b.to_f64()).abs().lt(&65504.0) {
            continue;
        }
        let want = fma_reference(acc, a, b);
        let got = fma_f16(acc, a, b);
        assert_eq!(
            want.to_bits(),
            got.to_bits(),
            "fma_f16({acc}, {a}, {b}) = {got}, exact rounding is {want}"
        );
    }
}

#[cfg(target_arch = "aarch64")]
fn native_fp16() -> Option<F16Ops> {
    let ops = F16Ops::host();
    (ops.form == F16Form::NeonFp16 && ops.native_fp16).then_some(ops)
}

/// The native `fp16` arm against its scalar twin, bit for bit, at the
/// widths heads come in: a whole number of 32-lane steps (64, 128), a
/// tail after them (80, 96 + 7) and a row with no whole step at all.
#[cfg(target_arch = "aarch64")]
#[test]
fn the_native_fp16_ops_match_their_scalar_twins() {
    let Some(native) = native_fp16() else {
        eprintln!("skipped: this CPU has no fp16");
        return;
    };
    let twin = F16Ops::emulated(F16Form::NeonFp16);
    let mut rng = Rng(0xf16_f16);
    for &n in &[64usize, 128, 80, 103, 7, 256] {
        for round in 0..200 {
            let scale = [0.01f32, 1.0, 30.0][round % 3];
            let (k, q) = (rng.row(n, scale), rng.row(n, scale));
            let (d0, d1) = (native.dot(&k, &q), twin.dot(&k, &q));
            assert_eq!(d0.to_bits(), d1.to_bits(), "dot, n {n}: {d0} vs {d1}");

            let x = rng.row(n, scale);
            let v = (rng.next() >> 40) as f32 / (1u64 << 24) as f32;
            let (mut y0, mut y1) = (rng.row(n, scale), Vec::new());
            y1.clone_from(&y0);
            native.mad(&mut y0, &x, v);
            twin.mad(&mut y1, &x, v);
            assert_eq!(y0, y1, "mad, n {n}, v {v}");

            native.scale(&mut y0, v);
            twin.scale(&mut y1, v);
            assert_eq!(y0, y1, "scale, n {n}, v {v}");
        }
    }
}

/// The forms are different arithmetic, which is the point of having
/// them: on rows where an f16 accumulator saturates its precision, the
/// NeonFp16 dot must not equal the f32-lane one. If the two ever agree
/// here, the f16 lanes are being summed in f32.
#[test]
fn the_fp16_form_accumulates_in_f16() {
    let mut rng = Rng(7);
    let (k, q) = (rng.row(128, 4.0), rng.row(128, 4.0));
    let fp16 = F16Ops::emulated(F16Form::NeonFp16).dot(&k, &q);
    let f32_lanes = F16Ops::emulated(F16Form::F32Lanes {
        epr: 8,
        fused: true,
    })
    .dot(&k, &q);
    let exact: f64 = k.iter().zip(&q).map(|(a, b)| a.to_f64() * b.to_f64()).sum();
    assert_ne!(fp16.to_bits(), f32_lanes.to_bits());
    // ... and both are still the dot product.
    assert!((fp16 as f64 - exact).abs() < 0.05 * exact.abs().max(1.0));
    assert!((f32_lanes as f64 - exact).abs() < 1e-4 * exact.abs().max(1.0));
}

/// The f32-lane form's register tree, on a row built so that order
/// decides the answer: lane 0 of register 0 holds 2^24, of register 2
/// holds 1 and of register 1 holds -2^24. ggml adds register 2 into 0
/// first (`2^24 + 1` rounds back to 2^24 in f32) and register 1 after,
/// so the dot is 0; a left-to-right sum over the registers gives 1.
#[test]
fn the_f32_lane_dot_closes_its_registers_in_ggml_order() {
    for epr in [4usize, 8] {
        let n = ARR * epr;
        let mut k = vec![f16::ZERO; n];
        let mut q = vec![f16::ZERO; n];
        let big = f16::from_f32(4096.0);
        (k[0], q[0]) = (big, big);
        (k[epr], q[epr]) = (-big, big);
        (k[2 * epr], q[2 * epr]) = (f16::ONE, f16::ONE);
        let got = F16Ops::emulated(F16Form::F32Lanes { epr, fused: true }).dot(&k, &q);
        assert_eq!(got, 0.0, "epr {epr}");
    }
}

/// A head with one visible key returns that key's V row, whatever the
/// score: the softmax of one logit is 1. With a sink the weight is the
/// sigmoid of the score against the sink.
#[test]
fn one_key_returns_its_value_and_a_sink_takes_its_share() {
    let ops = F16Ops::host();
    let mut rng = Rng(11);
    let (q, k, v) = (rng.row(64, 1.0), rng.row(64, 1.0), rng.row(64, 1.0));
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

/// One head of libllama's own layer 0, cached from the oracle: the pin's
/// `libllama` (`tools/llama_cpp_pin`, CPU, arm64 Apple build) on a pure
/// Q2_K Llama-3.2-1B-Instruct (`llama-quantize --pure` from bartowski's
/// F16), the parity prompt's six tokens, query head 11 over KV head 2.
/// `frink parity --dump-tensors` wrote it; little-endian f32 in order:
/// `rope_freqs` (32), then per token `Qcur-0` before RoPE, `Qcur-0`
/// after, `Kcur-0` after, `Vcur-0` and `kqv_out-0` (64 each).
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
const LLAMA32_HEAD: &[u8] = include_bytes!("llama32_1b_q2k_layer0_head11.f32");

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
struct Llama32Head {
    rope_freqs: Vec<f32>,
    q_pre: Vec<f32>,
    q_post: Vec<f32>,
    k_post: Vec<f32>,
    v: Vec<f32>,
    kqv_out: Vec<f32>,
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
const TOKENS: usize = 6;
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
const HD: usize = 64;

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
fn llama32_head() -> Llama32Head {
    let all: Vec<f32> = LLAMA32_HEAD
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(all.len(), 32 + 5 * TOKENS * HD);
    let mut rest = &all[32..];
    let mut take = || {
        let (a, b) = rest.split_at(TOKENS * HD);
        rest = b;
        a.to_vec()
    };
    Llama32Head {
        rope_freqs: all[..32].to_vec(),
        q_pre: take(),
        q_post: take(),
        k_post: take(),
        v: take(),
        kqv_out: take(),
    }
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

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
    let g = llama32_head();
    for t in 0..TOKENS {
        let mut q = g.q_pre[t * HD..(t + 1) * HD].to_vec();
        crate::attention::apply_rope_interleaved_with_freq_factors(
            &mut q,
            t,
            500_000.0,
            &g.rope_freqs,
        );
        assert_eq!(bits(&q), bits(&g.q_post[t * HD..(t + 1) * HD]), "token {t}");
    }
}

/// llama.cpp's CPU flash attention, bit for bit: the six prefill queries
/// of one head over its f16 cache, through the public row kernel. The
/// f32 kernel this replaced was 5.5e-4 relative away here (#584). The
/// reference ran the NeonFp16 form on Apple's libm (`expf`), so only a
/// host that runs both can promise the bits.
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
#[test]
fn one_chunk_attention_reproduces_libllamas_kqv_out_bit_for_bit() {
    if native_fp16().is_none() {
        eprintln!("skipped: this CPU has no fp16");
        return;
    }
    let g = llama32_head();
    let k16: Vec<f16> = g.k_post.iter().map(|&x| f16::from_f32(x)).collect();
    let v16: Vec<f16> = g.v.iter().map(|&x| f16::from_f32(x)).collect();
    for b in 0..TOKENS {
        let n = b + 1;
        let got = crate::attention::causal_gqa_attention_row(
            &g.q_post[b * HD..(b + 1) * HD],
            &k16[..n * HD],
            &v16[..n * HD],
            1,
            1,
            HD,
            HD,
            n,
            None,
            None,
            None,
            None,
        );
        assert_eq!(
            bits(&got),
            bits(&g.kqv_out[b * HD..(b + 1) * HD]),
            "query {b}"
        );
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
