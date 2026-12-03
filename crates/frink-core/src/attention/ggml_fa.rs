//! **ggml's CPU flash attention over an f16 cache**, in the shape
//! llama.cpp runs it for fewer than [`GGML_FA_TILE_Q`] query rows:
//! every decode step, and a prefill that short
//! (`ggml_compute_forward_flash_attn_ext_f16_one_chunk`,
//! `ggml/src/ggml-cpu/ops.cpp`).
//!
//! # Why it exists (#584, #722)
//!
//! frink's online-softmax kernel keeps the query and the accumulator in
//! f32 and sums each dot left to right. ggml's one-chunk kernel takes
//! the same steps and rounds them its own way: the K·Q dot is the F16
//! type's `vec_dot` (`ggml_vec_dot_f16_f32`: K widened from f16 against
//! Q in f32) with a register tree per ISA, and the f32 accumulator
//! `VKQ32` takes each V row through `ggml_vec_mad_f16_f32`, one fused
//! multiply-add per element where the host has FMA. A pure Q2_K
//! Llama-3.2-1B amplified the gap between the two into a decode KL of
//! 1.8e-2, over `frink parity`'s WRONG line (#584). This is ggml's
//! arithmetic instead (ADR 0009).
//!
//! Up to the `604cc430` pin ggml rounded Q to f16 (the F16 type's
//! `vec_dot_type` was F16) and kept the accumulator in f16 (`VKQ16`,
//! `ggml_vec_mad_f16`, `ggml_vec_scale_f16`). From `ee467158` both are
//! f32, and this module follows the pin (#722).
//!
//! # What it computes
//!
//! Per query head, over the visible keys in cache order, exactly the
//! body of `one_chunk`:
//!
//! ```text
//! s = dot_f16_f32(K_t, Q) * scale         (scale / softcap when capped)
//! s = softcap * tanhf(s)                  (when capped)
//! s += slope * f16(mask)                  (0, or ALiBi's -distance)
//! if s > M { ms = expf(M - s); M = s; VKQ32 *= ms } else { vs = expf(s - M) }
//! VKQ32 += V_t * vs;  S = S*ms + vs
//! ```
//!
//! then the sink, and `VKQ32 / S`. The dot follows ggml per ISA
//! ([`F16Form`]).
//!
//! # What it does not follow
//!
//! A decode over 512 or more cells takes ggml's split-KV path
//! (`use_split_kv_path`): one chunk per thread, each with its own
//! accumulator, merged in f32. Its chunk boundaries depend on
//! llama.cpp's thread count, which frink cannot know, so this kernel
//! runs the whole range as one chunk there. ADR 0009 lists it.

use std::sync::OnceLock;

use half::f16;

/// `GGML_FA_TILE_Q` (`ggml-cpu/common.h`): from this many query rows
/// llama.cpp's CPU flash attention takes its tiled f32 path ([`tiled`]).
pub const GGML_FA_TILE_Q: usize = 64;

/// Whether `n_q_rows` query rows over an f16 cache take ggml's
/// one-chunk kernel ([`F16Head`]) rather than the tiled one. The one
/// predicate every call site asks, so the threshold is written once.
pub fn takes_f16_one_chunk(n_q_rows: usize) -> bool {
    n_q_rows < GGML_FA_TILE_Q
}

/// `GGML_F32_ARR`: the accumulator registers ggml's f32 vector loops
/// unroll over.
const ARR: usize = 4;

/// The elements `ggml_vec_dot_f16_f32`'s generic `GGML_SIMD` branch
/// widens to f32 at a time before handing them to `ggml_vec_dot_f32`.
const CHUNK: usize = 64;

/// How the host's ggml computes `ggml_vec_dot_f16_f32`
/// (`ggml-cpu/vec.cpp`).
///
/// | form | ggml branch | dot |
/// |---|---|---|
/// | `Chunked4` | `GGML_SIMD` with 4-lane f32 registers (NEON) | K widened 64 elements at a time; each chunk is `ggml_vec_dot_f32` (4 x 4 fused lanes, register tree, `vaddvq_f32`, fused f32 tail); the chunk sums added in f64 |
/// | `Avx { fused }` | `__AVX__ && __F16C__` | 4 x 8 f32 lanes over 32-element steps, then 8-element steps into register 0; `(r0+r1)+(r2+r3)`, `lo+hi`, `movehl`, `movehdup`; f64 tail |
/// | `Scalar` | none | f64 sum of f32 products |
///
/// `ggml_vec_mad_f16_f32` is elementwise on every form, `y + f32(x)*v`,
/// fused where the host has FMA ([`F16Ops::fused`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum F16Form {
    // Built by the aarch64 probe, and by the tests on every host.
    #[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
    Chunked4,
    /// `fused`: whether ggml's `GGML_F32x8_FMA` is a fused multiply-add
    /// on this host (it is when built with FMA).
    #[cfg_attr(not(any(target_arch = "x86_64", test)), allow(dead_code))]
    Avx {
        fused: bool,
    },
    Scalar,
}

/// The host's [`F16Form`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct F16Ops {
    form: F16Form,
}

impl F16Ops {
    /// The form this host's ggml takes, probed once per process.
    pub(crate) fn host() -> Self {
        static OPS: OnceLock<F16Ops> = OnceLock::new();
        *OPS.get_or_init(probe_host)
    }

    /// `form`, on any host.
    #[cfg(test)]
    pub(crate) fn emulated(form: F16Form) -> Self {
        Self { form }
    }

    /// Whether the host's ggml fuses `a*b + c`: its vector FMA, and the
    /// compiler contracting the scalar expressions (clang on ARM does;
    /// so does gcc on x86 when built with FMA).
    pub(crate) fn fused(self) -> bool {
        match self.form {
            F16Form::Chunked4 => true,
            F16Form::Avx { fused } => fused,
            F16Form::Scalar => false,
        }
    }

    /// `S = S*ms + vs` as the host's ggml rounds it.
    #[inline]
    fn sum_step(self, s: f32, ms: f32, vs: f32) -> f32 {
        if self.fused() {
            s.mul_add(ms, vs)
        } else {
            s * ms + vs
        }
    }

    /// `ggml_vec_dot_f16_f32(n, &s, k, q)`: an f16 K row against Q in
    /// f32.
    pub(crate) fn dot(self, k: &[f16], q: &[f32]) -> f32 {
        assert_eq!(
            k.len(),
            q.len(),
            "dot_f16_f32: K and Q rows differ in width"
        );
        match self.form {
            F16Form::Chunked4 => dot_chunked4(k, q),
            F16Form::Avx { fused } => dot_avx(k, q, fused),
            F16Form::Scalar => tail_dot(0.0, k, q, 0),
        }
    }

    /// `ggml_vec_mad_f16_f32(n, y, x, v)`: `y += f32(x) * v`, `y` in
    /// f32.
    pub(crate) fn mad(self, y: &mut [f32], x: &[f16], v: f32) {
        assert_eq!(
            y.len(),
            x.len(),
            "mad_f16_f32: accumulator and V row differ in width"
        );
        let fused = self.fused();
        for (y, x) in y.iter_mut().zip(x) {
            let xf = x.to_f32();
            *y = if fused {
                xf.mul_add(v, *y)
            } else {
                *y + xf * v
            };
        }
    }
}

fn probe_host() -> F16Ops {
    #[cfg(target_arch = "aarch64")]
    {
        return F16Ops {
            form: F16Form::Chunked4,
        };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c") {
            return F16Ops {
                form: F16Form::Avx {
                    fused: std::is_x86_feature_detected!("fma"),
                },
            };
        }
    }
    #[allow(unreachable_code)]
    F16Ops {
        form: F16Form::Scalar,
    }
}

/// `vaddvq_f32` (`GGML_F32x4_REDUCE_ONE`).
#[inline]
fn hsum4(x: &[f32; 4]) -> f32 {
    (x[0] + x[1]) + (x[2] + x[3])
}

/// The dot's scalar tail: `sumf` is a `ggml_float` (f64) seeded with the
/// vector reduction, then each leftover f32 product is added in f64.
#[inline]
fn tail_dot(reduced: f32, k: &[f16], q: &[f32], from: usize) -> f32 {
    let mut sumf = reduced as f64;
    for (a, b) in k[from..].iter().zip(&q[from..]) {
        sumf += (a.to_f32() * b) as f64;
    }
    sumf as f32
}

/// `ggml_vec_dot_f32` on NEON (`GGML_F32_EPR` 4, `GGML_F32_ARR` 4):
/// four registers of fused lanes over 16-element steps, closed by
/// `GGML_F32x4_REDUCE` (register 2 into 0 and 3 into 1, then 1 into 0,
/// then `vaddvq_f32`), and the leftovers fused into the f32 sum one at
/// a time (`sumf += x[i]*y[i]`, contracted by clang).
fn vec_dot_f32_neon(x: &[f32], y: &[f32]) -> f32 {
    const EPR: usize = 4;
    const STEP: usize = ARR * EPR;
    let np = x.len() - x.len() % STEP;
    let mut sum = [[0f32; EPR]; ARR];
    for i in (0..np).step_by(STEP) {
        for (j, reg) in sum.iter_mut().enumerate() {
            for (l, lane) in reg.iter_mut().enumerate() {
                let e = i + j * EPR + l;
                *lane = x[e].mul_add(y[e], *lane);
            }
        }
    }
    for l in 0..EPR {
        sum[0][l] += sum[2][l];
        sum[1][l] += sum[3][l];
    }
    for l in 0..EPR {
        sum[0][l] += sum[1][l];
    }
    let mut sumf = hsum4(&sum[0]);
    for (a, b) in x[np..].iter().zip(&y[np..]) {
        sumf = a.mul_add(*b, sumf);
    }
    sumf
}

/// `ggml_vec_dot_f16_f32`'s `GGML_SIMD` branch: K widened to f32 64
/// elements at a time, each chunk (and the short last one) through
/// `ggml_vec_dot_f32`, the chunk results summed in `ggml_float` (f64).
fn dot_chunked4(k: &[f16], q: &[f32]) -> f32 {
    let mut sumf = 0f64;
    let mut tx = [0f32; CHUNK];
    for (kc, qc) in k.chunks(CHUNK).zip(q.chunks(CHUNK)) {
        for (t, h) in tx.iter_mut().zip(kc) {
            *t = h.to_f32();
        }
        sumf += vec_dot_f32_neon(&tx[..kc.len()], qc) as f64;
    }
    sumf as f32
}

/// `ggml_vec_dot_f16_f32`'s `__AVX__ && __F16C__` branch.
fn dot_avx(k: &[f16], q: &[f32], fused: bool) -> f32 {
    const EPR: usize = 8;
    let n = k.len();
    // `GGML_F32x8_FMA(acc, a, b)`: `acc + a*b`, fused or not.
    let fma = |acc: f32, a: f32, b: f32| {
        if fused {
            a.mul_add(b, acc)
        } else {
            acc + a * b
        }
    };
    let mut acc = [[0f32; EPR]; ARR];
    let mut i = 0;
    while i + ARR * EPR <= n {
        for (j, reg) in acc.iter_mut().enumerate() {
            for (l, lane) in reg.iter_mut().enumerate() {
                let e = i + j * EPR + l;
                *lane = fma(*lane, k[e].to_f32(), q[e]);
            }
        }
        i += ARR * EPR;
    }
    while i + EPR <= n {
        for (l, lane) in acc[0].iter_mut().enumerate() {
            *lane = fma(*lane, k[i + l].to_f32(), q[i + l]);
        }
        i += EPR;
    }
    let a: [f32; EPR] = std::array::from_fn(|l| (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]));
    tail_dot(hsum8_avx(&a), k, q, i)
}

/// The AVX close of `ggml_vec_dot_f16_f32`: `lo + hi` into four lanes,
/// `_mm_movehl_ps` adds lanes 2 and 3 onto 0 and 1, `_mm_movehdup_ps`
/// adds lane 1 onto 0.
#[inline]
fn hsum8_avx(x: &[f32; 8]) -> f32 {
    let r = [x[0] + x[4], x[1] + x[5], x[2] + x[6], x[3] + x[7]];
    (r[0] + r[2]) + (r[1] + r[3])
}

/// One query head of the one-chunk kernel: ggml's `M`, `S` and `VKQ32`.
pub(crate) struct F16Head {
    m: f32,
    s: f32,
    acc: Vec<f32>,
}

/// The score scale ggml applies, and the softcap it is applied under:
/// `scale /= logit_softcap` once, then `softcap * tanhf(s * scale)`.
#[inline]
pub(crate) fn kq_scale(scale: f32, softcap: Option<f32>) -> (f32, Option<f32>) {
    match softcap.filter(|&c| c > 0.0) {
        Some(c) => (scale / c, Some(c)),
        None => (scale, None),
    }
}

impl F16Head {
    pub(crate) fn new(v_head_dim: usize) -> Self {
        Self {
            m: f32::NEG_INFINITY,
            s: 0.0,
            acc: vec![0.0; v_head_dim],
        }
    }

    /// Folds one key into the head. `q` is the query in f32 (the F32
    /// type's `from_float` is a copy); `scale` and `softcap` are
    /// [`kq_scale`]'s; `mask` is the f32 value of ggml's f16 mask cell
    /// times the ALiBi slope (0 for a plain causal key).
    #[allow(clippy::too_many_arguments)] // the per-key step, unbundled
    #[inline]
    pub(crate) fn visit(
        &mut self,
        ops: F16Ops,
        q: &[f32],
        scale: f32,
        softcap: Option<f32>,
        k_t: &[f16],
        v_t: &[f16],
        mask: f32,
    ) {
        let mut s = ops.dot(k_t, q) * scale;
        if let Some(c) = softcap {
            s = c * s.tanh();
        }
        s += mask;
        let (ms, vs) = if s > self.m {
            let ms = (self.m - s).exp();
            self.m = s;
            // `ggml_vec_scale_f32`: one product per element.
            for a in &mut self.acc {
                *a *= ms;
            }
            (ms, 1.0)
        } else {
            (1.0, (s - self.m).exp())
        };
        ops.mad(&mut self.acc, v_t, vs);
        // One expression in ggml, so contracted: rounding it twice put
        // the denominator one ulp off on 2 of 192 heads of `kqv_out-0`.
        self.s = ops.sum_step(self.s, ms, vs);
    }

    /// Writes the accumulator into `out`, applies the sink, divides by
    /// `S`.
    pub(crate) fn finish(self, ops: F16Ops, out: &mut [f32], sink: Option<f32>) {
        let (m, mut s) = (self.m, self.s);
        out.copy_from_slice(&self.acc);
        if let Some(sink) = sink {
            let (ms, vs) = if sink > m {
                let ms = (m - sink).exp();
                for o in out.iter_mut() {
                    *o *= ms;
                }
                (ms, 1.0)
            } else {
                (1.0, (sink - m).exp())
            };
            s = ops.sum_step(s, ms, vs);
        }
        let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
        for o in out.iter_mut() {
            *o *= inv;
        }
    }
}

/// The ALiBi mask term ggml adds: the slope times the f16 mask cell,
/// which holds `-|p_query - p_key|` (`llama-kv-cache.cpp`).
#[inline]
pub(crate) fn alibi_mask(slope: f32, key_minus_query: f32) -> f32 {
    slope * f16::from_f32(key_minus_query).to_f32()
}

pub mod tiled;

#[cfg(test)]
mod tests;
