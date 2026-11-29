//! **ggml's CPU flash attention over an f16 cache**, in the shape
//! llama.cpp runs it for fewer than [`GGML_FA_TILE_Q`] query rows:
//! every decode step, and a prefill that short
//! (`ggml_compute_forward_flash_attn_ext_f16_one_chunk`,
//! `ggml/src/ggml-cpu/ops.cpp`).
//!
//! # Why it exists (#584)
//!
//! frink's online-softmax kernel keeps the query and both accumulators
//! in f32 over the f16 cache. ggml does not: it rounds Q to f16
//! (`q_to_vec_dot`, the F16 type's `from_float`), dots it with each K
//! row through `ggml_vec_dot_f16`, and keeps the V accumulator `VKQ16`
//! in f16 between keys (`ggml_vec_scale_f16`, `ggml_vec_mad_f16`). On a
//! host with FP16 vector arithmetic (every Apple core) the dot's lanes
//! and the accumulator's multiply-add run in f16 too (`vfmaq_f16`). The
//! two answers differ by about 5e-4 relative at `kqv_out-0`, with Q, K
//! and V matching to 1e-7, and a pure Q2_K Llama-3.2-1B amplifies that
//! into a decode KL of 1.8e-2, over `frink parity`'s WRONG line. This
//! is ggml's arithmetic instead (ADR 0009).
//!
//! # What it computes
//!
//! Per query head, over the visible keys in cache order, exactly the
//! body of `one_chunk`:
//!
//! ```text
//! s = dot_f16(K_t, Q16) * scale           (scale / softcap when capped)
//! s = softcap * tanhf(s)                  (when capped)
//! s += slope * f16(mask)                  (0, or ALiBi's -distance)
//! if s > M { ms = expf(M - s); M = s; VKQ16 *= ms } else { vs = expf(s - M) }
//! VKQ16 += V_t * vs;  S = S*ms + vs
//! ```
//!
//! then `VKQ32 = f32(VKQ16)`, the sink in f32, and `VKQ32 / S`. The
//! three f16 vector ops follow ggml per ISA ([`F16Form`]); the scalar
//! bodies here are the twins the NEON `fp16` arm is tested against.
//!
//! # What it does not follow
//!
//! A decode over 512 or more cells takes ggml's split-KV path
//! (`use_split_kv_path`): one chunk per thread, each with its own f16
//! accumulator, merged in f32. Its chunk boundaries depend on
//! llama.cpp's thread count, which frink cannot know, so this kernel
//! runs the whole range as one chunk there. ADR 0009 lists it.

use std::sync::OnceLock;

use half::f16;

/// `GGML_FA_TILE_Q` (`ggml-cpu/common.h`): from this many query rows
/// llama.cpp's CPU flash attention takes its tiled f32 path ([`tiled`]).
pub const GGML_FA_TILE_Q: usize = 64;

/// Whether `n_q_rows` query rows over an f16 cache take ggml's
/// one-chunk f16 kernel ([`F16Head`]) rather than the f32 ones. The one
/// predicate every call site asks, so the threshold is written once.
pub fn takes_f16_one_chunk(n_q_rows: usize) -> bool {
    n_q_rows < GGML_FA_TILE_Q
}

/// `GGML_F16_ARR`: the accumulator registers ggml's f16 vector loops
/// unroll over, on every ISA this module follows.
const ARR: usize = 4;

/// How the host's ggml computes its three f16 vector ops.
///
/// | form | lanes | dot accumulator | `mad` / `scale` |
/// |---|---|---|---|
/// | `NeonFp16` (`__ARM_FEATURE_FP16_VECTOR_ARITHMETIC`) | 4 x 8 f16 | f16 `vfmaq_f16`, f16 tree, f32 tail | f16 `vfmaq_f16` / `vmulq_f16` with `v` rounded to f16 |
/// | `F32Lanes { epr: 8 }` (AVX + F16C, `GGML_F32Cx8`) | 4 x 8 f32 | f32 | f32, stored as f16 |
/// | `F32Lanes { epr: 4 }` (NEON without fp16, `GGML_F32Cx4`) | 4 x 4 f32 | f32 | f32, stored as f16 |
/// | `Scalar` (no `GGML_SIMD`) | none | f64 sum of f32 products | f32, stored as f16 |
///
/// Every form leaves the elements past the last whole step to ggml's
/// scalar tail: products summed in f64 for the dot, f32 for the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum F16Form {
    // Built only by an aarch64 probe, and by the tests on every host.
    #[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
    NeonFp16,
    /// `fused`: whether ggml's `GGML_F32x*_FMA` is a fused multiply-add
    /// on this host (it is on NEON, and on x86 when built with FMA).
    F32Lanes {
        epr: usize,
        fused: bool,
    },
    Scalar,
}

/// The host's [`F16Form`], plus whether its `NeonFp16` ops may run as
/// the native instructions. The flag is private, and set only after the
/// feature probe, so no caller can build one that claims an `fp16` core
/// it is not on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct F16Ops {
    form: F16Form,
    native_fp16: bool,
}

impl F16Ops {
    /// The form this host's ggml takes, probed once per process.
    pub(crate) fn host() -> Self {
        static OPS: OnceLock<F16Ops> = OnceLock::new();
        *OPS.get_or_init(probe_host)
    }

    /// `form` computed by the scalar twins, on any host.
    #[cfg(test)]
    pub(crate) fn emulated(form: F16Form) -> Self {
        Self {
            form,
            native_fp16: false,
        }
    }

    /// Whether the host's compiler contracts `a*b + c` in ggml's scalar
    /// code into one fused multiply-add (clang on ARM does by default,
    /// gcc on x86 does when built with FMA).
    pub(crate) fn fused(self) -> bool {
        match self.form {
            F16Form::NeonFp16 => true,
            F16Form::F32Lanes { fused, .. } => fused,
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

    /// `ggml_vec_dot_f16(n, &s, k, q)`.
    pub(crate) fn dot(self, k: &[f16], q: &[f16]) -> f32 {
        assert_eq!(k.len(), q.len(), "dot_f16: K and Q rows differ in width");
        match self.form {
            F16Form::NeonFp16 => {
                #[cfg(target_arch = "aarch64")]
                if self.native_fp16 {
                    // SAFETY: `native_fp16` is only set by `probe_host`
                    // after `fp16` was detected on this CPU, and the
                    // lengths agree (asserted above).
                    return unsafe { neon_fp16::dot(k, q) };
                }
                dot_neon_fp16_scalar(k, q)
            }
            F16Form::F32Lanes { epr, fused } => dot_f32_lanes(k, q, epr, fused),
            F16Form::Scalar => tail_dot(0.0, k, q, 0),
        }
    }

    /// `ggml_vec_mad_f16(n, y, x, v)`: `y += x * v`, `y` kept in f16.
    pub(crate) fn mad(self, y: &mut [f16], x: &[f16], v: f32) {
        assert_eq!(
            y.len(),
            x.len(),
            "mad_f16: accumulator and V row differ in width"
        );
        match self.form {
            F16Form::NeonFp16 => {
                #[cfg(target_arch = "aarch64")]
                if self.native_fp16 {
                    // SAFETY: as in `dot`.
                    unsafe { neon_fp16::mad(y, x, v) };
                    return;
                }
                mad_neon_fp16_scalar(y, x, v);
            }
            F16Form::F32Lanes { fused, .. } => tail_mad(y, x, v, 0, fused),
            F16Form::Scalar => tail_mad(y, x, v, 0, false),
        }
    }

    /// `ggml_vec_scale_f16(n, y, v)`: `y *= v`, `y` kept in f16.
    pub(crate) fn scale(self, y: &mut [f16], v: f32) {
        match self.form {
            F16Form::NeonFp16 => {
                #[cfg(target_arch = "aarch64")]
                if self.native_fp16 {
                    // SAFETY: as in `dot`.
                    unsafe { neon_fp16::scale(y, v) };
                    return;
                }
                scale_neon_fp16_scalar(y, v);
            }
            F16Form::F32Lanes { .. } | F16Form::Scalar => tail_scale(y, v, 0),
        }
    }
}

fn probe_host() -> F16Ops {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            return F16Ops {
                form: F16Form::NeonFp16,
                native_fp16: true,
            };
        }
        return F16Ops {
            form: F16Form::F32Lanes {
                epr: 4,
                fused: true,
            },
            native_fp16: false,
        };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c") {
            return F16Ops {
                form: F16Form::F32Lanes {
                    epr: 8,
                    fused: std::is_x86_feature_detected!("fma"),
                },
                native_fp16: false,
            };
        }
    }
    #[allow(unreachable_code)]
    F16Ops {
        form: F16Form::Scalar,
        native_fp16: false,
    }
}

/// The horizontal close of an 8-lane register: `GGML_F16x8_REDUCE`'s
/// two widened halves added, then `vaddvq_f32`; and on x86
/// `GGML_F32x8_REDUCE`'s `lo + hi` and two `hadd`s, the same order.
#[inline]
fn hsum8(x: &[f32; 8]) -> f32 {
    let u = [x[0] + x[4], x[1] + x[5], x[2] + x[6], x[3] + x[7]];
    (u[0] + u[1]) + (u[2] + u[3])
}

/// `vaddvq_f32` (`GGML_F32x4_REDUCE_ONE`).
#[inline]
fn hsum4(x: &[f32; 4]) -> f32 {
    (x[0] + x[1]) + (x[2] + x[3])
}

/// The dot's scalar tail: `sumf` is a `ggml_float` (f64) seeded with the
/// vector reduction, then each leftover f32 product is added in f64.
#[inline]
fn tail_dot(reduced: f32, k: &[f16], q: &[f16], from: usize) -> f32 {
    let mut sumf = reduced as f64;
    for (a, b) in k[from..].iter().zip(&q[from..]) {
        sumf += (a.to_f32() * b.to_f32()) as f64;
    }
    sumf as f32
}

/// `mad`'s scalar tail: `y = f16(f32(y) + f32(x) * v)` with `v` in f32.
/// `fused` is whether the compiler contracted it (clang on ARM does;
/// so does gcc on x86 with FMA).
#[inline]
fn tail_mad(y: &mut [f16], x: &[f16], v: f32, from: usize, fused: bool) {
    for (y, x) in y[from..].iter_mut().zip(&x[from..]) {
        let (yf, xf) = (y.to_f32(), x.to_f32());
        let r = if fused {
            xf.mul_add(v, yf)
        } else {
            yf + xf * v
        };
        *y = f16::from_f32(r);
    }
}

/// `scale`'s scalar tail: `y = f16(f32(y) * v)`.
#[inline]
fn tail_scale(y: &mut [f16], v: f32, from: usize) {
    for y in &mut y[from..] {
        *y = f16::from_f32(y.to_f32() * v);
    }
}

/// `ggml_vec_dot_f16` over `GGML_F32Cx8` / `GGML_F32Cx4`: four f32
/// registers of `epr` lanes, the register tree, the horizontal close,
/// then the scalar tail.
fn dot_f32_lanes(k: &[f16], q: &[f16], epr: usize, fused: bool) -> f32 {
    debug_assert!(epr == 4 || epr == 8);
    let step = ARR * epr;
    let np = k.len() - k.len() % step;
    let mut acc = [[0f32; 8]; ARR];
    for i in (0..np).step_by(step) {
        for (j, reg) in acc.iter_mut().enumerate() {
            for (l, lane) in reg[..epr].iter_mut().enumerate() {
                let e = i + j * epr + l;
                let (a, b) = (k[e].to_f32(), q[e].to_f32());
                *lane = if fused {
                    a.mul_add(b, *lane)
                } else {
                    *lane + a * b
                };
            }
        }
    }
    for l in 0..epr {
        acc[0][l] += acc[2][l];
        acc[1][l] += acc[3][l];
    }
    for l in 0..epr {
        acc[0][l] += acc[1][l];
    }
    let reduced = if epr == 8 {
        hsum8(&acc[0])
    } else {
        hsum4(&[acc[0][0], acc[0][1], acc[0][2], acc[0][3]])
    };
    tail_dot(reduced, k, q, np)
}

/// The f16 lane width of the `NeonFp16` form (`GGML_F16_EPR`).
const FP16_EPR: usize = 8;
/// `GGML_F16_STEP` of the `NeonFp16` form.
const FP16_STEP: usize = ARR * FP16_EPR;

/// The `NeonFp16` dot, scalar: four registers of eight f16 lanes, each
/// lane a chain of f16 fused multiply-adds, closed by f16 adds
/// (`GGML_F16x8_REDUCE`) and an f32 horizontal sum.
fn dot_neon_fp16_scalar(k: &[f16], q: &[f16]) -> f32 {
    let np = k.len() - k.len() % FP16_STEP;
    let mut acc = [[f16::ZERO; FP16_EPR]; ARR];
    for i in (0..np).step_by(FP16_STEP) {
        for (j, reg) in acc.iter_mut().enumerate() {
            for (l, lane) in reg.iter_mut().enumerate() {
                let e = i + j * FP16_EPR + l;
                *lane = fma_f16(*lane, k[e], q[e]);
            }
        }
    }
    for l in 0..FP16_EPR {
        acc[0][l] = add_f16(acc[0][l], acc[2][l]);
        acc[1][l] = add_f16(acc[1][l], acc[3][l]);
    }
    for l in 0..FP16_EPR {
        acc[0][l] = add_f16(acc[0][l], acc[1][l]);
    }
    tail_dot(hsum8(&acc[0].map(f16::to_f32)), k, q, np)
}

/// The `NeonFp16` mad, scalar: whole steps in f16 against `v` rounded
/// to f16 (`vdupq_n_f16(v)`), the tail in f32.
fn mad_neon_fp16_scalar(y: &mut [f16], x: &[f16], v: f32) {
    let np = y.len() - y.len() % FP16_STEP;
    let vh = f16::from_f32(v);
    for (y, &x) in y[..np].iter_mut().zip(&x[..np]) {
        *y = fma_f16(*y, x, vh);
    }
    tail_mad(y, x, v, np, true);
}

/// The `NeonFp16` scale, scalar: whole steps by `v` rounded to f16.
fn scale_neon_fp16_scalar(y: &mut [f16], v: f32) {
    let np = y.len() - y.len() % FP16_STEP;
    let vh = f16::from_f32(v).to_f32();
    for y in &mut y[..np] {
        // The product of two f16 is exact in f32, so this rounds once.
        *y = f16::from_f32(y.to_f32() * vh);
    }
    tail_scale(y, v, np);
}

/// `x` rounded to the nearest f16, ties to even, in ONE rounding.
///
/// Not `f16::from_f64`: where the host has F16C but no direct f64 to
/// f16 conversion (x86), `half` goes through f32, and that double
/// rounding lands on the wrong side of a tie. `fma_f16(1.12e-4, -0.375,
/// -48064)` is 18024 + 1.12e-4, just past the midpoint of 18016 and
/// 18032: through f32 the sliver is gone and the tie goes to 18016
/// (measured on CI's x86 runner). So the f32 route only proposes a
/// value, and the nearest of it and its two neighbours, all exact in
/// f64, is chosen here.
fn f16_nearest(x: f64) -> f16 {
    let guess = f16::from_f32(x as f32);
    if !guess.is_finite() || !x.is_finite() || guess.to_f64() == x {
        return guess;
    }
    let mut best = guess;
    for cand in [f16_step(guess, true), f16_step(guess, false)] {
        if !cand.is_finite() {
            continue;
        }
        let (dc, db) = ((cand.to_f64() - x).abs(), (best.to_f64() - x).abs());
        if dc < db || (dc == db && cand.to_bits() & 1 == 0) {
            best = cand;
        }
    }
    best
}

/// The next f16 above (`up`) or below `r`.
pub(super) fn f16_step(r: f16, up: bool) -> f16 {
    let bits = r.to_bits();
    if bits & 0x7fff == 0 {
        return f16::from_bits(if up { 0x0001 } else { 0x8001 });
    }
    if up != (bits & 0x8000 != 0) {
        f16::from_bits(bits + 1)
    } else {
        f16::from_bits(bits - 1)
    }
}

/// `a + b` rounded once to f16: the sum of two f16 is exact in f64.
#[inline]
fn add_f16(a: f16, b: f16) -> f16 {
    f16_nearest(a.to_f64() + b.to_f64())
}

/// `acc + a * b` rounded ONCE to f16, which is what `vfmaq_f16` does.
///
/// The product of two f16 is exact in f64 (22 significant bits). The
/// f64 sum is not always exact, but it always rounds to the right f16:
/// it can only drop bits when the product sits more than 31 binades
/// below `acc`, and then the exact value is within 2^-31 relative of
/// `acc`, nowhere near an f16 rounding boundary, so `acc + p` and its
/// f64 rounding go to the same f16. Every other case (`p` within 31
/// binades of `acc`, or above it with a finite result) spans at most 41
/// bits and is exact. `the_f16_fma_rounds_once_like_the_instruction`
/// holds this to integer arithmetic.
#[inline]
fn fma_f16(acc: f16, a: f16, b: f16) -> f16 {
    f16_nearest(a.to_f64() * b.to_f64() + acc.to_f64())
}

/// The `NeonFp16` form as the native instructions. Rust's f16 NEON
/// intrinsics are unstable, so the three f16 arithmetic instructions
/// are inline assembly over `uint16x8_t`, and everything else (loads,
/// stores, the f32 close) is stable code.
#[cfg(target_arch = "aarch64")]
mod neon_fp16 {
    use std::arch::aarch64::*;
    use std::arch::asm;

    use half::f16;

    use super::{hsum8, tail_dot, tail_mad, tail_scale, ARR, FP16_EPR, FP16_STEP};

    /// `vfmaq_f16(acc, a, b)`: `acc + a * b` per lane, rounded once.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn fmla(acc: uint16x8_t, a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
        let mut r = acc;
        // SAFETY: register-only arithmetic; the caller has `fp16`.
        unsafe {
            asm!(
                "fmla {r:v}.8h, {a:v}.8h, {b:v}.8h",
                r = inout(vreg) r,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        r
    }

    /// `vaddq_f16`.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn fadd(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
        let r: uint16x8_t;
        // SAFETY: as in `fmla`.
        unsafe {
            asm!(
                "fadd {r:v}.8h, {a:v}.8h, {b:v}.8h",
                r = lateout(vreg) r,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        r
    }

    /// `vmulq_f16`.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn fmul(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
        let r: uint16x8_t;
        // SAFETY: as in `fmla`.
        unsafe {
            asm!(
                "fmul {r:v}.8h, {a:v}.8h, {b:v}.8h",
                r = lateout(vreg) r,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        r
    }

    /// The native twin of `dot_neon_fp16_scalar`.
    ///
    /// # Safety
    /// The CPU has `fp16`, and `k.len() == q.len()`.
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn dot(k: &[f16], q: &[f16]) -> f32 {
        let np = k.len() - k.len() % FP16_STEP;
        let (kp, qp) = (k.as_ptr() as *const u16, q.as_ptr() as *const u16);
        let mut acc = [vdupq_n_u16(0); ARR];
        let mut i = 0;
        while i < np {
            for (j, reg) in acc.iter_mut().enumerate() {
                // SAFETY: `i + j*8 + 8 <= np <= len` for both rows.
                let (a, b) = unsafe {
                    (
                        vld1q_u16(kp.add(i + j * FP16_EPR)),
                        vld1q_u16(qp.add(i + j * FP16_EPR)),
                    )
                };
                *reg = unsafe { fmla(*reg, a, b) };
            }
            i += FP16_STEP;
        }
        let lo = unsafe { fadd(acc[0], acc[2]) };
        let hi = unsafe { fadd(acc[1], acc[3]) };
        let all = unsafe { fadd(lo, hi) };
        let mut lanes = [0u16; FP16_EPR];
        // SAFETY: `lanes` is eight u16 wide.
        unsafe { vst1q_u16(lanes.as_mut_ptr(), all) };
        tail_dot(hsum8(&lanes.map(|b| f16::from_bits(b).to_f32())), k, q, np)
    }

    /// The native twin of `mad_neon_fp16_scalar`.
    ///
    /// # Safety
    /// The CPU has `fp16`, and `y.len() == x.len()`.
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn mad(y: &mut [f16], x: &[f16], v: f32) {
        let np = y.len() - y.len() % FP16_STEP;
        let vh = vdupq_n_u16(f16::from_f32(v).to_bits());
        let (yp, xp) = (y.as_mut_ptr() as *mut u16, x.as_ptr() as *const u16);
        let mut i = 0;
        while i < np {
            // SAFETY: `i + 8 <= np <= len` for both slices.
            unsafe {
                let r = fmla(vld1q_u16(yp.add(i)), vld1q_u16(xp.add(i)), vh);
                vst1q_u16(yp.add(i), r);
            }
            i += FP16_EPR;
        }
        tail_mad(y, x, v, np, true);
    }

    /// The native twin of `scale_neon_fp16_scalar`.
    ///
    /// # Safety
    /// The CPU has `fp16`.
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn scale(y: &mut [f16], v: f32) {
        let np = y.len() - y.len() % FP16_STEP;
        let vh = vdupq_n_u16(f16::from_f32(v).to_bits());
        let yp = y.as_mut_ptr() as *mut u16;
        let mut i = 0;
        while i < np {
            // SAFETY: `i + 8 <= np <= len`.
            unsafe {
                let r = fmul(vld1q_u16(yp.add(i)), vh);
                vst1q_u16(yp.add(i), r);
            }
            i += FP16_EPR;
        }
        tail_scale(y, v, np);
    }
}

/// One query head of the one-chunk kernel: ggml's `M`, `S` and `VKQ16`.
pub(crate) struct F16Head {
    m: f32,
    s: f32,
    acc: Vec<f16>,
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
            acc: vec![f16::ZERO; v_head_dim],
        }
    }

    /// Folds one key into the head. `scale` and `softcap` are
    /// [`kq_scale`]'s; `mask` is the f32 value of ggml's f16 mask
    /// cell times the ALiBi slope (0 for a plain causal key).
    #[allow(clippy::too_many_arguments)] // the per-key step, unbundled
    #[inline]
    pub(crate) fn visit(
        &mut self,
        ops: F16Ops,
        q16: &[f16],
        scale: f32,
        softcap: Option<f32>,
        k_t: &[f16],
        v_t: &[f16],
        mask: f32,
    ) {
        let mut s = ops.dot(k_t, q16) * scale;
        if let Some(c) = softcap {
            s = c * s.tanh();
        }
        s += mask;
        let (ms, vs) = if s > self.m {
            let ms = (self.m - s).exp();
            self.m = s;
            ops.scale(&mut self.acc, ms);
            (ms, 1.0)
        } else {
            (1.0, (s - self.m).exp())
        };
        ops.mad(&mut self.acc, v_t, vs);
        // One expression in ggml, so contracted: rounding it twice put
        // the denominator one ulp off on 2 of 192 heads of `kqv_out-0`.
        self.s = ops.sum_step(self.s, ms, vs);
    }

    /// Widens the accumulator into `out`, applies the sink, divides by
    /// `S`.
    pub(crate) fn finish(self, ops: F16Ops, out: &mut [f32], sink: Option<f32>) {
        let (m, mut s) = (self.m, self.s);
        for (o, a) in out.iter_mut().zip(&self.acc) {
            *o = a.to_f32();
        }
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
