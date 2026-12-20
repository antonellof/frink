//! One state row of `ggml_ssm_scan`, rounded as the reference's build
//! rounds it.
//!
//! `ggml_compute_forward_ssm_scan_f32` (`ggml-cpu/ops.cpp`) spells the
//! recurrence `s = s * dA + B * x_dt` and its dot with `C` with plain
//! products and sums, so which of them fuse is the compiler's choice.
//! Read off the pin's object code (#945), Apple clang on arm64 and GCC
//! 13.3 (CI's oracle's) on x86:
//!
//! | | NEON | AVX2 and FMA | SSE4.2 |
//! |---|---|---|---|
//! | Mamba-2, a whole step | 16 states, the state rounded twice | 32 states, the state fused: GCC contracts the intrinsics too | 32 states, nothing fused |
//! | the state in a scalar loop | fused | fused | not fused |
//! | the sum in a scalar loop, a batch's first token | fused past the last group of four only: clang vectorizes it | fused | not fused |
//! | the same, its later tokens | fused | fused | not fused |
//!
//! The first token reads the states it was given and writes them
//! elsewhere; every later one reads and writes ggml's output (`s0 = s`),
//! and clang's loop, which tests for that, then runs its scalar form. So
//! on arm64 a batch is not its tokens decoded one at a time, to the bit.
//!
//! Mamba-1 is a scalar loop throughout (`expf` stands in it), and so are
//! Mamba-2's states past the last whole step.

use crate::ggml_f32::{fold, hadd_pairs, unfused, LOOP_VF};

/// How one build of ggml rounds the scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScanBody {
    /// Every arm64 build without SVE.
    #[cfg_attr(not(any(test, target_arch = "aarch64")), allow(dead_code))]
    Neon,
    /// x86 with AVX and FMA.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    AvxFma,
    /// x86 with AVX and no FMA (Sandy and Ivy Bridge).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Avx,
    /// x86 without AVX.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Sse,
    /// A host ggml has no vector form for here.
    #[cfg_attr(any(target_arch = "aarch64", target_arch = "x86_64"), allow(dead_code))]
    Scalar,
}

/// One channel's operands: its states, the row's `B` and `C`, and the
/// channel's `x * dt`.
pub(super) struct StateRow<'a> {
    /// Whether the token is its batch's first.
    pub first: bool,
    pub s: &'a mut [f32],
    pub x_dt: f32,
    pub b: &'a [f32],
    pub c: &'a [f32],
}

/// The decay of a channel's states: `exp(dt * A)`, taken once a head
/// (Mamba-2) or once a state (Mamba-1), where the loop asks for state
/// `k`'s. The `exp` is the caller's: it and the softplus in `dt` are the
/// C library's, whose bits are not this file's to pin.
#[derive(Clone, Copy)]
pub(super) enum RowDecay<F> {
    Head(f32),
    State(F),
}

impl ScanBody {
    /// The host's, probed once per process.
    pub(super) fn host() -> Self {
        static BODY: std::sync::OnceLock<ScanBody> = std::sync::OnceLock::new();
        *BODY.get_or_init(|| {
            #[cfg(target_arch = "aarch64")]
            {
                ScanBody::Neon
            }
            #[cfg(target_arch = "x86_64")]
            {
                if !std::is_x86_feature_detected!("avx") {
                    ScanBody::Sse
                } else if std::is_x86_feature_detected!("fma") {
                    ScanBody::AvxFma
                } else {
                    ScanBody::Avx
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                ScanBody::Scalar
            }
        })
    }

    /// Advances the row's states and gives their dot with `C`.
    pub(super) fn run(self, row: StateRow<'_>, decay: RowDecay<impl Fn(usize) -> f32>) -> f32 {
        let n = row.s.len();
        assert!(row.b.len() == n && row.c.len() == n, "one B and C a state");
        match self {
            ScanBody::Neon => {
                let sum_vf = if row.first { LOOP_VF } else { 1 };
                advance::<4, 4>(row, decay, unfused, f32::mul_add, sum_vf)
            }
            ScanBody::AvxFma => avx_fma(row, decay),
            ScanBody::Avx => advance::<8, 4>(row, decay, unfused, unfused, 1),
            ScanBody::Sse => advance::<4, 8>(row, decay, unfused, unfused, 1),
            ScanBody::Scalar => advance::<1, 1>(row, decay, unfused, unfused, 1),
        }
    }
}

fn avx_fma(row: StateRow<'_>, decay: RowDecay<impl Fn(usize) -> f32>) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        // Without the target feature every `mul_add` is a libm call.
        #[target_feature(enable = "fma,avx")]
        fn fused(row: StateRow<'_>, decay: RowDecay<impl Fn(usize) -> f32>) -> f32 {
            advance::<8, 4>(row, decay, f32::mul_add, f32::mul_add, 1)
        }
        if std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx") {
            // SAFETY: both features were just detected, the one
            // requirement `fused` has; its scalar twin is the call
            // below, the same body without the target feature
            // (`the_avx_body_is_its_scalar_twin`).
            return unsafe { fused(row, decay) };
        }
    }
    advance::<8, 4>(row, decay, f32::mul_add, f32::mul_add, 1)
}

/// The scan of one row: for Mamba-2, `ARR` registers of `EPR` lanes over
/// every whole step, the state by `state_madd`, the sum by `madd`; then
/// the scalar loop over the states left, both by `madd`, but for a sum
/// the compiler vectorized, whose products are rounded and added in
/// order up to the last whole group of `sum_vf`.
#[inline(always)] // into a caller's target features
fn advance<const EPR: usize, const ARR: usize>(
    row: StateRow<'_>,
    decay: RowDecay<impl Fn(usize) -> f32>,
    state_madd: impl Fn(f32, f32, f32) -> f32,
    madd: impl Fn(f32, f32, f32) -> f32,
    sum_vf: usize,
) -> f32 {
    let StateRow { s, x_dt, b, c, .. } = row;
    let n = s.len();
    let (mut sum, mut np) = (0.0f32, 0);
    if let &RowDecay::Head(da) = &decay {
        let step = EPR * ARR;
        np = n - n % step;
        let mut acc = [[0.0f32; EPR]; ARR];
        for i in (0..np).step_by(step) {
            let s = &mut s[i..i + step];
            let (b, c) = (&b[i..i + step], &c[i..i + step]);
            for (j, reg) in acc.iter_mut().enumerate() {
                for (l, lane) in reg.iter_mut().enumerate() {
                    let e = j * EPR + l;
                    let v = state_madd(s[e], da, b[e] * x_dt);
                    *lane = madd(v, c[e], *lane);
                    s[e] = v;
                }
            }
        }
        if np > 0 {
            sum = hadd_pairs(fold(acc));
        }
    }
    let in_order = np + (n - np) / sum_vf * sum_vf;
    for k in np..n {
        let da = match &decay {
            RowDecay::Head(da) => *da,
            RowDecay::State(at) => at(k),
        };
        let v = madd(s[k], da, b[k] * x_dt);
        sum = if sum_vf > 1 && k < in_order {
            sum + v * c[k]
        } else {
            madd(v, c[k], sum)
        };
        s[k] = v;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_vectors::{
        ssm_scan_cases, ScanCase, AARCH64, AARCH64_I8MM, X86_AVX2, X86_GENERIC,
    };

    /// A row's decay out of `case`: the head's, or the row of states'.
    fn decay(case: &ScanCase, row: usize, head: usize) -> RowDecay<impl Fn(usize) -> f32 + '_> {
        let per_head = if case.per_state { case.d_state } else { 1 };
        let at = (row * ScanCase::HEADS + head) * per_head;
        let decays = &case.decay[at..at + per_head];
        if case.per_state {
            RowDecay::State(move |k: usize| decays[k])
        } else {
            RowDecay::Head(decays[0])
        }
    }

    /// `case` through `body`, a row of tokens at a time, as f32 bits:
    /// the outputs, then the state left.
    fn scan(body: ScanBody, case: &ScanCase) -> Vec<u32> {
        let (n, mut s) = (case.d_state, case.state.clone());
        let (heads, dim) = (ScanCase::HEADS, case.head_dim);
        let mut out = Vec::new();
        for r in 0..ScanCase::ROWS {
            for i in 0..heads * dim {
                let h = i / dim;
                let row = StateRow {
                    first: r == 0,
                    s: &mut s[i * n..(i + 1) * n],
                    x_dt: case.x[r * heads * dim + i] * case.softplus[r * heads + h],
                    b: &case.b[r * n..(r + 1) * n],
                    c: &case.c[r * n..(r + 1) * n],
                };
                out.push(body.run(row, decay(case, r, h)).to_bits());
            }
        }
        out.extend(s.iter().map(|v| v.to_bits()));
        out
    }

    /// Both generations, whole steps and every kind of leftover, a
    /// batch's first token and its later ones, to the bit. The softplus
    /// and the decays are the file's: `log1pf` differs between two
    /// releases of glibc, and with it every bit downstream.
    #[test]
    fn the_scan_is_libggmls_on_this_host() {
        let body = ScanBody::host();
        let files: &[&str] = match body {
            ScanBody::Neon => &[AARCH64, AARCH64_I8MM],
            ScanBody::AvxFma => &[X86_AVX2],
            ScanBody::Sse => &[X86_GENERIC],
            ScanBody::Avx | ScanBody::Scalar => &[],
        };
        for file in files {
            let cases = ssm_scan_cases(file);
            assert_eq!(cases.len(), 26);
            for case in cases {
                assert_eq!(scan(body, &case), case.out, "{body:?}, {case}");
            }
        }
    }

    /// The target feature changes no bit of the AVX body.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx_body_is_its_scalar_twin() {
        for case in ssm_scan_cases(X86_AVX2) {
            let (n, b, c) = (case.d_state, &case.b, &case.c);
            let (mut s, mut twin) = (case.state[..n].to_vec(), case.state[..n].to_vec());
            let row = |s| StateRow {
                first: true,
                s,
                x_dt: case.x[0],
                b: &b[..n],
                c: &c[..n],
            };
            let got = avx_fma(row(&mut s), decay(&case, 0, 0));
            let by = decay(&case, 0, 0);
            let want = advance::<8, 4>(row(&mut twin), by, f32::mul_add, f32::mul_add, 1);
            assert_eq!((got.to_bits(), s), (want.to_bits(), twin), "{case}");
        }
    }
}
