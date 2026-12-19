//! ggml's small F32 matrix products and softmax, rounded as the pin's
//! CPU backend rounds them.
//!
//! A `ggml_mul_mat` over two F32 tensors takes one of two kernels on the
//! CPU (`ggml-cpu.c`, `ggml_compute_forward_mul_mat`): llamafile's
//! `tinyBLAS` when it accepts the shape ([`takes_sgemm`]), else
//! `ggml_vec_dot_f32` per output cell. The two reduce in different
//! orders, so which one ran is part of the answer. Both are written
//! here as plain scalar arithmetic in the order the vector code adds,
//! one product per lane, one FMA where the vector code fuses:
//!
//! - [`vec_dot`]: `ggml_vec_dot_f32` (`vec.cpp`). NEON: four registers
//!   of four fused lanes over 16-element steps, `GGML_F32x4_REDUCE`,
//!   `vaddvq_f32`, then the leftovers added UNfused (`sumf +=
//!   x[i]*y[i]`, measured against libllama `ee467158` on Apple silicon:
//!   a fused tail misses it by one ulp). AVX2: the same over eight
//!   lanes, closed by `GGML_F32x8_REDUCE`'s two `hadd`s, and the
//!   leftovers as GCC compiles them for CI's x86 oracle ([`tail`]).
//!   x86 without AVX: the SSE3 body ([`vec_dot_sse3`], #801), held to
//!   an SSE4.2-only libggml on CI's qemu Nehalem job.
//! - [`sgemm_dot`]: one `tinyBLAS` cell, one register of fused lanes
//!   over `KN`-element steps closed by `hsum` (`sgemm.cpp`).
//!
//! Elsewhere (no `GGML_SIMD`) `ggml_vec_dot_f32` sums f32 products in
//! f64 and llamafile is not built for F32; [`vec_dot`] and
//! [`takes_sgemm`] say so.
//!
//! Inkling 2's relative-bias table, router, depth mix and loop
//! controllers are the users (`frink_models::models::inkling2`), and
//! its attention over an f32 cache (`attention::ggml_kq`); DeepSeek-V4's
//! hyper-connections and block compressors are the others
//! (`frink_models::models::deepseek4`).

/// `(l0 + l1) + (l2 + l3)`: `vaddvq_f32` (two `FADDP`).
#[inline]
fn vaddvq(l: [f32; 4]) -> f32 {
    (l[0] + l[1]) + (l[2] + l[3])
}

/// `GGML_F32x8_REDUCE`'s close of one `__m256`: low half plus high half,
/// then two `_mm_hadd_ps`.
#[inline]
fn hadd8(l: [f32; 8]) -> f32 {
    let t = [l[0] + l[4], l[1] + l[5], l[2] + l[6], l[3] + l[7]];
    (t[0] + t[1]) + (t[2] + t[3])
}

/// `ggml_vec_dot_f32(n, &s, x, y)` as the host's ggml computes it.
pub fn vec_dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "vec_dot: rows differ in width");
    match F32Body::host() {
        F32Body::Neon => vec_dot_neon(x, y),
        F32Body::Avx => vec_dot_avx(x, y),
        F32Body::Sse3 => vec_dot_sse3(x, y),
        F32Body::Scalar => x.iter().zip(y).map(|(a, b)| f64::from(a * b)).sum::<f64>() as f32,
    }
}

/// [`vec_dot_lanes`] over AVX's eight lanes, compiled for FMA where the
/// host has it: without the target feature every `mul_add` is a libm
/// call. The same arithmetic either way.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn vec_dot_avx(x: &[f32], y: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "fma,avx")]
        fn fused(x: &[f32], y: &[f32]) -> f32 {
            vec_dot_lanes::<8>(x, y, hadd8_any, LOOP_VF, true)
        }
        if loop_contracts() {
            // SAFETY: `loop_contracts` is the FMA probe on x86, and this
            // body runs only where AVX was detected (`F32Body::host`),
            // the two features `fused` needs. Its scalar twin is the
            // call below, the same generic body.
            return unsafe { fused(x, y) };
        }
    }
    vec_dot_lanes::<8>(x, y, hadd8_any, LOOP_VF, loop_contracts())
}

/// The body the host's ggml builds `ggml_vec_dot_f32` with: its
/// `GGML_SIMD` mapping, which on x86 follows the widest set the build
/// has. An x86 host without AVX runs a build without it, whose mapping
/// is SSE3's (#801); without SSE3 there is no `GGML_SIMD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F32Body {
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    Neon,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Avx,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Sse3,
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    Scalar,
}

impl F32Body {
    /// Probed once per process.
    fn host() -> Self {
        static BODY: std::sync::OnceLock<F32Body> = std::sync::OnceLock::new();
        *BODY.get_or_init(|| {
            #[cfg(target_arch = "aarch64")]
            {
                F32Body::Neon
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx") {
                    F32Body::Avx
                } else if std::is_x86_feature_detected!("sse3") {
                    F32Body::Sse3
                } else {
                    F32Body::Scalar
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                F32Body::Scalar
            }
        })
    }
}

/// `ggml_vec_dot_f32`'s NEON form wherever it runs (the one-chunk flash
/// attention's dot widens K and calls it, `attention::ggml_fa`).
pub fn vec_dot_neon(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "vec_dot: rows differ in width");
    // Every arm64 build has FMA, so the tail contracts on any host
    // that emulates this form.
    vec_dot_lanes::<4>(x, y, vaddvq_any, LOOP_VF, true)
}

/// `ggml_vec_dot_f32`'s `GGML_SIMD` body on an SSE3 build without AVX
/// (`simd-mappings.h`'s `__SSE3__` branch, a Nehalem): `GGML_F32_ARR`
/// is 8 registers of 4 lanes over 32-element steps, `GGML_F32x4_FMA`
/// is `_mm_add_ps(_mm_mul_ps(b, c), a)` (no FMA, so unfused),
/// `GGML_F32x4_REDUCE` folds the registers at offsets 4, 2 and 1 and
/// closes with two `_mm_hadd_ps`, and the leftovers are `sumf +=
/// x[i]*y[i]` in f32, which GCC cannot contract without FMA. [`vec_dot`]
/// takes it on such a host (#801), and the one-chunk flash attention's
/// f16 dot widens K and calls it there (`attention::ggml_fa`, #786).
pub fn vec_dot_sse3(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "vec_dot: rows differ in width");
    const EPR: usize = 4;
    const ARR: usize = 8;
    let step = ARR * EPR;
    let np = x.len() - x.len() % step;
    let mut sum = [[0f32; EPR]; ARR];
    for i in (0..np).step_by(step) {
        for (j, reg) in sum.iter_mut().enumerate() {
            for (l, lane) in reg.iter_mut().enumerate() {
                let e = i + j * EPR + l;
                *lane += x[e] * y[e];
            }
        }
    }
    for off in [4, 2, 1] {
        for i in 0..off {
            for l in 0..EPR {
                sum[i][l] += sum[off + i][l];
            }
        }
    }
    // `_mm_hadd_ps(x0, x0)` is `[x0+x1, x2+x3, ..]`; the second `hadd`'s
    // lane 0 adds those two.
    let r = sum[0];
    let mut sumf = (r[0] + r[1]) + (r[2] + r[3]);
    for (a, b) in x[np..].iter().zip(&y[np..]) {
        sumf += a * b;
    }
    sumf
}

fn vaddvq_any(l: &[f32]) -> f32 {
    vaddvq([l[0], l[1], l[2], l[3]])
}

fn hadd8_any(l: &[f32]) -> f32 {
    hadd8(std::array::from_fn(|i| l[i]))
}

/// The `GGML_SIMD` body: `ARR` (4) registers of `EPR` fused lanes per
/// `4 * EPR`-element step, `x[0] += x[2]; x[1] += x[3]; x[0] += x[1]`,
/// the register closed by `close`, then the unfused leftovers.
#[inline(always)] // into a caller's target features
fn vec_dot_lanes<const EPR: usize>(
    x: &[f32],
    y: &[f32],
    close: fn(&[f32]) -> f32,
    vf: usize,
    fused: bool,
) -> f32 {
    let (reg, np) = lanes::<EPR>(x, y);
    tail(close(&reg), &x[np..], &y[np..], vf, fused)
}

/// Four registers of `EPR` fused lanes over every whole `4 * EPR`-element
/// step, folded to one as `x[0] += x[2]; x[1] += x[3]; x[0] += x[1]`;
/// with the count of elements they cover. The body both
/// `ggml_vec_dot_f32` and `ggml_vec_dot_bf16` (`ggml_bf16`) run on AVX2.
#[inline(always)]
pub(crate) fn lanes<const EPR: usize>(x: &[f32], y: &[f32]) -> ([f32; EPR], usize) {
    const ARR: usize = 4;
    let step = ARR * EPR;
    let np = x.len() - x.len() % step;
    let mut sum = [[0f32; EPR]; ARR];
    for i in (0..np).step_by(step) {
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
    (sum[0], np)
}

/// `ggml_vec_sum_f32` (`ggml_sum_rows`): `vDSP_sve` where ggml is built
/// with Accelerate (every macOS build at the pin), the sum in f64
/// elsewhere.
///
/// `vDSP_sve` is called by name because its order is its own: up to 15
/// elements one lane of four per element, at 128 (a DeepSeek-V4 block)
/// registers taken out of order, as measured on an M5 Max.
pub fn vec_sum(x: &[f32]) -> f32 {
    #[cfg(target_os = "macos")]
    {
        #[link(name = "Accelerate", kind = "framework")]
        unsafe extern "C" {
            fn vDSP_sve(a: *const f32, ia: isize, c: *mut f32, n: usize);
        }
        let mut sum = 0f32;
        // SAFETY: reads `x.len()` elements of `x` at stride 1 and writes
        // the one float behind `sum`. Held to the f64 sum and, at eight
        // elements, to the lane order in
        // `vec_sum_follows_the_target_os`.
        unsafe { vDSP_sve(x.as_ptr(), 1, &mut sum, x.len()) };
        sum
    }
    #[cfg(not(target_os = "macos"))]
    {
        x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32
    }
}

/// A scalar C loop `float s = 0; for i: s += x[i]*y[i];` in ggml's CPU
/// backend as the reference's compiler builds it at the pin ([`tail`]
/// from zero), e.g. `ggml_ssm_conv`'s window dot.
pub fn scalar_loop_dot(x: &[f32], y: &[f32]) -> f32 {
    tail(0.0, x, y, LOOP_VF, loop_contracts())
}

/// The granule below which a strict float reduction loop is left
/// scalar: four, on both hosts the reference is built on.
///
/// - Apple clang (arm64) vectorizes four lanes at a time.
/// - GCC (CI's x86 oracle; 12.2 read at `-O3 -mavx2 -mfma`) vectorizes
///   eight at a time, then one epilogue of four, and leaves the last
///   `n % 4` scalar. Eight and four are both rounded products added in
///   order, so the split is the same as four's. Clang's x86 width of
///   eight is NOT what the oracle runs (#759: `ggml_vec_dot_f32`'s
///   leftovers over the depth mix past the loop parted from libllama).
const LOOP_VF: usize = 4;

/// The leftover loop `sumf += x[i]*y[i]` as the reference's compiler
/// builds it: vectorized with the products rounded and added in order
/// (a strict reduction keeps the order and cannot fuse), and the last
/// `len % vf` elements scalar, where the add contracts into an FMA if
/// the build has one (`fused`: [`loop_contracts`] for the host's own
/// build). Measured against libllama
/// `ee467158` on Apple silicon (a 4-element row sums unfused, a
/// 2-element one fused), on x86 under GCC (#759), and on x86 without
/// FMA, where nothing contracts (the qemu Nehalem job, #811).
#[inline(always)]
fn tail(mut sumf: f32, x: &[f32], y: &[f32], vf: usize, fused: bool) -> f32 {
    let split = x.len() - x.len() % vf;
    for (a, b) in x[..split].iter().zip(&y[..split]) {
        sumf += a * b;
    }
    for (a, b) in x[split..].iter().zip(&y[split..]) {
        sumf = if fused {
            a.mul_add(*b, sumf)
        } else {
            sumf + a * b
        };
    }
    sumf
}

/// Whether the host's ggml build contracts `s + a*b` in a scalar loop:
/// clang on arm64 always has FMA; GCC on x86 contracts only when the
/// build targets FMA, which a host without it is not built for (#811).
/// Probed once per process.
fn loop_contracts() -> bool {
    static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FUSED.get_or_init(|| {
        #[cfg(target_arch = "aarch64")]
        {
            true
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            false
        }
    })
}

/// `a*b + c` in a scalar expression of ggml's CPU backend, contracted
/// into an FMA where the host's build contracts ([`loop_contracts`]).
pub fn contracted(a: f32, b: f32, c: f32) -> f32 {
    if loop_contracts() {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `sum + a*b` as one step of a running sum (`sum += a*b` in a loop) of
/// ggml's CPU backend: `ggml_dsv4_hc_pre`/`_post` over the streams,
/// `ggml_lightning_indexer` over the heads.
///
/// The reference's compilers build that loop differently: Apple clang
/// fuses each step on arm64, GCC 13 on x86 (CI's oracle) rounds the
/// product and adds it, with FMA enabled. So this is not [`contracted`],
/// which GCC does apply to a single `a*b + c`, as in
/// `ggml_dsv4_hc_comb`.
#[inline]
pub fn running_sum(sum: f32, a: f32, b: f32) -> f32 {
    if cfg!(target_arch = "aarch64") {
        a.mul_add(b, sum)
    } else {
        sum + a * b
    }
}

/// `y[i] += x[i]*v`, each element one step of its own [`running_sum`].
pub fn add_scaled(y: &mut [f32], x: &[f32], v: f32) {
    assert_eq!(y.len(), x.len(), "add_scaled: rows differ in width");
    for (y, &x) in y.iter_mut().zip(x) {
        *y = running_sum(*y, x, v);
    }
}

/// `ggml_vec_mad_f32`: `y[i] += x[i]*v`, each element one [`contracted`].
/// Not [`add_scaled`], whose products GCC rounds first on x86.
pub fn vec_mad(y: &mut [f32], x: &[f32], v: f32) {
    assert_eq!(y.len(), x.len(), "vec_mad: rows differ in width");
    #[cfg(target_arch = "x86_64")]
    {
        // Without the target feature every `mul_add` is a libm call.
        #[target_feature(enable = "fma,avx")]
        fn fused(y: &mut [f32], x: &[f32], v: f32) {
            for (y, &x) in y.iter_mut().zip(x) {
                *y = x.mul_add(v, *y);
            }
        }
        if std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx") {
            // SAFETY: both features were just detected, the one
            // requirement `fused` has; its scalar twin is `contracted`
            // (`vec_mad_is_contracted_element_by_element`).
            unsafe { fused(y, x, v) };
            return;
        }
    }
    for (y, &x) in y.iter_mut().zip(x) {
        *y = running_sum(*y, x, v);
    }
}

/// One `tinyBLAS` cell: `KN` fused lanes over `KN`-element steps, then
/// `hsum`. On x86 a remainder is loaded zero-padded and fused like a
/// full step (`load_partial`); on NEON `tinyBLAS` refuses such a `k`
/// ([`takes_sgemm`]).
pub fn sgemm_dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "sgemm_dot: rows differ in width");
    if cfg!(target_arch = "aarch64") {
        let mut c = [0f32; 4];
        for (xs, ys) in x.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0) {
            for ((acc, a), b) in c.iter_mut().zip(xs).zip(ys) {
                *acc = a.mul_add(*b, *acc);
            }
        }
        vaddvq(c)
    } else {
        let mut c = [0f32; 8];
        for (xs, ys) in x.chunks(8).zip(y.chunks(8)) {
            for (l, (a, b)) in xs.iter().zip(ys).enumerate() {
                c[l] = a.mul_add(*b, c[l]);
            }
        }
        hsum8(c)
    }
}

/// `hsum(__m256)` (`sgemm.cpp`), and `ggml_vec_dot_bf16`'s AVX2 close
/// (`vec.cpp`), which spells the same steps out: high half plus low
/// half, then `movehl` and `movehdup`.
pub(crate) fn hsum8(c: [f32; 8]) -> f32 {
    let t = [c[4] + c[0], c[5] + c[1], c[6] + c[2], c[7] + c[3]];
    (t[0] + t[2]) + (t[1] + t[3])
}

/// Whether `ggml_mul_mat` of an `[k, m]` F32 tensor by a contiguous
/// `[k, n]` F32 one goes to `tinyBLAS` (`llamafile_sgemm` and
/// `tinyBLAS::matmul` at the pin): two columns or more, four on NEON,
/// `k` whole steps on NEON, and `m` a multiple of 4.
pub fn takes_sgemm(m: usize, n: usize, k: usize) -> bool {
    if cfg!(target_arch = "aarch64") {
        n >= 4 && k.is_multiple_of(4) && m.is_multiple_of(4)
    } else if cfg!(target_arch = "x86_64") {
        n >= 2 && m.is_multiple_of(4)
    } else {
        false
    }
}

/// Row `r` of `ggml_mul_mat(a, b)` for one column `b_col` of a `[k, n]`
/// right-hand side: `a_rows` is the `[m, k]` left-hand side row-major.
pub fn mul_mat_col(a_rows: &[f32], k: usize, b_col: &[f32], n: usize) -> Vec<f32> {
    let m = a_rows.len() / k;
    let sgemm = takes_sgemm(m, n, k);
    a_rows
        .chunks_exact(k)
        .map(|row| {
            if sgemm {
                sgemm_dot(row, b_col)
            } else {
                vec_dot(row, b_col)
            }
        })
        .collect()
}

/// `ggml_v_expf` one lane at a time, the NEON and AVX2 forms alike
/// (`vec.h`). An argument whose power of two is past the normal range
/// (`|n| > 126`, e.g. a masked cell's `-inf`) takes the vector's scaled
/// path: zero or infinity past `|n| > 192`, else `(s2 + s2*j) * s1`.
/// A lane in the normal range rounds the same on either path.
pub fn v_expf(x: f32) -> f32 {
    use crate::vexp::*;
    let z = x.mul_add(EXP_LOG2E, EXP_SHIFT);
    let n = z - EXP_SHIFT;
    let b = (-n).mul_add(EXP_LN2_LO, (-n).mul_add(EXP_LN2_HI, x));
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(1.0f32.to_bits()));
    let u = b * b;
    let j = EXP_C4
        .mul_add(b, EXP_C3)
        .mul_add(u, EXP_C2.mul_add(b, EXP_C1))
        .mul_add(u, EXP_C0 * b);
    if n.abs() <= 126.0 {
        return j.mul_add(k, k);
    }
    let d: u32 = if n <= 0.0 { 0x8200_0000 } else { 0 };
    let s1 = f32::from_bits(d.wrapping_add(0x7f00_0000));
    if n.abs() > 192.0 {
        return s1 * s1;
    }
    let s2 = f32::from_bits(e.wrapping_sub(d));
    s2.mul_add(j, s2) * s1
}

/// The lanes `ggml_vec_soft_max_f32` exponentiates together: four on
/// NEON (closed by `vaddvq_f32`), eight on AVX2 + FMA (closed by
/// `_mm256_extractf128_ps`, `movehl` and `movehdup`, [`hsum8`]'s
/// order), none elsewhere.
const SOFT_MAX_LANES: usize = if cfg!(target_arch = "aarch64") {
    4
} else if cfg!(target_arch = "x86_64") {
    8
} else {
    0
};

/// `ggml_vec_soft_max_f32(n, x, x, max)` (`vec.cpp`): each element
/// becomes `exp(x - max)` in place and the sum is returned. Whole groups
/// of [`SOFT_MAX_LANES`] go through [`v_expf`], each group closed as its
/// ISA closes a register (`vaddvq_f32` on NEON, [`hsum8`] on AVX2) and
/// added to an f64; the rest through libm `expf`, one by one. Both the
/// row softmax and the tiled flash-attention kernel's tile softmax are
/// this one routine upstream, and here.
pub fn vec_soft_max(x: &mut [f32], max: f32) -> f64 {
    let mut sum = 0f64;
    let mut i = 0;
    if SOFT_MAX_LANES > 0 {
        while i + SOFT_MAX_LANES <= x.len() {
            let group = &mut x[i..i + SOFT_MAX_LANES];
            for v in group.iter_mut() {
                *v = v_expf(*v - max);
            }
            let s = if SOFT_MAX_LANES == 4 {
                vaddvq([group[0], group[1], group[2], group[3]])
            } else {
                hsum8(std::array::from_fn(|l| group[l]))
            };
            sum += f64::from(s);
            i += SOFT_MAX_LANES;
        }
    }
    for v in &mut x[i..] {
        *v = (*v - max).exp();
        sum += f64::from(*v);
    }
    sum
}

/// `ggml_soft_max_ext(x, NULL, scale, 0)` over one row: [`soft_max_ext`]
/// with no mask and no sink.
pub fn soft_max(x: &mut [f32], scale: f32) {
    soft_max_ext(x, scale, None, None);
}

/// `ggml_soft_max_ext(x, mask, scale, 0)` with `ggml_soft_max_add_sinks`
/// over one row (`ggml_compute_forward_soft_max_f32`, `ops.cpp`): the
/// row scaled, the mask cell added (`-inf` for a key the query does not
/// see), its max (raised to the sink when there is one),
/// `ggml_vec_soft_max_f32` (whole groups of [`SOFT_MAX_LANES`] through
/// [`v_expf`], each group's sum added to an f64, `expf` for the rest),
/// `expf(sink - max)` added to the sum, then each term times
/// `(float)(1.0/sum)`.
pub fn soft_max_ext(x: &mut [f32], scale: f32, mask: Option<&[f32]>, sink: Option<f32>) {
    for v in x.iter_mut() {
        *v *= scale;
    }
    if let Some(mask) = mask {
        assert_eq!(mask.len(), x.len(), "soft_max_ext: one mask cell a score");
        for (v, m) in x.iter_mut().zip(mask) {
            *v += m;
        }
    }
    let mut max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if let Some(s) = sink {
        max = if max > s { max } else { s };
    }
    let mut sum = vec_soft_max(x, max);
    if let Some(s) = sink {
        sum += f64::from((s - max).exp());
    }
    let inv = (1.0 / sum) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values whose products and sums round differently fused and
    /// unfused, so each order below is told apart from the others.
    fn rows(n: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
        let x = (0..n)
            .map(|i| ((i as u32 * 7 + seed) as f32 * 0.37).sin() * 1.7)
            .collect();
        let y = (0..n)
            .map(|i| ((i as u32 * 3 + seed) as f32 * 0.11).cos() * 0.9)
            .collect();
        (x, y)
    }

    /// The SSE3 body accumulates unfused, in the registers and in the
    /// leftovers: `-1` then `(1 + 2^-12)^2` into one lane is `2^-11`
    /// with the product rounded first, `2^-11 + 2^-24` fused (the NEON
    /// form). Element 32 is register 0, lane 0 of the second step; of
    /// 33 elements it is the one leftover.
    #[test]
    fn the_sse3_body_and_its_leftovers_are_unfused() {
        let a = 1.0 + 2f32.powi(-12);
        for n in [64, 33] {
            let mut x = vec![0f32; n];
            let mut y = vec![0f32; n];
            (x[0], y[0]) = (1.0, -1.0);
            (x[32], y[32]) = (a, a);
            assert_eq!(vec_dot_sse3(&x, &y), 2f32.powi(-11), "n = {n}");
            assert_eq!(
                vec_dot_neon(&x, &y),
                2f32.powi(-11) + 2f32.powi(-24),
                "n = {n}"
            );
        }
    }

    /// The leftover loop: the products of every whole group of
    /// four (on x86 too: GCC, #759) added unfused in order, the rest fused
    /// where the build has FMA (unfused without, #811). Measured: a
    /// 4-wide `attn_rel_bias` row and an 8-wide head are unfused, a
    /// 2-state depth mix fused (libllama `ee467158`, Apple silicon). The
    /// SSE3 body, without FMA, adds them all unfused (#801).
    #[test]
    fn the_leftover_loop_is_unfused_by_groups_and_fused_after() {
        for n in [1, 2, 3, 4, 6, 8, 12] {
            let (x, y) = rows(n, n as u32);
            let split = n - n % 4;
            let mut want = 0f32;
            for i in 0..split {
                want += x[i] * y[i];
            }
            for i in split..n {
                want = x[i].mul_add(y[i], want);
            }
            // A build without FMA contracts nothing (#811), and the SSE3
            // body (x86 without AVX) adds every leftover unfused
            // ([`vec_dot_sse3`], #801).
            let unfused = x.iter().zip(&y).fold(0f32, |s, (a, b)| s + a * b);
            let want_loop = if loop_contracts() { want } else { unfused };
            let want_dot = if F32Body::host() == F32Body::Sse3 {
                unfused
            } else {
                want_loop
            };
            assert_eq!(vec_dot(&x, &y).to_bits(), want_dot.to_bits(), "n = {n}");
            assert_eq!(
                scalar_loop_dot(&x, &y).to_bits(),
                want_loop.to_bits(),
                "n = {n}"
            );
        }
        // The two halves must disagree somewhere, or this pins nothing.
        let differs = (1..64u32).any(|s| {
            let (x, y) = rows(4, s);
            let fused = x.iter().zip(&y).fold(0f32, |a, (p, q)| p.mul_add(*q, a));
            fused.to_bits() != scalar_loop_dot(&x, &y).to_bits()
        });
        assert!(differs);
    }

    /// The vector body on NEON: four registers of four fused lanes per
    /// 16 elements, `x0 += x2; x1 += x3; x0 += x1`, then `vaddvq`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_neon_body_reduces_as_ggml_f32x4_reduce() {
        let (x, y) = rows(32, 5);
        let mut s = [[0f32; 4]; 4];
        for i in (0..32).step_by(16) {
            for (j, reg) in s.iter_mut().enumerate() {
                for (l, lane) in reg.iter_mut().enumerate() {
                    let e = i + 4 * j + l;
                    *lane = x[e].mul_add(y[e], *lane);
                }
            }
        }
        let r: [f32; 4] = std::array::from_fn(|l| (s[0][l] + s[2][l]) + (s[1][l] + s[3][l]));
        let want = (r[0] + r[1]) + (r[2] + r[3]);
        assert_eq!(vec_dot(&x, &y).to_bits(), want.to_bits());
    }

    /// `tinyBLAS` on NEON: one register of fused lanes, then `vaddvq`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a_tinyblas_cell_is_one_register_of_fused_lanes() {
        let (x, y) = rows(32, 9);
        let mut c = [0f32; 4];
        for i in (0..32).step_by(4) {
            for (l, lane) in c.iter_mut().enumerate() {
                *lane = x[i + l].mul_add(y[i + l], *lane);
            }
        }
        assert_eq!(
            sgemm_dot(&x, &y).to_bits(),
            ((c[0] + c[1]) + (c[2] + c[3])).to_bits()
        );
        let differs = (0..64u32).any(|s| {
            let (x, y) = rows(32, s);
            vec_dot(&x, &y) != sgemm_dot(&x, &y)
        });
        assert!(differs, "the two kernels must round differently somewhere");
    }

    /// `llamafile_sgemm` takes two columns or more (four on NEON), whole
    /// `KN` steps on NEON, and rows in fours.
    #[test]
    fn tinyblas_takes_the_shapes_llamafile_accepts() {
        assert!(
            !takes_sgemm(128, 1, 2304),
            "a decode token is ggml_vec_dot_f32"
        );
        if cfg!(target_arch = "aarch64") {
            assert!(takes_sgemm(128, 5, 2304), "a 5-token prompt is tinyBLAS");
            assert!(
                !takes_sgemm(1025, 24, 16),
                "m % 4 refused (the relative bias)"
            );
            assert!(!takes_sgemm(1, 32, 2), "k % 4 refused (the depth mix)");
            assert!(
                !takes_sgemm(128, 3, 2304),
                "fewer than four columns refused"
            );
        }
    }

    /// `ggml_sum_rows` follows the host's ggml: `vDSP_sve` on macOS (at
    /// eight elements lane `i % 4`, then `vaddvq`), an f64 loop elsewhere,
    /// which is what CI's Linux oracle runs. The other lengths are sums
    /// of every element once.
    #[test]
    fn vec_sum_follows_the_target_os() {
        // Weights whose two sums round apart, so the test can tell them.
        let (x, f64_sum, vdsp) = (0..256u32)
            .map(|seed| {
                let x: Vec<f32> = (0..8)
                    .map(|i| 0.1 + ((i * 13 + seed) as f32 * 1.3).sin() * 0.07)
                    .collect();
                let f64_sum = x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
                let l: [f32; 4] = std::array::from_fn(|i| x[i] + x[i + 4]);
                (x, f64_sum, (l[0] + l[1]) + (l[2] + l[3]))
            })
            .find(|(_, a, b)| a != b)
            .expect("some eight weights sum differently in the two orders");
        let want = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            vdsp
        } else {
            f64_sum
        };
        assert_eq!(vec_sum(&x).to_bits(), want.to_bits());
        for n in [0, 1, 3, 6, 128, 131] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 37 + 5) as f32 * 0.7).sin()).collect();
            let exact = x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
            assert!((vec_sum(&x) - exact).abs() < 1e-5, "{n} elements");
        }
    }

    /// `ggml_mul_mat`'s kernel follows the shape: a prompt ubatch of five
    /// tokens through a `[32, 4]` router takes `tinyBLAS` on NEON, a
    /// decode token `ggml_vec_dot_f32`.
    #[test]
    fn mul_mat_col_takes_the_kernel_the_shape_selects() {
        let (a, x) = (0..256u32)
            .map(|seed| {
                let (a, _) = rows(4 * 32, seed);
                let (x, _) = rows(32, seed + 1);
                (a, x)
            })
            .find(|(a, x)| {
                a.as_chunks::<32>()
                    .0
                    .iter()
                    .any(|r| vec_dot(r, x) != sgemm_dot(r, x))
            })
            .expect("the two kernels round apart somewhere");
        let decode = mul_mat_col(&a, 32, &x, 1);
        let prompt = mul_mat_col(&a, 32, &x, 5);
        for (r, row) in a.as_chunks::<32>().0.iter().enumerate() {
            assert_eq!(decode[r].to_bits(), vec_dot(row, &x).to_bits());
            let want = if takes_sgemm(4, 5, 32) {
                sgemm_dot(row, &x)
            } else {
                vec_dot(row, &x)
            };
            assert_eq!(prompt[r].to_bits(), want.to_bits());
        }
        if cfg!(target_arch = "aarch64") {
            assert_ne!(decode, prompt);
        }
    }

    #[test]
    fn v_expf_is_expf_to_within_an_ulp() {
        for i in -200..=0 {
            let x = i as f32 * 0.37;
            let (a, b) = (v_expf(x), x.exp());
            assert!((a - b).abs() <= b * 2.0 * f32::EPSILON, "{x}: {a} vs {b}");
        }
    }

    /// Groups of four through `ggml_v_expf` and `vaddvq` on NEON, the
    /// rest through `expf`; the sum's reciprocal in f64.
    #[test]
    fn soft_max_takes_v_expf_for_whole_groups() {
        let mut x = [1.0f32, 2.0, 3.0, 0.5, -1.0];
        let mut want = x;
        let scale = 0.7f32;
        for v in want.iter_mut() {
            *v *= scale;
        }
        let max = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let neon = cfg!(target_arch = "aarch64");
        let mut sum = 0f64;
        for (i, v) in want.iter_mut().enumerate() {
            *v = if neon && i < 4 {
                v_expf(*v - max)
            } else {
                (*v - max).exp()
            };
        }
        if neon {
            sum += f64::from((want[0] + want[1]) + (want[2] + want[3]));
            sum += f64::from(want[4]);
        } else {
            sum = want.iter().map(|&v| f64::from(v)).sum();
        }
        let inv = (1.0 / sum) as f32;
        for v in want.iter_mut() {
            *v *= inv;
        }
        soft_max(&mut x, scale);
        for (a, b) in x.iter().zip(&want) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// Past the normal range `ggml_v_expf` takes its scaled path: a
    /// masked cell's `-inf` is exactly 0 (not the NaN the fast path
    /// makes of it), and an argument between `-126 ln 2` and `-192 ln 2`
    /// is still close to `expf`.
    #[test]
    fn v_expf_takes_the_scaled_path_past_the_normal_range() {
        assert_eq!(v_expf(f32::NEG_INFINITY).to_bits(), 0);
        assert_eq!(v_expf(-200.0).to_bits(), 0);
        for i in 0..40 {
            let x = -88.0 - i as f32 * 0.37;
            let (a, b) = (v_expf(x), x.exp());
            assert!((a - b).abs() <= b * 1e-5 + 1e-44, "{x}: {a} vs {b}");
        }
    }

    /// The two row updates differ where the reference's compilers do: a
    /// `ggml_vec_mad_f32` is contracted on every host, and a running sum
    /// is fused by clang on arm64 and rounded product first by GCC.
    #[test]
    fn a_mad_is_contracted_and_a_running_sum_follows_the_compiler() {
        let x: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        let y0: Vec<f32> = (0..37).map(|i| (i as f32 * 0.91).cos()).collect();
        let (mut mad, mut sum) = (y0.clone(), y0.clone());
        vec_mad(&mut mad, &x, 0.333);
        add_scaled(&mut sum, &x, 0.333);
        let mut apart = 0;
        for i in 0..37 {
            let (fused, rounded) = (x[i].mul_add(0.333, y0[i]), y0[i] + x[i] * 0.333);
            apart += usize::from(fused != rounded);
            assert_eq!(mad[i].to_bits(), contracted(x[i], 0.333, y0[i]).to_bits());
            let want = if cfg!(target_arch = "aarch64") {
                fused
            } else {
                rounded
            };
            assert_eq!(sum[i].to_bits(), want.to_bits());
        }
        assert!(apart > 0, "the two roundings never differed");
    }

    /// `soft_max_ext` with a mask and a sink: the mask cell added after
    /// the scale, a masked cell weighing exactly 0, the sink raising the
    /// max and joining the sum through `expf`, and the groups of
    /// [`SOFT_MAX_LANES`] through `ggml_v_expf`.
    #[test]
    fn soft_max_ext_masks_and_takes_the_sink_into_max_and_sum() {
        let n = 21;
        let x0: Vec<f32> = (0..n).map(|i| (i as f32 * 0.71).sin() * 3.0).collect();
        let mask: Vec<f32> = (0..n)
            .map(|i| {
                if i % 5 == 3 {
                    f32::NEG_INFINITY
                } else {
                    (i as f32 * 0.3).cos()
                }
            })
            .collect();
        let (scale, sink) = (0.37f32, 4.5f32);
        let mut w: Vec<f32> = x0.iter().zip(&mask).map(|(v, m)| v * scale + m).collect();
        let max = w.iter().copied().fold(sink, f32::max);
        assert_eq!(max, sink, "the sink must be the max, or this pins nothing");
        let mut sum = 0f64;
        let lanes = SOFT_MAX_LANES.max(1);
        let whole = if SOFT_MAX_LANES == 0 {
            0
        } else {
            n - n % lanes
        };
        for g in w[..whole].chunks_mut(lanes) {
            for v in g.iter_mut() {
                *v = v_expf(*v - max);
            }
            sum += f64::from(if lanes == 4 {
                vaddvq([g[0], g[1], g[2], g[3]])
            } else {
                hsum8(std::array::from_fn(|l| g[l]))
            });
        }
        for v in &mut w[whole..] {
            *v = (*v - max).exp();
            sum += f64::from(*v);
        }
        sum += f64::from((sink - max).exp());
        let inv = (1.0 / sum) as f32;
        let want: Vec<f32> = w.iter().map(|v| v * inv).collect();
        let mut got = x0.clone();
        soft_max_ext(&mut got, scale, Some(&mask), Some(sink));
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "cell {i}");
            if i % 5 == 3 {
                assert_eq!(a.to_bits(), 0, "a masked cell weighs exactly 0");
            }
        }
    }
}
