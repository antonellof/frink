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

/// The close of one register: [`hadd8`] over eight lanes, over four
/// `_mm_hadd_ps` twice, which is [`vaddvq`]'s order.
#[inline(always)]
pub(crate) fn hadd_pairs<const EPR: usize>(l: [f32; EPR]) -> f32 {
    match EPR {
        8 => hadd8_any(&l),
        4 => vaddvq_any(&l),
        _ => l.iter().sum(),
    }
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

/// [`vec_dot_lanes`] over AVX's eight lanes: fused where the host has
/// FMA, a product rounded and then added where it has not
/// (`GGML_F32x8_FMA` without `__FMA__`: Sandy and Ivy Bridge).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn vec_dot_avx(x: &[f32], y: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "fma,avx")]
        fn fused(x: &[f32], y: &[f32]) -> f32 {
            vec_dot_lanes::<8>(x, y, f32::mul_add, hadd8_any, LOOP_VF, true)
        }
        if loop_contracts() {
            // SAFETY: `loop_contracts` is the FMA probe on x86, and this
            // body runs only where AVX was detected (`F32Body::host`),
            // the two features `fused` needs. Its scalar twin is the
            // same generic body given `f32::mul_add`, not the unfused
            // call below, which rounds apart.
            return unsafe { fused(x, y) };
        }
    }
    vec_dot_lanes::<8>(x, y, unfused, hadd8_any, LOOP_VF, false)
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
    vec_dot_lanes::<4>(x, y, f32::mul_add, vaddvq_any, LOOP_VF, true)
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
    // `_mm_hadd_ps(x0, x0)` is `[x0+x1, x2+x3, ..]`; the second `hadd`'s
    // lane 0 adds those two.
    let r = fold(sum);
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

/// `add(mul(a, b), c)`: the product rounded first, as a build without
/// `__FMA__` spells its multiply-add.
#[inline(always)]
pub(crate) fn unfused(a: f32, b: f32, c: f32) -> f32 {
    a * b + c
}

/// The `GGML_SIMD` body: `ARR` (4) registers of `EPR` `madd` lanes per
/// `4 * EPR`-element step, `x[0] += x[2]; x[1] += x[3]; x[0] += x[1]`,
/// the register closed by `close`, then the unfused leftovers.
#[inline(always)] // into a caller's target features
fn vec_dot_lanes<const EPR: usize>(
    x: &[f32],
    y: &[f32],
    madd: impl Fn(f32, f32, f32) -> f32,
    close: fn(&[f32]) -> f32,
    vf: usize,
    fused: bool,
) -> f32 {
    let (reg, np) = lanes::<EPR>(x, y, madd);
    tail(close(&reg), &x[np..], &y[np..], vf, fused)
}

/// Four registers of `EPR` `madd` lanes over every whole `4 * EPR`-element
/// step, folded to one as `x[0] += x[2]; x[1] += x[3]; x[0] += x[1]`;
/// with the count of elements they cover. The body both
/// `ggml_vec_dot_f32` and `ggml_vec_dot_bf16` (`ggml_bf16`) run on AVX2.
#[inline(always)]
pub(crate) fn lanes<const EPR: usize>(
    x: &[f32],
    y: &[f32],
    madd: impl Fn(f32, f32, f32) -> f32,
) -> ([f32; EPR], usize) {
    const ARR: usize = 4;
    let step = ARR * EPR;
    let np = x.len() - x.len() % step;
    let mut sum = [[0f32; EPR]; ARR];
    for i in (0..np).step_by(step) {
        for (j, reg) in sum.iter_mut().enumerate() {
            for (l, lane) in reg.iter_mut().enumerate() {
                let e = i + j * EPR + l;
                *lane = madd(x[e], y[e], *lane);
            }
        }
    }
    (fold(sum), np)
}

/// `GGML_F32_VEC_REDUCE`'s registers down to one: the upper half added
/// onto the lower until one is left.
#[inline(always)]
pub(crate) fn fold<const EPR: usize, const ARR: usize>(mut sum: [[f32; EPR]; ARR]) -> [f32; EPR] {
    let mut off = ARR / 2;
    while off > 0 {
        for i in 0..off {
            for l in 0..EPR {
                sum[i][l] += sum[off + i][l];
            }
        }
        off /= 2;
    }
    sum[0]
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

/// [`scalar_loop_dot`] of `n` pairs that do not stand in two slices: the
/// conv's window, whose channel is a column of its rows.
#[inline(always)]
pub fn scalar_loop_dot_at(n: usize, at: impl Fn(usize) -> (f32, f32)) -> f32 {
    tail_at(0.0, n, LOOP_VF, loop_contracts(), at)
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
pub(crate) const LOOP_VF: usize = 4;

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
fn tail(sumf: f32, x: &[f32], y: &[f32], vf: usize, fused: bool) -> f32 {
    let y = &y[..x.len()];
    tail_at(sumf, x.len(), vf, fused, |i| (x[i], y[i]))
}

/// [`tail`] over `n` pairs, wherever they stand.
#[inline(always)]
fn tail_at(
    mut sumf: f32,
    n: usize,
    vf: usize,
    fused: bool,
    at: impl Fn(usize) -> (f32, f32),
) -> f32 {
    let split = n - n % vf;
    for i in 0..split {
        let (a, b) = at(i);
        sumf += a * b;
    }
    for i in split..n {
        let (a, b) = at(i);
        sumf = if fused {
            a.mul_add(b, sumf)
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
pub(crate) fn loop_contracts() -> bool {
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

/// One `tinyBLAS` cell: `KN` lanes over `KN`-element steps, then `hsum`.
/// The lanes are fused but on x86 without FMA (`madd`, `sgemm.cpp`). On x86 a remainder is loaded zero-padded and fused like a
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
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "fma,avx")]
            fn fused(x: &[f32], y: &[f32]) -> f32 {
                sgemm_cell8(x, y, f32::mul_add)
            }
            if std::is_x86_feature_detected!("fma") {
                // SAFETY: FMA was just detected, and it implies AVX. The
                // scalar twin is the same body given `f32::mul_add`, not
                // the unfused call below, which rounds apart.
                return unsafe { fused(x, y) };
            }
        }
        sgemm_cell8(x, y, unfused)
    }
}

/// [`sgemm_dot`]'s eight-lane cell with its `madd` given, into a
/// caller's target features.
#[inline(always)]
fn sgemm_cell8(x: &[f32], y: &[f32], madd: impl Fn(f32, f32, f32) -> f32) -> f32 {
    let mut c = [0f32; 8];
    for (xs, ys) in x.chunks(8).zip(y.chunks(8)) {
        for (l, (a, b)) in xs.iter().zip(ys).enumerate() {
            c[l] = madd(*a, *b, c[l]);
        }
    }
    hsum8(c)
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
/// `k` whole steps on NEON, and `m` a multiple of 4. On x86 only a build
/// with AVX has the F32 arm, and on ARM only one without i8mm and SVE:
/// `ggml-cpu.c` undefines `GGML_USE_LLAMAFILE` for those two (#918).
pub fn takes_sgemm(m: usize, n: usize, k: usize) -> bool {
    has_sgemm() && fits_sgemm(m, n, k)
}

/// Whether the host's ggml build has an F32 `tinyBLAS` at all.
pub(crate) fn has_sgemm() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        !std::arch::is_aarch64_feature_detected!("i8mm")
            && !std::arch::is_aarch64_feature_detected!("sve")
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx")
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

/// The shapes this architecture's F32 `tinyBLAS` accepts.
fn fits_sgemm(m: usize, n: usize, k: usize) -> bool {
    if cfg!(target_arch = "aarch64") {
        n >= 4 && k.is_multiple_of(4) && m.is_multiple_of(4)
    } else {
        n >= 2 && m.is_multiple_of(4)
    }
}

/// The dot `ggml_mul_mat` computes each cell of an `[k, m]` by `[k, n]`
/// F32 product with: [`sgemm_dot`] where [`takes_sgemm`], else
/// [`vec_dot`].
pub fn mul_mat_dot(m: usize, n: usize, k: usize) -> fn(&[f32], &[f32]) -> f32 {
    mul_mat_dot_on(has_sgemm(), m, n, k)
}

/// [`mul_mat_dot`] on a host whose build has an F32 `tinyBLAS`, or not.
pub(crate) fn mul_mat_dot_on(
    sgemm: bool,
    m: usize,
    n: usize,
    k: usize,
) -> fn(&[f32], &[f32]) -> f32 {
    if sgemm && fits_sgemm(m, n, k) {
        sgemm_dot
    } else {
        vec_dot
    }
}

/// Row `r` of `ggml_mul_mat(a, b)` for one column `b_col` of a `[k, n]`
/// right-hand side: `a_rows` is the `[m, k]` left-hand side row-major.
pub fn mul_mat_col(a_rows: &[f32], k: usize, b_col: &[f32], n: usize) -> Vec<f32> {
    let m = a_rows.len() / k;
    let dot = mul_mat_dot(m, n, k);
    a_rows.chunks_exact(k).map(|row| dot(row, b_col)).collect()
}

/// `ggml_v_expf` one lane at a time, the NEON and AVX2 forms alike
/// (`vec.h`). An argument whose power of two is past the normal range
/// (`|n| > 126`, e.g. a masked cell's `-inf`) takes the vector's scaled
/// path: zero or infinity past `|n| > 192`, else `(s2 + s2*j) * s1`.
/// A lane in the normal range rounds the same on either path.
pub fn v_expf(x: f32) -> f32 {
    v_expf_with(x, f32::mul_add)
}

/// [`v_expf`] with its `MADD` given: `_mm_fmadd_ps` in a build with FMA,
/// a product rounded and then added in one without.
#[inline(always)]
fn v_expf_with(x: f32, madd: impl Fn(f32, f32, f32) -> f32) -> f32 {
    use crate::vexp::*;
    let z = madd(x, EXP_LOG2E, EXP_SHIFT);
    let n = z - EXP_SHIFT;
    let b = madd(-n, EXP_LN2_LO, madd(-n, EXP_LN2_HI, x));
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(1.0f32.to_bits()));
    let u = b * b;
    let j = madd(
        madd(madd(EXP_C4, b, EXP_C3), u, madd(EXP_C2, b, EXP_C1)),
        u,
        EXP_C0 * b,
    );
    if n.abs() <= 126.0 {
        return madd(j, k, k);
    }
    let d: u32 = if n <= 0.0 { 0x8200_0000 } else { 0 };
    let s1 = f32::from_bits(d.wrapping_add(0x7f00_0000));
    if n.abs() > 192.0 {
        return s1 * s1;
    }
    let s2 = f32::from_bits(e.wrapping_sub(d));
    madd(s2, j, s2) * s1
}

/// The branch of `ggml_vec_soft_max_f32` a build takes: how many scores
/// it exponentiates together, how a register closes, and whether
/// `ggml_v_expf` is fused. (AVX-512 and SVE have branches of their own,
/// which no host takes here; ADR 0009.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SoftMaxBody {
    /// Four fused lanes, `vaddvq_f32`.
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    Neon,
    /// Eight fused lanes, [`hsum8`]'s order: AVX2 with FMA.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Avx2,
    /// Four lanes closed by `movehl` and `movehdup`: AVX without AVX2.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Avx { fma: bool },
    /// Four unfused lanes closed by neighbours, then `movehl`.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Sse2,
    /// `expf` for every score.
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    Scalar,
}

impl SoftMaxBody {
    fn host() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let fma = std::is_x86_feature_detected!("fma");
            if std::is_x86_feature_detected!("avx2") && fma {
                SoftMaxBody::Avx2
            } else if std::is_x86_feature_detected!("avx") {
                SoftMaxBody::Avx { fma }
            } else {
                SoftMaxBody::Sse2
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        if cfg!(target_arch = "aarch64") {
            SoftMaxBody::Neon
        } else {
            SoftMaxBody::Scalar
        }
    }
}

/// `ggml_vec_soft_max_f32(n, x, x, max)` (`vec.cpp`): each element
/// becomes `exp(x - max)` in place and the sum is returned. Whole groups
/// of the host's lanes ([`SoftMaxBody`]) go through [`v_expf`], each
/// group's sum added to an f64; the rest through libm `expf`, one by
/// one. Both the row softmax and the tiled flash-attention kernel's tile
/// softmax are this one routine upstream, and here.
pub fn vec_soft_max(x: &mut [f32], max: f32) -> f64 {
    vec_soft_max_as(SoftMaxBody::host(), x, max)
}

fn vec_soft_max_as(body: SoftMaxBody, x: &mut [f32], max: f32) -> f64 {
    let unfused = |a: f32, b: f32, c: f32| a * b + c;
    let movehl = |g: &[f32; 4]| (g[0] + g[2]) + (g[1] + g[3]);
    let (sum, done) = match body {
        SoftMaxBody::Neon => exp_groups(x, max, v_expf, |g: &[f32; 4]| vaddvq(*g)),
        SoftMaxBody::Avx2 => exp_groups(x, max, v_expf, |g: &[f32; 8]| hsum8(*g)),
        SoftMaxBody::Avx { fma: true } => exp_groups(x, max, v_expf, movehl),
        SoftMaxBody::Avx { fma: false } => exp_groups(x, max, |v| v_expf_with(v, unfused), movehl),
        SoftMaxBody::Sse2 => exp_groups(
            x,
            max,
            |v| v_expf_with(v, unfused),
            |g: &[f32; 4]| vaddvq(*g),
        ),
        SoftMaxBody::Scalar => (0.0, 0),
    };
    x[done..].iter_mut().fold(sum, |sum, v| {
        *v = (*v - max).exp();
        sum + f64::from(*v)
    })
}

/// `ggml_vec_silu_f32(n, x, x)` (`vec.cpp`) over one row, in place:
/// `ggml_v_silu`, `x / (1 + exp(-x))` through [`v_expf`], for whole
/// groups of the host's lanes ([`SoftMaxBody`]), and libm `expf` for the
/// values left over. The row is the tensor's first dimension, so a
/// caller hands over what one row of the graph's node holds: which
/// values are left over depends on it. `ggml_swiglu_split(g, y)`'s gate
/// has the same bits (`ggml_vec_swiglu_f32` multiplies after).
pub fn vec_silu(x: &mut [f32]) {
    vec_silu_as(SoftMaxBody::host(), x);
}

/// [`vec_silu`] of a copy: the factor a gate multiplies by.
pub fn silu_row(x: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    vec_silu(&mut out);
    out
}

fn vec_silu_as(body: SoftMaxBody, x: &mut [f32]) {
    let unfused = |a: f32, b: f32, c: f32| a * b + c;
    let done = match body {
        SoftMaxBody::Neon => silu_groups::<4>(x, v_expf),
        SoftMaxBody::Avx2 => silu_groups_avx2(x),
        SoftMaxBody::Avx { fma: true } => silu_groups::<4>(x, v_expf),
        SoftMaxBody::Avx { fma: false } | SoftMaxBody::Sse2 => {
            silu_groups::<4>(x, |v| v_expf_with(v, unfused))
        }
        SoftMaxBody::Scalar => 0,
    };
    for v in &mut x[done..] {
        *v /= 1.0 + (-*v).exp();
    }
}

/// The whole groups of `N` in `x` through `ggml_v_silu`: how many values
/// they cover.
#[inline(always)]
fn silu_groups<const N: usize>(x: &mut [f32], exp: impl Fn(f32) -> f32) -> usize {
    let (groups, _) = x.as_chunks_mut::<N>();
    for v in groups.iter_mut().flatten() {
        *v /= 1.0 + exp(-*v);
    }
    groups.len() * N
}

/// [`silu_groups`] of eight fused lanes. An x86 build's baseline has no
/// FMA, where each `mul_add` is a call into libm; on a host that has it
/// the same expressions are compiled for it.
fn silu_groups_avx2(x: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn fused(x: &mut [f32]) -> usize {
            silu_groups::<8>(x, |v| v_expf_with(v, |a, b, c| a.mul_add(b, c)))
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were detected on this CPU just above.
            return unsafe { fused(x) };
        }
    }
    silu_groups::<8>(x, v_expf)
}

/// The whole groups of `N` in `x`, exponentiated in place: the f64 sum of
/// the groups' closes, and how many scores they cover.
#[inline(always)]
fn exp_groups<const N: usize>(
    x: &mut [f32],
    max: f32,
    exp: impl Fn(f32) -> f32,
    close: impl Fn(&[f32; N]) -> f32,
) -> (f64, usize) {
    let (groups, _) = x.as_chunks_mut::<N>();
    let mut sum = 0f64;
    for g in groups.iter_mut() {
        for v in g.iter_mut() {
            *v = exp(*v - max);
        }
        sum += f64::from(close(g));
    }
    (sum, groups.len() * N)
}

/// `ggml_soft_max_ext(x, NULL, scale, 0)` over one row: [`soft_max_ext`]
/// with no mask and no sink.
pub fn soft_max(x: &mut [f32], scale: f32) {
    soft_max_ext(x, scale, None, None);
}

/// `ggml_soft_max_ext(x, mask, scale, max_bias)` with
/// `ggml_soft_max_add_sinks` over one row
/// (`ggml_compute_forward_soft_max_f32`, `ops.cpp`): the row scaled, the
/// mask cell (`-inf` for a key the query does not see) times `slope`
/// added in one [`contracted`] step (`slope` is the head's ALiBi slope,
/// 1 without ALiBi), its max (raised to the sink when there is one),
/// `ggml_vec_soft_max_f32` ([`vec_soft_max`]),
/// `expf(sink - max)` added to the sum, then each term times
/// `(float)(1.0/sum)`.
pub fn soft_max_ext(x: &mut [f32], scale: f32, mask: Option<(&[f32], f32)>, sink: Option<f32>) {
    for v in x.iter_mut() {
        *v *= scale;
    }
    if let Some((mask, slope)) = mask {
        assert_eq!(mask.len(), x.len(), "soft_max_ext: one mask cell a score");
        vec_mad(x, mask, slope);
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

mod columns;
mod norm;
mod wkv;
mod wkv6;
pub use columns::ColumnSums;
pub use norm::norm;
pub use wkv::{wkv7, WkvRows, WKV_STEP};
pub use wkv6::{wkv6, Wkv6Rows};

#[cfg(test)]
mod libggml_tests;
#[cfg(test)]
mod tests;
