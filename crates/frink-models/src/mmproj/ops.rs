//! The ggml CPU operations a Qwen-VL vision tower runs, in ggml's
//! arithmetic (ADR 0009): what `ggml_norm`, `ggml_rms_norm`, `ggml_gelu`,
//! `ggml_gelu_quick`, `ggml_rope_multi` (vision mode), Pixtral's 2D
//! `ggml_rope_ext` pair and
//! `ggml_mul_mat` compute at the pin, one function each.
//!
//! Each names the upstream routine it follows, per ISA where ggml's
//! order is per ISA. On the arm64 macOS libmtmd at the pin, the F32
//! fixture's encoder matches bit for bit at every tapped tensor
//! (`tests/mmproj_qwen2vl_graphs.rs`).

use half::f16;

use frink_core::attention::ggml_fa::dot_f16_f32;
use frink_core::attention::{ggml_sin_cos, rope_rotate};
use frink_core::ggml_f32::{mul_mat_col, sgemm_dot, takes_sgemm, v_expf};

/// A weight matrix as the file stores it, `rows x cols` row-major
/// (ggml's `ne = [cols, rows]`).
#[derive(Debug, Clone)]
pub enum Matrix {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    F16 {
        rows: usize,
        cols: usize,
        data: Vec<f16>,
    },
    /// BF16, each value held as the f32 it widens to (exact: a bf16 is
    /// an f32's top sixteen bits), as `frink_core::ggml_bf16` takes it.
    Bf16 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    /// Q8_0 blocks as the file stores them, `cols / 32` blocks a row.
    Q8_0 {
        rows: usize,
        cols: usize,
        data: Vec<u8>,
    },
}

impl Matrix {
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. }
            | Self::F16 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Q8_0 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. }
            | Self::F16 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::Q8_0 { cols, .. } => *cols,
        }
    }

    /// The GGUF type name it was stored as.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::F32 { .. } => "F32",
            Self::F16 { .. } => "F16",
            Self::Bf16 { .. } => "BF16",
            Self::Q8_0 { .. } => "Q8_0",
        }
    }

    /// `ggml_mul_mat(self, x)` for `n` columns of `x` (each `cols`
    /// long, contiguous): returns `n` rows of `rows`, each cell rounded
    /// as ggml's CPU backend rounds it for this type and batch width
    /// (ADR 0009):
    ///
    /// - F32: `tinyBLAS` or the F32 `vec_dot` by ggml's rule
    ///   ([`mul_mat_col`]);
    /// - F16: [`mul_mat_f16`];
    /// - BF16: each column rounded to bf16 (`vec_dot_type` BF16), then
    ///   `tinyBLAS` on x86 or `ggml_vec_dot_bf16`
    ///   ([`frink_core::ggml_bf16::mul_mat_col`]);
    /// - Q8_0: each column quantized to Q8_0 (`vec_dot_type` Q8_0), then
    ///   `tinyBLAS_Q0` from two columns or `ggml_vec_dot_q8_0_q8_0`
    ///   ([`frink_quant::ggml_q8_0_mul_mat::mul_mat_col`]).
    pub fn mul(&self, x: &[f32], n: usize) -> Vec<f32> {
        let k = self.cols();
        assert_eq!(x.len(), n * k, "mul_mat: input is not n columns of k");
        let per_column = |f: &dyn Fn(&[f32]) -> Vec<f32>| {
            let mut out = Vec::with_capacity(n * self.rows());
            for col in x.chunks_exact(k) {
                out.extend(f(col));
            }
            out
        };
        match self {
            Self::F32 { data, .. } => per_column(&|col| mul_mat_col(data, k, col, n)),
            Self::F16 { data, .. } => mul_mat_f16(data, k, Cols::F32(x), n),
            Self::Bf16 { data, .. } => {
                per_column(&|col| frink_core::ggml_bf16::mul_mat_col(data, k, col, n))
            }
            Self::Q8_0 { data, .. } => {
                per_column(&|col| frink_quant::ggml_q8_0_mul_mat::mul_mat_col(data, k, col, n))
            }
        }
    }
}

/// The right-hand side of a product with an F16 left-hand side: `n`
/// contiguous columns of `k`.
#[derive(Debug, Clone, Copy)]
pub enum Cols<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
}

/// How ggml's CPU multiplies an F16 `src0` (`ggml_compute_forward_mul_mat`
/// with `llamafile_sgemm` at the pin).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum F16Product {
    /// `tinyBLAS<8, __m256, ...>` (x86 with AVX and F16C, either `src1`
    /// type): both sides widened to f32, eight fused lanes, `hsum`.
    /// [`sgemm_dot`] on the widened rows.
    WideTinyBlas,
    /// `tinyBLAS<8, float16x8_t, ...>` (ARM with FP16 vector arithmetic,
    /// an F16 `src1` only): eight f16 lanes accumulated by `vfmaq_f16`,
    /// rounded to f16 at every step, then widened and summed.
    // Only `f16_product`'s aarch64 arm builds it.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    HalfTinyBlas,
    /// `ggml_vec_dot_f16_f32`: `src1` widened to the F16 type's
    /// `vec_dot_type` (F32) and dotted per cell.
    VecDot,
}

fn f16_product(m: usize, n: usize, k: usize, rhs_f16: bool) -> F16Product {
    #[cfg(target_arch = "x86_64")]
    {
        let avx = std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c");
        if avx && takes_sgemm(m, n, k) {
            return F16Product::WideTinyBlas;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // `n < 8` declines, and `tinyBLAS::matmul` wants whole steps of
        // 8 and rows in fours. An F32 `src1` has no arm here: it falls
        // back to the dot, and so does the retry after the conversion.
        if rhs_f16 && n >= 8 && k.is_multiple_of(8) && m.is_multiple_of(4) {
            return F16Product::HalfTinyBlas;
        }
    }
    let _ = (m, n, k, rhs_f16, takes_sgemm);
    F16Product::VecDot
}

/// `vfmaq_f16(c, b, a)` in one lane: `a * b + c` rounded once to f16.
/// The product of two f16 values is exact in f64 and so is its sum with
/// a third whenever their exponents are within 53 bits of each other.
fn fma_f16(a: f16, b: f16, c: f16) -> f16 {
    f16::from_f64(f64::from(a.to_f32()) * f64::from(b.to_f32()) + f64::from(c.to_f32()))
}

/// [`F16Product::HalfTinyBlas`]'s cell.
fn half_tinyblas_dot(a: &[f16], b: &[f16]) -> f32 {
    let mut acc = [f16::ZERO; 8];
    for (xs, ys) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for ((c, x), y) in acc.iter_mut().zip(xs).zip(ys) {
            *c = fma_f16(*x, *y, *c);
        }
    }
    // `hsum(float16x8_t)`: low half plus high half in f32, `vaddvq_f32`.
    let t: [f32; 4] = std::array::from_fn(|l| acc[l].to_f32() + acc[l + 4].to_f32());
    (t[0] + t[1]) + (t[2] + t[3])
}

/// `ggml_mul_mat(a, b)` for an F16 `a` of `m` rows of `k` and `n`
/// columns of `b`: column `j`'s `m` results, then column `j + 1`'s.
pub fn mul_mat_f16(a: &[f16], k: usize, b: Cols<'_>, n: usize) -> Vec<f32> {
    let m = a.len() / k;
    let path = f16_product(m, n, k, matches!(b, Cols::F16(_)));
    let wide = |x: &[f16]| x.iter().map(|v| v.to_f32()).collect::<Vec<f32>>();
    let b32: Vec<f32> = match b {
        Cols::F32(x) => x.to_vec(),
        Cols::F16(x) => wide(x),
    };
    assert_eq!(b32.len(), n * k, "mul_mat_f16: rhs is not n columns of k");
    let a32 = (path == F16Product::WideTinyBlas).then(|| wide(a));
    let mut out = Vec::with_capacity(n * m);
    for j in 0..n {
        let col = &b32[j * k..(j + 1) * k];
        for i in 0..m {
            let row = &a[i * k..(i + 1) * k];
            out.push(match path {
                F16Product::WideTinyBlas => {
                    sgemm_dot(&a32.as_ref().expect("widened")[i * k..(i + 1) * k], col)
                }
                F16Product::HalfTinyBlas => match b {
                    Cols::F16(x) => half_tinyblas_dot(row, &x[j * k..(j + 1) * k]),
                    Cols::F32(_) => unreachable!("HalfTinyBlas takes an F16 rhs only"),
                },
                F16Product::VecDot => dot_f16_f32(row, col),
            });
        }
    }
    out
}

/// `ggml_add(ggml_mul_mat(w, x), b)` per column, the bias optional
/// (`build_ffn` and `build_attn` skip a null one).
#[derive(Debug, Clone)]
pub struct Linear {
    pub w: Matrix,
    pub b: Option<Vec<f32>>,
}

impl Linear {
    pub fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut y = self.w.mul(x, n);
        if let Some(b) = &self.b {
            for row in y.chunks_exact_mut(b.len()) {
                for (v, bb) in row.iter_mut().zip(b) {
                    *v += bb;
                }
            }
        }
        y
    }
}

/// `build_norm`'s `norm_type`: which normalisation runs before the
/// weight and bias. One tower, one per projector (Qwen2-VL's LayerNorm,
/// Qwen2.5-VL's RMS norm), every norm of the tower the same kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    /// `NORM_TYPE_NORMAL`: `ggml_norm` ([`ggml_norm`]).
    Layer,
    /// `NORM_TYPE_RMS`: `ggml_rms_norm`, `x * (1.0f/sqrtf(mean(x^2) +
    /// eps))` with the squares summed in order in f64
    /// ([`frink_core::matmul::rms_scale`], the one RMS scale the text
    /// path uses too).
    Rms,
}

/// `build_norm(x, w, b, kind, eps)`: the normalisation, then `ggml_mul`
/// by the weight and `ggml_add` of the bias, each skipped when absent.
#[derive(Debug, Clone)]
pub struct Norm {
    pub w: Option<Vec<f32>>,
    pub b: Option<Vec<f32>>,
}

impl Norm {
    pub fn forward(&self, x: &[f32], width: usize, eps: f32, kind: NormKind) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks_exact(width) {
            let mut y = match kind {
                NormKind::Layer => ggml_norm(row, eps),
                NormKind::Rms => {
                    // `memcpy` then `ggml_vec_scale_f32`: one product per
                    // element, as the fused `x * scale * w` rounds it.
                    let scale = frink_core::matmul::rms_scale(row, eps);
                    row.iter().map(|v| v * scale).collect()
                }
            };
            if let Some(w) = &self.w {
                for (v, ww) in y.iter_mut().zip(w) {
                    *v *= ww;
                }
            }
            if let Some(b) = &self.b {
                for (v, bb) in y.iter_mut().zip(b) {
                    *v += bb;
                }
            }
            out.extend(y);
        }
        out
    }
}

/// `ggml_compute_forward_norm_f32` over one row: the mean
/// (`ggml_vec_sum_f32`), the deviations `x - mean`, their mean square,
/// `scale = 1.0f / sqrtf(var + eps)`, each deviation times `scale`.
///
/// ggml takes two forms. Built with Accelerate (every macOS build: the
/// default `GGML_ACCELERATE`) the sum is `vDSP_sve`, the deviations
/// `vDSP_vsadd` of `-mean` and the variance `vDSP_measqv`, whose
/// summation order Apple does not publish; frink calls the same three
/// routines there ([`accelerate_norm`]). Elsewhere the sum is in f64 and
/// the variance is `ggml_vec_cvar_f32` ([`portable_norm`]).
pub fn ggml_norm(x: &[f32], eps: f32) -> Vec<f32> {
    #[cfg(target_os = "macos")]
    {
        accelerate_norm(x, eps)
    }
    #[cfg(not(target_os = "macos"))]
    {
        portable_norm(x, eps)
    }
}

/// The tail shared by both forms: `1/sqrtf(var + eps)` times each
/// deviation (`ggml_vec_scale_f32`, one product per element).
fn scaled(y: Vec<f32>, variance: f32, eps: f32) -> Vec<f32> {
    let scale = 1.0 / (variance + eps).sqrt();
    y.into_iter().map(|v| v * scale).collect()
}

/// ggml's `ggml_norm` with Accelerate: `vDSP_sve`, `vDSP_vsadd`,
/// `vDSP_measqv`, called by name. The scalar twin is [`portable_norm`]
/// (`accelerate_norm_is_the_portable_norm_up_to_summation_order`).
#[cfg(target_os = "macos")]
pub fn accelerate_norm(x: &[f32], eps: f32) -> Vec<f32> {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn vDSP_sve(a: *const f32, ia: isize, c: *mut f32, n: usize);
        fn vDSP_vsadd(a: *const f32, ia: isize, b: *const f32, c: *mut f32, ic: isize, n: usize);
        fn vDSP_measqv(a: *const f32, ia: isize, c: *mut f32, n: usize);
    }
    let n = x.len();
    let mut sum = 0f32;
    // SAFETY: `x` holds `n` floats at stride 1 and `sum` is one float;
    // vDSP_sve reads the first and writes the second only.
    unsafe { vDSP_sve(x.as_ptr(), 1, &mut sum, n) };
    let neg_mean = -(sum / n as f32);
    let mut y = vec![0f32; n];
    // SAFETY: `x` and `y` each hold `n` floats at stride 1, `neg_mean`
    // is one float; vDSP_vsadd writes `y` only.
    unsafe { vDSP_vsadd(x.as_ptr(), 1, &neg_mean, y.as_mut_ptr(), 1, n) };
    let mut variance = 0f32;
    // SAFETY: `y` holds `n` floats at stride 1, `variance` is one float.
    unsafe { vDSP_measqv(y.as_ptr(), 1, &mut variance, n) };
    scaled(y, variance, eps)
}

/// ggml's `ggml_norm` without Accelerate: the mean from an f64 sum, the
/// variance through `ggml_vec_cvar_f32`'s form for this ISA: eight
/// lanes closed by `hsum` on AVX2 with FMA, four on NEON
/// (`vaddvq_f32`) and on SSE2 (`movehl`, `movehdup`), each group's sum
/// added into an f64, the rest one by one in f64, divided by `n` in f64.
pub fn portable_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let sum = x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
    let mean = sum / n as f32;
    let y: Vec<f32> = x.iter().map(|v| v - mean).collect();
    let sq = |v: &f32| v * v;
    let mut acc = 0f64;
    let mut i = 0;
    let lanes = cvar_lanes();
    while n - i >= lanes {
        let g: Vec<f32> = y[i..i + lanes].iter().map(sq).collect();
        let s = match lanes {
            8 => {
                // `_mm256_extractf128_ps(val, 1) + low`, `movehl`, `movehdup`.
                let t = [g[4] + g[0], g[5] + g[1], g[6] + g[2], g[7] + g[3]];
                (t[0] + t[2]) + (t[1] + t[3])
            }
            // SSE2 under AVX: `movehl`, then `movehdup`.
            _ if x86_avx() => (g[0] + g[2]) + (g[1] + g[3]),
            // NEON's `vaddvq_f32`, and plain SSE2's shuffle form.
            _ => (g[0] + g[1]) + (g[2] + g[3]),
        };
        acc += f64::from(s);
        i += lanes;
    }
    for v in &y[i..] {
        acc += f64::from(v * v);
    }
    scaled(y, (acc / n as f64) as f32, eps)
}

fn x86_avx() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The lanes `ggml_vec_cvar_f32` groups: 8 with AVX2 and FMA, 4 with
/// NEON or SSE2, none elsewhere (`n` would mean "all scalar").
fn cvar_lanes() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return 8;
        }
        4
    }
    #[cfg(target_arch = "aarch64")]
    {
        4
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        usize::MAX
    }
}

/// `ggml_gelu_f32` as clang compiles it: `GELU_COEF_A*x*x + 1` is one
/// fused multiply-add, the rest plain f32 with libm's `tanhf`.
fn gelu_f32(x: f32) -> f32 {
    const GELU_COEF_A: f32 = 0.044715;
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = (GELU_COEF_A * x).mul_add(x, 1.0);
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * inner).tanh())
}

/// `ggml_vec_gelu_f32` under `GGML_GELU_FP16` (always defined at the
/// pin): 0 at or below -10, the identity at or above 10, else `x`
/// rounded to f16 and looked up in the table ggml fills with
/// `f16(gelu_f32(f))`. The table is computed per value here.
pub fn gelu(x: f32) -> f32 {
    if x <= -10.0 {
        0.0
    } else if x >= 10.0 {
        x
    } else {
        let h = f16::from_f32(x).to_f32();
        f16::from_f32(gelu_f32(h)).to_f32()
    }
}

/// How many lanes ggml's `ggml_vec_gelu_quick_f32` takes together: four
/// on NEON and SSE2, eight on AVX2 with FMA. The rest go through the
/// scalar `ggml_gelu_quick_f32`.
fn gelu_quick_lanes() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return 8;
        }
    }
    4
}

/// `ggml_vec_gelu_quick_f32` over one row (no `GGML_GELU_QUICK_FP16` at
/// the pin): whole groups of lanes as `x / (1 + ggml_v_expf(x * -1.702))`,
/// the leftovers as `x * (1 / (1 + expf(-1.702 * x)))` with libm.
pub fn gelu_quick_row(row: &mut [f32]) {
    const COEF: f32 = -1.702;
    let lanes = gelu_quick_lanes();
    let body = row.len() / lanes * lanes;
    let (vec, tail) = row.split_at_mut(body);
    for v in vec {
        *v /= 1.0 + v_expf(*v * COEF);
    }
    for v in tail {
        *v *= 1.0 / (1.0 + (COEF * *v).exp());
    }
}

/// Which pairs of a head a band of [`VisionRope`] turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairs {
    /// Band `i` turns `(v[i], v[i + d/2])`: `ggml_rope_multi`'s vision
    /// mode (Qwen-VL).
    SplitHalf,
    /// Band `i` turns `(v[2i], v[2i + 1])`: two `GGML_ROPE_TYPE_NORMAL`
    /// ropes of `d/2` dims each, the second at offset `d/2` (Pixtral's
    /// `build_rope_2d`).
    Adjacent,
}

/// A vision tower's 2D rotation of one head of width `d` at patch
/// position `(y, x)`: bands `0..d/4` turn by the row `y`, bands
/// `d/4..d/2` by the column `x`, each half's angle starting again at its
/// position and multiplied by `10000^(-2/(d/2))` (computed in f32,
/// `powf`) once per band, then the column's angle times `freq_scale_x`.
/// Two upstream forms, one table:
///
/// - [`Self::new`], Qwen-VL: `ggml_rope_multi(x, pos, NULL, d/2,
///   {d/4; 4}, GGML_ROPE_TYPE_VISION, base 10000, freq_scale 1)`, the
///   CPU's `ggml_mrope_cache_init` with independent sections, then
///   `rotate_pairs(d, d/2)` ([`RopePairs::SplitHalf`]).
/// - [`Self::two_d`], Pixtral: `build_rope_2d(cur, pos_h, pos_w, 10000,
///   interleave_freq = true)` (`mtmd-graph.cpp:631-679`), two NORM
///   ropes of `n_dims = d/2`, the first over dims `[0, d/2)` by the
///   row, the second at offset `d/2` by the column with `freq_scale =
///   powf(10000, -2/d)`; each is `ggml_rope_cache_init` (`theta *=
///   theta_scale` per pair) and `rope_yarn`'s `freq_scale * theta`
///   ([`RopePairs::Adjacent`]).
#[derive(Debug, Clone)]
pub struct VisionRope {
    d: usize,
    theta_scale: f32,
    /// The column half's `freq_scale` (1 for Qwen-VL).
    freq_scale_x: f32,
    pairs: RopePairs,
}

impl VisionRope {
    /// Qwen-VL's vision M-RoPE.
    pub fn new(d_head: usize) -> Self {
        let n_dims = d_head / 2;
        Self {
            d: d_head,
            theta_scale: 10000f32.powf(-2.0 / n_dims as f32),
            freq_scale_x: 1.0,
            pairs: RopePairs::SplitHalf,
        }
    }

    /// Pixtral's 2D RoPE with interleaved frequencies: the row takes the
    /// even frequencies of a `d`-wide NORM rope, the column the odd ones.
    pub fn two_d(d_head: usize) -> Self {
        Self {
            freq_scale_x: 10000f32.powf(-2.0 / d_head as f32),
            pairs: RopePairs::Adjacent,
            ..Self::new(d_head)
        }
    }

    /// The head width it turns.
    pub fn d_head(&self) -> usize {
        self.d
    }

    /// Which pairs a band turns.
    pub fn pairs(&self) -> RopePairs {
        self.pairs
    }

    /// The `(cos, sin)` per band for position `(y, x)`.
    pub fn cache(&self, y: usize, x: usize) -> Vec<(f32, f32)> {
        let quarter = self.d / 4;
        let (mut theta_t, mut theta_h) = (0f32, 0f32);
        let mut out = Vec::with_capacity(self.d / 2);
        for band in 0..self.d / 2 {
            if band == 0 {
                theta_t = y as f32;
            } else if band == quarter {
                theta_h = x as f32;
            }
            // `rope_yarn`: `theta_interp = freq_scale * theta_extrap`, and
            // a scale of 1 is exact.
            let theta = if band < quarter {
                theta_t
            } else {
                self.freq_scale_x * theta_h
            };
            let (sin, cos) = ggml_sin_cos(theta);
            out.push((cos, sin));
            theta_t *= self.theta_scale;
            theta_h *= self.theta_scale;
        }
        out
    }

    /// Rotates one head in place with a [`Self::cache`].
    pub fn rotate(&self, head: &mut [f32], cache: &[(f32, f32)]) {
        let half = self.d / 2;
        for (i, &(cos, sin)) in cache.iter().enumerate() {
            let (ia, ib) = match self.pairs {
                RopePairs::SplitHalf => (i, i + half),
                RopePairs::Adjacent => (2 * i, 2 * i + 1),
            };
            let (a, b) = rope_rotate(head[ia], head[ib], cos, sin);
            head[ia] = a;
            head[ib] = b;
        }
    }
}

/// `ggml_interpolate(x, w_out, h_out, c, 1, GGML_SCALE_MODE_BILINEAR |
/// GGML_SCALE_FLAG_ALIGN_CORNERS)` on the CPU
/// (`ggml_compute_forward_upscale_f32` at the pin), for `c` channels of
/// a `w_in` by `h_in` grid held as `src[(y * w_in + x) * c + ch]`, the
/// layout `resize_position_embeddings` permutes from and back to.
/// Returns the same layout at `w_out` by `h_out`.
///
/// With aligned corners the step is `(out - 1) / (in - 1)` in f32 (the
/// plain ratio `out / in` when either side is 1), the source coordinate
/// `i / step` with no half-pixel offset, its floor and the next sample
/// clamped to the grid, the weight clamped to `[0, 1]`. The four taps
/// are summed as clang contracts `a*(1-dx)*(1-dy) + b*dx*(1-dy) +
/// c*(1-dx)*dy + d*dx*dy` (`-ffp-contract=on`: each `+` fuses the
/// product on its left when there is one, else the one on its right).
pub fn interpolate_bilinear_align_corners(
    src: &[f32],
    (w_in, h_in): (usize, usize),
    (w_out, h_out): (usize, usize),
    c: usize,
) -> Vec<f32> {
    assert_eq!(src.len(), w_in * h_in * c, "interpolate: source shape");
    let step = |out: usize, inp: usize| {
        if out > 1 && inp > 1 {
            (out - 1) as f32 / (inp - 1) as f32
        } else {
            out as f32 / inp as f32
        }
    };
    let (sf0, sf1) = (step(w_out, w_in), step(h_out, h_in));
    // `floorf`, the neighbour, both clamped to the grid, and the weight.
    let taps = |i: usize, sf: f32, n: usize| {
        let s = i as f32 / sf;
        let lo = s.floor() as i64;
        let clamp = |v: i64| v.clamp(0, n as i64 - 1) as usize;
        let (i0, i1) = (clamp(lo), clamp(lo + 1));
        (i0, i1, (s - i0 as f32).clamp(0.0, 1.0))
    };
    let mut out = vec![0f32; w_out * h_out * c];
    for oy in 0..h_out {
        let (y0, y1, dy) = taps(oy, sf1, h_in);
        for ox in 0..w_out {
            let (x0, x1, dx) = taps(ox, sf0, w_in);
            let at = |y: usize, x: usize| (y * w_in + x) * c;
            let (pa, pb, pc, pd) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
            let dst = (oy * w_out + ox) * c;
            for ch in 0..c {
                let (a, b, cc, d) = (src[pa + ch], src[pb + ch], src[pc + ch], src[pd + ch]);
                let s = (a * (1.0 - dx)).mul_add(1.0 - dy, b * dx * (1.0 - dy));
                let s = (cc * (1.0 - dx)).mul_add(dy, s);
                out[dst + ch] = (d * dx).mul_add(dy, s);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Aligned corners map the corners onto the corners and step evenly
    /// between them: a 2x2 grid of one channel stretched to 3x5 puts its
    /// four values at the four corners and their means half way; the
    /// identity size returns the source exactly.
    #[test]
    fn bilinear_with_aligned_corners_keeps_the_corners_and_steps_evenly() {
        let src = [0.0f32, 4.0, 8.0, 12.0]; // (x, y): (0,0)=0 (1,0)=4 (0,1)=8 (1,1)=12
        let out = interpolate_bilinear_align_corners(&src, (2, 2), (3, 5), 1);
        let row = |y: usize| &out[y * 3..y * 3 + 3];
        assert_eq!(row(0), &[0.0, 2.0, 4.0]);
        assert_eq!(row(2), &[4.0, 6.0, 8.0]);
        assert_eq!(row(4), &[8.0, 10.0, 12.0]);
        assert_eq!(row(1), &[2.0, 4.0, 6.0]);
        // Shrinking a 5-wide ramp to 3 samples its ends and its middle.
        let ramp: Vec<f32> = (0..5).map(|v| v as f32).collect();
        let small = interpolate_bilinear_align_corners(&ramp, (5, 1), (3, 1), 1);
        assert_eq!(small, [0.0, 2.0, 4.0]);
        // Channels interleave and stay apart.
        let two = [1.0f32, -1.0, 3.0, -3.0];
        let wide = interpolate_bilinear_align_corners(&two, (2, 1), (3, 1), 2);
        assert_eq!(wide, [1.0, -1.0, 2.0, -2.0, 3.0, -3.0]);
        let same = interpolate_bilinear_align_corners(&src, (2, 2), (2, 2), 1);
        assert_eq!(same, src);
    }

    /// The table GELU is the tanh GELU at f16 resolution, with ggml's two
    /// clamps: a value just inside them is looked up, not passed through.
    #[test]
    fn gelu_follows_the_f16_table_and_its_clamps() {
        assert_eq!(gelu(-10.0), 0.0);
        assert_eq!(gelu(10.0), 10.0);
        assert_eq!(gelu(12.5), 12.5);
        let x = 1.2345f32;
        let exact = 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044715 * x * x)).tanh());
        assert!((gelu(x) - exact).abs() < 2e-3);
        // f16 resolution: two inputs one f32 ulp apart land on one entry.
        assert_eq!(gelu(x), gelu(f32::from_bits(x.to_bits() + 1)));
        // 9.99 is below the clamp, so it is the table's f16 value.
        assert_eq!(gelu(9.99), f16::from_f32(9.99).to_f32());
    }

    /// Quick GELU is `x * sigmoid(1.702 x)` in both its vector body and
    /// its scalar tail.
    #[test]
    fn gelu_quick_is_x_times_sigmoid_1702x_in_body_and_tail() {
        let mut row: Vec<f32> = (0..11).map(|i| i as f32 * 0.7 - 3.0).collect();
        let want: Vec<f64> = row
            .iter()
            .map(|&x| f64::from(x) / (1.0 + (-1.702 * f64::from(x)).exp()))
            .collect();
        gelu_quick_row(&mut row);
        for (g, w) in row.iter().zip(&want) {
            assert!((f64::from(*g) - w).abs() < 1e-5, "{g} vs {w}");
        }
    }

    /// The Accelerate norm and its scalar twin compute the same
    /// function: they may differ only in summation order, so by a few
    /// f32 ulps of the normalised values.
    #[cfg(target_os = "macos")]
    #[test]
    fn accelerate_norm_is_the_portable_norm_up_to_summation_order() {
        for n in [1usize, 3, 4, 7, 32, 33, 1280] {
            let x: Vec<f32> = (0..n)
                .map(|i| (i as f32 * 0.913).sin() * 7.0 + 3.0)
                .collect();
            let a = accelerate_norm(&x, 1e-6);
            let p = portable_norm(&x, 1e-6);
            for (u, v) in a.iter().zip(&p) {
                assert!(
                    (u - v).abs() <= 4.0 * f32::EPSILON * v.abs().max(1.0),
                    "n={n}: {u} {v}"
                );
            }
        }
    }

    /// `vfmaq_f16` rounds once per step in f16, so a long f16 product
    /// loses what an f32 accumulator keeps: 2048 + 1 + 1 stays 2048 in
    /// f16 lanes, and the widened dot sees 2050.
    #[test]
    fn the_half_tinyblas_cell_accumulates_in_f16() {
        let one = f16::ONE;
        let mut a = vec![f16::ZERO; 24];
        let b = vec![one; 24];
        a[0] = f16::from_f32(2048.0);
        a[8] = one;
        a[16] = one;
        assert_eq!(half_tinyblas_dot(&a, &b), 2048.0);
        let wide: Vec<f32> = b.iter().map(|v| v.to_f32()).collect();
        assert_eq!(dot_f16_f32(&a, &wide), 2050.0);
    }

    /// LayerNorm: zero mean, unit variance, then weight and bias.
    #[test]
    fn layer_norm_centres_scales_then_applies_weight_and_bias() {
        let x = [1.0f32, 2.0, 3.0, 4.0, 10.0];
        let y = ggml_norm(&x, 0.0);
        let mean: f32 = y.iter().sum::<f32>() / 5.0;
        let var: f32 = y.iter().map(|v| v * v).sum::<f32>() / 5.0;
        assert!(mean.abs() < 1e-6 && (var - 1.0).abs() < 1e-5);
        let ln = Norm {
            w: Some(vec![2.0; 5]),
            b: Some(vec![1.0; 5]),
        };
        let z = ln.forward(&x, 5, 0.0, NormKind::Layer);
        for (a, b) in z.iter().zip(&y) {
            assert_eq!(*a, b * 2.0 + 1.0);
        }
    }

    /// RMS norm does not centre: the row keeps its mean, and its mean
    /// square becomes 1. A LayerNorm in its place moves the mean to 0,
    /// which this row (mean 4) cannot hide.
    #[test]
    fn rms_norm_scales_without_centring_then_applies_weight_and_bias() {
        let x = [1.0f32, 2.0, 3.0, 4.0, 10.0];
        let ln = Norm {
            w: Some(vec![2.0; 5]),
            b: Some(vec![1.0; 5]),
        };
        let z = ln.forward(&x, 5, 0.0, NormKind::Rms);
        let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / 5.0;
        let scale = 1.0 / ms.sqrt();
        for (a, v) in z.iter().zip(&x) {
            assert_eq!(*a, v * scale * 2.0 + 1.0);
        }
        let plain = Norm { w: None, b: None }.forward(&x, 5, 0.0, NormKind::Rms);
        let mean_sq: f32 = plain.iter().map(|v| v * v).sum::<f32>() / 5.0;
        assert!((mean_sq - 1.0).abs() < 1e-6);
        assert!(plain.iter().sum::<f32>() > 1.0, "RMS norm does not centre");
    }

    /// The vision RoPE turns bands `0..d/4` by the row and `d/4..d/2` by
    /// the column, each section from its own position, and pairs `i`
    /// with `i + d/2`. A rotation on the wrong axis (or a NEOX/NORM pair
    /// layout) moves these values.
    #[test]
    fn vision_rope_turns_the_first_quarter_by_row_and_the_second_by_column() {
        let rope = VisionRope::new(16);
        let c = rope.cache(3, 5);
        assert_eq!(c.len(), 8);
        let scale = 10000f32.powf(-2.0 / 8.0);
        assert_eq!(c[0], (3f32.cos(), 3f32.sin()));
        assert_eq!(c[4], (5f32.cos(), 5f32.sin()));
        let t1 = 3.0 * scale;
        assert!((c[1].0 - t1.cos()).abs() < 1e-7);
        let h1 = 5.0 * scale;
        assert!((c[5].1 - h1.sin()).abs() < 1e-7);

        // Only the pair (0, 8) is non-zero: band 0, turned by y = 3.
        let mut head = vec![0f32; 16];
        head[0] = 1.0;
        rope.rotate(&mut head, &c);
        assert!((head[0] - 3f32.cos()).abs() < 1e-7);
        assert!((head[8] - 3f32.sin()).abs() < 1e-7);
        assert!(head
            .iter()
            .enumerate()
            .all(|(i, v)| i == 0 || i == 8 || *v == 0.0));
    }

    /// Pixtral's 2D RoPE (`build_rope_2d`, `interleave_freq`): the row's
    /// bands take the even frequencies of a 16-wide NORM rope, the
    /// column's the odd ones (`freq_scale = 10000^(-2/16)`), and each band
    /// turns the adjacent pair `(2i, 2i + 1)`. Qwen's form (no column
    /// scale, pairs `i` and `i + d/2`) moves these values.
    #[test]
    fn the_two_d_rope_gives_the_column_the_odd_frequencies_on_adjacent_pairs() {
        let rope = VisionRope::two_d(16);
        let c = rope.cache(3, 5);
        assert_eq!(c[0], (3f32.cos(), 3f32.sin()));
        let col0 = 5.0 * 10000f32.powf(-2.0 / 16.0);
        assert!((c[4].1 - col0.sin()).abs() < 1e-7, "{:?}", c[4]);
        let row1 = 3.0 * 10000f32.powf(-4.0 / 16.0);
        assert!((c[1].1 - row1.sin()).abs() < 1e-7, "{:?}", c[1]);

        // Only the pair (8, 9) is non-zero: band 4, turned by the column.
        let mut head = vec![0f32; 16];
        head[8] = 1.0;
        rope.rotate(&mut head, &c);
        assert!((head[8] - col0.cos()).abs() < 1e-7);
        assert!((head[9] - col0.sin()).abs() < 1e-7);
        assert!(head
            .iter()
            .enumerate()
            .all(|(i, v)| i == 8 || i == 9 || *v == 0.0));
    }

    /// An F16 matrix multiplies as its exact f32 widening does, up to the
    /// dot's order.
    #[test]
    fn an_f16_matrix_multiplies_like_its_widening() {
        let (rows, cols) = (5, 12);
        let w32: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let w16: Vec<f16> = w32.iter().map(|&v| f16::from_f32(v)).collect();
        let wide: Vec<f32> = w16.iter().map(|v| v.to_f32()).collect();
        let x: Vec<f32> = (0..2 * cols).map(|i| (i as f32 * 0.11).cos()).collect();
        let a = Matrix::F16 {
            rows,
            cols,
            data: w16,
        }
        .mul(&x, 2);
        let b = Matrix::F32 {
            rows,
            cols,
            data: wide,
        }
        .mul(&x, 2);
        for (p, q) in a.iter().zip(&b) {
            assert!((p - q).abs() < 1e-5);
        }
    }
}
