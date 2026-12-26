//! Pieces more than one interleaved kind family needs: the f16 read,
//! the 6-bit K-quant scale/min decode, the `×4` kernel choice, and the
//! pre-interleaved activation quads the batch GEMMs consume.

use crate::{Q8Activations, Q8KActivations, Q4_K_BLOCK_ELEMS, Q8_0_BLOCK_ELEMS};
use half::f16;

pub(crate) const KMASK1: u32 = 0x3f3f_3f3f;
pub(crate) const KMASK2: u32 = 0x0f0f_0f0f;
pub(crate) const KMASK3: u32 = 0x0303_0303;

#[inline]
pub(crate) fn f16_from_bytes(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// Which `×4` GEMM kernel this host runs, resolved once instead of once
/// per call.
///
/// The `gemm_*_group_x4` entry points are called once per (row-group ×
/// activation-quad) pair, which on a `pp512` projection is 10^4 to 10^5
/// calls per GEMM. Each one used to re-run `is_aarch64_feature_detected!`,
/// whose relaxed atomic load LLVM cannot hoist out of the caller's loop.
/// Callers now probe once per matmul and pass the answer down through the
/// `_on` variants; [`gemm_q4_kx8_group_x4`] and its siblings stay as
/// probe-per-call wrappers so existing callers and tests are unchanged.
///
/// This is a dispatch decision only. Every arm computes the same values,
/// to within the f32 order its ISA's ggml adds in (Q5_K and Q6_K have no
/// `Avx2` arm and run the portable one); the portable arm is bit-identical to the
/// per-activation GEMV, which is what the
/// `*_x4_portable_is_bit_exact_vs_scalar_gemv` tests assert. Forcing
/// [`AccelX4::Portable`] on an accelerated host is therefore a valid
/// (slow) way to run, and the tests use it that way.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AccelX4 {
    /// ARM i8mm `SMMLA` kernels in `super::neon`.
    NeonI8mm,
    /// x86_64 AVX2 + FMA kernels in `super::avx2`.
    Avx2,
    /// The portable scalar reference.
    Portable,
}

impl AccelX4 {
    /// Panics if this names a kernel the host cannot run. The variants
    /// are public, so a caller can hold one [`Self::detect`] never gave.
    #[inline]
    pub(crate) fn assert_runs_here(self) {
        assert!(
            self == AccelX4::Portable || self == Self::detect(),
            "{self:?} does not run on this host"
        );
    }

    /// The fastest kernel available on this host.
    ///
    /// Resolved once per process. The feature probe underneath is a
    /// `sysctlbyname` walk on Apple platforms, and below macOS 15 /
    /// iOS 18 there is no `hw.optional.arm.caps` fast path, so it is
    /// ~20 sysctls rather than one bit test. That is cheap once and not
    /// cheap per matmul, and [`preferred_interleave`] and
    /// [`interleaved_gemm_is_accelerated`] both call this on paths that
    /// run per matrix.
    #[inline]
    pub fn detect() -> Self {
        static CACHED: std::sync::OnceLock<AccelX4> = std::sync::OnceLock::new();
        *CACHED.get_or_init(Self::probe)
    }

    fn probe() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                return AccelX4::NeonI8mm;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return AccelX4::Avx2;
            }
        }
        AccelX4::Portable
    }

    /// Whether this is a real SIMD kernel rather than the scalar
    /// reference.
    #[inline]
    pub fn is_simd(self) -> bool {
        // Exhaustive on purpose, with no `_` arm: a new kernel family
        // must answer this question rather than inherit an answer.
        match self {
            AccelX4::NeonI8mm | AccelX4::Avx2 => true,
            AccelX4::Portable => false,
        }
    }
}

/// Whether the `×4` batch GEMMs run a SIMD kernel on this host for
/// `interleave`-packed weights.
///
/// **One predicate** for Q8_0, Q4_0 and Q4_K, which have a kernel on both
/// architectures; their `q*_gemm_uses_acts_x4` delegate here, so no kind
/// can be told "yes" while its kernel is missing. Q5_K's and Q6_K's ask
/// for i8mm: the pin repacks neither on x86, so frink has no AVX2 kernel
/// for them (#895).
///
/// The interleave-8 `×4` GEMMs -- the ones reading a pre-interleaved
/// activation quad -- exist only for that layout, on either
/// architecture, which is why the width is part of the question. It is
/// not the same question as "does a SIMD batch GEMM exist at all": four
/// of the five kinds also have a width-4 `dotprod` GEMM in
/// `gemm_*_group` (`gemm_*_neon_sdot`) on every aarch64 host with
/// `dotprod` and no `i8mm`.
#[inline]
pub fn interleaved_gemm_is_accelerated(interleave: usize) -> bool {
    interleave == 8 && AccelX4::detect().is_simd()
}

/// Whether a one-activation matvec over `interleave`-packed rows runs the
/// `×4` GEMM at width one (a [`Q8ActsX4`] / [`Q8KActsX4`] of one
/// activation) instead of the `gemv_*` kernel.
///
/// True on x86 AVX2: the `×4` kernels there take a quad of one to four,
/// where the SIMD GEMVs are missing (the scalar loops measured 4x to 8.8x
/// slower than the f32 dot). Each kernel answers as ggml does for a batch
/// of one. Q8_0, which the pin does not repack on x86, closes each cell
/// as `ggml_vec_dot_q8_0_q8_0` does (#759, `crate::ggml_x86_q8_0`). Q4_K
/// has two orders in ggml: its GEMM, given whole quads, fuses four times
/// a super-block and its GEMV once, so the kernel picks by the quad's
/// width (#895, [`super::gemm_q4_kx8_group_x4_on`]), and decode and
/// prefill differ there as they do in ggml. Q5_K and Q6_K are not packed
/// on x86 at all.
///
/// False on aarch64: ggml's i8mm GEMV closes each Q4_K and Q5_K
/// sub-block with an f32 multiply-add while its GEMM sums the block in
/// i32 first, and its Q6_K GEMV rounds the product its GEMM fuses, so
/// decode and prefill differ there in ggml as well. The NEON GEMVs here
/// follow ggml's GEMV, the GEMMs its GEMM, and a batch's tokens past its
/// last full quad take the GEMV, as ggml's chunking gives them to it
/// (#838). False on a host with no SIMD `×4` GEMM, whose
/// portable batch GEMM already runs the GEMV once per activation.
#[inline]
pub fn x4_gemm_serves_matvec(interleave: usize) -> bool {
    interleave == 8 && AccelX4::detect() == AccelX4::Avx2
}

/// The qs interleave width a matrix should be packed with on this host:
/// 8 wherever the `×4` GEMMs have a SIMD kernel, 4 otherwise.
///
/// **One width, derived from the kernel choice.** The five
/// `q*_interleave` entry points below used to answer this separately,
/// and they had already drifted: the K-quants returned 8 on x86
/// unconditionally while Q8_0 and Q4_0 returned 4 there, so packing an
/// x86 host for the AVX2 GEMM would have given three kinds the layout
/// its kernel reads and two kinds a layout with none. Asking
/// [`AccelX4::detect`] once removes that possibility instead of fixing
/// its instance.
///
/// The width is a pure function of the host, so it is constant for the
/// life of the process — which is what lets the repack cache in
/// `frink_core::weight_matrix::repack_cache` key on `(mapping, format,
/// rows, cols)` without the width in the key. If this ever became a
/// per-matrix choice, the width would have to join that key: two
/// packings of one matrix at different widths are different bytes, and
/// serving one where the other was asked for is a wrong answer rather
/// than a panic.
#[inline]
pub fn preferred_interleave() -> usize {
    if AccelX4::detect().is_simd() {
        8
    } else {
        4
    }
}

/// Decode one 12-byte packed scale/min group into 8 scales + 8 mins (u8).
#[inline]
pub(crate) fn decode_scales_mins(
    scales12: &[u8],
    scales_out: &mut [u8; 8],
    mins_out: &mut [u8; 8],
) {
    debug_assert!(scales12.len() >= 12);
    let mut utmp = [0u32; 4];
    utmp[0] = u32::from_le_bytes(scales12[0..4].try_into().unwrap());
    utmp[1] = u32::from_le_bytes(scales12[4..8].try_into().unwrap());
    utmp[2] = u32::from_le_bytes(scales12[8..12].try_into().unwrap());
    utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
    let uaux_0 = utmp[1] & KMASK1;
    utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
    utmp[2] = uaux_0;
    utmp[0] &= KMASK1;
    // SAFETY: `utmp` is 16 initialised bytes, and a `u8` has no
    // alignment to break.
    let bytes = unsafe { std::slice::from_raw_parts(utmp.as_ptr() as *const u8, 16) };
    scales_out.copy_from_slice(&bytes[0..8]);
    mins_out.copy_from_slice(&bytes[8..16]);
}

/// A quad of up to [`Q8K_ACTS_X4_NC`] Q8_0 activations, pre-interleaved
/// into the layout llama.cpp's `ggml_quantize_mat_q8_0_4x8` writes into
/// `block_q8_0x4` (`arch/arm/repack.cpp`): every 32-element block's qs in
/// 8-byte runs, plus the per-block per-row scales. Consumed by the i8mm
/// `4x8` GEMMs; prepared once per matmul, same hoist as [`Q8KActsX4`].
pub struct Q8ActsX4 {
    /// Real activations in the quad (≤ 4); rows `na..4` are zero padding.
    pub na: usize,
    /// Q8_0 blocks per activation (`n_cols / 32`).
    pub n_blocks: usize,
    /// Interleaved quants, `n_blocks * 128` long. Block `b`, 8-element run
    /// `c`, quad row `a`, lane `k` ↦
    /// `qs[b*128 + c*32 + a*8 + k] = acts[a].q[b*32 + c*8 + k]`.
    pub qs: Vec<i8>,
    /// Activation scales, `n_blocks * 4` long: `d[b*4 + a] = acts[a].d[b]`.
    pub d: Vec<f32>,
}

impl Q8ActsX4 {
    /// Panics unless the quad is of exactly `blocks` blocks and holds
    /// them: [`crate::Q8Activations::assert_covers`], for a quad.
    #[inline]
    pub(crate) fn assert_covers(&self, blocks: usize) {
        assert!(
            self.n_blocks == blocks
                && self.na <= Q8K_ACTS_X4_NC
                && self.qs.len() >= blocks * 128
                && self.d.len() >= blocks * 4,
            "a quad that is not of {blocks} blocks"
        );
    }
}

/// Interleave a quad of Q8_0 activations for the `4x8` i8mm GEMMs
/// (llama.cpp `ggml_quantize_mat_q8_0_4x8`, minus the quantization we
/// already did). Zero-pads when `acts.len() < 4`. Available on every
/// target so the portable GEMMs — and the tests pinning the NEON kernels
/// to them — run anywhere.
pub fn prepare_q8_acts_x4(acts: &[Q8Activations], n_cols: usize) -> Q8ActsX4 {
    assert!(acts.len() <= Q8K_ACTS_X4_NC);
    assert!(n_cols.is_multiple_of(Q8_0_BLOCK_ELEMS));
    let na = acts.len();
    let nb = n_cols / Q8_0_BLOCK_ELEMS;
    let mut qs = vec![0i8; nb * Q8_0_BLOCK_ELEMS * 4];
    let mut d = vec![0f32; nb * 4];
    for (a, act) in acts.iter().enumerate() {
        debug_assert_eq!(act.d.len(), nb);
        debug_assert!(
            !act.q.contains(&i8::MIN),
            "the AVX2 Q8_0 GEMM negates the activation with `_mm256_sign_epi8`, \
             and -128 negates to itself; every ggml quantizer clamps to +-127"
        );
        for b in 0..nb {
            let src = &act.q[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
            let dst = &mut qs[b * Q8_0_BLOCK_ELEMS * 4..(b + 1) * Q8_0_BLOCK_ELEMS * 4];
            for (c, run) in src.as_chunks::<8>().0.iter().enumerate() {
                dst[c * 32 + a * 8..c * 32 + a * 8 + 8].copy_from_slice(run);
            }
            d[b * 4 + a] = act.d[b];
        }
    }
    Q8ActsX4 {
        na,
        n_blocks: nb,
        qs,
        d,
    }
}

/// A quad of up to [`Q8K_ACTS_X4_NC`] Q8_K activations, pre-interleaved into
/// the layout llama.cpp's `ggml_quantize_mat_q8_K_4x8` writes into
/// `block_q8_Kx4` (`ggml-cpu/repack.cpp`): every super-block's qs, the folded
/// `bsums` pairs, and the per-block per-row scales.
///
/// The i8mm GEMM consumes activations in this shape. Interleaving them once
/// per matmul — instead of once per (row-group, block) inside the kernel —
/// is the point: the old in-kernel repack was a scalar pass over
/// `rows/8 · batch · cols` bytes with a div and a mod per element, roughly
/// 4× the instruction count of the `vmmlaq_s32` math it fed.
/// Activations per [`Q8KActsX4`] quad (llama.cpp's `q8_k_blocklen`).
pub const Q8K_ACTS_X4_NC: usize = 4;

pub struct Q8KActsX4 {
    /// Real activations in the quad (≤ 4); rows `na..4` are zero padding.
    pub na: usize,
    /// Q8_K super-blocks per activation (`n_cols / 256`).
    pub n_blocks: usize,
    /// Interleaved quants, `n_blocks * 1024` long. Block `b`, 8-element run
    /// `c`, quad row `a`, lane `k` ↦
    /// `qs[b*1024 + c*32 + a*8 + k] = acts[a].q[b*256 + c*8 + k]`.
    pub qs: Vec<i8>,
    /// Folded `bsums` pairs, `n_blocks * 4 * 8` long:
    /// `bsums[(b*4 + a)*8 + i] = acts[a].bsums[b*16 + 2i] + acts[a].bsums[b*16 + 2i + 1]`.
    pub bsums: Vec<i16>,
    /// Activation scales, `n_blocks * 4` long: `d[b*4 + a] = acts[a].d[b]`.
    pub d: Vec<f32>,
}

impl Q8KActsX4 {
    /// Panics unless the quad is of exactly `blocks` blocks and holds
    /// them: [`crate::Q8Activations::assert_covers`], for a quad.
    #[inline]
    pub(crate) fn assert_covers(&self, blocks: usize) {
        assert!(
            self.n_blocks == blocks
                && self.na <= Q8K_ACTS_X4_NC
                && self.qs.len() >= blocks * 1024
                && self.d.len() >= blocks * 4
                && self.bsums.len() >= blocks * 32,
            "a quad that is not of {blocks} blocks"
        );
    }
}

/// Interleave a quad of activations for [`gemm_q4_kx8_group_x4`]
/// (llama.cpp `ggml_quantize_mat_q8_K_4x8`, minus the quantization we
/// already did). Zero-pads when `acts.len() < 4`, matching what the kernel's
/// in-loop repack used to emit. Available on every target so the portable
/// GEMM below — and the tests pinning the NEON kernel to it — run anywhere.
pub fn prepare_q8_k_acts_x4(acts: &[Q8KActivations], n_cols: usize) -> Q8KActsX4 {
    assert!(acts.len() <= Q8K_ACTS_X4_NC);
    assert!(n_cols.is_multiple_of(Q4_K_BLOCK_ELEMS));
    let na = acts.len();
    let nb = n_cols / Q4_K_BLOCK_ELEMS;
    let mut qs = vec![0i8; nb * Q4_K_BLOCK_ELEMS * 4];
    let mut bsums = vec![0i16; nb * 4 * 8];
    let mut d = vec![0f32; nb * 4];
    for (a, act) in acts.iter().enumerate() {
        debug_assert_eq!(act.n_blocks(), nb);
        for b in 0..nb {
            let src = &act.q[b * Q4_K_BLOCK_ELEMS..(b + 1) * Q4_K_BLOCK_ELEMS];
            let dst = &mut qs[b * Q4_K_BLOCK_ELEMS * 4..(b + 1) * Q4_K_BLOCK_ELEMS * 4];
            for (c, run) in src.as_chunks::<8>().0.iter().enumerate() {
                dst[c * 32 + a * 8..c * 32 + a * 8 + 8].copy_from_slice(run);
            }
            let src_bs = &act.bsums[b * 16..(b + 1) * 16];
            let dst_bs = &mut bsums[(b * 4 + a) * 8..(b * 4 + a) * 8 + 8];
            for (slot, pair) in dst_bs.iter_mut().zip(src_bs.as_chunks::<2>().0) {
                *slot = pair[0] + pair[1];
            }
            d[b * 4 + a] = act.d[b];
        }
    }
    Q8KActsX4 {
        na,
        n_blocks: nb,
        qs,
        bsums,
        d,
    }
}
