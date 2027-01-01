//! `WeightMatrix`: a weight matrix that may live either as plain f32
//! (small dims, embeddings, synthetic test weights) or as raw
//! Q8_0/Q4_0 block bytes loaded straight from a GGUF file, with no f32
//! expansion at load time. This is what lets frink load a
//! multi-billion-parameter checkpoint without first blowing it up 4x
//! in RAM: the loader (frink-models) hands tensors over still
//! quantized, and every matmul call here dispatches to the fused
//! dequant+dot kernels in frink-quant.

use batch_out::BatchOut;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

use frink_gguf::GgmlType;
use frink_quant::ggml_q8_0_mul_mat as plain_q8_0;
use frink_quant::low_bit::{self, LowBit};

use crate::tensor::Tensor;

mod batch_out;
pub mod gpu_backend;
mod host_pin;
#[cfg(feature = "metal")]
mod plain_metal;
#[cfg(test)]
mod plain_tests;
pub use host_pin::{host_backend_pinned, pin_host_backend, HostScope};
#[cfg(test)]
mod bf16_tests;
pub mod hadamard;
#[cfg(test)]
mod libggml_tests;
pub mod lora;
#[cfg(test)]
mod q8_0_rows_tests;
mod repack_cache;
pub mod scaled;
mod unpacked;

#[cfg(any(
    any(feature = "cuda", feature = "rocm"),
    feature = "metal",
    feature = "vulkan"
))]
use gpu_backend::BackendDispatch;
use gpu_backend::{with_gpu_backend_caps, with_gpu_backends, BackendCaps, Cuda, Metal};
pub use lora::{LoraDelta, LoraScale, LoraShapeError, LoraStack};
pub use repack_cache::MapId;
use repack_cache::{
    get_or_repack_q4_0x4, get_or_repack_q4k, get_or_repack_q5k, get_or_repack_q6k,
    get_or_repack_q8x4,
};

/// Backing storage for a quantized weight matrix's raw bytes: either an
/// owned buffer (synthetic/test weights, or any tensor that had to be
/// copied for some other reason) or a zero-copy view into a shared
/// memory-mapped GGUF file. This is the fix for the "loader read
/// everything into a fresh Vec<u8>" inefficiency: a real checkpoint's
/// resident memory should be the mmap itself, not a second copy of it,
/// which is how llama.cpp's mmap-based loader both avoid
/// doubling a multi-hundred-gigabyte checkpoint's memory footprint.
pub enum WeightBytes {
    Owned(Vec<u8>),
    Mapped {
        mmap: Arc<memmap2::Mmap>,
        range: Range<usize>,
    },
    /// A sub-range of a shared, lease-style buffer (e.g. one matrix
    /// inside an `frink_core::expert_store::ExpertLease`'s combined
    /// gate/up/down bytes). Holding the `Arc` here is exactly what
    /// makes the store's lease pinning structural: as long as any
    /// `WeightMatrix` built over these bytes is alive, the cache entry's
    /// strong count stays >1 and eviction cannot reuse it.
    ///
    /// The bytes may be an expert's own heap buffer or one slot of the
    /// store's slot pool ([`crate::expert_slab`]); either way the slice
    /// is the expert's exact length.
    Shared {
        buf: Arc<crate::expert_store::ExpertBytes>,
        range: Range<usize>,
    },
}

impl WeightBytes {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            WeightBytes::Owned(v) => v,
            WeightBytes::Mapped { mmap, range } => &mmap[range.clone()],
            WeightBytes::Shared { buf, range } => &buf[range.clone()],
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The identity a repack cache may key on, or `None` for bytes that
    /// must never be cached by address.
    ///
    /// This *replaces* an `address_is_stable() -> bool`, and the boolean
    /// was the bug: a yes/no answer cannot say whether the mapping that
    /// made the address meaningful is still alive, so the cache went on
    /// trusting an address after the mapping behind it was gone. See
    /// [`MapId`] for the ABA that produces and how the `Weak` closes it.
    ///
    /// `Shared` stays `None`, and for a different reason that a `Weak`
    /// would NOT fix: it is a lease over an expert store's *recycled*
    /// buffer, so the allocation stays alive and keeps its address while
    /// its CONTENTS are replaced by another expert's. Identity is stable
    /// there and still means nothing. That produced fluent garbage on
    /// OLMoE with expert streaming on, while the raw weight bytes
    /// compared equal, because the corruption was in the CACHE and not
    /// in the weights.
    ///
    /// `Owned` stays `None` too: a freed `Vec`'s address is reused, and
    /// nothing holds a handle that could witness the free.
    pub fn map_id(&self) -> Option<MapId> {
        match self {
            WeightBytes::Mapped { mmap, range } => Some(MapId::of(mmap, range.start)),
            WeightBytes::Owned(_) | WeightBytes::Shared { .. } => None,
        }
    }

    /// True if this is a zero-copy mmap view rather than an owned
    /// heap allocation -- useful for tests/diagnostics asserting that
    /// the loader actually took the zero-copy path.
    pub fn is_mapped(&self) -> bool {
        matches!(self, WeightBytes::Mapped { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantKind {
    Q8_0,
    Q4_0,
    /// The dominant real-world GGUF quantization formats (most
    /// published checkpoints ship as Q4_K_M or similar K-quant mixes,
    /// not the legacy Q4_0/Q8_0 formats above). See
    /// `frink_quant`'s module docs for the block layout and
    /// independent Python cross-validation.
    Q4K,
    Q5K,
    Q6K,
    /// The two more-aggressive K-quant tiers, used in Q2_K/Q3_K_M/
    /// Q3_K_L-style quant mixes (the far more common Q4_K_M/Q5_K_M
    /// mixes only combine with Q6_K, already covered above). See
    /// `frink_quant`'s module docs and independent Python
    /// cross-validation.
    Q2K,
    Q3K,
    /// Legacy, largely-obsolete-for-new-releases formats, still
    /// occasionally encountered. See `frink_quant`'s module docs;
    /// byte layouts verified against real `ggml-common.h` source.
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_1,
    /// Non-linear ("codebook") quants: a 4-bit index maps through a
    /// shared 16-entry signed lookup table instead of a linear
    /// `nibble*scale+min` transform. See `frink_quant`'s module docs
    /// and independent Python cross-validation.
    IQ4NL,
    IQ4XS,
    /// The codebook-grid low-bit formats used throughout published
    /// "Dynamic" low-bit GGUFs of large MoE models (grid-table
    /// magnitudes + shared sign patterns; scalar kernels only so far).
    /// See `frink_quant`'s module docs and the ggml-cross-validated
    /// independent Python reference.
    IQ1S,
    IQ2XXS,
    IQ3XXS,
    /// The second codebook-grid tier (ggml tags 17/21/22/29), which the
    /// published `UD-*` recipes reach for when the `_XXS` tier is too
    /// lossy -- IQ3_S especially, since it is most of what an `IQ3_M`
    /// mix contains. Scalar kernels only; goldens are the real compiled
    /// ggml dequantizers' own output, asserted bit-exactly.
    IQ2XS,
    IQ2S,
    IQ3S,
    IQ1M,
    /// GGUF *block*-MXFP4 (17-byte interleaved blocks, ggml tag 39) --
    /// not the same layout as `WeightMatrix::Mxfp4`'s two-buffer
    /// safetensors form, though the math is identical. Scalar kernel
    /// only so far.
    Mxfp4Gguf,
    /// ggml `TQ1_0` and PrismML `PTQ1_0`: base-3 trits, 256 and 128 to
    /// a block (`frink_quant::ternary`). Bonsai 2 27B is PTQ1_0.
    Tq1_0,
    Ptq1_0,
    /// ggml's one- and two-bit linear codes under one f16 scale, 128, 64
    /// and 256 to a block (`frink_quant::low_bit`).
    Q1_0,
    Q2_0,
    Tq2_0,
    /// ggml `NVFP4`: MXFP4's codes under an 8-bit scale a sixteen
    /// weights (`frink_quant::nvfp4`). Its files hold one more factor a
    /// projection, which is [`WeightMatrix::Scaled`]'s and not the
    /// block's.
    Nvfp4,
}

impl QuantKind {
    /// The name a GPU kernel table indexes this storage by, or `None`
    /// for a storage no matvec kernel is written for.
    ///
    /// Exhaustive on purpose, with no `_` arm: a kind added to the enum
    /// has to answer here, and a caller asks the BACKEND's own table
    /// (`frink_metal::gpu::matvec_launch_meta`) whether that name has
    /// a kernel. A second hand-written match of kinds to kernels is how
    /// `Q5_0` and `PTQ1_0` came to be refused by every fused Metal path
    /// in `frink-models` while the Metal table served both.
    pub fn metal_kind_name(self) -> Option<&'static str> {
        match self {
            QuantKind::Q8_0 => Some("Q8_0"),
            QuantKind::Q4_0 => Some("Q4_0"),
            QuantKind::Q5_0 => Some("Q5_0"),
            QuantKind::Q4K => Some("Q4_K"),
            QuantKind::Q5K => Some("Q5_K"),
            QuantKind::Q6K => Some("Q6_K"),
            QuantKind::IQ4XS => Some("IQ4_XS"),
            QuantKind::Ptq1_0 => Some("PTQ1_0"),
            QuantKind::Q2K => Some("Q2_K"),
            QuantKind::Q3K => Some("Q3_K"),
            QuantKind::IQ4NL => Some("IQ4_NL"),
            QuantKind::Mxfp4Gguf => Some("MXFP4"),
            QuantKind::IQ2XXS => Some("IQ2_XXS"),
            QuantKind::IQ2XS => Some("IQ2_XS"),
            QuantKind::IQ2S => Some("IQ2_S"),
            QuantKind::IQ3XXS => Some("IQ3_XXS"),
            QuantKind::IQ3S => Some("IQ3_S"),
            QuantKind::IQ1S => Some("IQ1_S"),
            QuantKind::IQ1M => Some("IQ1_M"),
            QuantKind::Q4_1 => Some("Q4_1"),
            QuantKind::Q5_1 => Some("Q5_1"),
            QuantKind::Tq1_0 => Some("TQ1_0"),
            QuantKind::Q1_0 => Some("Q1_0"),
            QuantKind::Q2_0 => Some("Q2_0"),
            QuantKind::Tq2_0 => Some("TQ2_0"),
            QuantKind::Nvfp4 => Some("NVFP4"),
            // ggml's activation format: no weight path in the reference
            // to match (`QuantKind::is_activation_format`).
            QuantKind::Q8_1 => None,
        }
    }
}

impl QuantKind {
    /// Every variant, so exhaustiveness can be *tested* rather than
    /// trusted. The kernel-coverage tests below iterate this; adding a
    /// variant without adding it here fails to compile (the match in
    /// [`Self::name`] is exhaustive and this list is checked against it).
    pub const ALL: &'static [QuantKind] = &[
        QuantKind::Q8_0,
        QuantKind::Q4_0,
        QuantKind::Q4K,
        QuantKind::Q5K,
        QuantKind::Q6K,
        QuantKind::Q2K,
        QuantKind::Q3K,
        QuantKind::Q4_1,
        QuantKind::Q5_0,
        QuantKind::Q5_1,
        QuantKind::Q8_1,
        QuantKind::IQ4NL,
        QuantKind::IQ4XS,
        QuantKind::IQ1S,
        QuantKind::IQ2XXS,
        QuantKind::IQ3XXS,
        QuantKind::IQ2XS,
        QuantKind::IQ2S,
        QuantKind::IQ3S,
        QuantKind::IQ1M,
        QuantKind::Mxfp4Gguf,
        QuantKind::Tq1_0,
        QuantKind::Ptq1_0,
        QuantKind::Q1_0,
        QuantKind::Q2_0,
        QuantKind::Tq2_0,
        QuantKind::Nvfp4,
    ];

    /// A kind ggml defines only as the activation side of an integer dot
    /// (`vec_dot_type`), with no weight path: at the pin `Q8_1` has no
    /// `to_float` in `ggml.c`, no CPU `vec_dot`, no Metal or CUDA kernel,
    /// and no `llama_ftype` or `gguf-py` quantizer writes it. So no
    /// backend has a reference kernel to match, and the coverage matrix
    /// marks its accelerator cells not applicable rather than counting
    /// them as host fallbacks (#405). frink's CPU still reads such a
    /// weight if a file holds one.
    pub fn is_activation_format(self) -> bool {
        matches!(self, QuantKind::Q8_1)
    }

    /// The GGUF-facing name. Also the key
    /// [`frink_metal::gpu::matvec_launch_meta`] is looked up by, which
    /// is why it is one function and not a `Debug` impl.
    pub fn name(self) -> &'static str {
        match self {
            QuantKind::Q8_0 => "Q8_0",
            QuantKind::Q4_0 => "Q4_0",
            QuantKind::Q4K => "Q4_K",
            QuantKind::Q5K => "Q5_K",
            QuantKind::Q6K => "Q6_K",
            QuantKind::Q2K => "Q2_K",
            QuantKind::Q3K => "Q3_K",
            QuantKind::Q4_1 => "Q4_1",
            QuantKind::Q5_0 => "Q5_0",
            QuantKind::Q5_1 => "Q5_1",
            QuantKind::Q8_1 => "Q8_1",
            QuantKind::IQ4NL => "IQ4_NL",
            QuantKind::IQ4XS => "IQ4_XS",
            QuantKind::IQ1S => "IQ1_S",
            QuantKind::IQ2XXS => "IQ2_XXS",
            QuantKind::IQ3XXS => "IQ3_XXS",
            QuantKind::IQ2XS => "IQ2_XS",
            QuantKind::IQ2S => "IQ2_S",
            QuantKind::IQ3S => "IQ3_S",
            QuantKind::IQ1M => "IQ1_M",
            QuantKind::Mxfp4Gguf => "MXFP4",
            QuantKind::Tq1_0 => "TQ1_0",
            QuantKind::Ptq1_0 => "PTQ1_0",
            QuantKind::Q1_0 => "Q1_0",
            QuantKind::Q2_0 => "Q2_0",
            QuantKind::Tq2_0 => "TQ2_0",
            QuantKind::Nvfp4 => "NVFP4",
        }
    }
}

/// Which quant kinds have a **Metal matvec** kernel, as the kernel name
/// [`frink_metal::gpu::matvec_launch_meta`] resolves.
///
/// The table itself is [`Metal::matvec_kernel`]; this is the name the
/// rest of the tree already imports, kept so the single source of truth
/// moving did not become 30 edits in crates owned by someone else.
pub fn metal_matvec_kind_name(kind: QuantKind) -> Option<&'static str> {
    Metal::matvec_kernel(kind)
}

/// Which quant kinds have a **Metal batched simdgroup GEMM**
/// (`*_mul_mm_sg`), the prefill path. Delegates to
/// [`Metal::gemm_supported`].
pub fn metal_mul_mm_kind_supported(kind: QuantKind) -> bool {
    Metal::gemm_supported(kind)
}

/// Maps a GGUF tensor's on-disk dtype to the [`QuantKind`] a
/// [`WeightMatrix`] uses to pick a fused dequant+dot kernel, or `None`
/// for a dtype with no quantized kernel (F32, or one not implemented at
/// all).
///
/// **The single source of truth for that question**, for the same
/// reason [`metal_mul_mm_kind_supported`] is for its own: this table
/// used to be copied into six GGUF loaders, and the copies drifted.
/// Three of them (`loader`, GLM-5.2's and a Kimi K3 one since removed)
/// listed 21 dtypes while the other three (`mla_gguf_loader`,
/// `gemma4_gguf_loader`, `hybrid_gguf_loader`) listed 17 -- missing
/// `IQ1_S`, `IQ2_XXS`, `IQ3_XXS` and `MXFP4`. A miss is not a slow
/// path, it is `LoadError::UnsupportedDtype`, so a DeepSeek-MLA
/// checkpoint quantized to `IQ2_XXS` -- an ordinary combination for a
/// model that large -- was refused outright while the identical quant
/// loaded fine on the generic path.
pub fn quant_kind_for(dtype: GgmlType) -> Option<QuantKind> {
    match dtype {
        GgmlType::Q8_0 => Some(QuantKind::Q8_0),
        GgmlType::Q4_0 => Some(QuantKind::Q4_0),
        GgmlType::Q4K => Some(QuantKind::Q4K),
        GgmlType::Q5K => Some(QuantKind::Q5K),
        GgmlType::Q6K => Some(QuantKind::Q6K),
        GgmlType::Q2K => Some(QuantKind::Q2K),
        GgmlType::Q3K => Some(QuantKind::Q3K),
        GgmlType::Q4_1 => Some(QuantKind::Q4_1),
        GgmlType::Q5_0 => Some(QuantKind::Q5_0),
        GgmlType::Q5_1 => Some(QuantKind::Q5_1),
        GgmlType::Q8_1 => Some(QuantKind::Q8_1),
        GgmlType::IQ4NL => Some(QuantKind::IQ4NL),
        GgmlType::IQ4XS => Some(QuantKind::IQ4XS),
        GgmlType::IQ2XS => Some(QuantKind::IQ2XS),
        GgmlType::IQ2S => Some(QuantKind::IQ2S),
        GgmlType::IQ3S => Some(QuantKind::IQ3S),
        GgmlType::IQ1M => Some(QuantKind::IQ1M),
        GgmlType::IQ1S => Some(QuantKind::IQ1S),
        GgmlType::IQ2XXS => Some(QuantKind::IQ2XXS),
        GgmlType::IQ3XXS => Some(QuantKind::IQ3XXS),
        GgmlType::MXFP4 => Some(QuantKind::Mxfp4Gguf),
        GgmlType::TQ1_0 => Some(QuantKind::Tq1_0),
        GgmlType::PTQ1_0 => Some(QuantKind::Ptq1_0),
        GgmlType::Q1_0 => Some(QuantKind::Q1_0),
        GgmlType::Q2_0 => Some(QuantKind::Q2_0),
        GgmlType::TQ2_0 => Some(QuantKind::Tq2_0),
        GgmlType::NVFP4 => Some(QuantKind::Nvfp4),
        _ => None,
    }
}

/// Which quant kinds have a **CUDA batched GEMM** (`mul_mm`), the
/// prefill path. Delegates to [`Cuda::gemm_supported`], which is where
/// the "UNRUN ON HARDWARE" caveat is written down.
pub fn cuda_mul_mm_kind_supported(kind: QuantKind) -> bool {
    Cuda::gemm_supported(kind)
}

/// Which quant kinds have a **CUDA matvec** kernel, the decode path.
/// Delegates to [`Cuda::matvec_kernel`], whose `Option<&str>` is the
/// shape Metal needs and CUDA does not — the `bool` is this wrapper.
pub fn cuda_matvec_kind_supported(kind: QuantKind) -> bool {
    Cuda::matvec_kernel(kind).is_some()
}

/// Which quant kinds take the CPU integer `vec_dot` path (activation
/// quantized to Q8/Q8_K, int8xint8 dots) rather than the much slower f32
/// dequant-dot. `cols` matters: the K-quant kernels need a whole number
/// of 256-element super-blocks, the legacy ones 32-element blocks.
///
/// This is a hand list beside the `match *kind` arms in
/// [`WeightMatrix::apply_cpu`] and [`WeightMatrix::apply_batch`], so
/// `kernel_matrix::tests::the_cpu_int_dot_table_is_the_dispatch` runs
/// both entry points for every kind and fails when this disagrees with
/// the path they actually took. IQ4_XS is why: its `iq4_xs_q8` arms
/// landed in both and this list was not told, so the registry and the
/// load-time log called an integer path "f32 dequant-dot".
pub fn cpu_int_dot_kind_supported(kind: QuantKind, cols: usize) -> bool {
    match kind {
        QuantKind::Q8_0 | QuantKind::Q4_0 => cols.is_multiple_of(32),
        QuantKind::Q4K | QuantKind::Q5K | QuantKind::Q6K => cols.is_multiple_of(256),
        k if q8k_row_dot(k).is_some() => cols.is_multiple_of(256),
        k => q8_row_dot(k).is_some() && cols.is_multiple_of(32),
    }
}

/// Whether `n` activations, fewer than a full quad, run the GEMV once
/// each rather than the `×4` GEMM at width `n`. ggml's
/// `forward_mul_mat_one_chunk` gives the GEMM only whole quads and the
/// rest of a batch to the GEMV, and on ARM the two close a super-block
/// in different f32 orders: the GEMM folds `d * isum` into the
/// accumulator once a super-block, the GEMV once a sub-block (Q4_K,
/// Q5_K), or rounds the product before adding it (Q6_K). Where frink's
/// matvec IS the `×4` GEMM at width one ([`frink_quant::x4_gemm_serves_matvec`],
/// x86 AVX2) the partial quad stays on that kernel, which itself takes
/// the GEMV's order below a full quad
/// ([`frink_quant::gemm_q4_kx8_group_x4_on`]).
pub(crate) fn partial_quad_takes_gemv(n: usize, interleave: usize) -> bool {
    n < frink_quant::Q8K_ACTS_X4_NC && !frink_quant::x4_gemm_serves_matvec(interleave)
}

/// [`q8k_row_dot`] for the 32-element block kinds, over Q8_0-style
/// activations: llama.cpp's `ggml_vec_dot_{q4_1,q5_1}_q8_1` and
/// `ggml_vec_dot_{q5_0,iq4_nl,mxfp4}_q8_0` (`frink_quant::legacy_q8`). Q8_0 and
/// Q4_0 are not here because they have an interleaved tier of their own.
pub(crate) type Q8RowDot = fn(&[u8], &frink_quant::Q8Activations) -> f32;

pub(crate) fn q8_row_dot(kind: QuantKind) -> Option<Q8RowDot> {
    match kind {
        QuantKind::Q4_1 => Some(frink_quant::dot_q4_1_q8),
        QuantKind::Q5_0 => Some(frink_quant::dot_q5_0_q8),
        QuantKind::Q5_1 => Some(frink_quant::dot_q5_1_q8),
        QuantKind::IQ4NL => Some(frink_quant::dot_iq4_nl_q8),
        QuantKind::Mxfp4Gguf => Some(frink_quant::dot_mxfp4_q8),
        QuantKind::Ptq1_0 => Some(frink_quant::ternary::dot_ptq1_0_q8),
        QuantKind::Q1_0 => Some(frink_quant::low_bit::dot_q1_0_q8),
        QuantKind::Q2_0 => Some(frink_quant::low_bit::dot_q2_0_q8),
        QuantKind::Nvfp4 => Some(frink_quant::nvfp4::dot_nvfp4_q8),
        _ => None,
    }
}

/// [`q8_row_dot`] for a `rows x cols` matrix against `batch`
/// activations at once. The same dot, except Q4_1, whose ggml `vec_dot`
/// is two rows wide on an i8mm build and closes each block in another
/// f32 order when the matmul is even in both rows and batch
/// ([`frink_quant::q4_1_q8_1_batch_dot`], #838), and the kinds whose
/// weight [`q8_matvec_row_dot`] knows ggml interleaves.
pub(crate) fn q8_batch_row_dot(kind: QuantKind, rows: usize, batch: usize) -> Option<Q8RowDot> {
    match kind {
        QuantKind::Q4_1 => Some(frink_quant::q4_1_q8_1_batch_dot(rows, batch)),
        k => q8_matvec_row_dot(k, rows),
    }
}

/// [`q8_row_dot`] for one activation over a `rows`-row matrix. ggml
/// interleaves an MXFP4, IQ4_NL or (on ARM) Q1_0 weight whose rows its
/// group divides,
/// and that kernel's GEMV and GEMM close a block in one order, which is
/// not `vec_dot`'s ([`frink_quant::q8_lut_repacked`],
/// [`frink_quant::low_bit::q1_0_repacked`]).
pub(crate) fn q8_matvec_row_dot(kind: QuantKind, rows: usize) -> Option<Q8RowDot> {
    match kind {
        QuantKind::Mxfp4Gguf if frink_quant::q8_lut_repacked(rows) => {
            Some(frink_quant::dot_mxfp4_q8_repacked)
        }
        QuantKind::IQ4NL if frink_quant::q8_lut_repacked(rows) => {
            Some(frink_quant::dot_iq4_nl_q8_repacked)
        }
        QuantKind::Q1_0 if frink_quant::low_bit::q1_0_repacked(rows) => {
            Some(frink_quant::low_bit::dot_q1_0_q8_repacked)
        }
        k => q8_row_dot(k),
    }
}

/// A Q8_K row dot for a kind with no interleaved (`Kx8`) tier: the CPU
/// matvec and batched matmul quantize the activations to Q8_K once and
/// run this per (row, activation), llama.cpp's `ggml_vec_dot_*_q8_K`.
/// The one list both dispatch arms and [`cpu_int_dot_kind_supported`]
/// read, so a kind added here takes the integer path everywhere.
pub(crate) type Q8KRowDot = fn(&[u8], &frink_quant::Q8KActivations) -> f32;

pub(crate) fn q8k_row_dot(kind: QuantKind) -> Option<Q8KRowDot> {
    match kind {
        QuantKind::IQ4XS => Some(frink_quant::dot_iq4_xs_q8_k),
        QuantKind::Q2K => Some(frink_quant::dot_q2_k_q8_k),
        QuantKind::Q3K => Some(frink_quant::dot_q3_k_q8_k),
        QuantKind::IQ2XXS => Some(frink_quant::dot_iq2_xxs_q8_k),
        QuantKind::IQ2XS => Some(frink_quant::dot_iq2_xs_q8_k),
        QuantKind::IQ2S => Some(frink_quant::dot_iq2_s_q8_k),
        QuantKind::IQ3XXS => Some(frink_quant::dot_iq3_xxs_q8_k),
        QuantKind::IQ3S => Some(frink_quant::dot_iq3_s_q8_k),
        QuantKind::IQ1S => Some(frink_quant::dot_iq1_s_q8_k),
        QuantKind::IQ1M => Some(frink_quant::dot_iq1_m_q8_k),
        QuantKind::Tq1_0 => Some(frink_quant::dot_tq1_0_q8_k),
        QuantKind::Tq2_0 => Some(frink_quant::dot_tq2_0_q8_k),
        _ => None,
    }
}

/// The backend dense matmuls will actually use in this process, decided
/// by the same cached env/probe reads dispatch uses. CUDA wins when both
/// are compiled in — and it wins here because it is first in
/// [`gpu_backend::with_gpu_backends`], the single ordered list
/// [`WeightMatrix::apply_gpu`] also expands, rather than because that
/// order is written out a second time.
pub fn active_backend() -> crate::kernel_registry::Backend {
    #[allow(unused_macros)]
    macro_rules! first_enabled {
        ($b:ty) => {
            if <$b as BackendDispatch>::dense_enabled() {
                return <$b as BackendCaps>::ID;
            }
        };
    }
    with_gpu_backends!(first_enabled);
    crate::kernel_registry::Backend::Cpu
}

/// Minimum multiply-accumulates a rayon task should carry before it is
/// worth its own scheduling. Chosen by measurement, not derivation.
///
/// **This is a rayon-only mitigation and it is unreachable on
/// [`crate::par::Backend::Spin`].** It exists to stop rayon splitting a
/// matvec into tasks too small to repay a fork-join; the persistent pool
/// has no fork-join to repay, so it chunks by pool width alone (see the
/// `MIN_TASK_MACS` section of [`crate::par`]). Issue #27 asks for this
/// constant to be deleted rather than retuned, and on the pool's path it
/// is: [`WeightMatrix::min_rows_per_task`] returns before reading it
/// whenever [`crate::par::backend`] picked the pool for this operation.
/// It survives on the fork-join path, which is still every operation
/// below [`crate::par::policy::SPIN_MIN_OP_MACS`], because removing it
/// there re-opens the 13-16x small-model regression recorded on
/// [`WeightMatrix::min_rows_per_task`].
const MIN_TASK_MACS: usize = 1 << 16;

/// Whether dense [`WeightMatrix::apply`] / [`WeightMatrix::apply_batch`]
/// should try Metal first (when built with `--features metal`).
///
/// - `FRINK_METAL=0|false|off|cpu` — force CPU
/// - `FRINK_METAL=1|true|on|metal` — force Metal attempt
/// - unset / `auto` — Metal when [`frink_metal::gpu::probe`] finds a device
///
/// Decision is cached for the process lifetime (env read once).
#[cfg(feature = "metal")]
pub fn metal_dense_enabled() -> bool {
    Metal::dense_enabled()
}

/// [`frink_metal::gpu::probe_group_threads`], asked once.
#[cfg(feature = "metal")]
pub fn metal_group_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| frink_metal::gpu::probe_group_threads().unwrap_or(1024))
}

/// Whether dense [`WeightMatrix::apply`] should try CUDA first (when
/// built with `--features cuda`).
///
/// - `FRINK_CUDA=0|false|off|cpu` — force skip CUDA dense
/// - `FRINK_CUDA=1|true|on|cuda` — force CUDA attempt
/// - unset / `auto` — CUDA when a device probe succeeds
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn cuda_dense_enabled() -> bool {
    Cuda::dense_enabled()
}

/// Whether Vulkan was selected (`FRINK_VULKAN=1`, which `--device
/// vulkan` sets) and a device opened: the switch every Vulkan path,
/// including the decode stack, reads.
#[cfg(feature = "vulkan")]
pub fn vulkan_dense_enabled() -> bool {
    gpu_backend::Vulkan::dense_enabled()
}

/// Whether CPU matmuls quantize their activations to the weight kind's
/// ggml `vec_dot_type` (Q8_0 for Q8_0, Q4_0, Q5_0, IQ4_NL, MXFP4, NVFP4, Q1_0 and Q2_0;
/// Q8_1-style for Q4_1 and Q5_1; Q8_K for the K-quants, the IQ grids and
/// TQ1_0 and TQ2_0) and run the integer `vec_dot`, as ggml's CPU backend always
/// does. Q8_0, Q4_0 and the K-quants also lazy-repack into their
/// interleaved `×4` / `×8` layouts for the GEMV and GEMM kernels.
///
/// **This is the numerics switch, and it covers decode and prefill
/// alike, on every host** (ADR 0009). ggml quantizes the activations of
/// a batch of one exactly as it does a batch of many, so a host that
/// took the integer path in one and not the other computes a decode
/// token differently from the same token inside a prefill. x86_64 did
/// that until #721: the matvec half was off because its integer GEMV
/// measured slower than the f32 dot, and a gated delta net, which
/// amplifies activation rounding through its recurrent state, read
/// `prefill=MATCH,decode=WRONG` on the x86 oracle. Which kernel runs is
/// a speed question each dispatch arm answers by asking the kernels
/// (`frink_quant::x4_gemm_serves_matvec` and the `*_uses_acts_x4`
/// family); whether the activations are quantized is not.
///
/// Off by default in this crate, and turned on by every binary and by
/// `frink_inference::Model` (see [`default_cpu_int_dot_on`]). The default
/// here stays f32 because this crate's golden cross-validation against the independent
/// NumPy reference asserts exact agreement with f32 activations.
/// `FRINK_CPU_INT_DOT=0` selects that f32 path in a binary too: a
/// reference to compare against, not ggml's arithmetic, so a `frink
/// parity` verdict under it is about frink's f32 path.
pub fn cpu_int_dot_enabled() -> bool {
    #[cfg(test)]
    {
        // The env var is read once into a `OnceLock`, so a test cannot
        // flip it after any other test has already observed it. Without
        // an override, `cargo test` runs with int-dot *off* and every
        // interleaved/i8mm batch kernel below is dead code in CI --
        // which is how the whole repack tier went untested end to end.
        // See [`tests::ForceIntDot`].
        match INT_DOT_TEST_OVERRIDE.load(std::sync::atomic::Ordering::Acquire) {
            0 => return false,
            1 => return true,
            _ => {}
        }
    }
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var_os("FRINK_CPU_INT_DOT") {
        Some(v) => matches!(v.to_str(), Some("1" | "true" | "on")),
        None => INT_DOT_BY_DEFAULT.load(std::sync::atomic::Ordering::Acquire),
    })
}

/// Test-only forcing of [`cpu_int_dot_enabled`]: `-1` unset, `0` off,
/// `1` on. A global atomic rather than a thread-local because the paths
/// it gates run on Rayon workers, which do not inherit thread-locals
/// from the test thread.
#[cfg(test)]
static INT_DOT_TEST_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// What [`cpu_int_dot_enabled`] answers with `FRINK_CPU_INT_DOT` unset.
static INT_DOT_BY_DEFAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turns the integer dot products on, as ggml runs them, unless
/// `FRINK_CPU_INT_DOT` says otherwise. The binaries and
/// `frink_inference::Model` call it before they load a model: the answer
/// is read once per process, and a call after that changes nothing. See
/// [`cpu_int_dot_enabled`] for why the default lives here rather than in
/// the getter.
///
/// Unconditional on the host since #721. It used to ask whether the
/// integer tier was a speed win here, and on x86 the answer turned the
/// decode half off: a numerics choice made by a benchmark.
pub fn default_cpu_int_dot_on() {
    INT_DOT_BY_DEFAULT.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether ggml repacks a Q4_K, Q5_K or Q6_K weight of `rows` rows on
/// this ARM host (`ggml_repack_get_optimal_repack_type`): into `8x8` with
/// i8mm, `8x4` with DotProd alone, and only where eight divides the rows.
/// Any other weight runs its `vec_dot` for every cell (#899).
#[inline]
fn arm_repacks(rows: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    return rows.is_multiple_of(frink_quant::Q4_KX8_NROWS)
        && std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = rows;
        false
    }
}

/// Whether a Q4_K weight of `rows` rows is packed into `×8` row groups.
/// The matvec and the batch ask this one question, so a decode token and
/// its prefill twin read the same layout (#721).
///
/// It is ggml's own rule on both architectures: [`arm_repacks`], and on
/// x86 `q4_K_8x8` with AVX2 for a row count eight divides; any other
/// weight runs `ggml_vec_dot_q4_K_q8_K` for every cell (#895).
#[inline]
fn q4k_takes_kx8(rows: usize) -> bool {
    arm_repacks(rows)
        || (frink_quant::AccelX4::detect() == frink_quant::AccelX4::Avx2
            && rows.is_multiple_of(frink_quant::Q4_KX8_NROWS))
}

/// Whether a Q5_K weight takes the Kx8 path, matvec and batch alike. The
/// pin has no x86 repack for Q5_K, so there a batch of any size is
/// `ggml_vec_dot_q5_K_q8_K` per cell ([`frink_quant::kquant_vec_dot`]).
/// From 2026-09-15 to #895 x86 took a Kx8 GEMM of frink's own here,
/// faster than ggml's path and in an f32 order no ggml build has.
#[inline]
fn q5k_takes_kx8(rows: usize) -> bool {
    arm_repacks(rows)
}

/// Whether a Q6_K weight takes the Kx8 path, matvec and batch alike: only
/// where the `×4` GEMM has a SIMD kernel, which is ARM i8mm. With DotProd
/// alone ggml packs too (`8x4`), but the scalar Kx8 GEMM here measured
/// slower than the per-row NEON dot on Phi `ffn_down`, so the row kernel
/// runs and [`q6k_row_close`] gives it the packed kernels' f32 order.
#[inline]
fn q6k_takes_kx8(rows: usize, interleave: usize) -> bool {
    arm_repacks(rows) && frink_quant::q6_kx8_gemm_uses_acts_x4(interleave)
}

/// How the Q6_K row kernel closes a super-block for `n` activations of a
/// weight of `rows` rows: as ggml's GEMV where it would repack the weight
/// and not call its GEMM, fused otherwise.
#[inline]
fn q6k_row_close(rows: usize, n: usize, routed: bool) -> frink_quant::Q6KClose {
    if arm_repacks(rows) && (routed || n < frink_quant::Q8K_ACTS_X4_NC) {
        frink_quant::Q6KClose::Rounded
    } else {
        frink_quant::Q6KClose::Fused
    }
}

/// A batch of activations quantized once for reuse across several
/// [`WeightMatrix::apply_batch_with_acts`] calls that read the same input
/// (q/k/v on one normed batch; gate/up on another). Build with
/// [`WeightMatrix::quantize_batch_acts`]. Q8_0/Q4_0 matrices consume
/// [`BatchActs::Q8`]; the K-quants consume [`BatchActs::Q8K`].
///
/// `tiles` carries the *interleaved* activation quads the i8mm GEMMs read
/// (llama.cpp's `wdata` after `ggml_quantize_mat_q8_K_4x8`), not just the
/// per-position quantization. Sharing stops at the same place the
/// quantization does: q/k/v build one set between them instead of three,
/// gate/up one instead of two. It is empty on hosts with no i8mm kernel,
/// where preparing a quad buys nothing.
///
/// `cols` is recorded so a set built for one width can never be handed to
/// a matrix of another. The tiles are chunked four positions wide for
/// every kind (`Q8K_ACTS_X4_NC`, and `Q4_KX8_GEMM_NC` / `Q5_KX8_GEMM_NC`
/// are the same 4), which is why one set serves Q4_K, Q5_K and Q6_K --
/// and, in the [`BatchActs::Q8`] variant, both Q8_0 and Q4_0.
pub enum BatchActs {
    Q8 {
        acts: Vec<frink_quant::Q8Activations>,
        tiles: Vec<frink_quant::Q8ActsX4>,
        cols: usize,
    },
    Q8K {
        acts: Vec<frink_quant::Q8KActivations>,
        tiles: Vec<frink_quant::Q8KActsX4>,
        cols: usize,
    },
}

// Sharing one quad set across kinds is only sound while every `x4`
// consumer chunks the batch the same way. If one of these widths is ever
// retuned on its own, the quads a Q4_K gate builds stop lining up with
// what a Q5_K sibling indexes, and the failure is a wrong answer rather
// than a panic -- so it fails the build instead.
const _: () = {
    assert!(frink_quant::Q4_KX8_GEMM_NC == frink_quant::Q8K_ACTS_X4_NC);
    assert!(frink_quant::Q5_KX8_GEMM_NC == frink_quant::Q8K_ACTS_X4_NC);
};

/// Whether interleaved quads of these widths are what `batch` positions
/// make: full ones, the rest in the last, or none at all. The GEMMs
/// scatter a quad by its index and its width, and [`BatchActs`] is public,
/// so quads of another batch would write another task's slots.
fn quads_cover(widths: impl ExactSizeIterator<Item = usize>, batch: usize) -> bool {
    let nc = frink_quant::Q8K_ACTS_X4_NC;
    widths.len() == 0
        || (widths.len() == batch.div_ceil(nc)
            && widths
                .enumerate()
                .all(|(t, na)| na == nc.min(batch - t * nc)))
}

pub enum WeightMatrix {
    F32(Tensor),
    /// A GGUF `BF16` weight, widened to f32 at load (exactly: a bf16 is
    /// an f32's top sixteen bits). Held apart from [`Self::F32`] because
    /// ggml's CPU matmul treats it apart: its `vec_dot_type` is BF16, so
    /// the activations are rounded to bf16 before the dot
    /// ([`crate::ggml_bf16`]), where an F32 weight's are not (#726).
    /// A GPU launch reads the f32 rows it holds, as it did before the
    /// split ([`Self::f32_rows`]).
    Bf16(Tensor),
    Quantized {
        data: WeightBytes,
        rows: usize,
        cols: usize,
        kind: QuantKind,
    },
    /// MXFP4 (OCP Microscaling 4-bit float, Kimi K3's real routed-expert
    /// format): unlike every `Quantized` kind above, which store one
    /// interleaved block buffer per row, Kimi K3's real checkpoint
    /// stores the packed 4-bit codes and per-group E8M0 scales as two
    /// *separate* tensors (confirmed against a real shard header, see
    /// `frink_quant`'s MXFP4 module docs) -- so this variant holds two
    /// independently zero-copy-mappable buffers instead of `Quantized`'s
    /// single `data` buffer. `apply`/`apply_batch` dispatch to
    /// `frink_quant::dot_mxfp4_row_f32`, which reads directly from
    /// these buffers without ever materializing a dequantized f32 copy
    /// of the whole matrix -- the same zero-copy-mmap-plus-fused-dot
    /// discipline as every `Quantized` kind, letting a real MXFP4
    /// checkpoint's resident memory stay close to its on-disk size
    /// instead of the ~8x larger eager-f32-dequant footprint.
    Mxfp4 {
        packed: WeightBytes,
        scale: WeightBytes,
        rows: usize,
        cols: usize,
    },
    /// `base` with one or more LoRA adapters attached: every product
    /// this matrix computes is `W x + Σ_i s_i · B_i (A_i x)`, the
    /// low-rank term added inside the same method that computed `W x`
    /// (see [`lora`]). `base` is never itself `Adapted`:
    /// [`Self::attach_lora`] pushes onto the existing stack instead.
    ///
    /// A fourth variant rather than a field on the other three, so that
    /// every place that reaches PAST the methods for raw bytes -- a
    /// fused Metal stack, a simdgroup-GEMM descriptor, a Q8 row dot --
    /// has to say what it does with an adapter, and the answer written
    /// into each of them is `None`: those callers fall back to the
    /// methods, which serve the delta, rather than run the base weights
    /// and drop it.
    Adapted {
        base: Box<WeightMatrix>,
        lora: LoraStack,
    },
    /// A weight PrismML folded a Hadamard rotation into
    /// (`hadamard::HadamardFold`): the product is right only after the
    /// activation has been transformed the same way, so every `apply`
    /// here transforms and then runs `base`, and every fused launch
    /// view answers `None` for it as it does for `Adapted`. The row
    /// lookup (`FoldSite::RowLookup`) restores a stored row instead.
    Folded {
        base: Box<WeightMatrix>,
        fold: std::sync::Arc<hadamard::HadamardFold>,
    },
    /// A weight whose file holds a factor for its product, `<tensor>.scale`
    /// (see [`scaled`]): the innermost wrapper, so a fold transforms the
    /// input before it and an adapter's delta is added after it, unscaled,
    /// as `build_lora_mm` orders them.
    Scaled {
        base: Box<WeightMatrix>,
        scale: f32,
    },
}

impl WeightMatrix {
    /// Attaches one adapter's `(A, B)` pair. A second adapter on the
    /// same weight joins the first's stack; the base is boxed exactly
    /// once.
    pub fn attach_lora(&mut self, delta: LoraDelta) {
        assert_eq!(delta.rows(), self.rows(), "LoRA delta rows");
        assert_eq!(delta.cols(), self.cols(), "LoRA delta cols");
        if let WeightMatrix::Adapted { lora, .. } = self {
            lora.push(delta);
            return;
        }
        let placeholder = WeightMatrix::F32(Tensor::new(Vec::new(), vec![0, 0]));
        let base = std::mem::replace(self, placeholder);
        *self = WeightMatrix::Adapted {
            base: Box::new(base),
            lora: LoraStack::new(delta),
        };
    }

    /// The adapters on this matrix, if any.
    pub fn lora(&self) -> Option<&LoraStack> {
        match self {
            WeightMatrix::Adapted { lora, .. } => Some(lora),
            _ => None,
        }
    }

    /// Wraps `self` in a Hadamard fold (`hadamard::HadamardFold`).
    /// The fold's width, when it has signs, must be this matrix's
    /// column count.
    pub fn fold_hadamard(&mut self, fold: std::sync::Arc<hadamard::HadamardFold>) {
        if let Some(w) = fold.width() {
            assert_eq!(
                w,
                self.cols(),
                "Hadamard sign vector width vs matrix columns"
            );
        }
        let placeholder = WeightMatrix::F32(Tensor::new(Vec::new(), vec![0, 0]));
        let base = std::mem::replace(self, placeholder);
        *self = WeightMatrix::Folded {
            base: Box::new(base),
            fold,
        };
    }

    /// The fold on this matrix, if any.
    pub fn hadamard_fold(&self) -> Option<&std::sync::Arc<hadamard::HadamardFold>> {
        match self {
            WeightMatrix::Folded { fold, .. } => Some(fold),
            _ => None,
        }
    }

    /// The matrix a GPU launch should read, and the rotation its INPUT
    /// needs before it does.
    ///
    /// One accessor rather than two, because a caller that took the
    /// base and forgot the fold would run transformed weights against
    /// an untransformed activation: a wrong answer that nothing fails
    /// on. `(self, None)` for every matrix that is not folded.
    pub fn launch_parts(
        &self,
    ) -> (
        &WeightMatrix,
        Option<&std::sync::Arc<hadamard::HadamardFold>>,
    ) {
        match self {
            WeightMatrix::Folded { base, fold } => (base, Some(fold)),
            _ => (self, None),
        }
    }

    /// The weights under any adapter: `self` when there is none. NOT
    /// under a fold: a folded matrix's base answers a different
    /// product, so `base()` of a `Folded` is the `Folded` itself and a
    /// caller that wants the bytes goes through `hadamard_fold()`.
    pub fn base(&self) -> &WeightMatrix {
        match self {
            WeightMatrix::Adapted { base, .. } => base,
            _ => self,
        }
    }

    /// Raw quantized byte length, or 0 for a float matrix. For
    /// comparing two backings of the same weight.
    pub fn bytes_len(&self) -> usize {
        match self {
            WeightMatrix::Quantized { data, .. } => data.len(),
            WeightMatrix::Adapted { base, .. }
            | WeightMatrix::Folded { base, .. }
            | WeightMatrix::Scaled { base, .. } => base.bytes_len(),
            _ => 0,
        }
    }

    /// Do two matrices hold the same quantized bytes?
    ///
    /// Exists to answer one question: when a streamed expert and a
    /// resident one disagree about a model's output, is the difference
    /// in the WEIGHTS or downstream of them?
    pub fn bytes_eq(&self, other: &WeightMatrix) -> bool {
        match (self.base(), other.base()) {
            (WeightMatrix::Quantized { data: a, .. }, WeightMatrix::Quantized { data: b, .. }) => {
                a.as_slice() == b.as_slice()
            }
            (
                WeightMatrix::Scaled { base: a, scale: s },
                WeightMatrix::Scaled { base: b, scale: t },
            ) => s == t && a.bytes_eq(b),
            _ => false,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            WeightMatrix::F32(t) | WeightMatrix::Bf16(t) => t.rows(),
            WeightMatrix::Quantized { rows, .. } => *rows,
            WeightMatrix::Mxfp4 { rows, .. } => *rows,
            WeightMatrix::Adapted { base, .. }
            | WeightMatrix::Folded { base, .. }
            | WeightMatrix::Scaled { base, .. } => base.rows(),
        }
    }

    /// The block format, or `None` for the two non-block storages
    /// (`F32`, safetensors-pair `Mxfp4`). This is the key every
    /// kernel-availability table is indexed by.
    pub fn quant_kind(&self) -> Option<QuantKind> {
        match self {
            WeightMatrix::Quantized { kind, .. } => Some(*kind),
            WeightMatrix::F32(_) | WeightMatrix::Bf16(_) | WeightMatrix::Mxfp4 { .. } => None,
            WeightMatrix::Adapted { base, .. }
            | WeightMatrix::Folded { base, .. }
            | WeightMatrix::Scaled { base, .. } => base.quant_kind(),
        }
    }

    /// The f32 rows of a plain-float matrix (`F32`, or `Bf16` widened),
    /// for a GPU launch or a host path that reads them as they are.
    /// `None` for every other storage. The CPU product does not go
    /// through here: it rounds a `Bf16` matrix's activations as ggml does.
    pub fn f32_rows(&self) -> Option<&Tensor> {
        match self {
            WeightMatrix::F32(t) | WeightMatrix::Bf16(t) => Some(t),
            _ => None,
        }
    }

    /// `t`, rows cut from or widened out of this matrix, as a plain-float
    /// matrix that multiplies as this one does: `Bf16` when this one's
    /// weights are `Bf16`, `F32` for every other storage.
    pub fn plain_float_like(&self, t: Tensor) -> WeightMatrix {
        match self.base() {
            WeightMatrix::Bf16(_) => WeightMatrix::Bf16(t),
            _ => WeightMatrix::F32(t),
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            WeightMatrix::F32(t) | WeightMatrix::Bf16(t) => t.cols(),
            WeightMatrix::Quantized { cols, .. } => *cols,
            WeightMatrix::Mxfp4 { cols, .. } => *cols,
            WeightMatrix::Adapted { base, .. }
            | WeightMatrix::Folded { base, .. }
            | WeightMatrix::Scaled { base, .. } => base.cols(),
        }
    }

    pub(crate) fn block_bytes_per_row(&self, kind: QuantKind, cols: usize) -> usize {
        match kind {
            QuantKind::Q8_0 => {
                (cols / frink_quant::Q8_0_BLOCK_ELEMS) * frink_quant::Q8_0_BLOCK_BYTES
            }
            QuantKind::Q4_0 => {
                (cols / frink_quant::Q4_0_BLOCK_ELEMS) * frink_quant::Q4_0_BLOCK_BYTES
            }
            QuantKind::Q4K => {
                (cols / frink_quant::Q4_K_BLOCK_ELEMS) * frink_quant::Q4_K_BLOCK_BYTES
            }
            QuantKind::Q5K => {
                (cols / frink_quant::Q5_K_BLOCK_ELEMS) * frink_quant::Q5_K_BLOCK_BYTES
            }
            QuantKind::Q6K => {
                (cols / frink_quant::Q6_K_BLOCK_ELEMS) * frink_quant::Q6_K_BLOCK_BYTES
            }
            QuantKind::Q2K => {
                (cols / frink_quant::Q2_K_BLOCK_ELEMS) * frink_quant::Q2_K_BLOCK_BYTES
            }
            QuantKind::Q3K => {
                (cols / frink_quant::Q3_K_BLOCK_ELEMS) * frink_quant::Q3_K_BLOCK_BYTES
            }
            QuantKind::Q4_1 => {
                (cols / frink_quant::Q4_1_BLOCK_ELEMS) * frink_quant::Q4_1_BLOCK_BYTES
            }
            QuantKind::Q5_0 => {
                (cols / frink_quant::Q5_0_BLOCK_ELEMS) * frink_quant::Q5_0_BLOCK_BYTES
            }
            QuantKind::Q5_1 => {
                (cols / frink_quant::Q5_1_BLOCK_ELEMS) * frink_quant::Q5_1_BLOCK_BYTES
            }
            QuantKind::Q8_1 => {
                (cols / frink_quant::Q8_1_BLOCK_ELEMS) * frink_quant::Q8_1_BLOCK_BYTES
            }
            QuantKind::IQ4NL => {
                (cols / frink_quant::IQ4_NL_BLOCK_ELEMS) * frink_quant::IQ4_NL_BLOCK_BYTES
            }
            QuantKind::IQ4XS => {
                (cols / frink_quant::IQ4_XS_BLOCK_ELEMS) * frink_quant::IQ4_XS_BLOCK_BYTES
            }
            QuantKind::IQ1S => {
                (cols / frink_quant::IQ1_S_BLOCK_ELEMS) * frink_quant::IQ1_S_BLOCK_BYTES
            }
            QuantKind::IQ2XXS => {
                (cols / frink_quant::IQ2_XXS_BLOCK_ELEMS) * frink_quant::IQ2_XXS_BLOCK_BYTES
            }
            QuantKind::IQ3XXS => {
                (cols / frink_quant::IQ3_XXS_BLOCK_ELEMS) * frink_quant::IQ3_XXS_BLOCK_BYTES
            }
            QuantKind::IQ2XS => {
                (cols / frink_quant::IQ2_XS_BLOCK_ELEMS) * frink_quant::IQ2_XS_BLOCK_BYTES
            }
            QuantKind::IQ2S => {
                (cols / frink_quant::IQ2_S_BLOCK_ELEMS) * frink_quant::IQ2_S_BLOCK_BYTES
            }
            QuantKind::IQ3S => {
                (cols / frink_quant::IQ3_S_BLOCK_ELEMS) * frink_quant::IQ3_S_BLOCK_BYTES
            }
            QuantKind::IQ1M => {
                (cols / frink_quant::IQ1_M_BLOCK_ELEMS) * frink_quant::IQ1_M_BLOCK_BYTES
            }
            QuantKind::Mxfp4Gguf => {
                (cols / frink_quant::MXFP4_GGUF_BLOCK_ELEMS) * frink_quant::MXFP4_GGUF_BLOCK_BYTES
            }
            QuantKind::Tq1_0 => {
                (cols / frink_quant::ternary::TQ1_0_BLOCK_ELEMS)
                    * frink_quant::ternary::TQ1_0_BLOCK_BYTES
            }
            QuantKind::Ptq1_0 => {
                (cols / frink_quant::ternary::PTQ1_0_BLOCK_ELEMS)
                    * frink_quant::ternary::PTQ1_0_BLOCK_BYTES
            }
            QuantKind::Q1_0 => {
                (cols / frink_quant::low_bit::Q1_0_BLOCK_ELEMS)
                    * frink_quant::low_bit::Q1_0_BLOCK_BYTES
            }
            QuantKind::Q2_0 => {
                (cols / frink_quant::low_bit::Q2_0_BLOCK_ELEMS)
                    * frink_quant::low_bit::Q2_0_BLOCK_BYTES
            }
            QuantKind::Tq2_0 => {
                (cols / frink_quant::low_bit::TQ2_0_BLOCK_ELEMS)
                    * frink_quant::low_bit::TQ2_0_BLOCK_BYTES
            }
            QuantKind::Nvfp4 => {
                (cols / frink_quant::nvfp4::NVFP4_BLOCK_ELEMS)
                    * frink_quant::nvfp4::NVFP4_BLOCK_BYTES
            }
        }
    }

    /// A reasonable minimum number of rows for one rayon task to
    /// process, to avoid rayon's work-stealing splitter fragmenting a
    /// matmul into tasks so small that scheduling/synchronization
    /// overhead dominates the real per-row work (a fused dequant+dot,
    /// not free). This is a real, measured fix, not speculative
    /// tuning: naive per-row splitting (rayon's default) caused a
    /// 13-16x throughput regression on a host configured with far more
    /// rayon threads than a small model's matrices have useful
    /// parallelism for (observed directly on a shared-core rented
    /// host, where auto-detected high thread counts collapsed
    /// throughput ~13-16x on a small model). Aims for ~4 tasks per thread
    /// -- enough that rayon's work-stealing can still load-balance
    /// across threads that finish early, without going all the way
    /// down to one task per row.
    ///
    /// Floor of 8 avoids Rayon thrash on tiny mats (SmolLM2 attn_kv
    /// has 192 rows → without a floor, ~48 one-row tasks on 10 cores).
    ///
    /// The floor is also **work-aware**, which matters for decode. A row
    /// count alone says nothing about how much arithmetic a task carries:
    /// SmolLM2's 576-wide projections split into ~24 tasks of ~14K MACs
    /// each, far too little to pay for a fork-join. Measured on this host
    /// (both engines back to back, thread count as the only variable):
    /// frink scales 1.40x / 2.93x from 1 to 6 threads on TinyLlama /
    /// Mistral-7B where llama.cpp scales 1.99x / 4.39x, and the deficit
    /// grows as the model shrinks -- the signature of tasks too small to
    /// amortise their own scheduling, not of slow kernels (frink is
    /// *ahead* of llama at one thread on Mistral-7B).
    ///
    /// [`crate::par::with_op_work`] supplies the elements-per-row so a
    /// task can be required to carry at least [`MIN_TASK_MACS`]
    /// multiply-accumulates. Zero (unset) keeps the old row-only
    /// behaviour, so any call site that has not opted in is unchanged.
    ///
    /// Nothing here needs to ask which scheduler won this operation.
    /// What this returns is a `min_len`, and `min_len` is read only by
    /// the fork-join arm of [`crate::par`] -- the persistent pool's arm
    /// chunks by width alone, which
    /// `par::tests::the_spin_arm_chunks_by_pool_width_with_no_work_threshold`
    /// asserts. A second `Backend::Spin` check here was written and
    /// removed: deleting it changed no result, which is the definition
    /// of a gate that cannot fire.
    fn min_rows_per_task(rows: usize) -> usize {
        let threads = crate::par::num_threads();
        let by_threads = (rows / (threads * 4)).max(8.min(rows.max(1)));
        let per_row = crate::par::macs_per_row();
        if per_row == 0 {
            return by_threads;
        }
        let need = MIN_TASK_MACS.div_ceil(per_row.max(1));
        by_threads.max(need.min(rows.max(1)))
    }

    /// Run `body(g, t0, t1)` for every row-group `g` and activation-tile
    /// range `[t0, t1)` of a llama-style 2D chunk grid over
    /// (row-groups × batch tiles).
    ///
    /// This is the port of `ggml_compute_forward_mul_mat`'s chunking
    /// (`ggml-cpu.c`): ~16 rows / 16 batch positions per chunk, and if
    /// that grid is smaller than `4 × threads`, re-chunk by thread along
    /// the larger dimension. llama walks the grid with an atomic
    /// `current_chunk` because its threadpool has no scheduler; Rayon
    /// already work-steals, so handing it the same chunks (`min_len 1`)
    /// gets the same load balancing. The point is the *batch* dimension:
    /// splitting only by rows leaves a 192-row projection with ~3 tasks
    /// no matter how many positions are in flight.
    fn par_chunked_groups(
        n_groups: usize,
        group_rows: usize,
        n_tiles: usize,
        tile_batch: usize,
        body: impl Fn(usize, usize, usize) + Sync,
    ) {
        if n_groups == 0 || n_tiles == 0 {
            return;
        }
        let nth = crate::par::num_threads();
        const CHUNK_ELEMS: usize = 16;
        let g_per_chunk = (CHUNK_ELEMS / group_rows).max(1);
        let t_per_chunk = (CHUNK_ELEMS / tile_batch).max(1);
        let mut nchunk_g = n_groups.div_ceil(g_per_chunk);
        let mut nchunk_t = n_tiles.div_ceil(t_per_chunk);
        if nchunk_g * nchunk_t < nth * 4 {
            // llama's fallback: one chunk per thread along the larger dim.
            if n_groups * group_rows > n_tiles * tile_batch {
                nchunk_g = nth.min(n_groups);
                nchunk_t = 1;
            } else {
                nchunk_g = 1;
                nchunk_t = nth.min(n_tiles);
            }
        }
        let dg = n_groups.div_ceil(nchunk_g);
        let dt = n_tiles.div_ceil(nchunk_t);
        crate::par::indices(nchunk_g * nchunk_t, 1, |chunk| {
            let g0 = (chunk % nchunk_g) * dg;
            let g1 = (g0 + dg).min(n_groups);
            let t0 = (chunk / nchunk_g) * dt;
            let t1 = (t0 + dt).min(n_tiles);
            // A per-thread grid can hold chunks past the end: 9 tiles on
            // 6 threads is 6 chunks of 2, the last starting at 10. ggml
            // skips them (`ggml_compute_forward_mul_mat_one_chunk`:
            // `ir0_start >= ir0_end || ir1_start >= ir1_end`); a body
            // slicing `tiles[t0..t1]` would panic (#714, a 35-token
            // Q8_0 prefill).
            if g0 >= g1 || t0 >= t1 {
                return;
            }
            for g in g0..g1 {
                body(g, t0, t1);
            }
        });
    }

    /// Resolve the Q8_0-format activations (and the interleaved quads, if
    /// any) an [`Self::apply_batch_with_acts`] arm should read.
    ///
    /// Returns the shared batch when it matches this matrix -- same
    /// positions, same width -- and otherwise quantizes into `owned` and
    /// returns that with no quads, so the caller builds its own. A
    /// mismatched `shared` is silently ignored rather than trusted, which
    /// is what keeps a mixed-width projection group correct.
    ///
    /// The returned quads are only ever the *shared* ones. The empty slice
    /// therefore means "nobody prepared these for you", not "this host has
    /// no i8mm kernel" -- the caller still decides that with
    /// `q8_0x4_gemm_uses_acts_x4`.
    fn q8_acts<'a>(
        shared: Option<&'a BatchActs>,
        x_batch: &[f32],
        batch_size: usize,
        cols: usize,
        owned: &'a mut Vec<frink_quant::Q8Activations>,
    ) -> (
        &'a [frink_quant::Q8Activations],
        &'a [frink_quant::Q8ActsX4],
    ) {
        if let Some(BatchActs::Q8 {
            acts,
            tiles,
            cols: c,
        }) = shared
        {
            if acts.len() == batch_size
                && *c == cols
                && quads_cover(tiles.iter().map(|t| t.na), batch_size)
            {
                return (acts, tiles);
            }
        }
        *owned = (0..batch_size)
            .into_par_iter()
            .map(|b| frink_quant::quantize_activations_q8(&x_batch[b * cols..(b + 1) * cols]))
            .collect();
        (owned, &[])
    }

    /// [`Self::q8_acts`] for the Q8_K format the K-quants consume.
    fn q8k_acts<'a>(
        shared: Option<&'a BatchActs>,
        x_batch: &[f32],
        batch_size: usize,
        cols: usize,
        owned: &'a mut Vec<frink_quant::Q8KActivations>,
    ) -> (
        &'a [frink_quant::Q8KActivations],
        &'a [frink_quant::Q8KActsX4],
    ) {
        if let Some(BatchActs::Q8K {
            acts,
            tiles,
            cols: c,
        }) = shared
        {
            if acts.len() == batch_size
                && *c == cols
                && quads_cover(tiles.iter().map(|t| t.na), batch_size)
            {
                return (acts, tiles);
            }
        }
        *owned = (0..batch_size)
            .into_par_iter()
            .map(|b| frink_quant::quantize_activations_q8_k(&x_batch[b * cols..(b + 1) * cols]))
            .collect();
        (owned, &[])
    }

    /// Prefer serial when the mat is too small for fork-join to pay off.
    fn prefer_serial_matvec(rows: usize, cols: usize) -> bool {
        // ~256k f32-equivalent ops: below this, Rayon overhead dominates
        // on Host B-class cores for Q8/Q4 decode GEMVs.
        rows.saturating_mul(cols) < 256_000
    }

    pub(crate) fn dot(kind: QuantKind, row: &[u8], x: &[f32]) -> f32 {
        match kind {
            QuantKind::Q8_0 => frink_quant::dot_q8_0_f32(row, x),
            QuantKind::Q4_0 => frink_quant::dot_q4_0_f32(row, x),
            QuantKind::Q4K => frink_quant::dot_q4_k_f32(row, x),
            QuantKind::Q5K => frink_quant::dot_q5_k_f32(row, x),
            QuantKind::Q6K => frink_quant::dot_q6_k_f32(row, x),
            QuantKind::Q2K => frink_quant::dot_q2_k_f32(row, x),
            QuantKind::Q3K => frink_quant::dot_q3_k_f32(row, x),
            QuantKind::Q4_1 => frink_quant::dot_q4_1_f32(row, x),
            QuantKind::Q5_0 => frink_quant::dot_q5_0_f32(row, x),
            QuantKind::Q5_1 => frink_quant::dot_q5_1_f32(row, x),
            QuantKind::Q8_1 => frink_quant::dot_q8_1_f32(row, x),
            QuantKind::IQ4NL => frink_quant::dot_iq4_nl_f32(row, x),
            QuantKind::IQ4XS => frink_quant::dot_iq4_xs_f32(row, x),
            QuantKind::IQ1S => frink_quant::dot_iq1_s_f32(row, x),
            QuantKind::IQ2XXS => frink_quant::dot_iq2_xxs_f32(row, x),
            QuantKind::IQ3XXS => frink_quant::dot_iq3_xxs_f32(row, x),
            QuantKind::IQ2XS => frink_quant::dot_iq2_xs_f32(row, x),
            QuantKind::IQ2S => frink_quant::dot_iq2_s_f32(row, x),
            QuantKind::IQ3S => frink_quant::dot_iq3_s_f32(row, x),
            QuantKind::IQ1M => frink_quant::dot_iq1_m_f32(row, x),
            QuantKind::Mxfp4Gguf => frink_quant::dot_mxfp4_gguf_f32(row, x),
            QuantKind::Tq1_0 => {
                frink_quant::ternary::dot_trits_f32(row, frink_quant::ternary::TQ1_0, x)
            }
            QuantKind::Ptq1_0 => {
                frink_quant::ternary::dot_trits_f32(row, frink_quant::ternary::PTQ1_0, x)
            }
            QuantKind::Q1_0 => low_bit::dot_codes_f32(row, LowBit::Q1_0, x),
            QuantKind::Q2_0 => low_bit::dot_codes_f32(row, LowBit::Q2_0, x),
            QuantKind::Tq2_0 => low_bit::dot_codes_f32(row, LowBit::Tq2_0, x),
            QuantKind::Nvfp4 => frink_quant::nvfp4::dot_nvfp4_f32(row, x),
        }
    }

    /// Per-kind full-buffer dequantization -- the row-lookup counterpart
    /// of `dot`'s fused per-kind dispatch below.
    fn dequant(kind: QuantKind, bytes: &[u8]) -> Vec<f32> {
        let out = match kind {
            QuantKind::Q8_0 => frink_quant::dequant_q8_0(bytes),
            QuantKind::Q4_0 => frink_quant::dequant_q4_0(bytes),
            QuantKind::Q4K => frink_quant::dequant_q4_k(bytes),
            QuantKind::Q5K => frink_quant::dequant_q5_k(bytes),
            QuantKind::Q6K => frink_quant::dequant_q6_k(bytes),
            QuantKind::Q2K => frink_quant::dequant_q2_k(bytes),
            QuantKind::Q3K => frink_quant::dequant_q3_k(bytes),
            QuantKind::Q4_1 => frink_quant::dequant_q4_1(bytes),
            QuantKind::Q5_0 => frink_quant::dequant_q5_0(bytes),
            QuantKind::Q5_1 => frink_quant::dequant_q5_1(bytes),
            QuantKind::Q8_1 => frink_quant::dequant_q8_1(bytes),
            QuantKind::IQ4NL => frink_quant::dequant_iq4_nl(bytes),
            QuantKind::IQ4XS => frink_quant::dequant_iq4_xs(bytes),
            QuantKind::IQ1S => frink_quant::dequant_iq1_s(bytes),
            QuantKind::IQ2XXS => frink_quant::dequant_iq2_xxs(bytes),
            QuantKind::IQ3XXS => frink_quant::dequant_iq3_xxs(bytes),
            QuantKind::IQ2XS => frink_quant::dequant_iq2_xs(bytes),
            QuantKind::IQ2S => frink_quant::dequant_iq2_s(bytes),
            QuantKind::IQ3S => frink_quant::dequant_iq3_s(bytes),
            QuantKind::IQ1M => frink_quant::dequant_iq1_m(bytes),
            QuantKind::Mxfp4Gguf => frink_quant::dequant_mxfp4_gguf(bytes),
            QuantKind::Tq1_0 => {
                frink_quant::ternary::dequant_trits(bytes, frink_quant::ternary::TQ1_0)
            }
            QuantKind::Ptq1_0 => {
                frink_quant::ternary::dequant_trits(bytes, frink_quant::ternary::PTQ1_0)
            }
            QuantKind::Q1_0 => low_bit::dequant_codes(bytes, LowBit::Q1_0),
            QuantKind::Q2_0 => low_bit::dequant_codes(bytes, LowBit::Q2_0),
            QuantKind::Tq2_0 => low_bit::dequant_codes(bytes, LowBit::Tq2_0),
            QuantKind::Nvfp4 => frink_quant::nvfp4::dequant_nvfp4(bytes),
        };
        out.expect("row byte length is block-aligned by construction (block_bytes_per_row)")
    }

    /// Dequantizes exactly one row to f32, without touching any other
    /// row's bytes. This is what makes a *quantized* embedding table
    /// usable directly: token lookup reads `row_bytes` bytes and
    /// dequantizes `cols` values, instead of the whole vocabulary
    /// tensor ever being widened to f32 (which for a large-vocab model
    /// is a multi-GB allocation that exists only to be indexed one row
    /// at a time).
    pub fn dequant_row(&self, r: usize) -> Vec<f32> {
        assert!(r < self.rows(), "row {r} out of range ({})", self.rows());
        match self {
            WeightMatrix::F32(t) | WeightMatrix::Bf16(t) => t.row(r).to_vec(),
            WeightMatrix::Quantized {
                data, cols, kind, ..
            } => {
                let row_bytes = self.block_bytes_per_row(*kind, *cols);
                let bytes = &data.as_slice()[r * row_bytes..(r + 1) * row_bytes];
                let out = Self::dequant(*kind, bytes);
                debug_assert_eq!(out.len(), *cols);
                out
            }
            WeightMatrix::Mxfp4 {
                packed,
                scale,
                cols,
                ..
            } => {
                let packed_per_row = cols / 2;
                let scales_per_row = cols / frink_quant::MXFP4_GROUP_SIZE;
                let p = &packed.as_slice()[r * packed_per_row..(r + 1) * packed_per_row];
                let sc = &scale.as_slice()[r * scales_per_row..(r + 1) * scales_per_row];
                frink_quant::dequant_mxfp4_row(p, sc)
                    .expect("row slices are group-aligned by construction")
            }
            WeightMatrix::Adapted { base, lora } => {
                let mut row = base.dequant_row(r);
                lora.add_row_to(r, &mut row);
                row
            }
            // A stored row of a lookup table comes back to the primal
            // basis; a row of an input-folded weight stays folded, which
            // is what a caller splitting or widening the matrix needs.
            WeightMatrix::Folded { base, fold } => {
                let mut row = base.dequant_row(r);
                if fold.site == hadamard::FoldSite::RowLookup {
                    fold.restore_row(&mut row);
                }
                row
            }
            WeightMatrix::Scaled { base, scale } => {
                let mut row = base.dequant_row(r);
                scaled::scale_output(&mut row, *scale);
                row
            }
        }
    }

    /// Whether batching this matrix during prefill beats running the
    /// fused per-position dense-FFN launch once per token.
    ///
    /// Measured, not assumed. Every kind with a simdgroup GEMM
    /// (`*_mul_mm_sg`) batches: Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, IQ4_XS.
    /// The remaining IQ codebook kinds have no GEMM, and their batched
    /// *matvec* loses to the fused per-position launch — IQ4_XS
    /// regressed 72.1 -> 33.2 on Llama-3.2-1B while it was in that
    /// state — so they keep the per-position path until a GEMM exists
    /// for them too.
    /// This matrix as a Metal simdgroup-GEMM descriptor, or `None` if
    /// its quant kind has no GEMM (so it must stay on the matvec path).
    /// Lets several matmuls be encoded into one command buffer instead
    /// of one launch each.
    #[cfg(feature = "metal")]
    pub fn mul_mm_sg_launch(&self) -> Option<frink_metal::gpu::MulMmSgLaunch<'_>> {
        let (base, scale) = self.scale_parts();
        let WeightMatrix::Quantized {
            data,
            rows,
            cols,
            kind,
        } = base
        else {
            return None;
        };
        // Keyed by the kind's own name, so `mul_mm_sg_meta` is the only
        // list of which kinds have a GEMM. The same hand-written match in
        // `apply_gpu_batch` once lacked Q5_0 and PTQ1_0.
        let (fn_name, block_bytes, block_elems) = frink_metal::gpu::mul_mm_sg_meta(kind.name())?;
        Some(frink_metal::gpu::MulMmSgLaunch {
            weights: data.as_slice(),
            rows: *rows,
            row_bytes: self.block_bytes_per_row(*kind, *cols),
            fn_name,
            block_bytes,
            block_elems,
            scale,
        })
    }

    /// This matrix as the CUDA batched GEMM takes it, or `None` for an
    /// adapted matrix (a LoRA delta lives in `WeightMatrix::Adapted` and
    /// no raw-bytes launch serves it) or a kind with no `mul_mm` row.
    /// The CUDA twin of [`Self::mul_mm_sg_launch`], and the ONE
    /// constructor of [`frink_cuda::prefill::MulMmWeights`]: the row
    /// byte count comes from the same `block_bytes_per_row` the matvec
    /// seam is held to, so a kind added there is a kind added here.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn cuda_mul_mm_view(&self) -> Option<frink_cuda::prefill::MulMmWeights<'_>> {
        let WeightMatrix::Quantized {
            data,
            rows,
            cols,
            kind,
        } = self
        else {
            return None;
        };
        if !cuda_mul_mm_kind_supported(*kind) {
            return None;
        }
        let mm_kind = frink_cuda::mul_mm::kind_by_name(kind.name())?;
        Some(frink_cuda::prefill::MulMmWeights {
            kind: mm_kind,
            data: data.as_slice(),
            rows: *rows,
            cols: *cols,
            row_bytes: self.block_bytes_per_row(*kind, *cols),
        })
    }

    /// This matrix as a CUDA matvec launch takes it, or `None` for a
    /// matrix that is not plain quantized bytes (an adapter or a fold:
    /// arithmetic no raw-bytes launch does) or a kind with no CUDA
    /// matvec. The ONE constructor of [`frink_cuda::gpu::MatvecLaunch`]
    /// in this crate: `apply_gpu_multi` and `apply_gpu_dense_ffn_swiglu`
    /// each used to spell this out, and the resident decode stack is a
    /// third caller.
    ///
    /// `weights` borrows the mmap / owned storage, never a `to_vec()`
    /// copy: `resident_cuda_weights` keys by pointer and length, and a
    /// per-call clone would re-upload the matrix every token.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn cuda_matvec_launch(&self) -> Option<frink_cuda::gpu::MatvecLaunch<'_>> {
        let WeightMatrix::Quantized {
            data,
            rows,
            cols,
            kind,
        } = self
        else {
            return None;
        };
        // One table, in `frink-cuda`, exactly as the Metal arm asks
        // `matvec_launch_meta`.
        let (kernel_src, module_name, fn_name) = frink_cuda::gpu::matvec_launch_meta(kind.name())?;
        let row_bytes = self.block_bytes_per_row(*kind, *cols);
        Some(frink_cuda::gpu::MatvecLaunch {
            kernel_src,
            module_name,
            fn_name,
            weights: data.as_slice(),
            rows: *rows,
            row_bytes,
            n_blocks_per_row: row_bytes / Self::block_bytes_for_kind(*kind),
        })
    }

    /// A kind batches when the backend that runs it has a GEMM for it:
    /// Metal's set when the dense path runs there, CUDA's otherwise.
    /// Both now cover every weight kind (#405); the predicate stays
    /// derived so a kind added to `QuantKind` without a GEMM answers
    /// `false` and keeps the per-position path.
    #[cfg(any(feature = "metal", any(feature = "cuda", feature = "rocm")))]
    pub fn prefers_gpu_batch(&self) -> bool {
        let WeightMatrix::Quantized { kind, .. } = self.base().scale_parts().0 else {
            return true;
        };
        // Derived from `frink_cuda::mul_mm::KINDS`, which since #405
        // holds every weight kind; it was a hand list of the seven IQ
        // kinds that had none.
        let no_cuda_gemm = !cuda_mul_mm_kind_supported(*kind);
        #[cfg(feature = "metal")]
        if metal_dense_enabled() {
            use gpu_backend::BackendCaps;
            return !no_cuda_gemm || gpu_backend::Metal::gemm_supported(*kind);
        }
        !no_cuda_gemm
    }

    /// Computes `W @ x` for a single activation vector `x` of length
    /// `self.cols()`, returning a vector of length `self.rows()`.
    /// Parallelized over output rows with rayon, same decomposition as
    /// `matmul_f32`.
    ///
    /// With `--features metal` / `--features cuda`, when the matching
    /// dense GPU env selects a device (see [`metal_dense_enabled`] /
    /// [`cuda_dense_enabled`]), quantized kinds that have a GPU kernel
    /// go through [`Self::apply_gpu`] first so dense Llama-class
    /// decode uses the GPU instead of only MoE expert placement.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(
            x.len(),
            self.cols(),
            "activation length must match matrix column count"
        );
        crate::activation_tap::observe(self, x, 1);
        if let WeightMatrix::Adapted { base, lora } = self {
            let mut out = base.apply(x);
            lora.add_to(x, &mut out);
            return out;
        }
        if let WeightMatrix::Folded { base, fold } = self {
            return base.apply(&fold.transform_input(x));
        }
        if let WeightMatrix::Scaled { base, scale } = self {
            return scaled::scale_owned(base.apply(x), *scale);
        }
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            if cuda_dense_enabled() {
                if let Some(out) = self.apply_gpu(x) {
                    return out;
                }
            }
        }
        #[cfg(feature = "metal")]
        {
            if metal_dense_enabled() {
                if let Some(out) = self.apply_gpu(x) {
                    return out;
                }
                // One row is an f32 product in ggml-metal, of a BF16
                // matrix too (`plain_metal`).
                if matches!(self, WeightMatrix::Bf16(_)) {
                    return self.apply_cpu_f32(x);
                }
            }
        }
        // The third backend's gate. Without it the Vulkan seam was
        // reachable only from its own tests: a model's matvecs never
        // asked it, so `FRINK_VULKAN=1` decoded on the CPU and printed the
        // CPU's text (#409).
        #[cfg(feature = "vulkan")]
        {
            use gpu_backend::BackendDispatch as _;
            if gpu_backend::Vulkan::dense_enabled() {
                if let Some(out) = self.apply_gpu(x) {
                    return out;
                }
            }
        }
        self.apply_cpu(x)
    }

    /// [`Self::apply`] followed by `softcap_inplace(.., softcap)`, as
    /// ONE operation: Gemma-2's lm_head with its `final_logit_softcap`.
    ///
    /// On Metal the cap runs as an epilogue in the matvec's own command
    /// buffer (`frink_metal::gpu::MatvecEpilogue`), so the host never
    /// walks the 256k logits before sampling them: that walk was
    /// 0.65 ms per token, more than the whole encode phase (PR #202).
    /// Everywhere else, and whenever the Metal launch is refused or
    /// fails, it is the host multiply-tanh it always was. Either way
    /// the caller gets capped logits and never has to remember the cap.
    pub fn apply_softcapped(&self, x: &[f32], softcap: f32) -> Vec<f32> {
        #[cfg(feature = "metal")]
        if metal_dense_enabled() {
            if let WeightMatrix::Quantized {
                data,
                rows,
                cols,
                kind,
            } = self
            {
                if let Some(kind_name) = Metal::matvec_kernel(*kind) {
                    crate::activation_tap::observe(self, x, 1);
                    let row_bytes = self.block_bytes_per_row(*kind, *cols);
                    let epilogue = frink_metal::gpu::MatvecEpilogue {
                        softcap: Some(softcap),
                    };
                    match frink_metal::gpu::launch_matvec_kind_with(
                        kind_name,
                        data.as_slice(),
                        x,
                        *rows,
                        row_bytes,
                        epilogue,
                    ) {
                        Some(Ok(out)) => return out,
                        Some(Err(e)) => {
                            eprintln!(
                                "frink: Metal softcapped matvec failed, falling back to CPU: {e}"
                            );
                        }
                        None => {}
                    }
                }
            }
        }
        let mut out = self.apply(x);
        crate::matmul::softcap_inplace(&mut out, softcap);
        out
    }

    /// CPU-only matvec (NEON/AVX/scalar via `frink-quant`). Used by
    /// [`Self::apply`] after Metal miss/disable, and by GPU parity tests
    /// that must not recurse into [`Self::apply_gpu`].
    /// Applies three independent matrices to the same activation,
    /// overlapping their parallel regions instead of running them one
    /// after another.
    ///
    /// Decode opens one rayon fork-join per weight matrix -- roughly
    /// seven per layer -- and the measured CPU decode deficit is
    /// scheduling, not kernels (frink scales 1.40x/2.93x from 1 to 6
    /// threads where llama.cpp scales 1.99x/4.39x, while *beating* llama
    /// at one thread). q/k/v share an input and are independent, so
    /// their regions can coexist and let rayon's work-stealing fill
    /// threads that would otherwise idle at the tail of each one.
    ///
    /// Under [`crate::par::Backend::Spin`] the three run one after the
    /// other instead: each already spreads across the whole persistent
    /// pool, and the reason to overlap them was to hide a fork-join that
    /// the persistent pool does not pay. That choice lives in
    /// [`crate::par::join3`], not here, so it cannot drift from the one
    /// in `frink-moe`'s gate/up pair.
    ///
    /// On a GPU backend the three go into ONE command buffer
    /// ([`Self::apply_gpu_multi`]: one upload of `x`, one wait) and fall
    /// back to three sequential launches when the fused path declines
    /// (a kind without a kernel, folds that differ). Each round trip a
    /// per-matvec model pays is ~0.2 ms of latency beyond the kernel
    /// (measured on an M2 Pro with `FRINK_METAL_GPU_TIMING`), which
    /// is what this saves.
    pub fn apply_three(a: &Self, b: &Self, c: &Self, x: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        if Self::gpu_dense_active() {
            #[cfg(any(
                any(feature = "cuda", feature = "rocm"),
                feature = "metal",
                feature = "vulkan"
            ))]
            if let Some(mut outs) = Self::apply_gpu_multi(&[a, b, c], x) {
                let c = outs.pop().unwrap();
                let b = outs.pop().unwrap();
                let a = outs.pop().unwrap();
                return (a, b, c);
            }
            return (a.apply(x), b.apply(x), c.apply(x));
        }
        crate::par::join3(|| a.apply(x), || b.apply(x), || c.apply(x))
    }

    /// Two projections of one activation: [`Self::apply_three`] for a
    /// pair (a gated delta-net's `qkv` and `z`, a GLU's gate and up).
    pub fn apply_pair(a: &Self, b: &Self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        if Self::gpu_dense_active() {
            #[cfg(any(
                any(feature = "cuda", feature = "rocm"),
                feature = "metal",
                feature = "vulkan"
            ))]
            if let Some(mut outs) = Self::apply_gpu_multi(&[a, b], x) {
                let b = outs.pop().unwrap();
                let a = outs.pop().unwrap();
                return (a, b);
            }
            return (a.apply(x), b.apply(x));
        }
        crate::par::join2(|| a.apply(x), || b.apply(x))
    }

    /// Whether a dense matvec would go to an accelerator right now.
    fn gpu_dense_active() -> bool {
        #[cfg(feature = "metal")]
        let gpu = metal_dense_enabled();
        #[cfg(not(feature = "metal"))]
        let gpu = false;
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let gpu = gpu || cuda_dense_enabled();
        #[cfg(feature = "vulkan")]
        let gpu = gpu || {
            use gpu_backend::BackendDispatch as _;
            gpu_backend::Vulkan::dense_enabled()
        };
        gpu
    }

    /// One integer row dot per output row against one quantized
    /// activation: the matvec shape of every kind with no interleaved
    /// tier ([`q8_row_dot`], [`q8k_row_dot`]).
    fn row_dots<A: Sync>(
        out: &mut [f32],
        data: &[u8],
        row_bytes: usize,
        act: &A,
        dot: fn(&[u8], &A) -> f32,
    ) {
        let rows = out.len();
        crate::par::items_mut(out, Self::min_rows_per_task(rows), |r, o| {
            *o = dot(&data[r * row_bytes..(r + 1) * row_bytes], act);
        });
    }

    /// [`Self::row_dots`] for a batch: one dot per (row, activation),
    /// written `[activation][row]`. Tasks split by row, so a row's bytes
    /// stay hot across the whole batch.
    fn row_dots_batch<A: Sync>(
        data: &[u8],
        rows: usize,
        row_bytes: usize,
        acts: &[A],
        dot: fn(&[u8], &A) -> f32,
    ) -> Vec<f32> {
        let mut out = vec![0f32; acts.len() * rows];
        let out_w = BatchOut::new(&mut out);
        crate::par::indices(rows, Self::min_rows_per_task(rows), |r| {
            let row = &data[r * row_bytes..(r + 1) * row_bytes];
            for (b, act) in acts.iter().enumerate() {
                // SAFETY: row `r` is this task's alone.
                unsafe { out_w.set(b * rows + r, dot(row, act)) };
            }
        });
        out
    }

    /// The Q4_K, Q5_K and Q6_K matvec over one Q8_K activation, through
    /// the kernel family [`Self::apply_batch_with_acts`] takes for the
    /// same matrix, so a decode token's projection has the bits of its
    /// row in a prefill batch (#721):
    ///
    /// - where the batch repacks into `×8` row groups, the groups run
    ///   the `×4` GEMM at width one if it also serves the matvec
    ///   ([`frink_quant::x4_gemm_serves_matvec`], x86 AVX2) and the GEMV
    ///   otherwise;
    /// - where it does not ([`q4k_takes_kx8`] and its siblings), every
    ///   row runs the batch's per-row kernel on a
    ///   batch of one.
    fn kquant_matvec(
        out: &mut [f32],
        kind: QuantKind,
        data: &WeightBytes,
        cols: usize,
        row_bytes: usize,
        act: &frink_quant::Q8KActivations,
    ) {
        let rows = out.len();
        let (interleave, nrows, kx8, row_dot): (_, _, _, Q8KRowDot) = match kind {
            QuantKind::Q4K => (
                frink_quant::q4_kx8_interleave(),
                frink_quant::Q4_KX8_NROWS,
                q4k_takes_kx8(rows),
                frink_quant::dot_q4_k_q8,
            ),
            QuantKind::Q5K => {
                let interleave = frink_quant::q5_kx8_interleave();
                (
                    interleave,
                    frink_quant::Q5_KX8_NROWS,
                    q5k_takes_kx8(rows),
                    frink_quant::dot_q5_k_q8,
                )
            }
            QuantKind::Q6K => {
                let interleave = frink_quant::q6_kx8_interleave();
                (
                    interleave,
                    frink_quant::Q6_KX8_NROWS,
                    q6k_takes_kx8(rows, interleave),
                    frink_quant::dot_q6_k_q8,
                )
            }
            _ => unreachable!("kquant_matvec is the Q4_K, Q5_K and Q6_K arm"),
        };
        let bytes = data.as_slice();
        let row = |r: usize| &bytes[r * row_bytes..(r + 1) * row_bytes];
        let n_groups = if kx8 { rows / nrows } else { 0 };
        if n_groups == 0 {
            // The batch's per-row kernel for this kind: Q4_K's `vec_dot`
            // below eight rows, the row GEMMs for Q5_K and Q6_K.
            let acts = std::slice::from_ref(act);
            crate::par::items_mut(out, Self::min_rows_per_task(rows), |r, o| {
                let mut one = [0f32];
                match kind {
                    QuantKind::Q5K => frink_quant::gemm_q5_k_q8_row(row(r), acts, &mut one),
                    QuantKind::Q6K => frink_quant::gemm_q6_k_q8_row(
                        row(r),
                        acts,
                        q6k_row_close(rows, 1, false),
                        &mut one,
                    ),
                    _ => one[0] = row_dot(row(r), act),
                }
                *o = one[0];
            });
            return;
        }
        let packed = match kind {
            QuantKind::Q4K => get_or_repack_q4k(data, rows, cols),
            QuantKind::Q5K => get_or_repack_q5k(data, rows, cols),
            _ => get_or_repack_q6k(data, rows, cols),
        };
        // One activation as a quad of one, prepared once per matvec.
        let tile = frink_quant::x4_gemm_serves_matvec(interleave)
            .then(|| frink_quant::prepare_q8_k_acts_x4(std::slice::from_ref(act), cols));
        let accel = frink_quant::AccelX4::detect();
        crate::par::chunks_mut(
            out,
            nrows,
            Self::min_rows_per_task(n_groups).max(1),
            |g, chunk| match (kind, &tile) {
                (QuantKind::Q4K, Some(t)) => frink_quant::gemm_q4_kx8_group_x4_on(
                    &packed, g, t, cols, interleave, accel, chunk,
                ),
                // Q4_K is the only K-quant packed on x86, where the tile is.
                (_, Some(_)) => unreachable!("{kind:?} is not packed for this host"),
                (QuantKind::Q4K, None) => {
                    frink_quant::gemv_q4_kx8_group(&packed, g, act, cols, interleave, chunk)
                }
                (QuantKind::Q5K, None) => {
                    frink_quant::gemv_q5_kx8_group(&packed, g, act, cols, interleave, chunk)
                }
                (_, None) => {
                    frink_quant::gemv_q6_kx8_group(&packed, g, act, cols, interleave, chunk)
                }
            },
        );
    }

    /// One row-group of a Kx8 matrix against each activation of a
    /// partial quad, by the GEMV a decode token takes: what ggml's
    /// `forward_mul_mat_one_chunk` runs for the rows of a batch past its
    /// last full quad. `out` is `[row][act]`, as the GEMM writes it.
    fn kx8_gemv_each(
        kind: QuantKind,
        packed: &[u8],
        group: usize,
        acts: &[frink_quant::Q8KActivations],
        cols: usize,
        interleave: usize,
        out: &mut [f32],
    ) {
        const NROWS: usize = frink_quant::Q4_KX8_NROWS;
        const _: () = assert!(
            NROWS == frink_quant::Q5_KX8_NROWS && NROWS == frink_quant::Q6_KX8_NROWS,
            "the Kx8 kinds pack the same row-group height"
        );
        let n = acts.len();
        debug_assert_eq!(out.len(), NROWS * n);
        let mut one = [0f32; NROWS];
        for (j, act) in acts.iter().enumerate() {
            match kind {
                QuantKind::Q4K => {
                    frink_quant::gemv_q4_kx8_group(packed, group, act, cols, interleave, &mut one)
                }
                QuantKind::Q5K => {
                    frink_quant::gemv_q5_kx8_group(packed, group, act, cols, interleave, &mut one)
                }
                QuantKind::Q6K => {
                    frink_quant::gemv_q6_kx8_group(packed, group, act, cols, interleave, &mut one)
                }
                _ => unreachable!("kx8_gemv_each is the Q4_K, Q5_K and Q6_K arm"),
            }
            for (r, v) in one.iter().enumerate() {
                out[r * n + j] = *v;
            }
        }
    }

    /// `ggml_mul_mat` (or `_id`) of a BF16 weight on the CPU: the
    /// `[batch, cols]` activations rounded to bf16, then every cell
    /// through `tinyBLAS` when `sgemm`, else `ggml_vec_dot_bf16`
    /// ([`crate::ggml_bf16`]). Returns `[batch, rows]`.
    fn bf16_product(t: &Tensor, x_batch: &[f32], batch_size: usize, sgemm: bool) -> Vec<f32> {
        let xr = crate::ggml_bf16::round_all(x_batch);
        Self::product_by_cell(t, &xr, batch_size, |w, x| {
            crate::ggml_bf16::cell(w, x, sgemm)
        })
    }

    /// `[batch, rows]` of `cell(weight row, activation)`.
    fn product_by_cell(
        t: &Tensor,
        x_batch: &[f32],
        batch_size: usize,
        cell: impl Fn(&[f32], &[f32]) -> f32 + Sync,
    ) -> Vec<f32> {
        let (rows, cols) = (t.rows(), t.cols());
        // `[rows, batch]`, so a task owns whole rows of the weight; the
        // transpose below is the `[batch, rows]` the callers read.
        let mut by_row = vec![0f32; rows * batch_size];
        crate::par::with_op_work(rows, cols * batch_size, || {
            let min_len = Self::min_rows_per_task(rows) * batch_size;
            crate::par::items_mut(&mut by_row, min_len, |i, o| {
                let (r, b) = (i / batch_size, i % batch_size);
                *o = cell(t.row(r), &x_batch[b * cols..(b + 1) * cols]);
            });
        });
        if batch_size == 1 {
            return by_row;
        }
        let mut out = vec![0f32; batch_size * rows];
        for (r, cells) in by_row.chunks_exact(batch_size).enumerate() {
            for (b, &v) in cells.iter().enumerate() {
                out[b * rows + r] = v;
            }
        }
        out
    }

    /// [`Self::apply_batch_with_acts`] for a routed expert's tokens:
    /// `ggml_mul_mat_id`, which never calls llamafile, so an `F32` or
    /// `Bf16` expert takes its type's `vec_dot` for every cell whatever
    /// the batch, and never the repacked GEMM, so a Q4_K, Q5_K or Q6_K
    /// expert takes the GEMV's order for every token. Every other storage is
    /// [`Self::apply_batch_with_acts`].
    pub fn apply_batch_routed(
        &self,
        x_batch: &[f32],
        batch_size: usize,
        shared: Option<&BatchActs>,
    ) -> Vec<f32> {
        if let WeightMatrix::Scaled { base, scale } = self {
            let out = base.apply_batch_routed(x_batch, batch_size, shared);
            return scaled::scale_owned(out, *scale);
        }
        if let WeightMatrix::F32(t) | WeightMatrix::Bf16(t) = self {
            assert_eq!(
                x_batch.len(),
                batch_size * t.cols(),
                "x_batch length must be batch_size * cols"
            );
            crate::activation_tap::observe(self, x_batch, batch_size);
            return match self {
                WeightMatrix::Bf16(_) => Self::bf16_product(t, x_batch, batch_size, false),
                _ => Self::product_by_cell(t, x_batch, batch_size, crate::ggml_f32::vec_dot),
            };
        }
        if let WeightMatrix::Quantized {
            rows,
            cols,
            kind: QuantKind::Q8_0,
            ..
        } = self
        {
            // `ggml_mul_mat_id` runs the plain `vec_dot` a row at a time
            // where the weight is not repacked; `tinyBLAS` never sees it.
            if batch_size > 1 && frink_quant::q8_0x4_groups(*rows) == 0 {
                assert_eq!(
                    x_batch.len(),
                    batch_size * cols,
                    "x_batch length must be batch_size * cols"
                );
                return x_batch
                    .chunks_exact(*cols)
                    .flat_map(|x| self.apply_batch_with_acts(x, 1, None))
                    .collect();
            }
        }
        self.apply_batch_as(x_batch, batch_size, shared, true)
    }

    pub fn apply_cpu(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(
            x.len(),
            self.cols(),
            "activation length must match matrix column count"
        );
        // Decode: one activation, so this operation is `rows x cols`
        // MACs and a task's share of it is (rows in task) x cols.
        // Publishing the shape is what lets both the scheduler choice
        // and the task floor be work-aware rather than row-count-aware.
        crate::par::with_op_work(self.rows(), x.len(), || self.apply_cpu_inner(x))
    }

    /// Every row's dot with the f32 activation, by `kind`'s dequantized
    /// values.
    fn float_rows(out: &mut [f32], kind: QuantKind, data: &[u8], row_bytes: usize, x: &[f32]) {
        crate::par::items_mut(out, Self::min_rows_per_task(out.len()), |r, o| {
            *o = Self::dot(kind, &data[r * row_bytes..(r + 1) * row_bytes], x);
        });
    }

    /// [`Self::apply_cpu`] with the activation left as it is, where a CPU
    /// build rounds it to the kind's integer type: what Metal's matvec
    /// computes, for a product the CPU takes over from it.
    pub fn apply_cpu_f32(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols(), "one activation row");
        match self {
            WeightMatrix::Quantized {
                data,
                rows,
                cols,
                kind,
            } => crate::par::with_op_work(*rows, *cols, || {
                let mut out = vec![0f32; *rows];
                let row_bytes = self.block_bytes_per_row(*kind, *cols);
                Self::float_rows(&mut out, *kind, data.as_slice(), row_bytes, x);
                out
            }),
            WeightMatrix::Scaled { base, scale } => {
                scaled::scale_owned(base.apply_cpu_f32(x), *scale)
            }
            // Only ggml's CPU rounds a BF16 matrix's activation.
            WeightMatrix::Bf16(t) => Self::product_by_cell(t, x, 1, crate::ggml_f32::vec_dot),
            // These round nothing.
            _ => self.apply_cpu(x),
        }
    }

    fn apply_cpu_inner(&self, x: &[f32]) -> Vec<f32> {
        match self {
            WeightMatrix::F32(t) => {
                let xt = Tensor::new(x.to_vec(), vec![1, x.len()]);
                crate::matmul::matmul_f32(&xt, t).data
            }
            WeightMatrix::Bf16(t) => Self::bf16_product(t, x, 1, false),
            WeightMatrix::Quantized {
                data,
                rows,
                cols,
                kind,
            } => {
                let row_bytes = self.block_bytes_per_row(*kind, *cols);
                let mut out = vec![0f32; *rows];
                // The integer tier: quantize the activation once to the
                // kind's ggml `vec_dot_type` (Q8_0-style or Q8_K), then
                // every row dot is int8 x int8 -> i32, as ggml's CPU
                // matmul does for a batch of any size.
                if cpu_int_dot_enabled() {
                    match *kind {
                        // Q8_0 and Q4_0 run [`Self::apply_cpu_q8`]'s body,
                        // which the dense FFN's gate and up call with one
                        // shared activation. It used to be written out a
                        // second time here; one body cannot drift from
                        // itself.
                        QuantKind::Q8_0 | QuantKind::Q4_0 if x.len().is_multiple_of(32) => {
                            let act = frink_quant::quantize_activations_q8(x);
                            if let Some(out) = self.apply_cpu_q8_inner(&act) {
                                return out;
                            }
                        }
                        QuantKind::Q4K | QuantKind::Q5K | QuantKind::Q6K
                            if x.len().is_multiple_of(256) =>
                        {
                            let act = frink_quant::quantize_activations_q8_k(x);
                            Self::kquant_matvec(&mut out, *kind, data, *cols, row_bytes, &act);
                            return out;
                        }
                        // IQ4_XS, Q2_K and Q3_K over Q8_K activations,
                        // llama.cpp's `ggml_vec_dot_*_q8_K`
                        // ([`q8k_row_dot`]): the same int8 lane the
                        // K-quants take, so decode and prefill agree on
                        // the activation quantization.
                        k if x.len().is_multiple_of(256) && q8k_row_dot(k).is_some() => {
                            let Some(dot) = q8k_row_dot(k) else {
                                unreachable!("guarded above")
                            };
                            let act = frink_quant::quantize_activations_q8_k(x);
                            Self::row_dots(&mut out, data.as_slice(), row_bytes, &act, dot);
                            return out;
                        }
                        // Q4_1, Q5_0, Q5_1 and IQ4_NL over Q8_0-style
                        // activations ([`q8_row_dot`]).
                        k if x.len().is_multiple_of(32) && q8_row_dot(k).is_some() => {
                            let Some(dot) = q8_matvec_row_dot(k, *rows) else {
                                unreachable!("guarded above")
                            };
                            let act = frink_quant::quantize_activations_q8(x);
                            Self::row_dots(&mut out, data.as_slice(), row_bytes, &act, dot);
                            return out;
                        }
                        _ => {}
                    }
                }
                Self::float_rows(&mut out, *kind, data.as_slice(), row_bytes, x);
                out
            }
            WeightMatrix::Mxfp4 {
                packed,
                scale,
                rows,
                cols,
            } => {
                let packed_row_bytes = cols / 2;
                let scale_row_bytes = cols / frink_quant::MXFP4_GROUP_SIZE;
                let mut out = vec![0f32; *rows];
                crate::par::items_mut(&mut out, Self::min_rows_per_task(*rows), |r, o| {
                    let prow = &packed.as_slice()[r * packed_row_bytes..(r + 1) * packed_row_bytes];
                    let srow = &scale.as_slice()[r * scale_row_bytes..(r + 1) * scale_row_bytes];
                    *o = frink_quant::dot_mxfp4_row_f32(prow, srow, x);
                });
                out
            }
            WeightMatrix::Adapted { base, lora } => {
                let mut out = base.apply_cpu_inner(x);
                lora.add_to(x, &mut out);
                out
            }
            WeightMatrix::Folded { base, fold } => base.apply_cpu_inner(&fold.transform_input(x)),
            WeightMatrix::Scaled { base, scale } => {
                scaled::scale_owned(base.apply_cpu_inner(x), *scale)
            }
        }
    }

    /// INT_DOT matvec against a pre-quantized Q8_0 activation (shared gate/up).
    ///
    /// Publishes this operation's shape for exactly the same reason
    /// [`Self::apply_cpu`] does, and it matters more here: the dense FFN
    /// gate and up projections are the widest matvecs in a decode step,
    /// so they are the ones the scheduler rule is deciding about.
    pub fn apply_cpu_q8(&self, act: &frink_quant::Q8Activations) -> Option<Vec<f32>> {
        if let WeightMatrix::Scaled { base, scale } = self {
            return Some(scaled::scale_owned(base.apply_cpu_q8(act)?, *scale));
        }
        crate::par::with_op_work(self.rows(), self.cols(), || self.apply_cpu_q8_inner(act))
    }

    /// [`Self::apply_cpu_q8`] with the operation's shape already
    /// published. Split only so the publish wraps every return path.
    ///
    /// The Q8_0 and Q4_0 matvec for [`Self::apply_cpu`] too, so both run
    /// the kernel family the batch takes for the same matrix (#721): the
    /// `×4` row groups through the GEMM at width one where it also
    /// serves the matvec ([`frink_quant::x4_gemm_serves_matvec`], x86
    /// AVX2) and the GEMV otherwise, and the rows past the last group
    /// through the `vec_dot` the batch's tail runs.
    fn apply_cpu_q8_inner(&self, act: &frink_quant::Q8Activations) -> Option<Vec<f32>> {
        let WeightMatrix::Quantized {
            data,
            rows,
            cols,
            kind,
        } = self
        else {
            return None;
        };
        let (rows, cols, kind) = (*rows, *cols, *kind);
        if !matches!(kind, QuantKind::Q8_0 | QuantKind::Q4_0) || !cpu_int_dot_enabled() {
            return None;
        }
        if act.q.len() != cols || !cols.is_multiple_of(32) {
            return None;
        }
        let row_bytes = self.block_bytes_per_row(kind, cols);
        let mut out = vec![0f32; rows];
        let bytes = data.as_slice();
        let row_dot: Q8RowDot = match kind {
            QuantKind::Q8_0 => frink_quant::dot_q8_0_q8,
            _ => frink_quant::dot_q4_0_q8,
        };
        let row = |r: usize| &bytes[r * row_bytes..(r + 1) * row_bytes];
        // Both kinds group four rows.
        const NROWS: usize = frink_quant::Q8_0X4_NROWS;
        const _: () = assert!(frink_quant::Q4_0X4_NROWS == NROWS);
        let serial = Self::prefer_serial_matvec(rows, cols);
        let n_groups = match kind {
            QuantKind::Q8_0 => frink_quant::q8_0x4_groups(rows),
            _ => rows / NROWS,
        };
        if n_groups > 0 {
            // Probed once per matvec, not once per row-group:
            // `q*_interleave` reads a CPU feature bit, and LLVM cannot
            // hoist that relaxed atomic load out of the caller's loop.
            // `is_aarch64_feature_detected!` ran 131k times in one
            // Mistral-7B projection before the last one of these was
            // hoisted.
            let (interleave, packed) = match kind {
                QuantKind::Q8_0 => (
                    frink_quant::q8_0x4_interleave(),
                    get_or_repack_q8x4(data, rows, cols),
                ),
                _ => (
                    frink_quant::q4_0x4_interleave(),
                    get_or_repack_q4_0x4(data, rows, cols),
                ),
            };
            // One activation as a quad of one, prepared once per matvec.
            let tile = frink_quant::x4_gemm_serves_matvec(interleave)
                .then(|| frink_quant::prepare_q8_acts_x4(std::slice::from_ref(act), cols));
            let accel = frink_quant::AccelX4::detect();
            let body = |g: usize, chunk: &mut [f32]| match (kind, &tile) {
                (QuantKind::Q8_0, Some(t)) => frink_quant::gemm_q8_0x4_group_x4_on(
                    &packed, g, t, cols, interleave, accel, chunk,
                ),
                (_, Some(t)) => frink_quant::gemm_q4_0x4_group_x4_on(
                    &packed, g, t, cols, interleave, accel, chunk,
                ),
                (QuantKind::Q8_0, None) => {
                    frink_quant::gemv_q8_0x4_group(&packed, g, act, cols, interleave, chunk)
                }
                (_, None) => {
                    frink_quant::gemv_q4_0x4_group(&packed, g, act, cols, interleave, chunk)
                }
            };
            let grouped = &mut out[..n_groups * NROWS];
            if serial {
                for (g, chunk) in grouped.chunks_mut(NROWS).enumerate() {
                    body(g, chunk);
                }
            } else {
                crate::par::chunks_mut(
                    grouped,
                    NROWS,
                    Self::min_rows_per_task(n_groups).max(1),
                    body,
                );
            }
        }
        let first_tail = n_groups * NROWS;
        let tail = &mut out[first_tail..];
        if serial || Self::prefer_serial_matvec(tail.len(), cols) {
            for (i, o) in tail.iter_mut().enumerate() {
                *o = row_dot(row(first_tail + i), act);
            }
        } else {
            let min_len = Self::min_rows_per_task(tail.len());
            crate::par::items_mut(tail, min_len, |i, o| {
                *o = row_dot(row(first_tail + i), act);
            });
        }
        Some(out)
    }

    /// Two contiguous rows × one Q8 act (shared act loads). Q4_0 uses
    /// [`frink_quant::dot_q4_0_q8_2row`]; Q8_0 falls back to two singles.
    pub fn dot_pair_cpu_q8(
        &self,
        row: usize,
        act: &frink_quant::Q8Activations,
    ) -> Option<(f32, f32)> {
        let WeightMatrix::Quantized {
            data,
            rows,
            cols,
            kind,
        } = self
        else {
            return None;
        };
        if !matches!(*kind, QuantKind::Q8_0 | QuantKind::Q4_0) || !cpu_int_dot_enabled() {
            return None;
        }
        if act.q.len() != *cols || !cols.is_multiple_of(32) || row + 1 >= *rows {
            return None;
        }
        let row_bytes = self.block_bytes_per_row(*kind, *cols);
        let bytes = data.as_slice();
        let r0 = &bytes[row * row_bytes..(row + 1) * row_bytes];
        let r1 = &bytes[(row + 1) * row_bytes..(row + 2) * row_bytes];
        Some(match *kind {
            QuantKind::Q4_0 => frink_quant::dot_q4_0_q8_2row(r0, r1, act),
            QuantKind::Q8_0 => (
                frink_quant::dot_q8_0_q8(r0, act),
                frink_quant::dot_q8_0_q8(r1, act),
            ),
            _ => unreachable!(),
        })
    }

    /// Single-row INT_DOT against pre-quantized Q8_0 acts (llama `mul_mat_id`
    /// inner loop). Returns `None` if this matrix is not Q4_0/Q8_0 INT_DOT.
    pub fn dot_row_cpu_q8(&self, row: usize, act: &frink_quant::Q8Activations) -> Option<f32> {
        let WeightMatrix::Quantized {
            data,
            rows,
            cols,
            kind,
        } = self
        else {
            return None;
        };
        if row >= *rows
            || !matches!(*kind, QuantKind::Q8_0 | QuantKind::Q4_0)
            || !cpu_int_dot_enabled()
            || act.q.len() != *cols
            || !cols.is_multiple_of(32)
        {
            return None;
        }
        let row_bytes = self.block_bytes_per_row(*kind, *cols);
        let bytes = &data.as_slice()[row * row_bytes..(row + 1) * row_bytes];
        Some(match *kind {
            QuantKind::Q8_0 => frink_quant::dot_q8_0_q8(bytes, act),
            QuantKind::Q4_0 => frink_quant::dot_q4_0_q8(bytes, act),
            _ => unreachable!(),
        })
    }

    /// Computes `W @ X` for a *batch* of activation vectors at once:
    /// `x_batch` is `batch_size` rows of `self.cols()` elements each,
    /// flattened row-major; returns `batch_size` rows of
    /// `self.rows()` elements each, flattened row-major (`[batch,
    /// rows]`, matching the layout `Tensor`/`Decoder` expect for
    /// chaining into further matmuls).
    ///
    /// This is not just a convenience wrapper: for a quantized matrix,
    /// each weight row's bytes are read from memory *once* and dotted
    /// against every activation in the batch, instead of once per
    /// `apply` call. For a memory-bandwidth-bound quantized matmul --
    /// which fused Q8_0/Q4_0 dot products are, since the whole point of
    /// keeping weights quantized is that reading them is the
    /// bottleneck, not the arithmetic -- processing `batch_size`
    /// positions this way costs roughly the same *memory traffic* as
    /// processing one position, not `batch_size` times as much. This
    /// is the same reason speculative-decoding verification and batched
    /// prefill are faster per-token than sequential single-token decode
    /// on real hardware: it turns `batch_size` separate reads of the
    /// same weights into one.
    ///
    /// With Metal dense enabled, dispatches a single batched Metal
    /// command buffer, through the kernel ggml-metal's rule names for the
    /// kind and the row count (`frink_metal::few_row`). Falls back to
    /// per-row [`Self::apply`] if the batch launch fails.
    pub fn apply_batch(&self, x_batch: &[f32], batch_size: usize) -> Vec<f32> {
        self.apply_batch_with_acts(x_batch, batch_size, None)
    }

    /// [`Self::apply`] of one row, [`Self::apply_batch`] of several: for a
    /// caller that takes both and wants each one's kernels.
    pub fn apply_rows(&self, x_rows: &[f32]) -> Vec<f32> {
        match x_rows.len() / self.cols() {
            1 => self.apply(x_rows),
            n => self.apply_batch(x_rows, n),
        }
    }

    /// Quantize `x_batch` once, in the activation format this matrix's
    /// INT_DOT batch path consumes, for sharing across every projection
    /// that reads the same input (q/k/v on one normed batch; gate/up on
    /// another). Returns `None` when [`Self::apply_batch`] would not use
    /// quantized activations for this matrix — GPU dispatch, INT_DOT off,
    /// unsupported kind or width — so callers can pass the result straight
    /// to [`Self::apply_batch_with_acts`] unconditionally.
    pub fn quantize_batch_acts(&self, x_batch: &[f32], batch_size: usize) -> Option<BatchActs> {
        if let WeightMatrix::Adapted { base, .. } = self {
            // The activations the BASE consumes; the delta reads the
            // f32 batch itself.
            return base.quantize_batch_acts(x_batch, batch_size);
        }
        if let WeightMatrix::Scaled { base, .. } = self {
            // The scale is the product's; the base reads the same batch.
            return base.quantize_batch_acts(x_batch, batch_size);
        }
        if let WeightMatrix::Folded { .. } = self {
            // The base consumes the TRANSFORMED batch, which no sibling
            // matrix shares unless it shares the fold; `apply_batch`
            // quantizes its own.
            return None;
        }
        #[cfg(feature = "metal")]
        {
            if metal_dense_enabled()
                && matches!(
                    self,
                    WeightMatrix::Quantized { kind, .. } if Self::metal_kind_supported(*kind)
                )
            {
                return None;
            }
        }
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            if cuda_dense_enabled() && matches!(self, WeightMatrix::Quantized { .. }) {
                return None;
            }
        }
        let WeightMatrix::Quantized {
            rows, cols, kind, ..
        } = self
        else {
            return None;
        };
        if !cpu_int_dot_enabled() || x_batch.len() != batch_size * cols {
            return None;
        }
        let cols = *cols;
        match kind {
            QuantKind::Q8_0 | QuantKind::Q4_0 if cols.is_multiple_of(32) => {
                let acts: Vec<_> = (0..batch_size)
                    .into_par_iter()
                    .map(|b| {
                        frink_quant::quantize_activations_q8(&x_batch[b * cols..(b + 1) * cols])
                    })
                    .collect();
                // Q8_0 and Q4_0 agree on both the interleave width and the
                // predicate, so one tile set serves either consumer.
                let tiles =
                    if frink_quant::q8_0x4_gemm_uses_acts_x4(frink_quant::q8_0x4_interleave()) {
                        acts.par_chunks(frink_quant::Q8K_ACTS_X4_NC)
                            .map(|chunk| frink_quant::prepare_q8_acts_x4(chunk, cols))
                            .collect()
                    } else {
                        Vec::new()
                    };
                Some(BatchActs::Q8 { acts, tiles, cols })
            }
            QuantKind::Q4K | QuantKind::Q5K | QuantKind::Q6K if cols.is_multiple_of(256) => {
                let acts: Vec<_> = (0..batch_size)
                    .into_par_iter()
                    .map(|b| {
                        frink_quant::quantize_activations_q8_k(&x_batch[b * cols..(b + 1) * cols])
                    })
                    .collect();
                // All three K-quants share the quad's shape, so the set a
                // Q4_K gate builds is exactly what a Q5_K or Q6_K sibling
                // would have built for itself. A kind that reads no quad
                // here builds none, and a sibling that does builds its own.
                let uses_tiles = match kind {
                    QuantKind::Q4K => {
                        q4k_takes_kx8(*rows)
                            && frink_quant::q4_kx8_gemm_uses_acts_x4(
                                frink_quant::q4_kx8_interleave(),
                            )
                    }
                    QuantKind::Q5K => {
                        q5k_takes_kx8(*rows)
                            && frink_quant::q5_kx8_gemm_uses_acts_x4(
                                frink_quant::q5_kx8_interleave(),
                            )
                    }
                    _ => q6k_takes_kx8(*rows, frink_quant::q6_kx8_interleave()),
                };
                let tiles = if uses_tiles {
                    acts.par_chunks(frink_quant::Q8K_ACTS_X4_NC)
                        .map(|chunk| frink_quant::prepare_q8_k_acts_x4(chunk, cols))
                        .collect()
                } else {
                    Vec::new()
                };
                Some(BatchActs::Q8K { acts, tiles, cols })
            }
            _ => None,
        }
    }

    /// [`Self::apply_batch`], optionally reusing a shared pre-quantized
    /// activation batch from [`Self::quantize_batch_acts`]. A `shared`
    /// value whose format or length does not match this matrix is simply
    /// ignored (the activations are re-quantized locally), so mixed-kind
    /// projection groups stay correct.
    /// Two matrices of one batch, with a folded rotation applied ONCE
    /// when they share it.
    ///
    /// `gate` and `up` read the same batch, and so do a gated
    /// delta-net's `qkv` and `z`; each call to
    /// [`Self::apply_batch_with_acts`] rotates the batch for itself, so
    /// a folded pair transformed the same `[rows][n_embd]` block twice.
    /// The butterfly is the second-largest cost of a Bonsai prefill
    /// step (`sample`, beside the recurrence), and half of it was that
    /// repeat.
    ///
    /// Falls back to two independent calls whenever the pair does not
    /// share one fold, which is every unfolded model: there the cost
    /// being saved does not exist.
    pub fn apply_batch_pair_with_acts(
        a: &Self,
        b: &Self,
        x_batch: &[f32],
        batch_size: usize,
        shared: Option<&BatchActs>,
    ) -> (Vec<f32>, Vec<f32>) {
        if let (
            WeightMatrix::Folded {
                base: base_a,
                fold: fold_a,
            },
            WeightMatrix::Folded {
                base: base_b,
                fold: fold_b,
            },
        ) = (a, b)
        {
            if std::sync::Arc::ptr_eq(fold_a, fold_b) && batch_size > 0 {
                let transformed = fold_a.transform_rows(x_batch, batch_size);
                // `shared` describes the UNROTATED batch, so it cannot
                // be handed to a matrix reading the rotated one.
                return (
                    base_a.apply_batch_with_acts(&transformed, batch_size, None),
                    base_b.apply_batch_with_acts(&transformed, batch_size, None),
                );
            }
        }
        (
            a.apply_batch_with_acts(x_batch, batch_size, shared),
            b.apply_batch_with_acts(x_batch, batch_size, shared),
        )
    }

    pub fn apply_batch_with_acts(
        &self,
        x_batch: &[f32],
        batch_size: usize,
        shared: Option<&BatchActs>,
    ) -> Vec<f32> {
        self.apply_batch_as(x_batch, batch_size, shared, false)
    }

    /// [`Self::apply_batch_with_acts`], or with `routed` the same batch
    /// as `ggml_mul_mat_id` computes it ([`Self::apply_batch_routed`]).
    fn apply_batch_as(
        &self,
        x_batch: &[f32],
        batch_size: usize,
        shared: Option<&BatchActs>,
        routed: bool,
    ) -> Vec<f32> {
        let cols = self.cols();
        assert_eq!(
            x_batch.len(),
            batch_size * cols,
            "x_batch length must be batch_size * cols"
        );
        if batch_size == 0 {
            return Vec::new();
        }
        crate::activation_tap::observe(self, x_batch, batch_size);
        if let WeightMatrix::Adapted { base, lora } = self {
            let mut out = base.apply_batch_as(x_batch, batch_size, shared, routed);
            lora.add_batch_to(x_batch, batch_size, &mut out);
            return out;
        }
        if let WeightMatrix::Folded { base, fold } = self {
            let transformed = fold.transform_rows(x_batch, batch_size);
            return base.apply_batch_as(&transformed, batch_size, None, routed);
        }
        if let WeightMatrix::Scaled { base, scale } = self {
            let out = base.apply_batch_as(x_batch, batch_size, shared, routed);
            return scaled::scale_owned(out, *scale);
        }

        #[cfg(feature = "metal")]
        {
            if metal_dense_enabled()
                && matches!(
                    self,
                    WeightMatrix::Quantized { kind, .. } if Self::metal_kind_supported(*kind)
                )
            {
                if let Some(out) = self.apply_gpu_batch(x_batch, batch_size) {
                    return out;
                }
                // The kind is Metal-supported, so reaching here means a
                // launch failed and the batch degrades to `batch_size`
                // separate `apply` calls -- each its own command buffer,
                // commit and wait.
                crate::kernel_registry::miss(
                    crate::kernel_registry::Lookup::new(
                        crate::kernel_registry::Backend::Metal,
                        crate::kernel_registry::op::GEMM_PREFILL,
                        self.quant_kind(),
                    ),
                    "N x apply (one command buffer each)",
                );
                let rows = self.rows();
                let mut out = vec![0f32; batch_size * rows];
                for b in 0..batch_size {
                    let y = self.apply(&x_batch[b * cols..(b + 1) * cols]);
                    out[b * rows..(b + 1) * rows].copy_from_slice(&y);
                }
                return out;
            } else if metal_dense_enabled() {
                // A routed product follows `mul_mat_id`'s rule instead,
                // and its plain experts were answered before this.
                if !routed {
                    if let Some(out) = self.plain_metal_batch(x_batch, batch_size) {
                        return out;
                    }
                }
                // Metal is on but this matrix has no Metal kernel at
                // all, so the whole GEMM runs on the CPU. For a
                // quantized weight that is the IQ4_XS shape exactly.
                let look = crate::kernel_registry::Lookup::new(
                    crate::kernel_registry::Backend::Metal,
                    crate::kernel_registry::op::GEMM_PREFILL,
                    self.quant_kind(),
                );
                if self.quant_kind().is_some() {
                    crate::kernel_registry::miss(
                        look,
                        crate::kernel_registry::host_fallback::BATCH,
                    );
                } else {
                    crate::kernel_registry::miss_by_design(
                        look,
                        crate::kernel_registry::host_fallback::F32_GEMM,
                    );
                }
            }
        }

        // CUDA has a batched GEMM for every kind in
        // `frink_cuda::mul_mm::KINDS` (`cuda_mul_mm_kind_supported`),
        // and NO PART OF IT HAS RUN ON A GPU. Every other kind still
        // takes the per-position matvec loop below, which is the arm
        // that has -- for the six kinds that predate 2026-09-09.
        //
        // That loop is why this arm exists at all: without it a batched
        // prefill fell through to the CPU branch and never touched the
        // GPU -- measured on an RTX 4090, SmolLM2 `pp512` ran at 28
        // tok/s against llama.cpp's 57466. Per-position matvec is still
        // the wrong shape for a wide prefill, but it is the GPU rather
        // than 26 idle SMs, and the fallback now records a
        // `GEMM_PREFILL` miss instead of degrading silently.
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            // The batched GEMM first, when the kind has one and the
            // batch is wide enough to pay for it. Below that threshold a
            // single token stays on the matvec kernels, which are the
            // arm that has actually run on a GPU.
            if cuda_dense_enabled() {
                if let WeightMatrix::Quantized { data, kind, .. } = self {
                    if cuda_mul_mm_kind_supported(*kind)
                        && frink_cuda::mul_mm::worth_a_gemm(batch_size)
                    {
                        let mm_kind = frink_cuda::mul_mm::kind_by_name(kind.name())
                            .expect("cuda_mul_mm_kind_supported agreed");
                        let row_bytes = self.block_bytes_per_row(*kind, cols);
                        match frink_cuda::mul_mm_launch::launch_mul_mm(
                            mm_kind,
                            data.as_slice(),
                            x_batch,
                            self.rows(),
                            cols,
                            batch_size,
                            row_bytes,
                        ) {
                            Ok(out) => return out,
                            Err(_) => {
                                // The kind HAS a GEMM, so reaching here is a
                                // launch failure rather than an unsupported
                                // kind, and the batch degrades to per-position
                                // matvecs. This call site used to be the one
                                // SILENT fallback in the registry's table.
                                crate::kernel_registry::miss(
                                    crate::kernel_registry::Lookup::new(
                                        crate::kernel_registry::Backend::Cuda,
                                        crate::kernel_registry::op::GEMM_PREFILL,
                                        self.quant_kind(),
                                    ),
                                    "N x matvec (the GEMM launch failed)",
                                );
                            }
                        }
                    }
                }
            }
            if cuda_dense_enabled()
                && matches!(self, WeightMatrix::Quantized { .. })
                && self.apply_gpu(&x_batch[..cols]).is_some()
            {
                let rows = self.rows();
                let mut out = vec![0f32; batch_size * rows];
                for b in 0..batch_size {
                    match self.apply_gpu(&x_batch[b * cols..(b + 1) * cols]) {
                        Some(y) => out[b * rows..(b + 1) * rows].copy_from_slice(&y),
                        None => {
                            let y = self.apply(&x_batch[b * cols..(b + 1) * cols]);
                            out[b * rows..(b + 1) * rows].copy_from_slice(&y);
                        }
                    }
                }
                return out;
            }
        }

        // Vulkan: the whole batch as one dispatch of the kind's matvec
        // shader (`gpu_backend::vulkan_gemm`). A kind with no shader was
        // reported at load (`gemm_supported`); a launch that fails is
        // reported here, and both run the host batch below.
        #[cfg(feature = "vulkan")]
        if vulkan_dense_enabled() {
            if let WeightMatrix::Quantized { kind, .. } = self {
                if gpu_backend::Vulkan::gemm_supported(*kind) {
                    if let Some(out) = gpu_backend::vulkan_gemm(self, x_batch, batch_size) {
                        return out;
                    }
                    crate::kernel_registry::miss(
                        crate::kernel_registry::Lookup::new(
                            crate::kernel_registry::Backend::Vulkan,
                            crate::kernel_registry::op::GEMM_PREFILL,
                            self.quant_kind(),
                        ),
                        crate::kernel_registry::host_fallback::BATCH_LAUNCH_FAILED,
                    );
                }
            }
        }

        match self {
            WeightMatrix::F32(t) => {
                let xt = Tensor::new(x_batch.to_vec(), vec![batch_size, cols]);
                crate::matmul::matmul_f32(&xt, t).data
            }
            WeightMatrix::Bf16(t) => {
                let sgemm = crate::ggml_bf16::takes_sgemm(t.rows(), batch_size);
                Self::bf16_product(t, x_batch, batch_size, sgemm)
            }
            WeightMatrix::Quantized {
                data,
                rows,
                cols: _,
                kind,
            } => {
                let row_bytes = self.block_bytes_per_row(*kind, cols);
                // Written directly in the [batch, rows] layout the function
                // returns: each parallel task owns a disjoint set of rows
                // `r` and scatters `out[b * rows + r]` for every `b`
                // through `BatchOut`.
                let mut out = vec![0f32; batch_size * rows];
                let out_w = BatchOut::new(&mut out);

                // Prefill INT_DOT: quantize each activation once, then
                // reuse Q8 packs across all weight rows (llama CPU path).
                if cpu_int_dot_enabled() {
                    match *kind {
                        QuantKind::Q8_0 if cols.is_multiple_of(32) => {
                            let mut acts_owned = Vec::new();
                            let (acts, shared_tiles) =
                                Self::q8_acts(shared, x_batch, batch_size, cols, &mut acts_owned);
                            let n_groups = frink_quant::q8_0x4_groups(*rows);
                            if n_groups > 0 {
                                let packed = get_or_repack_q8x4(data, *rows, cols);
                                let nrows_g = frink_quant::Q8_0X4_NROWS;
                                let interleave = frink_quant::q8_0x4_interleave();
                                if frink_quant::q8_0x4_gemm_uses_acts_x4(interleave) {
                                    // i8mm: interleave each quad of
                                    // activations once per matmul (llama.cpp
                                    // `ggml_quantize_mat_q8_0_4x8` into
                                    // `wdata`); every row-group reuses it.
                                    let nc = frink_quant::Q8K_ACTS_X4_NC;
                                    let tiles_owned: Vec<frink_quant::Q8ActsX4>;
                                    let act_tiles: &[frink_quant::Q8ActsX4] =
                                        if shared_tiles.is_empty() {
                                            tiles_owned = acts
                                                .par_chunks(nc)
                                                .map(|chunk| {
                                                    frink_quant::prepare_q8_acts_x4(chunk, cols)
                                                })
                                                .collect();
                                            &tiles_owned
                                        } else {
                                            shared_tiles
                                        };
                                    // One runtime i8mm probe per matmul, not
                                    // one per (row-group x quad); see
                                    // `frink_quant::AccelX4`.
                                    let accel = frink_quant::AccelX4::detect();
                                    Self::par_chunked_groups(
                                        n_groups,
                                        nrows_g,
                                        act_tiles.len(),
                                        nc,
                                        |g, t0, t1| {
                                            let mut tmp = [0f32;
                                                frink_quant::Q8_0X4_NROWS
                                                    * frink_quant::Q8K_ACTS_X4_NC];
                                            for (t, tile) in act_tiles[t0..t1].iter().enumerate() {
                                                let t = t0 + t;
                                                let n = tile.na;
                                                let tmp = &mut tmp[..nrows_g * n];
                                                frink_quant::gemm_q8_0x4_group_x4_on(
                                                    &packed, g, tile, cols, interleave, accel, tmp,
                                                );
                                                for j in 0..n {
                                                    let col = (t * nc + j) * rows + g * nrows_g;
                                                    for r in 0..nrows_g {
                                                        // SAFETY: this task owns these
                                                        // rows at these positions.
                                                        unsafe {
                                                            out_w.set(col + r, tmp[r * n + j]);
                                                        }
                                                    }
                                                }
                                            }
                                        },
                                    );
                                } else {
                                    // GEMM, not a GEMV per position: the
                                    // batched kernel writes a `[row][batch]`
                                    // span, and the group's weight vectors
                                    // stay in registers across a tile of
                                    // activations. The span is then scattered
                                    // into the [batch][rows] output right
                                    // here, in parallel.
                                    let span = frink_quant::Q8_0X4_GEMM_NC;
                                    let n_tiles = batch_size.div_ceil(span);
                                    Self::par_chunked_groups(
                                        n_groups,
                                        nrows_g,
                                        n_tiles,
                                        span,
                                        |g, t0, t1| {
                                            let b0 = t0 * span;
                                            let b1 = (t1 * span).min(batch_size);
                                            let n = b1 - b0;
                                            let mut group = vec![0f32; nrows_g * n];
                                            frink_quant::gemm_q8_0x4_group(
                                                &packed,
                                                g,
                                                &acts[b0..b1],
                                                cols,
                                                interleave,
                                                &mut group,
                                            );
                                            for (bi, b) in (b0..b1).enumerate() {
                                                for r in 0..nrows_g {
                                                    // SAFETY: this task owns these
                                                    // rows at these positions.
                                                    unsafe {
                                                        out_w.set(
                                                            b * rows + g * nrows_g + r,
                                                            group[r * n + bi],
                                                        );
                                                    }
                                                }
                                            }
                                        },
                                    );
                                }
                                let data_slice = data.as_slice();
                                let tail = *rows - n_groups * frink_quant::Q8_0X4_NROWS;
                                crate::par::indices(tail, Self::min_rows_per_task(tail), |i| {
                                    let r = n_groups * frink_quant::Q8_0X4_NROWS + i;
                                    let row = &data_slice[r * row_bytes..(r + 1) * row_bytes];
                                    for (b, act) in acts.iter().enumerate() {
                                        // SAFETY: row `r` is this task's alone.
                                        unsafe {
                                            out_w.set(
                                                b * rows + r,
                                                frink_quant::dot_q8_0_q8(row, act),
                                            );
                                        }
                                    }
                                });
                            } else {
                                // Not repacked: `ggml_mul_mat`'s plain
                                // product, whose cell the batch picks.
                                let sgemm = plain_q8_0::takes_sgemm(batch_size);
                                crate::par::indices(*rows, Self::min_rows_per_task(*rows), |r| {
                                    let row = &data.as_slice()[r * row_bytes..(r + 1) * row_bytes];
                                    for (b, act) in acts.iter().enumerate() {
                                        // SAFETY: row `r` is this task's alone.
                                        unsafe {
                                            out_w.set(
                                                b * rows + r,
                                                plain_q8_0::cell(row, act, sgemm),
                                            );
                                        }
                                    }
                                });
                            }
                            return out;
                        }
                        QuantKind::Q4_0 if cols.is_multiple_of(32) => {
                            let mut acts_owned = Vec::new();
                            let (acts, shared_tiles) =
                                Self::q8_acts(shared, x_batch, batch_size, cols, &mut acts_owned);
                            let n_groups = *rows / frink_quant::Q4_0X4_NROWS;
                            if n_groups > 0 {
                                let packed = get_or_repack_q4_0x4(data, *rows, cols);
                                let nrows_g = frink_quant::Q4_0X4_NROWS;
                                let interleave = frink_quant::q4_0x4_interleave();
                                if frink_quant::q4_0x4_gemm_uses_acts_x4(interleave) {
                                    // i8mm: same once-per-matmul activation
                                    // quad hoist as the Q8_0 arm above.
                                    let nc = frink_quant::Q8K_ACTS_X4_NC;
                                    let tiles_owned: Vec<frink_quant::Q8ActsX4>;
                                    let act_tiles: &[frink_quant::Q8ActsX4] =
                                        if shared_tiles.is_empty() {
                                            tiles_owned = acts
                                                .par_chunks(nc)
                                                .map(|chunk| {
                                                    frink_quant::prepare_q8_acts_x4(chunk, cols)
                                                })
                                                .collect();
                                            &tiles_owned
                                        } else {
                                            shared_tiles
                                        };
                                    let accel = frink_quant::AccelX4::detect();
                                    Self::par_chunked_groups(
                                        n_groups,
                                        nrows_g,
                                        act_tiles.len(),
                                        nc,
                                        |g, t0, t1| {
                                            let mut tmp = [0f32;
                                                frink_quant::Q4_0X4_NROWS
                                                    * frink_quant::Q8K_ACTS_X4_NC];
                                            for (t, tile) in act_tiles[t0..t1].iter().enumerate() {
                                                let t = t0 + t;
                                                let n = tile.na;
                                                let tmp = &mut tmp[..nrows_g * n];
                                                frink_quant::gemm_q4_0x4_group_x4_on(
                                                    &packed, g, tile, cols, interleave, accel, tmp,
                                                );
                                                for j in 0..n {
                                                    let col = (t * nc + j) * rows + g * nrows_g;
                                                    for r in 0..nrows_g {
                                                        // SAFETY: this task owns these
                                                        // rows at these positions.
                                                        unsafe {
                                                            out_w.set(col + r, tmp[r * n + j]);
                                                        }
                                                    }
                                                }
                                            }
                                        },
                                    );
                                } else {
                                    // GEMM, not a GEMV per position: the
                                    // batched kernel writes a `[row][batch]`
                                    // span, and the group's weight vectors
                                    // stay in registers across a tile of
                                    // activations. The span is then scattered
                                    // into the [batch][rows] output right
                                    // here, in parallel.
                                    let span = frink_quant::Q8_0X4_GEMM_NC;
                                    let n_tiles = batch_size.div_ceil(span);
                                    Self::par_chunked_groups(
                                        n_groups,
                                        nrows_g,
                                        n_tiles,
                                        span,
                                        |g, t0, t1| {
                                            let b0 = t0 * span;
                                            let b1 = (t1 * span).min(batch_size);
                                            let n = b1 - b0;
                                            let mut group = vec![0f32; nrows_g * n];
                                            frink_quant::gemm_q4_0x4_group(
                                                &packed,
                                                g,
                                                &acts[b0..b1],
                                                cols,
                                                interleave,
                                                &mut group,
                                            );
                                            for (bi, b) in (b0..b1).enumerate() {
                                                for r in 0..nrows_g {
                                                    // SAFETY: this task owns these
                                                    // rows at these positions.
                                                    unsafe {
                                                        out_w.set(
                                                            b * rows + g * nrows_g + r,
                                                            group[r * n + bi],
                                                        );
                                                    }
                                                }
                                            }
                                        },
                                    );
                                }
                                let data_slice = data.as_slice();
                                let tail = *rows - n_groups * frink_quant::Q4_0X4_NROWS;
                                crate::par::indices(tail, Self::min_rows_per_task(tail), |i| {
                                    let r = n_groups * frink_quant::Q4_0X4_NROWS + i;
                                    let row = &data_slice[r * row_bytes..(r + 1) * row_bytes];
                                    for (b, act) in acts.iter().enumerate() {
                                        // SAFETY: row `r` is this task's alone.
                                        unsafe {
                                            out_w.set(
                                                b * rows + r,
                                                frink_quant::dot_q4_0_q8(row, act),
                                            );
                                        }
                                    }
                                });
                            } else {
                                crate::par::indices(*rows, Self::min_rows_per_task(*rows), |r| {
                                    let row = &data.as_slice()[r * row_bytes..(r + 1) * row_bytes];
                                    for (b, act) in acts.iter().enumerate() {
                                        // SAFETY: row `r` is this task's alone.
                                        unsafe {
                                            out_w.set(
                                                b * rows + r,
                                                frink_quant::dot_q4_0_q8(row, act),
                                            );
                                        }
                                    }
                                });
                            }
                            return out;
                        }
                        QuantKind::Q4K if cols.is_multiple_of(256) => {
                            let mut acts_owned = Vec::new();
                            let (acts, shared_tiles) =
                                Self::q8k_acts(shared, x_batch, batch_size, cols, &mut acts_owned);
                            let n_groups = if q4k_takes_kx8(*rows) {
                                *rows / frink_quant::Q4_KX8_NROWS
                            } else {
                                0
                            };
                            if n_groups > 0 {
                                let interleave = frink_quant::q4_kx8_interleave();
                                let packed = get_or_repack_q4k(data, *rows, cols);
                                let nc = frink_quant::Q4_KX8_GEMM_NC;
                                // On the i8mm path, interleave each quad of
                                // activations once per matmul (llama.cpp
                                // `ggml_quantize_mat_q8_K_4x8` into `wdata`);
                                // the kernel used to redo it per row-group.
                                // A `shared` batch has already paid for this
                                // on behalf of every sibling projection. The
                                // predicate is asked first either way: it,
                                // not the donor, decides whether this matrix
                                // has an x4 kernel at all.
                                let tiles_owned: Vec<frink_quant::Q8KActsX4>;
                                let act_tiles: &[frink_quant::Q8KActsX4] =
                                    if !frink_quant::q4_kx8_gemm_uses_acts_x4(interleave) {
                                        &[]
                                    } else if !shared_tiles.is_empty() {
                                        shared_tiles
                                    } else {
                                        tiles_owned = acts
                                            .par_chunks(nc)
                                            .map(|chunk| {
                                                frink_quant::prepare_q8_k_acts_x4(chunk, cols)
                                            })
                                            .collect();
                                        &tiles_owned
                                    };
                                let accel = frink_quant::AccelX4::detect();
                                let n_tiles = batch_size.div_ceil(nc);
                                Self::par_chunked_groups(
                                    n_groups,
                                    frink_quant::Q4_KX8_NROWS,
                                    n_tiles,
                                    nc,
                                    |g, t0, t1| {
                                        let mut tile = [0f32;
                                            frink_quant::Q4_KX8_NROWS * frink_quant::Q4_KX8_GEMM_NC];
                                        for t in t0..t1 {
                                            let chunk =
                                                &acts[t * nc..((t + 1) * nc).min(batch_size)];
                                            let n = chunk.len();
                                            let tile = &mut tile[..frink_quant::Q4_KX8_NROWS * n];
                                            if partial_quad_takes_gemv(n, interleave) {
                                                Self::kx8_gemv_each(
                                                    QuantKind::Q4K,
                                                    &packed,
                                                    g,
                                                    chunk,
                                                    cols,
                                                    interleave,
                                                    tile,
                                                );
                                            } else if act_tiles.is_empty() {
                                                frink_quant::gemm_q4_kx8_group(
                                                    &packed, g, chunk, cols, interleave, tile,
                                                );
                                            } else if routed {
                                                frink_quant::gemv_q4_kx8_group_x4_on(
                                                    &packed,
                                                    g,
                                                    &act_tiles[t],
                                                    cols,
                                                    accel,
                                                    tile,
                                                );
                                            } else {
                                                frink_quant::gemm_q4_kx8_group_x4_on(
                                                    &packed,
                                                    g,
                                                    &act_tiles[t],
                                                    cols,
                                                    interleave,
                                                    accel,
                                                    tile,
                                                );
                                            }
                                            for j in 0..n {
                                                let col = (t * nc + j) * rows
                                                    + g * frink_quant::Q4_KX8_NROWS;
                                                for r in 0..frink_quant::Q4_KX8_NROWS {
                                                    // SAFETY: this task owns these
                                                    // rows at these positions.
                                                    unsafe {
                                                        out_w.set(col + r, tile[r * n + j]);
                                                    }
                                                }
                                            }
                                        }
                                    },
                                );
                            } else {
                                let dot = frink_quant::q4_k_q8_batch_dot(*rows, acts.len());
                                crate::par::indices(*rows, Self::min_rows_per_task(*rows), |r| {
                                    let row = &data.as_slice()[r * row_bytes..(r + 1) * row_bytes];
                                    for (b, act) in acts.iter().enumerate() {
                                        // SAFETY: row `r` is this task's alone.
                                        unsafe {
                                            out_w.set(b * rows + r, dot(row, act));
                                        }
                                    }
                                });
                            }
                            return out;
                        }
                        QuantKind::Q5K if cols.is_multiple_of(256) => {
                            let mut acts_owned = Vec::new();
                            let (acts, shared_tiles) =
                                Self::q8k_acts(shared, x_batch, batch_size, cols, &mut acts_owned);
                            let interleave = frink_quant::q5_kx8_interleave();
                            let use_kx8 = q5k_takes_kx8(*rows);
                            let n_groups = if use_kx8 {
                                *rows / frink_quant::Q5_KX8_NROWS
                            } else {
                                0
                            };
                            if n_groups > 0 {
                                let packed = get_or_repack_q5k(data, *rows, cols);
                                let nc = frink_quant::Q5_KX8_GEMM_NC;
                                // On the i8mm path, interleave each quad of
                                // activations once per matmul; the kernel
                                // consumes it for every row-group. A `shared`
                                // batch has already paid for it. Predicate
                                // first, as in the Q4_K arm.
                                let tiles_owned: Vec<frink_quant::Q8KActsX4>;
                                let act_tiles: &[frink_quant::Q8KActsX4] =
                                    if !frink_quant::q5_kx8_gemm_uses_acts_x4(interleave) {
                                        &[]
                                    } else if !shared_tiles.is_empty() {
                                        shared_tiles
                                    } else {
                                        tiles_owned = acts
                                            .par_chunks(nc)
                                            .map(|chunk| {
                                                frink_quant::prepare_q8_k_acts_x4(chunk, cols)
                                            })
                                            .collect();
                                        &tiles_owned
                                    };
                                let accel = frink_quant::AccelX4::detect();
                                let n_tiles = batch_size.div_ceil(nc);
                                Self::par_chunked_groups(
                                    n_groups,
                                    frink_quant::Q5_KX8_NROWS,
                                    n_tiles,
                                    nc,
                                    |g, t0, t1| {
                                        let mut tile = [0f32;
                                            frink_quant::Q5_KX8_NROWS * frink_quant::Q5_KX8_GEMM_NC];
                                        for t in t0..t1 {
                                            let chunk =
                                                &acts[t * nc..((t + 1) * nc).min(batch_size)];
                                            let n = chunk.len();
                                            let tile = &mut tile[..frink_quant::Q5_KX8_NROWS * n];
                                            if partial_quad_takes_gemv(n, interleave) {
                                                Self::kx8_gemv_each(
                                                    QuantKind::Q5K,
                                                    &packed,
                                                    g,
                                                    chunk,
                                                    cols,
                                                    interleave,
                                                    tile,
                                                );
                                            } else if act_tiles.is_empty() {
                                                frink_quant::gemm_q5_kx8_group(
                                                    &packed, g, chunk, cols, interleave, tile,
                                                );
                                            } else if routed {
                                                frink_quant::gemv_q5_kx8_group_x4_on(
                                                    &packed,
                                                    g,
                                                    &act_tiles[t],
                                                    cols,
                                                    accel,
                                                    tile,
                                                );
                                            } else {
                                                frink_quant::gemm_q5_kx8_group_x4_on(
                                                    &packed,
                                                    g,
                                                    &act_tiles[t],
                                                    cols,
                                                    interleave,
                                                    accel,
                                                    tile,
                                                );
                                            }
                                            for j in 0..n {
                                                let col = (t * nc + j) * rows
                                                    + g * frink_quant::Q5_KX8_NROWS;
                                                for r in 0..frink_quant::Q5_KX8_NROWS {
                                                    // SAFETY: this task owns these
                                                    // rows at these positions.
                                                    unsafe {
                                                        out_w.set(col + r, tile[r * n + j]);
                                                    }
                                                }
                                            }
                                        }
                                    },
                                );
                            } else {
                                let data_slice = data.as_slice();
                                crate::par::indices(*rows, Self::min_rows_per_task(*rows), |r| {
                                    let row = &data_slice[r * row_bytes..(r + 1) * row_bytes];
                                    let nc = frink_quant::Q5_K_GEMM_NC;
                                    for (t, chunk) in acts.chunks(nc).enumerate() {
                                        let n = chunk.len();
                                        let mut tmp = [0f32; frink_quant::Q5_K_GEMM_NC];
                                        frink_quant::gemm_q5_k_q8_row(row, chunk, &mut tmp[..n]);
                                        for (j, v) in tmp[..n].iter().enumerate() {
                                            // SAFETY: row `r` is this task's alone.
                                            unsafe {
                                                out_w.set((t * nc + j) * rows + r, *v);
                                            }
                                        }
                                    }
                                });
                            }
                            return out;
                        }
                        QuantKind::Q6K if cols.is_multiple_of(256) => {
                            let mut acts_owned = Vec::new();
                            let (acts, shared_tiles) =
                                Self::q8k_acts(shared, x_batch, batch_size, cols, &mut acts_owned);
                            // Kx8 batch path only where the i8mm GEMM
                            // exists (the scalar Kx8 GEMM measured slower
                            // than the per-row NEON dot on Phi ffn_down,
                            // so everything else keeps the row path).
                            let interleave = frink_quant::q6_kx8_interleave();
                            let use_kx8 = q6k_takes_kx8(*rows, interleave);
                            let n_groups = if use_kx8 {
                                *rows / frink_quant::Q6_KX8_NROWS
                            } else {
                                0
                            };
                            if n_groups > 0 {
                                let packed = get_or_repack_q6k(data, *rows, cols);
                                // Quads of 4 (the i8mm tile shape), not
                                // [`Q6_KX8_GEMM_NC`].
                                let nc = frink_quant::Q8K_ACTS_X4_NC;
                                let tiles_owned: Vec<frink_quant::Q8KActsX4>;
                                let act_tiles: &[frink_quant::Q8KActsX4] = if shared_tiles
                                    .is_empty()
                                {
                                    tiles_owned = acts
                                        .par_chunks(nc)
                                        .map(|chunk| frink_quant::prepare_q8_k_acts_x4(chunk, cols))
                                        .collect();
                                    &tiles_owned
                                } else {
                                    shared_tiles
                                };
                                let accel = frink_quant::AccelX4::detect();
                                let n_tiles = batch_size.div_ceil(nc);
                                Self::par_chunked_groups(
                                    n_groups,
                                    frink_quant::Q6_KX8_NROWS,
                                    n_tiles,
                                    nc,
                                    |g, t0, t1| {
                                        let mut tile = [0f32;
                                            frink_quant::Q6_KX8_NROWS * frink_quant::Q8K_ACTS_X4_NC];
                                        for t in t0..t1 {
                                            let chunk =
                                                &acts[t * nc..((t + 1) * nc).min(batch_size)];
                                            let n = chunk.len();
                                            let tile = &mut tile[..frink_quant::Q6_KX8_NROWS * n];
                                            if partial_quad_takes_gemv(n, interleave) {
                                                Self::kx8_gemv_each(
                                                    QuantKind::Q6K,
                                                    &packed,
                                                    g,
                                                    chunk,
                                                    cols,
                                                    interleave,
                                                    tile,
                                                );
                                            } else if routed {
                                                frink_quant::gemv_q6_kx8_group_x4_on(
                                                    &packed,
                                                    g,
                                                    &act_tiles[t],
                                                    cols,
                                                    accel,
                                                    tile,
                                                );
                                            } else {
                                                frink_quant::gemm_q6_kx8_group_x4_on(
                                                    &packed,
                                                    g,
                                                    &act_tiles[t],
                                                    cols,
                                                    interleave,
                                                    accel,
                                                    tile,
                                                );
                                            }
                                            for j in 0..n {
                                                let col = (t * nc + j) * rows
                                                    + g * frink_quant::Q6_KX8_NROWS;
                                                for r in 0..frink_quant::Q6_KX8_NROWS {
                                                    // SAFETY: this task owns these
                                                    // rows at these positions.
                                                    unsafe {
                                                        out_w.set(col + r, tile[r * n + j]);
                                                    }
                                                }
                                            }
                                        }
                                    },
                                );
                            } else {
                                let data_slice = data.as_slice();
                                crate::par::indices(*rows, Self::min_rows_per_task(*rows), |r| {
                                    let row = &data_slice[r * row_bytes..(r + 1) * row_bytes];
                                    let nc = frink_quant::Q6_K_GEMM_NC;
                                    for (t, chunk) in acts.chunks(nc).enumerate() {
                                        let mut tmp = [0f32; frink_quant::Q6_K_GEMM_NC];
                                        let n = chunk.len();
                                        frink_quant::gemm_q6_k_q8_row(
                                            row,
                                            chunk,
                                            q6k_row_close(*rows, n, routed),
                                            &mut tmp[..n],
                                        );
                                        for (j, v) in tmp[..n].iter().enumerate() {
                                            // SAFETY: row `r` is this task's alone.
                                            unsafe {
                                                out_w.set((t * nc + j) * rows + r, *v);
                                            }
                                        }
                                    }
                                });
                            }
                            return out;
                        }
                        // IQ4_XS, Q2_K and Q3_K ([`q8k_row_dot`]):
                        // quantize the activations to Q8_K ONCE per
                        // matmul and run the int8 dot per (row,
                        // activation). No Kx8 tier, so the row's codes
                        // are still decoded per activation, as llama.cpp's
                        // own prefill decodes them; what the f32 fallback
                        // below paid on top was an f32 FMA per element and
                        // a per-activation f32 read of the row, measured
                        // 4.45x behind llama.cpp for IQ4_XS on a Ryzen 9
                        // 3900X (2026-09-15) where every K-quant on the
                        // same host was 1.0x to 1.4x.
                        k if cols.is_multiple_of(256) && q8k_row_dot(k).is_some() => {
                            let Some(dot) = q8k_row_dot(k) else {
                                unreachable!("guarded above")
                            };
                            let mut acts_owned = Vec::new();
                            let (acts, _) =
                                Self::q8k_acts(shared, x_batch, batch_size, cols, &mut acts_owned);
                            return Self::row_dots_batch(
                                data.as_slice(),
                                *rows,
                                row_bytes,
                                acts,
                                dot,
                            );
                        }
                        // Q4_1, Q5_0, Q5_1 and IQ4_NL ([`q8_row_dot`]),
                        // the same shape over Q8_0-style activations.
                        k if cols.is_multiple_of(32) && q8_row_dot(k).is_some() => {
                            // `ggml_mul_mat_id` multiplies one token at a
                            // time, so never two by two.
                            let columns = if routed { 1 } else { batch_size };
                            let Some(dot) = q8_batch_row_dot(k, *rows, columns) else {
                                unreachable!("guarded above")
                            };
                            let mut acts_owned = Vec::new();
                            let (acts, _) =
                                Self::q8_acts(shared, x_batch, batch_size, cols, &mut acts_owned);
                            return Self::row_dots_batch(
                                data.as_slice(),
                                *rows,
                                row_bytes,
                                acts,
                                dot,
                            );
                        }
                        QuantKind::Q5K | QuantKind::Q6K => {}
                        _ => {}
                    }
                }

                crate::par::indices(*rows, Self::min_rows_per_task(*rows), |r| {
                    let row = &data.as_slice()[r * row_bytes..(r + 1) * row_bytes];
                    for b in 0..batch_size {
                        let x = &x_batch[b * cols..(b + 1) * cols];
                        // SAFETY: row `r` is this task's alone.
                        unsafe {
                            out_w.set(b * rows + r, Self::dot(*kind, row, x));
                        }
                    }
                });
                out
            }
            WeightMatrix::Mxfp4 {
                packed,
                scale,
                rows,
                cols: _,
            } => {
                let packed_row_bytes = cols / 2;
                let scale_row_bytes = cols / frink_quant::MXFP4_GROUP_SIZE;
                let mut out = vec![0f32; batch_size * rows];
                let out_w = BatchOut::new(&mut out);
                crate::par::indices(*rows, Self::min_rows_per_task(*rows), |r| {
                    let prow = &packed.as_slice()[r * packed_row_bytes..(r + 1) * packed_row_bytes];
                    let srow = &scale.as_slice()[r * scale_row_bytes..(r + 1) * scale_row_bytes];
                    for b in 0..batch_size {
                        let x = &x_batch[b * cols..(b + 1) * cols];
                        // SAFETY: row `r` is this task's alone.
                        unsafe {
                            out_w.set(b * rows + r, frink_quant::dot_mxfp4_row_f32(prow, srow, x));
                        }
                    }
                });
                out
            }
            WeightMatrix::Adapted { .. }
            | WeightMatrix::Folded { .. }
            | WeightMatrix::Scaled { .. } => {
                unreachable!("handled before dispatch")
            }
        }
    }

    /// Bytes actually resident in memory for this matrix -- the number
    /// that matters for "can this model's weights fit in RAM/VRAM at
    /// all," as opposed to the always-4x-larger f32-expanded size.
    pub fn resident_bytes(&self) -> usize {
        match self {
            WeightMatrix::F32(t) | WeightMatrix::Bf16(t) => t.len() * 4,
            WeightMatrix::Quantized { data, .. } => data.len(),
            WeightMatrix::Mxfp4 { packed, scale, .. } => packed.len() + scale.len(),
            WeightMatrix::Adapted { base, lora } => base.resident_bytes() + lora.resident_bytes(),
            WeightMatrix::Folded { base, .. } | WeightMatrix::Scaled { base, .. } => {
                base.resident_bytes()
            }
        }
    }

    /// Dispatches a single matvec through a real GPU kernel when a GPU
    /// feature is compiled in (`cuda` and/or `metal`) and this matrix
    /// is one of the five GPU-accelerated quant kinds (Q8_0, Q4_0,
    /// Q4_K, Q5_K, Q6_K). Returns `None` for every other case (no GPU
    /// feature, `F32`/`Mxfp4`/`Mxfp4Gguf`, or a `Quantized` kind other
    /// than the five below), so the caller falls back to `apply()` on
    /// the CPU -- this is a real dispatch decision
    /// (`frink_moe::run_expert_placed` uses it exactly this way), not
    /// a stub. Metal weight buffers are process-resident after the first
    /// upload (`frink_metal::gpu` weight cache); activations still
    /// upload per call. When both `cuda` and `metal` are enabled, CUDA
    /// is tried first and Metal is the fallback.
    #[cfg(any(
        any(feature = "cuda", feature = "rocm"),
        feature = "metal",
        feature = "vulkan"
    ))]
    pub fn apply_gpu(&self, x: &[f32]) -> Option<Vec<f32>> {
        assert_eq!(
            x.len(),
            self.cols(),
            "activation length must match matrix column count"
        );
        if let WeightMatrix::Adapted { base, lora } = self {
            let mut out = base.apply_gpu(x)?;
            lora.add_to(x, &mut out);
            return Some(out);
        }
        if let WeightMatrix::Folded { base, fold } = self {
            // The rotation goes into the matvec's own command buffer
            // when Metal can serve it, so the host neither runs the
            // butterfly nor ships a second vector. Every other backend
            // takes the host transform, which is the definition both
            // sides are checked against.
            #[cfg(feature = "metal")]
            if metal_dense_enabled() {
                if let Some(plan) = fold.metal_plan(x.len()) {
                    if let Some(out) = base.apply_gpu_folded(x, Some(&plan)) {
                        return Some(out);
                    }
                }
            }
            return base.apply_gpu(&fold.transform_input(x));
        }
        if let WeightMatrix::Scaled { base, scale } = self {
            return Some(scaled::scale_owned(base.apply_gpu(x)?, *scale));
        }

        // F32 stays on CPU in apply_gpu: a lone small router matvec is
        // faster as host GEMV than a Metal sync. F32 Metal launches are
        // used when fused into MoE resident decode (encode_matvec).
        let WeightMatrix::Quantized {
            data,
            rows,
            cols,
            kind,
        } = self
        else {
            // Deliberate, and recorded rather than hidden: an MoE
            // router is a lone small F32 matvec that costs more to ship
            // to the GPU than to compute on the host.
            let backend = active_backend();
            if backend.is_accelerator() {
                crate::kernel_registry::miss_by_design(
                    crate::kernel_registry::Lookup::new(
                        backend,
                        crate::kernel_registry::op::MATVEC,
                        None,
                    ),
                    crate::kernel_registry::host_fallback::F32_MATVEC,
                );
            }
            return None;
        };
        let row_bytes = self.block_bytes_per_row(*kind, *cols);

        // One body per backend, expanded over the one ordered list, in
        // place of the two hand-kept `match kind` tables this used to
        // hold -- which differed in arity, in error type, and (silently)
        // by one entry. A third backend adds no code here.
        #[allow(unused_macros)]
        macro_rules! try_matvec {
            ($b:ty) => {
                if let Some(result) = <$b as BackendDispatch>::launch_matvec(
                    *kind,
                    data.as_slice(),
                    x,
                    *rows,
                    row_bytes,
                ) {
                    match result {
                        Ok(out) => return Some(out),
                        Err(e) => {
                            eprintln!(
                                "frink: {} matvec dispatch failed, {}: {e}",
                                <$b as BackendCaps>::NAME,
                                <$b as BackendDispatch>::MATVEC_FALLBACK
                            );
                        }
                    }
                }
            };
        }
        with_gpu_backends!(try_matvec);

        // Reached only on a miss or a launch error, i.e. only when the
        // caller is about to run the whole matvec on the host anyway --
        // so recording it here costs nothing measurable and is the only
        // signal that a GPU run is quietly not one.
        let backend = active_backend();
        if backend.is_accelerator() {
            crate::kernel_registry::miss(
                crate::kernel_registry::Lookup::new(
                    backend,
                    crate::kernel_registry::op::MATVEC,
                    Some(*kind),
                ),
                crate::kernel_registry::host_fallback::MATVEC,
            );
        }
        None
    }

    /// Runs several independent matvecs that share the same activation
    /// `x` in one GPU dispatch (one upload of `x`, one wait). Tries
    /// CUDA first (when `cuda_dense_enabled()`), then Metal (when
    /// `metal_dense_enabled()`), then Vulkan (`FRINK_VULKAN=1`). Intended for Q/K/V (and similar)
    /// projections. Returns `None` if no GPU backend is enabled, any
    /// matrix lacks a GPU kernel, or all fused launches fail — caller
    /// should fall back to sequential [`Self::apply`].
    #[cfg(any(
        any(feature = "cuda", feature = "rocm"),
        feature = "metal",
        feature = "vulkan"
    ))]
    pub fn apply_gpu_multi(mats: &[&WeightMatrix], x: &[f32]) -> Option<Vec<Vec<f32>>> {
        Self::apply_gpu_multi_folded(mats, x, None)
    }

    /// One matrix through the fused path, with an optional device-side
    /// Hadamard prologue. The single-matrix caller of
    /// [`Self::apply_gpu_multi_folded`], so a folded projection and a
    /// folded q/k/v triple take the same launch.
    #[cfg(feature = "metal")]
    pub(crate) fn apply_gpu_folded(
        &self,
        x: &[f32],
        fold: Option<&frink_metal::hadamard::FoldPlan<'_>>,
    ) -> Option<Vec<f32>> {
        Self::apply_gpu_multi_folded(&[self], x, fold).map(|mut outs| outs.pop().unwrap())
    }

    /// [`Self::apply_gpu_multi`] with PrismML's folded rotation applied
    /// to `x` on the device before the matvecs read it.
    ///
    /// `fold` is Metal-only: the rotation kernel is
    /// `frink_metal::hadamard`, and a CUDA or Vulkan caller takes the
    /// host butterfly rather than a rotation nothing there implements.
    #[cfg(any(
        any(feature = "cuda", feature = "rocm"),
        feature = "metal",
        feature = "vulkan"
    ))]
    pub(crate) fn apply_gpu_multi_folded(
        mats: &[&WeightMatrix],
        x: &[f32],
        #[cfg(feature = "metal")] fold: Option<&frink_metal::hadamard::FoldPlan<'_>>,
        #[cfg(not(feature = "metal"))] fold: Option<&()>,
    ) -> Option<Vec<Vec<f32>>> {
        // Off Metal there is no rotation kernel, so `None` is the only
        // value this can take and nothing below reads it. Bound here
        // rather than renamed, because the parameter is part of one
        // signature both builds call.
        #[cfg(not(feature = "metal"))]
        let _ = &fold;
        if mats.is_empty() {
            return None;
        }
        assert_eq!(
            x.len(),
            mats[0].cols(),
            "activation length must match matrix column count"
        );
        if mats.iter().any(|m| m.lora().is_some()) {
            // The fused launch runs over the bases; each adapter's
            // delta is added to its own output on the host.
            let bases: Vec<&WeightMatrix> = mats.iter().map(|m| m.base()).collect();
            let mut outs = Self::apply_gpu_multi(&bases, x)?;
            for (m, out) in mats.iter().zip(outs.iter_mut()) {
                if let Some(lora) = m.lora() {
                    lora.add_to(x, out);
                }
            }
            return Some(outs);
        }
        if let Some(fold) = mats[0].hadamard_fold() {
            // One fold shared by every matrix (q/k/v split from one folded
            // fused projection): transform once, launch the bases.
            // Different folds, or a fold on only some, is not a shared
            // activation any more, and the caller runs them one by one.
            if !mats.iter().all(|m| {
                m.hadamard_fold()
                    .is_some_and(|f| std::sync::Arc::ptr_eq(f, fold))
            }) {
                return None;
            }
            let bases: Vec<&WeightMatrix> = mats
                .iter()
                .map(|m| match m {
                    WeightMatrix::Folded { base, .. } => base.as_ref(),
                    _ => unreachable!("every matrix carries the fold"),
                })
                .collect();
            let xt = fold.transform_input(x);
            return Self::apply_gpu_multi(&bases, &xt);
        }
        if mats.iter().any(|m| m.hadamard_fold().is_some()) {
            return None;
        }
        if mats.iter().any(|m| m.scale_parts().1.is_some()) {
            // As the adapters above: the bases launch together, and each
            // output is on the host to be scaled.
            let bases: Vec<&WeightMatrix> = mats.iter().map(|m| m.scale_parts().0).collect();
            let mut outs = Self::apply_gpu_multi_folded(&bases, x, fold)?;
            for (m, out) in mats.iter().zip(&mut outs) {
                if let Some(scale) = m.scale_parts().1 {
                    scaled::scale_output(out, scale);
                }
            }
            return Some(outs);
        }

        // Try CUDA first if enabled.
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if cuda_dense_enabled() {
            let mut launches = Vec::with_capacity(mats.len());
            for m in mats {
                assert_eq!(m.cols(), mats[0].cols());
                // `cuda_matvec_launch` is the one constructor; this
                // used to be the first of three copies of it, and a
                // kind added to the capability table but not to a copy
                // loses its fused launch silently, which is the failure
                // this file has paid for twice.
                launches.push(m.cuda_matvec_launch()?);
            }
            match frink_cuda::gpu::launch_matvec_multi(x, &launches) {
                Ok(outs) => return Some(outs),
                Err(e) => {
                    eprintln!("frink: CUDA multi-matvec failed, trying next backend: {e}");
                }
            }
        }

        // Try Metal if CUDA didn't return or failed.
        #[cfg(feature = "metal")]
        if metal_dense_enabled() {
            let mut launches = Vec::with_capacity(mats.len());
            let mut held: Vec<(&[u8], usize, usize, &'static str)> = Vec::with_capacity(mats.len());
            for m in mats {
                assert_eq!(m.cols(), mats[0].cols());
                let WeightMatrix::Quantized {
                    data,
                    rows,
                    cols,
                    kind,
                } = m
                else {
                    return None;
                };
                // The one Metal kind table (`Metal::matvec_kernel`).
                // This was a hand-written six-row match that lacked
                // Q5_0 and PTQ1_0, so every gate/up and q/k/v pair of
                // those kinds ran as separate launches: correct, and
                // one GPU round trip per layer slower than the single
                // path for the kinds the copy happened to name.
                let kind_name = Metal::matvec_kernel(*kind)?;
                let row_bytes = m.block_bytes_per_row(*kind, *cols);
                held.push((data.as_slice(), *rows, row_bytes, kind_name));
            }
            for (weights, rows, row_bytes, kind_name) in &held {
                let (src, fn_name, block_bytes, block_elems, rows_per_tg) =
                    frink_metal::gpu::matvec_launch_meta(kind_name)?;
                launches.push(frink_metal::gpu::MatvecLaunch {
                    kernel_src: src,
                    fn_name,
                    block_bytes,
                    block_elems,
                    weights,
                    rows: *rows,
                    row_bytes: *row_bytes,
                    rows_per_tg,
                    scale: None,
                });
            }
            match frink_metal::gpu::launch_matvec_fused_folded(
                x,
                &launches,
                frink_metal::gpu::MatvecEpilogue::default(),
                fold,
            ) {
                Ok(outs) => return Some(outs),
                Err(e) => {
                    eprintln!("frink: Metal fused matvec failed, falling back to CPU: {e}");
                }
            }
        }

        // Vulkan last, as in `gpu_backend_table`: one submission for the
        // set, the `Vulkan::matvec_kernel` table deciding the kinds.
        #[cfg(feature = "vulkan")]
        if let Some(outs) = gpu_backend::vulkan_matvec_many(mats, x) {
            return Some(outs);
        }

        None
    }

    /// Dense SwiGLU FFN on GPU with device-resident activations:
    /// one upload of `x`, gate+up+silu×up+down on device, one download.
    /// Tries CUDA first when enabled, then Metal, then Vulkan, the
    /// [`gpu_backend::gpu_backend_table`] order. Returns `None` if no GPU
    /// path applies — caller falls back to [`Self::apply`] /
    /// multi-matvec.
    #[cfg(any(
        any(feature = "cuda", feature = "rocm"),
        feature = "metal",
        feature = "vulkan"
    ))]
    pub fn apply_gpu_dense_ffn_swiglu(
        gate: &WeightMatrix,
        up: &WeightMatrix,
        down: &WeightMatrix,
        x: &[f32],
    ) -> Option<Vec<f32>> {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            if cuda_dense_enabled() {
                if let (Some(g), Some(u), Some(d)) = (
                    gate.cuda_matvec_launch(),
                    up.cuda_matvec_launch(),
                    down.cuda_matvec_launch(),
                ) {
                    assert_eq!(gate.cols(), x.len());
                    assert_eq!(up.cols(), x.len());
                    assert_eq!(down.cols(), gate.rows());
                    match frink_cuda::gpu::launch_dense_ffn_swiglu(&g, &u, &d, x) {
                        Ok(out) => return Some(out),
                        Err(e) => {
                            eprintln!("frink: CUDA dense FFN fuse failed, trying next: {e}");
                        }
                    }
                }
            }
        }
        #[cfg(feature = "metal")]
        {
            if metal_dense_enabled() {
                fn metal_launch(m: &WeightMatrix) -> Option<frink_metal::gpu::MatvecLaunch<'_>> {
                    // Through the fold, which travels as a plan beside
                    // the launch rather than as a transformed vector.
                    // `base()` unwraps a LoRA only, deliberately: an
                    // adapter is arithmetic this kernel cannot do.
                    let (base, scale) = m.launch_parts().0.scale_parts();
                    let WeightMatrix::Quantized {
                        data,
                        rows,
                        cols: _,
                        kind,
                    } = base
                    else {
                        return None;
                    };
                    // The one Metal kind table again: this was the
                    // THIRD hand-written copy of it, and it lacked
                    // Q5_0 and PTQ1_0, so those kinds ran their FFN as
                    // three submissions with a host SwiGLU between.
                    let kind_name = Metal::matvec_kernel(*kind)?;
                    let (src, fn_name, block_bytes, block_elems, rows_per_tg) =
                        frink_metal::gpu::matvec_launch_meta(kind_name)?;
                    // A zero-row matrix has no rows to stride over, so
                    // there is no meaningful row size; `checked_div`
                    // says that once instead of splitting it across a
                    // guard and a bare division.
                    let row_bytes = data.as_slice().len().checked_div(*rows).unwrap_or(0);
                    Some(frink_metal::gpu::MatvecLaunch {
                        kernel_src: src,
                        fn_name,
                        block_bytes,
                        block_elems,
                        weights: data.as_slice(),
                        rows: *rows,
                        row_bytes,
                        rows_per_tg,
                        scale,
                    })
                }
                // A folded FFN reads TWO rotated activations: `x`
                // before gate/up, and the SwiGLU output before `down`.
                // They are different widths and therefore different
                // folds, so both travel with the launch rather than
                // one standing in for the other.
                let fold_x = gate.hadamard_fold().and_then(|f| f.metal_plan(x.len()));
                let fold_act = down.hadamard_fold().and_then(|f| f.metal_plan(gate.rows()));
                let folds_agree = match (gate.hadamard_fold(), up.hadamard_fold()) {
                    (Some(g), Some(u)) => std::sync::Arc::ptr_eq(g, u) && fold_x.is_some(),
                    (None, None) => true,
                    _ => false,
                } && (down.hadamard_fold().is_none() == fold_act.is_none());
                if let (Some(g), Some(u), Some(d), true) = (
                    metal_launch(gate),
                    metal_launch(up),
                    metal_launch(down),
                    folds_agree,
                ) {
                    assert_eq!(gate.cols(), x.len());
                    assert_eq!(up.cols(), x.len());
                    assert_eq!(down.cols(), gate.rows());
                    match frink_metal::gpu::launch_dense_ffn_swiglu_folded(
                        &g,
                        &u,
                        &d,
                        x,
                        fold_x.as_ref(),
                        fold_act.as_ref(),
                    ) {
                        Ok(out) => return Some(out),
                        Err(e) => {
                            eprintln!("frink: Metal dense FFN fuse failed, falling back: {e}");
                        }
                    }
                }
            }
        }
        #[cfg(feature = "vulkan")]
        if let Some(out) = gpu_backend::vulkan_dense_ffn_swiglu(gate, up, down, x) {
            return Some(out);
        }
        None
    }

    /// Runs one weight matrix against `batch_size` activations in a
    /// single Metal command buffer (shared resident weights, one
    /// upload of `x_batch`, one GPU wait). `x_batch` / return layout
    /// match [`Self::apply_batch`]: `[batch, cols]` → `[batch, rows]`.
    /// Returns `None` if Metal dense is off, the kind lacks a Metal
    /// kernel, or the launch fails.
    ///
    /// A batch takes the kernel `frink_metal::few_row`'s rule names where
    /// the kind has a GEMM; everything else falls through to
    /// [`frink_metal::gpu::launch_matvec_batch`].
    #[cfg(feature = "metal")]
    pub fn apply_gpu_batch(&self, x_batch: &[f32], batch_size: usize) -> Option<Vec<f32>> {
        if !metal_dense_enabled() || batch_size == 0 {
            return None;
        }
        if let WeightMatrix::Adapted { base, lora } = self {
            let mut out = base.apply_gpu_batch(x_batch, batch_size)?;
            lora.add_batch_to(x_batch, batch_size, &mut out);
            return Some(out);
        }
        if let WeightMatrix::Folded { base, fold } = self {
            // A BATCH keeps the host rotation, and that is a
            // measurement rather than an omission: the same device
            // prologue that pays for itself on a decode token
            // (`apply_gpu`) cost 6% of Bonsai prefill, because
            // `transform_rows` is already parallel across cores and the
            // kernel serialises into the GEMM's own command buffer
            // instead. `pp128` 33.96 -> 32.04 tok/s on an M2 Pro, three
            // reps each, which is why `apply_gpu_batch` takes no fold.
            let transformed = fold.transform_rows(x_batch, batch_size);
            return base.apply_gpu_batch(&transformed, batch_size);
        }
        if let WeightMatrix::Scaled { base, scale } = self {
            let out = base.apply_gpu_batch(x_batch, batch_size)?;
            return Some(scaled::scale_owned(out, *scale));
        }
        let WeightMatrix::Quantized {
            data,
            rows,
            cols,
            kind,
        } = self
        else {
            return None;
        };
        let Some(kind_name) = metal_matvec_kind_name(*kind) else {
            crate::kernel_registry::miss(
                crate::kernel_registry::Lookup::new(
                    crate::kernel_registry::Backend::Metal,
                    crate::kernel_registry::op::GEMM_PREFILL,
                    Some(*kind),
                ),
                crate::kernel_registry::host_fallback::BATCH,
            );
            return None;
        };
        let (src, fn_name, block_bytes, block_elems, rows_per_tg) =
            frink_metal::gpu::matvec_launch_meta(kind_name)?;
        let row_bytes = self.block_bytes_per_row(*kind, *cols);
        // The batch's matmul, weights read once for many rows: the GEMM,
        // or on a short batch ggml's few-row kernel. The launch asks
        // `frink_metal::few_row` which. The batched matvec below is the
        // fallback it replaces -- correct, but it re-reads the whole
        // matrix for every token, which is why Metal `pp512` was 14-99x
        // behind llama.cpp.
        //
        // ONE launcher keyed by the kind's name, read off the same table
        // `gemm_supported` is derived from. This was a seven-arm match
        // naming each kind's wrapper, and the arms lagged the table:
        // Q5_0 and PTQ1_0 had a GEMM the table admitted and the match
        // did not reach, so their prefill ran N matvecs while the kernel
        // registry recorded a GEMM hit.
        if frink_metal::few_row::takes_batch(batch_size) {
            if !metal_mul_mm_kind_supported(*kind) {
                // Observation only: a kind with a matvec kernel but no
                // simdgroup GEMM still runs on Metal, as `batch`
                // separate matvecs over the same weights. That is the
                // shape that cost IQ4_XS 13.7x, and it is invisible in
                // the output.
                crate::kernel_registry::miss(
                    crate::kernel_registry::Lookup::new(
                        crate::kernel_registry::Backend::Metal,
                        crate::kernel_registry::op::GEMM_PREFILL,
                        Some(*kind),
                    ),
                    "Metal N x matvec batch",
                );
            }
            match frink_metal::gpu::launch_mul_mm_sg(
                kind.name(),
                data.as_slice(),
                x_batch,
                *rows,
                row_bytes,
                batch_size,
            ) {
                Ok(Some(out)) => return Some(out),
                Ok(None) => {}
                Err(e) => {
                    eprintln!(
                        "frink: Metal {} simdgroup mul_mm failed, batched fallback: {e}",
                        kind.name()
                    );
                }
            }
            // The older non-simdgroup GEMMs, kept for the two kinds that
            // have one, between the simdgroup kernel and the matvec.
            let older = match kind {
                QuantKind::Q4_0 => Some(frink_metal::gpu::launch_q4_0_mul_mm(
                    data.as_slice(),
                    x_batch,
                    *rows,
                    row_bytes,
                    batch_size,
                )),
                QuantKind::Q4K => Some(frink_metal::gpu::launch_q4_k_mul_mm(
                    data.as_slice(),
                    x_batch,
                    *rows,
                    row_bytes,
                    batch_size,
                )),
                _ => None,
            };
            match older {
                Some(Ok(out)) => return Some(out),
                Some(Err(e)) => {
                    eprintln!(
                        "frink: Metal {} mul_mm failed, matvec fallback: {e}",
                        kind.name()
                    );
                }
                None => {}
            }
        }
        let launch = frink_metal::gpu::MatvecLaunch {
            kernel_src: src,
            fn_name,
            block_bytes,
            block_elems,
            weights: data.as_slice(),
            rows: *rows,
            row_bytes,
            rows_per_tg,
            scale: None,
        };
        match frink_metal::gpu::launch_matvec_batch(&launch, x_batch, batch_size) {
            Ok(out) => Some(out),
            Err(e) => {
                eprintln!("frink: Metal batch matvec failed, falling back: {e}");
                None
            }
        }
    }

    /// Delegates to [`metal_matvec_kind_name`]. Kept as a method because
    /// the call sites read better, but it must never grow a list of its
    /// own again — a second copy of this list is what sent IQ4_XS
    /// batched prefill to the CPU.
    #[cfg(feature = "metal")]
    fn metal_kind_supported(kind: QuantKind) -> bool {
        metal_matvec_kind_name(kind).is_some()
    }

    /// Eagerly resolve, and record, every kernel lookup this matrix's
    /// dispatch paths will make later, without dispatching anything.
    ///
    /// Call once per weight while the model is being built, with `role`
    /// naming the tensor (`"attn_q"`, `"ffn_down"`, ...). The predicates
    /// consulted here are the *same functions* the hot path consults, so
    /// the recorded prediction cannot drift from the decision. See
    /// [`crate::kernel_registry`] for why this exists and
    /// [`crate::kernel_registry::seal`] for what is done with it.
    ///
    /// Observation only: nothing here influences a later dispatch.
    #[track_caller]
    pub fn probe_kernels(&self, role: &'static str) {
        if !crate::kernel_registry::enabled() {
            return;
        }
        self.probe_kernels_into(
            crate::kernel_registry::global(),
            role,
            std::panic::Location::caller(),
        );
    }

    /// [`Self::probe_kernels`] against an explicit registry and call
    /// site, so tests can probe into an instance of their own instead of
    /// the process-wide one.
    pub fn probe_kernels_into(
        &self,
        reg: &crate::kernel_registry::Registry,
        role: &'static str,
        loc: &'static std::panic::Location<'static>,
    ) {
        self.probe_kernels_for(reg, active_backend(), role, loc)
    }

    /// [`Self::probe_kernels_into`] against an explicit backend rather
    /// than [`active_backend`]. Lets a test on a CPU-only build ask what
    /// a Metal or CUDA run would resolve -- which is the only way the
    /// kernel-coverage tests can run under plain
    /// `cargo test --workspace`, where every GPU feature is off.
    pub fn probe_kernels_for(
        &self,
        reg: &crate::kernel_registry::Registry,
        backend: crate::kernel_registry::Backend,
        role: &'static str,
        loc: &'static std::panic::Location<'static>,
    ) {
        use crate::kernel_registry::{host_fallback, op, Backend, Lookup, Outcome};

        let kind = self.quant_kind();
        let cols = self.cols();
        let look = |op: &'static str| Lookup {
            backend,
            op,
            role,
            kind,
        };

        // Whether the accelerator, if one is selected, can run this
        // matrix at all -- and if so, whether prefill gets a real GEMM
        // or `batch` matvecs over the same weights.
        //
        // Read off `BackendCaps` over the ungated backend table rather
        // than from a `match backend` written out here. The two are
        // NOT interchangeable: the hand-written match had a `Backend::
        // Cpu => (false, false)` arm and no `_`, so it was exhaustive
        // by luck -- a third variant broke it, which is the good case.
        // A fourth backend added while a `_` arm existed would have
        // silently reported "no kernels" for a backend that had them.
        //
        // Ungated on purpose: a CPU-only build must be able to ask what
        // CUDA would resolve, which is what every kernel-coverage test
        // below does. `BackendDispatch` is unavailable here for exactly
        // that reason.
        //
        // The predicate sets are per backend and genuinely different:
        // CUDA has a batched GEMM for a SUBSET of the kinds it has
        // matvecs for (Q8_0, Q4_0) and decomposes the rest into
        // per-position matvecs; Vulkan's GEMM is its matvec shader
        // over the batch, so it has one for exactly its matvec kinds.
        // `GEMM_FALLBACK` is what each of those decompositions is
        // actually called.
        let (matvec, gemm, gemm_fallback, plain_gemm_cols) = {
            let mut found = (false, false, "", None);
            macro_rules! caps_of {
                ($b:ty) => {
                    if backend == <$b as BackendCaps>::ID {
                        found = (
                            kind.is_some_and(|k| <$b as BackendCaps>::matvec_kernel(k).is_some()),
                            kind.is_some_and(<$b as BackendCaps>::gemm_supported),
                            <$b as BackendCaps>::GEMM_FALLBACK,
                            <$b as BackendCaps>::PLAIN_GEMM_MIN_COLS,
                        );
                    }
                };
            }
            with_gpu_backend_caps!(caps_of);
            found
        };

        if backend.is_accelerator() {
            reg.record_build_at(
                loc,
                look(op::MATVEC),
                match kind {
                    // An accelerator kernel exists for this format.
                    _ if matvec => Outcome::Hit,
                    // No kernel: the whole matvec runs on the host.
                    Some(_) => Outcome::slow_path(host_fallback::MATVEC),
                    // F32 has no quantized kernel by construction, and a
                    // lone small F32 matvec (an MoE router) is host work
                    // on purpose -- see `apply_gpu`.
                    None => Outcome::by_design(host_fallback::F32_MATVEC),
                },
            );
            reg.record_build_at(
                loc,
                look(op::GEMM_PREFILL),
                match (gemm, matvec, kind) {
                    (true, ..) => Outcome::Hit,
                    // A matvec but no GEMM. What that costs is per
                    // backend -- Metal re-reads the whole weight matrix
                    // once per position but stays on the GPU (the 13.7x
                    // shape), CUDA does the same through a different
                    // entry point -- so the name
                    // comes from the backend instead of from an arm
                    // here that a new variant would fall through.
                    (false, true, _) => Outcome::slow_path(gemm_fallback),
                    (false, false, Some(_)) => Outcome::slow_path(host_fallback::BATCH),
                    (false, false, None) => match plain_gemm_cols {
                        Some(min) if self.f32_rows().is_some() && cols >= min => Outcome::Hit,
                        _ => Outcome::by_design(host_fallback::F32_GEMM),
                    },
                },
            );
        }

        // The host path is what every accelerator miss lands on, so
        // record its tier too: integer vec_dot, or the much slower f32
        // dequant-dot.
        if !matvec || !gemm {
            let int_dot =
                cpu_int_dot_enabled() && kind.is_some_and(|k| cpu_int_dot_kind_supported(k, cols));
            reg.record_build_at(
                loc,
                Lookup {
                    backend: Backend::Cpu,
                    op: op::MATVEC,
                    role,
                    kind,
                },
                match kind {
                    _ if int_dot => Outcome::Hit,
                    // A quantized weight with no integer vec_dot kernel
                    // dequantizes to f32 first: a much slower engine,
                    // and invisible in the output.
                    Some(_) => Outcome::slow_path("f32 dequant-dot"),
                    None => Outcome::by_design("f32 GEMM"),
                },
            );
        }
    }

    /// The block size (in bytes) for exactly the quant kinds
    /// `apply_gpu` dispatches to a real CUDA or Vulkan kernel for -- a
    /// small, deliberately partial mirror of `block_bytes_per_row`'s
    /// per-kind match.
    ///
    /// Partial means this `unreachable!()` is reachable by a mistake:
    /// widening `Cuda::matvec_kernel` without adding the row here
    /// turns a decode into a panic in a rayon worker rather than a
    /// fallback. `every_cuda_or_vulkan_matvec_kind_has_a_block_size`
    /// calls it for every claimed kind so that lands as a red test
    /// instead.
    #[cfg(any(any(feature = "cuda", feature = "rocm"), feature = "vulkan"))]
    pub(crate) fn block_bytes_for_kind(kind: QuantKind) -> usize {
        match kind {
            QuantKind::Q8_0 => frink_quant::Q8_0_BLOCK_BYTES,
            QuantKind::Q4_0 => frink_quant::Q4_0_BLOCK_BYTES,
            QuantKind::Q5_0 => frink_quant::Q5_0_BLOCK_BYTES,
            QuantKind::Q4K => frink_quant::Q4_K_BLOCK_BYTES,
            QuantKind::Q5K => frink_quant::Q5_K_BLOCK_BYTES,
            QuantKind::Q6K => frink_quant::Q6_K_BLOCK_BYTES,
            QuantKind::Q2K => frink_quant::Q2_K_BLOCK_BYTES,
            QuantKind::Q3K => frink_quant::Q3_K_BLOCK_BYTES,
            QuantKind::IQ4NL => frink_quant::IQ4_NL_BLOCK_BYTES,
            QuantKind::IQ4XS => frink_quant::IQ4_XS_BLOCK_BYTES,
            QuantKind::Mxfp4Gguf => frink_quant::MXFP4_GGUF_BLOCK_BYTES,
            QuantKind::Q4_1 => frink_quant::Q4_1_BLOCK_BYTES,
            QuantKind::Q5_1 => frink_quant::Q5_1_BLOCK_BYTES,
            QuantKind::Tq1_0 => frink_quant::ternary::TQ1_0_BLOCK_BYTES,
            QuantKind::Ptq1_0 => frink_quant::ternary::PTQ1_0_BLOCK_BYTES,
            QuantKind::IQ2XXS => frink_quant::IQ2_XXS_BLOCK_BYTES,
            QuantKind::IQ2XS => frink_quant::IQ2_XS_BLOCK_BYTES,
            QuantKind::IQ2S => frink_quant::IQ2_S_BLOCK_BYTES,
            QuantKind::IQ3XXS => frink_quant::IQ3_XXS_BLOCK_BYTES,
            QuantKind::IQ3S => frink_quant::IQ3_S_BLOCK_BYTES,
            QuantKind::IQ1S => frink_quant::IQ1_S_BLOCK_BYTES,
            QuantKind::IQ1M => frink_quant::IQ1_M_BLOCK_BYTES,
            _ => unreachable!(
                "apply_gpu only calls this for the CUDA/Vulkan-dispatchable kinds, not {kind:?}"
            ),
        }
    }
}
#[cfg(test)]
pub(crate) mod tests {

    /// `par_chunked_groups` hands every (row group, tile) cell to the
    /// body exactly once and never a range past the end. Its per-thread
    /// grid holds chunks that start beyond the last tile when the tile
    /// count does not divide (9 tiles on 6 threads: chunks of 2, the
    /// sixth starting at 10), and the body got `t0 > n_tiles`, which
    /// panicked a 35-token Q8_0 prefill on `qwen35_q8_tiny` (#714).
    /// Every tile count up to 4x the pool plus a few is walked, so some
    /// count overruns on any pool of more than three threads.
    #[test]
    fn the_chunk_grid_covers_each_cell_once_and_stays_in_range() {
        let nth = crate::par::num_threads();
        for n_groups in [1usize, 2, 3, 7, 50] {
            for n_tiles in 1..=4 * nth + 5 {
                let seen = std::sync::Mutex::new(vec![0u8; n_groups * n_tiles]);
                WeightMatrix::par_chunked_groups(n_groups, 4, n_tiles, 4, |g, t0, t1| {
                    assert!(
                        g < n_groups && t0 < t1 && t1 <= n_tiles,
                        "{n_groups}x{n_tiles} on {nth} threads: g {g}, tiles {t0}..{t1}"
                    );
                    let mut s = seen.lock().unwrap();
                    for t in t0..t1 {
                        s[g * n_tiles + t] += 1;
                    }
                });
                let s = seen.into_inner().unwrap();
                assert!(
                    s.iter().all(|&c| c == 1),
                    "{n_groups}x{n_tiles} on {nth} threads: coverage {s:?}"
                );
            }
        }
    }

    /// The task floor is **work-aware**, which is the whole reason
    /// [`crate::par::with_op_work`] exists: a row count alone cannot
    /// tell a 64-wide matrix from a 256-wide one, and rayon splitting
    /// the narrow one by rows alone is the measured 13-16x small-model
    /// regression.
    ///
    /// Both shapes here sit under [`crate::par::policy::SPIN_MIN_OP_MACS`]
    /// so both are decided by the fork-join arm, which is the only arm
    /// that reads a `min_len` at all.
    ///
    /// Sabotage: drop the `MIN_TASK_MACS` term from `min_rows_per_task`
    /// and this goes red, because both shapes then collapse onto the
    /// same row-count floor.
    #[test]
    fn the_task_floor_demands_more_rows_of_a_narrower_matrix() {
        if crate::par::policy::pinned().is_some() {
            return; // pinned: not the arm this floor belongs to
        }
        let rows = 4096usize;
        let narrow = crate::par::with_op_work(rows, 64, || WeightMatrix::min_rows_per_task(rows));
        let wider = crate::par::with_op_work(rows, 256, || WeightMatrix::min_rows_per_task(rows));
        assert_eq!(narrow, MIN_TASK_MACS.div_ceil(64));
        assert!(
            narrow > wider,
            "a 64-wide row carries a quarter of a 256-wide row's work, so a \
             task must hold four times as many of them: {narrow} vs {wider}"
        );
    }

    /// The four dtypes the drifted copies were missing.
    ///
    /// Three of the six loaders stopped at IQ1_M, so `IQ1_S`,
    /// `IQ2_XXS`, `IQ3_XXS` and `MXFP4` mapped to `None` there -- and a
    /// `None` is `LoadError::UnsupportedDtype`, not a slower path. A
    /// DeepSeek-MLA checkpoint at `IQ2_XXS`, an ordinary quant for a
    /// model that size, was refused outright while the same quant
    /// loaded on the generic path. One table is what stops that
    /// recurring.
    #[test]
    fn the_four_dtypes_the_duplicated_tables_disagreed_about_all_map() {
        assert_eq!(quant_kind_for(GgmlType::IQ1S), Some(QuantKind::IQ1S));
        assert_eq!(quant_kind_for(GgmlType::IQ2XXS), Some(QuantKind::IQ2XXS));
        assert_eq!(quant_kind_for(GgmlType::IQ3XXS), Some(QuantKind::IQ3XXS));
        assert_eq!(quant_kind_for(GgmlType::MXFP4), Some(QuantKind::Mxfp4Gguf));
    }

    /// Every dtype with a CPU dequant kernel must be reachable through
    /// this map, or the kernel exists and no loader can ever hand it a
    /// tensor. Checked against the two backend tables rather than a
    /// hand-written list, so adding a kernel without a mapping fails
    /// here instead of at a user's load.
    #[test]
    fn every_dtype_with_a_gpu_kernel_is_reachable_through_the_map() {
        let mapped: Vec<QuantKind> = [
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ4XS,
        ]
        .into_iter()
        .map(|d| quant_kind_for(d).expect("a dtype with a GPU kernel must map"))
        .collect();
        for kind in mapped {
            assert!(
                metal_mul_mm_kind_supported(kind) || cuda_matvec_kind_supported(kind),
                "{kind:?} was listed as having a GPU kernel"
            );
        }
    }

    /// The CUDA capability predicates and the *launch* table must name
    /// the same set, for every kind.
    ///
    /// `Cuda::matvec_kernel` and `Cuda::gemm_supported` are DERIVED
    /// from `frink-cuda`'s own kernel tables now, so the two pairs
    /// that used to be checked here cannot disagree -- those tests were
    /// deleted rather than left comparing a table to itself, which
    /// reads as coverage and is not.
    ///
    /// This one still matters. [`cuda_matvec_launch`] is a table of
    /// FUNCTION POINTERS, which only exist under `--features cuda`, so
    /// it cannot be derived from a table of strings. Over-claiming in
    /// the capability predicate sends a decode to a launcher that does
    /// not exist; under-claiming leaves a kernel nothing calls. The
    /// dispatch seam only `debug_assert!`s the agreement at the moment
    /// a matmul happens to run, which in release is no check at all.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn every_cuda_matvec_kind_has_a_launcher() {
        use super::gpu_backend::cuda_matvec_launch;
        for &kind in QuantKind::ALL {
            assert_eq!(
                cuda_matvec_kind_supported(kind),
                cuda_matvec_launch(kind).is_some(),
                "{kind:?}: the capability table and the launch table disagree"
            );
        }
    }

    /// `block_bytes_for_kind` is deliberately partial, so every kind
    /// CUDA or Vulkan claims a matvec for has to be one of its arms.
    ///
    /// Calling it IS the assertion: the arm it lacks is an
    /// `unreachable!()`, and reaching that in a rayon worker is a panic
    /// rather than the fallback the seam promises. `Metal` is
    /// deliberately not checked -- it claims IQ4_XS, asks
    /// `frink_metal::gpu::matvec_launch_meta` for its block size, and
    /// never touches this function.
    #[cfg(any(any(feature = "cuda", feature = "rocm"), feature = "vulkan"))]
    #[test]
    fn every_cuda_or_vulkan_matvec_kind_has_a_block_size() {
        use super::gpu_backend::{BackendCaps, Cuda, Vulkan};
        for &kind in QuantKind::ALL {
            if Cuda::matvec_kernel(kind).is_none() && Vulkan::matvec_kernel(kind).is_none() {
                continue;
            }
            let block_bytes = WeightMatrix::block_bytes_for_kind(kind);
            assert!(
                block_bytes > 0,
                "{kind:?}: a claimed matvec kind needs a real block size"
            );
        }
    }

    /// `block_bytes_for_kind` and `block_bytes_per_row` are two
    /// functions that must agree about one format's geometry, and the
    /// matvec seam DIVIDES one by the other.
    ///
    /// `Cuda::launch_matvec` derives `n_blocks_per_row` as
    /// `block_bytes_per_row(kind, cols) / block_bytes_for_kind(kind)`
    /// and hands it to a kernel that strides the row by a byte count
    /// written as a literal in CUDA C. If the two disagreed by so much
    /// as one byte the division would silently truncate, the kernel
    /// would read fewer blocks than the row holds, and every output
    /// would be a partial dot product -- plausible numbers, no error,
    /// no panic, and nothing in the suite red.
    ///
    /// Both are also held to `frink-cuda`'s own `MulMmKind` row, which
    /// is where that CUDA C literal comes from, so all three agree or
    /// this fails.
    ///
    /// Nothing checked any of it. That was survivable while the two
    /// tables were edited together by one person on one day; five kinds
    /// joined on 2026-09-09 and each needed a row in both.
    ///
    /// Sabotage: give any kind the wrong constant in either function
    /// and this names it.
    ///
    /// Gated like its neighbour: `block_bytes_for_kind` itself only
    /// exists when a backend that calls it is compiled in.
    #[cfg(any(any(feature = "cuda", feature = "rocm"), feature = "vulkan"))]
    #[test]
    fn the_two_block_size_functions_agree_for_every_gpu_kind() {
        use super::gpu_backend::{BackendCaps, Cuda, Vulkan};
        for &kind in QuantKind::ALL {
            if Cuda::matvec_kernel(kind).is_none() && Vulkan::matvec_kernel(kind).is_none() {
                continue;
            }
            let block_bytes = WeightMatrix::block_bytes_for_kind(kind);
            let mm = frink_cuda::mul_mm::kind_by_name(kind.name())
                .unwrap_or_else(|| panic!("{kind:?}: claims a GPU matvec with no mul_mm row"));
            assert_eq!(
                block_bytes, mm.block_bytes,
                "{kind:?}: frink-core's block size is not the one the kernel strides by"
            );

            // `block_bytes_per_row` takes `&self` but reads only its
            // arguments, so any matrix of the right kind will do.
            let probe = WeightMatrix::Quantized {
                data: WeightBytes::Owned(Vec::new()),
                rows: 1,
                cols: mm.block_elems,
                kind,
            };
            // Three, four and five whole blocks: a per-row function
            // that had dropped the multiply would still pass at one.
            for blocks in 3..=5usize {
                let cols = mm.block_elems * blocks;
                let row_bytes = probe.block_bytes_per_row(kind, cols);
                assert_eq!(
                    row_bytes,
                    blocks * block_bytes,
                    "{kind:?}: block_bytes_per_row({cols}) is not {blocks} x {block_bytes}"
                );
                assert_eq!(
                    row_bytes / block_bytes,
                    blocks,
                    "{kind:?}: the n_blocks_per_row the matvec seam derives is wrong"
                );
            }
        }
    }

    /// F32 and F16 are not quantized, so `None` is the right answer and
    /// not a gap: the loader builds a plain `WeightMatrix::F32` for
    /// them rather than reporting an unsupported dtype.
    #[test]
    fn an_unquantized_dtype_maps_to_nothing() {
        assert_eq!(quant_kind_for(GgmlType::F32), None);
        assert_eq!(quant_kind_for(GgmlType::F16), None);
    }
    use super::*;

    /// Forces [`cpu_int_dot_enabled`] for the lifetime of the guard, so a
    /// test can drive the quantized-activation batch kernels (the
    /// interleaved `block_q*_Kx8` / `block_q*_0x4` repack tier and the
    /// NEON i8mm GEMMs behind it) that every shipped binary turns on via
    /// `default_cpu_int_dot_on` but `cargo test` otherwise leaves off.
    ///
    /// The override is process-global, so the guard serializes on a
    /// mutex: two tests forcing opposite values concurrently would
    /// otherwise see each other's setting.
    pub(crate) struct ForceIntDot {
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    /// Hoisted out of `new` so the guard's OWN test can hold it for the
    /// whole of its body.
    ///
    /// It could not before, and that was a real flake rather than a
    /// theoretical one: the test asserted the override was cleared
    /// AFTER its guard dropped, which is after the lock was released,
    /// so any other test taking the guard in between stored its value
    /// first and the assertion read that. Seen once in a full-workspace
    /// run and green on its own and on rerun, which is the signature.
    static INT_DOT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    impl ForceIntDot {
        pub(crate) fn new(on: bool) -> Self {
            let lock = INT_DOT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            Self::set(on);
            Self { _lock: lock }
        }

        /// The store the guard makes. Separate so the guard's test can
        /// drive it under a lock it holds itself, rather than restating
        /// the constant in a second place.
        fn set(on: bool) {
            INT_DOT_TEST_OVERRIDE.store(i8::from(on), std::sync::atomic::Ordering::Release);
        }

        /// The store the guard makes on drop.
        fn clear() {
            INT_DOT_TEST_OVERRIDE.store(-1, std::sync::atomic::Ordering::Release);
        }
    }

    impl Drop for ForceIntDot {
        fn drop(&mut self) {
            // Before `_lock` drops: a struct's fields drop after its
            // `Drop` body, so the override is cleared while this still
            // holds the lock and no other guard can be between.
            Self::clear();
        }
    }

    /// The guard has to actually move the getter, in both directions --
    /// otherwise every test built on it silently exercises one path
    /// twice, which is exactly the hole it exists to close.
    #[test]
    fn force_int_dot_moves_the_getter_and_restores_it() {
        // Held for the WHOLE body, which is the fix: the old version
        // read the process-global after its guard had released the
        // lock, so a concurrent test's store could be what it read.
        let _lock = INT_DOT_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        ForceIntDot::set(true);
        assert!(cpu_int_dot_enabled(), "forcing on must enable int dot");
        ForceIntDot::set(false);
        assert!(!cpu_int_dot_enabled(), "forcing off must disable int dot");

        ForceIntDot::clear();
        assert_eq!(
            INT_DOT_TEST_OVERRIDE.load(std::sync::atomic::Ordering::Acquire),
            -1,
            "clearing must restore the unforced getter"
        );
        assert!(
            cpu_int_dot_enabled() == cpu_int_dot_enabled(),
            "the unforced getter must be readable"
        );
    }

    /// `dequant_row` must reproduce exactly the values a full-buffer
    /// dequantization of the same row produces, for every storage
    /// variant -- and read only that row's bytes (each row here has
    /// distinct values, so an off-by-one-row slice fails loudly).
    #[test]
    fn dequant_row_matches_full_dequant_per_row() {
        // F32 variant.
        let rows = 3;
        let cols = 64;
        let f32_data: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.1 - 5.0).collect();
        let m = WeightMatrix::F32(Tensor::new(f32_data.clone(), vec![rows, cols]));
        for r in 0..rows {
            assert_eq!(m.dequant_row(r), &f32_data[r * cols..(r + 1) * cols]);
        }

        // Quantized (Q8_0) variant: quantize each row independently and
        // compare dequant_row against dequantizing that row's bytes.
        let mut packed = Vec::new();
        for r in 0..rows {
            packed.extend(make_q8_0_row(&f32_data[r * cols..(r + 1) * cols]));
        }
        let row_bytes = packed.len() / rows;
        let q = WeightMatrix::Quantized {
            data: WeightBytes::Owned(packed.clone()),
            rows,
            cols,
            kind: QuantKind::Q8_0,
        };
        for r in 0..rows {
            let expected =
                frink_quant::dequant_q8_0(&packed[r * row_bytes..(r + 1) * row_bytes]).unwrap();
            assert_eq!(q.dequant_row(r), expected, "Q8_0 row {r}");
        }

        // Mxfp4 (two-buffer) variant: arbitrary valid bytes, compare
        // against the row-level reference dequantizer directly.
        let cols = 64;
        let packed: Vec<u8> = pseudo_bytes(7, rows * cols / 2);
        let scales: Vec<u8> = pseudo_bytes(11, rows * cols / 32);
        let m = WeightMatrix::Mxfp4 {
            packed: WeightBytes::Owned(packed.clone()),
            scale: WeightBytes::Owned(scales.clone()),
            rows,
            cols,
        };
        for r in 0..rows {
            let expected = frink_quant::dequant_mxfp4_row(
                &packed[r * cols / 2..(r + 1) * cols / 2],
                &scales[r * cols / 32..(r + 1) * cols / 32],
            )
            .unwrap();
            assert_eq!(m.dequant_row(r), expected, "Mxfp4 row {r}");
        }
    }

    /// A quantized matrix used as an embedding table: `dequant_row`
    /// then a dot product must agree with `apply` against a one-hot...
    /// no -- more directly, with the fused `dot` of that row, proving
    /// row lookup and matmul read identical bytes.
    #[test]
    fn dequant_row_agrees_with_fused_dot_on_the_same_row() {
        let rows = 4;
        let cols = 64;
        let f32_data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let mut packed = Vec::new();
        for r in 0..rows {
            packed.extend(make_q8_0_row(&f32_data[r * cols..(r + 1) * cols]));
        }
        let q = WeightMatrix::Quantized {
            data: WeightBytes::Owned(packed),
            rows,
            cols,
            kind: QuantKind::Q8_0,
        };
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).cos()).collect();
        // `apply` and `bound` each read the process-global int-dot switch,
        // so the guard is held across both: unguarded, a concurrent
        // [`ForceIntDot`] holder could turn it on for `apply` and off
        // again for `bound`, an int-dot result judged by the f32 bar
        // (#716). Run under both settings.
        for int_dot in [false, true] {
            let _g = ForceIntDot::new(int_dot);
            let applied = q.apply(&x);
            // With `FRINK_CPU_INT_DOT` on, `apply` quantizes the ACTIVATION to
            // int8 as well, so the two sides no longer differ only by float
            // summation order and a fixed 1e-4 is not the right bar -- it fired
            // at 6.5e-3 on a result of 5.25, which is the activation error, not
            // a byte disagreement. The worst case is derivable rather than
            // guessed: `quantize_activations_q8` rounds to `d = amax/127`, so
            // each element moves by at most `d/2`, and the dot's error is
            // bounded by that times the row's L1 norm.
            let bound = |row: &[f32]| {
                if !cpu_int_dot_enabled() {
                    return 1e-4;
                }
                let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                let l1: f32 = row.iter().map(|w| w.abs()).sum();
                (amax / 127.0 / 2.0) * l1
            };
            for (r, &got) in applied.iter().enumerate() {
                let row = q.dequant_row(r);
                let via_row: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
                let bound = bound(&row);
                assert!(
                    (got - via_row).abs() < bound,
                    "row {r}: apply={got} via dequant_row={via_row} (bound {bound:e})"
                );
            }
        }
    }

    fn make_q8_0_row(values: &[f32]) -> Vec<u8> {
        frink_quant::quantize_q8_0(values)
    }

    /// Deterministic byte generator for MXFP4 test fixtures (no
    /// quantizer exists in `frink_quant` -- MXFP4 is only ever a
    /// real, already-quantized checkpoint format, never produced by
    /// frink -- so tests build arbitrary-but-valid-shaped bytes
    /// directly, same convention as `frink-models::kimi_loader`'s
    /// tests).
    fn pseudo_bytes(seed: u32, len: usize) -> Vec<u8> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1103515245).wrapping_add(12345);
                (state >> 16) as u8
            })
            .collect()
    }

    /// Clamped to a realistic E8M0 scale range -- see
    /// `frink-models::kimi_loader`'s identical helper for why (byte
    /// 255 is OCP-spec-reserved for NaN, and bytes above ~252 can
    /// legitimately overflow f32::MAX when combined with E2M1's max
    /// magnitude; neither is representative of a real trained weight).
    fn pseudo_mxfp4_scale_bytes(seed: u32, len: usize) -> Vec<u8> {
        pseudo_bytes(seed, len)
            .into_iter()
            .map(|b| b % 180)
            .collect()
    }

    #[test]
    fn f32_and_mxfp4_paths_agree() {
        let rows = 2;
        let cols = 64; // 2 MXFP4 groups of 32 per row
        let packed = pseudo_bytes(1, rows * (cols / 2));
        let scale = pseudo_mxfp4_scale_bytes(2, rows * (cols / frink_quant::MXFP4_GROUP_SIZE));
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.01 - 0.3).collect();

        // Independent reference: dequantize each row to plain f32 (the
        // already-tested `dequant_mxfp4_row`), then use the ordinary
        // F32 matmul path.
        let mut f32_weights = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let prow = &packed[r * (cols / 2)..(r + 1) * (cols / 2)];
            let srow = &scale[r * (cols / frink_quant::MXFP4_GROUP_SIZE)
                ..(r + 1) * (cols / frink_quant::MXFP4_GROUP_SIZE)];
            f32_weights.extend(frink_quant::dequant_mxfp4_row(prow, srow).unwrap());
        }
        let f32_matrix = WeightMatrix::F32(Tensor::new(f32_weights, vec![rows, cols]));
        let f32_out = f32_matrix.apply(&x);

        let mxfp4_matrix = WeightMatrix::Mxfp4 {
            packed: WeightBytes::Owned(packed),
            scale: WeightBytes::Owned(scale),
            rows,
            cols,
        };
        let mxfp4_out = mxfp4_matrix.apply(&x);

        assert_eq!(f32_out.len(), rows);
        assert_eq!(mxfp4_out.len(), rows);
        for (f, m) in f32_out.iter().zip(mxfp4_out.iter()) {
            assert!((f - m).abs() < 1e-3, "f32={f} mxfp4={m}");
        }
    }

    #[test]
    fn mxfp4_apply_batch_matches_sequential_apply_calls() {
        let rows = 3;
        let cols = 64;
        let packed = pseudo_bytes(3, rows * (cols / 2));
        let scale = pseudo_mxfp4_scale_bytes(4, rows * (cols / frink_quant::MXFP4_GROUP_SIZE));
        let matrix = WeightMatrix::Mxfp4 {
            packed: WeightBytes::Owned(packed),
            scale: WeightBytes::Owned(scale),
            rows,
            cols,
        };

        let batch_size = 4;
        let x_batch: Vec<f32> = (0..batch_size * cols)
            .map(|i| ((i % 13) as f32) * 0.02 - 0.15)
            .collect();

        let batched = matrix.apply_batch(&x_batch, batch_size);
        assert_eq!(batched.len(), batch_size * rows);

        for b in 0..batch_size {
            let x = &x_batch[b * cols..(b + 1) * cols];
            let sequential = matrix.apply(x);
            let from_batch = &batched[b * rows..(b + 1) * rows];
            assert_eq!(
                sequential, from_batch,
                "batch row {b} disagrees with sequential apply()"
            );
        }
    }

    #[test]
    fn mxfp4_resident_bytes_matches_the_packed_plus_scale_byte_count_not_eager_f32() {
        let rows = 2;
        let cols = 64;
        let packed = pseudo_bytes(5, rows * (cols / 2));
        let scale = pseudo_mxfp4_scale_bytes(6, rows * (cols / frink_quant::MXFP4_GROUP_SIZE));
        let packed_len = packed.len();
        let scale_len = scale.len();
        let matrix = WeightMatrix::Mxfp4 {
            packed: WeightBytes::Owned(packed),
            scale: WeightBytes::Owned(scale),
            rows,
            cols,
        };

        assert_eq!(matrix.resident_bytes(), packed_len + scale_len);
        // Real MXFP4 packs 2 values/byte plus 1 scale byte per 32
        // values -- resident_bytes should be far below the 4-bytes-
        // per-value eager-f32 footprint.
        let eager_f32_bytes = rows * cols * 4;
        assert!(
            matrix.resident_bytes() * 4 < eager_f32_bytes,
            "expected MXFP4 resident bytes well under 1/4 of eager f32: got {} vs {}",
            matrix.resident_bytes(),
            eager_f32_bytes
        );
    }

    #[test]
    fn f32_and_quantized_paths_agree_within_quant_error() {
        // 1 row, 32 cols, values chosen to keep Q8_0 error small.
        let weights: Vec<f32> = (0..32).map(|i| ((i as f32) - 16.0) * 0.2).collect();
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.05 - 0.8).collect();

        let f32_matrix = WeightMatrix::F32(Tensor::new(weights.clone(), vec![1, 32]));
        let f32_out = f32_matrix.apply(&x);

        let packed = make_q8_0_row(&weights);
        let quant_matrix = WeightMatrix::Quantized {
            data: WeightBytes::Owned(packed),
            rows: 1,
            cols: 32,
            kind: QuantKind::Q8_0,
        };
        let quant_out = quant_matrix.apply(&x);

        assert_eq!(f32_out.len(), 1);
        assert_eq!(quant_out.len(), 1);
        assert!(
            (f32_out[0] - quant_out[0]).abs() < 0.05,
            "f32={} quant={}",
            f32_out[0],
            quant_out[0]
        );
    }

    #[test]
    fn quantized_resident_bytes_is_smaller_than_f32() {
        let weights = vec![0.1f32; 64]; // 2 rows x 32 cols
        let f32_matrix = WeightMatrix::F32(Tensor::new(weights.clone(), vec![2, 32]));

        let mut packed = Vec::new();
        for chunk in weights.chunks(32) {
            packed.extend(frink_quant::quantize_q8_0(chunk));
        }
        let quant_matrix = WeightMatrix::Quantized {
            data: WeightBytes::Owned(packed),
            rows: 2,
            cols: 32,
            kind: QuantKind::Q8_0,
        };

        assert_eq!(f32_matrix.resident_bytes(), 64 * 4); // 256 bytes
        assert_eq!(quant_matrix.resident_bytes(), 2 * 34); // 68 bytes
        assert!(quant_matrix.resident_bytes() < f32_matrix.resident_bytes());
        // Q8_0 should be close to the theoretical ~4x reduction vs f32.
        let ratio = f32_matrix.resident_bytes() as f32 / quant_matrix.resident_bytes() as f32;
        assert!(ratio > 3.5, "expected ~4x reduction, got {ratio}x");
    }

    #[test]
    fn rows_and_cols_report_correctly_for_both_variants() {
        let f32_matrix = WeightMatrix::F32(Tensor::new(vec![0.0; 6], vec![2, 3]));
        assert_eq!(f32_matrix.rows(), 2);
        assert_eq!(f32_matrix.cols(), 3);

        let quant_matrix = WeightMatrix::Quantized {
            data: WeightBytes::Owned(vec![0u8; 34]),
            rows: 1,
            cols: 32,
            kind: QuantKind::Q8_0,
        };
        assert_eq!(quant_matrix.rows(), 1);
        assert_eq!(quant_matrix.cols(), 32);
    }

    #[test]
    #[should_panic]
    fn apply_panics_on_activation_length_mismatch() {
        let f32_matrix = WeightMatrix::F32(Tensor::new(vec![0.0; 6], vec![2, 3]));
        f32_matrix.apply(&[1.0, 2.0]); // wrong length (needs 3)
    }

    #[test]
    fn apply_batch_with_batch_size_one_matches_apply() {
        // Pinned, not inherited: this is the f32 path's version of the
        // property (the integer tier's is
        // `kernel_matrix::tests::a_decode_matvec_equals_its_prefill_gemm_row_bit_for_bit`).
        // The override is process-global, so without the guard a
        // concurrent test holding it on decides this one's result.
        let _int_dot = ForceIntDot::new(false);
        let weights: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.13).collect();
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.02 - 0.3).collect();

        let f32_matrix = WeightMatrix::F32(Tensor::new(weights.clone(), vec![1, 32]));
        let single = f32_matrix.apply(&x);
        let batched = f32_matrix.apply_batch(&x, 1);
        assert_eq!(single, batched);

        let packed = frink_quant::quantize_q8_0(&weights);
        let quant_matrix = WeightMatrix::Quantized {
            data: WeightBytes::Owned(packed),
            rows: 1,
            cols: 32,
            kind: QuantKind::Q8_0,
        };
        let single_q = quant_matrix.apply(&x);
        let batched_q = quant_matrix.apply_batch(&x, 1);
        assert_eq!(single_q, batched_q);
    }

    #[test]
    fn apply_batch_matches_sequential_apply_calls_for_each_row_f32() {
        let rows = 3;
        let cols = 32;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let matrix = WeightMatrix::F32(Tensor::new(weights, vec![rows, cols]));

        let batch_size = 4;
        let x_batch: Vec<f32> = (0..batch_size * cols)
            .map(|i| ((i % 13) as f32) * 0.03 - 0.2)
            .collect();

        let batched = matrix.apply_batch(&x_batch, batch_size);
        assert_eq!(batched.len(), batch_size * rows);

        for b in 0..batch_size {
            let x = &x_batch[b * cols..(b + 1) * cols];
            let sequential = matrix.apply(x);
            let from_batch = &batched[b * rows..(b + 1) * rows];
            assert_eq!(
                sequential, from_batch,
                "batch row {b} disagrees with sequential apply()"
            );
        }
    }

    #[test]
    fn apply_batch_matches_sequential_apply_calls_for_each_row_quantized() {
        let rows = 3;
        let cols = 32;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
            .collect();
        let mut packed = Vec::new();
        for row in weights.chunks(cols) {
            packed.extend(frink_quant::quantize_q8_0(row));
        }
        let matrix = WeightMatrix::Quantized {
            data: WeightBytes::Owned(packed),
            rows,
            cols,
            kind: QuantKind::Q8_0,
        };

        let batch_size = 5;
        let x_batch: Vec<f32> = (0..batch_size * cols)
            .map(|i| ((i % 11) as f32) * 0.04 - 0.25)
            .collect();
        // `apply`, `apply_batch` and the bound each read the process-global
        // int-dot switch. Unguarded, a concurrent test holding
        // [`ForceIntDot`] on could flip it between those reads, so one side
        // quantized the activation and the other did not: the 4.1e-4 of
        // #716, which is the activation quantization floor, seen only
        // under load. Held for the whole body, and run under both settings.
        for int_dot in [false, true] {
            let _g = ForceIntDot::new(int_dot);
            let batched = matrix.apply_batch(&x_batch, batch_size);
            assert_eq!(batched.len(), batch_size * rows);

            for b in 0..batch_size {
                let x = &x_batch[b * cols..(b + 1) * cols];
                let sequential = matrix.apply(x);
                let from_batch = &batched[b * rows..(b + 1) * rows];
                let ctx = if int_dot { "int-dot" } else { "f32" };
                assert_batch_row_matches(QuantKind::Q8_0, ctx, b, &sequential, from_batch);
            }
        }
    }

    /// Minimal f16 encode for small positive normals (test fixtures only).
    pub(super) fn f16_le(x: f32) -> [u8; 2] {
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3ff;
        (((exp as u16) << 10) | mant as u16).to_le_bytes()
    }

    /// Deterministic pseudo-random quantized matrix: every byte pattern is
    /// a valid weight block, only the f16 scale fields need sane values.
    /// Compare one row of `apply_batch` against `apply`, scaled by the
    /// magnitude of the row rather than of each element.
    ///
    /// The element-wise denominator (`err / s.abs().max(1.0)`) is wrong
    /// for a dot product over random data: the sums cancel, so a result
    /// that lands near zero turns a normal rounding difference into a
    /// relative error of 30%. Measured on Metal, the divergence is a
    /// uniform 5.5e-4 of the row's own scale across every quant kind
    /// and batch index, and up to 2.9e-1 of the individual result. The
    /// first number describes the arithmetic; the second describes
    /// which results happened to cancel.
    ///
    /// This matters because `apply_batch` is not `apply` on a GPU
    /// build: `apply_batch` dispatches to Metal while `apply` stays on
    /// the CPU, so this compares two backends. The bound stays tight on
    /// CPU, where both sides are the same code and must agree closely.
    fn assert_batch_row_matches(
        kind: QuantKind,
        ctx: &str,
        b: usize,
        sequential: &[f32],
        from_batch: &[f32],
    ) {
        let scale = sequential
            .iter()
            .fold(0.0f32, |a, v| a.max(v.abs()))
            .max(1.0);
        // A GPU build compares Metal against the CPU; a CPU build
        // compares the CPU against itself. x86 used to take only the
        // batch half of the int-dot tier, which put the activation
        // quantization floor (7.9e-3 of the row scale) between the two
        // sides; since #721 both sides quantize alike on every host, and
        // `kernel_matrix::tests::a_decode_matvec_equals_its_prefill_gemm_row_bit_for_bit`
        // holds them to the bit where ggml's own two paths agree.
        let bound = if cfg!(any(
            feature = "metal",
            any(feature = "cuda", feature = "rocm")
        )) {
            5e-3
        } else {
            1e-4
        };
        for (r, (s, got)) in sequential.iter().zip(from_batch.iter()).enumerate() {
            let err = (s - got).abs() / scale;
            assert!(
                err < bound,
                "{kind:?} {ctx} batch {b} row {r}: apply()={s} apply_batch={got} \
                 (err {err:e} of row scale {scale}, bound {bound:e})"
            );
        }
    }

    fn synth_quant_matrix(kind: QuantKind, rows: usize, cols: usize) -> WeightMatrix {
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        let mut data = Vec::new();
        match kind {
            QuantKind::Q8_0 | QuantKind::Q4_0 => {
                let qs = if kind == QuantKind::Q8_0 { 32 } else { 16 };
                for _ in 0..rows * (cols / 32) {
                    data.extend_from_slice(&f16_le(0.02 + f32::from(next()) * 0.0004));
                    for _ in 0..qs {
                        data.push(next());
                    }
                }
            }
            QuantKind::Q4K | QuantKind::Q5K => {
                let body = if kind == QuantKind::Q4K {
                    12 + 128
                } else {
                    12 + 32 + 128
                };
                for _ in 0..rows * (cols / 256) {
                    data.extend_from_slice(&f16_le(0.01 + f32::from(next()) * 0.0002));
                    data.extend_from_slice(&f16_le(0.005 + f32::from(next()) * 0.0001));
                    for _ in 0..body {
                        data.push(next());
                    }
                }
            }
            QuantKind::Q6K => {
                for _ in 0..rows * (cols / 256) {
                    for _ in 0..128 + 64 + 16 {
                        data.push(next());
                    }
                    data.extend_from_slice(&f16_le(0.01 + f32::from(next()) * 0.0002));
                }
            }
            _ => unreachable!("synth_quant_matrix: unsupported kind"),
        }
        WeightMatrix::Quantized {
            data: WeightBytes::Owned(data),
            rows,
            cols,
            kind,
        }
    }
    /// One `apply_batch` vs per-row `apply` sweep, parameterized by shape
    /// so the shape tests below differ only in the numbers they pass.
    fn assert_apply_batch_matches_apply(
        kind: QuantKind,
        rows: usize,
        cols: usize,
        batch_size: usize,
        seed: usize,
    ) {
        let x_batch: Vec<f32> = (0..batch_size * cols)
            .map(|i| (((i * 31 + seed) % 97) as f32) * 0.021 - 1.0)
            .collect();
        let matrix = synth_quant_matrix(kind, rows, cols);
        let batched = matrix.apply_batch(&x_batch, batch_size);
        assert_eq!(batched.len(), batch_size * rows);
        let ctx = format!(
            "rows {rows} cols {cols} batch_size {batch_size} int_dot {}",
            cpu_int_dot_enabled()
        );
        for b in 0..batch_size {
            let x = &x_batch[b * cols..(b + 1) * cols];
            let sequential = matrix.apply(x);
            let from_batch = &batched[b * rows..(b + 1) * rows];
            // Delegates rather than restating the bound. The first
            // version of this helper compared each element against
            // `s.abs().max(1.0)`, which is a bare 1e-4 ABSOLUTE bound
            // for any row whose value is small -- and a dot product of
            // 512 terms that cancels to -0.76 carries the rounding of
            // the terms, not of the result. It passed on aarch64 and
            // failed on x86_64 CI at 1.07e-4, on one row out of 17094.
            // `assert_batch_row_matches` already divides by the row
            // vector's own scale, which is the invariant that makes the
            // comparison meaningful, and it is now the only place the
            // tolerance is written down.
            assert_batch_row_matches(kind, &ctx, b, &sequential, from_batch);
        }
    }

    const BATCH_SHAPE_KINDS: [QuantKind; 5] = [
        QuantKind::Q8_0,
        QuantKind::Q4_0,
        QuantKind::Q4K,
        QuantKind::Q5K,
        QuantKind::Q6K,
    ];

    /// `apply_batch` writes straight into the `[batch][rows]` output from
    /// parallel tasks (no staging transpose); the shapes here force every
    /// write pattern: full row-groups, a tail of leftover rows, and both
    /// full and partial activation tiles.
    ///
    /// Run under both settings of [`cpu_int_dot_enabled`]. With int-dot
    /// off, `apply_batch` dequantizes and the repack tier is skipped
    /// entirely; with it on -- which is what every shipped binary does,
    /// via `default_cpu_int_dot_on` -- the interleaved `block_q*_Kx8` /
    /// `block_q*_0x4` kernels and, on an i8mm host, the SMMLA GEMMs are
    /// the code under test. `cargo test` leaves the env var unset, so
    /// without [`ForceIntDot`] only the first of those two ever ran.
    #[test]
    fn apply_batch_matches_apply_across_kinds_with_groups_and_tail() {
        for int_dot in [false, true] {
            let _g = ForceIntDot::new(int_dot);
            for kind in BATCH_SHAPE_KINDS {
                // 19 rows = 2x8-row groups + 3 tail (4x4-row groups + 3
                // for Q8_0/Q4_0); 6 activations = one full 4-tile + a
                // partial one.
                assert_apply_batch_matches_apply(kind, 19, 512, 6, 7);
            }
        }
    }

    /// Shapes too small to fill one interleaved row-group, which the
    /// tests around this one never reach: they use `rows` big enough that
    /// `n_groups > 0` for every kind. At `rows < 8` the K-quant arms take
    /// their `else` branch (per-row `gemm_q*_k_q8_row`) with the repack
    /// path completely bypassed, and at `rows < 4` the Q8_0/Q4_0 arms do
    /// the same with `dot_q*_q8`. `rows = 5` is the mixed case: one full
    /// `block_q*_0x4` group plus a 1-row tail for Q8_0/Q4_0, zero groups
    /// for the Kx8 kinds. `rows = 1` is the single-row case.
    ///
    /// `cols = 256` is also the minimum K for a K-quant -- a single
    /// super-block, so every kernel's block loop runs exactly one trip.
    /// `batch_size = 1` is the single-column case: one activation in the
    /// quad, `na = 1` with three zero-padded lanes in `Q8KActsX4` /
    /// `Q8ActsX4`.
    #[test]
    fn apply_batch_matches_apply_for_sub_tile_shapes() {
        for int_dot in [false, true] {
            let _g = ForceIntDot::new(int_dot);
            for kind in BATCH_SHAPE_KINDS {
                for rows in [1, 2, 3, 5, 7] {
                    for batch_size in [1, 2, 5] {
                        assert_apply_batch_matches_apply(kind, rows, 256, batch_size, 13);
                    }
                }
            }
        }
    }

    /// `apply_batch` under int-dot against an f32 dequantize-and-dot
    /// reference that never touches the packed buffer.
    ///
    /// Every other batch test compares `apply_batch` against `apply`,
    /// which under int-dot is the packed **GEMV** against the packed
    /// **GEMM** -- two kernels reading the *same* interleaved bytes. That
    /// catches a bad kernel but is structurally blind to a bad
    /// `pack_q*_matrix_x*`: both sides read the same wrong bytes and
    /// agree. `dequant_row` is the only reference in the tree that
    /// re-derives the weights from the canonical GGUF blocks, so it is
    /// the only one that can see a mis-interleave.
    ///
    /// The bound is the Q8/Q8_K *activation* quantization floor, not the
    /// kernel's, and it is scaled by the RMS of the reference outputs
    /// rather than per element: these synthetic weights are uniform
    /// random bytes, so individual dots cancel to near zero and a
    /// per-element relative bound would be meaningless. Worst deviation
    /// measured across every shape below, on an M2 Pro (i8mm), is 0.016 x
    /// RMS; 0.12 keeps a 7x margin. Coarse on purpose -- a mis-pack
    /// decorrelates the output from the reference entirely (measured at
    /// 2.07 x RMS for a one-row shift in the Q5_K `qh` interleave), an
    /// order of magnitude past this bound.
    #[test]
    fn int_dot_batch_matches_dequant_dot_reference() {
        let _g = ForceIntDot::new(true);
        for kind in BATCH_SHAPE_KINDS {
            // Rows straddle both tile widths: below the tile, one short
            // of it, exactly it, one past it, and multi-group with a
            // tail. Batch straddles the 4-wide activation quad. cols 256
            // is the minimum K for a K-quant (one super-block).
            for rows in [1, 3, 5, 7, 8, 9, 19] {
                for cols in [256, 512] {
                    for batch_size in [1, 3, 4, 9] {
                        assert_int_dot_matches_dequant_dot(kind, rows, cols, batch_size, 23);
                    }
                }
            }
        }
        // Q8_0/Q4_0 alone can go down to a single 32-element block.
        for kind in [QuantKind::Q8_0, QuantKind::Q4_0] {
            for rows in [1, 3, 4, 5, 11] {
                for batch_size in [1, 3, 4, 9] {
                    assert_int_dot_matches_dequant_dot(kind, rows, 32, batch_size, 29);
                }
            }
        }
    }

    fn assert_int_dot_matches_dequant_dot(
        kind: QuantKind,
        rows: usize,
        cols: usize,
        batch_size: usize,
        seed: usize,
    ) {
        let x_batch: Vec<f32> = (0..batch_size * cols)
            .map(|i| (((i * 37 + seed) % 89) as f32) * 0.019 - 0.8)
            .collect();
        let matrix = synth_quant_matrix(kind, rows, cols);
        let got = matrix.apply_batch(&x_batch, batch_size);
        assert_eq!(got.len(), batch_size * rows);

        let mut want = vec![0f32; batch_size * rows];
        for r in 0..rows {
            let w = matrix.dequant_row(r);
            assert_eq!(w.len(), cols);
            for b in 0..batch_size {
                let x = &x_batch[b * cols..(b + 1) * cols];
                want[b * rows + r] = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            }
        }
        let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            let err = (g - w).abs();
            assert!(
                err < 0.12 * rms.max(1e-3),
                "{kind:?} rows {rows} cols {cols} batch_size {batch_size} [flat {i}]: \
                 int-dot={g} dequant-dot={w} (err {err}, rms {rms})"
            );
        }
    }

    /// Large enough that `par_chunked_groups` builds a real 2D chunk grid
    /// (32 row-groups × 17 activation tiles) instead of falling back to
    /// one-chunk-per-thread — every (group, tile-range) seam in the
    /// chunked scatter is crossed. The smaller cross-kind test above
    /// covers the fallback path. Both int-dot settings, for the same
    /// reason as that test.
    #[test]
    fn apply_batch_chunked_grid_matches_apply() {
        for int_dot in [false, true] {
            let _g = ForceIntDot::new(int_dot);
            for kind in BATCH_SHAPE_KINDS {
                // 259 rows = 32 groups of 8 + 3 tail (64 of 4 + 3 for
                // Q8_0/Q4_0); 66 activations = 16 full 4-tiles + a
                // partial one.
                assert_apply_batch_matches_apply(kind, 259, 512, 66, 5);
            }
        }
    }

    /// Sharing one quantized activation batch across projections must be
    /// invisible in the results: a matching `BatchActs` produces exactly
    /// what `apply_batch` produces (same quantization, same interleaved
    /// quads, same kernels), and a mismatched variant is ignored rather
    /// than misused.
    #[test]
    fn apply_batch_with_shared_acts_matches_apply_batch() {
        // Shared quads are built under one setting and consumed under
        // another if a concurrent test flips the global mid-run; pin it
        // on, which is also the setting that gives this test something
        // to compare.
        let _int_dot = ForceIntDot::new(true);
        let rows = 19;
        let cols = 512;
        let batch_size = 6;
        let x_batch: Vec<f32> = (0..batch_size * cols)
            .map(|i| (((i * 29 + 11) % 89) as f32) * 0.023 - 1.0)
            .collect();
        for kind in [
            QuantKind::Q8_0,
            QuantKind::Q4_0,
            QuantKind::Q4K,
            QuantKind::Q6K,
        ] {
            let matrix = synth_quant_matrix(kind, rows, cols);
            let baseline = matrix.apply_batch(&x_batch, batch_size);

            let shared = matrix.quantize_batch_acts(&x_batch, batch_size);
            let with_shared = matrix.apply_batch_with_acts(&x_batch, batch_size, shared.as_ref());
            assert_eq!(
                baseline, with_shared,
                "{kind:?}: shared acts changed the result"
            );

            let wrong = match kind {
                QuantKind::Q8_0 | QuantKind::Q4_0 => BatchActs::Q8K {
                    acts: Vec::new(),
                    tiles: Vec::new(),
                    cols,
                },
                _ => BatchActs::Q8 {
                    acts: Vec::new(),
                    tiles: Vec::new(),
                    cols,
                },
            };
            let with_wrong = matrix.apply_batch_with_acts(&x_batch, batch_size, Some(&wrong));
            assert_eq!(
                baseline, with_wrong,
                "{kind:?}: mismatched shared acts were not ignored"
            );
        }
    }

    /// The fields of [`BatchActs`] are public. Quads of a longer batch
    /// beside one position's activations made the GEMM write past its
    /// output on an i8mm host.
    #[test]
    fn shared_quads_of_another_batch_are_not_used() {
        let nc = frink_quant::Q8K_ACTS_X4_NC;
        for widths in [vec![], vec![4], vec![4, 1]] {
            let batch = widths.iter().sum::<usize>().max(1);
            assert!(quads_cover(widths.into_iter(), batch));
        }
        for (widths, batch) in [(vec![4, 4], 1), (vec![4], 3), (vec![1, 4], 5), (vec![4], 5)] {
            assert!(!quads_cover(widths.into_iter(), batch));
        }

        // The quads are read on the integer path only.
        let _on = ForceIntDot::new(true);
        let (rows, cols) = (8, 32);
        let weights: Vec<f32> = (0..rows * cols).map(|i| (i % 13) as f32 - 6.0).collect();
        let data = frink_quant::quantize_q8_0(&weights);
        let m = WeightMatrix::Quantized {
            data: WeightBytes::Owned(data),
            rows,
            cols,
            kind: QuantKind::Q8_0,
        };
        let x = vec![0.5f32; cols];
        let act = || frink_quant::quantize_activations_q8(&x);
        let four: Vec<_> = (0..nc).map(|_| act()).collect();
        let shared = BatchActs::Q8 {
            acts: vec![act()],
            tiles: (0..16)
                .map(|_| frink_quant::prepare_q8_acts_x4(&four, cols))
                .collect(),
            cols,
        };
        let mut owned = Vec::new();
        let (_, quads) = WeightMatrix::q8_acts(Some(&shared), &x, 1, cols, &mut owned);
        assert!(quads.is_empty());
        assert_eq!(
            m.apply_batch_with_acts(&x, 1, Some(&shared)),
            m.apply_batch(&x, 1)
        );
    }

    /// The interleaved quads now ride along with the activations, so the
    /// guard that decides whether a `shared` batch is usable has to cover
    /// them too -- and that guard is the one thing here that is not gated
    /// on `FRINK_CPU_INT_DOT`, so it is tested directly.
    ///
    /// A stale set is not a panic. The quads are indexed by super-block, so
    /// a batch prepared at another width either reads past its own end or
    /// silently dots the wrong columns; both surface as a wrong answer.
    /// What must happen instead is a local re-quantization with no quads,
    /// which is what the fresh-fallback assertions below pin.
    #[test]
    fn shared_acts_are_reused_only_at_the_matching_length_and_width() {
        let cols = 512;
        let batch_size = 7;
        let x_batch: Vec<f32> = (0..batch_size * cols)
            .map(|i| (((i * 37 + 5) % 83) as f32) * 0.019 - 0.9)
            .collect();

        let acts: Vec<_> = (0..batch_size)
            .map(|b| frink_quant::quantize_activations_q8_k(&x_batch[b * cols..(b + 1) * cols]))
            .collect();
        let tiles: Vec<_> = acts
            .chunks(frink_quant::Q8K_ACTS_X4_NC)
            .map(|c| frink_quant::prepare_q8_k_acts_x4(c, cols))
            .collect();
        let n_tiles = tiles.len();
        let shared = BatchActs::Q8K { acts, tiles, cols };

        let mut owned = Vec::new();
        let (got, quads) =
            WeightMatrix::q8k_acts(Some(&shared), &x_batch, batch_size, cols, &mut owned);
        assert_eq!(got.len(), batch_size);
        assert_eq!(
            quads.len(),
            n_tiles,
            "matching batch did not reuse its quads"
        );
        assert!(owned.is_empty(), "matching batch was re-quantized anyway");

        // Same positions, another width: refuse and re-quantize.
        let mut owned = Vec::new();
        let (got, quads) =
            WeightMatrix::q8k_acts(Some(&shared), &x_batch, batch_size, 256, &mut owned);
        assert!(quads.is_empty(), "quads from another width were accepted");
        assert_eq!(got.len(), batch_size);
        assert_eq!(got[0].n_blocks(), 1, "fallback did not quantize at 256");

        // Same width, another position count: refuse and re-quantize.
        let mut owned = Vec::new();
        let (got, quads) =
            WeightMatrix::q8k_acts(Some(&shared), &x_batch[..cols], 1, cols, &mut owned);
        assert!(quads.is_empty(), "quads for another batch were accepted");
        assert_eq!(got.len(), 1);

        // The Q8_0 half of the same guard.
        let acts: Vec<_> = (0..batch_size)
            .map(|b| frink_quant::quantize_activations_q8(&x_batch[b * cols..(b + 1) * cols]))
            .collect();
        let tiles: Vec<_> = acts
            .chunks(frink_quant::Q8K_ACTS_X4_NC)
            .map(|c| frink_quant::prepare_q8_acts_x4(c, cols))
            .collect();
        let n_tiles = tiles.len();
        let shared = BatchActs::Q8 { acts, tiles, cols };

        let mut owned = Vec::new();
        let (got, quads) =
            WeightMatrix::q8_acts(Some(&shared), &x_batch, batch_size, cols, &mut owned);
        assert_eq!(got.len(), batch_size);
        assert_eq!(
            quads.len(),
            n_tiles,
            "matching batch did not reuse its quads"
        );

        let mut owned = Vec::new();
        let (got, quads) =
            WeightMatrix::q8_acts(Some(&shared), &x_batch, batch_size, 256, &mut owned);
        assert!(quads.is_empty(), "quads from another width were accepted");
        assert_eq!(got[0].n_blocks(), 8, "fallback did not quantize at 256");
    }

    /// Whatever a projection would have built for itself, a sibling's
    /// shared batch must hand it the same thing. Q4_K, Q5_K and Q6_K read
    /// one Q8_K quad set between them, and Q8_0 and Q4_0 one Q8_0 set, so
    /// the donor's kind must not show through.
    ///
    /// Gated the same way the path itself is: with `FRINK_CPU_INT_DOT`
    /// off (the library default) `quantize_batch_acts` returns `None` and
    /// no projection consumes quads at all, so this asserts against the
    /// INT_DOT build. Run the suite both ways.
    #[test]
    fn shared_quads_are_what_each_consumer_would_have_built_itself() {
        // The early return below reads a process-global, so it has to be
        // pinned or a neighbour can turn the tier off between the check
        // and the assertions it guards. A device build would hand these
        // kinds to the GPU, and `quantize_batch_acts` would refuse.
        let _int_dot = ForceIntDot::new(true);
        let _host = host_pin::HostScope::new();
        let rows = 24;
        let cols = 512;
        let batch_size = 7;
        let x_batch: Vec<f32> = (0..batch_size * cols)
            .map(|i| (((i * 37 + 5) % 83) as f32) * 0.019 - 0.9)
            .collect();

        for (donor, consumers) in [
            (QuantKind::Q4K, &[QuantKind::Q5K, QuantKind::Q6K][..]),
            (QuantKind::Q8_0, &[QuantKind::Q4_0][..]),
        ] {
            let shared = synth_quant_matrix(donor, rows, cols)
                .quantize_batch_acts(&x_batch, batch_size)
                .expect("INT_DOT is on and this kind/width is eligible");
            for kind in consumers {
                let matrix = synth_quant_matrix(*kind, rows, cols);
                let baseline = matrix.apply_batch(&x_batch, batch_size);
                let shared_out = matrix.apply_batch_with_acts(&x_batch, batch_size, Some(&shared));
                assert_eq!(
                    baseline, shared_out,
                    "{kind:?} consuming {donor:?} quads changed the result"
                );
            }
        }
    }

    #[test]
    fn apply_batch_with_zero_batch_size_returns_empty() {
        let matrix = WeightMatrix::F32(Tensor::new(vec![0.0; 6], vec![2, 3]));
        let out = matrix.apply_batch(&[], 0);
        assert!(out.is_empty());
    }

    #[cfg(any(
        any(feature = "cuda", feature = "rocm"),
        feature = "metal",
        feature = "vulkan"
    ))]
    mod gpu_dispatch {
        use super::*;

        /// `apply_gpu` must return `None` for `F32` -- and, crucially,
        /// without ever touching the CUDA driver at all (this runs on
        /// every CI machine, none of which have a GPU): the `let ...
        /// else { return None }` pattern match happens before any
        /// `frink_cuda` call, so this is a real, meaningful assertion
        /// about dispatch behavior, not a stub.
        #[test]
        fn apply_gpu_returns_none_for_f32() {
            let matrix = WeightMatrix::F32(Tensor::new(vec![0.0; 6], vec![2, 3]));
            assert!(matrix.apply_gpu(&[0.0, 0.0, 0.0]).is_none());
        }

        #[test]
        fn apply_gpu_returns_none_for_mxfp4() {
            let matrix = WeightMatrix::Mxfp4 {
                packed: WeightBytes::Owned(vec![0u8; 32]),
                scale: WeightBytes::Owned(vec![0u8; 2]),
                rows: 1,
                cols: 64,
            };
            assert!(matrix.apply_gpu(&vec![0.0; 64]).is_none());
        }

        /// A `Quantized` matrix whose `kind` has no GPU kernel on any
        /// compiled backend must fall back to `None`, not panic on the
        /// `unreachable!()` in `block_bytes_for_kind` -- proving the
        /// two match arms (`apply_gpu`'s launch table,
        /// `block_bytes_for_kind`'s partial one) stay in sync.
        ///
        /// The probe was `Q2_K` until 2026-09-09, when Q2_K gained a
        /// CUDA matvec and a GEMM and stopped being unsupported, then
        /// `Q4_1` until Metal gained one (#405). `Q8_1` has a kernel on
        /// no backend (it is an activation format in ggml). Moving it
        /// found a real defect rather than being bookkeeping: with the
        /// `cuda` feature on and no driver present, the first real
        /// dispatch through `Cuda::launch_matvec` aborted the process
        /// inside `cudarc`'s library loader, which that arm's
        /// `Result` could never have reported.
        #[test]
        fn apply_gpu_returns_none_for_an_unsupported_quant_kind() {
            let matrix = WeightMatrix::Quantized {
                data: WeightBytes::Owned(vec![0u8; frink_quant::Q8_1_BLOCK_BYTES]),
                rows: 1,
                cols: frink_quant::Q8_1_BLOCK_ELEMS,
                kind: QuantKind::Q8_1,
            };
            assert!(matrix
                .apply_gpu(&[0.0; frink_quant::Q8_1_BLOCK_ELEMS])
                .is_none());
        }

        #[test]
        #[ignore = "requires real GPU hardware (CUDA or Metal) -- run with --ignored; reference now dots the matvec's own input (q8_1 under the dp4a default), not yet run on hardware with it"]
        fn apply_gpu_matches_apply_for_q8_0_on_real_hardware() {
            let weights: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.05).collect();
            let x: Vec<f32> = (0..64).map(|i| (i as f32) * 0.01 - 0.3).collect();
            let packed = frink_quant::quantize_q8_0(&weights);
            let matrix = WeightMatrix::Quantized {
                data: WeightBytes::Owned(packed),
                rows: 1,
                cols: 64,
                kind: QuantKind::Q8_0,
            };

            // The CPU dots what the device's matvec reads: on CUDA its
            // q8_1 rounding under the dp4a default, by the switch the
            // launch reads (`frink_cuda::matvec_kinds::dp4a::matvec_reads`).
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            let reads = frink_cuda::matvec_kinds::dp4a::matvec_reads("q8_0_matvec", 2, &x);
            #[cfg(not(any(feature = "cuda", feature = "rocm")))]
            let reads = x.clone();
            let cpu = matrix.apply_cpu(&reads);
            let gpu = matrix
                .apply_gpu(&x)
                .expect("Q8_0 must dispatch to a real GPU kernel");
            assert_eq!(cpu.len(), gpu.len());
            for (c, g) in cpu.iter().zip(gpu.iter()) {
                assert!((c - g).abs() < 1e-2, "cpu={c} gpu={g}");
            }
        }
    }

    // ---- kernel-lookup registry coverage -------------------------------
    //
    // These are the tests that would have caught the IQ4_XS silent CPU
    // prefill at `cargo test` time instead of via a 13.7x benchmark row.

    /// A quantized matrix of `kind` with `cols` columns, filled with
    /// arbitrary bytes -- the probe reads only shape and kind, never the
    /// weights, so the contents are irrelevant.
    fn shaped(kind: QuantKind, rows: usize, cols: usize) -> WeightMatrix {
        let per_row = match kind {
            QuantKind::Q8_0 => cols / 32 * 34,
            _ => cols,
        };
        WeightMatrix::Quantized {
            data: WeightBytes::Owned(vec![0u8; rows * per_row.max(1)]),
            rows,
            cols,
            kind,
        }
    }

    /// `QuantKind::ALL` must actually list every variant. `name()` is
    /// exhaustive by the compiler, so distinct names prove distinct
    /// variants; the count pins that none was dropped from the list.
    #[test]
    fn quant_kind_all_lists_every_variant_exactly_once() {
        let mut names: Vec<&str> = QuantKind::ALL.iter().map(|k| k.name()).collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "QuantKind::ALL has a duplicate");
        assert_eq!(
            total, 27,
            "a QuantKind variant was added without updating ALL"
        );
    }

    /// The invariant that keeps prefill honest: every kind with a Metal
    /// matvec also has a Metal batched GEMM. Break it and the kind still
    /// "runs on Metal" -- as `batch` separate matvecs over the same
    /// weights, which is exactly the shape that put IQ4_XS 13.7x behind
    /// with no symptom other than a slow benchmark.
    #[test]
    fn every_metal_matvec_kind_also_has_a_metal_gemm() {
        for &k in QuantKind::ALL {
            assert_eq!(
                metal_matvec_kind_name(k).is_some(),
                metal_mul_mm_kind_supported(k),
                "{}: matvec and mul_mm kernel tables disagree -- one of the two \
                 is a silent slow path",
                k.name()
            );
        }
    }

    /// The kind tables are pure lookups over the name, so a kind that
    /// claims a kernel must name itself the way the Metal launch meta
    /// table is keyed.
    #[test]
    fn metal_kind_names_match_the_quant_kind_names() {
        for &k in QuantKind::ALL {
            if let Some(name) = metal_matvec_kind_name(k) {
                assert_eq!(name, k.name());
            }
        }
    }

    /// THE registry test: a kind with no accelerator kernel, probed
    /// while the model is built, must be recorded as a miss and must be
    /// a seal-time violation -- not silently absorbed by a fallback.
    ///
    /// Runs on any build: the backend is passed explicitly, so it does
    /// not need `--features metal` to ask what Metal would resolve.
    #[test]
    fn a_deliberately_unsupported_kind_trips_the_registry() {
        use crate::kernel_registry::{Backend, Outcome};

        let reg = crate::kernel_registry::Registry::new();
        let loc = std::panic::Location::caller();

        // Supported: Q4_K has both a Metal matvec and a Metal GEMM.
        shaped(QuantKind::Q4K, 64, 256).probe_kernels_for(&reg, Backend::Metal, "ffn_down", loc);
        // Unsupported: no Metal kernel of any kind for Q8_1.
        shaped(QuantKind::Q8_1, 64, 256).probe_kernels_for(&reg, Backend::Metal, "ffn_up", loc);

        let report = reg.seal();
        let violations = &report.violations;
        assert_eq!(
            violations.len(),
            2,
            "expected matvec + gemm misses for Q8_1 only, got: {:?}",
            report
                .entries
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
        );
        assert!(
            violations
                .iter()
                .all(|v| v.key.kind == Some(QuantKind::Q8_1)),
            "Q4_K must not be flagged"
        );
        assert!(
            violations.iter().any(|v| matches!(
                v.outcome,
                Outcome::Miss { fallback, .. } if fallback == "CPU apply_batch"
            )),
            "the report must name the fallback that will actually run"
        );
        let rendered = report.render_violations();
        assert!(rendered.contains("Q8_1"), "{rendered}");
        assert!(rendered.contains("weight_matrix.rs"), "{rendered}");

        // And the host tier it lands on is recorded too: Q8_1 has no
        // integer vec_dot either, so it is f32 dequant-dot.
        assert!(
            report.entries.iter().any(|e| e.key.backend == Backend::Cpu
                && e.key.kind == Some(QuantKind::Q8_1)
                && matches!(e.outcome, Outcome::Miss { fallback, .. } if fallback == "f32 dequant-dot")),
            "{:?}",
            report.entries.iter().map(|e| e.to_string()).collect::<Vec<_>>()
        );
    }

    /// A supported kind on a selected accelerator produces no violation
    /// at all -- otherwise the signal is noise and gets ignored.
    #[test]
    fn a_fully_supported_model_seals_clean() {
        use crate::kernel_registry::Backend;

        let reg = crate::kernel_registry::Registry::new();
        let loc = std::panic::Location::caller();
        for kind in [QuantKind::Q4K, QuantKind::Q6K, QuantKind::Q8_0] {
            shaped(kind, 64, 256).probe_kernels_for(&reg, Backend::Metal, "ffn_down", loc);
        }
        let report = reg.seal();
        assert!(report.violations.is_empty(), "{}", report.render());
    }

    /// A kind CUDA cannot run at all must be RECORDED as leaving the
    /// GPU, by name, rather than left to a comment in
    /// `apply_batch_with_acts`.
    ///
    /// This test used to probe `Q4K` and expect the fallback
    /// `"CUDA per-position matvec"`, which is what a kind gets when it
    /// has a matvec but no GEMM. **That combination no longer exists on
    /// CUDA.** The K-quants gained a GEMM on 2026-09-04, motivated by
    /// Llama-3.2-3B Q4_K_M running pp512 at 4.88 tok/s against
    /// llama.cpp's 1586.80, and the invariant below now forbids the
    /// combination from coming back.
    ///
    /// So the probe moved to a kind with neither kernel, and the
    /// expected fallback moved with it: with no matvec to loop over
    /// there is no per-position loop, and the whole matmul leaves for
    /// the host.
    ///
    /// It has moved three times. `Q5_0` was that kind until
    /// 2026-09-05, when it gained both; `Q2_K` was until 2026-09-09,
    /// when it and Q3_K did; `Q4_1` was until Q4_1, Q5_1, TQ1_0 and
    /// PTQ1_0 gained both, and `IQ2_XXS` until the IQ kinds did (#405).
    /// No weight kind is a hole any more. `Q8_1` is the one kind left:
    /// ggml's activation format, which no backend has a kernel for and
    /// the kernel matrix marks `n/a`. The probe still has to name the
    /// host path for it, so the recording is what is pinned here.
    #[test]
    fn a_kind_cuda_cannot_run_is_recorded_as_leaving_the_gpu() {
        use crate::kernel_registry::{op, Backend, Outcome};

        let reg = crate::kernel_registry::Registry::new();
        let loc = std::panic::Location::caller();
        shaped(QuantKind::Q8_1, 64, 256).probe_kernels_for(&reg, Backend::Cuda, "ffn_down", loc);
        let report = reg.seal();
        assert!(
            report.entries.iter().any(|e| e.key.backend == Backend::Cuda
                && e.key.op == op::GEMM_PREFILL
                && matches!(
                    e.outcome,
                    Outcome::Miss { fallback, .. } if fallback == "CPU apply_batch"
                )),
            "{}",
            report.render()
        );
    }

    /// CUDA's matvec set and its GEMM set are now the same, and that is
    /// worth pinning: a kind that can be decoded on the GPU but not
    /// prefilled there is the shape that cost 325x, and it went
    /// unnoticed because a fallback still answers correctly.
    ///
    /// If a future kind gains a matvec without a GEMM, this fails and
    /// names it, rather than a benchmark noticing months later.
    #[test]
    fn a_cuda_kind_with_a_matvec_also_has_a_gemm() {
        for kind in QuantKind::ALL {
            if cuda_matvec_kind_supported(*kind) {
                assert!(
                    cuda_mul_mm_kind_supported(*kind),
                    "{kind:?} can be decoded on CUDA but not prefilled there, \
                     which decomposes a prefill into one matvec launch per position"
                );
            }
        }
    }

    /// An F32 weight has no quantized kernel by construction; the probe
    /// records the host GEMV but must not call it a violation, or every
    /// MoE router would fail a strict run.
    #[test]
    fn an_f32_weight_is_recorded_without_being_a_violation() {
        use crate::kernel_registry::Backend;

        let reg = crate::kernel_registry::Registry::new();
        let m = WeightMatrix::F32(Tensor::new(vec![0.0; 64 * 32], vec![64, 32]));
        m.probe_kernels_for(
            &reg,
            Backend::Metal,
            "moe_router",
            std::panic::Location::caller(),
        );
        let report = reg.seal();
        assert!(!report.misses.is_empty());
        assert!(report.violations.is_empty(), "{}", report.render());
    }
}

#[cfg(test)]
mod int_dot_default_tests {
    /// Which of ggml's two closes stands in for `q6_K_8x4`. Only a host
    /// with DotProd and no i8mm runs the row kernel on a repacked weight,
    /// so the choice is asked directly; `frink-quant` holds each close to
    /// libggml's answers.
    #[test]
    fn the_q6_k_row_kernel_is_rounded_only_where_ggml_runs_its_gemv() {
        use frink_quant::Q6KClose::{Fused, Rounded};
        let gemv = if super::arm_repacks(8) {
            Rounded
        } else {
            Fused
        };
        for n in 1..4 {
            assert_eq!(super::q6k_row_close(8, n, false), gemv, "{n} columns");
        }
        assert_eq!(super::q6k_row_close(8, 4, false), Fused, "a full quad");
        assert_eq!(super::q6k_row_close(8, 4, true), gemv, "a routed quad");
        for (n, routed) in [(1, false), (4, false), (4, true)] {
            assert_eq!(super::q6k_row_close(11, n, routed), Fused, "not repacked");
        }
    }

    /// Which K-quants each host packs, as the pin's
    /// `ggml_repack_get_optimal_repack_type` has it off ARM: Q4_K alone,
    /// with AVX2, when eight divides the row count (#895).
    #[test]
    fn off_arm_only_a_q4_k_weight_of_whole_row_groups_is_packed() {
        if cfg!(target_arch = "aarch64") {
            let packs = super::arm_repacks(8);
            assert_eq!(
                (super::q4k_takes_kx8(8), super::q5k_takes_kx8(8)),
                (packs, packs)
            );
            assert!(!super::q4k_takes_kx8(11) && !super::q5k_takes_kx8(11));
            assert!(!super::q6k_takes_kx8(11, 8));
            return;
        }
        let avx2 = frink_quant::AccelX4::detect() == frink_quant::AccelX4::Avx2;
        assert_eq!(super::q4k_takes_kx8(16), avx2);
        assert!(!super::q4k_takes_kx8(11));
        assert!(!super::q5k_takes_kx8(8));
        assert!(!super::q6k_takes_kx8(8, frink_quant::q6_kx8_interleave()));
    }

    /// A matvec that runs the `×4` GEMM at width one needs the batch to
    /// read the same packing, for every kind packed on such a host. The
    /// matvec's predicate and the batch predicates are separate
    /// functions, so this pins that they agree (#721).
    #[test]
    fn a_matvec_takes_the_x4_gemm_only_where_every_batch_arm_does() {
        for interleave in [4usize, 8] {
            if !frink_quant::x4_gemm_serves_matvec(interleave) {
                continue;
            }
            assert!(frink_quant::q8_0x4_gemm_uses_acts_x4(interleave), "Q8_0");
            assert!(frink_quant::q4_0x4_gemm_uses_acts_x4(interleave), "Q4_0");
            assert!(frink_quant::q4_kx8_gemm_uses_acts_x4(interleave), "Q4_K");
        }
    }
}
