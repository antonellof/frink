//! The seam every GPU backend goes through.
//!
//! Four things used to exist once per backend as free functions in
//! `weight_matrix.rs`, with no shape holding them together:
//!
//! | Axis | Metal | CUDA |
//! |---|---|---|
//! | kind → matvec | `metal_matvec_kind_name` → `Option<&str>` | `cuda_matvec_kind_supported` → `bool` |
//! | kind → GEMM | `metal_mul_mm_kind_supported` | `cuda_mul_mm_kind_supported` |
//! | launch alias | `MetalMatvecLaunchFn`, 4 args | `CudaMatvecLaunchFn`, 5 args |
//! | enable probe | `metal_dense_enabled` | `cuda_dense_enabled`, byte-identical body |
//!
//! and they were re-selected by hand at every dispatch site, so
//! `apply_gpu` carried two near-identical `match kind` tables that could
//! only be kept honest by a `debug_assert!`. A third backend would have
//! copied all four. This module is the shape they now share.
//!
//! # What a third backend has to provide
//!
//! Exactly this, and nothing else:
//!
//! 1. A unit type (`pub struct Vulkan;`).
//! 2. [`BackendCaps`] — the two capability tables plus an id and a
//!    display name. **Compiled unconditionally**, with no dependency on
//!    the backend crate, because the tables are a property of the kernel
//!    set rather than of the build, and gating them would make them
//!    untestable on the CPU builds that run `cargo test --workspace`.
//!    This is the rule that kept `metal_matvec_kind_name` un-`cfg`'d and
//!    it is load-bearing: `probe_kernels_for` asks what Metal *would*
//!    resolve from a build with no Metal.
//! 3. [`BackendDispatch`] under `#[cfg(feature = "…")]` — the enable
//!    probe, a device-free launch table, and one launch entry point.
//! 4. One line in [`gpu_backend_table`], which is **the** ordered list:
//!    enum variant, cargo feature / registry name, and seam type, once.
//!
//! `Vulkan` is what that recipe looks like when it is followed: a
//! backend (a matvec and a GEMM for the kinds with a shader) added
//! without touching `apply_gpu` or `active_backend`.
//!
//! # The one list, and its three consumers
//!
//! [`gpu_backend_table`] is expanded by exactly three things, so a
//! backend cannot exist in one of them and not the others:
//!
//! - [`crate::kernel_registry::Backend`]'s variants and their names.
//!   This is verdict point 4 — "a backend cannot be dispatched to
//!   without being reportable" — and it is now structural rather than
//!   hand-kept. It works because the registry and this module are the
//!   same crate; a `macro_rules!` cannot generate an enum in a
//!   *different* crate, so a backend crate could never own its own
//!   variant.
//! - [`with_gpu_backends`], the `#[cfg]`-gated dispatch order, which
//!   [`crate::weight_matrix::WeightMatrix::apply_gpu`] and
//!   [`crate::weight_matrix::active_backend`] both expand.
//! - [`with_gpu_backend_caps`], the **ungated** one, which
//!   `probe_kernels_for` expands so a CPU-only build can still ask what
//!   Metal or Vulkan *would* resolve.
//!
//! # The launch signature, and the fifth argument
//!
//! `frink-cuda`'s `launch_*_matvec` takes
//! `(weights, x, rows, row_bytes, n_blocks_per_row)`; `frink-metal`'s
//! takes the first four. [`BackendDispatch::launch_matvec`] takes the
//! four plus the [`QuantKind`], and every backend derives the rest.
//!
//! That is deliberate, and it is not the wider arity the beachhead
//! verdict proposed. `n_blocks_per_row` is **redundant information**,
//! not missing information: it is `row_bytes / block_bytes(kind)`, and
//! Metal already recomputes exactly that inside
//! `frink_metal::gpu::matvec_launch_meta`, which hands back the block
//! size for the kind. Hoisting it into the shared signature would buy a
//! backend nothing it cannot derive, and would cost a
//! `block_bytes(kind)` that is total over all 21 `QuantKind`s — the
//! existing one, `WeightMatrix::block_bytes_for_kind`, is deliberately
//! partial and `unreachable!()`s outside the five CUDA kinds, and
//! Metal's `IQ4_XS` is not one of them. So the seam passes the kind and
//! lets each backend ask its own table.

use crate::kernel_registry::Backend;
use crate::weight_matrix::QuantKind;

/// A backend launch failure, flattened to its rendered message.
///
/// `frink_metal::gpu::MetalError` and `frink_cuda::gpu::CudaError` are
/// different types living behind different features, and the only thing
/// any caller does with either is print it before falling back — so the
/// seam carries the message rather than an enum that would have to grow
/// a variant per backend crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendError(String);

impl BackendError {
    /// Renders any backend error into the one shape the seam carries.
    pub fn new(e: impl std::fmt::Display) -> Self {
        BackendError(e.to_string())
    }
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// What a backend can run, asked without the backend crate present.
///
/// Every member is an associated function with no receiver, which is
/// what the free functions this replaced already were, so implementing
/// it is a lift rather than a redesign.
pub trait BackendCaps {
    /// How [`crate::kernel_registry`] reports this backend. Dispatch and
    /// observability read the same constant, so a backend cannot be
    /// dispatched to under one name and reported under another.
    const ID: Backend;

    /// Human-readable name, for the one message a dispatch failure
    /// prints.
    const NAME: &'static str;

    /// What a batched prefill actually runs on for a kind this backend
    /// has a matvec but no GEMM for — the string
    /// `probe_kernels_for` records as the fallback.
    ///
    /// It lives here because it is a property of the backend and it was
    /// previously a `match backend` arm inside `probe_kernels_for`: a
    /// third `Backend` variant would have silently inherited Metal's
    /// wording (`"Metal N x matvec batch"`) by falling through `_`, and
    /// the registry's whole job is to name the path that will really
    /// run. Ungated, like the rest of [`BackendCaps`], because the
    /// probe is ungated.
    const GEMM_FALLBACK: &'static str;

    /// Which quant kinds have a **matvec** kernel (the decode path), as
    /// the kernel name the backend's own launch-meta table is keyed by,
    /// or `None` for a kind with no kernel.
    ///
    /// Returning the name rather than a `bool` is what let the two
    /// backends share one member: CUDA only ever needed the `bool`
    /// (`.is_some()`), Metal needs the name to look up
    /// `frink_metal::gpu::matvec_launch_meta`, and a `bool` cannot be
    /// widened after the fact without another table.
    fn matvec_kernel(kind: QuantKind) -> Option<&'static str>;

    /// Which quant kinds have a **batched GEMM** (the prefill path). A
    /// kind with a matvec but no GEMM still runs on the accelerator — as
    /// `batch` separate matvecs over the same weights, which is the
    /// 13.7x shape, and which is why these are two predicates and not
    /// one.
    fn gemm_supported(kind: QuantKind) -> bool;
}

/// What a backend can actually do, which needs its crate compiled in.
pub trait BackendDispatch: BackendCaps {
    /// What [`crate::weight_matrix::WeightMatrix::apply_gpu`] will do
    /// next if this backend's launch fails, named for the log line.
    /// A property of this backend's position in
    /// [`with_gpu_backends`], not of the backend itself.
    const MATVEC_FALLBACK: &'static str;

    /// Whether dense matmuls should try this backend in this process.
    /// Decided once from the environment, then cached for the process
    /// lifetime. See `env_or_probe` for the grammar, which is shared.
    fn dense_enabled() -> bool;

    /// Whether a launch **function** exists for `kind`, asked without a
    /// device and without launching anything.
    ///
    /// This is the question [`BackendCaps::matvec_kernel`] claims to
    /// answer, asked of the code that actually runs. They are two
    /// structures that must agree about one thing, and they cannot be
    /// merged: the kernel NAMES are needed on builds where the backend
    /// crate is not a dependency and these function pointers do not
    /// exist. So the agreement is a test —
    /// `every_kind_a_compiled_backend_claims_can_actually_be_launched`,
    /// over every backend and all 23 kinds — rather than the
    /// `debug_assert!` that used to guard it, which fired only for
    /// kinds a run actually reached and only in debug.
    ///
    /// `Q5_0` is why. It was in Metal's capability table with no launch
    /// function behind it from the day it was added, so batched prefill
    /// ran on the GPU while single-token decode silently fell to the
    /// CPU, and a release build just ran slower.
    fn has_launch(kind: QuantKind) -> bool;

    /// One matvec. `None` means "this backend has no kernel for `kind`",
    /// which is a different answer from `Some(Err(_))`, "the kernel
    /// exists and the launch failed" — the caller logs only the second.
    fn launch_matvec(
        kind: QuantKind,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        row_bytes: usize,
    ) -> Option<Result<Vec<f32>, BackendError>>;
}

/// The per-kind Metal launch table, split out of
/// [`BackendDispatch::launch_matvec`] so it can be checked for EVERY
/// kind without a device.
///
/// It has to agree with [`Metal::matvec_kernel`], and it cannot be the
/// same table: the kernel NAMES are needed on builds where
/// `frink-metal` is not a dependency and these function pointers do not
/// exist. So the agreement is asserted, and asserting it only inside
/// `launch_matvec` was not enough -- that fires just for kinds a run
/// actually reaches, in debug. `Q5_0` was in the capability table and
/// missing here from the day it was added, and the symptom was
/// single-token decode silently falling to the CPU while batched
/// prefill ran on the GPU.
#[cfg(feature = "metal")]
fn metal_matvec_launch(kind: QuantKind) -> Option<MetalMatvecLaunchFn> {
    match kind {
        QuantKind::Q8_0 => Some(frink_metal::gpu::launch_q8_0_matvec),
        QuantKind::Q4_0 => Some(frink_metal::gpu::launch_q4_0_matvec),
        QuantKind::Q4K => Some(frink_metal::gpu::launch_q4_k_matvec),
        QuantKind::Q5_0 => Some(frink_metal::gpu::launch_q5_0_matvec),
        QuantKind::Q5K => Some(frink_metal::gpu::launch_q5_k_matvec),
        QuantKind::Q6K => Some(frink_metal::gpu::launch_q6_k_matvec),
        QuantKind::IQ4XS => Some(frink_metal::gpu::launch_iq4_xs_matvec),
        QuantKind::Ptq1_0 => Some(frink_metal::gpu::launch_ptq1_0_matvec),
        QuantKind::Q2K => Some(frink_metal::q2_k::launch_q2_k_matvec),
        QuantKind::Q3K => Some(frink_metal::q3_k::launch_q3_k_matvec),
        QuantKind::IQ4NL => Some(frink_metal::codebook4::launch_iq4_nl_matvec),
        QuantKind::Mxfp4Gguf => Some(frink_metal::codebook4::launch_mxfp4_matvec),
        QuantKind::IQ2XXS => Some(frink_metal::iq::launch_iq2_xxs_matvec),
        QuantKind::IQ2XS => Some(frink_metal::iq::launch_iq2_xs_matvec),
        QuantKind::IQ2S => Some(frink_metal::iq::launch_iq2_s_matvec),
        QuantKind::IQ3XXS => Some(frink_metal::iq::launch_iq3_xxs_matvec),
        QuantKind::IQ3S => Some(frink_metal::iq::launch_iq3_s_matvec),
        QuantKind::IQ1S => Some(frink_metal::iq::launch_iq1_s_matvec),
        QuantKind::IQ1M => Some(frink_metal::iq::launch_iq1_m_matvec),
        QuantKind::Q4_1 => Some(frink_metal::dq_mv::launch_q4_1_matvec),
        QuantKind::Q5_1 => Some(frink_metal::dq_mv::launch_q5_1_matvec),
        QuantKind::Tq1_0 => Some(frink_metal::dq_mv::launch_tq1_0_matvec),
        _ => None,
    }
}

/// The per-kind CUDA launch table, split out of
/// [`BackendDispatch::launch_matvec`] for the same reason
/// [`metal_matvec_launch`] was: so
/// [`BackendDispatch::has_launch`] can check it against
/// [`Cuda::matvec_kernel`] for EVERY kind, without a GPU. It was inline
/// in `launch_matvec` and therefore had no guard at all — the hole that
/// cost Metal a Q5_0 decode path.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn cuda_matvec_launch(kind: QuantKind) -> Option<CudaMatvecLaunchFn> {
    match kind {
        QuantKind::Q8_0 => Some(frink_cuda::gpu::launch_q8_0_matvec),
        QuantKind::Q4_0 => Some(frink_cuda::gpu::launch_q4_0_matvec),
        QuantKind::Q5_0 => Some(frink_cuda::gpu::launch_q5_0_matvec),
        QuantKind::Q2K => Some(frink_cuda::gpu::launch_q2_k_matvec),
        QuantKind::Q3K => Some(frink_cuda::gpu::launch_q3_k_matvec),
        QuantKind::Q4K => Some(frink_cuda::gpu::launch_q4_k_matvec),
        QuantKind::Q5K => Some(frink_cuda::gpu::launch_q5_k_matvec),
        QuantKind::Q6K => Some(frink_cuda::gpu::launch_q6_k_matvec),
        QuantKind::IQ4NL => Some(frink_cuda::gpu::launch_iq4_nl_matvec),
        QuantKind::IQ4XS => Some(frink_cuda::gpu::launch_iq4_xs_matvec),
        QuantKind::Mxfp4Gguf => Some(frink_cuda::gpu::launch_mxfp4_matvec),
        QuantKind::Q4_1 => Some(frink_cuda::gpu::launch_q4_1_matvec),
        QuantKind::Q5_1 => Some(frink_cuda::gpu::launch_q5_1_matvec),
        QuantKind::Tq1_0 => Some(frink_cuda::gpu::launch_tq1_0_matvec),
        QuantKind::Ptq1_0 => Some(frink_cuda::gpu::launch_ptq1_0_matvec),
        QuantKind::IQ2XXS => Some(frink_cuda::gpu::launch_iq2_xxs_matvec),
        QuantKind::IQ2XS => Some(frink_cuda::gpu::launch_iq2_xs_matvec),
        QuantKind::IQ2S => Some(frink_cuda::gpu::launch_iq2_s_matvec),
        QuantKind::IQ3XXS => Some(frink_cuda::gpu::launch_iq3_xxs_matvec),
        QuantKind::IQ3S => Some(frink_cuda::gpu::launch_iq3_s_matvec),
        QuantKind::IQ1S => Some(frink_cuda::gpu::launch_iq1_s_matvec),
        QuantKind::IQ1M => Some(frink_cuda::gpu::launch_iq1_m_matvec),
        _ => None,
    }
}

/// The per-kind Vulkan launch table. The guard test keeps it equal to
/// the claims: adding a kind to [`Vulkan::matvec_kernel`] without a
/// launch here fails
/// `every_kind_a_compiled_backend_claims_can_actually_be_launched`.
#[cfg(feature = "vulkan")]
fn vulkan_matvec_launch(kind: QuantKind) -> Option<VulkanMatvecLaunchFn> {
    use frink_vulkan::dispatch as d;
    match kind {
        QuantKind::Q8_0 => Some(d::q8_0_matvec),
        QuantKind::Q4_0 => Some(d::q4_0_matvec),
        QuantKind::Q4K => Some(d::q4_k_matvec),
        QuantKind::Q5K => Some(d::q5_k_matvec),
        QuantKind::Q6K => Some(d::q6_k_matvec),
        QuantKind::Q4_1 => Some(d::q4_1_matvec),
        QuantKind::Q5_0 => Some(d::q5_0_matvec),
        QuantKind::Q5_1 => Some(d::q5_1_matvec),
        QuantKind::Q2K => Some(d::q2_k_matvec),
        QuantKind::Q3K => Some(d::q3_k_matvec),
        QuantKind::IQ4NL => Some(d::iq4_nl_matvec),
        QuantKind::IQ4XS => Some(d::iq4_xs_matvec),
        QuantKind::Mxfp4Gguf => Some(d::mxfp4_matvec),
        QuantKind::Tq1_0 => Some(d::tq1_0_matvec),
        QuantKind::Ptq1_0 => Some(d::ptq1_0_matvec),
        QuantKind::IQ2XXS => Some(d::iq2_xxs_matvec),
        QuantKind::IQ2XS => Some(d::iq2_xs_matvec),
        QuantKind::IQ2S => Some(d::iq2_s_matvec),
        QuantKind::IQ3XXS => Some(d::iq3_xxs_matvec),
        QuantKind::IQ3S => Some(d::iq3_s_matvec),
        QuantKind::IQ1S => Some(d::iq1_s_matvec),
        QuantKind::IQ1M => Some(d::iq1_m_matvec),
        _ => None,
    }
}

/// The Metal backend (`frink-metal`).
pub struct Metal;

/// The CUDA backend (`frink-cuda`).
pub struct Cuda;

/// The Vulkan backend (`frink-vulkan`): decode matvecs only.
///
/// Began as the `vulkan-beachhead` GO/NO-GO slice
/// (`bc5074aa:docs/plans/archive/vulkan-beachhead-verdict.md`); now one GLSL matvec per
/// kind in `frink_vulkan::shaders`, with resident weights and cached
/// pipelines (`frink_vulkan::runtime`), each shader checked against its
/// `frink_quant` scalar twin on a real device. Deliberately no more:
///
/// - **Only the kinds with a shader.** [`Vulkan::matvec_kernel`] reads
///   the shader table; every other kind reports no kernel, which is the
///   honest answer and is what makes the registry say "NO KERNEL …
///   falls back to CPU apply_cpu" instead of quietly running slow.
/// - **A GEMM for exactly the matvec kinds.** The GEMM is the matvec
///   shader over a grid whose depth is the batch
///   (`frink_vulkan::runtime::Runtime::gemm`), so
///   [`Vulkan::gemm_supported`] is [`Vulkan::matvec_kernel`] and the two
///   cannot part. `apply_batch_with_acts` sends a batch there through
///   [`vulkan_gemm`].
/// - **Opt-in.** The host runs everything between matvecs, so a token
///   pays a queue round trip per submission (Q/K/V and gate/up share
///   one, [`vulkan_matvec_many`]); [`Vulkan::dense_enabled`] says why
///   that keeps `FRINK_VULKAN` unset meaning off.
pub struct Vulkan;

impl BackendCaps for Metal {
    const ID: Backend = Backend::Metal;
    const NAME: &'static str = "Metal";
    /// `apply_gpu_batch` re-reads the whole weight matrix once per
    /// position, on the GPU. Still Metal, still the 13.7x shape.
    const GEMM_FALLBACK: &'static str = "Metal N x matvec batch";

    /// As the kernel name [`frink_metal::gpu::matvec_launch_meta`]
    /// resolves.
    ///
    /// This is the single source of truth for that question. It is *not*
    /// `#[cfg(feature = "metal")]`-gated deliberately: the table is a
    /// property of the kernel set, and gating it would make it
    /// untestable on the builds that run `cargo test --workspace`.
    ///
    /// Duplicating this list is how IQ4_XS batched prefill silently ran
    /// on the CPU — `metal_kind_supported` and `apply_gpu_batch`'s kind
    /// table disagreed by exactly one entry, and the only symptom was a
    /// benchmark row 13.7x behind. Every Metal-kind question now routes
    /// through here.
    fn matvec_kernel(kind: QuantKind) -> Option<&'static str> {
        match kind {
            QuantKind::Q8_0
            | QuantKind::Q4_0
            | QuantKind::Q5_0
            | QuantKind::Q4K
            | QuantKind::Q5K
            | QuantKind::Q6K
            | QuantKind::IQ4XS
            | QuantKind::Ptq1_0
            | QuantKind::Q2K
            | QuantKind::Q3K
            | QuantKind::IQ4NL
            | QuantKind::Mxfp4Gguf
            | QuantKind::IQ2XXS
            | QuantKind::IQ2XS
            | QuantKind::IQ2S
            | QuantKind::IQ3XXS
            | QuantKind::IQ3S
            | QuantKind::IQ1S
            | QuantKind::IQ1M
            | QuantKind::Q4_1
            | QuantKind::Q5_1
            | QuantKind::Tq1_0 => Some(kind.name()),
            _ => None,
        }
    }

    /// The `*_mul_mm_sg` simdgroup GEMMs.
    ///
    /// The invariant that this set equals [`Metal::matvec_kernel`]'s is
    /// asserted by a test, so adding a matvec kernel without a GEMM
    /// fails the suite instead of a benchmark.
    fn gemm_supported(kind: QuantKind) -> bool {
        // Q5_0 JOINED 2026-09-01, and the two-year-old comment this
        // replaced named the exact condition: "the honest close is a
        // `q5_0_matvec` plus a Q5_0 row in the bench suite, not a sixth
        // entry in this list."
        //
        // The matvec now exists (`Q5_0_MATVEC_KERNEL_SRC`), so the split
        // this list was protecting against is gone: Q5_0 was already
        // getting GPU prefill through `mul_mm_sg_launch` and `mapped_sg`,
        // which never consulted this table, while every decode step fell
        // back to the CPU for want of the matvec. That is the mixed
        // CPU/GPU path the old comment feared, and it was live rather
        // than hypothetical.
        //
        // The bench row is still owed: there is no Q5_0 checkpoint in
        // `benchmarks/suite.json`, so this path is
        // CORRECT-BY-CONSTRUCTION and UNMEASURED.
        // `Llama-3.2-1B-Instruct-Q5_K_M` is Q5_K, not Q5_0.
        matches!(
            kind,
            QuantKind::Q8_0
                | QuantKind::Q4_0
                | QuantKind::Q5_0
                | QuantKind::Q4K
                | QuantKind::Q5K
                | QuantKind::Q6K
                | QuantKind::IQ4XS
                | QuantKind::Ptq1_0
                | QuantKind::Q2K
                | QuantKind::Q3K
                | QuantKind::IQ4NL
                | QuantKind::Mxfp4Gguf
                | QuantKind::IQ2XXS
                | QuantKind::IQ2XS
                | QuantKind::IQ2S
                | QuantKind::IQ3XXS
                | QuantKind::IQ3S
                | QuantKind::IQ1S
                | QuantKind::IQ1M
                | QuantKind::Q4_1
                | QuantKind::Q5_1
                | QuantKind::Tq1_0
        )
    }
}

impl BackendCaps for Cuda {
    const ID: Backend = Backend::Cuda;
    const NAME: &'static str = "CUDA";
    /// `apply_batch_with_acts` decomposes a CUDA prefill into one
    /// matvec per position for every kind off [`Cuda::gemm_supported`].
    const GEMM_FALLBACK: &'static str = "CUDA per-position matvec";

    /// The decode path, and the arm that has actually run on a GPU --
    /// for six of its nine kinds.
    ///
    /// **DERIVED from `frink_cuda::matvec_kinds::KINDS`, not restated.**
    /// That table is compiled on every build (it is CUDA C text and
    /// three strings per row; nothing in it needs `cudarc`), and
    /// `frink-cuda` is an unconditional dependency for exactly this
    /// reason. The set used to be written out here as a `matches!` and
    /// checked against the kernel table by a test that only ran under
    /// `--features cuda`; over-claiming there sends a decode to an
    /// NVRTC module that does not exist, and under-claiming leaves a
    /// kernel nothing ever calls. Both have happened.
    ///
    /// The name is returned only to share
    /// [`BackendCaps::matvec_kernel`]'s shape with Metal; nothing on the
    /// CUDA path reads it, because `frink-cuda`'s launchers are named
    /// functions rather than entries in a string-keyed table.
    fn matvec_kernel(kind: QuantKind) -> Option<&'static str> {
        frink_cuda::matvec_kinds::kind_by_name(kind.name()).map(|_| kind.name())
    }

    /// The `mul_mm` prefill path.
    ///
    /// **DERIVED from `frink_cuda::mul_mm::KINDS`**, for the same
    /// reason and by the same mechanism as [`Cuda::matvec_kernel`]
    /// above. It equals that set, and
    /// `the_matvec_table_and_the_mul_mm_table_name_the_same_kinds` in
    /// `frink-cuda` is what keeps it equal -- a kind with one kernel
    /// and not the other splits a forward pass across two devices.
    ///
    /// It did not until 2026-09-04: only Q8_0 and Q4_0 had a
    /// matrix-matrix product, so a K-quant prefill decomposed into one
    /// matvec launch per position. Measured on a GTX 1080, that cost
    /// Llama-3.2-3B Q4_K_M 4.88 tok/s of pp512 against llama.cpp's
    /// 1586.80, a 325x gap on the most common quantization in
    /// circulation (#131). IQ4_XS is still absent: it is a codebook
    /// lookup rather than an affine dequant.
    ///
    /// Q5_0 joined on 2026-09-05, matvec and GEMM together, because
    /// `a_cuda_kind_with_a_matvec_also_has_a_gemm` makes half of it
    /// fail the suite -- and because half of it is the shape that cost
    /// Metal a Q5_0 decode path: GPU prefill with every decode step on
    /// the host.
    ///
    /// IQ4_NL, IQ4_XS and MXFP4 joined on 2026-09-09, matvec and GEMM
    /// together. They are CODEBOOK formats: the stored 4-bit code is an
    /// index into a sixteen-entry table, not a magnitude, so the kernel
    /// carries that table in `__constant__` memory. gpt-oss ships
    /// MXFP4 and no GPU backend had it at all, so every expert decoded
    /// on the host with the device idle.
    ///
    /// **UNRUN ON HARDWARE.** The kernel is checked against a scalar
    /// twin and by executing the emitted CUDA C on the host, and has
    /// never executed on a GPU. See `crates/frink-cuda/src/mul_mm.rs`.
    fn gemm_supported(kind: QuantKind) -> bool {
        frink_cuda::mul_mm::kind_by_name(kind.name()).is_some()
    }
}

impl BackendCaps for Vulkan {
    const ID: Backend = Backend::Vulkan;
    const NAME: &'static str = "Vulkan";
    /// A kind with no shader, or a launch that failed, is a host batch:
    /// there is no per-position Vulkan arm to degrade to.
    const GEMM_FALLBACK: &'static str = crate::kernel_registry::host_fallback::BATCH;

    /// The kinds with a shader in `frink_vulkan::shaders`: the K-quants,
    /// the legacy 32-value kinds, the IQ kinds, MXFP4, TQ1_0 and PTQ1_0:
    /// every weight kind, each run against its `frink_quant` scalar twin
    /// on a real device.
    ///
    /// Everything else must report `None` rather than something
    /// plausible. A capability table that over-claims is how a kind ends
    /// up "supported" with no kernel behind it, which this repo has now
    /// paid for twice (IQ4_XS prefill, Q5_0 decode). The guard test
    /// checks this against [`vulkan_matvec_launch`] for all 23 kinds.
    fn matvec_kernel(kind: QuantKind) -> Option<&'static str> {
        frink_vulkan::shaders::matvec_shader(kind.name()).map(|s| s.kind)
    }

    /// Exactly the matvec kinds: the GEMM is each kind's matvec shader
    /// dispatched over the batch, so a kind has both or neither.
    fn gemm_supported(kind: QuantKind) -> bool {
        Self::matvec_kernel(kind).is_some()
    }
}

/// The `FRINK_METAL` / `FRINK_CUDA` grammar, which was written out
/// twice in bodies that were byte-identical apart from the alias:
///
/// - `0|false|off|cpu` — force CPU
/// - `1|true|on|<alias>` — force this backend
/// - unset / anything else — whatever `probe` says
///
/// `probe` is only called when the environment did not decide, which is
/// what keeps a forced-off build from opening a device.
///
/// Compiled when a backend needs it, and under `test` so the grammar
/// stays checked on the CPU-only builds that run `cargo test`.
#[cfg(any(
    feature = "metal",
    any(feature = "cuda", feature = "rocm"),
    feature = "vulkan",
    test
))]
fn env_or_probe(value: Option<&str>, on_alias: &str, probe: impl FnOnce() -> bool) -> bool {
    match value {
        Some("0") | Some("false") | Some("off") | Some("cpu") => false,
        Some("1") | Some("true") | Some("on") => true,
        Some(v) if v == on_alias => true,
        _ => probe(),
    }
}

/// A `frink_metal::gpu::launch_*_matvec` function pointer's signature
/// (`weights`/`x` borrowed; row block count is derived inside
/// `frink_metal::gpu`).
#[cfg(feature = "metal")]
type MetalMatvecLaunchFn =
    fn(&[u8], &[f32], usize, usize) -> Result<Vec<f32>, frink_metal::gpu::MetalError>;

/// A `frink_cuda::gpu::launch_*_matvec` function pointer's signature
/// (all five real kernels share it exactly).
#[cfg(any(feature = "cuda", feature = "rocm"))]
type CudaMatvecLaunchFn =
    fn(&[u8], &[f32], usize, usize, usize) -> Result<Vec<f32>, frink_cuda::gpu::CudaError>;

/// A `frink_vulkan::dispatch` matvec's signature. Same five arguments
/// as [`CudaMatvecLaunchFn`] -- `frink-vulkan` was written to this
/// list on purpose -- plus the [`frink_vulkan::runtime::Runtime`] in
/// front (its cached pipelines and resident weights), because Vulkan
/// keeps no process-global device inside its own crate the way
/// `frink_metal::gpu` and `frink_cuda::gpu` do. [`vulkan_runtime`] is
/// that global, and it lives here.
/// Values per block for a Vulkan-launched kind, read from the shader
/// table rather than written out, so a K-quant (256 per block) is not
/// checked against Q8_0's 32 and refused into a silent CPU fallback.
/// `None` for a kind with no shader, which has no launch either.
#[cfg(feature = "vulkan")]
fn vulkan_block_elems(kind: QuantKind) -> Option<usize> {
    frink_vulkan::shaders::matvec_shader(kind.name()).map(|s| s.block_elems)
}

#[cfg(feature = "vulkan")]
type VulkanMatvecLaunchFn = fn(
    &mut frink_vulkan::runtime::Runtime,
    &[u8],
    &[f32],
    usize,
    usize,
    usize,
) -> Result<Vec<f32>, frink_vulkan::device::VulkanError>;

#[cfg(feature = "metal")]
impl BackendDispatch for Metal {
    const MATVEC_FALLBACK: &'static str = "falling back to CPU";

    fn has_launch(kind: QuantKind) -> bool {
        metal_matvec_launch(kind).is_some()
    }

    fn dense_enabled() -> bool {
        // Before the cell: a host pin holds whatever was decided first.
        if super::host_pin::host_backend_pinned() {
            return false;
        }
        use std::sync::OnceLock;
        // A `static` inside a generic function is shared across every
        // monomorphization, so this cache cannot be hoisted into a
        // default trait method: each backend needs its own cell.
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            let v = std::env::var("FRINK_METAL").ok();
            env_or_probe(v.as_deref(), "metal", || {
                frink_metal::gpu::probe().is_some()
            })
        })
    }

    fn launch_matvec(
        kind: QuantKind,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        row_bytes: usize,
    ) -> Option<Result<Vec<f32>, BackendError>> {
        let launch = metal_matvec_launch(kind);
        // This table and `Metal::matvec_kernel` answer the same question
        // and must never diverge; when they did, IQ4_XS prefill silently
        // moved to the CPU. They CANNOT be one table -- the names are
        // needed on builds where `frink-metal` is not a dependency and
        // these function pointers do not exist -- so the agreement stays
        // asserted rather than structural.
        debug_assert_eq!(
            launch.is_some(),
            Self::matvec_kernel(kind).is_some(),
            "apply_gpu's Metal launch table disagrees with metal_matvec_kind_name for {:?}",
            kind
        );
        let launch = launch?;
        Some(launch(weights, x, rows, row_bytes).map_err(BackendError::new))
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl BackendDispatch for Cuda {
    const MATVEC_FALLBACK: &'static str = "trying next backend / CPU";

    fn has_launch(kind: QuantKind) -> bool {
        cuda_matvec_launch(kind).is_some()
    }

    fn dense_enabled() -> bool {
        // Before the cell: a host pin holds whatever was decided first.
        if super::host_pin::host_backend_pinned() {
            return false;
        }
        use std::sync::OnceLock;
        // See the note on `Metal::dense_enabled` for why this cell is
        // not shared through a default method.
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            let v = std::env::var("FRINK_CUDA").ok();
            env_or_probe(v.as_deref(), "cuda", || frink_cuda::gpu::probe().is_some())
        })
    }

    fn launch_matvec(
        kind: QuantKind,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        row_bytes: usize,
    ) -> Option<Result<Vec<f32>, BackendError>> {
        let launch = cuda_matvec_launch(kind)?;

        // `FRINK_CUDA=0` must mean the CPU, and a build with the
        // `cuda` feature on a host with no driver must fall back, not
        // die. Neither was true here until 2026-09-09.
        //
        // `Vulkan::launch_matvec` has carried this guard since it
        // landed, and its comment said Metal and CUDA did not need one
        // because "their launchers no-op into an error when their
        // device is absent". That is true of Metal. It is NOT true of
        // CUDA: `cudarc` resolves `libcuda` through a lazily loaded
        // symbol table and PANICS (`cudarc-0.11.9/src/lib.rs:98`,
        // "Unable to dynamically load the cuda shared library") rather
        // than returning an error, so the `Result` this arm is written
        // around never gets a chance to be `Err`. A panic in a rayon
        // worker is not a fallback.
        //
        // It was latent rather than harmless: any quantized matvec on
        // such a build aborted the process. Nothing in the suite
        // reached it because the one test that dispatches a real kind
        // through here is `#[ignore]`d, and the test that dispatches an
        // unsupported one picked a kind that returned `None` above --
        // until Q2_K gained a kernel and stopped being unsupported.
        //
        // `dense_enabled()` is a `OnceLock` over a probe that catches
        // its own panics, so this costs one atomic load after the first
        // call.
        if !Self::dense_enabled() {
            return None;
        }

        // Derived here rather than at the seam: `block_bytes_for_kind`
        // is `unreachable!()` outside the CUDA-dispatchable kinds, and
        // reaching it is gated on the match above having named one.
        let n_blocks_per_row =
            row_bytes / crate::weight_matrix::WeightMatrix::block_bytes_for_kind(kind);
        Some(launch(weights, x, rows, row_bytes, n_blocks_per_row).map_err(BackendError::new))
    }
}

/// The process-wide Vulkan runtime, opened at most once.
///
/// `frink_metal::gpu` and `frink_cuda::gpu` each keep their device
/// inside their own crate, so their launch functions take no context.
/// `frink-vulkan` hands its [`frink_vulkan::runtime::Runtime`] to the
/// caller instead, so its tests can open and drop their own; the
/// process's one lives here, on the seam's side of the boundary.
///
/// `Mutex`: a `vk::Queue` must be externally synchronized, the runtime
/// reuses one command buffer and descriptor set, and `apply_gpu` is
/// called from rayon workers. Each matvec waits for its own result, so
/// serializing them costs nothing the device would have overlapped.
///
/// `None` means the device could not be opened. That is reported once,
/// here, rather than once per matvec.
#[cfg(feature = "vulkan")]
pub fn vulkan_runtime() -> Option<&'static std::sync::Mutex<frink_vulkan::runtime::Runtime>> {
    use std::sync::{Mutex, OnceLock};
    static RT: OnceLock<Option<Mutex<frink_vulkan::runtime::Runtime>>> = OnceLock::new();
    RT.get_or_init(|| match frink_vulkan::runtime::Runtime::new() {
        Ok(rt) => Some(Mutex::new(rt)),
        Err(e) => {
            eprintln!(
                "frink: Vulkan device unavailable, {}: {e}",
                Vulkan::MATVEC_FALLBACK
            );
            None
        }
    })
    .as_ref()
}

#[cfg(feature = "vulkan")]
impl BackendDispatch for Vulkan {
    /// Last in [`gpu_backend_table`], so there is nothing after it.
    const MATVEC_FALLBACK: &'static str = "falling back to CPU";

    fn has_launch(kind: QuantKind) -> bool {
        vulkan_matvec_launch(kind).is_some()
    }

    fn dense_enabled() -> bool {
        // Before the cell: a host pin holds whatever was decided first.
        if super::host_pin::host_backend_pinned() {
            return false;
        }
        use std::sync::OnceLock;
        // See the note on `Metal::dense_enabled` for why this cell is
        // not shared through a default method.
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            // OPT-IN: unset is off, not "probe". Weights are resident,
            // pipelines cached, and Q/K/V and gate/up share a submission
            // (`frink_vulkan::runtime`), but the host still runs norms,
            // RoPE and attention between submissions, so a token pays
            // about four queue round trips per layer and a decode that
            // reaches Vulkan is slower than the CPU it replaced
            // (Llama-3.2-1B Q4_K_M on the M2 Pro: 30 tok/s against 113,
            // one laptop run). A device that merely exists must not
            // select that. `FRINK_VULKAN=1` does, until a layer runs on
            // the device (#409).
            match std::env::var("FRINK_VULKAN").ok() {
                None => false,
                Some(v) => env_or_probe(Some(v.as_str()), "vulkan", || {
                    frink_vulkan::device::probe().is_ok()
                }),
            }
        })
    }

    fn launch_matvec(
        kind: QuantKind,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        row_bytes: usize,
    ) -> Option<Result<Vec<f32>, BackendError>> {
        let launch = vulkan_matvec_launch(kind)?;

        // Unlike Metal, whose launcher no-ops into an error when its
        // device is absent, `frink-vulkan` has no global to consult --
        // so the env grammar is honoured here or not at all. (CUDA was
        // in this sentence too, and should not have been: see
        // `Cuda::launch_matvec`, which now carries the same guard.)
        // `FRINK_VULKAN=0` must mean the CPU, not "open a device
        // anyway". Returning `None` (rather than an error) is right:
        // "this backend is not running here" is the same answer as "no
        // kernel", and both mean try the next backend.
        if !Self::dense_enabled() {
            return None;
        }
        let rt = vulkan_runtime()?;

        // `frink_vulkan::dispatch::q8_0_matvec` asserts its shape
        // invariants, which is right for a test-driven beachhead and
        // wrong for a dispatch path: a panic in a rayon worker is not a
        // fallback. Checked here so a mismatch is an error the caller
        // logs and recovers from.
        let block_bytes = crate::weight_matrix::WeightMatrix::block_bytes_for_kind(kind);
        let n_blocks_per_row = row_bytes / block_bytes;
        if weights.len() != rows * row_bytes
            || row_bytes != n_blocks_per_row * block_bytes
            || Some(x.len()) != vulkan_block_elems(kind).map(|e| n_blocks_per_row * e)
            || rows == 0
            || n_blocks_per_row == 0
        {
            return Some(Err(BackendError::new(format!(
                "Vulkan {} matvec shape rejected: {} weight bytes, {} activations, \
                 rows={rows} row_bytes={row_bytes}",
                kind.name(),
                weights.len(),
                x.len(),
            ))));
        }

        let mut guard = match rt.lock() {
            Ok(g) => g,
            // A poisoned mutex means another thread panicked mid-
            // dispatch; the device may be mid-submission, so refuse
            // rather than reuse it.
            Err(_) => {
                return Some(Err(BackendError::new(
                    "Vulkan runtime poisoned by an earlier panic",
                )))
            }
        };
        Some(
            launch(&mut guard, weights, x, rows, row_bytes, n_blocks_per_row)
                .map_err(BackendError::new),
        )
    }
}

/// Several quantized matrices of one activation through ONE Vulkan
/// submission (`frink_vulkan::runtime::Runtime::matvec_many`): the
/// Vulkan arm of `WeightMatrix::apply_gpu_multi`. `None` when Vulkan is
/// off or absent, a matrix is not plain quantized (a fold or adapter is
/// unwrapped by the caller first), a kind has no shader, or the launch
/// fails, which is logged; the caller then runs them one by one.
#[cfg(feature = "vulkan")]
pub(crate) fn vulkan_matvec_many(
    mats: &[&crate::weight_matrix::WeightMatrix],
    x: &[f32],
) -> Option<Vec<Vec<f32>>> {
    if !Vulkan::dense_enabled() || mats.len() > frink_vulkan::runtime::MAX_FUSED {
        return None;
    }
    let mut jobs = Vec::with_capacity(mats.len());
    for m in mats {
        jobs.push(m.vulkan_matvec_job()?);
    }
    let rt = vulkan_runtime()?;
    let mut guard = rt.lock().ok()?;
    match guard.matvec_many(&jobs, x) {
        Ok(outs) => Some(outs),
        Err(e) => {
            eprintln!(
                "frink: Vulkan fused matvec failed, {}: {e}",
                Vulkan::MATVEC_FALLBACK
            );
            None
        }
    }
}

/// The Vulkan arm of `WeightMatrix::apply_batch_with_acts`: `x_batch`
/// (`[batch][cols]`) through one quantized matrix as one dispatch,
/// answering `[batch][rows]`. `None` when Vulkan is off or absent, the
/// matrix is not plain quantized bytes of a kind with a shader, or the
/// launch fails, which is logged; the caller then runs the host batch.
#[cfg(feature = "vulkan")]
pub(crate) fn vulkan_gemm(
    m: &crate::weight_matrix::WeightMatrix,
    x_batch: &[f32],
    batch: usize,
) -> Option<Vec<f32>> {
    if !Vulkan::dense_enabled() {
        return None;
    }
    let job = m.vulkan_matvec_job()?;
    let rt = vulkan_runtime()?;
    let mut guard = rt.lock().ok()?;
    match guard.gemm(job, x_batch, batch) {
        Ok(out) => Some(out),
        Err(e) => {
            eprintln!("frink: Vulkan GEMM failed, {}: {e}", Vulkan::GEMM_FALLBACK);
            None
        }
    }
}

/// The Vulkan arm of `WeightMatrix::apply_gpu_dense_ffn_swiglu`: gate,
/// up, SwiGLU and down in one submission (`Runtime::dense_ffn_swiglu`).
/// `None`, for the caller's split path, under the same conditions as
/// [`vulkan_matvec_many`]: Vulkan off, a matrix that is not plain
/// quantized (a fold or an adapter is arithmetic the shaders do not do),
/// a kind with no shader, or a failed launch, which is logged.
#[cfg(feature = "vulkan")]
pub(crate) fn vulkan_dense_ffn_swiglu(
    gate: &crate::weight_matrix::WeightMatrix,
    up: &crate::weight_matrix::WeightMatrix,
    down: &crate::weight_matrix::WeightMatrix,
    x: &[f32],
) -> Option<Vec<f32>> {
    if !Vulkan::dense_enabled() {
        return None;
    }
    let (g, u, d) = (
        gate.vulkan_matvec_job()?,
        up.vulkan_matvec_job()?,
        down.vulkan_matvec_job()?,
    );
    let rt = vulkan_runtime()?;
    let mut guard = rt.lock().ok()?;
    match guard.dense_ffn_swiglu(g, u, d, x) {
        Ok(out) => Some(out),
        Err(e) => {
            eprintln!(
                "frink: Vulkan dense FFN failed, {}: {e}",
                Vulkan::MATVEC_FALLBACK
            );
            None
        }
    }
}

#[cfg(feature = "vulkan")]
impl crate::weight_matrix::WeightMatrix {
    /// This matrix as a Vulkan matvec, or `None` when it is not plain
    /// quantized bytes of a kind with a shader. A fold or an adapter is
    /// arithmetic the shaders do not do; the caller unwraps it or takes
    /// the host path. The ONE mapping from a weight to a Vulkan launch,
    /// so the matvecs, the fused FFN and the decode stack cannot
    /// disagree about which kinds the device serves.
    pub fn vulkan_matvec_job(&self) -> Option<frink_vulkan::runtime::MatvecJob<'_>> {
        let crate::weight_matrix::WeightMatrix::Quantized {
            data, rows, kind, ..
        } = self
        else {
            return None;
        };
        // The claim table, so no path can launch a kind the seam reports
        // as having no kernel.
        Vulkan::matvec_kernel(*kind)?;
        Some(frink_vulkan::runtime::MatvecJob {
            shader: frink_vulkan::shaders::matvec_shader(kind.name())?,
            weights: data.as_slice(),
            rows: *rows,
        })
    }

    /// [`Self::vulkan_matvec_job`], and an F32 (or widened BF16) matrix
    /// too: the decode
    /// stack's operands. F32 is served there and nowhere else. The
    /// matvec offload (`apply`, `apply_three`, the fused FFN) keeps to
    /// the quantized kinds the kernel matrix lists, so turning Vulkan on
    /// does not move an F32 projection that ran on the host before.
    pub fn vulkan_stack_job(&self) -> Option<frink_vulkan::runtime::MatvecJob<'_>> {
        if let Some(t) = self.f32_rows() {
            // SAFETY: an f32 slice is 4 initialised bytes per value,
            // borrowed for as long as `self` is.
            let bytes = unsafe {
                std::slice::from_raw_parts(t.data.as_ptr().cast::<u8>(), t.data.len() * 4)
            };
            return Some(frink_vulkan::runtime::MatvecJob {
                shader: frink_vulkan::shaders::matvec_shader("F32")?,
                weights: bytes,
                rows: t.rows(),
            });
        }
        self.vulkan_matvec_job()
    }
}

/// **The** backend table: one row per GPU backend, in dispatch
/// precedence order — CUDA first, then Metal, then Vulkan, then the CPU
/// fallthrough the caller supplies.
///
/// Vulkan is last on purpose. On the only machine that can run all
/// three it reaches the GPU through MoltenVK, i.e. through Metal, and
/// it has one kernel; a native backend must win over a translation
/// layer wrapping it.
///
/// Each row is `(enum variant, feature / registry name, second feature,
/// seam type)`. The second feature also compiles the backend: `rocm`
/// builds the CUDA row, because ROCm is `frink-cuda`'s stack compiled
/// for HIP (as ggml-hip is ggml-cuda), and the kernel registry reports
/// it as `cuda`; for the others it repeats the first.
/// The three are the same string in three grammars, and that is exactly
/// why they are written once: the cargo feature, the
/// [`crate::kernel_registry::Backend`] variant and the type were three
/// hand-kept lists, and "two structures that must agree about one
/// thing" is the dominant bug shape in this repo.
///
/// It expands `$mac!` ONCE with every row, so a consumer can build a
/// single item (an `enum`) from it and not just a sequence of
/// statements. `$extra` is passed through in brackets ahead of the rows
/// so a consumer that needs its own callback — [`with_gpu_backends`] —
/// can forward one without re-listing the table.
macro_rules! gpu_backend_table {
    ($mac:path $(, $extra:tt)*) => {
        $mac! {
            [$($extra),*]
            (Cuda, "cuda", "rocm", Cuda),
            (Metal, "metal", "metal", Metal),
            (Vulkan, "vulkan", "vulkan", Vulkan),
        }
    };
}
pub(crate) use gpu_backend_table;

/// Expands `$mac!(Backend)` once per **compiled-in** backend, in
/// [`gpu_backend_table`] order.
///
/// This exists because the order was hand-copied at every dispatch site
/// and in `active_backend`, and a macro is the only way to keep static
/// dispatch, per-backend `#[cfg]`, and one written-down order at the
/// same time. A third backend is one line in the table, not here.
///
/// `$mac` must tolerate being expanded zero times: on a CPU-only build
/// this produces nothing, so define it `#[allow(unused_macros)]`.
macro_rules! with_gpu_backends {
    ($mac:ident) => {
        $crate::weight_matrix::gpu_backend::gpu_backend_table!(
            $crate::weight_matrix::gpu_backend::gpu_backend_dispatch_rows,
            $mac
        );
    };
}
pub(crate) use with_gpu_backends;

/// [`with_gpu_backends`]'s row expander. The `#[cfg(feature = …)]` is
/// built from the table's own name column, so a backend cannot be in
/// the list under one feature and gated on another.
macro_rules! gpu_backend_dispatch_rows {
    ([$mac:ident] $(($variant:ident, $feature:literal, $also:literal, $ty:ident)),* $(,)?) => {
        $(
            #[cfg(any(feature = $feature, feature = $also))]
            $mac!($crate::weight_matrix::gpu_backend::$ty);
        )*
    };
}
pub(crate) use gpu_backend_dispatch_rows;

/// Expands `$mac!(Backend)` once per backend **whether or not it is
/// compiled in**, in [`gpu_backend_table`] order.
///
/// The ungated twin of [`with_gpu_backends`], and the reason
/// [`BackendCaps`] is ungated: `probe_kernels_for` has to answer "what
/// would Metal resolve for this kind" on a build with no Metal, which
/// is the only way the kernel-coverage tests run under a plain
/// `cargo test`. A consumer of this must therefore stay inside
/// [`BackendCaps`] — [`BackendDispatch`] does not exist for a backend
/// whose feature is off.
///
/// Never expands zero times, so `$mac` needs no `unused_macros` cover.
macro_rules! with_gpu_backend_caps {
    ($mac:ident) => {
        $crate::weight_matrix::gpu_backend::gpu_backend_table!(
            $crate::weight_matrix::gpu_backend::gpu_backend_caps_rows,
            $mac
        );
    };
}
pub(crate) use with_gpu_backend_caps;

/// [`with_gpu_backend_caps`]'s row expander.
macro_rules! gpu_backend_caps_rows {
    ([$mac:ident] $(($variant:ident, $feature:literal, $also:literal, $ty:ident)),* $(,)?) => {
        $(
            $mac!($crate::weight_matrix::gpu_backend::$ty);
        )*
    };
}
pub(crate) use gpu_backend_caps_rows;

#[cfg(test)]
mod tests;
