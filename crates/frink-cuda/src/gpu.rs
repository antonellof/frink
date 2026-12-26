//! CUDA execution path via `cudarc` 0.11.9 (pinned to this version
//! because newer `cudarc`/`libloading` releases require a rustc newer
//! than the 1.75 available in an earlier development environment for
//! this project -- see Cargo.toml's comment). Uses dynamic loading so
//! this compiles without a CUDA toolkit installed.
//!
//! # Verified on real GPU hardware
//!
//! Five of the six matvec kernels (`launch_q8_0_matvec`,
//! `launch_q4_0_matvec`, `launch_q4_k_matvec`, `launch_q5_k_matvec`,
//! `launch_q6_k_matvec`) have
//! been compiled by NVRTC and executed on real NVIDIA GPUs (RTX 3060s,
//! rented on vast.ai), with their output cross-checked against
//! `frink_quant`'s scalar reference for real, non-trivial quantized test
//! data -- not just "the launch didn't error." Run this verification
//! yourself with:
//!   cargo test -p frink-cuda --features cuda -- --ignored
//!
//! Real bugs caught and fixed by actually running this on hardware
//! (none were visible from reading the code):
//! - The Q4_0 test's own fixture-generation code built one 18-byte Q4_0
//!   block per row regardless of the test's `cols` value, so for a
//!   64-column test matrix (2 blocks/row) the weight buffer ended up
//!   half the size the test's own indexing expected -- an out-of-bounds
//!   panic in the test harness itself, not the kernel.
//! - Q4_K/Q5_K/Q6_K failed a fixed absolute tolerance (`1e-2`) against
//!   reference values in the 1e7-1e8 range (small, single-digit-to-tens
//!   diffs) -- root-caused against llama.cpp's real CUDA K-quant kernel
//!   design (integer `dp4a` dot product, converting to float only once
//!   per block, specifically to avoid GPU/CPU float non-associativity)
//!   and its own test convention (`max_nmse_err()`, a relative metric,
//!   never exact equality) -- not a kernel bug. Fixed by switching to a
//!   relative-error assertion (`assert_close_relative`).
//! - That same relative-tolerance assertion then hit a second, narrower
//!   bug on real hardware: `GPU=NaN CPU reference=NaN` for a Q6_K row
//!   whose pseudo-random test bytes happened to decode as a NaN/Inf f16
//!   scale (garbage in, garbage out, identically on both backends) --
//!   `(got - want).abs() <= tol` is always false for NaN under IEEE754,
//!   so two backends that correctly *agreed* (both NaN) still failed the
//!   assertion. Fixed by treating NaN==NaN as agreement explicitly.
//!
//! Q8_0/Q4_0/Q4_K/Q5_K all pass on real hardware as of 2026-07-31; Q6_K's
//! NaN-comparison fix has not yet been re-run on hardware (see that
//! test's own `#[ignore]` message).
//!
//! **`launch_q5_0_matvec` is the sixth, and NO GPU HAS RUN IT.** It
//! landed 2026-09-05 (`1ebda4fc:docs/plans/cpu-cuda-parity.md` §6) and is a
//! transcription of `frink-metal`'s Q5_0 matvec, which is itself
//! `ggml`'s `dequantize_row_q5_0`. Nothing above applies to it: the
//! only checks it has are that the CUDA C names the entry point its
//! table row claims and strides by `Q5_0_BLOCK_BYTES`. Until
//! `cargo test -p frink-cuda --features cuda -- --ignored` has run
//! `launch_q5_0_matvec_matches_cpu_reference` on a device and the
//! result is written down, CUDA Q5_0 is a claim, not a capability.
//!
//! The device-probe path (`probe()`) was already verified earlier
//! (tested to degrade correctly with no GPU present -- including a real
//! bug found and fixed in `cudarc`'s panic-instead-of-`Result::Err`
//! behavior when no CUDA library exists at all). A second real bug in
//! that same test surfaced the first time it actually ran *with* a real
//! GPU present (full workspace suite on rented hardware, 2026-07-31):
//! the test hard-coded "no CUDA device here," true on the
//! no-GPU sandbox it was written on but false on real rented hardware --
//! fixed to check both real outcomes instead of assuming one.
//!
//! `WeightMatrix::apply_gpu`-dispatched real MoE generation (a real
//! third-party checkpoint, OLMoE-1B-7B-0924, `FRINK_GPU_VRAM_BUDGET_BYTES`
//! enabled) has been measured end to end: 16.345s for 64 tokens on a
//! rented RTX 3060, correct output, after fixing the per-call CUDA
//! context/recompilation overhead (`shared_device`/`ensure_module_loaded`
//! below) that made the same request take 15+ minutes (never completing)
//! before that fix -- see `docs/MODELS.md` for the full comparison.
//!
//! Not yet verified: a full FFN (multiple fused matvecs) rather than one
//! projection at a time, and behavior on GPUs other than the RTX 3060s
//! this was tested against.

/// What `probe()` found on the host, if anything.
pub struct CudaInfo {
    pub device_count: usize,
    pub first_device_name: Option<String>,
    pub total_vram_bytes: u64,
    /// Currently *free* device memory, the second half of
    /// `cuMemGetInfo`. This is what an admission check should divide
    /// up, not `total_vram_bytes`: another process (or another
    /// framework in this one) may already hold most of the card. It is
    /// a snapshot -- true when probed, not a reservation.
    pub free_vram_bytes: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    #[error("cudarc driver initialization failed: {0:?}")]
    DriverInit(String),
    #[error("NVRTC kernel compilation failed: {0:?}")]
    KernelCompile(String),
    #[error("kernel launch failed: {0:?}")]
    Launch(String),
    /// A shape or format this CUDA path does not implement. Distinct
    /// from `Launch` on purpose: the caller must fall back to a path
    /// that can compute it, never compute something else.
    #[error("unsupported on the CUDA path: {0}")]
    Unsupported(String),
}

/// Probes for CUDA devices. Returns `None` on any failure to load the
/// driver or find a device -- which, on this development sandbox (no
/// GPU, likely no NVIDIA driver at all), is the correct and expected
/// result every time, and is exactly what's tested.
///
/// Real finding from actually running this in the sandbox: `cudarc`
/// 0.11.9's dynamic-loading path does not return a clean `Result::Err`
/// when the `libcuda`/`libnvcuda` shared library itself cannot be
/// found at all -- it panics
/// (`cudarc::panic_no_lib_found`/`driver::sys::lib`). That is a
/// meaningfully different failure mode than "library loaded, but no
/// device present," so this function opens the library itself first
/// ([`crate::drv::driver_library_opens`]) and returns `None` when it will not, and
/// keeps a `catch_unwind` behind that for a driver cudarc cannot use.
/// The process's panic hook is left alone.
pub fn probe() -> Option<CudaInfo> {
    // cudarc panics on first use when the driver library will not open.
    // This used to swap the process's panic hook for a silent one around
    // the call, which silenced every panic any other thread raised in
    // that window, a server's journal record included. Opening the
    // library first, as cudarc does, keeps a GPU-less host quiet without
    // touching the hook.
    if !crate::drv::driver_library_opens() {
        return None;
    }
    // A backstop for a driver that opens but lacks a symbol cudarc needs:
    // that panics with cudarc's message, which is worth seeing.
    std::panic::catch_unwind(|| {
        let dev = crate::drv::CudaDevice::new(0).ok()?;
        let name = dev.name().ok();
        let (free, total) = crate::drv::mem_get_info().ok()?;
        Some(CudaInfo {
            device_count: 1,
            first_device_name: name,
            total_vram_bytes: total as u64,
            free_vram_bytes: free as u64,
        })
    })
    .unwrap_or(None)
}

/// Process-wide CUDA device handle, created once and reused for every
/// kernel launch. Before this existed, `launch_matvec` called
/// `CudaDevice::new(0)` on *every single call* -- a fresh CUDA context
/// per matvec, real-hardware-measured (via the OLMoE end-to-end stall
/// documented in `docs/MODELS.md`) to make GPU-dispatched MoE
/// generation impractically slow: up to ~384 individual expert-tensor
/// dispatches per token (16 layers x 8 active experts x 3 tensors) each
/// paying full context-creation + NVRTC-recompilation overhead. A
/// `Mutex<Option<Arc<CudaDevice>>>` rather than `OnceLock` because
/// `OnceLock::get_or_try_init` (needed to propagate a `DriverError` on
/// first-call failure) is not available on this project's pinned
/// minimum rustc (1.75, see Cargo.toml); this only locks briefly to
/// clone the `Arc` or initialize once, never for the actual kernel work.
static CUDA_DEVICE: std::sync::Mutex<Option<std::sync::Arc<crate::drv::CudaDevice>>> =
    std::sync::Mutex::new(None);

/// The shared device's compute capability major, asked once. `0` when
/// the query fails, which no capability gate treats as "new enough".
pub(crate) fn compute_capability_major(dev: &std::sync::Arc<crate::drv::CudaDevice>) -> i32 {
    static CC_MAJOR: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *CC_MAJOR.get_or_init(|| crate::drv::compute_capability_major(dev).unwrap_or(0))
}

/// Whether `body`, NVIDIA's PTX, may be selected on the shared device:
/// the vendor rule in [`crate::capability::nvidia_only_body_runs`], at
/// the device's compute capability.
pub(crate) fn nvidia_only_body_runs(
    dev: &std::sync::Arc<crate::drv::CudaDevice>,
    body: crate::capability::NvidiaOnlyBody,
) -> bool {
    crate::capability::nvidia_only_body_runs(
        crate::drv::VENDOR,
        body,
        compute_capability_major(dev),
    )
}

/// The shared device's compute capability `(major, minor)`, asked once;
/// `(0, 0)` when the query fails.
pub(crate) fn compute_capability(dev: &std::sync::Arc<crate::drv::CudaDevice>) -> (i32, i32) {
    static CC: std::sync::OnceLock<(i32, i32)> = std::sync::OnceLock::new();
    *CC.get_or_init(|| {
        let minor = crate::drv::compute_capability_minor(dev).unwrap_or(0);
        (compute_capability_major(dev), minor)
    })
}

/// The shared device's multiprocessor count, asked once; `1` when the
/// query fails.
pub(crate) fn multiprocessor_count(dev: &std::sync::Arc<crate::drv::CudaDevice>) -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| crate::drv::multiprocessor_count(dev).map_or(1, |n| n.max(1) as usize))
}

pub(crate) fn shared_device() -> Result<std::sync::Arc<crate::drv::CudaDevice>, CudaError> {
    let mut guard = CUDA_DEVICE.lock().unwrap();
    if let Some(dev) = guard.as_ref() {
        return Ok(dev.clone());
    }
    let dev =
        crate::drv::CudaDevice::new(0).map_err(|e| CudaError::DriverInit(format!("{e:?}")))?;
    *guard = Some(dev.clone());
    Ok(dev)
}

// The module cache moved to `crate::modules`; re-exported so every
// existing path still resolves.
pub(crate) use crate::modules::{
    ensure_module_loaded, ensure_module_loaded_lazy, ensure_module_loaded_lazy_for_arch,
    preload_modules,
};

// The resident weight cache moved to `crate::resident`; re-exported
// here so `crate::gpu::resident_cuda_weights` still resolves.
pub(crate) use crate::resident::{resident_cuda_f32, resident_cuda_weights, ResidentCudaWeights};

// The matvec launch path (the plan that pairs a kernel with its
// geometry, the enqueue primitives, the multi-matvec and fused-FFN
// launches) moved to `crate::matvec_launch`; re-exported so every
// existing path still resolves.
#[cfg(test)]
use crate::matvec_kinds::coalesced::coalesced_kind;
pub(crate) use crate::matvec_launch::{
    alloc_out, enqueue_matvec_in, enqueue_matvec_multi, enqueue_matvec_multi_table, launch_matvec,
    MatvecInput, MultiShape,
};
#[cfg(test)]
use crate::matvec_launch::{
    enqueue_matvec, enqueue_matvec_at, matvec_launch_plan, COALESCED_WARPS_PER_BLOCK,
};
pub use crate::matvec_launch::{
    launch_dense_ffn_swiglu, launch_matvec_multi, time_matvec, MatvecLaunch,
};
// The kernel TEXT moved to `matvec_kinds`, one module per format
// family; `gpu.rs` keeps the device plumbing. Re-exported so every
// existing path still resolves -- a refactor that moves a definition
// should not move a public name.
// The launchers of the matvecs generated from a GEMM dequant, one line
// each in `gen_launch`; re-exported so every kind's launcher has the
// same path.
pub use crate::gen_launch::*;
pub use crate::matvec_kinds::coalesced::{
    Q4_K_MATVEC_COALESCED_KERNEL_SRC, Q5_K_MATVEC_COALESCED_KERNEL_SRC,
    Q6_K_MATVEC_COALESCED_KERNEL_SRC, Q8_0_MATVEC_COALESCED_KERNEL_SRC,
};
pub use crate::matvec_kinds::codebook::{
    IQ4_NL_MATVEC_KERNEL_SRC, IQ4_XS_MATVEC_KERNEL_SRC, MXFP4_MATVEC_KERNEL_SRC,
};
pub use crate::matvec_kinds::kquant::{
    Q2_K_MATVEC_KERNEL_SRC, Q3_K_MATVEC_KERNEL_SRC, Q4_K_MATVEC_KERNEL_SRC, Q5_K_MATVEC_KERNEL_SRC,
    Q6_K_MATVEC_KERNEL_SRC,
};
pub use crate::matvec_kinds::legacy::{
    Q4_0_MATVEC_KERNEL_SRC, Q5_0_MATVEC_KERNEL_SRC, Q8_0_MATVEC_KERNEL_SRC,
};

/// The per-kind matvec table, keyed by GGUF quant name: source, NVRTC
/// module cache key, entry point. `None` means CUDA has no matvec for
/// that format and the caller must fall back and say so.
///
/// This is the SINGLE holder of those three strings. It was not: the
/// same five-row table was written out twice more, inline in
/// `frink-core`'s `apply_gpu_multi` and `apply_gpu_dense_ffn_swiglu`,
/// and a kind added to one and not the others silently lost the fused
/// launch while the capability report kept saying GPU. That is the
/// shape `frink-metal`'s `matvec_launch_meta` already exists to
/// prevent, and this is its CUDA counterpart -- keyed the same way, by
/// `QuantKind::name()`, so `frink-core` can ask for a kind without
/// depending on a CUDA type.
pub fn matvec_launch_meta(kind_name: &str) -> Option<(&'static str, &'static str, &'static str)> {
    crate::matvec_kinds::kind_by_name(kind_name).map(|k| (k.source(), k.module_name, k.fn_name))
}

/// Looks a kind up in [`matvec_launch_meta`] and launches it. Every
/// `launch_q*_matvec` below is this call with its name filled in, so
/// the launchers cannot name a module or entry point the table does
/// not.
pub(crate) fn launch_matvec_by_kind(
    kind_name: &str,
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    let (kernel_src, module_name, fn_name) = matvec_launch_meta(kind_name)
        .ok_or_else(|| CudaError::Unsupported(format!("no CUDA matvec kernel for {kind_name}")))?;
    launch_matvec(
        kernel_src,
        module_name,
        fn_name,
        weights,
        x,
        rows,
        row_bytes,
        n_blocks_per_row,
    )
}

/// Launches the Q8_0 matvec kernel. Verified on real GPU hardware -- see module docs.
pub fn launch_q8_0_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("Q8_0", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the Q4_0 matvec kernel. Verified on real GPU hardware -- see module docs.
pub fn launch_q4_0_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("Q4_0", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the Q5_0 matvec kernel. **NEVER RUN ON A GPU** -- see
/// `Q5_0_MATVEC_KERNEL_SRC`'s doc comment for what is and is not
/// established about it.
pub fn launch_q5_0_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("Q5_0", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the Q2_K matvec kernel. **NEVER RUN ON A GPU** -- see
/// [`crate::matvec_kinds::kquant`] for what is and is not established.
pub fn launch_q2_k_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("Q2_K", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the Q3_K matvec kernel. **NEVER RUN ON A GPU** -- see
/// [`crate::matvec_kinds::kquant`] for what is and is not established.
pub fn launch_q3_k_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("Q3_K", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the IQ4_NL matvec kernel. **NEVER RUN ON A GPU** -- see
/// [`crate::matvec_kinds::codebook`] for what is and is not established.
pub fn launch_iq4_nl_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("IQ4_NL", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the IQ4_XS matvec kernel. **NEVER RUN ON A GPU** -- see
/// [`crate::matvec_kinds::codebook`] for what is and is not established.
pub fn launch_iq4_xs_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("IQ4_XS", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the MXFP4 matvec kernel. **NEVER RUN ON A GPU** -- see
/// [`crate::matvec_kinds::codebook`] for what is and is not established.
pub fn launch_mxfp4_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("MXFP4", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the Q4_K matvec kernel. Verified on real GPU hardware -- see module docs.
pub fn launch_q4_k_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("Q4_K", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the Q5_K matvec kernel. Verified on real GPU hardware -- see module docs.
pub fn launch_q5_k_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("Q5_K", weights, x, rows, row_bytes, n_blocks_per_row)
}

/// Launches the Q6_K matvec kernel. NOT yet re-verified on real GPU
/// hardware since the signed-scale fix -- see `Q6_K_MATVEC_KERNEL_SRC`'s
/// doc comment.
pub fn launch_q6_k_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    n_blocks_per_row: usize,
) -> Result<Vec<f32>, CudaError> {
    launch_matvec_by_kind("Q6_K", weights, x, rows, row_bytes, n_blocks_per_row)
}

pub(crate) use crate::glu::glu_mul_device;
pub use crate::glu::{
    GluCuda, GELU_MUL_KERNEL_SRC, SILU_MUL_KERNEL_SRC, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT,
    SWIGLU_OAI_SRC,
};

/// CUDA C source for a fused residual add + RMSNorm:
/// `out[i] = (x[i] + residual[i]) / sqrt(mean((x+residual)^2) + eps) * weight[i]`.
/// Mirrors `frink_core::matmul::rms_norm` applied to `x + residual` and
/// `frink-metal/src/elem.rs`'s `rms_norm_f32` kernel (add is fused in
/// the first pass over elements instead of a separate vec-add launch).
pub const FUSED_ADD_RMSNORM_KERNEL_SRC: &str = r#"
extern "C" __global__ void fused_add_rmsnorm_f32(
    const float* x,
    const float* residual,
    const float* weight,
    float* out,
    int n,
    float eps
) {
    __shared__ float partial[256];
    int tid = threadIdx.x;
    int tg = blockDim.x;
    float acc = 0.0f;
    for (int i = tid; i < n; i += tg) {
        float v = x[i] + residual[i];
        acc += v * v;
    }
    partial[tid] = acc;
    __syncthreads();
    for (int stride = tg / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(partial[0] / (float)n + eps);
    for (int i = tid; i < n; i += tg) {
        float v = x[i] + residual[i];
        out[i] = v * inv_rms * weight[i];
    }
}
"#;

/// Computes `rms_norm(x + residual, weight, eps)` on the device: one
/// HtoD upload each for `x`, `residual`, and `weight`, one DtoH for the
/// result. Fuses the elementwise add with the RMSNorm reduction so the
/// sum never materializes on the host.
pub fn launch_fused_add_rmsnorm(
    x: &[f32],
    residual: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<Vec<f32>, CudaError> {
    use crate::drv::LaunchAsync;

    assert_eq!(x.len(), residual.len());
    assert_eq!(x.len(), weight.len());
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let dev = shared_device()?;
    ensure_module_loaded(
        &dev,
        FUSED_ADD_RMSNORM_KERNEL_SRC,
        "frink_fused_add_rmsnorm",
        "fused_add_rmsnorm_f32",
    )?;
    let func = dev
        .get_func("frink_fused_add_rmsnorm", "fused_add_rmsnorm_f32")
        .ok_or_else(|| {
            CudaError::KernelCompile(
                "function 'fused_add_rmsnorm_f32' not found after load_ptx".to_string(),
            )
        })?;

    let d_x = crate::xfer::htod(&dev, "fused_add_rmsnorm x upload", x)?;
    let d_residual = crate::xfer::htod(&dev, "fused_add_rmsnorm residual upload", residual)?;
    let d_weight = crate::xfer::htod(&dev, "fused_add_rmsnorm weight upload", weight)?;
    let mut d_out = dev
        .alloc_zeros::<f32>(n)
        .map_err(|e| CudaError::Launch(format!("fused_add_rmsnorm out alloc: {e:?}")))?;

    let block = 256u32;
    let cfg = crate::drv::LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    // SAFETY: the arguments are the kernel's, in its order; all four
    // buffers hold `n` floats and outlive the download below, which waits.
    unsafe {
        func.launch(
            cfg,
            (&d_x, &d_residual, &d_weight, &mut d_out, n as i32, eps),
        )
        .map_err(|e| CudaError::Launch(format!("fused_add_rmsnorm launch: {e:?}")))?;
    }

    crate::xfer::dtoh(&dev, "fused_add_rmsnorm download", &d_out)
}

#[cfg(test)]
mod tests;
