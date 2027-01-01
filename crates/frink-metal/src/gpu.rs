//! Real Metal compute dispatch for GGML matvec kernels, using
//! `objc2-metal`'s bindings to the system Metal framework (no separate
//! CUDA-toolkit-style SDK needed -- the framework ships with macOS).
//!
//! Five matvec kernels are implemented: `Q8_0`/`Q4_0`/`Q4_K`/`Q5_K`/
//! `Q6_K`, plus simdgroup-matrix `mul_mm` kernels for prefill that
//! reuse each weight-block load across the batch (`crate::few_row` has
//! the rule for which batches take them).
//!
//! **Verified directly on real hardware** (unlike `frink-cuda`, which
//! needed a rented GPU): this crate is developed on an Apple M2 Pro, so
//! all five `launch_q*_matvec_matches_cpu_reference` tests below have
//! actually been run against the real GPU, not just compiled -- see
//! each test's `#[ignore]` note for why they're still ignored by
//! default (CI/other contributors' machines may not have a
//! Metal-capable GPU at all, same reasoning as the CUDA hardware
//! tests). All five passed cleanly on the first real-hardware run, no
//! bug-fixing needed (unlike the CUDA-side K-quant history recorded in
//! `docs/MODELS.md`) -- `launch_q6_k_matvec_matches_cpu_reference`
//! specifically hit the same real degenerate case the CUDA test did
//! (pseudo-random block bytes decoding to a NaN `half` scale on one
//! row) and the GPU/CPU outputs agreed (both NaN), confirming
//! `assert_close_relative`'s NaN-vs-NaN handling is doing real work
//! here too, not dead code copied over unused.
//!
//! **Persistent device/pipeline/weight cache**: `shared_metal`/
//! `ensure_pipeline` below reuse one process-wide `MTLDevice` +
//! `MTLCommandQueue`, and cache one compiled `MTLComputePipelineState`
//! per kernel function name, instead of recreating them on every call
//! -- the same per-call overhead problem
//! `frink-cuda::gpu::shared_device`/`ensure_module_loaded` fixed for
//! CUDA. Quantized weight buffers are also cached by host pointer+length
//! (`resident_weight_buffer`) so decode does not re-upload multi-GB
//! matrices every token. f32 planes (norms, biases, conv taps) are
//! cached by the `Arc` they hold (`resident_f32_shared`). Q4_K/Q6_K kernels are
//! multi-row (4 rows per threadgroup) and Q5_K is NSG=2 / N_R0=1
//! (2 rows per TG — ggml keeps N_R0_Q5_K at 1 to avoid register spill);
//! Q8_0 is NSG=4 / N_R0=2 (2 rows / 128 threads); Q4_0 is NSG=2 /
//! N_R0=4 (8 rows / 64 threads) matching ggml `mul_mv_q4_0_f32`. This
//! needs an explicit `unsafe impl Send + Sync` for
//! `SharedMetal`/`CachedPipeline`/`ResidentWeightBuffer`/`ResidentF32Buffer`
//! because
//! `objc2-metal`'s `Retained<ProtocolObject<dyn T>>` wrapper is
//! unconditionally `!Send`/`!Sync` (it holds a `NonNull` pointer, and
//! `NonNull` is `!Send`/`!Sync` regardless of what it points to, forcing
//! any wrapper to opt back in explicitly) -- see the safety comment on
//! those impls for why sharing these specific object kinds across
//! threads is sound. `MTLCommandBuffer`/`MTLComputeCommandEncoder` are
//! *not* included in the cache and are still created fresh per call,
//! because (unlike the device/queue/library/pipeline/weight buffers)
//! Apple documents those two types as requiring single-threaded,
//! single-use access -- exactly matching what `launch_matvec` already
//! does (a fresh command buffer/encoder every call, never stored).

use crate::dispatch::dispatch_counted;
use crate::few_row::IdPath;
use crate::moe_ids::IdsBinding;
pub use crate::moe_matmul::MAX_SCALED_EXPERTS;
use crate::moe_matmul::{encode_id_plane, encode_plane_scale, Feed, IdPaths, IdSlots, Plane};
use crate::resident_cache::{get_or_build, HostKey, Resident};
use crate::timing::mm_timing_add;
use crate::weight_mmap::{find_alias, AliasRegion};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLDispatchType, MTLLibrary, MTLResource, MTLResourceOptions, MTLSize,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

mod computed_mm;
pub(crate) mod f32_tiles;
mod gemm_src;
mod matvec_encode;
mod matvec_fused;
mod matvec_kinds;
mod matvec_src;
mod mm_id;
mod moe_dispatch;
mod moe_prefill;
mod moe_routed;
mod moe_topk;
mod moe_topk_src;
mod mul_mm_encode;
mod mul_mm_launch;
mod mul_mm_sg_src;
mod plane_bytes;
mod q4_src;
mod resident;
pub use computed_mm::*;
pub use gemm_src::*;
pub use matvec_encode::*;
pub use matvec_fused::*;
pub use matvec_kinds::*;
pub use matvec_src::*;
pub use mm_id::*;
pub use moe_dispatch::*;
pub use moe_prefill::*;
pub use moe_routed::launch_routed_rows;
pub(crate) use moe_routed::*;
pub use moe_topk::*;
use moe_topk_src::*;
pub use mul_mm_encode::*;
pub use mul_mm_launch::*;
use mul_mm_sg_src::*;
pub use plane_bytes::PlaneBytes;
pub use q4_src::*;
pub use resident::*;

#[derive(thiserror::Error, Debug)]
pub enum MetalError {
    #[error("no Metal device available on this machine")]
    NoDevice,
    #[error("Metal kernel failed to compile: {0}")]
    CompileFailed(String),
    #[error("Metal function `{0}` not found in compiled library")]
    FunctionNotFound(&'static str),
    #[error("Metal compute pipeline creation failed: {0}")]
    PipelineFailed(String),
    #[error("Metal buffer allocation failed")]
    BufferAllocFailed,
    #[error("Metal command buffer/encoder creation failed")]
    CommandFailed,
    /// The device took a command buffer and did not finish it.
    #[error("Metal command buffer did not complete: {0}")]
    NotCompleted(String),
    /// A packed MoE plane whose kind has no `mul_mv_id` kernel, refused
    /// before anything is encoded (#448).
    #[error("no Metal MoE id kernel (mul_mv_id) for {0} expert weights")]
    NoMoeIdKernel(&'static str),
    /// A launch handed something it does not implement, refused before
    /// anything is encoded.
    #[error("unsupported on this Metal launch: {0}")]
    Unsupported(&'static str),
}

/// Concurrent compute encoder (llama.cpp `MTLDispatchTypeConcurrent`).
/// Independent dispatches (e.g. MoE gate∥up, Q∥K∥V) can overlap; callers
/// must insert [`memory_barrier_buffers`] between RAW/WAR/WAW hazards.
pub(crate) fn compute_encoder_concurrent(
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
) -> Result<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>, MetalError> {
    cmd_buf
        .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        .ok_or(MetalError::CommandFailed)
}

/// Buffer-scope barrier — same as llama `ggml_metal_encoder_memory_barrier`.
/// Prefer [`memory_barrier_resources`] when the conflicting set is known:
/// scope-Buffers waits for *all* buffer traffic (including huge weight
/// reads), which bubbles the GPU on OLMoE Concurrent encode.
#[inline]
pub(crate) fn memory_barrier_buffers(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
    crate::dispatch::note_barrier();
    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
}

/// Resource-scoped Concurrent barrier over an ALREADY-BUILT resource list.
///
/// Only the listed buffers are ordered, so subsequent dispatches that
/// don't touch them can overlap with in-flight work on other buffers
/// (e.g. weight reads from a prior matvec).
///
/// This takes the list rather than building one because the hazard
/// tracker already holds the pending set in exactly this form and reuses
/// its allocation across the ~160 barriers a decode token emits;
/// [`memory_barrier_resources`] is the convenience wrapper for the
/// handful of call sites that name their buffers inline.
#[inline]
pub(crate) fn memory_barrier_resource_list(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    resources: &mut [NonNull<ProtocolObject<dyn MTLResource>>],
) {
    if resources.is_empty() {
        // Nothing named: fall back to scope-Buffers, which is counted by
        // the delegate.
        memory_barrier_buffers(encoder);
        return;
    }
    let head = NonNull::new(resources.as_mut_ptr()).expect("non-empty slice has a non-null base");
    crate::dispatch::note_barrier();
    // SAFETY: `head` points at `resources.len()` live resource pointers,
    // each taken from a buffer bound into this encoder's command buffer
    // and therefore alive for the whole encode pass.
    unsafe {
        encoder.memoryBarrierWithResources_count(head, resources.len());
    }
}

/// Resource-scoped Concurrent barrier over buffers named inline.
#[inline]
pub(crate) fn memory_barrier_resources(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    bufs: &[&ProtocolObject<dyn MTLBuffer>],
) {
    // MTLBuffer: MTLResource — build a contiguous pointer list for the API.
    let mut resources: Vec<NonNull<ProtocolObject<dyn MTLResource>>> =
        Vec::with_capacity(bufs.len());
    for b in bufs {
        let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(*b);
        resources.push(NonNull::from(r));
    }
    memory_barrier_resource_list(encoder, &mut resources);
}

/// The resident-activation hand-off from the dense stack to the next
/// matvec used to live here, as a thread-local raw pointer into the
/// process-wide decode scratch, matched on LENGTH alone. It is now
/// [`crate::resident_act`], which states the identity it matches on and
/// why a length was not one.
pub use crate::resident_act::{clear_resident_activation, resident_activation_reuses};

/// Returns the default Metal device's name, or `None` if this machine
/// has no Metal-capable GPU (real check, not a compile-time guess).
pub fn probe() -> Option<String> {
    let device = MTLCreateSystemDefaultDevice()?;
    Some(device.name().to_string())
}

/// Apple's own answer to "how many bytes should this process keep
/// resident on the GPU": `MTLDevice.recommendedMaxWorkingSetSize`.
///
/// This is the real device query, not a guess derived from installed
/// RAM -- on unified-memory Apple Silicon it is the share of physical
/// memory the driver is willing to let one process hold in GPU-resident
/// allocations, and Metal starts paging (or failing allocations) past
/// it. `None` when there is no Metal device.
///
/// It is a *recommendation* and a snapshot: nothing reserves it, and
/// other processes draw from the same pool. Treat it as a ceiling to
/// plan against, never as a guarantee.
pub fn probe_recommended_working_set_bytes() -> Option<u64> {
    let device = MTLCreateSystemDefaultDevice()?;
    Some(device.recommendedMaxWorkingSetSize())
}

/// The most threads a threadgroup of this GPU has, which bounds the blocks
/// of ggml-metal's argsort ([`frink_quant::tie_order`]). ggml reads the
/// limit of its own pipeline, which a GPU may set lower; on an M5 both are
/// 1024.
pub fn probe_group_threads() -> Option<usize> {
    let device = MTLCreateSystemDefaultDevice()?;
    Some(device.maxThreadsPerThreadgroup().width)
}

/// Whether the GPU works in the CPU's memory. `None` without a device.
pub fn probe_shared_memory() -> Option<bool> {
    let device = MTLCreateSystemDefaultDevice()?;
    Some(device.hasUnifiedMemory())
}

/// One process-wide `MTLDevice` + `MTLCommandQueue`, created once and
/// reused for every kernel launch (mirrors
/// `frink_cuda::gpu::shared_device`'s `Mutex<Option<Arc<...>>>`
/// pattern exactly, including the reason for `Mutex` over `OnceLock`:
/// this project's pinned minimum rustc predates
/// `OnceLock::get_or_try_init`).
pub(crate) struct SharedMetal {
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

// SAFETY: Apple's Metal documentation states that `MTLDevice` and
// `MTLCommandQueue` objects are safe to use from multiple threads
// simultaneously (unlike `MTLCommandBuffer`/`MTLComputeCommandEncoder`,
// which are explicitly documented as requiring single-threaded,
// single-use access -- and which this module never caches, only ever
// creates fresh per call, exactly because of that distinction).
// `objc2-metal`'s `Retained<ProtocolObject<dyn T>>` is unconditionally
// `!Send`/`!Sync` regardless of `T` (it wraps a `NonNull`, which is
// `!Send`/`!Sync` no matter what it points to, forcing every crate that
// wraps an Objective-C object to explicitly assert thread-safety rather
// than getting it for free) -- so this is a deliberate, narrow opt-in
// for exactly the two object kinds Apple documents as safe to share,
// not a blanket assertion about arbitrary Objective-C objects.
unsafe impl Send for SharedMetal {}
// SAFETY: as for `Send`.
unsafe impl Sync for SharedMetal {}

static SHARED_METAL: Mutex<Option<Arc<SharedMetal>>> = Mutex::new(None);

pub(crate) fn shared_metal() -> Result<Arc<SharedMetal>, MetalError> {
    let mut guard = SHARED_METAL.lock().unwrap();
    if let Some(shared) = guard.as_ref() {
        return Ok(shared.clone());
    }
    let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
    let queue = device.newCommandQueue().ok_or(MetalError::CommandFailed)?;
    let shared = Arc::new(SharedMetal { device, queue });
    *guard = Some(shared.clone());
    Ok(shared)
}

/// One compiled `MTLComputePipelineState`, cached by kernel function
/// name so a given kernel is only ever compiled once per process
/// (mirrors `frink_cuda::gpu::ensure_module_loaded`'s
/// compile-once/reuse behavior for NVRTC modules).
pub(crate) struct CachedPipeline(pub(crate) Retained<ProtocolObject<dyn MTLComputePipelineState>>);

// SAFETY: same justification as `SharedMetal` above -- Apple documents
// `MTLComputePipelineState` (like `MTLDevice`/`MTLCommandQueue`) as
// safe to use from multiple threads simultaneously once created.
unsafe impl Send for CachedPipeline {}
// SAFETY: as for `Send`.
unsafe impl Sync for CachedPipeline {}

static PIPELINE_CACHE: Mutex<Option<HashMap<&'static str, Arc<CachedPipeline>>>> = Mutex::new(None);

thread_local! {
    /// Hot-path mirror of [`PIPELINE_CACHE`]: MoE/dense encode hits this
    /// without taking the process Mutex (~100+ lookups/token on OLMoE).
    static TL_PIPELINE_CACHE: RefCell<HashMap<&'static str, Arc<CachedPipeline>>> =
        RefCell::new(HashMap::new());
}

pub(crate) fn ensure_pipeline(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    kernel_src: &'static str,
    fn_name: &'static str,
) -> Result<Arc<CachedPipeline>, MetalError> {
    if let Some(cached) = TL_PIPELINE_CACHE.with(|c| c.borrow().get(fn_name).cloned()) {
        return Ok(cached);
    }
    let cached = {
        let mut guard = PIPELINE_CACHE.lock().unwrap();
        let cache = guard.get_or_insert_with(HashMap::new);
        if let Some(cached) = cache.get(fn_name) {
            cached.clone()
        } else {
            let src = NSString::from_str(kernel_src);
            let library = device
                .newLibraryWithSource_options_error(
                    &src,
                    crate::tensor_mm::compile_options(kernel_src).as_deref(),
                )
                .map_err(|e| MetalError::CompileFailed(e.to_string()))?;
            let func_name = NSString::from_str(fn_name);
            let function = library
                .newFunctionWithName(&func_name)
                .ok_or(MetalError::FunctionNotFound(fn_name))?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| MetalError::PipelineFailed(e.to_string()))?;
            let cached = Arc::new(CachedPipeline(pipeline));
            cache.insert(fn_name, cached.clone());
            cached
        }
    };
    TL_PIPELINE_CACHE.with(|c| {
        c.borrow_mut().insert(fn_name, cached.clone());
    });
    Ok(cached)
}

/// Compile-once helper for prefill [`encode_mul_mm_sg`] kernels. Used by
/// [`crate::attn::MetalGraph::warm_prefill_pipelines`] to front-load Metal
/// pipeline creation before the first dense-prefill command buffer.
pub(crate) fn warm_mul_mm_sg_pipeline(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    fn_name: &'static str,
) -> Result<Arc<CachedPipeline>, MetalError> {
    ensure_pipeline(device, *K_QUANT_MUL_MM_SG_KERNEL_SRC, fn_name)
}

#[cfg(test)]
mod tests;
