//! The NVIDIA vendor: `cudarc` 0.11.9, re-exported as it is, and every
//! raw driver call the crate makes, wrapped in a named function.
//!
//! The only file in the workspace that names `cudarc` (see
//! [`super`]'s test). Nothing here changes what a call does: each
//! wrapper is the one driver call its caller made before, with the same
//! arguments.

use cudarc::driver::sys::{self, lib};

pub use cudarc::driver::{
    CudaDevice, CudaFunction, CudaSlice, CudaView, CudaViewMut, DevicePtr, DevicePtrMut,
    DeviceRepr, DeviceSlice, DriverError, LaunchAsync, LaunchConfig,
};
/// A compiled module: NVRTC's PTX.
pub use cudarc::nvrtc::Ptx as Compiled;

/// A device address as a kernel argument takes it (`CUdeviceptr`).
pub type RawDevicePtr = sys::CUdeviceptr;
/// A stream handle (`CUstream`).
pub type RawStream = sys::CUstream;
/// A captured graph (`CUgraph`).
pub type RawGraph = sys::CUgraph;
/// An instantiated graph (`CUgraphExec`).
pub type RawGraphExec = sys::CUgraphExec;

/// Whether the driver library opens under the names `cudarc` 0.11 tries
/// (`driver::sys::lib`: `cuda`, then `nvcuda`), so that its own open,
/// which panics on failure, will succeed.
pub fn driver_library_opens() -> bool {
    ["cuda", "nvcuda"].iter().any(|name| {
        // SAFETY: opening the driver library runs its initialisers, the
        // same open cudarc makes next; the handle is dropped at once and
        // cudarc's own handle keeps the library loaded.
        unsafe { libloading::Library::new(libloading::library_filename(name)) }.is_ok()
    })
}

/// `(free, total)` device memory in bytes on the bound context.
pub fn mem_get_info() -> Result<(usize, usize), DriverError> {
    cudarc::driver::result::mem_get_info()
}

/// Compiles `src` with NVRTC for `arch` (`None`: NVRTC's default
/// target). The error is the compiler's, formatted. NVRTC compiles for a
/// target, not a device, so `_dev` is unused here (HIP's compile reads
/// the device's `gfx`).
pub fn compile(
    _dev: &CudaDevice,
    src: String,
    arch: Option<&'static str>,
) -> Result<Compiled, String> {
    let opts = cudarc::nvrtc::CompileOptions {
        arch,
        ..Default::default()
    };
    cudarc::nvrtc::compile_ptx_with_opts(src, opts).map_err(|e| format!("{e:?}"))
}

/// The device's compute capability major.
pub fn compute_capability_major(dev: &CudaDevice) -> Result<i32, DriverError> {
    dev.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
}

/// The device's compute capability minor.
pub fn compute_capability_minor(dev: &CudaDevice) -> Result<i32, DriverError> {
    dev.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
}

/// The device's multiprocessor count.
pub fn multiprocessor_count(dev: &CudaDevice) -> Result<i32, DriverError> {
    dev.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
}

/// Nonzero when the device has the stream-ordered allocator.
pub fn memory_pools_supported(dev: &CudaDevice) -> Result<i32, DriverError> {
    dev.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED)
}

/// The dynamic shared memory one block may opt in to, in bytes.
pub fn max_shared_memory_per_block_optin(dev: &CudaDevice) -> Result<i32, DriverError> {
    dev.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
}

/// Opts `func` in to `bytes` of dynamic shared memory per launch.
pub fn set_max_dynamic_shared_bytes(func: &CudaFunction, bytes: i32) -> Result<(), DriverError> {
    func.set_attribute(
        sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        bytes,
    )
}

/// The device object's own stream.
pub fn stream(dev: &CudaDevice) -> RawStream {
    *dev.cu_stream()
}

/// Allocates `bytes` of page-locked host memory (`cuMemHostAlloc`,
/// flags 0).
///
/// # Safety
/// The device's context must be bound to the calling thread.
pub unsafe fn host_alloc(bytes: usize) -> Result<*mut std::ffi::c_void, DriverError> {
    let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: `p` is a valid out-pointer; the caller bound the context.
    unsafe { lib().cuMemHostAlloc(&mut p, bytes, 0) }.result()?;
    Ok(p)
}

/// Frees page-locked host memory (`cuMemFreeHost`).
///
/// # Safety
/// `p` came from [`host_alloc`], is freed once, and nothing borrows it.
pub unsafe fn host_free(p: *mut std::ffi::c_void) -> Result<(), DriverError> {
    // SAFETY: the caller's contract.
    unsafe { lib().cuMemFreeHost(p) }.result()
}

/// Enqueues a device-to-host copy of `dst.len()` values from `src` on
/// `stream`; not waited for.
///
/// # Safety
/// `src` holds at least `dst.len()` values of `T` on the stream's
/// context, and `dst` is page-locked memory that stays live and
/// unread until the stream is waited for.
pub unsafe fn memcpy_dtoh_async<T>(
    dst: &mut [T],
    src: RawDevicePtr,
    stream: RawStream,
) -> Result<(), DriverError> {
    // SAFETY: the caller's contract.
    unsafe { cudarc::driver::result::memcpy_dtoh_async(dst, src, stream) }
}

/// Begins a relaxed capture on `stream`, as llama.cpp captures
/// (`cudaStreamCaptureModeRelaxed`).
///
/// # Safety
/// `stream` is a live non-blocking stream that is not capturing.
pub unsafe fn stream_begin_capture_relaxed(stream: RawStream) -> Result<(), DriverError> {
    // SAFETY: the caller's contract.
    unsafe {
        lib().cuStreamBeginCapture_v2(
            stream,
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
        )
    }
    .result()
}

/// Ends the capture on `stream` and returns its graph, null when the
/// driver invalidated the capture.
///
/// # Safety
/// `stream` is capturing since [`stream_begin_capture_relaxed`].
pub unsafe fn stream_end_capture(stream: RawStream) -> Result<RawGraph, DriverError> {
    let mut graph: RawGraph = std::ptr::null_mut();
    // SAFETY: the caller's contract; `graph` is a valid out-pointer.
    unsafe { lib().cuStreamEndCapture(stream, &mut graph) }.result()?;
    Ok(graph)
}

/// Destroys a captured graph.
///
/// # Safety
/// `graph` came from [`stream_end_capture`], is not null, and is
/// destroyed once.
pub unsafe fn graph_destroy(graph: RawGraph) -> Result<(), DriverError> {
    // SAFETY: the caller's contract.
    unsafe { lib().cuGraphDestroy(graph) }.result()
}

/// Instantiates `graph` with the default flags.
///
/// # Safety
/// `graph` is a live graph from [`stream_end_capture`].
pub unsafe fn graph_instantiate(graph: RawGraph) -> Result<RawGraphExec, DriverError> {
    let mut exec: RawGraphExec = std::ptr::null_mut();
    // SAFETY: the caller's contract; `exec` is a valid out-pointer.
    unsafe { lib().cuGraphInstantiateWithFlags(&mut exec, graph, 0) }.result()?;
    Ok(exec)
}

/// Launches an instantiated graph on `stream`.
///
/// # Safety
/// `exec` is live and `stream` belongs to the context it was made on.
pub unsafe fn graph_launch(exec: RawGraphExec, stream: RawStream) -> Result<(), DriverError> {
    // SAFETY: the caller's contract.
    unsafe { lib().cuGraphLaunch(exec, stream) }.result()
}

/// Destroys an instantiated graph; one still in flight is freed when it
/// completes (`cuGraphExecDestroy`).
///
/// # Safety
/// `exec` came from [`graph_instantiate`] and is destroyed once.
pub unsafe fn graph_exec_destroy(exec: RawGraphExec) -> Result<(), DriverError> {
    // SAFETY: the caller's contract.
    unsafe { lib().cuGraphExecDestroy(exec) }.result()
}

/// The first device's architecture name, which `--list-devices` and
/// `/health` print beside its name on AMD. CUDA's rows name the
/// device only, as they always have.
pub fn first_device_arch() -> Option<String> {
    None
}
