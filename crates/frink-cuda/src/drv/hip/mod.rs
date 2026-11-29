//! The AMD vendor: the names [`super`] gives every caller, over a
//! `dlopen`ed `libamdhip64` and `libhiprtc`.
//!
//! The shape is `cudarc` 0.11.9's, call for call, because that is what
//! the shared code was written against: a device object that owns one
//! stream and a module table, slices that free themselves on that
//! stream, views, and a launch that takes a tuple of kernel arguments.
//! Each method below is the HIP spelling of the driver call cudarc
//! makes for the same method (`hipMallocAsync` for `cuMemAllocAsync`,
//! `hipModuleLaunchKernel` for `cuLaunchKernel`, ...), the mapping
//! llama.cpp's `ggml/src/ggml-cuda/vendors/hip.h` makes for ggml-cuda.
//!
//! What does not map, refused by name rather than approximated:
//! graph capture and replay ([`stream_begin_capture_relaxed`] and the
//! rest return `hipErrorNotSupported`; `crate::graph` refuses
//! `FRINK_CUDA_GRAPH=1` on this vendor before it gets here), an NVRTC
//! target such as `compute_80` (the target on AMD is the device's
//! `gfx`), and a `gfx` frink does not compile for, refused when the
//! device opens.
//!
//! **Never executed on an AMD GPU.** Everything here compiles and the
//! kernels compile for every served target in CI's ROCm job; the
//! hardware tests in [`tests`] are `#[ignore]`d until they run on one.

pub mod api;
mod launch;
pub mod rtc;
mod slice;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::ffi::{c_int, c_void, CString};
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use crate::rocm::targets::{lookup, AmdArch};

pub use launch::{CudaFunction, LaunchAsync, LaunchConfig};
pub use slice::{
    CudaSlice, CudaView, CudaViewMut, DevicePtr, DevicePtrMut, DeviceRepr, DeviceSlice,
    ValidAsZeroBits,
};

use api::{api, ERROR_NOT_SUPPORTED};

/// What a HIP call returned when it was not `hipSuccess`, or why the
/// seam refused a call itself.
#[derive(Clone, PartialEq, Eq)]
pub struct DriverError {
    pub call: &'static str,
    pub code: i32,
    pub message: String,
}

impl std::fmt::Debug for DriverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: {} (HIP error {})",
            self.call, self.message, self.code
        )
    }
}

impl std::fmt::Display for DriverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for DriverError {}

fn unsupported(call: &'static str, message: impl Into<String>) -> DriverError {
    DriverError {
        call,
        code: ERROR_NOT_SUPPORTED,
        message: message.into(),
    }
}

/// A device address as a kernel argument takes it (`hipDeviceptr_t` is
/// a pointer; it is carried as its 64 bits, as `CUdeviceptr` is).
pub type RawDevicePtr = u64;
/// A stream handle (`hipStream_t`; null is the device's null stream).
pub type RawStream = *mut c_void;
/// A captured graph. Graphs are not wired on this vendor.
pub type RawGraph = *mut c_void;
/// An instantiated graph. Graphs are not wired on this vendor.
pub type RawGraphExec = *mut c_void;

pub(super) fn ptr(p: RawDevicePtr) -> *mut c_void {
    p as usize as *mut c_void
}

/// A compiled module: the AMD code object `hiprtc` produced for the
/// device's `gfx` target.
#[derive(Clone, Debug)]
pub struct Compiled {
    code: Arc<Vec<u8>>,
}

/// A loaded module's functions. The module itself stays loaded for the
/// process: a function fetched from it may be in flight on the stream.
struct Module {
    funcs: BTreeMap<String, *mut c_void>,
}

/// One AMD GPU, its stream and its loaded modules: `cudarc`'s
/// `CudaDevice`, over HIP.
pub struct CudaDevice {
    ordinal: usize,
    /// Null for [`Self::new`] (the device's null stream, as cudarc's
    /// default device uses), a non-blocking stream of its own for
    /// [`Self::new_with_stream`].
    stream: RawStream,
    /// The stream-ordered allocator is there (`hipMallocAsync`).
    is_async: bool,
    arch: &'static AmdArch,
    gcn_arch: String,
    modules: RwLock<BTreeMap<String, Module>>,
}

// SAFETY: the handles are owned by this value; HIP lets any thread use
// them once the device is bound, which every call here does first, and
// the module table is behind a lock.
unsafe impl Send for CudaDevice {}
// SAFETY: as above.
unsafe impl Sync for CudaDevice {}

impl CudaDevice {
    fn open(ordinal: usize, own_stream: bool) -> Result<Arc<Self>, DriverError> {
        let api = api()?;
        let props = api::device_props(ordinal)?;
        // A target not in the table is refused here, by name, and so is
        // a device whose wavefront is not the table's: the HIP prelude
        // compiles for the table's wave.
        let arch = lookup(&props.gcn_arch).map_err(|e| unsupported("open", e.to_string()))?;
        if props.warp_size != arch.wave as i32 {
            return Err(unsupported(
                "open",
                format!(
                    "{} reports a {}-lane wavefront; frink's table says {}",
                    props.gcn_arch, props.warp_size, arch.wave
                ),
            ));
        }
        // SAFETY: plain integer argument.
        api.check("hipSetDevice", unsafe {
            (api.set_device)(ordinal as c_int)
        })?;
        let pools = attribute(ordinal, api::attr::MEMORY_POOLS_SUPPORTED)?;
        let mut stream: RawStream = std::ptr::null_mut();
        if own_stream {
            // SAFETY: `stream` is a valid out-pointer; the device is bound.
            api.check("hipStreamCreateWithFlags", unsafe {
                (api.stream_create_with_flags)(&mut stream, api::STREAM_NON_BLOCKING)
            })?;
        }
        Ok(Arc::new(Self {
            ordinal,
            stream,
            is_async: pools > 0,
            arch,
            gcn_arch: props.gcn_arch,
            modules: RwLock::new(BTreeMap::new()),
        }))
    }

    /// Device `ordinal`, on its null stream.
    pub fn new(ordinal: usize) -> Result<Arc<Self>, DriverError> {
        Self::open(ordinal, false)
    }

    /// Device `ordinal` on a non-blocking stream of its own.
    pub fn new_with_stream(ordinal: usize) -> Result<Arc<Self>, DriverError> {
        Self::open(ordinal, true)
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// The marketing name the runtime reports.
    pub fn name(&self) -> Result<String, DriverError> {
        Ok(api::device_props(self.ordinal)?.name)
    }

    /// The architecture the device reports (`gfx1100:sramecc-:xnack-`).
    pub fn gcn_arch(&self) -> &str {
        &self.gcn_arch
    }

    /// Makes this device current on the calling thread.
    pub fn bind_to_thread(&self) -> Result<(), DriverError> {
        let api = api()?;
        // SAFETY: plain integer argument.
        api.check("hipSetDevice", unsafe {
            (api.set_device)(self.ordinal as c_int)
        })
    }

    /// Uninitialised device memory for `len` values.
    ///
    /// # Safety
    /// The memory is unset; it must be written before it is read.
    pub unsafe fn alloc<T: DeviceRepr>(
        self: &Arc<Self>,
        len: usize,
    ) -> Result<CudaSlice<T>, DriverError> {
        self.bind_to_thread()?;
        let api = api()?;
        let bytes = len * std::mem::size_of::<T>();
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: `p` is a valid out-pointer; the device is bound.
        let rc = unsafe {
            if self.is_async {
                (api.malloc_async)(&mut p, bytes, self.stream)
            } else {
                (api.malloc)(&mut p, bytes)
            }
        };
        api.check("hipMalloc", rc)?;
        Ok(CudaSlice {
            ptr: p as usize as u64,
            len,
            device: self.clone(),
            host_buf: None,
        })
    }

    /// `len` zeroed values.
    pub fn alloc_zeros<T: ValidAsZeroBits + DeviceRepr>(
        self: &Arc<Self>,
        len: usize,
    ) -> Result<CudaSlice<T>, DriverError> {
        // SAFETY: zeroed below before anything can read it.
        let dst = unsafe { self.alloc(len) }?;
        let api = api()?;
        // SAFETY: `dst` is a live allocation of exactly this many bytes.
        api.check("hipMemsetD8Async", unsafe {
            (api.memset_d8_async)(ptr(dst.ptr), 0, dst.num_bytes(), self.stream)
        })?;
        Ok(dst)
    }

    /// Device-to-device copy of equal-length ranges, enqueued.
    pub fn dtod_copy<T: DeviceRepr, Src: DevicePtr<T>, Dst: DevicePtrMut<T>>(
        self: &Arc<Self>,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<(), DriverError> {
        assert_eq!(src.len(), dst.len());
        self.bind_to_thread()?;
        let api = api()?;
        let bytes = src.num_bytes();
        // SAFETY: both ranges are live and `bytes` long (equal lengths of
        // one `T`), on this device.
        api.check("hipMemcpyDtoDAsync", unsafe {
            (api.memcpy_dtod_async)(
                ptr(*dst.device_ptr_mut()),
                ptr(*src.device_ptr()),
                bytes,
                self.stream,
            )
        })
    }

    /// Uploads `src` into a new buffer; the buffer keeps `src` alive
    /// until it is dropped, as cudarc's does, so the copy may run late.
    pub fn htod_copy<T: Unpin + DeviceRepr>(
        self: &Arc<Self>,
        src: Vec<T>,
    ) -> Result<CudaSlice<T>, DriverError> {
        // SAFETY: filled by the copy below before anything reads it.
        let mut dst = unsafe { self.alloc(src.len()) }?;
        self.htod_copy_into(src, &mut dst)?;
        Ok(dst)
    }

    /// Uploads `src` into `dst` (equal lengths), enqueued; `dst` holds
    /// `src` until it is dropped.
    pub fn htod_copy_into<T: DeviceRepr + Unpin>(
        self: &Arc<Self>,
        src: Vec<T>,
        dst: &mut CudaSlice<T>,
    ) -> Result<(), DriverError> {
        assert_eq!(src.len(), dst.len());
        self.bind_to_thread()?;
        let api = api()?;
        let buf = Pin::new(src);
        let bytes = buf.len() * std::mem::size_of::<T>();
        // SAFETY: `buf` is moved into `dst` below and lives until `dst`
        // is dropped, which frees on the same stream after the copy.
        api.check("hipMemcpyHtoDAsync", unsafe {
            (api.memcpy_htod_async)(
                ptr(dst.ptr),
                buf.as_ptr() as *mut c_void,
                bytes,
                self.stream,
            )
        })?;
        dst.host_buf = Some(buf);
        Ok(())
    }

    /// Uploads `src` into `dst` (equal lengths) and waits for it.
    pub fn htod_sync_copy_into<T: DeviceRepr, Dst: DevicePtrMut<T>>(
        self: &Arc<Self>,
        src: &[T],
        dst: &mut Dst,
    ) -> Result<(), DriverError> {
        assert_eq!(src.len(), dst.len());
        self.bind_to_thread()?;
        let api = api()?;
        // SAFETY: `src` is borrowed until the stream is waited for below.
        api.check("hipMemcpyHtoDAsync", unsafe {
            (api.memcpy_htod_async)(
                ptr(*dst.device_ptr_mut()),
                src.as_ptr() as *mut c_void,
                std::mem::size_of_val(src),
                self.stream,
            )
        })?;
        self.synchronize()
    }

    /// Downloads `src` and waits for it.
    pub fn dtoh_sync_copy<T: DeviceRepr, Src: DevicePtr<T>>(
        self: &Arc<Self>,
        src: &Src,
    ) -> Result<Vec<T>, DriverError> {
        let mut dst: Vec<T> = Vec::with_capacity(src.len());
        self.bind_to_thread()?;
        let api = api()?;
        // SAFETY: `dst` has capacity for `src.len()` values and is not
        // read until the stream is waited for, after which every byte
        // has been written.
        api.check("hipMemcpyDtoHAsync", unsafe {
            (api.memcpy_dtoh_async)(
                dst.as_mut_ptr().cast(),
                ptr(*src.device_ptr()),
                src.num_bytes(),
                self.stream,
            )
        })?;
        self.synchronize()?;
        // SAFETY: the copy above wrote all `src.len()` values.
        unsafe { dst.set_len(src.len()) };
        Ok(dst)
    }

    /// Waits for everything enqueued on this device's stream.
    pub fn synchronize(self: &Arc<Self>) -> Result<(), DriverError> {
        self.bind_to_thread()?;
        let api = api()?;
        // SAFETY: the device's own stream (null or created at open).
        api.check("hipStreamSynchronize", unsafe {
            (api.stream_synchronize)(self.stream)
        })
    }

    /// Loads a compiled module under `module_name` and resolves
    /// `func_names` in it. Loading a name again replaces the entry, as
    /// cudarc's does; the previous module stays loaded, since a
    /// function fetched from it may still be in flight.
    pub fn load_ptx(
        self: &Arc<Self>,
        compiled: Compiled,
        module_name: &str,
        func_names: &[&'static str],
    ) -> Result<(), DriverError> {
        self.bind_to_thread()?;
        let api = api()?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: `code` is a complete code object hiprtc produced.
        api.check("hipModuleLoadData", unsafe {
            (api.module_load_data)(&mut handle, compiled.code.as_ptr().cast())
        })?;
        let mut funcs = BTreeMap::new();
        for name in func_names {
            let c = CString::new(*name).expect("an entry point has no NUL");
            let mut f: *mut c_void = std::ptr::null_mut();
            // SAFETY: `handle` was loaded above; `c` is NUL-terminated.
            api.check("hipModuleGetFunction", unsafe {
                (api.module_get_function)(&mut f, handle, c.as_ptr())
            })?;
            funcs.insert(name.to_string(), f);
        }
        self.modules
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(module_name.to_string(), Module { funcs });
        Ok(())
    }

    /// The function `func_name` of loaded module `module_name`.
    pub fn get_func(self: &Arc<Self>, module_name: &str, func_name: &str) -> Option<CudaFunction> {
        let modules = self.modules.read().unwrap_or_else(|p| p.into_inner());
        let f = *modules.get(module_name)?.funcs.get(func_name)?;
        Some(CudaFunction {
            func: f,
            device: self.clone(),
        })
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            let _ = self.bind_to_thread();
            if !self.stream.is_null() {
                // SAFETY: the stream this value created and destroys once.
                let _ = unsafe { (api.stream_destroy)(self.stream) };
            }
        }
    }
}

fn attribute(ordinal: usize, attr: i32) -> Result<i32, DriverError> {
    let api = api()?;
    let mut v: c_int = 0;
    // SAFETY: `v` is a valid out-pointer.
    api.check("hipDeviceGetAttribute", unsafe {
        (api.device_get_attribute)(&mut v, attr, ordinal as c_int)
    })?;
    Ok(v)
}

/// Whether `libamdhip64` opens, so the probe can stay quiet without it.
pub fn driver_library_opens() -> bool {
    api::library_opens()
}

/// `(free, total)` device memory in bytes on the current device.
pub fn mem_get_info() -> Result<(usize, usize), DriverError> {
    let api = api()?;
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: two valid out-pointers.
    api.check("hipMemGetInfo", unsafe {
        (api.mem_get_info)(&mut free, &mut total)
    })?;
    Ok((free, total))
}

/// Compiles `src` with `hiprtc` for `dev`'s `gfx` target. `arch` is
/// an NVRTC target and means nothing on AMD, where the target is the
/// device's own: a dp4a kernel's `compute_61` and up is dropped and its
/// portable integer path compiles. The tensor-core bodies' `compute_80`
/// never arrives here, because `crate::capability::nvidia_only_body_runs`
/// never selects them on this vendor.
pub fn compile(
    dev: &CudaDevice,
    src: String,
    _arch: Option<&'static str>,
) -> Result<Compiled, String> {
    let code = rtc::Hiprtc::shared()?.compile("frink", &src, dev.arch)?;
    Ok(Compiled {
        code: Arc::new(code),
    })
}

pub fn compute_capability_major(dev: &CudaDevice) -> Result<i32, DriverError> {
    attribute(dev.ordinal, api::attr::COMPUTE_CAPABILITY_MAJOR)
}

pub fn compute_capability_minor(dev: &CudaDevice) -> Result<i32, DriverError> {
    attribute(dev.ordinal, api::attr::COMPUTE_CAPABILITY_MINOR)
}

pub fn multiprocessor_count(dev: &CudaDevice) -> Result<i32, DriverError> {
    attribute(dev.ordinal, api::attr::MULTIPROCESSOR_COUNT)
}

pub fn memory_pools_supported(dev: &CudaDevice) -> Result<i32, DriverError> {
    attribute(dev.ordinal, api::attr::MEMORY_POOLS_SUPPORTED)
}

pub fn max_shared_memory_per_block_optin(dev: &CudaDevice) -> Result<i32, DriverError> {
    attribute(dev.ordinal, api::attr::SHARED_MEM_PER_BLOCK_OPTIN)
}

/// AMD has no per-function opt-in: a launch may ask for up to the
/// device's limit. So this checks the request against that limit and
/// changes nothing.
pub fn set_max_dynamic_shared_bytes(func: &CudaFunction, bytes: i32) -> Result<(), DriverError> {
    let limit = max_shared_memory_per_block_optin(&func.device)?;
    if bytes > limit {
        return Err(unsupported(
            "set_max_dynamic_shared_bytes",
            format!("{bytes} bytes of shared memory a block; the device has {limit}"),
        ));
    }
    Ok(())
}

pub fn stream(dev: &CudaDevice) -> RawStream {
    dev.stream
}

/// Page-locked host memory (`hipHostMalloc`, default flags).
///
/// # Safety
/// The device must be bound to the calling thread.
pub unsafe fn host_alloc(bytes: usize) -> Result<*mut c_void, DriverError> {
    let api = api()?;
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: `p` is a valid out-pointer.
    api.check("hipHostMalloc", unsafe {
        (api.host_malloc)(&mut p, bytes, 0)
    })?;
    Ok(p)
}

/// Frees page-locked host memory (`hipHostFree`).
///
/// # Safety
/// `p` came from [`host_alloc`], is freed once, and nothing borrows it.
pub unsafe fn host_free(p: *mut c_void) -> Result<(), DriverError> {
    let api = api()?;
    // SAFETY: the caller's contract.
    api.check("hipHostFree", unsafe { (api.host_free)(p) })
}

/// Enqueues a device-to-host copy of `dst.len()` values; not waited for.
///
/// # Safety
/// `src` holds at least `dst.len()` values of `T`, and `dst` stays
/// live and unread until the stream is waited for.
pub unsafe fn memcpy_dtoh_async<T>(
    dst: &mut [T],
    src: RawDevicePtr,
    stream: RawStream,
) -> Result<(), DriverError> {
    let api = api()?;
    // SAFETY: the caller's contract.
    api.check("hipMemcpyDtoHAsync", unsafe {
        (api.memcpy_dtoh_async)(
            dst.as_mut_ptr().cast(),
            ptr(src),
            std::mem::size_of_val(dst),
            stream,
        )
    })
}

const NO_GRAPHS: &str = "graph capture and replay are not wired on ROCm (#494)";

/// Refused on this vendor ([`NO_GRAPHS`]).
///
/// # Safety
/// None needed; nothing is called.
pub unsafe fn stream_begin_capture_relaxed(_stream: RawStream) -> Result<(), DriverError> {
    Err(unsupported("hipStreamBeginCapture", NO_GRAPHS))
}

/// Refused on this vendor ([`NO_GRAPHS`]).
///
/// # Safety
/// None needed; nothing is called.
pub unsafe fn stream_end_capture(_stream: RawStream) -> Result<RawGraph, DriverError> {
    Err(unsupported("hipStreamEndCapture", NO_GRAPHS))
}

/// Refused on this vendor ([`NO_GRAPHS`]).
///
/// # Safety
/// None needed; nothing is called.
pub unsafe fn graph_destroy(_graph: RawGraph) -> Result<(), DriverError> {
    Err(unsupported("hipGraphDestroy", NO_GRAPHS))
}

/// Refused on this vendor ([`NO_GRAPHS`]).
///
/// # Safety
/// None needed; nothing is called.
pub unsafe fn graph_instantiate(_graph: RawGraph) -> Result<RawGraphExec, DriverError> {
    Err(unsupported("hipGraphInstantiate", NO_GRAPHS))
}

/// Refused on this vendor ([`NO_GRAPHS`]).
///
/// # Safety
/// None needed; nothing is called.
pub unsafe fn graph_launch(_exec: RawGraphExec, _stream: RawStream) -> Result<(), DriverError> {
    Err(unsupported("hipGraphLaunch", NO_GRAPHS))
}

/// Refused on this vendor ([`NO_GRAPHS`]).
///
/// # Safety
/// None needed; nothing is called.
pub unsafe fn graph_exec_destroy(_exec: RawGraphExec) -> Result<(), DriverError> {
    Err(unsupported("hipGraphExecDestroy", NO_GRAPHS))
}

/// The first device's architecture as the runtime reports it, for
/// `--list-devices` and `/health`.
pub fn first_device_arch() -> Option<String> {
    api::device_props(0).ok().map(|p| p.gcn_arch)
}
